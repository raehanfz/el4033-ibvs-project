import argparse
import csv
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config as cfg
from src.env import IBVSEnv
from src.neural_ibvs import (
    NeuralIBVSNet,
    build_feature_vector,
    se3_geodesic_oracle,
)


def generate_dataset(
    num_samples: int = 80_000,
    seed: int = 42,
    lam_v: float = 2.0,
    lam_w: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate valid 3D camera poses via IBVSEnv.sample_valid_pose() across four
    regimes (large yaw, nominal/wide, medium near-goal, fine convergence) and
    compute shortest SE(3) geodesic oracle twists.
    """
    env = IBVSEnv(pixel_noise_std=0.0, depth_scale=1.0, seed=seed)
    s_star_norm = env.s_star_norm

    n_large_rot = int(0.35 * num_samples)
    n_nominal = int(0.35 * num_samples)
    n_medium = int(0.20 * num_samples)
    n_fine = num_samples - n_large_rot - n_nominal - n_medium

    regimes = [
        # (name, count, kwargs for sample_valid_pose)
        (
            "large_rotation",
            n_large_rot,
            dict(
                dx_range=(-0.30, 0.30),
                dy_range=(-0.30, 0.30),
                dz_range=(-0.25, 0.60),
                roll_deg_range=(-30.0, 30.0),
                pitch_deg_range=(-30.0, 30.0),
                yaw_deg_range=(-175.0, 175.0),
                margin=5.0,
            ),
        ),
        (
            "nominal_wide",
            n_nominal,
            dict(
                dx_range=(-0.30, 0.30),
                dy_range=(-0.30, 0.30),
                dz_range=(-0.25, 0.60),
                roll_deg_range=(-30.0, 30.0),
                pitch_deg_range=(-30.0, 30.0),
                yaw_deg_range=(-60.0, 60.0),
                margin=5.0,
            ),
        ),
        (
            "medium_near_goal",
            n_medium,
            dict(
                dx_range=(-0.08, 0.08),
                dy_range=(-0.08, 0.08),
                dz_range=(-0.08, 0.08),
                roll_deg_range=(-12.0, 12.0),
                pitch_deg_range=(-12.0, 12.0),
                yaw_deg_range=(-12.0, 12.0),
                margin=20.0,
            ),
        ),
        (
            "fine_convergence",
            n_fine,
            dict(
                dx_range=(-0.02, 0.02),
                dy_range=(-0.02, 0.02),
                dz_range=(-0.02, 0.02),
                roll_deg_range=(-3.0, 3.0),
                pitch_deg_range=(-3.0, 3.0),
                yaw_deg_range=(-3.0, 3.0),
                margin=20.0,
            ),
        ),
    ]

    X = np.empty((num_samples, 16), dtype=np.float32)
    Y = np.empty((num_samples, 6), dtype=np.float32)

    idx = 0
    for name, count, kwargs in regimes:
        t0 = time.perf_counter()
        for _ in range(count):
            pos, rot = env.sample_valid_pose(**kwargs)
            s_norm, _, _ = env.project_points(rot, pos)
            v_star = se3_geodesic_oracle(rot, pos, lam_v=lam_v, lam_w=lam_w, saturate=True)

            X[idx] = build_feature_vector(s_norm, s_star_norm)
            Y[idx] = v_star.astype(np.float32)
            idx += 1
        print(f"  Generated {count:6d} samples for '{name}' in {time.perf_counter() - t0:.2f}s")

    # Shuffle deterministically
    rng = np.random.default_rng(seed + 1)
    perm = rng.permutation(num_samples)
    return X[perm], Y[perm]


def add_pixel_noise_augmentation(
    x_batch: torch.Tensor,
    prob: float = 0.5,
    max_sigma_px: float = 4.0,
) -> torch.Tensor:
    """
    Inject random Gaussian pixel noise into s_norm - s_star_norm (indices 0:8)
    for a subset of training samples to improve robustness under sensor noise.
    """
    if prob <= 0.0 or max_sigma_px <= 0.0:
        return x_batch

    x_aug = x_batch.clone()
    batch_size = x_aug.shape[0]
    mask = torch.rand(batch_size, 1, device=x_aug.device) < prob
    sigmas_px = torch.rand(batch_size, 1, device=x_aug.device) * max_sigma_px

    noise_px = torch.randn(batch_size, 8, device=x_aug.device) * sigmas_px
    # Convert pixel noise to normalized image coordinates
    noise_norm = torch.empty_like(noise_px)
    noise_norm[:, 0::2] = noise_px[:, 0::2] / cfg.FX
    noise_norm[:, 1::2] = noise_px[:, 1::2] / cfg.FY

    x_aug[:, :8] = x_aug[:, :8] + noise_norm * mask.float()
    return x_aug


def plot_learning_curve(history: list[dict], save_path: Path) -> None:
    """Save publication-ready training/validation loss curve for Section III-B."""
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]

    plt.figure(figsize=(6.0, 3.6), dpi=200)
    plt.plot(epochs, train_loss, label="Train Loss (Smooth L1)", linewidth=1.8)
    plt.plot(epochs, val_loss, label="Validation Loss (Smooth L1)", linewidth=1.8)
    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("Normalized Twist Loss (log scale)")
    plt.title("Feature-Space Neural IBVS Learning Curve")
    plt.grid(True, which="both", linestyle="--", alpha=0.35)
    plt.legend()
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path)
    plt.close()


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"=== Training Feature-Space Neural IBVS on {device} ===")
    print(f"Dataset size: {args.num_samples:,} | Epochs: {args.epochs} | Batch size: {args.batch_size}")

    # 1. Generate dataset
    t_gen = time.perf_counter()
    X, Y = generate_dataset(
        num_samples=args.num_samples,
        seed=args.seed,
        lam_v=args.lam_v,
        lam_w=args.lam_w,
    )
    print(f"Total dataset generation time: {time.perf_counter() - t_gen:.2f}s")

    # 2. Train / Val / Test split (80 / 10 / 10)
    n_total = len(X)
    n_train = int(0.8 * n_total)
    n_val = int(0.1 * n_total)

    X_train, Y_train = X[:n_train], Y[:n_train]
    X_val, Y_val = X[n_train : n_train + n_val], Y[n_train : n_train + n_val]
    X_test, Y_test = X[n_train + n_val :], Y[n_train + n_val :]

    # Normalize targets by physical actuator limits
    output_scale = np.array(
        [cfg.V_MAX, cfg.V_MAX, cfg.V_MAX, cfg.OMEGA_MAX, cfg.OMEGA_MAX, cfg.OMEGA_MAX],
        dtype=np.float32,
    )
    Y_train_norm = Y_train / output_scale
    Y_val_norm = Y_val / output_scale
    Y_test_norm = Y_test / output_scale

    # Compute input normalization stats from training set only
    input_mean = X_train.mean(axis=0).astype(np.float32)
    input_std = X_train.std(axis=0).astype(np.float32)
    input_std = np.where(input_std < 1e-6, 1.0, input_std).astype(np.float32)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(Y_train_norm)),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(Y_val_norm)),
        batch_size=1024,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_test), torch.from_numpy(Y_test_norm)),
        batch_size=1024,
        shuffle=False,
    )

    # 3. Initialize model
    model = NeuralIBVSNet(
        in_dim=16,
        hidden_dim=args.hidden_dim,
        out_dim=6,
        num_res_blocks=args.num_res_blocks,
        dropout=0.0,
    ).to(device)
    model.input_mean.copy_(torch.from_numpy(input_mean))
    model.input_std.copy_(torch.from_numpy(input_std))
    model.output_scale.copy_(torch.from_numpy(output_scale))

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    criterion = nn.SmoothL1Loss(beta=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5
    )

    weights_path = ROOT_DIR / "models" / "neural_ibvs_best.pt"
    weights_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    best_epoch = -1
    history: list[dict] = []

    t_train_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        # Train epoch
        model.train()
        train_loss_sum = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            xb_aug = add_pixel_noise_augmentation(
                xb, prob=args.noise_prob, max_sigma_px=args.max_noise_px
            )

            optimizer.zero_grad(set_to_none=True)
            pred = model(xb_aug)
            loss = criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            train_loss_sum += loss.item() * xb.shape[0]
        scheduler.step()
        train_loss = train_loss_sum / len(X_train)

        # Validation epoch (clean features)
        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                val_loss_sum += criterion(model(xb), yb).item() * xb.shape[0]
        val_loss = val_loss_sum / len(X_val)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "lr": scheduler.get_last_lr()[0],
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "arch": {
                        "in_dim": 16,
                        "hidden_dim": args.hidden_dim,
                        "out_dim": 6,
                        "num_res_blocks": args.num_res_blocks,
                    },
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val_loss,
                    "dataset_size": n_total,
                    "oracle_gains": {"lam_v": args.lam_v, "lam_w": args.lam_w},
                },
                weights_path,
            )

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:3d}/{args.epochs} | "
                f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | "
                f"LR: {scheduler.get_last_lr()[0]:.2e}"
            )

    train_elapsed = time.perf_counter() - t_train_start
    print(f"Training completed in {train_elapsed:.1f}s. Best Val Loss: {best_val_loss:.6f} (Epoch {best_epoch})")

    # 4. Evaluate best model on held-out Test split
    ckpt = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    test_loss_sum = 0.0
    abs_err_phys_sum = np.zeros(6, dtype=np.float64)
    scale_t = torch.from_numpy(output_scale).to(device)
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = model(xb)
            test_loss_sum += criterion(pred, yb).item() * xb.shape[0]
            err_phys = torch.abs((pred - yb) * scale_t).sum(dim=0).cpu().numpy()
            abs_err_phys_sum += err_phys

    test_loss = test_loss_sum / len(X_test)
    mae_per_dof = abs_err_phys_sum / len(X_test)
    mae_lin = float(np.mean(mae_per_dof[:3]))
    mae_ang = float(np.mean(mae_per_dof[3:]))

    print(f"Test Loss (Smooth L1): {test_loss:.6f}")
    print(f"Test MAE Linear (m/s):  {mae_lin:.5f}  | per-axis: {np.round(mae_per_dof[:3], 5)}")
    print(f"Test MAE Angular (rad/s): {mae_ang:.5f} | per-axis: {np.round(mae_per_dof[3:], 5)}")

    # Update checkpoint with test metrics
    ckpt["test_loss"] = test_loss
    ckpt["test_mae_lin"] = mae_lin
    ckpt["test_mae_ang"] = mae_ang
    torch.save(ckpt, weights_path)

    # 5. Save training history CSV and learning curve plot
    results_dir = ROOT_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "neural_training_history.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss", "lr"])
        writer.writeheader()
        writer.writerows(history)

    curve_path = results_dir / "neural_learning_curve.png"
    plot_learning_curve(history, curve_path)
    print(f"Saved weights to:        {weights_path}")
    print(f"Saved history CSV to:    {csv_path}")
    print(f"Saved learning curve to: {curve_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Feature-Space Neural IBVS controller.")
    parser.add_argument("--num-samples", type=int, default=80_000, help="Total dataset size.")
    parser.add_argument("--epochs", type=int, default=80, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=512, help="Mini-batch size.")
    parser.add_argument("--hidden-dim", type=int, default=256, help="Hidden layer width.")
    parser.add_argument("--num-res-blocks", type=int, default=2, help="Number of residual blocks.")
    parser.add_argument("--lr", type=float, default=2e-3, help="Initial AdamW learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument("--lam-v", type=float, default=2.0, help="Oracle linear gain.")
    parser.add_argument("--lam-w", type=float, default=2.0, help="Oracle angular gain.")
    parser.add_argument("--noise-prob", type=float, default=0.5, help="Noise augmentation prob.")
    parser.add_argument("--max-noise-px", type=float, default=4.0, help="Max noise std (px) during training.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU training.")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
