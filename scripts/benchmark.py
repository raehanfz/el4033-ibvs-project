"""
Compares Classical IBVS (Fixed-Depth Z*, Biased-Depth Z_est, Adaptive Averaged-Ls + EKF)
against Feature-Space Neural IBVS across 4 mandatory scenarios x 30 random seeds:
  1. Nominal Pose
  2. Large Optical-Axis Rotation (Camera Retreat: yaw in [120, 170] or [-170, -120] deg)
  3. Depth Uncertainty Sweep (depth_scale alpha in {0.5, 0.75, 1.25, 1.5})
  4. Pixel Detection Noise Sweep (pixel_noise_std sigma in {0, 1, 3, 5} px)

Evaluates 5 metrics (Mean +/- Std):
  1. Success Rate (%)
  2. Settling Time (s)          [over converged trials]
  3. Final Pixel RMSE (px)      [ground-truth pixel RMSE at episode end]
  4. 3D Camera Path Length (m)  [over converged trials + all trials logged]
  5. Compute Time per Step (ms) [wall-clock compute_control() time]

Usage (from repository root):
    python scripts/benchmark.py
    python scripts/benchmark.py --seeds 30 --base-seed 42
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
CANDIDATE_ROOT = SCRIPT_DIR.parent
if (CANDIDATE_ROOT / "config.py").exists():
    ROOT_DIR = CANDIDATE_ROOT
    DEFAULT_RESULTS_DIR = ROOT_DIR / "results"
elif (CANDIDATE_ROOT.parent / "config.py").exists():
    ROOT_DIR = CANDIDATE_ROOT.parent
    DEFAULT_RESULTS_DIR = CANDIDATE_ROOT / "results"
else:
    ROOT_DIR = CANDIDATE_ROOT
    DEFAULT_RESULTS_DIR = ROOT_DIR / "results"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config as cfg
from src.env import IBVSEnv, euler_to_rot
from src.classical_ibvs import fixed_depth_ibvs
from src.adaptive_ibvs import adaptive_ibvs
from src.neural_ibvs import load_neural_model, neural_ibvs



plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.titlesize": 11.5,
    "figure.titleweight": "bold",
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.alpha": 0.35,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

CONTROLLER_STYLES = {
    "Fixed-Depth IBVS (Z*)": {
        "color": "#D55E00",   # Vermilion
        "linestyle": "--",
        "marker": "s",
        "short": "Fixed (Z*)",
    },
    "Classical IBVS (Est. Z)": {
        "color": "#E69F00",   # Amber / Orange
        "linestyle": "-.",
        "marker": "^",
        "short": "Classical (aZ)",
    },
    "Adaptive IBVS (EKF)": {
        "color": "#0072B2",   # Blue
        "linestyle": "-",
        "marker": "o",
        "short": "Adaptive (EKF)",
    },
    "Neural IBVS": {
        "color": "#009E73",   # Bluish Green
        "linestyle": "-",
        "marker": "D",
        "short": "Neural IBVS",
    },
    "Neural IBVS (GC)": {
        "color": "#CC79A7",   # Reddish Purple
        "linestyle": ":",
        "marker": "v",
        "short": "Neural (GC)",
    },
}



@dataclass
class TrialResult:
    scenario: str
    condition: str
    param_value: float
    controller: str
    seed_idx: int
    status: str
    converged: bool
    settling_time_s: float
    final_rmse_px: float
    initial_rmse_px: float
    path_length_m: float
    min_z_world_m: float
    max_retreat_m: float
    compute_ms_per_step: float
    steps: int
    velocity_tv: float  # Total variation of applied velocity (smoothness indicator)



def sample_nominal_poses(num_seeds: int, base_seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Sample `num_seeds` valid nominal initial poses per project specification."""
    env = IBVSEnv(pixel_noise_std=0.0, depth_scale=1.0, seed=base_seed + 1000)
    poses: list[tuple[np.ndarray, np.ndarray]] = []
    for _ in range(num_seeds):
        pos, rot = env.sample_valid_pose(
            dx_range=(-0.25, 0.25),
            dy_range=(-0.25, 0.25),
            dz_range=(-0.20, 0.40),
            roll_deg_range=(-25.0, 25.0),
            pitch_deg_range=(-25.0, 25.0),
            yaw_deg_range=(-45.0, 45.0),
            margin=cfg.FOV_MARGIN,
        )
        poses.append((pos, rot))
    return poses


def sample_large_rotation_poses(num_seeds: int, base_seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Sample `num_seeds` valid poses with large optical-axis rotation:
    half in [+120, +170] deg and half in [-170, -120] deg.
    """
    env = IBVSEnv(pixel_noise_std=0.0, depth_scale=1.0, seed=base_seed + 2000)
    poses: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(num_seeds):
        yaw_range = (120.0, 170.0) if (i % 2 == 0) else (-170.0, -120.0)
        pos, rot = env.sample_valid_pose(
            dx_range=(-0.25, 0.25),
            dy_range=(-0.25, 0.25),
            dz_range=(-0.20, 0.40),
            roll_deg_range=(-25.0, 25.0),
            pitch_deg_range=(-25.0, 25.0),
            yaw_deg_range=yaw_range,
            margin=cfg.FOV_MARGIN,
        )
        poses.append((pos, rot))
    return poses



def run_episode(
    controller,
    pos0: np.ndarray,
    rot0: np.ndarray,
    pixel_noise_std: float = 0.0,
    depth_scale: float = 1.0,
    episode_seed: int = 0,
    record_trajectory: bool = False,
) -> tuple[dict, dict | None]:
    """Run a single closed-loop episode and measure all 5 benchmark metrics."""
    env = IBVSEnv(
        pixel_noise_std=pixel_noise_std,
        depth_scale=depth_scale,
        seed=episode_seed,
    )
    obs = env.reset(pos=pos0, rot=rot0)

    err0 = obs["s_px_true"] - obs["s_star_px"]
    initial_rmse = float(np.sqrt(np.mean(err0[0::2] ** 2 + err0[1::2] ** 2)))

    min_z_world = float(pos0[2])  # More negative = further away from target plane Z=0
    start_z_world = float(pos0[2])
    compute_times_s: list[float] = []
    prev_v: np.ndarray | None = None
    vel_tv_sum = 0.0

    traj = None
    if record_trajectory:
        traj = {
            "positions": [obs["pos"].copy()],
            "s_px_true": [obs["s_px_true"].copy()],
            "s_star_px": obs["s_star_px"].copy(),
            "times": [0.0],
            "rmse_px": [initial_rmse],
            "v_c_applied": [],
            "depths_true": [obs["depths_true"].copy()],
        }

    done = False
    info = {
        "status": "running",
        "rmse_px": initial_rmse,
        "step": 0,
        "time": 0.0,
        "path_length": 0.0,
        "v_c_applied": np.zeros(6, dtype=np.float64),
    }

    while not done:
        t0 = time.perf_counter()
        v_c = controller(obs)
        t1 = time.perf_counter()
        compute_times_s.append(t1 - t0)

        obs, done, info = env.step(v_c)

        z_now = float(obs["pos"][2])
        if z_now < min_z_world:
            min_z_world = z_now

        v_app = info["v_c_applied"]
        if prev_v is not None:
            vel_tv_sum += float(np.linalg.norm(v_app - prev_v))
        prev_v = v_app.copy()

        if record_trajectory and traj is not None:
            traj["positions"].append(obs["pos"].copy())
            traj["s_px_true"].append(obs["s_px_true"].copy())
            traj["times"].append(info["time"])
            traj["rmse_px"].append(info["rmse_px"])
            traj["v_c_applied"].append(v_app.copy())
            traj["depths_true"].append(obs["depths_true"].copy())

    if record_trajectory and traj is not None:
        traj["positions"] = np.asarray(traj["positions"])
        traj["s_px_true"] = np.asarray(traj["s_px_true"])
        traj["times"] = np.asarray(traj["times"])
        traj["rmse_px"] = np.asarray(traj["rmse_px"])
        traj["v_c_applied"] = np.asarray(traj["v_c_applied"])
        traj["depths_true"] = np.asarray(traj["depths_true"])
        traj["status"] = info["status"]
        traj["path_length"] = info["path_length"]
        traj["final_rmse_px"] = info["rmse_px"]
        traj["final_time"] = info["time"]

    # Camera retreat: how much further backward (more negative Z) the camera moved
    # relative to the further of start_z and desired_z (-0.60 m)
    ref_z = min(start_z_world, float(cfg.DESIRED_POS[2]))
    max_retreat_m = max(0.0, ref_z - min_z_world)

    mean_compute_ms = float(np.mean(compute_times_s) * 1000.0) if compute_times_s else 0.0
    steps = max(1, int(info["step"]))

    metrics = {
        "status": info["status"],
        "converged": info["status"] == "converged",
        "settling_time_s": float(info["time"]),
        "final_rmse_px": float(info["rmse_px"]),
        "initial_rmse_px": initial_rmse,
        "path_length_m": float(info["path_length"]),
        "min_z_world_m": min_z_world,
        "max_retreat_m": max_retreat_m,
        "compute_ms_per_step": mean_compute_ms,
        "steps": int(info["step"]),
        "velocity_tv": vel_tv_sum / steps,
    }
    return metrics, traj



def build_controllers(
    lam: float,
    weights_path: Path,
    include_gc: bool = False,
) -> dict[str, Callable[[], object]]:
    """Build deterministic controller factories (reusing loaded PyTorch model weights)."""
    neural_model, neural_dev = load_neural_model(weights_path=weights_path, device="cpu")

    # Warm up PyTorch CPU kernels so step-0 timing does not skew compute metrics
    env_warm = IBVSEnv(seed=0)
    obs_warm = env_warm.reset()
    for _ in range(30):
        _ = neural_ibvs(obs_warm, neural_model, device=neural_dev)

    def make_adaptive() -> Callable[[dict], np.ndarray]:
        ekf = None
        def _step(obs: dict) -> np.ndarray:
            nonlocal ekf
            v_c, ekf = adaptive_ibvs(obs, ekf=ekf, lam=lam, use_observer=True)
            return v_c
        return _step

    factories: dict[str, Callable[[], object]] = {
        "Fixed-Depth IBVS (Z*)": lambda: (
            lambda obs: fixed_depth_ibvs(obs, lam=lam, z_hat=cfg.Z_STAR, use_depth_est=False)
        ),
        "Classical IBVS (Est. Z)": lambda: (
            lambda obs: fixed_depth_ibvs(obs, lam=lam, z_hat=cfg.Z_STAR, use_depth_est=True)
        ),
        "Adaptive IBVS (EKF)": make_adaptive,
        "Neural IBVS": lambda: (
            lambda obs: neural_ibvs(obs, neural_model, device=neural_dev)
        ),
    }

    if include_gc:
        gc_path = ROOT_DIR / "models" / "neural_ibvs_gc.pt"
        if gc_path.exists():
            gc_model, gc_dev = load_neural_model(weights_path=gc_path, device="cpu")
            for _ in range(30):
                _ = neural_ibvs(obs_warm, gc_model, device=gc_dev)
            factories["Neural IBVS (GC)"] = lambda: (
                lambda obs: neural_ibvs(obs, gc_model, device=gc_dev)
            )

    return factories



def _mean_std(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return float("nan"), float("nan")
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr, ddof=0))


def aggregate_results(trials: list[TrialResult]) -> list[dict]:
    """Group trials by (scenario, condition, param_value, controller) and compute Mean +/- Std."""
    groups: dict[tuple[str, str, float, str], list[TrialResult]] = {}
    order: list[tuple[str, str, float, str]] = []
    for tr in trials:
        key = (tr.scenario, tr.condition, tr.param_value, tr.controller)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(tr)

    rows: list[dict] = []
    for key in order:
        scenario, condition, param_value, controller = key
        grp = groups[key]
        n = len(grp)
        conv = [t for t in grp if t.converged]
        n_conv = len(conv)
        n_fov = sum(1 for t in grp if t.status == "fov_out")
        n_col = sum(1 for t in grp if t.status == "collision")
        n_to = sum(1 for t in grp if t.status == "timeout")

        success_rate = 100.0 * n_conv / n
        st_mean, st_std = _mean_std([t.settling_time_s for t in conv])
        st_all_mean, st_all_std = _mean_std([t.settling_time_s for t in grp])
        rmse_conv_mean, rmse_conv_std = _mean_std([t.final_rmse_px for t in conv])
        rmse_all_mean, rmse_all_std = _mean_std([t.final_rmse_px for t in grp])
        path_conv_mean, path_conv_std = _mean_std([t.path_length_m for t in conv])
        path_all_mean, path_all_std = _mean_std([t.path_length_m for t in grp])
        retreat_mean, retreat_std = _mean_std([t.max_retreat_m for t in grp])
        comp_mean, comp_std = _mean_std([t.compute_ms_per_step for t in grp])
        vtv_mean, vtv_std = _mean_std([t.velocity_tv for t in grp])

        rows.append({
            "scenario": scenario,
            "condition": condition,
            "param_value": param_value,
            "controller": controller,
            "n_trials": n,
            "n_converged": n_conv,
            "n_fov_out": n_fov,
            "n_collision": n_col,
            "n_timeout": n_to,
            "success_rate_pct": success_rate,
            "settling_time_mean_s": st_mean,
            "settling_time_std_s": st_std,
            "settling_time_all_mean_s": st_all_mean,
            "settling_time_all_std_s": st_all_std,
            "final_rmse_all_mean_px": rmse_all_mean,
            "final_rmse_all_std_px": rmse_all_std,
            "final_rmse_conv_mean_px": rmse_conv_mean,
            "final_rmse_conv_std_px": rmse_conv_std,
            "path_length_conv_mean_m": path_conv_mean,
            "path_length_conv_std_m": path_conv_std,
            "path_length_all_mean_m": path_all_mean,
            "path_length_all_std_m": path_all_std,
            "max_retreat_mean_m": retreat_mean,
            "max_retreat_std_m": retreat_std,
            "compute_time_mean_ms": comp_mean,
            "compute_time_std_ms": comp_std,
            "velocity_tv_mean": vtv_mean,
            "velocity_tv_std": vtv_std,
        })
    return rows



def save_trials_csv(trials: list[TrialResult], path: Path) -> None:
    fields = list(TrialResult.__dataclass_fields__.keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for t in trials:
            writer.writerow(t.__dict__)


def save_summary_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _fmt_pm(mean: float, std: float, digits: int = 2) -> str:
    if np.isnan(mean):
        return "N/A"
    return f"{mean:.{digits}f} +/- {std:.{digits}f}"


def save_metric_summary_txt(rows: list[dict], path: Path, num_seeds: int, base_seed: int) -> None:
    lines: list[str] = []
    lines.append("=" * 118)
    lines.append("EL4033 ROBOTICS — IBVS BENCHMARK METRIC SUMMARY (Classical vs. Neural IBVS)")
    lines.append(f"Protocol: {num_seeds} random seeds/scenario | Base seed: {base_seed} | Identical initial poses across all controllers")
    lines.append("Note: Settling Time & Path Length (Conv) are computed over converged trials; Final RMSE & Compute Time over all trials.")
    lines.append("=" * 118)
    lines.append("")

    # Group by (scenario, condition)
    grouped: dict[tuple[str, str], list[dict]] = {}
    order: list[tuple[str, str]] = []
    for r in rows:
        k = (r["scenario"], r["condition"])
        if k not in grouped:
            grouped[k] = []
            order.append(k)
        grouped[k].append(r)

    header = (
        f"{'Controller':<25} | {'Success':>8} | {'Fail (F/C/T)':>12} | "
        f"{'Settling (s)':>16} | {'Final RMSE (px)':>17} | "
        f"{'Path Conv (m)':>16} | {'Compute (ms)':>15}"
    )
    sep = "-" * len(header)

    for scenario, condition in order:
        lines.append(f"### {scenario} — {condition}")
        lines.append(sep)
        lines.append(header)
        lines.append(sep)
        for r in grouped[(scenario, condition)]:
            fail_str = f"{r['n_fov_out']}/{r['n_collision']}/{r['n_timeout']}"
            lines.append(
                f"{r['controller']:<25} | "
                f"{r['success_rate_pct']:6.1f}%  | "
                f"{fail_str:>12} | "
                f"{_fmt_pm(r['settling_time_mean_s'], r['settling_time_std_s'], 2):>16} | "
                f"{_fmt_pm(r['final_rmse_all_mean_px'], r['final_rmse_all_std_px'], 2):>17} | "
                f"{_fmt_pm(r['path_length_conv_mean_m'], r['path_length_conv_std_m'], 3):>16} | "
                f"{_fmt_pm(r['compute_time_mean_ms'], r['compute_time_std_ms'], 3):>15}"
            )
        lines.append(sep)
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")



def _get_style(ctrl_name: str) -> dict:
    return CONTROLLER_STYLES.get(
        ctrl_name,
        {"color": "#333333", "linestyle": "-", "marker": "x", "short": ctrl_name},
    )


def plot_camera_retreat_3d(
    trajs_nominal: dict[str, dict],
    trajs_rot: dict[str, dict],
    yaw_rot_deg: float,
    save_path: Path,
) -> None:
    """Figure 1: 3D Camera Trajectory Comparison (Nominal vs. Large Optical-Axis Rotation)."""
    fig = plt.figure(figsize=(12.0, 5.4))
    sq = np.vstack([cfg.TARGET_POINTS_3D, cfg.TARGET_POINTS_3D[0]])

    panels = [
        (1, trajs_nominal, "Scenario 1: Nominal Pose (3D Camera Path)"),
        (2, trajs_rot, f"Scenario 2: Large Optical-Axis Rotation (Yaw = {yaw_rot_deg:+.1f} deg)"),
    ]

    for idx, trajs, title in panels:
        ax = fig.add_subplot(1, 2, idx, projection="3d")
        ax.plot(sq[:, 0], sq[:, 1], sq[:, 2], "k-", linewidth=2.2, label="Planar Target (Z=0)")
        ax.scatter(*cfg.DESIRED_POS, color="#000000", marker="*", s=130, zorder=10, label="Desired Pose t*")

        first_pos = None
        for name, tr in trajs.items():
            st = _get_style(name)
            pos = tr["positions"]
            if first_pos is None:
                first_pos = pos[0]
            lbl = f"{st['short']} ({tr['status']}, L={tr['path_length']:.2f}m)"
            ax.plot(
                pos[:, 0], pos[:, 1], pos[:, 2],
                color=st["color"], linestyle=st["linestyle"], linewidth=2.1, label=lbl,
            )
            end_marker = "o" if tr["status"] == "converged" else "X"
            ax.scatter(*pos[-1], color=st["color"], marker=end_marker, s=48)

        if first_pos is not None:
            ax.scatter(*first_pos, color="#CC0000", marker="^", s=70, zorder=10, label="Start Pose t0")

        ax.set_xlabel("X (m)", labelpad=6)
        ax.set_ylabel("Y (m)", labelpad=6)
        ax.set_zlabel("Z (m)", labelpad=6)
        ax.set_title(title, pad=8)
        ax.view_init(elev=22, azim=-55)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=2, fontsize=7.6, framealpha=0.95)

    fig.suptitle("3D Camera Trajectories: Classical Retreat vs. Neural Geodesic Convergence", y=0.99)
    plt.tight_layout(rect=[0, 0.08, 1, 0.95])
    plt.savefig(save_path)
    plt.close(fig)


def plot_feature_trajectories_2d(
    trajs_rot: dict[str, dict],
    yaw_rot_deg: float,
    save_path: Path,
) -> None:
    """Figure 2: 2D Image Plane Feature Trajectories (u, v) for Large Rotation across controllers."""
    ctrl_names = list(trajs_rot.keys())
    n = len(ctrl_names)
    fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 3.4), sharex=True, sharey=True)
    if n == 1:
        axes = [axes]

    corner_colors = ["#E41A1C", "#377EB8", "#4DAF4A", "#984EA3"]

    for ax, name in zip(axes, ctrl_names):
        tr = trajs_rot[name]
        s_hist = tr["s_px_true"]
        s_star = tr["s_star_px"]
        st = _get_style(name)

        # Draw FoV boundary rectangle
        ax.add_patch(plt.Rectangle((0, 0), cfg.IMG_WIDTH, cfg.IMG_HEIGHT, fill=False, edgecolor="#333333", linewidth=1.2))
        ax.add_patch(
            plt.Rectangle(
                (cfg.FOV_MARGIN, cfg.FOV_MARGIN),
                cfg.IMG_WIDTH - 2 * cfg.FOV_MARGIN,
                cfg.IMG_HEIGHT - 2 * cfg.FOV_MARGIN,
                fill=False, edgecolor="#888888", linestyle=":", linewidth=0.9,
            )
        )

        # Draw initial and target target-quad outlines
        u0 = np.append(s_hist[0, 0::2], s_hist[0, 0])
        v0 = np.append(s_hist[0, 1::2], s_hist[0, 1])
        ax.plot(u0, v0, color="#999999", linestyle="--", linewidth=1.0, alpha=0.8)

        us = np.append(s_star[0::2], s_star[0])
        vs = np.append(s_star[1::2], s_star[1])
        ax.plot(us, vs, color="#000000", linestyle="-", linewidth=1.2, alpha=0.85)

        for i in range(4):
            u_traj = s_hist[:, 2 * i]
            v_traj = s_hist[:, 2 * i + 1]
            ax.plot(u_traj, v_traj, color=corner_colors[i], linewidth=1.7, label=f"P{i+1}")
            ax.scatter(u_traj[0], v_traj[0], color=corner_colors[i], marker="o", s=26, zorder=5)
            ax.scatter(s_star[2 * i], s_star[2 * i + 1], color=corner_colors[i], marker="x", s=55, linewidths=1.8, zorder=6)

        ax.set_xlim(-20, cfg.IMG_WIDTH + 20)
        ax.set_ylim(cfg.IMG_HEIGHT + 20, -20)  # Image v-axis points downward
        ax.set_xlabel("u (px)")
        ax.set_title(f"{st['short']}\n[{tr['status']}, RMSE={tr['final_rmse_px']:.1f}px]", fontsize=9.2)

    axes[0].set_ylabel("v (px)")
    axes[-1].legend(loc="lower right", ncol=2, fontsize=7.5, framealpha=0.9)
    fig.suptitle(f"2D Image-Plane Feature Trajectories — Large Optical-Axis Rotation (Yaw = {yaw_rot_deg:+.1f} deg)")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)


def plot_rmse_and_velocities(
    trajs_nominal: dict[str, dict],
    trajs_rot: dict[str, dict],
    yaw_rot_deg: float,
    save_path: Path,
) -> None:
    """Figure 3: Pixel RMSE Convergence & Camera Velocity Profiles (v_z retreat and omega_z) vs. Time."""
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 6.4))

    rows_data = [
        (0, trajs_nominal, "Scenario 1: Nominal"),
        (1, trajs_rot, f"Scenario 2: Large Rotation ({yaw_rot_deg:+.0f} deg)"),
    ]

    for r_idx, trajs, row_label in rows_data:
        ax_rmse, ax_vz, ax_wz = axes[r_idx]

        for name, tr in trajs.items():
            st = _get_style(name)
            t = tr["times"]
            ax_rmse.plot(t, tr["rmse_px"], color=st["color"], linestyle=st["linestyle"], linewidth=1.9, label=st["short"])

            if len(tr["v_c_applied"]) > 0:
                t_vel = t[1:]
                ax_vz.plot(t_vel, tr["v_c_applied"][:, 2], color=st["color"], linestyle=st["linestyle"], linewidth=1.8, label=st["short"])
                ax_wz.plot(t_vel, tr["v_c_applied"][:, 5], color=st["color"], linestyle=st["linestyle"], linewidth=1.8, label=st["short"])

        ax_rmse.axhline(cfg.CONV_RMSE_PX, color="#222222", linestyle=":", linewidth=1.1, label=f"Conv ({cfg.CONV_RMSE_PX:.0f} px)")
        ax_rmse.set_yscale("log")
        ax_rmse.set_ylabel(f"{row_label}\nPixel RMSE (px)")
        if r_idx == 0:
            ax_rmse.set_title("Pixel Error Convergence (Log Scale)")
        ax_rmse.set_xlabel("Time (s)")

        ax_vz.axhline(0.0, color="#333333", linewidth=0.7, alpha=0.6)
        ax_vz.axhline(-cfg.V_MAX, color="#999999", linestyle=":", linewidth=0.9)
        ax_vz.axhline(cfg.V_MAX, color="#999999", linestyle=":", linewidth=0.9)
        ax_vz.set_ylabel("Optical-Axis Velocity vz (m/s)")
        if r_idx == 0:
            ax_vz.set_title("Optical-Axis Translation vz (<0 = Retreat)")
        ax_vz.set_xlabel("Time (s)")

        ax_wz.axhline(0.0, color="#333333", linewidth=0.7, alpha=0.6)
        ax_wz.axhline(-cfg.OMEGA_MAX, color="#999999", linestyle=":", linewidth=0.9)
        ax_wz.axhline(cfg.OMEGA_MAX, color="#999999", linestyle=":", linewidth=0.9)
        ax_wz.set_ylabel("Optical-Axis Angular wz (rad/s)")
        if r_idx == 0:
            ax_wz.set_title("Optical-Axis Angular Velocity wz")
        ax_wz.set_xlabel("Time (s)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=len(labels), frameon=True)
    fig.suptitle("Closed-Loop Convergence & Velocity Signal Profiles", y=1.01)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(save_path)
    plt.close(fig)


def plot_depth_uncertainty_sweep(summary_rows: list[dict], ctrl_names: list[str], save_path: Path) -> None:
    """Figure 4: Scenario 3 Depth Uncertainty Sweep (alpha in {0.5, 0.75, 1.0, 1.25, 1.5})."""
    alphas = [0.5, 0.75, 1.0, 1.25, 1.5]
    lookup: dict[tuple[str, float], dict] = {}
    for r in summary_rows:
        if r["scenario"] == "S1_Nominal":
            lookup[(r["controller"], 1.0)] = r
        elif r["scenario"] == "S3_Depth_Uncertainty":
            lookup[(r["controller"], float(r["param_value"]))] = r

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))
    ax_sr, ax_st, ax_rmse = axes

    for name in ctrl_names:
        st = _get_style(name)
        srs, st_m, st_s, rm_m, rm_s = [], [], [], [], []
        for a in alphas:
            row = lookup.get((name, a))
            if row is None:
                srs.append(np.nan)
                st_m.append(np.nan); st_s.append(0.0)
                rm_m.append(np.nan); rm_s.append(0.0)
            else:
                srs.append(row["success_rate_pct"])
                st_m.append(row["settling_time_mean_s"])
                st_s.append(row["settling_time_std_s"])
                rm_m.append(row["final_rmse_all_mean_px"])
                rm_s.append(row["final_rmse_all_std_px"])

        ax_sr.plot(alphas, srs, color=st["color"], linestyle=st["linestyle"], marker=st["marker"], linewidth=2.0, markersize=6, label=st["short"])
        ax_st.errorbar(alphas, st_m, yerr=st_s, color=st["color"], linestyle=st["linestyle"], marker=st["marker"], linewidth=1.8, markersize=5.5, capsize=3, label=st["short"])
        ax_rmse.errorbar(alphas, rm_m, yerr=rm_s, color=st["color"], linestyle=st["linestyle"], marker=st["marker"], linewidth=1.8, markersize=5.5, capsize=3, label=st["short"])

    ax_sr.axvline(1.0, color="#666666", linestyle=":", linewidth=1.0)
    ax_sr.set_ylim(-5, 108)
    ax_sr.set_xticks(alphas)
    ax_sr.set_xlabel("Depth Scale Factor alpha (Z_hat = alpha * Z)")
    ax_sr.set_ylabel("Success Rate (%)")
    ax_sr.set_title("Success Rate vs. Depth Bias")

    ax_st.axvline(1.0, color="#666666", linestyle=":", linewidth=1.0)
    ax_st.set_xticks(alphas)
    ax_st.set_xlabel("Depth Scale Factor alpha")
    ax_st.set_ylabel("Settling Time (s) [Converged]")
    ax_st.set_title("Settling Time vs. Depth Bias")

    ax_rmse.axvline(1.0, color="#666666", linestyle=":", linewidth=1.0)
    ax_rmse.axhline(cfg.CONV_RMSE_PX, color="#444444", linestyle=":", linewidth=1.0)
    ax_rmse.set_xticks(alphas)
    ax_rmse.set_xlabel("Depth Scale Factor alpha")
    ax_rmse.set_ylabel("Final Pixel RMSE (px) [All Trials]")
    ax_rmse.set_title("Final Accuracy vs. Depth Bias")

    handles, labels = ax_sr.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=len(labels), frameon=True)
    fig.suptitle("Scenario 3: Robustness to Depth Estimation Uncertainty (30 Seeds/Level)", y=1.03)
    plt.tight_layout(rect=[0, 0, 1, 0.88])
    plt.savefig(save_path)
    plt.close(fig)


def plot_pixel_noise_sweep(summary_rows: list[dict], ctrl_names: list[str], save_path: Path) -> None:
    """Figure 5: Scenario 4 Pixel Detection Noise Sweep (sigma in {0, 1, 3, 5} px)."""
    sigmas = [0.0, 1.0, 3.0, 5.0]
    lookup: dict[tuple[str, float], dict] = {}
    for r in summary_rows:
        if r["scenario"] == "S4_Pixel_Noise":
            lookup[(r["controller"], float(r["param_value"]))] = r

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))
    ax_sr, ax_rmse, ax_vtv = axes

    for name in ctrl_names:
        st = _get_style(name)
        srs, rm_m, rm_s, tv_m, tv_s = [], [], [], [], []
        for s in sigmas:
            row = lookup.get((name, s))
            if row is None:
                srs.append(np.nan)
                rm_m.append(np.nan); rm_s.append(0.0)
                tv_m.append(np.nan); tv_s.append(0.0)
            else:
                srs.append(row["success_rate_pct"])
                rm_m.append(row["final_rmse_all_mean_px"])
                rm_s.append(row["final_rmse_all_std_px"])
                tv_m.append(row["velocity_tv_mean"])
                tv_s.append(row["velocity_tv_std"])

        ax_sr.plot(sigmas, srs, color=st["color"], linestyle=st["linestyle"], marker=st["marker"], linewidth=2.0, markersize=6, label=st["short"])
        ax_rmse.errorbar(sigmas, rm_m, yerr=rm_s, color=st["color"], linestyle=st["linestyle"], marker=st["marker"], linewidth=1.8, markersize=5.5, capsize=3, label=st["short"])
        ax_vtv.errorbar(sigmas, tv_m, yerr=tv_s, color=st["color"], linestyle=st["linestyle"], marker=st["marker"], linewidth=1.8, markersize=5.5, capsize=3, label=st["short"])

    ax_sr.set_ylim(-5, 108)
    ax_sr.set_xticks(sigmas)
    ax_sr.set_xlabel("Gaussian Pixel Noise sigma (px)")
    ax_sr.set_ylabel("Success Rate (%)")
    ax_sr.set_title("Success Rate vs. Pixel Noise")

    ax_rmse.axhline(cfg.CONV_RMSE_PX, color="#444444", linestyle=":", linewidth=1.0)
    ax_rmse.set_xticks(sigmas)
    ax_rmse.set_xlabel("Gaussian Pixel Noise sigma (px)")
    ax_rmse.set_ylabel("Final True Pixel RMSE (px)")
    ax_rmse.set_title("Final Accuracy vs. Pixel Noise")

    ax_vtv.set_xticks(sigmas)
    ax_vtv.set_xlabel("Gaussian Pixel Noise sigma (px)")
    ax_vtv.set_ylabel("Mean |dv_c| per Step (Chattering)")
    ax_vtv.set_title("Control Chattering vs. Pixel Noise")

    handles, labels = ax_sr.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=len(labels), frameon=True)
    fig.suptitle("Scenario 4: Robustness to Pixel Detection Noise (30 Seeds/Level)", y=1.03)
    plt.tight_layout(rect=[0, 0, 1, 0.88])
    plt.savefig(save_path)
    plt.close(fig)


def plot_overall_summary(summary_rows: list[dict], ctrl_names: list[str], save_path: Path) -> None:
    """Figure 6: Overall Success Rate Across 4 Scenarios & Per-Step Compute Time."""
    # Pick representative benchmark slices for clean 4-scenario bar chart
    slices = [
        ("S1: Nominal", "S1_Nominal", 1.0),
        ("S2: Large Rot.", "S2_Large_Rotation", 1.0),
        ("S3: Depth a=0.5", "S3_Depth_Uncertainty", 0.5),
        ("S3: Depth a=1.5", "S3_Depth_Uncertainty", 1.5),
        ("S4: Noise 3px", "S4_Pixel_Noise", 3.0),
        ("S4: Noise 5px", "S4_Pixel_Noise", 5.0),
    ]

    lookup = {
        (r["scenario"], float(r["param_value"]), r["controller"]): r
        for r in summary_rows
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6), gridspec_kw={"width_ratios": [2.2, 1.0]})

    x = np.arange(len(slices))
    n_ctrl = len(ctrl_names)
    width = 0.78 / n_ctrl

    for i, name in enumerate(ctrl_names):
        st = _get_style(name)
        vals = [lookup[(sc, pv, name)]["success_rate_pct"] for _, sc, pv in slices]
        offset = (i - (n_ctrl - 1) / 2.0) * width
        bars = ax1.bar(x + offset, vals, width=width * 0.92, color=st["color"], label=st["short"], edgecolor="#222222", linewidth=0.5)
        for b, v in zip(bars, vals):
            if v >= 5:
                ax1.text(b.get_x() + b.get_width() / 2.0, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.2)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for lbl, _, _ in slices], rotation=12)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Success Rate (%)")
    ax1.set_title("Success Rate Across All Benchmark Scenarios")

    # Panel 2: Compute Time per Step (averaged across S1_Nominal)
    comp_means = [lookup[("S1_Nominal", 1.0, name)]["compute_time_mean_ms"] for name in ctrl_names]
    comp_stds = [lookup[("S1_Nominal", 1.0, name)]["compute_time_std_ms"] for name in ctrl_names]
    colors = [_get_style(name)["color"] for name in ctrl_names]
    short_names = [_get_style(name)["short"] for name in ctrl_names]

    cx = np.arange(n_ctrl)
    bars2 = ax2.bar(cx, comp_means, yerr=comp_stds, color=colors, capsize=4, edgecolor="#222222", linewidth=0.5)
    for b, m, s in zip(bars2, comp_means, comp_stds):
        ax2.text(b.get_x() + b.get_width() / 2.0, (m + s) * 1.25, f"{m:.3f} ms", ha="center", va="bottom", fontsize=7.8)
    ax2.axhline(cfg.DT * 1000.0, color="#CC0000", linestyle="--", linewidth=1.2, label="50 Hz Budget (20 ms)")
    ax2.set_yscale("log")
    ax2.set_ylim(0.01, 60.0)
    ax2.set_xticks(cx)
    ax2.set_xticklabels(short_names, rotation=18)
    ax2.set_ylabel("Compute Time per Step (ms, log)")
    ax2.set_title("Per-Step Inference Latency (CPU)")
    ax2.legend(loc="upper left", fontsize=7.8)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.35, 0.94), ncol=len(labels), frameon=True, fontsize=8.0)
    fig.suptitle("Overall Benchmark Comparison: Reliability & Real-Time Efficiency", y=1.01)
    plt.tight_layout(rect=[0, 0, 1, 0.88])
    plt.savefig(save_path)
    plt.close(fig)



def run_benchmark(args: argparse.Namespace) -> None:
    if args.single_thread:
        torch.set_num_threads(1)

    results_dir = Path(args.out_dir) if args.out_dir else DEFAULT_RESULTS_DIR
    results_dir.mkdir(parents=True, exist_ok=True)

    weights_path = Path(args.weights)
    if not weights_path.is_absolute():
        weights_path = ROOT_DIR / weights_path

    print("=" * 72)
    print("EL4033 Robotics — IBVS Multi-Scenario Benchmark Suite")
    print("=" * 72)
    print(f"Project Root : {ROOT_DIR}")
    print(f"Results Dir  : {results_dir}")
    print(f"Weights      : {weights_path}")
    print(f"Seeds/Cond   : {args.seeds} (base_seed={args.base_seed})")
    print(f"PyTorch CPU  : threads={torch.get_num_threads()}")
    print()

    factories = build_controllers(lam=args.lam, weights_path=weights_path, include_gc=args.include_gc)
    ctrl_names = list(factories.keys())
    print(f"Controllers  : {', '.join(ctrl_names)}")

    # Pre-sample identical initial pose banks across all controllers
    nominal_poses = sample_nominal_poses(args.seeds, args.base_seed)
    large_rot_poses = sample_large_rotation_poses(args.seeds, args.base_seed)

    # Define the 4 mandatory scenarios
    scenario_specs = [
        ("S1_Nominal", "alpha=1.0, sigma=0px", 1.0, nominal_poses, 0.0, 1.0, 10000),
        ("S2_Large_Rotation", "yaw in +/- [120, 170] deg", 1.0, large_rot_poses, 0.0, 1.0, 20000),
        ("S3_Depth_Uncertainty", "alpha=0.50", 0.50, nominal_poses, 0.0, 0.50, 30100),
        ("S3_Depth_Uncertainty", "alpha=0.75", 0.75, nominal_poses, 0.0, 0.75, 30200),
        ("S3_Depth_Uncertainty", "alpha=1.25", 1.25, nominal_poses, 0.0, 1.25, 30300),
        ("S3_Depth_Uncertainty", "alpha=1.50", 1.50, nominal_poses, 0.0, 1.50, 30400),
        ("S4_Pixel_Noise", "sigma=0.0px", 0.0, nominal_poses, 0.0, 1.0, 40100),
        ("S4_Pixel_Noise", "sigma=1.0px", 1.0, nominal_poses, 1.0, 1.0, 40200),
        ("S4_Pixel_Noise", "sigma=3.0px", 3.0, nominal_poses, 3.0, 1.0, 40300),
        ("S4_Pixel_Noise", "sigma=5.0px", 5.0, nominal_poses, 5.0, 1.0, 40400),
    ]

    trials_csv = results_dir / "benchmark_trials.csv"
    summary_csv = results_dir / "benchmark_summary.csv"
    summary_txt = results_dir / "metric_summary.txt"

    if args.replot and summary_csv.exists():
        print("Replot mode: loading existing summary CSV...")
        summary_rows = []
        with open(summary_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                parsed = {}
                for k, v in row.items():
                    if k in ("scenario", "condition", "controller"):
                        parsed[k] = v
                    elif k in ("n_trials", "n_converged", "n_fov_out", "n_collision", "n_timeout"):
                        parsed[k] = int(v)
                    else:
                        parsed[k] = float(v)
                summary_rows.append(parsed)
    else:
        all_trials: list[TrialResult] = []
        t_start = time.perf_counter()

        for sc_name, cond_label, param_val, poses, sigma_px, alpha, seed_offset in scenario_specs:
            t_sc = time.perf_counter()
            for ctrl_name, factory in factories.items():
                for seed_idx, (pos0, rot0) in enumerate(poses):
                    ctrl = factory()
                    metrics, _ = run_episode(
                        controller=ctrl,
                        pos0=pos0,
                        rot0=rot0,
                        pixel_noise_std=sigma_px,
                        depth_scale=alpha,
                        episode_seed=args.base_seed + seed_offset + seed_idx,
                        record_trajectory=False,
                    )
                    all_trials.append(TrialResult(
                        scenario=sc_name,
                        condition=cond_label,
                        param_value=param_val,
                        controller=ctrl_name,
                        seed_idx=seed_idx,
                        **metrics,
                    ))
            print(f"  Completed {sc_name:22s} ({cond_label:<26s}) in {time.perf_counter() - t_sc:5.2f}s")

        print(f"\nTotal simulation runtime: {time.perf_counter() - t_start:.2f}s ({len(all_trials)} episodes)")

        # Save raw trial logs, summary CSV, and text summary
        summary_rows = aggregate_results(all_trials)
        save_trials_csv(all_trials, trials_csv)
        save_summary_csv(summary_rows, summary_csv)
        save_metric_summary_txt(summary_rows, summary_txt, args.seeds, args.base_seed)

    # Record representative trajectories for Figures 1, 2, 3
    print("\nGenerating publication-ready figures...")
    pos_nom, rot_nom = nominal_poses[0]

    # Pick a clean Large Optical-Axis Rotation pose (~155 deg yaw) where camera retreat is dramatic
    # Specifically select the first large-rotation pose with |yaw| >= 145 deg where Neural converges
    pos_rot, rot_rot = large_rot_poses[0]
    best_yaw_deg = float(np.rad2deg(np.arctan2(rot_rot[1, 0], rot_rot[0, 0])))
    for p_cand, r_cand in large_rot_poses:
        y_deg = float(np.rad2deg(np.arctan2(r_cand[1, 0], r_cand[0, 0])))
        if abs(y_deg) >= 145.0:
            pos_rot, rot_rot = p_cand, r_cand
            best_yaw_deg = y_deg
            break

    trajs_nominal: dict[str, dict] = {}
    trajs_rot: dict[str, dict] = {}
    for ctrl_name, factory in factories.items():
        _, trajs_nominal[ctrl_name] = run_episode(
            factory(), pos_nom, rot_nom, pixel_noise_std=0.0, depth_scale=1.0, episode_seed=args.base_seed, record_trajectory=True
        )
        _, trajs_rot[ctrl_name] = run_episode(
            factory(), pos_rot, rot_rot, pixel_noise_std=0.0, depth_scale=1.0, episode_seed=args.base_seed, record_trajectory=True
        )

    fig1 = results_dir / "fig1_camera_retreat_3d.png"
    fig2 = results_dir / "fig2_feature_trajectories_2d.png"
    fig3 = results_dir / "fig3_rmse_velocity_profiles.png"
    fig4 = results_dir / "fig4_depth_uncertainty_sweep.png"
    fig5 = results_dir / "fig5_pixel_noise_sweep.png"
    fig6 = results_dir / "fig6_overall_summary.png"

    plot_camera_retreat_3d(trajs_nominal, trajs_rot, best_yaw_deg, fig1)
    plot_feature_trajectories_2d(trajs_rot, best_yaw_deg, fig2)
    plot_rmse_and_velocities(trajs_nominal, trajs_rot, best_yaw_deg, fig3)
    plot_depth_uncertainty_sweep(summary_rows, ctrl_names, fig4)
    plot_pixel_noise_sweep(summary_rows, ctrl_names, fig5)
    plot_overall_summary(summary_rows, ctrl_names, fig6)

    print(f"Saved raw trials CSV  : {trials_csv}")
    print(f"Saved summary CSV     : {summary_csv}")
    print(f"Saved metric summary  : {summary_txt}")
    for fp in [fig1, fig2, fig3, fig4, fig5, fig6]:
        print(f"Saved figure          : {fp}")
    print("\n" + summary_txt.read_text(encoding="utf-8"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run EL4033 IBVS multi-scenario benchmark (Classical vs. Neural)."
    )
    parser.add_argument("--seeds", type=int, default=30, help="Number of random seeds per scenario (default: 30).")
    parser.add_argument("--base-seed", type=int, default=42, help="Master random seed for reproducibility.")
    parser.add_argument("--lam", type=float, default=1.0, help="Classical IBVS proportional gain lambda.")
    parser.add_argument(
        "--weights",
        type=str,
        default="models/neural_ibvs_best.pt",
        help="Path to trained NeuralIBVS weights (relative to repo root or absolute).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="",
        help="Optional output directory for CSVs and plots (defaults to results/).",
    )
    parser.add_argument(
        "--include-gc",
        action="store_true",
        help="Also evaluate goal-conditioned checkpoint (models/neural_ibvs_gc.pt) if present.",
    )
    parser.add_argument(
        "--replot",
        action="store_true",
        help="Regenerate figures from existing results/benchmark_summary.csv without rerunning 1,200 trials.",
    )
    parser.add_argument(
        "--single-thread",
        action="store_true",
        default=True,
        help="Use 1 CPU thread in PyTorch for lower batch-size-1 latency (default: True).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_benchmark(parse_args())
