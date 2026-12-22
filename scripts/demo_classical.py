import argparse
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

import config as cfg
from src.env import IBVSEnv
from src.classical_ibvs import fixed_depth_ibvs
from src.adaptive_ibvs import adaptive_ibvs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Classical or Adaptive IBVS demo rollout.")
    parser.add_argument(
        "--method",
        choices=["fixed", "fixed_est", "adaptive"],
        default="adaptive",
        help="Controller type: fixed (constant Z*), fixed_est (estimated depth), or adaptive (EKF).",
    )
    parser.add_argument("--lam", type=float, default=1.0, help="Proportional gain lambda.")
    parser.add_argument("--noise", type=float, default=0.0, help="Pixel noise std (px).")
    parser.add_argument("--depth-scale", type=float, default=1.0, help="Depth estimation scale alpha.")
    parser.add_argument("--quiet", action="store_true", help="Suppress the 0.5s trajectory table.")
    return parser.parse_args()


def run_demo(args: argparse.Namespace) -> None:
    env = IBVSEnv(pixel_noise_std=args.noise, depth_scale=args.depth_scale, seed=0)
    obs = env.reset(pos=[0.10, 0.05, -0.80], euler_deg=(5.0, -5.0, 30.0))
    start_yaw = 30.0
    ekf = None

    if not env.check_in_fov(obs["s_px_true"]) or min(obs["depths_true"]) <= cfg.MIN_DEPTH_COLLISION:
        sys.exit("Target is not visible from the initial pose.")

    positions = [obs["pos"].copy()]
    s_px_hist = [obs["s_px_true"].copy()]
    times = [0.0]
    err0 = obs["s_px_true"] - obs["s_star_px"]
    rmses = [float(np.sqrt(np.mean(err0[0::2] ** 2 + err0[1::2] ** 2)))]
    v_hist = []

    if not args.quiet:
        print("time(s)  rmse(px)  depth(m)  vz(m/s)  wz(rad/s)")

    done = False
    while not done:
        if args.method == "fixed":
            v_c = fixed_depth_ibvs(obs, lam=args.lam, use_depth_est=False)
        elif args.method == "fixed_est":
            v_c = fixed_depth_ibvs(obs, lam=args.lam, use_depth_est=True)
        else:
            v_c, ekf = adaptive_ibvs(obs, ekf=ekf, lam=args.lam)

        obs, done, info = env.step(v_c)
        positions.append(obs["pos"].copy())
        s_px_hist.append(obs["s_px_true"].copy())
        times.append(info["time"])
        rmses.append(info["rmse_px"])
        v_hist.append(info["v_c_applied"].copy())

        if not args.quiet and (info["step"] % 25 == 0 or done):
            v = info["v_c_applied"]
            print(
                f"{info['time']:7.2f} {info['rmse_px']:9.1f} {-obs['pos'][2]:9.2f}"
                f" {v[2]:8.2f} {v[5]:10.2f}"
            )

    positions = np.array(positions)
    s_px_hist = np.array(s_px_hist)
    times = np.array(times)
    v_hist = np.array(v_hist)
    s_star_px = obs["s_star_px"]

    print(
        f"Status: {info['status']} | Settling time: {info['time']:.2f}s | "
        f"Final RMSE: {info['rmse_px']:.2f} px | Path length: {info['path_length']:.3f} m"
    )

    fig = plt.figure(figsize=(12, 8.5), dpi=160)
    fig.suptitle(
        f"Classical/Adaptive IBVS ({args.method}) Rollout — Start Yaw {start_yaw:+.1f}° | "
        f"{info['status'].upper()} in {info['time']:.2f}s "
        f"(RMSE: {info['rmse_px']:.2f} px, Path: {info['path_length']:.3f} m)",
        fontsize=12,
        fontweight="bold",
    )

    ax1 = fig.add_subplot(2, 2, 1, projection="3d")
    sq = np.vstack([cfg.TARGET_POINTS_3D, cfg.TARGET_POINTS_3D[0]])
    ax1.plot(sq[:, 0], sq[:, 1], sq[:, 2], "k-", linewidth=2.0, label="Planar Target (Z=0)")
    ax1.plot(positions[:, 0], positions[:, 1], positions[:, 2], "b-", linewidth=2.0, label="Camera Path")
    ax1.scatter(*positions[0], color="red", s=50, label="Start Pose")
    ax1.scatter(*cfg.DESIRED_POS, color="green", marker="*", s=110, label="Desired Pose")
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Z (m)")
    ax1.set_title("3D Camera Trajectory")
    ax1.legend(fontsize=8, loc="best")

    ax2 = fig.add_subplot(2, 2, 2)
    colors = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3"]
    for i in range(4):
        u_traj = s_px_hist[:, 2 * i]
        v_traj = s_px_hist[:, 2 * i + 1]
        ax2.plot(u_traj, v_traj, color=colors[i], linewidth=1.8, label=f"Corner P{i+1}")
        ax2.scatter(u_traj[0], v_traj[0], color=colors[i], marker="o", s=40)
        ax2.scatter(s_star_px[2 * i], s_star_px[2 * i + 1], color=colors[i], marker="x", s=70, linewidths=2)
    ax2.set_xlim(0, cfg.IMG_WIDTH)
    ax2.set_ylim(cfg.IMG_HEIGHT, 0)
    ax2.set_xlabel("u (px)")
    ax2.set_ylabel("v (px)")
    ax2.set_title("2D Image Plane (o = start, x = goal)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8, loc="upper right")

    ax3 = fig.add_subplot(2, 2, 3)
    ax3.plot(times, rmses, "b-", linewidth=2.0, label="Pixel RMSE")
    ax3.axhline(cfg.CONV_RMSE_PX, color="g", linestyle="--", linewidth=1.2, label=f"Threshold ({cfg.CONV_RMSE_PX} px)")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Pixel RMSE (px)")
    ax3.set_title("Feature Error Convergence")
    ax3.grid(True, linestyle="--", alpha=0.35)
    ax3.legend(fontsize=8)

    ax4 = fig.add_subplot(2, 2, 4)
    t_vel = times[1:]
    labels = ["vx", "vy", "vz", "wx", "wy", "wz"]
    styles = ["-", "-", "-", "--", "--", "--"]
    for k in range(6):
        ax4.plot(t_vel, v_hist[:, k], linestyle=styles[k], linewidth=1.5, label=labels[k])
    ax4.axhline(0.0, color="k", linewidth=0.6, alpha=0.5)
    ax4.set_xlabel("Time (s)")
    ax4.set_ylabel("Velocity (m/s, rad/s)")
    ax4.set_title("Applied Camera Twist v_c")
    ax4.grid(True, linestyle="--", alpha=0.35)
    ax4.legend(fontsize=8, ncol=2)

    plt.tight_layout()
    out_path = os.path.join(ROOT_DIR, "results", "classical_demo_rollout.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path)
    plt.close(fig)
    print(f"Saved plot to: {out_path}")


if __name__ == "__main__":
    run_demo(parse_args())
