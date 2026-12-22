"""
Verifikasi numerik analisis Section IV (IBVS klasik) dan figure-nya.
Jalankan dari root: python scripts/analyze_classical.py
Output: tabel prediksi vs simulasi di terminal, results/classical_analysis.{pdf,png}
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config as cfg
from src.env import IBVSEnv, euler_to_rot
from src.classical_ibvs import fixed_depth_ibvs, interaction_matrix
from src.adaptive_ibvs import adaptive_ibvs

ENV = IBVSEnv()
S_STAR = ENV.s_star_norm
L_STAR = interaction_matrix(S_STAR, cfg.Z_STAR)


def rollout(ctrl_fn, R, t, steps, dt=cfg.DT, alpha=1.0, saturate=True, sigma_px=0.0, seed=0):
    """Closed loop tanpa kriteria berhenti; mengembalikan (Z rata-rata, error, twist)."""
    rng = np.random.default_rng(seed)
    ekf = None
    Zs, errs, twists = [], [], []
    for _ in range(steps):
        s, _, Z = ENV.project_points(R, t)
        s_meas = s + rng.normal(0.0, sigma_px / cfg.FX, 8)
        v, ekf = ctrl_fn(
            {"s_norm": s_meas, "s_star_norm": S_STAR, "depths_est": alpha * Z},
            ekf,
        )
        if saturate:
            v = ENV.saturate_twist(v)
        Zs.append(Z.mean()); errs.append(s - S_STAR); twists.append(v)
        R, t = ENV.integrate_rk4(R, t, v, dt)
    return np.array(Zs), np.array(errs), np.array(twists)


def fixed_ctrl(use_depth_est: bool = False):
    return lambda obs, ekf: (fixed_depth_ibvs(obs, use_depth_est=use_depth_est), None)


def averaged():
    return lambda obs, ekf: adaptive_ibvs(obs, ekf=None, use_observer=False, uniform_saturation=False)


def adaptive_ctrl():
    return lambda obs, ekf: adaptive_ibvs(obs, ekf=ekf)


def verify_pure_rotation():
    print("\n[1] Rotasi murni theta pada Z*: v_z (m/s) dan w_z (rad/s), lam = 1")
    print(" theta |  L(s): v_z sim/pred   w_z sim/pred | averaged: v_z sim   w_z sim/pred")
    for deg in (30, 90, 150, 170):
        th = np.deg2rad(deg)
        obs = ENV.reset(cfg.DESIRED_POS, euler_deg=(0, 0, deg))
        a = fixed_depth_ibvs(obs, use_depth_est=True)
        b, _ = averaged()(obs, None)
        print(f"  {deg:4d} | {a[2]:8.4f}/{-cfg.Z_STAR * (1 - np.cos(th)):8.4f} "
              f"{a[5]:8.4f}/{-np.sin(th):8.4f} | {b[2]:8.4f}  {b[5]:8.4f}/{-2 * np.tan(th / 2):8.4f}")

    print("\n[2] Kedalaman puncak camera retreat (m), tanpa saturasi")
    for deg in (120, 150, 170):
        R0 = euler_to_rot(0, 0, np.deg2rad(deg))
        Z, _, _ = rollout(fixed_ctrl(use_depth_est=True), R0, cfg.DESIRED_POS,
                          4000, dt=0.002, saturate=False)
        print(f"  {deg:4d} | sim {Z.max():.3f}  pred {cfg.Z_STAR / np.cos(np.deg2rad(deg / 2)):.3f}")


def verify_depth_rates():
    print("\n[3] Laju konvergensi translasi (1/s) vs alpha, lam = 1")
    for alpha in (0.5, 0.75, 1.25, 1.5):
        out = []
        for ctrl in (fixed_ctrl(use_depth_est=True), averaged()):
            _, e, _ = rollout(ctrl, np.eye(3), cfg.DESIRED_POS + [0.004, 0, 0], 700,
                              dt=0.002, alpha=alpha)
            n = np.linalg.norm(e, axis=1)
            out.append(np.log(n[100] / n[600]))
        print(f"  {alpha:4.2f} | L(s): sim {out[0]:.3f} pred {alpha:.3f} | "
              f"averaged: sim {out[1]:.3f} pred {2 * alpha / (1 + alpha):.3f}")


def verify_noise():
    print("\n[4] Derau piksel pada steady state, lam = 1")
    gain = np.sqrt(np.diag(np.linalg.inv(L_STAR.T @ L_STAR))) / cfg.FX
    q = cfg.DT
    for sigma in (1, 3, 5):
        _, e, v = rollout(fixed_ctrl(), np.eye(3), cfg.DESIRED_POS, 20000, sigma_px=sigma)
        rms = np.sqrt(np.mean(np.sum((e[500:] * cfg.FX) ** 2, axis=1) / 4))
        print(f"  sigma={sigma} | RMSE sim {rms:.3f} pred {sigma * np.sqrt(1.5 * q / (2 - q)):.3f} px | "
              f"std v_x sim {v[500:, 0].std():.4f} pred {gain[0] * sigma:.4f} m/s | "
              f"std w_x sim {v[500:, 3].std():.4f} pred {gain[3] * sigma:.4f} rad/s")


def make_figure():
    C = {"Fixed-depth": "#257de0", "Averaged": "#f47230", "Adaptive": "#00b894"}
    ink, muted = "#222222", "#666666"
    plt.rcParams.update({"font.size": 7, "font.family": "serif", "mathtext.fontset": "stix",
                         "axes.edgecolor": muted, "axes.linewidth": 0.6, "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.85), constrained_layout=True)
    tt = np.arange(cfg.MAX_STEPS) * cfg.DT

    R0 = euler_to_rot(0, 0, np.deg2rad(150))
    for name, ctrl in (("Fixed-depth", fixed_ctrl(use_depth_est=True)), ("Averaged", averaged())):
        ax[0].plot(tt, rollout(ctrl, R0, cfg.DESIRED_POS, cfg.MAX_STEPS)[0], color=C[name], lw=1.4)
    ax[0].text(2.3, 1.30, r"$L_s(\mathbf{s},\hat{\mathbf{Z}})$", color=ink)
    ax[0].text(3.7, 0.49, "Averaged", color=ink)
    ax[0].set(xlabel="Time (s)", ylabel="Mean point depth (m)", xlim=(0, 10), ylim=(0.4, 1.5))
    ax[0].set_title(r"(a) Yaw $150^\circ$", fontsize=7.5)

    t0 = cfg.DESIRED_POS + np.array([0.08, -0.05, -0.10])
    runs = (("Fixed-depth", fixed_ctrl(use_depth_est=True), "-", r"$L_s(\mathbf{s},\hat{\mathbf{Z}})$"),
            ("Averaged", averaged(), "-", "Averaged"),
            ("Adaptive", adaptive_ctrl(), "-", "Averaged + EKF"))
    for name, ctrl, ls, label in runs:
        e = rollout(ctrl, np.eye(3), t0, cfg.MAX_STEPS, alpha=0.5)[1] * cfg.FX
        ax[1].semilogy(tt, np.sqrt(np.sum(e ** 2, axis=1) / 4), color=C[name], ls=ls, lw=1.4, label=label)
    ax[1].axhline(cfg.CONV_RMSE_PX, color=muted, lw=0.7, ls=":")
    ax[1].set(xlabel="Time (s)", ylabel="Pixel RMSE (px)", xlim=(0, 10), ylim=(0.05, 400))
    ax[1].set_title(r"(b) Depth scale $\alpha=0.5$", fontsize=7.5)
    ax[1].legend(frameon=False, fontsize=6, loc="upper right", handlelength=1.2, labelspacing=0.2,
                 borderaxespad=0.1)

    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(True, color="#e4e4e4", lw=0.4)
        a.minorticks_off()
        a.tick_params(width=0.6, length=2.5, colors=ink)
    out = ROOT_DIR / "results"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "classical_analysis.pdf")
    fig.savefig(out / "classical_analysis.png", dpi=300)
    print(f"\nFigure: {out / 'classical_analysis.pdf'} (+ .png)")


if __name__ == "__main__":
    verify_pure_rotation()
    verify_depth_rates()
    verify_noise()
    make_figure()
