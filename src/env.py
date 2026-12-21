import sys
from pathlib import Path
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config as cfg


# =============================================================================
# SE(3) & Rotation Utilities
# =============================================================================

def skew(w: np.ndarray) -> np.ndarray:
    """Mengubah vektor 3D menjadi matriks skew-symmetric [w]_x."""
    wx, wy, wz = w
    return np.array([
        [0.0, -wz,  wy],
        [wz,  0.0, -wx],
        [-wy, wx,  0.0],
    ], dtype=np.float64)


def euler_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Konversi sudut Euler ZYX (radian) ke matriks rotasi 3x3 SO(3)."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)

    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def project_to_so3(R: np.ndarray) -> np.ndarray:
    """Re-ortonormalisasi matriks 3x3 ke SO(3) menggunakan SVD."""
    U, _, Vt = np.linalg.svd(R)
    R_ortho = U @ Vt
    if np.linalg.det(R_ortho) < 0:
        U[:, -1] *= -1
        R_ortho = U @ Vt
    return R_ortho


# =============================================================================
# Main Visual Servoing Environment
# =============================================================================

class IBVSEnv:
    """
    Simulator Eye-in-Hand Image-Based Visual Servoing (IBVS) 6-DOF.
    Konvensi frame:
      - World frame: target planar berada di bidang Z = 0.
      - Camera pose (R_wc, t_wc): orientasi & posisi kamera pada world frame.
      - Camera twist v_c = [vx, vy, vz, wx, wy, wz]: dinyatakan pada camera frame.
    """

    def __init__(
        self,
        pixel_noise_std: float = 0.0,
        depth_scale: float = 1.0,
        seed: int | None = None,
    ):
        self.pixel_noise_std = float(pixel_noise_std)
        self.depth_scale = float(depth_scale)
        self.rng = np.random.default_rng(seed)

        # Hitung fitur target (desired) pada pose referensi
        self.s_star_norm, self.s_star_px, self.depths_star = self.project_points(
            cfg.DESIRED_ROT, cfg.DESIRED_POS
        )

        # State internal
        self.R_wc = cfg.DESIRED_ROT.copy()
        self.t_wc = cfg.DESIRED_POS.copy()
        self.step_count = 0
        self.conv_counter = 0
        self.path_length = 0.0
        self.done = False
        self.status = "running"

    def project_points(
        self, R_wc: np.ndarray, t_wc: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Proyeksi pinhole 3D (world) -> 2D (normalized & pixel).
        P_c = R_wc^T * (P_w - t_wc)
        """
        P_c = (cfg.TARGET_POINTS_3D - t_wc) @ R_wc  # shape: (4, 3)
        X, Y, Z = P_c[:, 0], P_c[:, 1], P_c[:, 2]

        # Hindari pembagian dengan nol jika kamera melewati bidang target
        Z_safe = np.where(np.abs(Z) < 1e-6, 1e-6, Z)
        x = X / Z_safe
        y = Y / Z_safe

        u = cfg.FX * x + cfg.CX
        v = cfg.FY * y + cfg.CY

        s_norm = np.empty(8, dtype=np.float64)
        s_norm[0::2] = x
        s_norm[1::2] = y

        s_px = np.empty(8, dtype=np.float64)
        s_px[0::2] = u
        s_px[1::2] = v

        return s_norm, s_px, Z

    @staticmethod
    def check_in_fov(s_px: np.ndarray, margin: float = 0.0) -> bool:
        """Mengembalikan True jika seluruh 4 titik berada dalam batas layar kamera."""
        u = s_px[0::2]
        v = s_px[1::2]
        in_u = np.all((u >= margin) & (u <= cfg.IMG_WIDTH - margin))
        in_v = np.all((v >= margin) & (v <= cfg.IMG_HEIGHT - margin))
        return bool(in_u and in_v)

    @staticmethod
    def saturate_twist(v_c: np.ndarray) -> np.ndarray:
        """Membatasi norma kecepatan linear (V_MAX) dan sudut (OMEGA_MAX)."""
        v_c = np.asarray(v_c, dtype=np.float64).copy()
        v_lin = v_c[:3]
        w_ang = v_c[3:]

        v_norm = np.linalg.norm(v_lin)
        if v_norm > cfg.V_MAX:
            v_lin *= cfg.V_MAX / v_norm

        w_norm = np.linalg.norm(w_ang)
        if w_norm > cfg.OMEGA_MAX:
            w_ang *= cfg.OMEGA_MAX / w_norm

        return np.concatenate([v_lin, w_ang])

    @staticmethod
    def integrate_rk4(
        R_wc: np.ndarray, t_wc: np.ndarray, v_c: np.ndarray, dt: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Integrasi RK4 pada SE(3) dengan kinematika:
          dt_wc/dt = R_wc @ v_lin
          dR_wc/dt = R_wc @ [w_ang]_x
        """
        v_lin = v_c[:3]
        w_skew = skew(v_c[3:])

        def deriv(R, t):
            return R @ w_skew, R @ v_lin

        k1_R, k1_t = deriv(R_wc, t_wc)
        k2_R, k2_t = deriv(R_wc + 0.5 * dt * k1_R, t_wc + 0.5 * dt * k1_t)
        k3_R, k3_t = deriv(R_wc + 0.5 * dt * k2_R, t_wc + 0.5 * dt * k2_t)
        k4_R, k4_t = deriv(R_wc + dt * k3_R, t_wc + dt * k3_t)

        R_next = R_wc + (dt / 6.0) * (k1_R + 2.0 * k2_R + 2.0 * k3_R + k4_R)
        t_next = t_wc + (dt / 6.0) * (k1_t + 2.0 * k2_t + 2.0 * k3_t + k4_t)

        return project_to_so3(R_next), t_next

    def _build_obs(self) -> dict:
        """Menyusun dictionary observasi (ground-truth + noisy)."""
        s_norm_true, s_px_true, depths_true = self.project_points(self.R_wc, self.t_wc)

        # Injeksi derau Gaussian pada piksel
        if self.pixel_noise_std > 0.0:
            noise_px = self.rng.normal(0.0, self.pixel_noise_std, size=8)
        else:
            noise_px = np.zeros(8, dtype=np.float64)

        s_px_noisy = s_px_true + noise_px
        s_norm_noisy = np.empty(8, dtype=np.float64)
        s_norm_noisy[0::2] = (s_px_noisy[0::2] - cfg.CX) / cfg.FX
        s_norm_noisy[1::2] = (s_px_noisy[1::2] - cfg.CY) / cfg.FY

        # Injeksi galat kedalaman: Z_hat = alpha * Z_true
        depths_est = self.depth_scale * depths_true

        return {
            "s_norm": s_norm_noisy,
            "s_px": s_px_noisy,
            "s_norm_true": s_norm_true,
            "s_px_true": s_px_true,
            "s_star_norm": self.s_star_norm.copy(),
            "s_star_px": self.s_star_px.copy(),
            "depths_true": depths_true,
            "depths_est": depths_est,
            "pos": self.t_wc.copy(),
            "rot": self.R_wc.copy(),
        }

    def reset(
        self,
        pos: np.ndarray | None = None,
        rot: np.ndarray | None = None,
        euler_deg: tuple[float, float, float] | None = None,
        pixel_noise_std: float | None = None,
        depth_scale: float | None = None,
    ) -> dict:
        """Reset simulasi ke pose awal tertentu."""
        if pixel_noise_std is not None:
            self.pixel_noise_std = float(pixel_noise_std)
        if depth_scale is not None:
            self.depth_scale = float(depth_scale)

        self.t_wc = cfg.DESIRED_POS.copy() if pos is None else np.asarray(pos, dtype=np.float64).copy()

        if rot is not None:
            self.R_wc = project_to_so3(np.asarray(rot, dtype=np.float64))
        elif euler_deg is not None:
            r, p, y = np.deg2rad(euler_deg)
            self.R_wc = euler_to_rot(r, p, y)
        else:
            self.R_wc = cfg.DESIRED_ROT.copy()

        self.step_count = 0
        self.conv_counter = 0
        self.path_length = 0.0
        self.done = False
        self.status = "running"

        return self._build_obs()

    def step(self, v_c: np.ndarray) -> tuple[dict, bool, dict]:
        """Maju 1 timestep (DT) dengan perintah kecepatan kamera v_c (6D)."""
        if self.done:
            raise RuntimeError("Episode sudah selesai. Panggil reset() terlebih dahulu.")

        v_applied = self.saturate_twist(v_c)
        t_prev = self.t_wc.copy()

        self.R_wc, self.t_wc = self.integrate_rk4(self.R_wc, self.t_wc, v_applied, cfg.DT)
        self.path_length += float(np.linalg.norm(self.t_wc - t_prev))
        self.step_count += 1

        obs = self._build_obs()

        # Hitung RMSE piksel menggunakan koordinat ground-truth untuk evaluasi adil
        err_px = obs["s_px_true"] - self.s_star_px
        rmse_px = float(np.sqrt(np.mean(err_px[0::2] ** 2 + err_px[1::2] ** 2)))

        # Cek kriteria berhenti
        if np.any(obs["depths_true"] <= cfg.MIN_DEPTH_COLLISION):
            self.done = True
            self.status = "collision"
        elif not self.check_in_fov(obs["s_px_true"], margin=0.0):
            self.done = True
            self.status = "fov_out"
        else:
            if rmse_px < cfg.CONV_RMSE_PX:
                self.conv_counter += 1
            else:
                self.conv_counter = 0

            if self.conv_counter >= cfg.CONV_HOLD_STEPS:
                self.done = True
                self.status = "converged"
            elif self.step_count >= cfg.MAX_STEPS:
                self.done = True
                self.status = "timeout"

        info = {
            "status": self.status,
            "rmse_px": rmse_px,
            "step": self.step_count,
            "time": self.step_count * cfg.DT,
            "path_length": self.path_length,
            "v_c_applied": v_applied,
        }
        return obs, self.done, info

    def sample_valid_pose(
        self,
        dx_range=(-0.25, 0.25),
        dy_range=(-0.25, 0.25),
        dz_range=(-0.20, 0.40),
        roll_deg_range=(-25.0, 25.0),
        pitch_deg_range=(-25.0, 25.0),
        yaw_deg_range=(-45.0, 45.0),
        margin: float = cfg.FOV_MARGIN,
        max_tries: int = 1000,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Utility untuk Anggota 3 & 4: menghasilkan pose acak (pos, rot) yang
        dijamin valid di dalam FoV dengan jarak aman dari target.
        """
        for _ in range(max_tries):
            pos = cfg.DESIRED_POS + np.array([
                self.rng.uniform(*dx_range),
                self.rng.uniform(*dy_range),
                -self.rng.uniform(*dz_range),  # dz positif = menjauh dari target
            ])
            euler = np.deg2rad([
                self.rng.uniform(*roll_deg_range),
                self.rng.uniform(*pitch_deg_range),
                self.rng.uniform(*yaw_deg_range),
            ])
            rot = euler_to_rot(*euler)

            _, s_px, depths = self.project_points(rot, pos)
            if np.all(depths > cfg.MIN_DEPTH_COLLISION + 0.1) and self.check_in_fov(s_px, margin=margin):
                return pos, rot

        raise RuntimeError("Gagal menemukan pose awal valid dalam batas max_tries.")


# =============================================================================
# Quick Self-Test (Jalankan: python src/env.py)
# =============================================================================
if __name__ == "__main__":
    env = IBVSEnv(pixel_noise_std=1.0, depth_scale=1.25, seed=42)
    pos0, rot0 = env.sample_valid_pose()
    obs = env.reset(pos=pos0, rot=rot0)

    print("Initial camera pos:", np.round(obs["pos"], 3))
    print("Initial depths true:", np.round(obs["depths_true"], 3))
    print("Initial depths est :", np.round(obs["depths_est"], 3))
    print("In FoV:", env.check_in_fov(obs["s_px_true"]))

    # Uji 5 langkah gerak maju pelan
    for _ in range(5):
        obs, done, info = env.step(np.array([0.0, 0.0, 0.1, 0.0, 0.0, 0.0]))
    print("After 5 steps ->", info["status"], "| RMSE (px):", round(info["rmse_px"], 2), "| Path (m):", round(info["path_length"], 4))