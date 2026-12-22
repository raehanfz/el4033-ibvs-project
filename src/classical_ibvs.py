import sys
from pathlib import Path
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config as cfg
from src.env import IBVSEnv


def interaction_matrix(s_norm: np.ndarray, Z: np.ndarray | float) -> np.ndarray:
    """
    Compute the 8x6 image Jacobian L_s such that ds/dt = L_s(s, Z) @ v_c.

    Inputs:
      s_norm: np.ndarray of shape (8,), normalized coordinates [x1, y1, ..., x4, y4].
      Z: float or np.ndarray of shape (4,), point depths in camera frame (m).
    Output:
      L: np.ndarray of shape (8, 6), stacked interaction matrix with zeta = 1 / Z.
    """
    x = s_norm[0::2]
    y = s_norm[1::2]
    # zeta = 1.0 / np.broadcast_to(np.asarray(Z, dtype=np.float64), x.shape)
    zeta = 1.0 / Z

    # L =
    #   -zeta   0       x*zeta      x*y     -(1+x^2)    y
    #   0       -zeta   y*zeta      1+y^2   -x*y        -x

    # Fill stacked 8x6 image Jacobian rows for x and y coordinates
    L = np.zeros((2 * x.size, 6), dtype=np.float64)
    L[0::2, 0] = -zeta
    L[0::2, 2] = x * zeta
    L[0::2, 3] = x * y
    L[0::2, 4] = -(1.0 + x ** 2)
    L[0::2, 5] = y

    L[1::2, 1] = -zeta
    L[1::2, 2] = y * zeta
    L[1::2, 3] = 1.0 + y ** 2
    L[1::2, 4] = -x * y
    L[1::2, 5] = -x
    return L


def scale_twist(v_c: np.ndarray) -> np.ndarray:
    """
    Scale the 6D twist by one shared factor so |v| <= V_MAX and |w| <= OMEGA_MAX.
    Keeping one factor preserves translation-rotation coupling.

    Input:
      v_c: np.ndarray of shape (6,), raw camera twist [vx, vy, vz, wx, wy, wz].
    Output:
      v_scaled: np.ndarray of shape (6,), uniformly scaled camera twist.
    """
    v_norm = max(float(np.linalg.norm(v_c[:3])), 1e-12)
    w_norm = max(float(np.linalg.norm(v_c[3:])), 1e-12)
    return v_c * min(1.0, cfg.V_MAX / v_norm, cfg.OMEGA_MAX / w_norm)


def fixed_depth_ibvs(
    obs: dict,
    lam: float = 1.0,
    z_hat: float = cfg.Z_STAR,
    use_depth_est: bool = False,
) -> np.ndarray:
    """
    Compute classical IBVS twist using v_c = -lam * pinv(L_s(s, Z_hat)) @ (s - s*).
    Uses constant z_hat when use_depth_est is False, or obs["depths_est"] when True.

    Inputs:
      obs: dict containing "s_norm" (8,), "s_star_norm" (8,), and "depths_est" (4,).
      lam: float, proportional gain lambda.
      z_hat: float, constant depth guess (m) when use_depth_est is False.
      use_depth_est: bool, whether to read obs["depths_est"].
    Output:
      v_c: np.ndarray of shape (6,), camera twist [vx, vy, vz, wx, wy, wz].
    """
    # Compute proportional control law v_c = -lam * L_hat^+ * (s - s*)
    Z = obs["depths_est"] if use_depth_est else z_hat
    L_hat = interaction_matrix(obs["s_norm"], Z)
    error = obs["s_norm"] - obs["s_star_norm"]
    return -float(lam) * np.linalg.pinv(L_hat) @ error


if __name__ == "__main__":
    env = IBVSEnv(seed=0)
    pos, rot = env.sample_valid_pose()
    s0, _, Z0 = env.project_points(rot, pos)
    L_num = np.empty((8, 6))
    h = 1e-6
    for j in range(6):
        dv = np.eye(6)[j]
        sp = env.project_points(*env.integrate_rk4(rot, pos, dv, h))[0]
        sm = env.project_points(*env.integrate_rk4(rot, pos, -dv, h))[0]
        L_num[:, j] = (sp - sm) / (2 * h)
    err = np.abs(L_num - interaction_matrix(s0, Z0)).max()
    print(f"Max |L_analitik - L_numerik| = {err:.2e}")
    assert err < 1e-6

    for name, use_est in (("Fixed (Z*)", False), ("Fixed (depths_est)", True)):
        obs = env.reset(pos=pos, rot=rot, depth_scale=0.5)
        done = False
        while not done:
            v_c = fixed_depth_ibvs(obs, use_depth_est=use_est)
            obs, done, info = env.step(v_c)
        print(
            f"{name:20s} {info['status']:10s} t={info['time']:.2f}s "
            f"RMSE={info['rmse_px']:.2f}px path={info['path_length']:.3f}m"
        )
