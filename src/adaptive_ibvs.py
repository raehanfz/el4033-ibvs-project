import sys
from pathlib import Path
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config as cfg
from src.env import IBVSEnv
from src.classical_ibvs import interaction_matrix, scale_twist


def init_ekf_state(
    s_norm: np.ndarray,
    depths_init: np.ndarray,
    sigma_px: float = 5.0,
    rel_std0: float = 1.0,
    q_zeta: float = 2e-3,
    z_bounds: tuple[float, float] = (0.10, 10.0),
) -> dict:
    """
    Create the initial per-point inverse-depth EKF state dict for 4 corners.
    Each corner tracks [x, y, zeta] where zeta = 1 / Z.

    Inputs:
      s_norm: np.ndarray of shape (8,), normalized coordinates [x1, y1, ..., x4, y4].
      depths_init: np.ndarray of shape (4,), initial depth guesses (m).
      sigma_px: float, assumed pixel measurement noise std.
      rel_std0: float, initial relative std of zeta.
      q_zeta: float, process noise std for zeta per step (1/m).
      z_bounds: tuple[float, float], min and max allowed depth (m).
    Output:
      ekf: dict holding state (4, 3), P (4, 3, 3), v_prev, R, Q, zeta_min, zeta_max.
    """
    zeta_min = 1.0 / z_bounds[1]
    zeta_max = 1.0 / z_bounds[0]
    R = np.diag([(sigma_px / cfg.FX) ** 2, (sigma_px / cfg.FY) ** 2])
    Q = np.diag([(0.2 / cfg.FX) ** 2, (0.2 / cfg.FY) ** 2, q_zeta ** 2])

    zeta0 = np.clip(1.0 / depths_init, zeta_min, zeta_max)
    state = np.column_stack([s_norm[0::2], s_norm[1::2], zeta0])
    P = np.zeros((4, 3, 3), dtype=np.float64)
    P[:, :2, :2] = R
    P[:, 2, 2] = (rel_std0 * zeta0) ** 2

    return {
        "state": state,
        "P": P,
        "v_prev": np.zeros(6, dtype=np.float64),
        "R": R,
        "Q": Q,
        "zeta_min": zeta_min,
        "zeta_max": zeta_max,
    }


def update_ekf_state(ekf: dict, s_norm: np.ndarray) -> np.ndarray:
    """
    Run one Euler predict and measurement update step for all 4 corner EKFs.
    Updates ekf["state"] and ekf["P"] in place using the previous saturated twist.

    Inputs:
      ekf: dict created by init_ekf_state.
      s_norm: np.ndarray of shape (8,), observed normalized features.
    Output:
      depths_est: np.ndarray of shape (4,), estimated depths Z = 1 / zeta (m).
    """
    state = ekf["state"]
    P = ekf["P"]
    x, y, zeta = state.T
    vx, vy, vz, wx, wy, wz = ekf["v_prev"]

    # Continuous-time inverse-depth dynamics and Jacobian F = I + dt * J
    f = np.column_stack([
        (x * vz - vx) * zeta + x * y * wx - (1.0 + x ** 2) * wy + y * wz,
        (y * vz - vy) * zeta + (1.0 + y ** 2) * wx - x * y * wy - x * wz,
        vz * zeta ** 2 + (y * wx - x * wy) * zeta,
    ])
    J = np.zeros((4, 3, 3), dtype=np.float64)
    J[:, 0, 0] = vz * zeta + y * wx - 2.0 * x * wy
    J[:, 0, 1] = x * wx + wz
    J[:, 0, 2] = x * vz - vx
    J[:, 1, 0] = -y * wy - wz
    J[:, 1, 1] = vz * zeta + 2.0 * y * wx - x * wy
    J[:, 1, 2] = y * vz - vy
    J[:, 2, 0] = -wy * zeta
    J[:, 2, 1] = wx * zeta
    J[:, 2, 2] = 2.0 * vz * zeta + y * wx - x * wy

    # EKF prediction and Kalman measurement update
    F = np.eye(3) + cfg.DT * J
    state = state + cfg.DT * f
    P = F @ P @ F.transpose(0, 2, 1) + ekf["Q"]

    S = P[:, :2, :2] + ekf["R"]
    K = P[:, :, :2] @ np.linalg.inv(S)
    innov = s_norm.reshape(4, 2) - state[:, :2]
    state = state + np.einsum("nij,nj->ni", K, innov)
    P = P - K @ P[:, :2, :]

    # Clamp inverse depth to physical bounds and update state in place
    state[:, 2] = np.clip(state[:, 2], ekf["zeta_min"], ekf["zeta_max"])
    ekf["state"] = state
    ekf["P"] = 0.5 * (P + P.transpose(0, 2, 1))
    return 1.0 / state[:, 2]


def adaptive_ibvs(
    obs: dict,
    ekf: dict | None = None,
    lam: float = 1.0,
    use_observer: bool = True,
    uniform_saturation: bool = True,
    sigma_px: float = 5.0,
    rel_std0: float = 1.0,
    q_zeta: float = 2e-3,
    z_bounds: tuple[float, float] = (0.10, 10.0),
) -> tuple[np.ndarray, dict | None]:
    """
    Compute adaptive IBVS twist with L_hat = 0.5 * (L_s(s, Z_hat) + L_s(s*, Z*)).
    When use_observer is True, estimates depth online with an inverse-depth EKF.

    Inputs:
      obs: dict with "s_norm" (8,), "s_star_norm" (8,), and "depths_est" (4,).
      ekf: dict or None, pass None on the first step of an episode.
      lam: float, proportional gain lambda.
      use_observer: bool, enable inverse-depth EKF observer.
      uniform_saturation: bool, scale twist with scale_twist before returning.
    Outputs:
      v_c: np.ndarray of shape (6,), camera twist [vx, vy, vz, wx, wy, wz].
      ekf: dict or None, updated observer state to pass into the next step.
    """
    s = obs["s_norm"]
    s_star = obs["s_star_norm"]

    # Estimate or read corner depths, then average current and desired Jacobians
    if use_observer:
        if ekf is None:
            ekf = init_ekf_state(s, obs["depths_est"], sigma_px, rel_std0, q_zeta, z_bounds)
            Z = 1.0 / ekf["state"][:, 2]
        else:
            Z = update_ekf_state(ekf, s)
    else:
        Z = obs["depths_est"]

    L_hat = 0.5 * (interaction_matrix(s, Z) + interaction_matrix(s_star, cfg.Z_STAR))
    v_c = -float(lam) * np.linalg.pinv(L_hat) @ (s - s_star)

    if uniform_saturation:
        v_c = scale_twist(v_c)

    if use_observer and ekf is not None:
        ekf["v_prev"] = IBVSEnv.saturate_twist(v_c)

    return v_c, ekf


if __name__ == "__main__":
    env = IBVSEnv(seed=0)
    pos, rot = env.sample_valid_pose()

    for name, use_obs in (("Averaged", False), ("Averaged + observer", True)):
        obs = env.reset(pos=pos, rot=rot, depth_scale=0.5)
        ekf = None
        done = False
        while not done:
            v_c, ekf = adaptive_ibvs(obs, ekf=ekf, use_observer=use_obs)
            obs, done, info = env.step(v_c)
        print(
            f"{name:20s} {info['status']:10s} t={info['time']:.2f}s "
            f"RMSE={info['rmse_px']:.2f}px path={info['path_length']:.3f}m"
        )
