import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config as cfg


# =============================================================================
# SE(3) Geodesic Oracle Utility
# =============================================================================

def rot_log(R: np.ndarray) -> np.ndarray:
    """
    Lie algebra logarithm map SO(3) -> so(3) as a 3D rotation vector (theta * u).
    Handles small angles and angles near pi numerically stably.
    """
    cos_theta = np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0)
    theta = float(np.arccos(cos_theta))

    if theta < 1e-6:
        # First-order Taylor approximation near identity
        return 0.5 * np.array([
            R[2, 1] - R[1, 2],
            R[0, 2] - R[2, 0],
            R[1, 0] - R[0, 1],
        ], dtype=np.float64)

    if np.pi - theta < 1e-4:
        # Near pi: extract rotation axis from diagonal of (R + I) / 2
        diag = np.clip(0.5 * (np.diag(R) + 1.0), 0.0, 1.0)
        axis = np.sqrt(diag)
        # Resolve signs using off-diagonal elements
        k = int(np.argmax(axis))
        for j in range(3):
            if j != k and (R[k, j] + R[j, k]) < 0.0:
                axis[j] = -axis[j]
        norm = np.linalg.norm(axis)
        if norm > 1e-12:
            axis /= norm
        return theta * axis

    factor = theta / (2.0 * np.sin(theta))
    return factor * np.array([
        R[2, 1] - R[1, 2],
        R[0, 2] - R[2, 0],
        R[1, 0] - R[0, 1],
    ], dtype=np.float64)


def se3_geodesic_oracle(
    R_wc: np.ndarray,
    t_wc: np.ndarray,
    lam_v: float = 2.0,
    lam_w: float = 2.0,
    saturate: bool = True,
) -> np.ndarray:
    """
    Compute the FoV-safe, target-centered SE(3) geodesic (PBVS) camera twist
    v_c* = [v, w] expressed in the current camera frame, driving
    (R_wc, t_wc) -> (R*, t*) without camera retreat or FoV loss.

    Kinematics of the target centroid p_c = -R_wc^T @ t_wc in the camera frame:
        dp_c/dt = -v_lin - w_ang x p_c
    To drive p_c -> p_c* = -R*^T @ t* along a straight line in the camera frame
    while following the shortest SO(3) geodesic rotation:
        w_ang* = lam_w * log(R_wc^T @ R*)^vee
        v_lin* = lam_v * (p_c - p_c*) - w_ang* x p_c
    """
    R_rel = R_wc.T @ cfg.DESIRED_ROT
    w_ang = lam_w * rot_log(R_rel)

    if saturate:
        w_norm = float(np.linalg.norm(w_ang))
        if w_norm > cfg.OMEGA_MAX:
            w_ang = w_ang * (cfg.OMEGA_MAX / w_norm)

    p_c = -(R_wc.T @ t_wc)
    p_star = -(cfg.DESIRED_ROT.T @ cfg.DESIRED_POS)
    v_lin = lam_v * (p_c - p_star) - np.cross(w_ang, p_c)

    if saturate:
        v_norm = float(np.linalg.norm(v_lin))
        if v_norm > cfg.V_MAX:
            v_lin = v_lin * (cfg.V_MAX / v_norm)

    return np.concatenate([v_lin, w_ang]).astype(np.float64)


# =============================================================================
# Feature-Space Neural IBVS Network (Residual MLP)
# =============================================================================

class ResidualBlock(nn.Module):
    """Single-layer residual block with LayerNorm and SiLU activation."""

    def __init__(self, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.linear = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.norm(self.linear(x)))
        out = self.dropout(out)
        return x + out


class NeuralIBVSNet(nn.Module):
    """
    Lightweight Feature-Space Neural IBVS architecture:
        16 -> 256 -> 256 (res) -> 256 (res) -> 6

    Input (16D):  [s_norm - s_star_norm, s_star_norm]
    Output (6D):  normalized camera twist v_c_norm (scaled by [V_MAX, OMEGA_MAX])
    """

    def __init__(
        self,
        in_dim: int = 16,
        hidden_dim: int = 256,
        out_dim: int = 6,
        num_res_blocks: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.num_res_blocks = num_res_blocks

        self.input_layer = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [ResidualBlock(hidden_dim, dropout=dropout) for _ in range(num_res_blocks)]
        )
        self.output_layer = nn.Linear(hidden_dim, out_dim)

        # Buffers for self-contained normalization at inference time
        self.register_buffer("input_mean", torch.zeros(in_dim, dtype=torch.float32))
        self.register_buffer("input_std", torch.ones(in_dim, dtype=torch.float32))
        self.register_buffer(
            "output_scale",
            torch.tensor(
                [cfg.V_MAX, cfg.V_MAX, cfg.V_MAX, cfg.OMEGA_MAX, cfg.OMEGA_MAX, cfg.OMEGA_MAX],
                dtype=torch.float32,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning normalized 6D twist."""
        x_norm = (x - self.input_mean) / self.input_std
        h = self.input_layer(x_norm)
        for block in self.blocks:
            h = block(h)
        return self.output_layer(h)

    def predict_twist(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning physical 6D camera twist [vx, vy, vz, wx, wy, wz]."""
        return self.forward(x) * self.output_scale


def build_feature_vector(s_norm: np.ndarray, s_star_norm: np.ndarray) -> np.ndarray:
    """Construct the 16D input vector [s_norm - s_star_norm, s_star_norm]."""
    return np.concatenate([s_norm - s_star_norm, s_star_norm]).astype(np.float32)


# =============================================================================
# Inference Wrapper (Controller Interface)
# =============================================================================

class NeuralIBVS:
    """
    Inference wrapper for Feature-Space Neural IBVS.
    Matches the controller interface required by scripts/benchmark.py:
        - compute_control(obs: dict) -> np.ndarray of shape (6,)
        - reset() -> None
    """

    def __init__(
        self,
        weights_path: str | Path = "models/neural_ibvs_best.pt",
        device: str = "cpu",
    ):
        self.device = torch.device(device)
        path = Path(weights_path)
        if not path.is_absolute() and not path.exists():
            path = ROOT_DIR / path
        if not path.exists():
            raise FileNotFoundError(
                f"Model weights not found at '{path}'. Run 'python scripts/train.py' first."
            )

        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        arch = checkpoint.get("arch", {})
        self.model = NeuralIBVSNet(
            in_dim=arch.get("in_dim", 16),
            hidden_dim=arch.get("hidden_dim", 256),
            out_dim=arch.get("out_dim", 6),
            num_res_blocks=arch.get("num_res_blocks", 2),
            dropout=0.0,
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.weights_path = path

    def reset(self) -> None:
        """Stateless controller; provided for benchmark interface compatibility."""
        pass

    @torch.no_grad()
    def compute_control(self, obs: dict) -> np.ndarray:
        """Map observed 2D normalized features to 6D camera velocity v_c."""
        feat = build_feature_vector(obs["s_norm"], obs["s_star_norm"])
        x = torch.from_numpy(feat).unsqueeze(0).to(self.device)
        v_c = self.model.predict_twist(x).squeeze(0).cpu().numpy().astype(np.float64)
        return v_c


# =============================================================================
# Quick Smoke Test
# =============================================================================
if __name__ == "__main__":
    net = NeuralIBVSNet()
    n_params = sum(p.numel() for p in net.parameters())
    dummy = torch.zeros(1, 16)
    out = net.predict_twist(dummy)
    print(f"NeuralIBVSNet parameters: {n_params:,} | Output shape: {tuple(out.shape)}")
