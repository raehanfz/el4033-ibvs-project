import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config as cfg
from src.env import IBVSEnv


def rot_log(R: np.ndarray) -> np.ndarray:
    """
    Convert a 3x3 rotation matrix R in SO(3) to its axis-angle vector theta * u.
    Uses first-order Taylor expansion near 0 and diagonal extraction near pi.

    Input:
      R: np.ndarray of shape (3, 3), rotation matrix.
    Output:
      w: np.ndarray of shape (3,), rotation vector (rad).
    """
    
    # Extract the angle from R, guard from FP overshoot
    cos_theta = np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0)
    theta = float(np.arccos(cos_theta))

    # Small-angle handler to prevent general formula from going 0/0 because of theta/sin(0) 
    if theta < 1e-6:
        return 0.5 * np.array([
            R[2, 1] - R[1, 2],
            R[0, 2] - R[2, 0],
            R[1, 0] - R[0, 1],
        ], dtype=np.float64)

    # Near-pi handler to prevent the same but with sin (pi) instead
    if np.pi - theta < 1e-4:
        diag = np.clip(0.5 * (np.diag(R) + 1.0), 0.0, 1.0)
        axis = np.sqrt(diag)
        k = int(np.argmax(axis))
        for j in range(3):
            if j != k and (R[k, j] + R[j, k]) < 0.0:
                axis[j] = -axis[j]
        norm = np.linalg.norm(axis)
        if norm > 1e-12:
            axis /= norm
        return theta * axis

    # General formula to get the rotation vector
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
    desired_rot: np.ndarray | None = None,
    desired_pos: np.ndarray | None = None,
) -> np.ndarray:
    """
    Compute the target-centered SE(3) geodesic twist in the camera frame.
    Sets w = lam_w * log(R_wc^T @ R*) and v = lam_v * (p_c - p_star) - w x p_c.

    Inputs:
      R_wc: np.ndarray of shape (3, 3), camera rotation in world frame.
      t_wc: np.ndarray of shape (3,), camera position in world frame (m).
      lam_v, lam_w: float, linear and angular gains.
      saturate: bool, clip |v| <= V_MAX and |w| <= OMEGA_MAX independently.
      desired_rot, desired_pos: optional goal pose, defaults to config values.
    Output:
      v_c: np.ndarray of shape (6,), expert camera twist [vx, vy, vz, wx, wy, wz].
    """
    R_star = cfg.DESIRED_ROT if desired_rot is None else desired_rot
    t_star = cfg.DESIRED_POS if desired_pos is None else desired_pos

    # Angular velocity along the geodesic in SO(3), saturated to OMEGA_MAX
    w_ang = lam_w * rot_log(R_wc.T @ R_star)
    if saturate:
        w_norm = float(np.linalg.norm(w_ang))
        if w_norm > cfg.OMEGA_MAX:
            w_ang = w_ang * (cfg.OMEGA_MAX / w_norm)

    # Target-centered linear velocity compensating for camera rotation
    p_c = -(R_wc.T @ t_wc)
    p_star = -(R_star.T @ t_star)
    v_lin = lam_v * (p_c - p_star) - np.cross(w_ang, p_c)

    if saturate:
        v_norm = float(np.linalg.norm(v_lin))
        if v_norm > cfg.V_MAX:
            v_lin = v_lin * (cfg.V_MAX / v_norm)

    return np.concatenate([v_lin, w_ang]).astype(np.float64)


class ResidualBlock(nn.Module):
    """Residual linear block with LayerNorm and SiLU activation."""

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
    Residual MLP mapping 16D normalized features to a 6D camera twist.
    Normalizes input and rescales output with stored buffers.

    Input:
      x: torch.Tensor of shape (B, 16), [s_norm - s_star_norm, s_star_norm].
    Output:
      v_c: torch.Tensor of shape (B, 6), normalized or physical camera twist.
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
        x_norm = (x - self.input_mean) / self.input_std
        h = self.input_layer(x_norm)
        for block in self.blocks:
            h = block(h)
        return self.output_layer(h)

    def predict_twist(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x) * self.output_scale


def build_feature_vector(s_norm: np.ndarray, s_star_norm: np.ndarray) -> np.ndarray:
    """
    Build the 16D network input [s_norm - s_star_norm, s_star_norm].

    Inputs:
      s_norm, s_star_norm: np.ndarray of shape (8,), normalized coordinates.
    Output:
      feat: np.ndarray of shape (16,), float32 feature vector.
    """
    return np.concatenate([s_norm - s_star_norm, s_star_norm]).astype(np.float32)


def load_neural_model(
    weights_path: str | Path = "models/neural_ibvs_best.pt",
    device: str = "cpu",
) -> tuple[NeuralIBVSNet, torch.device]:
    """
    Load a trained NeuralIBVSNet checkpoint onto the given device in eval mode.

    Inputs:
      weights_path: str or Path, checkpoint file path.
      device: str, torch device string such as "cpu" or "cuda".
    Outputs:
      model: NeuralIBVSNet ready for inference.
      dev: torch.device where model parameters reside.
    """
    # Resolve relative paths against the repository root
    dev = torch.device(device)
    path = Path(weights_path)
    if not path.is_absolute() and not path.exists():
        path = ROOT_DIR / path
    if not path.exists():
        raise FileNotFoundError(
            f"Model weights not found at '{path}'. Run 'python scripts/train_neural.py' first."
        )

    # Reconstruct architecture from checkpoint metadata and load weights
    checkpoint = torch.load(path, map_location=dev, weights_only=True)
    arch = checkpoint.get("arch", {})
    model = NeuralIBVSNet(
        in_dim=arch.get("in_dim", 16),
        hidden_dim=arch.get("hidden_dim", 256),
        out_dim=arch.get("out_dim", 6),
        num_res_blocks=arch.get("num_res_blocks", 2),
        dropout=0.0,
    ).to(dev)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, dev


@torch.no_grad()
def neural_ibvs(
    obs: dict,
    model: NeuralIBVSNet,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """
    Compute the 6D camera twist from 2D normalized features using a trained model.

    Inputs:
      obs: dict containing "s_norm" (8,) and "s_star_norm" (8,).
      model: NeuralIBVSNet returned by load_neural_model.
      device: torch.device or str matching the model device.
    Output:
      v_c: np.ndarray of shape (6,), physical camera twist [vx, vy, vz, wx, wy, wz].
    """
    feat = build_feature_vector(obs["s_norm"], obs["s_star_norm"])
    x = torch.from_numpy(feat).unsqueeze(0).to(device)
    return model.predict_twist(x).squeeze(0).cpu().numpy().astype(np.float64)


if __name__ == "__main__":
    net = NeuralIBVSNet()
    n_params = sum(p.numel() for p in net.parameters())
    out = net.predict_twist(torch.zeros(1, 16))
    print(f"NeuralIBVSNet parameters: {n_params:,} | Output shape: {tuple(out.shape)}")
