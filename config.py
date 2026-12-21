import numpy as np

# Camera Intrinsics (Ideal Pinhole)
IMG_WIDTH = 640
IMG_HEIGHT = 480
FX = 600.0
FY = 600.0
CX = 320.0
CY = 240.0
FOV_MARGIN = 20.0  # Safe margin at t=0 (px)

# Target Geometry (World Frame, planar 0.2m x 0.2m)
TARGET_POINTS_3D = np.array([
    [-0.1, -0.1, 0.0],
    [ 0.1, -0.1, 0.0],
    [ 0.1,  0.1, 0.0],
    [-0.1,  0.1, 0.0],
], dtype=np.float64)  # shape: (4, 3)

# Desired Camera Pose (Relative to Target)
Z_STAR = 0.60  # Reference depth (m)
DESIRED_POS = np.array([0.0, 0.0, -Z_STAR], dtype=np.float64)
DESIRED_ROT = np.eye(3, dtype=np.float64)

# Simulation & Actuator Limits
DT = 0.02          # 50 Hz
T_MAX = 10.0       # seconds (500 steps)
MAX_STEPS = int(T_MAX / DT)
V_MAX = 0.5        # max linear velocity (m/s)
OMEGA_MAX = 1.0    # max angular velocity (rad/s)

# topping Criteria
CONV_RMSE_PX = 2.0
CONV_HOLD_STEPS = 5
MIN_DEPTH_COLLISION = 0.05  # m