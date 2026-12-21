> **NOTICE: SEND THIS TO YOUR LLM**
> Copy and paste this file before asking it to write code, derive equations, or draft report sections.

# Project Context: EL4033 Robotics — Eye-in-Hand Image-Based Visual Servoing (IBVS)

## 1. Project Overview & Hard Constraints
- **Course:** EL4033 Robotics (ITB)
- **Deadline:** Wednesday, 23 December 2026, 23:59 WIB
- **Topic:** Classical vs. Neural Eye-in-Hand Image-Based Visual Servoing (IBVS) under Depth Uncertainty and Large Optical-Axis Rotations.
- **Core Objective:** Control a velocity-controlled 6-DOF eye-in-hand camera to drive 4 planar target feature points in the 2D image plane to their desired pixel locations, comparing **Classical IBVS** (Fixed-Depth Baseline & Adaptive/Average-$L_s$ SotA) against **Deep Learning IBVS** (Feature-Space Neural IBVS).
- **Deliverables:**
  1. **IEEEtran Report (PDF):** English, 2-column, **strict max 10 pages** (including figures, tables, references). Must include a **Contribution Table** (Name & NIM) and a **GenAI Declaration** (mandatory, -50% penalty if omitted).
  2. **Git Repository:** Accessible to lecturers with a complete `README.md` (setup, installation, reproduction instructions; -10% penalty if missing).
  3. **Demo Video:** YouTube link (public/unlisted), **strict max 4 minutes**, linked in the report.

---

## 2. System Details (How the Whole System Works)
To ensure full context of the physical and mathematical problem being simulated:

1. **Eye-in-Hand Camera Setup:**
   A monocular pinhole camera is mounted on the end-effector of a 6-DOF robotic manipulator (*eye-in-hand*). In this simulation, we abstract away joint-level arm dynamics and torque control, modeling the camera as a **velocity-controlled 6-DOF free-flying rigid body** in $SE(3)$. The controller outputs a 6D spatial velocity (*camera twist*) $\mathbf{v}_c = [v_x, v_y, v_z, \omega_x, \omega_y, \omega_z]^T$ expressed in the **camera frame**, which moves the camera in 3D space.

2. **The 4-Point Planar Target:**
   A static, flat square target ($0.20\text{ m} \times 0.20\text{ m}$) lies on the world $Z = 0$ plane centered at the origin. It has 4 ordered corner feature points $P_1, P_2, P_3, P_4$. Because the camera is monocular (2D image sensor), it cannot directly measure the 3D coordinates or exact depth ($Z_i$) of these points—it only observes their 2D projections on the $640 \times 480\text{ px}$ image plane.

3. **Closed-Loop Visual Servoing Task:**
   - **Desired State ($\mathbf{s}^*$):** The target appearance on the camera screen when the camera is at its goal pose ($t^* = [0, 0, -0.60]^T\text{ m}$, facing straight at the target with $R^* = I_3$).
   - **Control Loop:** At each timestep ($\Delta t = 0.02\text{ s}$), the camera projects the 4 target corners onto its 2D image plane to obtain current features $\mathbf{s}$ (corrupted by optional Gaussian pixel noise $\sigma$). The controller compares $\mathbf{s}$ against $\mathbf{s}^*$ and computes the 6D velocity command $\mathbf{v}_c$ to drive the pixel error $\mathbf{e} = \mathbf{s} - \mathbf{s}^* \to \mathbf{0}$.
   - **Hard Field-of-View (FoV) Constraint:** All 4 target points must remain inside the $640 \times 480\text{ px}$ camera screen throughout the entire trajectory. If any point leaves the screen, the camera loses visual tracking and the trial immediately fails (`fov_out`).

4. **Core Challenges Being Investigated:**
   - **Depth Uncertainty ($\Delta Z$):** Classical IBVS relies on the Image Jacobian / Interaction Matrix $L_s(\mathbf{s}, \mathbf{Z})$, which requires knowing the depth $Z_i$ of each point. When the estimated depth $\hat{Z}_i = \alpha Z_i$ is inaccurate, classical IBVS can lose stability, overshoot, or oscillate.
   - **Camera Retreat (Large Optical-Axis Rotations):** When the camera starts with a large rotation around its optical axis ($\theta_z \in [120^\circ, 170^\circ]$), classical IBVS forces the 4 corners to move in straight lines on the 2D image plane. Geometrically, those straight lines shrink toward the image center, tricking the classical controller into thinking the target is too close and commanding a massive backward velocity ($v_z < 0$). The camera retreats violently in 3D space, often causing `fov_out` or `timeout`.
   - **Pixel Detection Noise ($\sigma$):** Pseudo-inverse matrix inversion ($\hat{L}_s^+$) in classical IBVS amplifies sensor pixel noise into velocity chattering.
   - **Deep Learning Motivation:** A Feature-Space Neural IBVS controller trained on $SE(3)$ geodesic oracle velocities learns to map 2D feature coordinates directly to 6D camera velocities without explicit depth estimation or $L_s$ inversion—eliminating camera retreat and improving robustness to depth mismatch and noise.

---

## 3. Repository Structure
```text
Proyek EL4033 Robotika/
├── .gitignore
├── AI.md
├── config.py
├── README.md
├── requirements.txt
├── models/
│   └── neural_ibvs_param.txt
├── results/
│   └── metric_summary.txt
├── scripts/
│   ├── benchmark.py
│   └── train.py
└── src/
    ├── classical_ibvs.py
    ├── env.py
    └── neural_ibvs.py
```

*(Note: All team members use Windows with Python `.venv` in the root directory. Always add `ROOT_DIR` to `sys.path` or run scripts from the root directory via `python scripts/<name>.py`.)*

---

## 4. System Assumptions & Predetermined Constants (`config.py`)
All controllers and scripts MUST import constants from `config.py` so every experiment runs in an identical world:
- **Camera Model:** Ideal pinhole (no lens distortion), 6-DOF velocity-controlled camera (arm dynamics/torques ignored).
- **Intrinsics:** `IMG_WIDTH = 640`, `IMG_HEIGHT = 480`, `FX = 600.0`, `FY = 600.0`, `CX = 320.0`, `CY = 240.0`, `FOV_MARGIN = 20.0`.
- **Target Geometry (`TARGET_POINTS_3D`):** Static planar square ($0.20\text{ m} \times 0.20\text{ m}$) on the world $Z=0$ plane with 4 ordered corners: `[-0.1,-0.1,0], [0.1,-0.1,0], [0.1,0.1,0], [-0.1,0.1,0]`.
- **Desired Pose:** `Z_STAR = 0.60`, `DESIRED_POS = [0.0, 0.0, -0.60]`, `DESIRED_ROT = np.eye(3)`.
- **Simulation & Saturation:** `DT = 0.02` (50 Hz), `T_MAX = 10.0` (`MAX_STEPS = 500`), `V_MAX = 0.5` m/s, `OMEGA_MAX = 1.0` rad/s.
- **Stopping Criteria:**
  - `converged`: Pixel RMSE `< 2.0 px` (`CONV_RMSE_PX`) held for `5` consecutive steps (`CONV_HOLD_STEPS`).
  - `fov_out`: Any of the 4 true feature points leaves `[0, 640] x [0, 480]`.
  - `collision`: Any true point depth `<= 0.05 m` (`MIN_DEPTH_COLLISION`).
  - `timeout`: Reaches `500` steps without converging.

---

## 5. Simulator API Contract (`src/env.py` — ALREADY IMPLEMENTED)
Do NOT modify the core physics of `src/env.py` unless coordinated with Member 1.

### Class: `IBVSEnv(pixel_noise_std=0.0, depth_scale=1.0, seed=None)`
- **Coordinate Convention:**
  - `R_wc` (3x3) and `t_wc` (3,) represent camera orientation and position in the world frame.
  - Camera twist `v_c = [vx, vy, vz, wx, wy, wz]` (shape `(6,)`) is expressed in the **camera frame**.
  - Kinematics integrated via RK4 + SVD projection to $SO(3)$: $\dot{t}_{wc} = R_{wc} v_{\text{lin}}$, $\dot{R}_{wc} = R_{wc} [\omega]_x$.
- **Methods:**
  - `reset(pos=None, rot=None, euler_deg=None, pixel_noise_std=None, depth_scale=None) -> obs`
  - `step(v_c: np.ndarray) -> (obs, done: bool, info: dict)`
  - `project_points(R_wc, t_wc) -> (s_norm, s_px, depths)`
  - `check_in_fov(s_px, margin=0.0) -> bool`
  - `sample_valid_pose(dx_range, dy_range, dz_range, roll_deg_range, pitch_deg_range, yaw_deg_range, margin=20.0) -> (pos, rot)`
- **`obs` Dictionary Keys:**
  - `s_norm` `(8,)`: Noisy normalized image coordinates `[x1, y1, ..., x4, y4]`.
  - `s_px` `(8,)`: Noisy pixel coordinates `[u1, v1, ..., u4, v4]`.
  - `s_norm_true` `(8,)` & `s_px_true` `(8,)`: Ground-truth coordinates (for evaluation only, do NOT feed to controllers during noisy tests).
  - `s_star_norm` `(8,)` & `s_star_px` `(8,)`: Desired target features.
  - `depths_true` `(4,)`: Ground-truth depths $Z_i$.
  - `depths_est` `(4,)`: Biased/uncertain depths `depth_scale * depths_true`.
  - `pos` `(3,)` & `rot` `(3, 3)`: Current camera pose.
- **`info` Dictionary Keys:**
  - `status` (`"running"`, `"converged"`, `"fov_out"`, `"collision"`, `"timeout"`), `rmse_px`, `step`, `time`, `path_length`, `v_c_applied`.

---

## 6. Module Specifications & Team Roles

### Member 1 — System & Environment Lead (Code Done)
- **Code:** `config.py`, `src/env.py` (Done).
- **Report:** Section II (*Problem Formulation & System Modelling*) + System Block Diagram.

### Member 2 — Classical IBVS & Mathematical Analysis Lead
- **File:** `src/classical_ibvs.py`
- **Required Controllers:**
  1. `FixedDepthIBVS(lam=1.0, z_hat=cfg.Z_STAR)`: Computes interaction matrix $L_s(\mathbf{s}, \hat{Z})$ using constant $\hat{Z}$ (or `obs["depths_est"]`), control law $\mathbf{v}_c = -\lambda \hat{L}_s^+ (\mathbf{s} - \mathbf{s}^*)$.
  2. `AdaptiveIBVS(lam=1.0)`: Classical SotA using either Malis-Chaumette averaged interaction matrix $\frac{1}{2}(L_s(\mathbf{s}, \hat{\mathbf{Z}}) + L_s(\mathbf{s}^*, Z^*))$ and/or an online inverse-depth observer $\hat{\zeta}_i = 1/\hat{Z}_i$.
- **Interface:** Both classes should expose `compute_control(obs: dict) -> np.ndarray` returning `v_c` of shape `(6,)` and a `reset()` method (if stateful).
- **Report:** Section III-A (*Classical Methods*) & Section IV (*Mathematical Analysis*: Lyapunov stability $\dot{V} = -\lambda \mathbf{e}^T L_s \hat{L}_s^+ \mathbf{e}$, depth error bounds, geometric explanation of camera retreat, SVD $O(mn^2)$ complexity).

### Member 3 — Deep Learning Lead
- **Files:** `src/neural_ibvs.py` and `scripts/train.py`
- **Architecture (`src/neural_ibvs.py`):**
  - Lightweight Feature-Space Neural IBVS (Residual MLP / ResNet-1D in PyTorch) that maps 16D input `[s_norm, s_star_norm]` (or `[s_norm - s_star_norm, s_star_norm]`) directly to 6D `v_c` without explicit depth estimation.
  - Suggested size: `16 -> 256 -> 256 -> 256 -> 6` with `SiLU` + `LayerNorm` and residual connections (fast CPU training, ~3–5 mins).
  - Must expose an inference wrapper class `NeuralIBVS(weights_path="models/neural_ibvs_best.pt")` with `compute_control(obs: dict) -> np.ndarray` returning `v_c` of shape `(6,)`.
- **Training (`scripts/train.py`):**
  - Generate ~80,000 valid random 3D poses using `IBVSEnv.sample_valid_pose()` covering both nominal poses AND large optical-axis rotations ($\theta_z \in [-170^\circ, 170^\circ]$) and varying depths ($Z \in [0.35, 1.2]\text{ m}$).
  - Compute oracle target twist $\mathbf{v}_c^*$ using shortest $SE(3)$ geodesic velocity (PBVS-like oracle) so the network learns to avoid camera retreat.
  - Train/Val/Test split (80/10/10), `AdamW` optimizer, save best weights to `models/neural_ibvs_best.pt`.
- **Report:** Section III-B (*Deep Learning Approach*: architecture, dataset generation, loss function, training procedure & learning curve).

### Member 4 — Benchmarking & Repository Lead
- **File:** `scripts/benchmark.py`, `results/`, and `README.md`
- **4 Mandatory Benchmark Scenarios (30 random seeds each, identical initial poses across all controllers):**
  1. **Nominal:** $\Delta X, \Delta Y \in [-0.25, 0.25]\text{ m}$, $\Delta Z \in [-0.20, 0.40]\text{ m}$, Roll/Pitch $\in [-25^\circ, 25^\circ]$, Yaw $\in [-45^\circ, 45^\circ]$, $\sigma = 0$, $\alpha = 1.0$.
  2. **Large Optical-Axis Rotation (Camera Retreat):** Yaw $\in [120^\circ, 170^\circ]$ or $[-170^\circ, -120^\circ]$.
  3. **Depth Uncertainty Sweep:** `depth_scale` $\alpha \in \{0.5, 0.75, 1.25, 1.5\}$.
  4. **Pixel Detection Noise:** `pixel_noise_std` $\sigma \in \{0, 1, 3, 5\}\text{ px}$.
- **5 Metrics (Report Mean ± Std):**
  1. Success Rate (%)
  2. Settling Time (s)
  3. Final Pixel RMSE (px)
  4. 3D Camera Path Length (m)
  5. Compute/Inference Time per Step (ms)
- **Outputs:** Save summary CSV to `results/` and publication-ready plots (3D camera trajectories, 2D pixel trajectories, RMSE & velocity vs. time).
- **Report:** Section V (*Experiments & Results*) + complete `README.md` for reproducibility.

### Member 5 — SotA, Synthesis & Media Lead
- **Tasks:** Overleaf `IEEEtran` assembly ($\le 10$ pages), literature review (10–15 IEEE refs: Chaumette & Hutchinson 2006, Malis & Chaumette 2000, De Luca 2008, Bateux 2018, etc.), Abstract, Section I (Intro & SotA), Section VI (Discussion), Section VII (Conclusion), Contribution Table, GenAI Declaration, and YouTube demo video ($\le 4$ min).