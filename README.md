# EL4033 Robotics Project: Eye-in-Hand Image-Based Visual Servoing (IBVS)

Classical, Adaptive, and Neural Image-Based Visual Servoing under Depth Uncertainty and Large Optical-Axis Rotations.

## 1. Environment Setup

Requires Python 3.10+.

```bash
# Clone repo
git clone https://github.com/raehanfz/el4033-ibvs-project.git
cd el4033-ibvs-project

# Create & activate virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## 2. Project Structure

- `config.py` — Camera intrinsics, workspace limits, target geometry, and simulation parameters.
- `src/` — Core environment and controller modules (`env.py`, `classical_ibvs.py`, `adaptive_ibvs.py`, `neural_ibvs.py`).
- `scripts/` — Training, demo, analysis, and benchmarking scripts.
- `models/` — Saved PyTorch checkpoints (`neural_ibvs_best.pt`, `neural_ibvs_gc.pt`) and parameter summaries.
- `results/` — Generated benchmark CSVs, training histories, and evaluation figures.

## 3. Configuration

All global simulation, camera, and controller parameters are centralized in `config.py`:
- **Camera intrinsics & image bounds**: focal lengths (`FX`, `FY`), principal point (`CX`, `CY`), and resolution (`IMG_W`, `IMG_H`).
- **Target & desired pose**: 3D planar target corner coordinates (`TARGET_POINTS`) and desired camera pose (`DESIRED_POS`, `Z_STAR`).
- **Velocity & safety limits**: maximum linear/angular velocities (`V_MAX`, `OMEGA_MAX`) and minimum collision depth (`MIN_DEPTH_COLLISION`).
- **Simulation & convergence**: integration step (`DT`), max episode steps (`MAX_STEPS`), and convergence threshold (`CONV_RMSE_PX`).

Edit `config.py` directly to adjust these defaults, or override controller/experiment settings via CLI flags in `scripts/demo_classical.py`, `scripts/train_neural.py`, and `scripts/benchmark.py`.

## 4. Testing `src` Modules

Each module in `src/` includes a standalone `__main__` self-test. Run them as Python modules from the repository root:

```bash
# Test the 3D/2D IBVS simulation environment
python -m src.env

# Test the Classical IBVS controller
python -m src.classical_ibvs

# Test the Adaptive IBVS controller (online depth estimation)
python -m src.adaptive_ibvs

# Test the Neural IBVS model architecture & inference
python -m src.neural_ibvs
```

## 5. Running Demos & Analysis

```bash
# Run classical or adaptive IBVS demo rollout (fixed, fixed_est, or adaptive)
python scripts/demo_classical.py --method fixed
python scripts/demo_classical.py --method fixed_est
python scripts/demo_classical.py --method adaptive

# Run neural IBVS demo rollout (saves results/neural_demo_rollout.png)
python scripts/demo_neural.py

# Analyze classical IBVS failure modes (camera retreat, depth error, large rotations)
python scripts/analyze_classical.py
```

## 6. Training the Neural IBVS Controller

Train the default feature-space Neural IBVS controller:

```bash
python scripts/train_neural.py
```

Common training options:

```bash
# Train a goal-conditioned model and save to a custom path
python scripts/train_neural.py --goal-conditioned --weights-out models/neural_ibvs_gc.pt

# Custom epochs, batch size, or force CPU
python scripts/train_neural.py --epochs 80 --batch-size 512 --cpu
```

Run `python scripts/train_neural.py --help` to see all available hyperparameters (`--num-samples`, `--hidden-dim`, `--num-res-blocks`, `--lr`, `--noise-prob`, `--max-noise-px`, etc.).

## 7. Running Benchmarks & Reproducing Main Results

Run the multi-scenario benchmark comparing Classical and Neural IBVS:

```bash
python scripts/benchmark.py
```

Useful benchmark options:

```bash
# Include the goal-conditioned checkpoint in the evaluation
python scripts/benchmark.py --include-gc

# Quick test with fewer seeds per scenario
python scripts/benchmark.py --seeds 5

# Regenerate figures from existing results/benchmark_summary.csv without rerunning trials
python scripts/benchmark.py --replot

# Use a custom checkpoint or output directory
python scripts/benchmark.py --weights models/neural_ibvs_best.pt --out-dir results/custom
```

Benchmark outputs are saved to `results/` (including `benchmark_summary.csv`, `benchmark_trials.csv`, `metric_summary.txt`, and `fig1_*.png` through `fig6_*.png`).
