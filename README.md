# FlashMimic

**Fast Single-GPU Model-Free Whole-Body Humanoid Motion Tracking and Unitree G1 Deployment**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%E2%80%933.13-green.svg)](pyproject.toml)
[![Robot](https://img.shields.io/badge/Robot-Unitree_G1_29DoF-orange.svg)](docs/DEPLOYMENT_G1.md)

FlashMimic is a standalone, single-GPU, model-free off-policy reinforcement learning framework for whole-body humanoid motion tracking on the **29-DoF Unitree G1**. It achieves **94.6–95.2% native strict tracking success on BONES-SEED (129,488 clips)** and **zero-mocap real-time 50 Hz Sim2Real deployment** from **pure onboard proprioception** in **< 2–3 hours on a single GPU**.

---

## Key Highlights

- **Single-GPU Speed & Simplicity**: Zero-MPS single-process dual-stream overlap (`SingleProcessFlashSACRunner`), CUDA-graphed MJWarp stepping & observation assembly (`StepGraph` + `ObsGraph`), fused 1-pass Triton 3-step replay + mirror augmentation, and lossless `FastLearner` ops (frozen critic in actor pass, half-batch critic predictor, zero-atomic fused Triton 4-channel Vector-C51 loss + analytical backward, device-table Triton row renormalization & Polyak/EMA lerp). All proven lossless optimizations are **enabled by default** — zero cryptic environment variables required.
- **Pure Onboard Proprioception (Zero Mocap)**: The 1749-D actor consumes only onboard pelvis IMU orientation/angular velocity, joint encoders, action history, and future reference frames (no linear velocity, no root height, no motion capture). Training uses an asymmetric 2043-D critic with 4-frame Contact-Shock History (CSH) and Full Domain Randomization + 6-DOF push perturbations.
- **Core Algorithmic Stack**:
  - **SimBaV2 Hyperspherical ResRMS-1024×3 Actor** (zero BatchNorm; exact train/eval parity)
  - **4-Channel Vector-C51 Distributional Critic** (`201` atoms, decoupled tracking/smoothness/contact/regularization channels)
  - **SIR-PER** (Sampled Importance Resampling prioritized replay with importance-sampling weight correction)
  - **Reference-Residual + Soft-Knee + Velocity Feedforward (VFF)** action decoding (`g0=2.25`, `g1=4.5`, `τ=0.0637 s`)
  - **Late-Window Δ²a Smoothness Ramp** (75%→100% training window) for hardware-friendly joint acceleration & torque spectra
- **Drop-In Unitree G1 29-DoF Deployment**: Static `[1, 1749] -> [1, 29]` ONNX exporter with fused frozen Welford normalizer (`<1e-5` PyTorch↔ONNX parity), standalone zero-trust CPU MuJoCo Sim2Sim 4-gate verifier (`<1 ms` CPU inference latency), 50 Hz telemetry/FFT PSD analyzer, and zero-dependency C++17 `unitree_rl_lab` FSM adapter.

---

## Verified Single-GPU Results (`1×H200`)

All models below share the exact 1749-D pure-proprioceptive actor, 2043-D CSH critic, Full DR + 6-DOF push, and constant `γ=0.96`. Evaluations follow standardized GMT protocols (with train/eval physics engines clearly separated in each table below):
- **BONES-129k** (`intersection_129488`, 129,488 clips): Unified (`Uni`, SuperMimic failure threshold) and Native Strict (`Nat`) tracking success, pelvis-local `MPJPE-L`, `PCK@50`, and mean pelvis `Drift`.
- **LAFAN-862** (862 held-out clips): Strict & SuperMimic (`SM`) pass counts.
- **MQ36** (36-clip motion-quality suite): Pass count and mean 30 Hz joint jerk (`Jerk30`).

### Official PyPI Runtime End-to-End Verification (`unilab==1.7.0` / `unisim-core==2.11.1` / `MJWarp 4.1.0`)

Installed cleanly from **100% official PyPI** (`uv sync --extra mjwarp`, zero external git forks) and trained end-to-end from scratch via `flashmimic-train` on `1×H200` (`3072` envs / `12288` batch, `seed=42`, `0` NaN, `0` MJWarp overflow, `0` CUDA-Graph recaptures, `rc=0` clean exit):

| Config | Train Engine | Eval Engine | Steps | Pure Train (`1×H200`) | Throughput (`ms/it` / `FPS`) | Weights | BONES `Uni` (%) | BONES `Nat` (%) | `MPJPE-L` (mm) | `PCK@50` (%) | `Drift` (mm) | LAFAN Strict / SM (`/862`) | `common509` | ONNX Gate 1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`flashmimic_w30.yaml`](configs/flashmimic_w30.yaml) | `v170` (`s42`) | `v170` | 50k | **25.9 min** (`0.43h`) | **31.0 ms/it** (`98.9k FPS`) | EMA | **99.55** | **90.26** | **23.98** | **87.65** | **83.97** | **405 / 740** | **509/509** | `4.17e-6` |
| [`flashmimic_w30.yaml`](configs/flashmimic_w30.yaml) | `v170` (`s42`) | `v1510` *(paired)* | 50k | 25.9 min (`0.43h`) | 31.0 ms/it (`98.9k FPS`) | EMA | 99.54 | 90.24 | 23.97 | 87.64 | 83.96 | — | — | `4.17e-6` |
| [`flashmimic_w30.yaml`](configs/flashmimic_w30.yaml) | `v170` (`s42`) | `v170` | 50k | 25.9 min (`0.43h`) | 31.0 ms/it (`98.9k FPS`) | SWA | 99.47 | 89.26 | 25.35 | 85.42 | 105.07 | 387 / 741 | 509/509 | `4.13e-6` |

### Reference Multi-Seed Wall-Clock Pareto Curve (Earlier `v1510` / `v161` Engines, Frozen `v1510` Eval)

| Config | Engine | Steps | Pure Train (`1×H200`) | Weights | BONES `Uni` (%) | BONES `Nat` (%) | `MPJPE-L` (mm) | `PCK@50` (%) | `Drift` (mm) | LAFAN Strict / SM (`/862`) | MQ36 / `Jerk30` (`m/s³`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`flashmimic_w30.yaml`](configs/flashmimic_w30.yaml) | `v1510` (`n=3`) | 50k | 29.0 min (`0.48h`) | EMA | 99.59 ± 0.01 | 90.23 ± 0.07 | 23.98 ± 0.25 | 87.34 | 83.6 ± 1.3 | 358.2 / 747.0 | 22.3 / 241.0 |
| [`flashmimic_w90.yaml`](configs/flashmimic_w90.yaml) | `v1510` (`n=3`) | 145k | 83.2 min (`1.39h`) | EMA / SWA | 99.80 / 99.80 | 93.98 / 94.06 | 20.88 / 20.63 | 91.23 / 91.57 | 63.0 / 58.7 | 438.9 / 772.7 | 27.7 / 226.8 |
| [`flashmimic_w120.yaml`](configs/flashmimic_w120.yaml) *(default)* | `v1510` (`n=3`) | 190k | 109.7 min (`1.83h`) | EMA / SWA | 99.82 / 99.83 | 94.49 / 94.61 | 20.20 / 19.91 | 91.92 / 92.28 | 60.0 / 56.0 | 440.9 / 780.3 | 30.0 / 222.5 |
| [`flashmimic_w120.yaml`](configs/flashmimic_w120.yaml) *(fast engine)* | `v161` (`n=2`) | 215k | 113.5 min (`1.89h`) | EMA / SWA | 99.82 / 99.82 | 94.66 / 94.80 | 19.86 / 19.59 | 92.28 / 92.59 | 58.1 / 54.9 | 446.7 / 780.5 | 29.5 / 223.8 |
| [`flashmimic_w180.yaml`](configs/flashmimic_w180.yaml) *(ceiling)* | `v161` (`n=2`) | 350k | 183.8 min (`3.06h`) | EMA / SWA | 99.83 / 99.83 | **95.14 / 95.16** | **19.22** / 19.53 | **92.98** / 92.70 | 54.2 / **52.5** | **454.7 / 781.2** | 29.0 / **219.9** |

> **Engine & protocol note**: The repository defaults to **official PyPI `unilab==1.7.0` + `unisim-core==2.11.1` + `mujoco-warp==4.1.0`** (`v170`, `~31.0 ms/it` on `1×H200`, zero external git forks). The multi-seed Pareto table above records the earlier reference `v1510` (`unilab==1.5.10 / MJWarp 3.11.0`, `34.5 ms/it`) and `v161` (`MJWarp 4.0.1`, `31.5 ms/it`) campaigns evaluated on the frozen `v1510` physics engine and is kept separate by engine/protocol. See [docs/INSTALLATION.md](docs/INSTALLATION.md).

### Single-Variable Ablations (W90 Anchor, `1×H200`, `v1510`)

| Config | Ablated Component | BONES `Nat` EMA / SWA (%) | `MPJPE-L` EMA / SWA (mm) | `Drift` EMA (mm) |
| :--- | :--- | :---: | :---: | :---: |
| [`flashmimic_w90.yaml`](configs/flashmimic_w90.yaml) | Full FlashMimic (W90, 145k) | 93.98 / 94.06 | 20.88 / 20.63 | 63.0 |
| [`configs/ablations/wo_simbav2.yaml`](configs/ablations/wo_simbav2.yaml) | w/o SimBaV2 hyperspherical norm | 93.83 / 93.97 | 20.69 / 20.54 | 61.2 |
| [`configs/ablations/wo_vecc51.yaml`](configs/ablations/wo_vecc51.yaml) | w/o 4-ch Vector-C51 (scalar C51) | 93.77 / 93.91 | 21.22 / 20.90 | 66.0 |
| [`configs/ablations/wo_sirper.yaml`](configs/ablations/wo_sirper.yaml) | w/o SIR-PER (uniform replay) | 93.87 / 93.99 | 20.99 / 20.92 | 63.6 |
| [`configs/ablations/wo_fastlearner.yaml`](configs/ablations/wo_fastlearner.yaml) | w/o FastLearner (equal wall, 134k) | 93.88 / 94.02 | 20.96 / 20.34 | 64.0 |
| [`configs/ablations/wo_d2a.yaml`](configs/ablations/wo_d2a.yaml) | w/o Late-Window Δ²a ramp | 94.08 / 94.10 | 20.00 / 19.36 | 60.9 *(higher >10 Hz torque/action PSD)* |

---

## Quickstart

### 1. Installation

```bash
git clone https://github.com/caozx1110/FlashMimic.git
cd FlashMimic
uv sync --extra mjwarp
```

Configure Unitree G1 STL meshes and motion dataset paths (see [docs/INSTALLATION.md](docs/INSTALLATION.md) and [docs/DATA_PREPARATION.md](docs/DATA_PREPARATION.md)):

```bash
export FLASHMIMIC_G1_MESH_DIR=/path/to/unitree_g1_meshes        # directory containing pelvis.STL
export FLASHMIMIC_MOTION_MANIFEST=/path/to/motions/manifest.json
```

### 2. Train (Single Command, Single GPU)

```bash
# Default flagship W120 (<2h on 1xH200) — all lossless optimizations ON by default
flashmimic-train \
  --config configs/flashmimic_w120.yaml \
  --motion-manifest "$FLASHMIMIC_MOTION_MANIFEST" \
  --output-dir runs/w120_s42 \
  --seed 42
```

For fast local smoke testing on a smaller GPU (e.g., 24 GB RTX 4090), pass `--max-iterations 100 --num-envs 512` (or `--motion-storage cpu_pinned` for large motion corpora).

### 3. Evaluate (Strict or SuperMimic Protocol + GMT Metrics)

```bash
flashmimic-eval \
  --checkpoint runs/w120_s42/model_190000.pt \
  --manifest /path/to/eval_manifest.json \
  --protocol supermimic \
  --output-dir evals/w120_s42
```

### 4. Export ONNX & Verify Zero-Trust CPU MuJoCo Sim2Sim

```bash
# 1. Export static [1, 1749] -> [1, 29] ONNX + deploy.yaml + Gate 1 parity (<1e-5)
flashmimic-export \
  --checkpoint runs/w120_s42/model_190000.pt \
  --output-dir bundles/w120_g1

# 2. Export 50 Hz binary motion packs (.bin + .npz)
python deploy/export_motion_pack.py \
  --source-manifest /path/to/lafan_manifest.json \
  --output-dir bundles/w120_g1/motions

# 3. Zero-trust CPU MuJoCo Sim2Sim verification (nominal, 45s medley, +73 deg yaw, 3-dir push, CPU latency)
flashmimic-sim2sim \
  --policy-dir bundles/w120_g1 \
  --motion-dir bundles/w120_g1/motions \
  --mesh-dir "$FLASHMIMIC_G1_MESH_DIR" \
  --output-dir bundles/w120_g1/sim2sim_report
```

For Unitree G1 29-DoF onboard C++17 deployment via `unitree_rl_lab`, see [docs/DEPLOYMENT_G1.md](docs/DEPLOYMENT_G1.md) and [deploy/unitree_rl_lab/INTEGRATION.md](deploy/unitree_rl_lab/INTEGRATION.md).

---

## Repository Structure

```text
FlashMimic/
├── configs/                 # Flagship W30/W90/W120/W180 & Table II ablation YAML configs
├── deploy/                  # Zero-trust ONNX export, CPU MuJoCo Sim2Sim, telemetry FFT analyzer, C++17 unitree_rl_lab adapter
├── docs/                    # Installation, data preparation, training/eval, and G1 deployment guides
├── src/flashmimic/
│   ├── algorithms/          # FlashSAC, SimBaV2 ResRMS, 4-ch Vector-C51, SIR-PER, FastLearner, 1-GPU dual-stream runner
│   ├── assets/              # Unitree G1 29-DoF MJCF & scene definitions (STL meshes external)
│   ├── cli/                 # Single-command CLIs (train, eval, export, sim2sim, prepare-data, download-weights)
│   ├── data/                # Motion manifest & global mmap sidecar utilities
│   ├── evaluation/          # Unified evaluation harness, Strict/SuperMimic protocols, GMT metrics
│   └── tasks/               # G1 tracking env, 1749D actor / 2043D CSH critic obs, rewards, DR, StepGraph/ObsGraph
├── tests/                   # Numerical parity, algorithm invariants, deploy contract, and repo hygiene tests
└── weights/                 # Pretrained W120 & W180 registry (SHA-256 manifest & download helper)
```

---

## Documentation

- [Installation Guide](docs/INSTALLATION.md) (100% official PyPI `unilab==1.7.0` + `unisim-core==2.11.1`, zero git forks)
- [Data Preparation Guide](docs/DATA_PREPARATION.md) (BONES-SEED, LAFAN1, custom clips, mmap sidecar)
- [Training & Evaluation Guide](docs/TRAINING_AND_EVAL.md) (single-GPU configs, EMA/SWA, protocols)
- [Unitree G1 Deployment Guide](docs/DEPLOYMENT_G1.md) (ONNX export, Sim2Sim gates, `unitree_rl_lab` C++17 adapter)
- [Pretrained Weights Registry](weights/README.md)

---

## Citation

If you find FlashMimic useful in your research, please cite:

```bibtex
@misc{flashmimic2026,
  title  = {FlashMimic: Fast Single-GPU Model-Free Whole-Body Humanoid Motion Tracking},
  author = {FlashMimic Authors},
  year   = {2026},
  note   = {Preprint / Code release placeholder}
}
```

## License

FlashMimic is released under the [Apache License 2.0](LICENSE). See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for third-party attributions.
