# FlashMimic

**Fast Single-GPU Model-Free Whole-Body Humanoid Motion Tracking and Unitree G1 Deployment**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%E2%80%933.13-green.svg)](pyproject.toml)
[![Robot](https://img.shields.io/badge/Robot-Unitree_G1_29DoF-orange.svg)](docs/DEPLOYMENT_G1.md)

FlashMimic is a standalone, single-GPU, model-free off-policy reinforcement learning framework for whole-body humanoid motion tracking on the **29-DoF Unitree G1**. With **FlashMimic v2** (`src/flashmimic_v2/`, default **`F5 EMA`**), it reaches **96.52% native strict tracking success on BONES-SEED (129,488 clips)**, **9.61 mm MPJPE-L**, and **60.2 mm root drift** in **1.50 hours on a single GPU** — outperforming the differentiable world-model baseline (`PartyMimic P2`, PD-aligned protocol B-PD) with pure onboard proprioception and zero mocap.

---

## FlashMimic v2 (`1.50 h` Single-GPU Pure Model-Free RL)

Two recipe configs share the exact same `src/flashmimic_v2/` engine (`1,749`-D pure onboard proprioceptive actor, `2,043`-D CSH critic, `A1-Lookahead` offsets `[1,2,3,5,8,12,18,26,37,50]`, `v2_dual_ee` reward, `v3` hard-tail sampling, and `c51_per` `alpha_start: 0.25 -> 0.60` curriculum). `src/flashmimic_v2` targets the flat MJWarp/MuJoCo `4.2.0` engine and requires binding `source_core_index` (via `FLASHMIMIC_CORE_INDEX` or `load_config(..., core_index=...)`, verified against `source_core_sha256`), whereas `flashmimic-train` targets official PyPI `unilab==1.7.0` / `mujoco==4.1.0` configs and explicitly refuses to silently drop `flashmimic_v2` settings:

```python
from flashmimic.config import load_config, validate_flashmimic_v2_config
from flashmimic_v2.algo import FlashSAC
from flashmimic_v2.sim import TrainingEngine, model

# Validates schema, source_core_index existence, and source_core_sha256, and propagates
# source_core_index / source_core_sha256 / source_schedule_mode into env.commands.motion.params.
cfg = load_config("configs/flashmimic_v2_f5.yaml", core_index="/path/to/core-v1/index.json")
validate_flashmimic_v2_config(cfg, require_core_index=True)
# Execute on MJWarp/MuJoCo 4.2.0:
# m, drive = model(xml_path, action_cfg)
# world = TrainingEngine(m, drive, ref_tensor, ends_tensor, cfg, fast_env=cfg["flashmimic_v2"]["fast_env"])
# learner = FlashSAC(cfg, critic_dim=2043, direct_mirror=True, fused_add_step=True, fast_pipeline=True, updates_per_env_step=2)
```

1. **Default Best — `F5 EMA`** ([`configs/flashmimic_v2_f5.yaml`](configs/flashmimic_v2_f5.yaml)): Best nominal accuracy, local tracking, BONES/LAFAN pass rates, and OOD stability.
2. **All-Weather / High-C7 Variant — `F6`** ([`configs/flashmimic_v2_f6_robust.yaml`](configs/flashmimic_v2_f6_robust.yaml)): Stronger low-friction stratification (`[16, 0.22, 0.56, 0.85, 1.45]`), wrist-load DR (`[0.25, 0.90]`), and late control-delay curriculum (`0 -> 15%`), pushing composite stress `C7` to `301.0` (`s10 = 310`).

### Same-Protocol Comparison (Frozen `v1510` Protocol B-PD, Dual-Seed Mean)

| Recipe / Baseline | Train (`1×H200`) | BONES `Nat` / `Uni` (%) | `MPJPE-L` (mm) / `PCK@50` (%) | `Drift` (mm) | LAFAN Strict / SM (`/862`) | `C0` / `C2` / `C3` / `C4` / `C5a` / `C6` / **`C7`** | G1 4-Gate (`p50` ms) | ONNX Gate 1 `act` / `phys` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`FlashMimic v2 F5 EMA`** *(default)* | **`1.50 h`** (`269k`) | **`96.52`** / `99.85` | **`9.61`** / `97.72` | **`60.19`** | **`555.0`** / `789.5` | **`566.0`** / `312.0` / **`573.0`** / **`539.5`** / **`529.5`** / `472.0` / `243.5` | **8/8 pass** (`1.27`) | **`2.09e-6`** / `3.81e-6` |
| **`FlashMimic v2 F6 SWA`** *(high-C7)* | **`1.50 h`** (`267k`) | `96.09` / `99.85` | `9.95` / `97.50` | `63.57` | `519.7` / `786.7` | `547.0` / **`335.5`** / `551.5` / `522.5` / `514.5` / `493.5` / **`301.0`** (`s10=310`) | **8/8 pass** (`1.24`) | `3.22e-6` / `4.77e-6` |
| **`FlashMimic v2 F6 EMA`** *(high-C6)* | `1.50 h` (`267k`) | `96.20` / `99.85` | `9.90` / `97.53` | `62.56` | `521.3` / `790.8` | `543.5` / `331.5` / `557.0` / `521.0` / `508.5` / **`499.5`** / `291.5` | **8/8 pass** (`1.23`) | `1.56e-6` / `3.87e-6` |
| *PartyMimic P2 W90 (PD-aligned B-PD)* | `1.50 h` | `96.30` / — | `10.38` / `97.76` | `116.92` | `527.5` / `806.0` | `526.0` / `323.0` / `449.5` / `520.5` / `321.0` / **`534.0`** / `304.5` | — | — |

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
- **Drop-In Unitree G1 29-DoF Deployment**: Static `[1, 1749] -> [1, 29]` ONNX exporter with fused frozen Welford normalizer (`<1e-5` PyTorch↔ONNX parity) and opt-in `--fold-post-norm` (default OFF), standalone zero-trust CPU MuJoCo Sim2Sim verifier (`<1.3 ms` CPU inference latency), 50 Hz telemetry/FFT PSD analyzer, and zero-dependency C++17 `unitree_rl_lab` FSM adapter with synchronized Python/C++17 88 Nm wrist-impact empty-intersection safety guardrails.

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
├── configs/                 # FlashMimic v2 (F5 default, F6 robust), W30/W90/W120/W180 & ablation YAML configs
├── deploy/                  # Zero-trust ONNX export (--fold-post-norm opt-in), CPU MuJoCo Sim2Sim, C++17 unitree_rl_lab adapter
├── docs/                    # Installation, data preparation, training/eval, and G1 deployment guides
├── src/
│   ├── flashmimic/          # Official PyPI FlashSAC stack, SimBaV2 ResRMS, 4-ch Vector-C51, SIR-PER (alpha curriculum), CLI & tasks
│   └── flashmimic_v2/       # Flat MJWarp 4.2.0 training engine (F5 EMA & F6 robust, FastSys-UTD2, v3 sampling)
├── tests/                   # Numerical parity, algorithm invariants, deploy contract, C++17 parity, and repo hygiene tests
└── weights/                 # Pretrained registry (SHA-256 manifest & download helper)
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
