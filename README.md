# FlashMimic: Single-GPU Model-Free General Whole-Body Tracking for Humanoids

[![Project Page](https://img.shields.io/badge/Project_Page-flashmimic.caozx.site-0ea5e9.svg)](https://flashmimic.caozx.site)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%E2%80%933.13-green.svg)](pyproject.toml)
[![UniLab](https://img.shields.io/badge/UniLab-1.7.0_TorchEnv_Direct-blueviolet.svg)](pyproject.toml)
[![Robots](https://img.shields.io/badge/Robots-G1_29DoF_%7C_T800_25DoF-orange.svg)](configs/)

**Official Project Page**: [https://flashmimic.caozx.site](https://flashmimic.caozx.site)

**FlashMimic** is a single-GPU, pure model-free whole-body humanoid motion tracking framework built on **UniLab `TorchEnv` (Direct mode)** (`unilab==1.7.0`, `unisim-core==2.11.1`, `mujoco>=4.1.0,<4.3`, `mujoco-warp>=4.1.0,<4.3`). Trained on the BONES-SEED motion library (`129,785` official filtered store entries in `src/flashmimic/data/motion_store.py`, corresponding to `129,488` eligible training/evaluation clips after excluding 297 ineligible/short clips) with pure onboard proprioception and zero motion capture, **FlashMimic (EMA)** reaches **96.52% native strict tracking success on the full BONES-SEED evaluation corpus**, **9.61 mm MPJPE-L**, and **60.19 mm root drift** in **1.50 hours on a single H200 GPU**, and reaches matching single-GPU `267,840`-update parity on **24–48 GB** GPUs (**RTX 4090 24 GB / 48 GB**, **NVIDIA L40S 45 GB**) in **4.32–5.27 hours** via host-pinned UVA motion tables.

---

## Core Capabilities

- **Single-GPU Model-Free Whole-Body Tracking (`1.50 h` H200 / `4.32–5.27 h` 24–48 GB)**: Combines contention-amortized `UTD=2` execution, `1.0 s` 10-frame multi-scale lookahead `[1,2,3,5,8,12,18,26,37,50]`, dual-channel end-effector refinement, prototype-warmup with hard-tail critical-point rewind sampling, and prioritized replay (`alpha: 0.25 -> 0.60`) over `SimBaV2 ResRMS-1024×3` + 4-channel `Vector-C51`.
- **Single-GPU Consumer & Workstation Scaling (`24–48 GB` VRAM)**: Hardened host-pinned UVA motion tables (`motion_table_storage: cpu_pinned` in `src/flashmimic/tasks/pinned_motion_table.py`) stream the full 42.49 GiB BONES-SEED library directly into Warp CUDA Graphs at `0.08 GiB` VRAM, achieving exact 1:1 UTD parity (`267,840` updates / `822.8M` env steps) on **RTX 4090 24 GB** (`17.54 GiB` VRAM, `5.27 h`), **RTX 4090 48 GB** (`41.18 GiB` VRAM, `4.32 h`), and **NVIDIA L40S 45 GB** (`41.29 GiB` VRAM, `4.62 h`).
- **Unified Single-Package Architecture (`src/flashmimic/`)**: `flashmimic-train` wires directly into the explicit 4-clock curriculum scheduler and training runner (`src/flashmimic/engine/schedule.py`, `src/flashmimic/engine/runner.py`) with fail-closed validation, 3-phase startup (zero-grad prefill, warmup, timed window), FP64 SWA + conditional `UnitLinear` reprojection, and EMA/SWA checkpoint export.
- **UniLab `TorchEnv` Direct (`0.365%` Overhead)**: `src/flashmimic/engine/unilab_direct.py` subclasses `unilab.base.torch_env.TorchEnv` backed by `unisim` `MjwarpBackend`, capturing the full policy step (action decode, 4× MJWarp substeps, fused contacts/obs/rewards/critic, autoreset) into static-shape CUDA Graphs with idempotent `unilab.tasks` registration (`FlashMimicDirectG1Tracking`, `FlashMimicDirectT800Tracking`).
- **FlashMimic-Terrain (Default OFF)**: `src/flashmimic/engine/terrain.py` and `src/flashmimic/tasks/analytical_terrain.py` provide optional 12-box analytical terrain slots, `11×11` pelvis-yaw-aligned height scan with a zero-initialized residual gate, privileged Critic geometry, and CUDA-graph-safe piecewise flat-polish annealing (`terrain_prob_knots`), reaching **76/76 (100%)** unseen terrain success across two seeds while retaining **95.90%** flat BONES-SEED Strict tracking.
- **Unified `RobotSpec` Multi-Robot Support**: `src/flashmimic/robots/` drives both **Unitree G1 (29-DoF, 1,749-D Actor / 2,043-D Critic)** and **EngineAI T800 (25-DoF, 1,545-D Actor / 1,879-D Critic)** from one framework with per-joint VFF and row-wise asymmetric joint-limit mirror masking (each robot trains its own dedicated policy network).
- **Zero-Trust Deployment & Sim2Sim Verification**: Static ONNX export (`--fold-post-norm` opt-in, Gate 1 `< 1e-5` parity), standalone CPU MuJoCo Sim2Sim verifier (`1.19–1.27 ms` CPU latency), 50 Hz telemetry/FFT analyzer, and zero-dependency C++17 `unitree_rl_lab` FSM adapter with synchronized Python/C++17 safety envelopes (`13/13` parity cases).

---

## Single-GPU Paper Benchmark Summary

> **Scope & Cohort Notes**: The official filtered BONES-SEED motion store (`src/flashmimic/data/motion_store.py`) contains `129,785` clips; excluding 297 ineligible/short clips yields the `129,488`-clip full BONES-SEED training and evaluation corpus (`129,785 - 297 = 129,488`). In addition, the three CPU-pinned UVA recipes (`configs/g1_rtx4090_24gb.yaml`, `configs/g1_rtx4090_48gb.yaml`, `configs/g1_l40s_45gb.yaml`) zero-weight 5 documented anomaly clip IDs (`exclude_clip_ids: [11803, 36340, 101545, 125100, 125101]`) inside the sampler at runtime (`129,483` active sampled clips when all 5 reside in the `129,488`-clip store). Table 1 and Table 3 report **full BONES-SEED** and **LAFAN1-862** evaluation cohorts (G1 release weight metrics are mirrored in `weights/manifest.json`); Table 2 compares the `wall_clock` (`90 min`) H200 baseline against the fixed-update-budget (`267,840` updates) 24–48 GB UVA hardware-scaling runs evaluated on **BONES-dev1013** (`1,013`-clip development intersection cohort built by `flashmimic-prepare-data subset`). Per-run training checkpoints, full cohort manifests, and raw telemetry logs are external to this code repository.

### 1. Unitree G1 29-DoF & Terrain Co-Training (`1×H200`, PD-Aligned Protocol, Dual-Seed Mean)

| Model & Weight | Train (`1×H200`) | Full BONES `Nat` / `Uni` (%) | `MPJPE-L` (mm) / `PCK@50` (%) | `Drift` (mm) | LAFAN-862 Strict / SM | Combined Stress / Terrain | G1 4-Gate (`p50` ms) | ONNX Gate 1 `act` / `phys` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`FlashMimic` (EMA)** *(default)* | **`1.50 h`** (`269k`) | **`96.52`** / `99.85` | **`9.61`** / `97.72` | **`60.19`** | **`555.0`** / `789.5` | Stress `243.5` | **8/8 pass** (`1.27`) | **`2.09e-6`** / `3.81e-6` |
| **`FlashMimic-Robust` (SWA)** *(all-weather)* | **`1.50 h`** (`267k`) | `96.09` / `99.85` | `9.95` / `97.50` | `63.57` | `519.7` / `786.7` | Stress **`301.0`** | **8/8 pass** (`1.24`) | `3.22e-6` / `4.77e-6` |
| **`FlashMimic-Robust` (EMA)** | `1.50 h` (`267k`) | `96.20` / `99.85` | `9.90` / `97.53` | `62.56` | `521.3` / `790.8` | Stress `291.5` | **8/8 pass** (`1.23`) | `1.56e-6` / `3.87e-6` |
| **`FlashMimic-Terrain` (SWA)** *(flat + terrain)* | **`1.50 h`** (`267k`) | `95.90` / `99.85` | `10.12` / — | `65.39` | — / `784.8` | Terrain **`76/76` (`100%`)** | **8/8 pass** (`1.22`) | `1.57e-6` / — |
| *PartyMimic (PD-aligned)* | `1.50 h` | `96.30` / — | `10.38` / `97.76` | `116.92` | `527.5` / `806.0` | Stress `304.5` | — | — |

### 2. Single-GPU Hardware Scaling (`24–141 GB`, Unitree G1 29-DoF)

| Hardware Profile | Preset Config | Stop Clock & Budget | Motion Table | `num_envs` / `rb` / `UTD` | Peak VRAM | Total Wall Time | Steady Throughput | Eval Cohort & Summary (EMA) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **NVIDIA H200 (141 GB)** | [`configs/g1_default.yaml`](configs/g1_default.yaml) | `wall_clock` (`90 min`, `~269k` upd) | `cuda` | `6144` / `512` / `2` | GPU-resident (`>= 96 GB` GPU) | **`1.50 h`** | `~152k FPS` / `49.6 UPS` | Full BONES `96.52%` Strict, `9.61 mm` MPJPE-L, `8/8` G1 (`1.27 ms`) |
| **NVIDIA RTX 4090 (48 GB)** | [`configs/g1_rtx4090_48gb.yaml`](configs/g1_rtx4090_48gb.yaml) | `updates` (`267,840` fixed upd) | `cpu_pinned` (UVA) | `6144` / `384` / `2` | **`41.18 GiB`** | **`4.32 h`** | `54,426 FPS` / `17.72 UPS` | BONES-dev1013 `96.54%` Strict, `7.15 mm` SM MPJPE-L, `8/8` G1 (`1.27 ms`) |
| **NVIDIA L40S (45 GB)** | [`configs/g1_l40s_45gb.yaml`](configs/g1_l40s_45gb.yaml) | `updates` (`267,840` fixed upd) | `cpu_pinned` (UVA) | `6144` / `384` / `2` | **`41.29 GiB`** | **`4.62 h`** | `51,104 FPS` / `16.64 UPS` | BONES-dev1013 `96.54%` Strict, `7.14 mm` SM MPJPE-L, `8/8` G1 (`1.19 ms`) |
| **NVIDIA RTX 4090 (24 GB)** | [`configs/g1_rtx4090_24gb.yaml`](configs/g1_rtx4090_24gb.yaml) | `updates` (`267,840` fixed upd) | `cpu_pinned` (UVA) | `3072` / `256` / `1` | **`17.54 GiB`** | **`5.27 h`** | `43,852 FPS` / `14.28 UPS` | BONES-dev1013 `96.05%` Strict, `7.19 mm` SM MPJPE-L, `8/8` G1 (`1.21 ms`) |

### 3. Multi-Robot Transfer: EngineAI T800 (25-DoF, `1×H200`, `1.50 h`, EMA)

| Robot & Preset | Train (`1×H200`) | Full BONES Strict / SM (%) | `MPJPE-L` (mm) | `Drift` (mm) | Body Ori (`deg`) | LAFAN-862 Strict / SM (%) | CPU MNN Latency | Gate 1 Parity (static / closed-loop) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **EngineAI T800 (25-DoF)** ([`configs/t800_default.yaml`](configs/t800_default.yaml)) | **`1.50 h`** | **`92.41`** / **`99.21`** | **`11.00`** | `92.07` | `3.43°` | `52.82` (`455.3/862`) / `86.85` (`748.7/862`) | **`1.22 ms`** (`p95 1.24 ms`) | `1.22e-6` / `4.02e-6` |

---

## Quickstart

### 1. Installation

Official PyPI `unilab==1.7.0` and `unisim-core==2.11.1` with compatible `mujoco>=4.1.0,<4.3` and `mujoco-warp>=4.1.0,<4.3` (zero external git forks):

```bash
git clone https://github.com/caozx1110/FlashMimic.git
cd FlashMimic
uv sync --extra mjwarp
```

Configure external meshes and motion datasets (file-backed training uses a verified `mmap` sidecar built via `flashmimic-prepare-data`; see [Data Preparation Guide](docs/DATA_PREPARATION.md)):

```bash
export FLASHMIMIC_G1_MESH_DIR=/path/to/unitree_g1_meshes          # contains pelvis.STL and *.STL
export FLASHMIMIC_T800_MESH_DIR=/path/to/t800/meshes              # optional: *.obj (with sibling /path/to/t800/texture/*.png)
export FLASHMIMIC_MOTION_MANIFEST=/path/to/motions/manifest.json
export FLASHMIMIC_GLOBAL_MMAP_SIDECAR=/path/to/motion_mmap_sidecar
export FLASHMIMIC_CORE_INDEX=/path/to/core_index.json             # JSON: {"eligible": [...], "core": [...]}
# Built-in preset source_core_sha256 matches the standard full-corpus core index.
# For any custom core_index.json, also export its SHA-256 (or pass --source-core-sha256):
export FLASHMIMIC_SOURCE_CORE_SHA256="$(shasum -a 256 "$FLASHMIMIC_CORE_INDEX" | awk '{print $1}')"
```

### 2. Validate & Train via `flashmimic-train`

```bash
# 0-GPU runnable config validation (strict fail-closed unless --core-index or --allow-uniform-fallback is passed)
flashmimic-train \
  --config configs/g1_default.yaml \
  --core-index "$FLASHMIMIC_CORE_INDEX" \
  --source-core-sha256 "$FLASHMIMIC_SOURCE_CORE_SHA256" \
  --output-dir runs/g1_default \
  --validate-only

# Launch single-GPU training on UniLab TorchEnv Direct (use --backend native for standalone TrainingEngine)
flashmimic-train \
  --config configs/g1_default.yaml \
  --motion-manifest "$FLASHMIMIC_MOTION_MANIFEST" \
  --mmap-sidecar "$FLASHMIMIC_GLOBAL_MMAP_SIDECAR" \
  --core-index "$FLASHMIMIC_CORE_INDEX" \
  --source-core-sha256 "$FLASHMIMIC_SOURCE_CORE_SHA256" \
  --output-dir runs/g1_default

# Consumer / workstation single-GPU training (e.g., 24 GB RTX 4090 with host-pinned UVA motion table)
flashmimic-train \
  --config configs/g1_rtx4090_24gb.yaml \
  --motion-manifest "$FLASHMIMIC_MOTION_MANIFEST" \
  --mmap-sidecar "$FLASHMIMIC_GLOBAL_MMAP_SIDECAR" \
  --core-index "$FLASHMIMIC_CORE_INDEX" \
  --source-core-sha256 "$FLASHMIMIC_SOURCE_CORE_SHA256" \
  --output-dir runs/g1_rtx4090_24gb

# Or explicitly opt into failure-bin + coverage sampling without a prototype core index
# (unset core env vars first so a previously exported FLASHMIMIC_CORE_INDEX does not override fallback):
unset FLASHMIMIC_CORE_INDEX FLASHMIMIC_SOURCE_CORE_SHA256
flashmimic-train \
  --config configs/g1_default.yaml \
  --motion-manifest "$FLASHMIMIC_MOTION_MANIFEST" \
  --mmap-sidecar "$FLASHMIMIC_GLOBAL_MMAP_SIDECAR" \
  --allow-uniform-fallback \
  --output-dir runs/g1_default_uniform
```

Available presets:
- [`configs/g1_default.yaml`](configs/g1_default.yaml) — Default **Unitree G1 (29-DoF)** **FlashMimic** recipe (`1×H200`, `1.50 h`, EMA)
- [`configs/g1_robust.yaml`](configs/g1_robust.yaml) — All-weather **Unitree G1 (29-DoF)** **FlashMimic-Robust** recipe (`1×H200`, `1.50 h`, SWA)
- [`configs/g1_terrain.yaml`](configs/g1_terrain.yaml) — **Unitree G1 (29-DoF)** **FlashMimic-Terrain** 12-box template (default OFF)
- [`configs/g1_rtx4090_24gb.yaml`](configs/g1_rtx4090_24gb.yaml) — Single-GPU **RTX 4090 (24 GB)** preset (`cpu_pinned` UVA, `17.54 GiB` VRAM, `5.27 h`)
- [`configs/g1_rtx4090_48gb.yaml`](configs/g1_rtx4090_48gb.yaml) — Single-GPU **RTX 4090 (48 GB)** preset (`cpu_pinned` UVA, `41.18 GiB` VRAM, `4.32 h`)
- [`configs/g1_l40s_45gb.yaml`](configs/g1_l40s_45gb.yaml) — Single-GPU **NVIDIA L40S (45 GB)** preset (`cpu_pinned` UVA, `41.29 GiB` VRAM, `4.62 h`)
- [`configs/t800_default.yaml`](configs/t800_default.yaml) — **EngineAI T800 (25-DoF)** default recipe via `RobotSpec` (`1×H200`, `1.50 h`, EMA)

### 3. Agent Skill (`.agents/skills/flashmimic/`)

FlashMimic ships a self-contained open-source agent skill in [`.agents/skills/flashmimic/`](.agents/skills/flashmimic/SKILL.md) covering 0-GPU preflight checks, multi-robot porting, terrain co-training, single-GPU 24–48 GB hardware scaling, off-policy tuning, negative results, and evaluation integrity.

```bash
# 0-GPU runnable config & schedule contract check
python3 .agents/skills/flashmimic/scripts/check_contract.py config configs/g1_default.yaml \
  --base-config configs/base.yaml \
  --allow-uniform-fallback \
  --require-runnable

# 0-GPU MJCF sole contact bitmask, priority & Critic support-body audit
python3 .agents/skills/flashmimic/scripts/check_contract.py mjcf src/flashmimic/assets/g1/scene_flashmimic.xml \
  --foot-bodies left_ankle_roll_link,right_ankle_roll_link \
  --support-bodies pelvis,left_ankle_roll_link,torso_link

# 0-GPU evaluation summary integrity & anti-splicing audit
python3 .agents/skills/flashmimic/scripts/check_eval.py /path/to/eval_summary.json --require-pd-aligned
```

### 4. Export ONNX & Verify CPU MuJoCo Sim2Sim

```bash
flashmimic-export --checkpoint runs/g1_default/actor_ema.pt --output-dir bundles/g1_default
python deploy/export_motion_pack.py \
  --source-manifest /path/to/lafan_manifest.json \
  --run-config runs/g1_default/config.json \
  --output-dir bundles/g1_default/motions
flashmimic-sim2sim \
  --policy-dir bundles/g1_default \
  --motion-dir bundles/g1_default/motions \
  --mesh-dir "$FLASHMIMIC_G1_MESH_DIR" \
  --output-dir bundles/g1_default/sim2sim_report
```

See [docs/DEPLOYMENT_G1.md](docs/DEPLOYMENT_G1.md) and [deploy/unitree_rl_lab/INTEGRATION.md](deploy/unitree_rl_lab/INTEGRATION.md) for C++17 deployment details.

---

## Repository Structure

```text
FlashMimic/
├── .agents/skills/flashmimic/  # Open-source Agent Skill & 0-GPU contract/eval verifiers
├── configs/                    # base.yaml + G1 (default/robust/terrain/24G/45G/48G) + T800 presets
├── deploy/                     # ONNX export (--fold-post-norm opt-in), CPU Sim2Sim, C++17 unitree_rl_lab adapter
├── docs/                       # Installation, data preparation, training/eval, and G1 deployment guides
├── src/
│   └── flashmimic/
│       ├── algorithms/         # FlashSAC, SimBaV2 ResRMS (+height gate), Vector-C51, SIR-PER, mirror, FastLearner
│       ├── assets/             # Unitree G1 29-DoF & EngineAI T800 25-DoF MJCF templates (meshes external)
│       ├── cli/                # CLIs (train, eval, export, sim2sim, prepare-data, download-weights)
│       ├── data/               # Motion manifest & mmap sidecar utilities
│       ├── engine/             # MJWarp >=4.1.0 engine, UniLab TorchEnv Direct wrapper, curriculum scheduler & runner
│       ├── evaluation/         # Evaluation harness, Strict/SuperMimic protocols, GMT metrics
│       ├── robots/             # Unified RobotSpec definitions (Unitree G1 & EngineAI T800)
│       └── tasks/              # Shared constants, analytical 12-box terrain, and CPU-pinned UVA motion table
├── tests/                      # Contract, runner/schedule, skill, RobotSpec, terrain, C++17 parity, and hygiene tests
└── weights/                    # Pretrained weights registry (SHA-256 manifest)
```

---

## Documentation

- [Project Page](https://flashmimic.caozx.site)
- [Installation Guide](docs/INSTALLATION.md)
- [Data Preparation Guide](docs/DATA_PREPARATION.md)
- [Training & Evaluation Guide](docs/TRAINING_AND_EVAL.md)
- [Unitree G1 Deployment Guide](docs/DEPLOYMENT_G1.md)
- [Agent Skill Reference](.agents/skills/flashmimic/SKILL.md)
- [Pretrained Weights Registry](weights/README.md)

## License

FlashMimic is released under the [Apache License 2.0](LICENSE). See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for third-party attributions.
