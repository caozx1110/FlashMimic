# FlashMimic

**Fast Single-GPU Model-Free Whole-Body Humanoid Motion Tracking on UniLab TorchEnv Direct**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%E2%80%933.13-green.svg)](pyproject.toml)
[![UniLab](https://img.shields.io/badge/UniLab-1.7.0_TorchEnv_Direct-blueviolet.svg)](pyproject.toml)
[![Robots](https://img.shields.io/badge/Robots-G1_29DoF_%7C_T800_25DoF-orange.svg)](configs/)

**FlashMimic** is a single-GPU, pure model-free whole-body humanoid motion tracking framework built on **UniLab `TorchEnv` (Direct mode)** (`unilab==1.7.0`, `unisim-core==2.11.1`, `mujoco>=4.1.0,<4.3`, `mujoco-warp>=4.1.0,<4.3`). Using pure onboard proprioception with zero motion capture, **FlashMimic (EMA)** reaches **96.52% native strict tracking success on BONES-SEED (129,488 clips)**, **9.61 mm MPJPE-L**, and **60.2 mm root drift** in **1.50 hours on a single GPU** — outperforming the differentiable world-model baseline (**PartyMimic**, PD-aligned protocol).

---

## Core Capabilities

- **Pure Model-Free Single-GPU Training (`1.50 h`)**: Combines contention-amortized `UTD=2` execution, `1.0 s` 10-frame multi-scale lookahead `[1,2,3,5,8,12,18,26,37,50]`, dual-channel end-effector refinement, prototype-warmup with hard-tail critical-point rewind sampling, and prioritized replay (`alpha: 0.25 -> 0.60`) over `SimBaV2 ResRMS-1024×3` + 4-channel `Vector-C51`.
- **Public CLI, Curriculum Scheduler & Runner**: `flashmimic-train` wires directly into the explicit 4-clock curriculum scheduler and training runner (`src/flashmimic_v2/schedule.py`, `src/flashmimic_v2/runner.py`) with fail-closed validation, 3-phase startup (zero-grad prefill, warmup, timed window), FP64 SWA + conditional `UnitLinear` reprojection, and EMA/SWA checkpoint export.
- **UniLab `TorchEnv` Direct (`0.365%` Overhead)**: `src/flashmimic_v2/unilab_direct.py` subclasses `unilab.base.torch_env.TorchEnv` backed by `unisim` `MjwarpBackend`, capturing the full policy step (action decode, 4× MJWarp substeps, fused contacts/obs/rewards/critic, autoreset) into static-shape CUDA Graphs with only `0.365%` wrapper overhead and idempotent `unilab.tasks` registration.
- **FlashMimic-Terrain (Default OFF)**: `src/flashmimic_v2/terrain.py` and `src/flashmimic/tasks/analytical_terrain.py` provide optional 12-box analytical terrain slots, `11×11` pelvis-yaw-aligned height scan with a zero-initialized residual gate, privileged Critic geometry, and CUDA-graph-safe piecewise flat-polish annealing (`terrain_prob_knots`), defaulting strictly to OFF (`terrain_enabled: false`, `terrain_box_slots: 0`, `terrain_prob_knots: null`).
- **Unified `RobotSpec` Multi-Robot Support**: `src/flashmimic/robots/` drives both **Unitree G1 (29-DoF, 1,749-D Actor / 2,043-D Critic)** and **EngineAI T800 (25-DoF, 1,545-D Actor / 1,879-D Critic)** from a single framework with per-joint VFF and row-wise asymmetric joint-limit mirror masking (each robot trains its own dedicated policy network).
- **Zero-Trust Unitree G1 C++17 Deployment**: Static ONNX export (`--fold-post-norm` opt-in, Gate 1 `< 1e-5` parity), CPU MuJoCo Sim2Sim verifier (`< 1.3 ms` CPU latency), 50 Hz telemetry/FFT analyzer, and zero-dependency C++17 `unitree_rl_lab` FSM adapter with synchronized Python/C++17 **88 Nm** hip / **5 Nm** wrist empty-intersection guardrails (`13/13` parity cases).

---

## Verified Single-GPU Results (`1×H200`, PD-Aligned Protocol, Dual-Seed Mean)

| Model & Weight | Train (`1×H200`) | BONES `Nat` / `Uni` (%) | `MPJPE-L` (mm) / `PCK@50` (%) | `Drift` (mm) | LAFAN Strict / SM (`/862`) | Combined Stress Strict | G1 4-Gate (`p50` ms) | ONNX Gate 1 `act` / `phys` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`FlashMimic` (EMA)** *(default)* | **`1.50 h`** (`269k`) | **`96.52`** / `99.85` | **`9.61`** / `97.72` | **`60.19`** | **`555.0`** / `789.5` | `243.5` | **8/8 pass** (`1.27`) | **`2.09e-6`** / `3.81e-6` |
| **`FlashMimic-Robust` (SWA)** *(all-weather)* | **`1.50 h`** (`267k`) | `96.09` / `99.85` | `9.95` / `97.50` | `63.57` | `519.7` / `786.7` | **`301.0`** | **8/8 pass** (`1.24`) | `3.22e-6` / `4.77e-6` |
| **`FlashMimic-Robust` (EMA)** | `1.50 h` (`267k`) | `96.20` / `99.85` | `9.90` / `97.53` | `62.56` | `521.3` / `790.8` | `291.5` | **8/8 pass** (`1.23`) | `1.56e-6` / `3.87e-6` |
| *PartyMimic (PD-aligned)* | `1.50 h` | `96.30` / — | `10.38` / `97.76` | `116.92` | `527.5` / `806.0` | `304.5` | — | — |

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
- [`configs/g1_default.yaml`](configs/g1_default.yaml) — Default **Unitree G1 (29-DoF)** **FlashMimic** recipe (EMA)
- [`configs/g1_robust.yaml`](configs/g1_robust.yaml) — All-weather **Unitree G1 (29-DoF)** **FlashMimic-Robust** recipe (SWA)
- [`configs/g1_terrain.yaml`](configs/g1_terrain.yaml) — **Unitree G1 (29-DoF)** **FlashMimic-Terrain** 12-box template (default OFF)
- [`configs/t800_default.yaml`](configs/t800_default.yaml) — **EngineAI T800 (25-DoF)** default recipe via `RobotSpec`

> **Upcoming incremental releases**: Turnkey 24 GB consumer GPU (RTX 4090) preset config and final retrained EngineAI T800 benchmark tables are staged for follow-up incremental PRs.

### 3. Agent Skill (`.agents/skills/flashmimic/`)

FlashMimic ships a self-contained open-source agent skill in [`.agents/skills/flashmimic/`](.agents/skills/flashmimic/SKILL.md) covering 0-GPU preflight checks, multi-robot porting, terrain co-training, off-policy tuning, negative results, and evaluation integrity.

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
├── configs/                    # base.yaml + g1_default, g1_robust, g1_terrain (OFF), t800_default
├── deploy/                     # ONNX export (--fold-post-norm opt-in), CPU Sim2Sim, C++17 unitree_rl_lab adapter
├── docs/                       # Installation, data preparation, training/eval, and G1 deployment guides
├── src/
│   ├── flashmimic/
│   │   ├── algorithms/         # FlashSAC, SimBaV2 ResRMS (+height gate), Vector-C51, SIR-PER, mirror, FastLearner
│   │   ├── assets/             # Unitree G1 29-DoF & EngineAI T800 25-DoF MJCF templates (meshes external)
│   │   ├── cli/                # CLIs (train, eval, export, sim2sim, prepare-data, download-weights)
│   │   ├── data/               # Motion manifest & mmap sidecar utilities
│   │   ├── evaluation/         # Evaluation harness, Strict/SuperMimic protocols, GMT metrics
│   │   ├── robots/             # Unified RobotSpec definitions (Unitree G1 & EngineAI T800)
│   │   └── tasks/              # Shared constants, analytical 12-box terrain, and lazy motion loader
│   └── flashmimic_v2/          # MJWarp >=4.1.0 engine, UniLab TorchEnv Direct wrapper, curriculum scheduler & runner
├── tests/                      # Contract, runner/schedule, skill, RobotSpec, terrain, C++17 parity, and hygiene tests
└── weights/                    # Pretrained weights registry (SHA-256 manifest)
```

---

## Documentation

- [Installation Guide](docs/INSTALLATION.md)
- [Data Preparation Guide](docs/DATA_PREPARATION.md)
- [Training & Evaluation Guide](docs/TRAINING_AND_EVAL.md)
- [Unitree G1 Deployment Guide](docs/DEPLOYMENT_G1.md)
- [Agent Skill Reference](.agents/skills/flashmimic/SKILL.md)
- [Pretrained Weights Registry](weights/README.md)

## License

FlashMimic is released under the [Apache License 2.0](LICENSE). See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for third-party attributions.
