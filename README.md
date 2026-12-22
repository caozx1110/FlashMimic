# FlashMimic

**Fast Single-GPU Model-Free Whole-Body Humanoid Motion Tracking on UniLab TorchEnv Direct**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%E2%80%933.13-green.svg)](pyproject.toml)
[![UniLab](https://img.shields.io/badge/UniLab-1.7.0_TorchEnv_Direct-blueviolet.svg)](pyproject.toml)
[![Robots](https://img.shields.io/badge/Robots-G1_29DoF_%7C_T800_25DoF-orange.svg)](configs/)

**`main` hosts the clean `FlashMimic v2` architecture** built on **UniLab `TorchEnv` (Direct mode)** (`unilab==1.7.0`, `unisim-core==2.11.1`, `mujoco-warp>=4.1.0,<4.3`). With pure onboard proprioception and zero mocap, **`F5 EMA`** reaches **96.52% native strict tracking success on BONES-SEED (129,488 clips)**, **9.61 mm MPJPE-L**, and **60.2 mm root drift** in **1.50 hours on a single GPU** — outperforming the differentiable world-model baseline (`PartyMimic P2`, PD-aligned protocol B-PD).

> **Legacy Manager-Based (MBA) branch**: For the frozen `v1` UniLab Manager-Based (`ManagerBasedRlEnvCfg`) codebase, configs (`w30`/`w90`/`w120`/`w180`), and historical ablations, switch to the read-only **`legacy/v1-unilab-mba`** branch (`git checkout legacy/v1-unilab-mba`).

---

## Core Capabilities

- **Pure Model-Free Single-GPU Training (`1.50 h`)**: `src/flashmimic_v2/` combines `FastSys-UTD2`, `A1-Lookahead` 10-frame offsets `[1,2,3,5,8,12,18,26,37,50]`, `v2_dual_ee` reward, `v3` hard-tail sampling, and `c51_per` `alpha_start: 0.25 -> 0.60` curriculum over `SimBaV2 ResRMS-1024×3` + 4-channel `Vector-C51`.
- **UniLab `TorchEnv` Direct (`0.365%` Overhead)**: `src/flashmimic_v2/unilab_direct.py` subclasses `unilab.base.torch_env.TorchEnv` backed by `unisim` `MjwarpBackend`, capturing the full policy step (action decode, 4× MJWarp substeps, fused contacts/obs/rewards/critic, autoreset) into static-shape CUDA Graphs with only `0.365%` wrapper overhead and idempotent `unilab.tasks` registration (`FlashMimicV2DirectG1Tracking`, `FlashMimicV2DirectT800Tracking`).
- **Analytical Terrain & Annealing (Default OFF)**: `src/flashmimic_v2/terrain.py` and `src/flashmimic/tasks/analytical_terrain.py` provide optional 12-box analytical terrain slots, `11×11` local elevation scan, privileged Critic geometry, and CUDA-graph-safe piecewise `terrain_prob_knots` (`M5-AnnealFlat`), verified at `38/38` terrain tests while defaulting strictly to OFF (`terrain_box_slots: 0`, `terrain_prob_knots: null`).
- **Unified `RobotSpec` Multi-Robot Migration**: `src/flashmimic/robots/` drives both **Unitree G1 (29-DoF, 1,749-D Actor / 2,043-D Critic)** and **EngineAI T800 (25-DoF, 1,545-D Actor / 1,879-D Critic)** from a single framework with zero algorithmic hyperparameter forks (each robot trains its own dedicated policy network).
- **Zero-Trust Unitree G1 C++17 Deployment**: Static ONNX export (`--fold-post-norm` opt-in, Gate 1 `< 1e-5` parity), CPU MuJoCo Sim2Sim verifier (`< 1.3 ms` CPU latency), 50 Hz telemetry/FFT analyzer, and zero-dependency C++17 `unitree_rl_lab` FSM adapter with synchronized Python/C++17 **88 Nm** wrist-impact empty-intersection guardrails (`13/13` parity cases).

---

## Verified Single-GPU Results (`1×H200`, Protocol B-PD, Dual-Seed Mean)

| Recipe / Baseline | Train (`1×H200`) | BONES `Nat` / `Uni` (%) | `MPJPE-L` (mm) / `PCK@50` (%) | `Drift` (mm) | LAFAN Strict / SM (`/862`) | `C0` / `C2` / `C3` / `C4` / `C5a` / `C6` / **`C7`** | G1 4-Gate (`p50` ms) | ONNX Gate 1 `act` / `phys` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`FlashMimic v2 F5 EMA`** *(default)* | **`1.50 h`** (`269k`) | **`96.52`** / `99.85` | **`9.61`** / `97.72` | **`60.19`** | **`555.0`** / `789.5` | **`566.0`** / `312.0` / **`573.0`** / **`539.5`** / **`529.5`** / `472.0` / `243.5` | **8/8 pass** (`1.27`) | **`2.09e-6`** / `3.81e-6` |
| **`FlashMimic v2 F6 SWA`** *(high-C7)* | **`1.50 h`** (`267k`) | `96.09` / `99.85` | `9.95` / `97.50` | `63.57` | `519.7` / `786.7` | `547.0` / **`335.5`** / `551.5` / `522.5` / `514.5` / `493.5` / **`301.0`** | **8/8 pass** (`1.24`) | `3.22e-6` / `4.77e-6` |
| **`FlashMimic v2 F6 EMA`** *(high-C6)* | `1.50 h` (`267k`) | `96.20` / `99.85` | `9.90` / `97.53` | `62.56` | `521.3` / `790.8` | `543.5` / `331.5` / `557.0` / `521.0` / `508.5` / **`499.5`** / `291.5` | **8/8 pass** (`1.23`) | `1.56e-6` / `3.87e-6` |
| *PartyMimic P2 W90 (PD-aligned B-PD)* | `1.50 h` | `96.30` / — | `10.38` / `97.76` | `116.92` | `527.5` / `806.0` | `526.0` / `323.0` / `449.5` / `520.5` / `321.0` / **`534.0`** / `304.5` | — | — |

---

## Quickstart

### 1. Installation

Official PyPI `unilab==1.7.0` and `unisim-core==2.11.1` with compatible `mujoco>=4.1.0,<4.3` and `mujoco-warp>=4.1.0,<4.3` (zero external git forks):

```bash
git clone https://github.com/caozx1110/FlashMimic.git
cd FlashMimic
uv sync --extra mjwarp
```

Configure external meshes and motion datasets:

```bash
export FLASHMIMIC_G1_MESH_DIR=/path/to/unitree_g1_meshes        # contains pelvis.STL
export FLASHMIMIC_T800_MESH_DIR=/path/to/engineai_t800_meshes   # optional, for T800
export FLASHMIMIC_MOTION_MANIFEST=/path/to/motions/manifest.json
export FLASHMIMIC_CORE_INDEX=/path/to/core-v1/index.json
```

### 2. Validate Configs & Launch via UniLab `TorchEnv` Direct

```bash
# Validate F5 config, RobotSpec, and core-index SHA256
flashmimic-train \
  --config configs/flashmimic_v2_f5.yaml \
  --motion-manifest "$FLASHMIMIC_MOTION_MANIFEST" \
  --core-index "$FLASHMIMIC_CORE_INDEX" \
  --output-dir runs/v2_f5 \
  --validate-only
```

```python
from flashmimic.config import load_config, validate_flashmimic_v2_config
from flashmimic_v2.algo import FlashSAC
from flashmimic_v2.unilab_direct import FlashMimicV2DirectEnvCfg, make_direct_env

cfg = load_config("configs/flashmimic_v2_f5.yaml", core_index="/path/to/core-v1/index.json")
validate_flashmimic_v2_config(cfg, require_core_index=True)

env_cfg = FlashMimicV2DirectEnvCfg(robot="g1_29dof", run_config=cfg)
# env = make_direct_env(env_cfg, num_envs=cfg["algo"]["num_envs"], backend_type="mjwarp")
# learner = FlashSAC(cfg, critic_dim=2043, direct_mirror=True, fused_add_step=True, fast_pipeline=True, updates_per_env_step=2)
```

Available v2 recipes:
- [`configs/flashmimic_v2_f5.yaml`](configs/flashmimic_v2_f5.yaml) — Default Unitree G1 29-DoF `F5 EMA`
- [`configs/flashmimic_v2_f6_robust.yaml`](configs/flashmimic_v2_f6_robust.yaml) — High-C7 robust G1 variant
- [`configs/flashmimic_v2_f5_terrain.yaml`](configs/flashmimic_v2_f5_terrain.yaml) — Analytical 12-box terrain template (default OFF)
- [`configs/flashmimic_v2_t800_f5.yaml`](configs/flashmimic_v2_t800_f5.yaml) — EngineAI T800 25-DoF `F5` recipe (`RobotSpec`)

> **Pending release increments**: The unified public training scheduler/runner CLI, 24 GB RTX 4090 preset config, and EngineAI T800 final benchmark numbers are staged to land cleanly on top of this refactor.

### 3. Export ONNX & Verify CPU MuJoCo Sim2Sim

```bash
flashmimic-export --checkpoint runs/v2_f5/model_ema.pt --output-dir bundles/v2_f5_g1
python deploy/export_motion_pack.py --source-manifest /path/to/lafan_manifest.json --output-dir bundles/v2_f5_g1/motions
flashmimic-sim2sim \
  --policy-dir bundles/v2_f5_g1 \
  --motion-dir bundles/v2_f5_g1/motions \
  --mesh-dir "$FLASHMIMIC_G1_MESH_DIR" \
  --output-dir bundles/v2_f5_g1/sim2sim_report
```

See [docs/DEPLOYMENT_G1.md](docs/DEPLOYMENT_G1.md) and [deploy/unitree_rl_lab/INTEGRATION.md](deploy/unitree_rl_lab/INTEGRATION.md) for C++17 deployment details.

---

## Repository Structure

```text
FlashMimic/
├── configs/                 # base.yaml + FlashMimic v2 recipes (G1 F5/F6/terrain-OFF, T800 F5)
├── deploy/                  # ONNX export (--fold-post-norm opt-in), CPU Sim2Sim, C++17 unitree_rl_lab adapter
├── docs/                    # Installation, data preparation, training/eval, and G1 deployment guides
├── src/
│   ├── flashmimic/
│   │   ├── algorithms/      # FlashSAC, SimBaV2 ResRMS, 4-ch Vector-C51, SIR-PER (alpha curriculum), FastLearner
│   │   ├── assets/          # G1 29-DoF & T800 25-DoF MJCF templates (STL meshes external)
│   │   ├── cli/             # CLIs (train --validate-only, eval, export, sim2sim, prepare-data, download-weights)
│   │   ├── data/            # Motion manifest & mmap sidecar utilities
│   │   ├── evaluation/      # Evaluation harness, Strict/SuperMimic protocols, GMT metrics
│   │   ├── robots/          # Unified RobotSpec definitions (G1 29-DoF & EngineAI T800 25-DoF)
│   │   └── tasks/           # Shared constants, analytical 12-box terrain, and lazy motion loader
│   └── flashmimic_v2/       # MJWarp >=4.1.0 engine, UniLab TorchEnv Direct wrapper, terrain & Warp kernels
├── tests/                   # Contract, RobotSpec, terrain schedule, C++17 parity, and hygiene tests
└── weights/                 # Pretrained weights registry (SHA-256 manifest)
```

---

## Documentation

- [Installation Guide](docs/INSTALLATION.md)
- [Data Preparation Guide](docs/DATA_PREPARATION.md)
- [Training & Evaluation Guide](docs/TRAINING_AND_EVAL.md)
- [Unitree G1 Deployment Guide](docs/DEPLOYMENT_G1.md)
- [Pretrained Weights Registry](weights/README.md)

## License

FlashMimic is released under the [Apache License 2.0](LICENSE). See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for third-party attributions.
