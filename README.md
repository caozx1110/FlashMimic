<div align="center">

# FlashMimic

**Fast and Precise General Humanoid Motion Tracking with Model-Free RL**

[![Project Page](https://img.shields.io/badge/Project_Page-flashmimic.github.io-0ea5e9.svg)](https://flashmimic.github.io)
[![arXiv](https://img.shields.io/badge/arXiv-2612.45543-b31b1b.svg)](https://arxiv.org/abs/2612.45543)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-G1_H200_1.5h_EMA-ffd21e.svg)](https://huggingface.co/caozx1110/FlashMimic)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![UniLab](https://img.shields.io/badge/UniLab-TorchEnv-blueviolet.svg)](https://github.com/Motphys/UniLab)

[English](README.md) | [简体中文](README_ZH.md)

[News](#news) · [Agent Skill](#agent-skill) · [Quickstart](#quickstart) · [Presets](#presets) · [Benchmarks](#benchmarks) · [Sim2Sim & Deploy](#sim2sim--real-robot-deployment) · [Repository & Docs](#repository-structure) · [Citation](#citation)

</div>

**FlashMimic** trains generalist whole-body humanoid motion tracking policies with pure **Model-Free RL** — pairing **FlashSAC** with GPU-native **MuJoCo Warp** on [UniLab](https://github.com/Motphys/UniLab). **No World Model. No BPTT. Just RL.** — optimizing directly inside rigid-body physics from 10-minute single-GPU sprints to a 1.5-hour flagship policy across **129,430** whole-body motions.

- **Fast Single-GPU Training**: Scales from `10–15 min` fast presets on a single **RTX 4090 (24 GB)** or **H200** up to **99.97%** survival, **95.12%** strict completion, and **8.34 mm** local error in `1.50 h` (`1× H200`) across `129,430` clips.
- **1.9×–3.3× Lower Global Drift**: Direct rigid-body optimization eliminates surrogate dynamics error — cutting root drift by **58.9%** vs. equal-budget PartyMimic (`56.0 mm` vs. `136.3 mm`) *(while world models retain higher survival on supine floor recovery)*.
- **Terrain, Strong Disturbances & Multi-Robot**: Extends cleanly to `11×11`-scan terrain (**97.5%** GRAIL-20 / **95.8%** unseen), strong disturbances (`+Strong-DR`), and **EngineAI T800 (25-DoF)** (**99.68%** survival).
- **Sim-to-Real on Unitree G1**: Zero-shot hardware transfer with static ONNX export, CPU MuJoCo Sim2Sim (`< 2×10⁻⁶` parity), an interactive Viser viewer, and a C++17 `unitree_rl_lab` FSM validated across **40/40** fall-free trials (`2.65 ms` onboard CPU).

---

## News

- **`[2027-01-01]`** Added the 3-seed verified **`configs/g1_h200_45m.yaml`** flagship preset (`45 min` on `1× H200`: `99.98%` survival / `95.36%` strict / `8.29 mm` L / `56.0 mm` drift / `65.24%` LAFAN1 strict / `28/28` backflips — matching/surpassing the `1.50 h` paper baseline in half the wall clock), and shipped a zero-placeholder 1-minute tryout (`flashmimic-prepare-data demo` + automatic mesh-free fallback for CPU Sim2Sim & the interactive Viser viewer).
- **`[2026-12-31]`** Upgraded all four opt-in `10–15 min` single-GPU fast presets (`H200` & `RTX 4090 24 GB`) with Z2 reflection-equivariant critics, batched actor-only Muon, and asymmetric critic `time_left` (`H200 15m`: `94.45%` strict / `62.10%` LAFAN1 strict; `RTX 4090 15m`: `91.42%` strict & `28/28` backflips under `20 GiB` VRAM), and landed real-G1 C++17 `unitree_rl_lab` deployment fixes (Frame-0 clip yaw re-alignment, synchronized damping, shared ORT sessions).
- **`[2026-12-30]`** Released paper ([arXiv:2612.45543](https://arxiv.org/abs/2612.45543)), [Project Page](https://flashmimic.github.io), open-source codebase (`main` Direct + `mba` UniLab branches), and pretrained `Unitree G1 H200 1.5h EMA` checkpoint on [Hugging Face](https://huggingface.co/caozx1110/FlashMimic) ready for `flashmimic-sim2sim` and the interactive Viser viewer.

---

## Agent Skill

> [!TIP]
> **Using an AI coding agent (Claude Code, Codex, Antigravity, etc.)? Load the bundled Agent Skill first** — [`.agents/skills/flashmimic/SKILL.md`](.agents/skills/flashmimic/SKILL.md). Beyond CLI workflows, it captures our empirical know-how so agents avoid burning GPU hours on known dead ends:
>
> - **Off-Policy RL & Throughput Tuning** ([`tuning.md`](.agents/skills/flashmimic/references/tuning.md)): FlashSAC / Vector-C51 / PER stability, four-clock accounting, `γ` horizon & root-drift diagnosis, and 24–48 GB single-GPU memory tradeoffs.
> - **Controlled Negative-Results Registry** ([`negative-results.md`](.agents/skills/flashmimic/references/negative-results.md)): Verified stopped/negative experiments across architecture, algorithms, rewards/curricula, and systems so you never repeat dead ends.
> - **Symptom-Driven Debugging Tree** ([`SKILL.md`](.agents/skills/flashmimic/SKILL.md)): Fast diagnosis for silent baseline lag, entropy/value blowups (`±π` wraparound, velocity spikes, normalizer blowup), friction/delay fragility, and ONNX / Sim2Sim mismatches.
> - **Porting & 0-GPU Verification** ([`new-robot.md`](.agents/skills/flashmimic/references/new-robot.md), [`new-task.md`](.agents/skills/flashmimic/references/new-task.md), [`preflight.md`](.agents/skills/flashmimic/references/preflight.md), [`evaluation.md`](.agents/skills/flashmimic/references/evaluation.md)): New-robot & terrain porting rules (mirror equivariance, MJCF sole collision bitmasks, actuator PD alignment) plus 0-GPU `check_contract.py` & `check_eval.py`.
>
> **Copy-paste prompt:** *"Read `.agents/skills/flashmimic/SKILL.md` first, run the 0-GPU contract check on my target config/MJCF, check `negative-results.md` before proposing any change, and guide me through setup, data prep, training, and Sim2Sim verification."*

<details>
<summary>0-GPU preflight & evaluation sanity commands</summary>

```bash
# 0-GPU preflight & evaluation sanity scripts shipped with the skill
python3 .agents/skills/flashmimic/scripts/check_contract.py config configs/g1_default.yaml --require-runnable
python3 .agents/skills/flashmimic/scripts/check_contract.py mjcf src/flashmimic/assets/g1/scene_flashmimic.xml \
  --foot-bodies left_ankle_roll_link,right_ankle_roll_link \
  --support-bodies pelvis,left_ankle_roll_link,torso_link
python3 .agents/skills/flashmimic/scripts/check_eval.py evals/my_g1/eval_summary.json --require-pd-aligned
```

</details>

---

## Quickstart

### Option A — 1-Minute Zero-Training Tryout (Pretrained Hugging Face Checkpoint)

Download the SHA-256-verified **Unitree G1 H200 `1.50 h` EMA** bundle (`actor_ema.pt`, `exported/policy.onnx`, `params/deploy.yaml`) from [`caozx1110/FlashMimic`](https://huggingface.co/caozx1110/FlashMimic) and run CPU MuJoCo Sim2Sim or the interactive Viser browser viewer without a GPU:

```bash
# 1. Clone and install (CPU-only + viewer; use `uv sync --extra mjwarp --extra viewer` on GPU hosts)
git clone https://github.com/caozx1110/FlashMimic.git && cd FlashMimic
uv sync --extra viewer

# 2. Download & SHA-256 verify the published G1 H200 1.5h EMA checkpoint
uv run flashmimic-download-weights --model flashmimic-g1-default-ema --output-dir weights/downloaded/g1_default_ema

# 3. Fetch 3 sample LAFAN1 G1 clips and build a ready-to-play 50 Hz motion pack
uv run flashmimic-prepare-data demo --output data/demo_g1

# 4. Run CPU MuJoCo Sim2Sim or launch the interactive Viser browser viewer (works mesh-free; pass --mesh-dir for STL visuals)
uv run flashmimic-sim2sim \
  --policy-dir weights/downloaded/g1_default_ema \
  --motion-dir data/demo_g1 \
  --output-dir runs/sim2sim_demo
uv run python deploy/sim2sim_viser.py \
  --policy-dir weights/downloaded/g1_default_ema \
  --motion data/demo_g1/manifest.json \
  --host 127.0.0.1 --port 8080
```

> **Safety Note**: `flashmimic-g1-default-ema` is a **simulation checkpoint only**. For physical Unitree G1 deployment, train with [`g1_real.yaml`](configs/g1_real.yaml) and follow [`DEPLOYMENT_G1.md`](docs/DEPLOYMENT_G1.md) under an overhead safety hoist.

### Option B — Train From Scratch (4 Commands)

```bash
# 1. Install from official PyPI with MJWarp GPU support (see docs/INSTALLATION.md)
uv sync --extra mjwarp

# 2. Convert custom trajectories (.npz / .csv placed in data/raw_g1_trajectories) into a 50 Hz training store
#    (for full 129k BONES-SEED or LAFAN1 stores, use `build` / `lafan1` in docs/DATA_PREPARATION.md)
uv run flashmimic-prepare-data from-joints --robot g1 --input data/raw_g1_trajectories --output data/my_g1_store

# 3. Train on a single GPU (<=5,000 clips load .npz directly; omitting --core-index uses Sampling)
uv run flashmimic-train --config configs/g1_default.yaml --motion-manifest data/my_g1_store/manifest.json --output-dir runs/my_g1

# 4. Evaluate or export static ONNX + CPU MuJoCo Sim2Sim
uv run flashmimic-eval --checkpoint runs/my_g1/actor_ema.pt --manifest data/my_g1_store/manifest.json --output-dir evals/my_g1
uv run flashmimic-export --checkpoint runs/my_g1/actor_ema.pt --output-dir bundles/my_g1
```

> **Large Corpora**: For full `129k`-clip corpora (BONES-SEED / T800), build an `mmap` sidecar and optional 4,096-prototype `core_index.json` via `flashmimic-prepare-data core-index`, then pass `--mmap-sidecar`, `--core-index`, and `--clip-blacklist configs/data/g1_flat_blacklist.json` to `flashmimic-train`.

| Data Pipeline | `flashmimic-prepare-data` Subcommand | Output |
| :--- | :--- | :--- |
| **1-Min G1 Demo Pack** | `demo` | 3-clip 50 Hz LAFAN1 Sim2Sim/Viser playback pack (`.bin`/`.npz` + `manifest.json`) |
| **G1 BONES-SEED** | `build` | 50 Hz `.npz` + `mmap` (`g1_flat_blacklist.json`) |
| **Custom G1 / T800** | `from-joints` | 50 Hz `.npz` via mesh-free MuJoCo FK |
| **4,096 Prototypes** | `core-index` | Deterministic `core_index.json` |
| **LAFAN1 Eval & Pack** | `lafan1 --mode both` | `full-40` & `windows-862` eval stores |
| **EngineAI T800 EMR** | `retarget-t800` | 25-DoF store via upstream `EMR` |
| **Synthetic Terrain** | `terrain-demo` | Verified `<=12-box` `TerrainPack` `.npz` |

See [`DATA_PREPARATION.md`](docs/DATA_PREPARATION.md) for copy-paste commands covering BONES-SEED, LAFAN1, T800 EMR retargeting, and terrain packs.

---

## Presets

All Unitree G1 presets inherit from [`g1_default.yaml`](configs/g1_default.yaml). Full hyperparameters, host-RAM requirements, and clock details are documented in [`TRAINING_AND_EVAL.md`](docs/TRAINING_AND_EVAL.md).

| Category | Preset | Hardware & Scope | Verified Result (EMA) / Notes |
| :--- | :--- | :--- | :--- |
| **Flagship & Research** | [`g1_default.yaml`](configs/g1_default.yaml) | G1 29-DoF flat tracking (`1× H200 · 1.5 h`) | `99.97%` Uni / `95.12%` Str / `8.34` / `56.0 mm` |
| | [`g1_robust.yaml`](configs/g1_robust.yaml) | `+Strong-DR` disturbance & latency robust (`1× H200 · 1.5 h`) | `99.98%` Uni / `94.65%` Str / `519.0` (`C6`) / `305.5` (`C7`) |
| | [`g1_terrain.yaml`](configs/g1_terrain.yaml) | `FlashMimic-Terrain` 12-box (`11×11` scan; `--terrain-pack`) | `97.5%` GRAIL-20 / `95.8%` unseen / `94.79%` flat |
| | [`g1_real.yaml`](configs/g1_real.yaml) | `FlashMimic-Real` 5-pillar hardware DR (`1× H200 · 3.0 h`) | Ankle SEA + single-layer torso/CoM-X DR, uniform `1.0×` PD ([guide](docs/DEPLOYMENT_G1.md)) |
| | [`t800_default.yaml`](configs/t800_default.yaml) | EngineAI T800 25-DoF declarative `RobotSpec` (`1× H200 · 1.5 h`) | `99.68%` Uni / `91.38%` Str / `11.34 mm` / `3.43°` |
| **Fast 10–45 Min** *(opt-in)* | [`g1_h200_45m.yaml`](configs/g1_h200_45m.yaml) | `1× H200 · 45 min` (Dense critic, Actor-Muon `0.011`, `time_left`) | `99.98%` Uni / `95.36%` Str / `65.24%` LAFAN / `28/28` backflips |
| | [`g1_h200_15m.yaml`](configs/g1_h200_15m.yaml) | `1× H200 · 15 min` (Z2 critic, Actor-Muon, `time_left`) | `99.95%` Uni / `94.45%` Str / `62.10%` LAFAN / `28/28` backflips |
| | [`g1_h200_10m.yaml`](configs/g1_h200_10m.yaml) | `1× H200 · 10 min` (Z2 critic, Actor-Muon, `time_left`) | `99.94%` Uni / `93.79%` Str / `60.09%` LAFAN |
| | [`g1_rtx4090_15m.yaml`](configs/g1_rtx4090_15m.yaml) | `1× RTX 4090 24 GB · 15 min` (`< 20 GiB` VRAM, Actor-Muon) | `99.90%` Uni / `91.42%` Str / `28/28` backflips |
| | [`g1_rtx4090_10m.yaml`](configs/g1_rtx4090_10m.yaml) | `1× RTX 4090 24 GB · 10 min` (`< 20 GiB` VRAM, Z2 critic) | `99.82%` Uni / `89.53%` Str / `26.7/28` backflips |
| **Consumer & Workstation UVA** | [`g1_rtx5090_32gb.yaml`](configs/g1_rtx5090_32gb.yaml) | `1× RTX 5090 32 GB · 3.0 h` (`cpu_pinned`, `>= 64 GiB` RAM) | `99.95%` Uni / `94.71%` Str / `27.1 GiB` VRAM |
| | [`g1_rtx4090_24gb.yaml`](configs/g1_rtx4090_24gb.yaml) | `1× RTX 4090 24 GB · 1.5 h` (`cpu_pinned`, `>= 64 GiB` RAM) | `99.89%` Uni / `92.99%` Str / `19.24 GiB` VRAM |
| | [`g1_l40s_45gb.yaml`](configs/g1_l40s_45gb.yaml) | `1× L40S 45 GB · 4.87 h` (`cpu_pinned`, `>= 96 GiB` RAM) | `99.988%` Uni / `95.064%` Str / `40.19 GiB` VRAM |
| | [`g1_rtx4090_48gb.yaml`](configs/g1_rtx4090_48gb.yaml) | `1× RTX 4090 48 GB` workstation (`cpu_pinned`, `>= 96 GiB` RAM) | `230,850`-update UVA workstation template |

<details>
<summary>0-GPU config validation & fast-preset launch commands</summary>

```bash
# 0-GPU config validation (generate data/demo_terrain_pack.npz first via `flashmimic-prepare-data terrain-demo --output data/demo_terrain_pack.npz`)
uv run flashmimic-train --config configs/g1_default.yaml --output-dir runs/g1_default --validate-only
uv run flashmimic-train --config configs/g1_terrain.yaml --terrain-pack data/demo_terrain_pack.npz --output-dir runs/g1_terrain --validate-only
uv run flashmimic-train --config configs/t800_default.yaml --output-dir runs/t800_default --validate-only

# Fast 10–45 min preset launch (after `docs/DATA_PREPARATION.md` builds data/g1_bones_store, data/g1_bones_mmap, data/g1_core_index.json; swap --config for g1_rtx4090_15m.yaml, g1_h200_10m.yaml, g1_h200_15m.yaml, or g1_h200_45m.yaml)
uv run flashmimic-train --config configs/g1_rtx4090_10m.yaml \
  --motion-manifest data/g1_bones_store/manifest.json \
  --mmap-sidecar data/g1_bones_mmap \
  --core-index data/g1_core_index.json \
  --clip-blacklist configs/data/g1_flat_blacklist.json \
  --output-dir runs/g1_rtx4090_10m
```

</details>

---

## Benchmarks

### 1. Fast 10–45 Minute Presets (`1× H200` & `1× RTX 4090 24 GB`, 3-Seed EMA)

Five opt-in fast presets pair compact deduplicated FP16 replay, `paired_1x` Z2-equivariant actors, batched actor-only Muon, asymmetric critic `time_left` (keeping the `1749D` actor & ONNX ABI unchanged), and wall-clock schedules (`10–15 min` sprints use the Z2 `paired_1x` critic; the `45 min` flagship `g1_h200_45m.yaml` keeps the full-width Dense Critic to match/surpass the `1.50 h` baseline in half the wall clock; all off by default in standard presets):

| Preset | HW · Wall | `n` | VRAM | Uni (%) | Strict (%) | L | Drift | LAFAN Str. | Flips | Sim2Sim |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`g1_h200_45m.yaml`](configs/g1_h200_45m.yaml) | `H200 · 45 m` | 3 | `133.4G` | `99.98` | `95.36` | `8.29` | `56.0` | `65.24%` | `52.3/58` | `8/8` (`<2.8e-6`) |
| [`g1_h200_15m.yaml`](configs/g1_h200_15m.yaml) | `H200 · 15 m` | 3 | `133.4G` | `99.95` | `94.45` | `9.03` | `65.7` | `62.10%` | `50.7/58` | `8/8` (`<1.8e-6`) |
| [`g1_h200_10m.yaml`](configs/g1_h200_10m.yaml) | `H200 · 10 m` | 3 | `132.5G` | `99.94` | `93.79` | `9.40` | `71.0` | `60.09%` | `50.3/58` | `8/8` (`<2.2e-6`) |
| [`g1_rtx4090_15m.yaml`](configs/g1_rtx4090_15m.yaml) | `4090 · 15 m` | 3 | `19.5G` | `99.90` | `91.42` | `10.53` | `83.7` | `50.93%` | `49.7/58` | `8/8` (`<1.8e-6`) |
| [`g1_rtx4090_10m.yaml`](configs/g1_rtx4090_10m.yaml) | `4090 · 10 m` | 3 | `19.3G` | `99.82` | `89.53` | `11.47` | `97.0` | `45.51%` | `49.0/58` | `8/8` (`<1.0e-6`) |

*All five fast presets are 3-seed EMA verified with `3/3` ONNX Gate 1 (`< 1e-5` on exact `[1, 1749] -> [1, 29]` ABI) and `8/8` raw CPU MuJoCo Sim2Sim; `g1_h200_45m.yaml` (`95.39%` SWA, `203.1 mm` LAFAN drift) and both 15-minute presets hit `28/28` backflips on all 3 seeds, while `g1_rtx4090_10m.yaml` reaches `26.7/28` backflips under `20 GiB` VRAM.*

### 2. Single-GPU Consumer & Workstation Scaling (`129,430` Clips, Host-Pinned UVA)

| Run | Time | `n` | VRAM | Uni (%) | Strict (%) | L (mm) | Drift | LAFAN Str. | LAFAN L / Drift | CPU ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`H200 · EMA`** | `1.50 h` | 3 | Resident | `99.97` | `95.12` | `8.34` | `56.0` | `62.45%` | `14.80 / 213.4` | `1.32` |
| **`L40S · 45 GB EMA`** | `4.87 h` | 1 | `40.19 GiB` | `99.988` | `95.064` | `8.36` | `56.2` | `64.97%` | `14.66 / 203.5` | `1.32` |
| **`RTX 5090 · EMA`** | `3.00 h` | 2 | `27.1 GiB` | `99.95` | `94.71` | `8.53` | `59.1` | `62.10%` | `15.41 / 231.6` | `1.58/1.92` |
| `RTX 5090 · SWA` | `3.00 h` | 2 | `27.1 GiB` | `99.95` | `94.75` | `8.58` | `59.0` | `61.72%` | `15.46 / 232.5` | `1.38/1.28` |
| **`RTX 4090 · 24 GB EMA`** | `1.50 h` | 1 | `19.24 GiB` | `99.89` | `92.99` | `9.70` | `76.6` | `54.29%` | `17.55 / 278.7` | `1.35` |

*Extended `RTX 4090 24 GB` run (`6.11 h`, `19.21 GiB`): `99.98%` Uni / `94.72%` Strict / `8.43 mm` L / `56.4 mm` Drift / `61.91%` LAFAN Strict / `1.14 ms` CPU. See [`TRAINING_AND_EVAL.md`](docs/TRAINING_AND_EVAL.md) for host RAM and preset clock details.*

### 3. Core Flagship Comparison (`129,430` Clips & `LAFAN1-862`)

*Matched budget: `1× H200`, `1.50 h`, deterministic eval (`seed=7`). `L` denotes `body_local_m × 1000` (see [`TRAINING_AND_EVAL.md`](docs/TRAINING_AND_EVAL.md)).*

| Method | HW · Wall | `n` | LAFAN Pass / Str. | LAFAN L / Drift / Jerk | Uni (%) | Strict (%) | L (mm) | Drift (mm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *SONIC* | `128×L40 · 168 h` | 1 | `790.0 / 576.0` | `31.51 / 410.7 / 156.7` | `99.83` | `96.23` | `27.33` | `106.9` |
| *MimicNow (Official)* | `5090 · 0.25 h` | 1 | `827.0 / 411.0` | `28.00 / 271.6 / 164.9` | `99.98` | `93.49` | `20.82` | `76.7` |
| *PartyMimic* | `H200 · 1.50 h` | 3 | `815.3 / 487.3` | `17.14 / 435.4 / 182.6` | `99.98` | `95.00` | `9.91` | `136.3` |
| `FlashMimic +Strong-DR` | `H200 · 1.50 h` | 2 | `800.5 / 524.0` | `15.39 / 225.5 / 176.5` | `99.98` | `94.65` | `8.65` | `59.9` |
| **`FlashMimic` (EMA)** | **`H200 · 1.50 h`** | **3** | **`795.7 / 538.3`** | **`14.80 / 213.4 / 180.8`** | **`99.97`** | **`95.12`** | **`8.34`** | **`56.0`** |

<details>
<summary>Full 15-method paper comparison table & generalization/stress/world-model details</summary>

| Method | HW · Wall | `n` | LAFAN Pass / Str. | LAFAN L / Drift / Jerk | Uni (%) | Strict (%) | L (mm) | Drift (mm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *SONIC* | `128×L40 · 168 h` | 1 | `790.0 / 576.0` | `31.51 / 410.7 / 156.7` | `99.83` | `96.23` | `27.33` | `106.9` |
| *MimicNow (Official)* | `5090 · 0.25 h` | 1 | `827.0 / 411.0` | `28.00 / 271.6 / 164.9` | `99.98` | `93.49` | `20.82` | `76.7` |
| *MimicNow (Clean)* | `5090 · 0.25 h` | 3 | `810.0 / 390.7` | `29.61 / 295.0 / 166.1` | `99.98` | `91.99` | `21.52` | `81.0` |
| *SuperMimic-Speedrun* | `H200 · 1.00 h` | 2 | `711.5 / 327.0` | `32.72 / 245.1 / 189.8` | `99.62` | `89.06` | `21.38` | `81.1` |
| *Uni-SuperMimic (native)* | `H200 · 1.00 h` | 2 | `734.0 / 316.5` | `29.70 / 413.5 / 171.1` | `99.76` | `87.28` | `16.82` | `102.0` |
| *Same-MDP PPO (10 h)* | `H200 · 10.0 h` | 1 | `710.0 / 164.0` | `39.70 / 403.5 / 421.1` | `99.12` | `58.59` | `24.40` | `141.0` |
| *Same-MDP PPO (1.5 h)* | `H200 · 1.50 h` | 1 | `624.0 / 24.0` | `51.44 / 689.7 / 399.2` | `95.78` | `35.11` | `33.32` | `343.6` |
| *SuperMimic (Proprio)\** | `H200 · 1.50 h` | 2 | `786.0 / 303.5` | `42.31 / 430.3 / 159.2` | `99.92` | `88.12` | `23.54` | `102.3` |
| *SuperMimic (Priv.)\** | `H200 · 1.50 h` | 2 | `784.5 / 347.0` | `38.61 / 415.1 / 152.9` | `99.93` | `90.95` | `19.94` | `96.6` |
| *Uni-SuperMimic Full-DR* | `H200 · 1.50 h` | 3 | `750.3 / 311.7` | `30.28 / 441.8 / 171.6` | `99.77` | `86.58` | `17.99` | `110.9` |
| *PartyMimic* | `H200 · 1.50 h` | 3 | `815.3 / 487.3` | `17.14 / 435.4 / 182.6` | `99.98` | `95.00` | `9.91` | `136.3` |
| `FlashMimic +Strong-DR` | `H200 · 1.50 h` | 2 | `800.5 / 524.0` | `15.39 / 225.5 / 176.5` | `99.98` | `94.65` | `8.65` | `59.9` |
| **`FlashMimic` (EMA)** | **`H200 · 1.50 h`** | **3** | **`795.7 / 538.3`** | **`14.80 / 213.4 / 180.8`** | **`99.97`** | **`95.12`** | **`8.34`** | **`56.0`** |
| `FlashMimic · 15 min` | `H200 · 0.25 h` | 2 | `774.0 / 433.0` | `19.42 / 329.5 / 195.9` | `99.88` | `91.99` | `10.13` | `85.6` |
| `FlashMimic · 3 h` | `H200 · 3.00 h` | 2 | `811.0 / 536.0` | `14.56 / 211.3 / 181.1` | `99.99` | `95.08` | `8.22` | `55.6` |

- **Generalization**: Across `52` held-out actors (3-seed EMA), reaches `99.94%` survival / `94.13%` strict / `8.66 mm` L / `61.5 mm` drift; `62.45%` strict (`538.3 / 862`) on held-out `LAFAN1-862`; lowest mean root drift (`250.3 mm`) on unseen `MotionDecode-228`.
- **Acrobatics (`42` flips)**: `41.5/42` in `30 min`, `41.0/42` at `1.50 h` (3-seed mean), and `42.0/42` with `+Strong-DR`, `3.00 h`, or unseen-actor splits; removing prototype hard-tail sampling drops to `0.0/42`.
- **Disturbance Stress (`LAFAN1-862` strict)**: Sustains `545.0/862` under a `0.5 m/s` lateral push (`C1a`, vs. `557.3` nominal); under `60 ms` delay (`C6`) and combined disturbances (`C7`), `+Strong-DR` reaches `519.0` and `305.5` (EMA) / `309.5` (SWA), vs. SONIC (`381.0` and `240.0`).
- **Same-Engine World-Model Comparison (`1× H200`, `n=2`)**: Relative to flat `0-DR` (`1.00×` 8-step MSE), a learned world-model BPTT baseline reaches `2.73×` MSE on 121-D terrain, `3.77×` on held-out ground contacts (`12.5%` vs. `70.8%` pass), and `5.59×` under strong DR + latency (`7.8%` vs. `53.1%` strict), while retaining higher survival on supine floor recovery.

</details>

### 4. Terrain, Multi-Robot & Real-World Unitree G1

- **`FlashMimic-Terrain` (`11×11` scan + annealing, `n=2`)**: `19.50±0.50/20` GRAIL-20 (`97.5%`), `11.50±0.50/12` unseen terrain (`95.8%`), `10/10` platforms, `8/8` flat (`37.50±0.50/38` total vs. `21.00±2.00/38` with scan zeroed), retaining `99.94%` survival / `94.79%` flat strict (`−0.33 pp` vs. `95.12%`). Activates automatically via `--terrain-pack <path.npz>`.
- **`EngineAI T800` (25-DoF, `1× H200 · 1.50 h`, `n=2`, `129,778` clips)**: `99.68%` survival / `91.38%` strict / `11.34 mm` L / `87.9 mm` drift / `3.43°` orientation error (`779.0` LAFAN1 pass / `444.5` strict).
- **`FlashMimic-Real` (Unitree G1 29-DoF, onboard proprioception)**: `40/40` fall-free hardware trials across `10` motions (`490 s`, `2.65 ms` mean onboard CPU at `50 Hz`, `4.10°` joint RMSE / `1.18°` IMU tilt RMSE). [`g1_real.yaml`](configs/g1_real.yaml) packages the single-stage 5-pillar hardware-DR recipe (parallel ankle SEA DR + single-layer torso mass & `CoM-X` DR, honest roll PD DR, unified smoothness & settle DR) for uniform `1.0×` PD deployment without clamping patches (see [`DEPLOYMENT_G1.md`](docs/DEPLOYMENT_G1.md)).

---

## Sim2Sim & Real-Robot Deployment

```bash
# Export static ONNX + deploy.yaml and pack evaluation motions
uv run flashmimic-export --checkpoint runs/g1_default/actor_ema.pt --output-dir bundles/g1_default
uv run python deploy/export_motion_pack.py \
  --source-manifest data/lafan1_g1/windows862/manifest.json \
  --run-config runs/g1_default/config.json \
  --output-dir bundles/g1_default/motions

# Zero-trust CPU MuJoCo Sim2Sim verification (runs mesh-free by default; pass --mesh-dir <stl_dir> for STL visuals)
uv run flashmimic-sim2sim \
  --policy-dir bundles/g1_default \
  --motion-dir bundles/g1_default/motions \
  --output-dir bundles/g1_default/sim2sim_report

# Optional pure-CPU interactive Viser browser viewer (keeps MJWarp installed; runs mesh-free by default)
uv sync --extra mjwarp --extra viewer
uv run python deploy/sim2sim_viser.py \
  --onnx bundles/g1_default/exported/policy.onnx \
  --deploy-yaml bundles/g1_default/params/deploy.yaml \
  --motion bundles/g1_default/motions/manifest.json \
  --host 127.0.0.1 --port 8080

# Offline deploy.yaml safety check & C++17 unit tests
uv run python deploy/flashmimic_contract.py --verify-deploy-yaml bundles/g1_default/params/deploy.yaml
make cpp-test
```

See [`DEPLOYMENT_G1.md`](docs/DEPLOYMENT_G1.md) and [`INTEGRATION.md`](deploy/unitree_rl_lab/INTEGRATION.md) for C++17 `unitree_rl_lab` deployment and preflight checks.

---

## Key Design

- **Off-Policy FlashSAC in Rigid-Body Physics**: Pairs a batch-independent `SimBaV2 ResRMS` equivariant residual actor (exact left-right symmetry on Unitree G1) with a multi-horizon 4-channel `Vector-C51` distributional critic, `UTD=2`, prioritized replay, `1.0 s` 10-frame multi-scale lookahead, prototype hard-tail sampling, and physics-feasible DR ([`g1_default.yaml`](configs/g1_default.yaml)).
- **Single-GPU Consumer Scaling (`24–48 GB` VRAM)**: Host-pinned UVA motion streaming ([`pinned_motion_table.py`](src/flashmimic/tasks/pinned_motion_table.py)) trims motion-store VRAM from `42.49` to `0.082 GiB`, running all `129,430` clips unsharded on **RTX 4090 (24 GB)**, **RTX 5090 (32 GB)**, and **L40S (45 GB)**.
- **UniLab `TorchEnv` Direct (`0.365%` Overhead)**: [`unilab_direct.py`](src/flashmimic/engine/unilab_direct.py) wraps `unisim`'s `MjwarpBackend` in static-shape CUDA Graphs with idempotent `unilab.tasks` registration (`FlashMimicDirectG1Tracking`, `FlashMimicDirectT800Tracking`).
- **Deployment Parity & Interactive Viewer**: Static ONNX export, zero-trust CPU MuJoCo Sim2Sim verifier ([`sim2sim_mujoco.py`](deploy/sim2sim_mujoco.py), `1.32 ms` CPU, `< 2×10⁻⁶` parity), optional interactive Viser viewer ([`sim2sim_viser.py`](deploy/sim2sim_viser.py)), offline `deploy.yaml` checks, and a C++17 `unitree_rl_lab` FSM ([`DEPLOYMENT_G1.md`](docs/DEPLOYMENT_G1.md)).

---

## Repository Structure

```text
FlashMimic/
├── .agents/skills/flashmimic/  # Bundled Agent Skill & 0-GPU contract/eval verifiers
├── configs/                    # base.yaml + G1 (default/robust/real/terrain/10m/15m/45m/24G/32G/45G/48G) + T800
├── deploy/                     # ONNX export, CPU MuJoCo Sim2Sim + Viser viewer, C++17 unitree_rl_lab FSM
├── docs/                       # Installation, data preparation, training/eval, and G1 deployment guides
├── src/flashmimic/
│   ├── algorithms/             # FlashSAC, SimBaV2 ResRMS, Vector-C51, SIR-PER, mirror, compact replay
│   ├── assets/                 # Unitree G1 29-DoF & EngineAI T800 25-DoF MJCF templates (meshes external)
│   ├── cli/                    # CLIs (train, eval, export, sim2sim, prepare-data, download-weights)
│   ├── data/                   # Motion manifest & mmap sidecar utilities
│   ├── engine/                 # MJWarp engine, UniLab TorchEnv Direct wrapper, scheduler & runner
│   ├── evaluation/             # Evaluation harness, Strict/SuperMimic protocols, GMT metrics
│   ├── robots/                 # Unified RobotSpec definitions (Unitree G1 & EngineAI T800)
│   └── tasks/                  # Shared constants, analytical 12-box terrain, CPU-pinned UVA motion table
├── tests/                      # Contract, schedule, skill, RobotSpec, terrain, C++17 parity, fast presets
└── weights/                    # Pretrained weights registry (SHA-256 manifest)
```

### UniLab Ecosystem

- **`main` (Default)**: Built on **UniLab `TorchEnv` (Direct mode)** with idempotent `unilab.tasks` registration (`FlashMimicDirectG1Tracking`, `FlashMimicDirectT800Tracking`). Pinned versions live in [`pyproject.toml`](pyproject.toml) and [`INSTALLATION.md`](docs/INSTALLATION.md).
- **`mba` (Separate Branch)**: Standard **UniLab Manager-Based Architecture (`ManagerBasedRLEnv`)** reference implementation maintained on the standalone `mba` branch to keep `main` lean.

---

## Documentation

- [Project Page](https://flashmimic.github.io)
- [Paper (arXiv:2612.45543)](https://arxiv.org/abs/2612.45543)
- [Pretrained Checkpoint (Hugging Face — G1 H200 1.5h EMA Sim2Sim)](https://huggingface.co/caozx1110/FlashMimic)
- [Installation Guide](docs/INSTALLATION.md)
- [Data Preparation Guide](docs/DATA_PREPARATION.md)
- [Training & Evaluation Guide](docs/TRAINING_AND_EVAL.md)
- [Unitree G1 Deployment Guide](docs/DEPLOYMENT_G1.md)
- [Agent Skill Reference](.agents/skills/flashmimic/SKILL.md)
- [Pretrained Weights Registry](weights/README.md)

## Acknowledgements

FlashMimic builds upon and interfaces with the following open-source projects, research codebases, robot descriptions, and public datasets (see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for license terms and attribution notices):

- **Frameworks & Simulation**: [UniLab](https://github.com/Motphys/UniLab) and [unisim](https://github.com/unilabsim/unisim) (`TorchEnv` Direct interface and `MjwarpBackend`), [MuJoCo](https://github.com/google-deepmind/mujoco) (native CPU Sim2Sim verification), and [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) (GPU-accelerated batched physics simulation).
- **Algorithmic Foundations & Tracking References**: [FlashSAC](https://github.com/Holiday-Robot/FlashSAC) and [SimBaV2](https://github.com/DAVIAN-Robotics/SimbaV2) (off-policy RL and hyperspherical residual network foundations), alongside [SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl), [BeyondMimic (`whole_body_tracking`)](https://github.com/HybridRobotics/whole_body_tracking), and [SuperMimic](https://github.com/HybridRobotics/supermimic) (whole-body tracking conventions, future lookahead formulation, and evaluation protocols).
  - **[Muon](https://kellerjordan.github.io/posts/muon/)** (Keller Jordan et al.) for orthogonalized hidden-matrix optimization used in our fast-training presets (`HybridMuonAdamW`).
  - **[QMimic](https://github.com/thomasbi1/qmimic)** (ETH Zurich / Amazon FAR) for inspiring the Z2-equivariant critic, action-only first-pass pruning, Muon adoption, and asymmetric critic `time_left` observation in our fast-training presets.
- **Robot Descriptions, Retargeting & Deployment**: [Unitree RL Lab](https://github.com/unitreerobotics/unitree_rl_lab) (Unitree G1 29-DoF C++17 FSM deployment scaffold), [unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2) (low-level robot communication interface), [unitree_ros](https://github.com/unitreerobotics/unitree_ros) (Unitree G1 description and mesh source), and [EMR](https://github.com/Beat-in-our-hearts/EMR) (optional EngineAI T800 25-DoF SMPL-X retargeting; T800 MJCF template is BSD 3-Clause, see [`src/flashmimic/assets/t800/LICENSE.txt`](src/flashmimic/assets/t800/LICENSE.txt)).
- **Inference & Visualization**: [ONNX Runtime](https://github.com/microsoft/onnxruntime) (static CPU and onboard G1 policy inference) and [Viser](https://github.com/viser-project/viser) (optional interactive 3D browser Sim2Sim viewer).
- **Public Motion & Terrain Datasets** *(not redistributed)*: [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed), [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) (Unitree G1 CSVs via [LAFAN1 Retargeting Dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)), and [GRAIL](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Locomanipulation-GRAIL).

## Citation

If you find FlashMimic useful in your research, please cite our paper:

```bibtex
@article{cao2026flashmimic,
  title         = {FlashMimic: Fast and Precise General Humanoid Motion Tracking with Model-Free RL},
  author        = {Cao, Zhanxiang and Wang, Simiao and Yu, Mingrui and Huang, Jiaxi and Qin, Liangyu and Li, Xiaofan and Zhan, Tianyue and Li, Haoyang and Yan, Liyun and Zhang, Yang and Zhu, Keqi and Chen, Yizhi and Fu, Shengcheng and Huang, Chuxuan and Zhong, Jiangwei and Sun, Qiao and Zhang, Chen and Cui, Hanqing and Jia, Yufei and Gao, Yue},
  journal       = {arXiv preprint arXiv:2612.45543},
  year          = {2026},
  eprint        = {2612.45543},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.45543}
}
```

FlashMimic is built on the [UniLab](https://github.com/Motphys/UniLab) ecosystem; please also consider citing UniLab:

```bibtex
@article{jia2026unilab,
  title         = {UniLab: A Heterogeneous Architecture for Robot RL Beyond GPU-Dominant Paradigms},
  author        = {Jia, Yufei and Cao, Zhanxiang and Yu, Mingrui and Zhang, Heng and Chen, Shenyu and Jiang, Dixuan and Li, Meng and Li, Xiaofan and Liu, Yiyang and Wu, Junzhe and Li, Zheng and Fang, XiLin and Tsui, Ting-Yu and Fu, Shengcheng and Li, Haoyang and Wang, Anqi and Wang, Zifan and Zhu, Dongjie and Cao, Chenyu and Huang, Zhenbiao and Zheng, Ziang and Lu, Jie and Ma, Xin and Wei, Zhengyang and Zhao, Xiang and Zhan, Tianyue and He, Ye and Chen, Yuxiang and Jiang, Yizhou and Li, Yue and Ge, Haizhou and Dong, Yuhang and Jia, Fan and Zhang, Ziheng and Zhang, Meng and Deng, Xiwa and Chen, Zhixing and Shao, Hanyang and Dong, Chenxin and Li, Yixuan and Chen, Yizhi and Chen, Bokui and Zhang, Kaifeng and Cui, Hanqing and Qin, Yusen and Huang, Ruqi and Han, Lei and Wang, Tiancai and Li, Xiang and Gao, Yue and Zhou, Guyue},
  journal       = {arXiv preprint arXiv:2605.30313},
  year          = {2026},
  url           = {https://arxiv.org/abs/2605.30313}
}
```

## License

FlashMimic is released under the [Apache License 2.0](LICENSE). See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for third-party attributions.
