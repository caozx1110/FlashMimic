# Training & Evaluation Guide

FlashMimic trains whole-body humanoid motion tracking policies on **UniLab `TorchEnv` (Direct mode)** or the standalone MJWarp `TrainingEngine` (`unilab==1.7.0`, `unisim-core==2.11.1`, `mujoco>=4.1.0,<4.3`, `mujoco-warp>=4.1.0,<4.3`).

## Available Presets

| Config | Robot | Role & Clock Contract | Key Settings |
| :--- | :--- | :--- | :--- |
| `configs/g1_default.yaml` | Unitree G1 (29-DoF) | Default **FlashMimic** (`1×H200`, `90 min` wall-clock / `230,850` schedule horizon, EMA) | Multi-horizon Vector-C51 (`[0.985, 0.96, 0.96, 0.96]`), exact reflection equivariance, tight acceleration gate, physics-feasible DR, 3D excitation-weighted sampling (`hard_tail`) |
| `configs/g1_robust.yaml` | Unitree G1 (29-DoF) | **FlashMimic `+Strong-DR`** (`1×H200`, `90 min` wall-clock / `230,850` schedule horizon, EMA) | Same stack + stronger low-friction stratification, wrist-load DR, late control-delay ramp `[0.30, 0.70]` |
| `configs/g1_real.yaml` | Unitree G1 (29-DoF) | **FlashMimic-Real** (`1×H200`, `180 min` wall-clock / `461,700` schedule horizon, EMA `10,000`) | Single-stage 5-pillar hardware DR: parallel ankle SEA DR (`K ∈ [200, 450] Nm/rad`, `p=0.60`), single-layer `torso_link` mass (`[-0.5, +2.5] kg`) & `CoM-X` (`[-0.015, +0.040] m`) DR, substep delay (`5–20 ms`) + compliant floor (`foot_condim: 4`), honest parallel-roll PD (`kd ∈ [0.45, 1.20]`) + `88/50 Nm` torque DR, unified 3-hotspot smoothness + auto-appended settle DR (`p=0.12`), 2-tier 29-joint obs noise, tight decoder (`2.0/3.2/0.032`), `min_log_temp: -6.35`, entropy `-16.5`; deploy with uniform `1.0×` PD & `enable_joint_limit_clamp: false` |
| `configs/g1_terrain.yaml` | Unitree G1 (29-DoF) | **FlashMimic-Terrain** template (default OFF, `90 min` wall-clock / `218,700` schedule horizon, EMA `4,737`) | Aligned to settled annealed terrain schedule (`mjwarp_nconmax: 96`, `height_hidden_dim: 256`, `SourceBalancedCriticalSampling`), default OFF (`terrain_enabled: false`) until an external terrain pack is passed via `--terrain-pack` (GRAIL box assets are hosted externally) |
| `configs/g1_l40s_45gb.yaml` | Unitree G1 (29-DoF) | Single-GPU **NVIDIA L40S 45 GB** (`230,850`-update horizon, `4.87 h`, `40.19 GiB` peak VRAM, EMA) | `motion_table_storage: cpu_pinned` (~42.49 GiB host mmap + `>= 96 GiB` host RAM recommended / `ulimit -l unlimited`), `num_envs: 6144`, `replay_buffer_n: 384` (~33.53 GiB ring), `updates_per_env_step: 2`; verified (`seed=42` train / `seed=7` eval): `99.988%` Uni / `95.064%` Strict / `8.36 mm` L / `56.2 mm` Drift / `64.97%` LAFAN1 Strict / `1.32 ms` CPU |
| `configs/g1_rtx5090_32gb.yaml` | Unitree G1 (29-DoF) | Single-GPU **RTX 5090 32 GB** (`180 min` wall-clock / `226,800` settled schedule, EMA `4,912`, SWA `[172, 174, 176, 178]` min, `27.1 GiB` peak) | `motion_table_storage: cpu_pinned` (`>= 64 GiB` minimum host RAM), `num_envs: 3072`, `replay_buffer_n: 448` (~19.56 GiB ring), `updates_per_env_step: 1`; matches paper `3.00 h` row (`206,691.5` mean upd, `94.71%` EMA / `94.75%` SWA) |
| `configs/g1_rtx4090_24gb.yaml` | Unitree G1 (29-DoF) | Single-GPU **RTX 4090 24 GB** (`90 min` wall-clock / `74,250` settled schedule, EMA `1,608`, SWA `[82, 84, 86, 88]` min, `19.24 GiB` peak) | `motion_table_storage: cpu_pinned` (`>= 64 GiB` minimum host RAM), `num_envs: 3072`, `replay_buffer_n: 256` (~11.18 GiB ring), `updates_per_env_step: 1`; matches paper `1.50 h` row (`61,241` upd, `99.89%` Uni / `92.99%` Strict / `9.70 mm` L / `76.6 mm` Drift / `90.10%` LAFAN pass / `54.29%` LAFAN Strict / `42/58` flips / `1.35 ms` mean, `1.57 ms` p99 CPU). Settled extended fixed-update run (`267,840` upd, EMA `5,801`, `6.11 h`, `19.21 GiB` peak): `99.98%` Uni / `94.72%` Strict / `8.43 mm` L / `56.4 mm` Drift / `93.35%` LAFAN pass / `61.91%` LAFAN Strict / `48/58` flips / `1.14 ms` CPU. |
| `configs/g1_rtx4090_48gb.yaml` | Unitree G1 (29-DoF) | Unmeasured **RTX 4090 48 GB** workstation template (`230,850`-update horizon, `~4–4.5 h` expected, EMA) | `motion_table_storage: cpu_pinned` (`>= 96 GiB` host RAM recommended / `ulimit -l unlimited`), `num_envs: 6144`, `replay_buffer_n: 384`, `updates_per_env_step: 2` *(archived Table VIII 4090-48 4.32 h row came from an earlier 267,840-update recipe, not this preset)* |
| `configs/g1_rtx4090_10m.yaml` | Unitree G1 (29-DoF) | Fast **10-min RTX 4090 24 GB** preset (`wall_clock_schedules: true`, `19.3 GiB` peak VRAM, 3-seed EMA) | Opt-in `compact_replay`, `critic_single_batch_bn`, `paired_1x` Z2 equivariant actor & critic (`FrozenEmbed` action-only first-layer backward), `gpu_ref_cache_frames: 64`, `num_envs: 8192`, `batch_size: 4096`, `updates_per_env_step: 3`, pure-physics aerial-inversion curriculum (`99.82%` Uni / `89.53%` Strict / `11.47 mm` L (`14.49 mm` `mpjpe_l_mm`) / `97.0 mm` Drift / `45.51%` LAFAN1 Strict / `49.0/58` flips (`26.7/28` backflips), 3/3 ONNX Gate 1 `<1.0e-6` & `8/8` raw CPU Sim2Sim; disabling the aerial-inversion floor shifts capacity to locomotion) |
| `configs/g1_rtx4090_15m.yaml` | Unitree G1 (29-DoF) | Fast **15-min RTX 4090 24 GB** Pareto preset (`wall_clock_schedules: true`, `19.5 GiB` peak VRAM, 3-seed EMA) | Same opt-in fast stack at `updates_per_env_step: 2` plus batched actor-only Muon (`lr: 0.005`, `weight_decay: 0.0`) (`99.90%` Uni / `91.42%` Strict / `10.53 mm` L (`13.01 mm` `mpjpe_l_mm`) / `83.7 mm` Drift / `50.93%` LAFAN1 Strict / `49.7/58` flips with `28/28` backflips across all 3 seeds, 3/3 ONNX Gate 1 `<1.8e-6` & `8/8` raw CPU Sim2Sim) |
| `configs/g1_h200_10m.yaml` | Unitree G1 (29-DoF) | Fast **10-min H200 141 GB** preset (`wall_clock_schedules: true`, `132.5 GiB` peak VRAM, 3-seed EMA) | Opt-in `compact_replay`, `critic_single_batch_bn`, `paired_1x` Z2 equivariant actor & critic, batched actor-only Muon (`lr: 0.02`, `weight_decay: 0.0`), asymmetric critic `critic_time_left_scale: 2.0` (`2044D` with G1 dedup preserved, `1749D` actor unchanged), `num_envs: 24576`, `batch_size: 4096`, `replay_buffer_n: 512`, `updates_per_env_step: 10`, `sprint_air_10m` (`99.94%` Uni / `93.79%` Strict / `9.40 mm` L (`11.17 mm` `mpjpe_l_mm`) / `71.0 mm` Drift / `60.09%` LAFAN1 Strict / `50.3/58` flips, 3/3 ONNX Gate 1 `<2.2e-6` & `8/8` CPU Sim2Sim) |
| `configs/g1_h200_15m.yaml` | Unitree G1 (29-DoF) | Fast **15-min H200 141 GB** Pareto preset (`wall_clock_schedules: true`, `133.4 GiB` peak VRAM, 3-seed EMA) | Opt-in `compact_replay`, `critic_single_batch_bn`, `paired_1x` Z2 equivariant actor & critic, batched actor-only Muon (`lr: 0.02`, `weight_decay: 0.0`), asymmetric critic `critic_time_left_scale: 2.0` (`2044D`), drift-weighted `vector_c51.per_channel_weights: [1.20, 1.0, 1.0, 1.0]`, `num_envs: 24576`, `batch_size: 8192`, `replay_buffer_n: 512`, `updates_per_env_step: 12`, `sprint_air_10m` (`99.95%` Uni / `94.45%` Strict / `9.03 mm` L (`10.61 mm` `mpjpe_l_mm`) / `65.7 mm` Drift / `62.10%` LAFAN1 Strict / `50.7/58` flips with `28/28` backflips across all 3 seeds; 3/3 ONNX Gate 1 `<1.8e-6` & `8/8` raw CPU Sim2Sim) |
| `configs/g1_h200_45m.yaml` | Unitree G1 (29-DoF) | Fast **45-min H200 141 GB** flagship preset (`wall_clock_schedules: true`, `182,250` schedule horizon, 3-seed EMA) | High-throughput engine (`num_envs: 24576`, `batch_size: 8192`, `replay_buffer_n: 512`, `updates_per_env_step: 12`, `compact_replay: true`, `critic_single_batch_bn: true`), `paired_1x` actor + **full-width Dense Critic** (`critic_equivariant_mode: none`), ratio-matched batched actor-only Muon (`lr: 0.011`, `20×` peak Adam `5.5e-4 -> 2.0e-5`, `tau: 0.020`), asymmetric critic `critic_time_left_scale: 2.0` (`2044D`; `1749D` actor unchanged), `hard_tail` + annealed excitation (`0.45->0.75` / inv `0.06->0.02`) (`99.98%` Uni / `95.36%` Strict (`95.39%` SWA) / `8.29 mm` L (`9.63 mm` `mpjpe_l_mm`) / `56.0 mm` Drift / `65.24%` LAFAN1 Strict (`203.1 mm` drift) / `52.3/58` flips with `28/28` backflips on 3/3 seeds; 3/3 ONNX Gate 1 `<2.8e-6` & `8/8` CPU Sim2Sim) |
| `configs/t800_default.yaml` | EngineAI T800 (25-DoF) | Multi-robot preset (`RobotSpec`, `1×H200`, `90 min` wall-clock / `261,000` horizon, EMA) | 25-DoF ABI, per-joint VFF (`kd/kp`), per-DoF target entropy (`final_sigma: 0.12`), T800 foot-clearance gates, symmetric `J12_TORSO_YAW` mirror guard |

> **Corpus Identity, Direct `.npz` Fallback, Host RAM & Reproducibility**: Presets do not hardcode corpus SHA-256 locks so custom datasets train in a single command (stores with `<= 5,000` clips load `.npz` clips directly when `--mmap-sidecar` is omitted, and omitting `--core-index` cleanly falls back to `Sampling`). For full `129k` BONES-SEED/T800 reproduction, pair `configs/data/g1_flat_blacklist.json` (`129,430` active G1 clips) or `configs/data/t800_blacklist.json` (`129,300` active T800 clips) with a `core_index.json` generated by `flashmimic-prepare-data core-index` (optional `--source-core-sha256`, `--clip-blacklist-sha256`, and `--expected-active-clips` flags remain supported for strict verification; see [`docs/DATA_PREPARATION.md`](DATA_PREPARATION.md)). A verified simulation-only **Unitree G1 H200 `1.50 h` EMA** checkpoint is published on Hugging Face ([`caozx1110/FlashMimic`](https://huggingface.co/caozx1110/FlashMimic)) via `flashmimic-download-weights --model flashmimic-g1-default-ema`; `+Strong-DR` and other variants remain train-from-scratch. Host RAM guidance for `cpu_pinned` UVA presets: **`>= 64 GiB` minimum** for 24–32 GB single-GPU presets (`RTX 4090 24 GB`, `RTX 5090 32 GB`) and **`>= 96 GiB` recommended** for 45–48 GB 6,144-env workstation templates (`L40S`, `RTX 4090 48 GB`), with `ulimit -l unlimited`.

## 0-GPU Validation & Preflight

```bash
# Validate merged runnable config, RobotSpec, and curriculum schedule (no GPU needed)
flashmimic-train --config configs/g1_default.yaml --output-dir runs/g1_default --validate-only

# Validate terrain co-training (build data/demo_terrain_pack.npz via `flashmimic-prepare-data terrain-demo --output data/demo_terrain_pack.npz`; passing --terrain-pack automatically activates 12-box terrain wiring)
flashmimic-train --config configs/g1_terrain.yaml --terrain-pack data/demo_terrain_pack.npz --output-dir runs/g1_terrain --validate-only

# Optional standalone contract check via the bundled Agent Skill
python3 .agents/skills/flashmimic/scripts/check_contract.py config configs/g1_default.yaml --require-runnable
```

## Launching Training

```bash
# Custom dataset (<= 5,000 clips load .npz directly; omitting --core-index uses Sampling)
flashmimic-train \
  --config configs/g1_default.yaml \
  --motion-manifest data/my_custom_store/manifest.json \
  --output-dir runs/my_custom

# Full BONES-SEED corpus on UniLab TorchEnv Direct (built via docs/DATA_PREPARATION.md)
flashmimic-train \
  --config configs/g1_default.yaml \
  --motion-manifest data/g1_bones_store/manifest.json \
  --mmap-sidecar data/g1_bones_mmap \
  --core-index data/g1_core_index.json \
  --clip-blacklist configs/data/g1_flat_blacklist.json \
  --progress-clock wall_clock \
  --seed 42 \
  --output-dir runs/g1_default

# Fast 10–45 minute presets (swap config for g1_rtx4090_15m.yaml, g1_h200_10m.yaml, g1_h200_15m.yaml, or g1_h200_45m.yaml)
flashmimic-train \
  --config configs/g1_rtx4090_10m.yaml \
  --motion-manifest data/g1_bones_store/manifest.json \
  --mmap-sidecar data/g1_bones_mmap \
  --core-index data/g1_core_index.json \
  --clip-blacklist configs/data/g1_flat_blacklist.json \
  --seed 42 \
  --output-dir runs/g1_rtx4090_10m
```

> **Choosing `paired_1x` EquivCritic vs. Full-Width Dense Critic**: Use `critic_equivariant_mode: paired_1x` on short `10–15 min` sprint budgets (`g1_rtx4090_10m/15m`, `g1_h200_10m/15m`) where ~2× lower critic FLOPs and exact Z2 symmetry accelerate early convergence. For `>= 30–45 min` horizons (`g1_h200_45m.yaml`, `g1_default.yaml`), switch back to the **full-width Dense Critic** (`critic_equivariant_mode: none`), pairing it on `g1_h200_45m.yaml` with `E=24,576 / UTD=12 / compact_replay`, ratio-matched `Actor-Muon` (`lr=0.011`), and asymmetric critic `time_left` to surpass the 90-minute paper flagship in half the wall clock.

> **Locomotion-focused 10-minute RTX 4090 option**: `configs/g1_rtx4090_10m.yaml` enables a pure-physics aerial-inversion curriculum (`split_inverted_tier: true`, `inverted_tier_floor: 0.26 -> 0.07`) to learn aerial flips alongside whole-body locomotion in 10 minutes. Setting `split_inverted_tier: false` and `inverted_tier_floor: 0.0` shifts capacity to general locomotion, reaching `99.81%` Uni / `90.06%` Strict / `11.35 mm` L / `98.5 mm` Drift / `48.03%` LAFAN1 Strict in 10 minutes on a single 24 GB RTX 4090.

Key runtime CLI flags:
- `--backend {direct,native}` — Choose UniLab `TorchEnv` Direct (default) or native `TrainingEngine`.
- `--motion-manifest <path>` — Path to `manifest.json` (loads `.npz` directly for `<= 5,000` clips when `--mmap-sidecar` is omitted).
- `--motion-store-dir <path>` / `--mmap-sidecar <path>` — Bind a contiguous `mmap` sidecar prepared by `flashmimic-prepare-data mmap` (required for corpora `> 5,000` clips).
- `--progress-clock {wall_clock,updates}` — Declare a single authoritative clock for curriculum progression.
- `--core-index <path>` — Optional prototype index JSON for `PrototypeCriticalSampling` (omitting falls back cleanly to `Sampling`); optional `--source-core-sha256 <hex>` verifies its digest when supplied.
- `--clip-blacklist <path>` — Optional clip blacklist JSON/JSONL (with optional `--clip-blacklist-sha256 <hex>` and `--expected-active-clips <int>`).
- `--terrain-pack <path>` — Supply an analytical 12-box terrain `.npz` pack (`AnalyticalTerrainTable.load`); automatically enables 12-box terrain training, 11×11 height scan, and `FlatTerrainMixedSampling`.
- `--max-updates <int>` / `--max-env-steps <int>` — Bound the timed training window for short probes or smoke runs.

> **Terminal vs. Periodic Artifacts**: Treat `clock.json` together with `actor_ema.pt` / `actor_swa.pt` (and `final.pt`) as the definitive terminal training outputs; `progress.json` is only a periodic live-monitoring snapshot written every `--log-interval` environment steps and may lag the final update count slightly.

## Programmatic Runner Entry Point

```python
from flashmimic.config import load_config
from flashmimic.engine.runner import AssetSpec, run_training

cfg = load_config("configs/g1_default.yaml", core_index="data/g1_core_index.json")
assets = AssetSpec(
    backend="direct",
    motion_store_dir="data/g1_bones_mmap",
    motion_manifest_path="data/g1_bones_store/manifest.json",
)
# result = run_training(cfg, assets=assets, output_dir="runs/g1_default")
```

## Evaluation Protocols & Audit

`flashmimic-eval` evaluates portable actor packs (`actor_ema.pt` / `actor_swa.pt`) or full learner checkpoints (Unitree G1 or EngineAI T800) using native CPU MuJoCo (`--device cpu`) or batched GPU MJWarp (`--device cuda:0`, default `--device auto`), measures actual compiled MuJoCo actuator PD/torque/armature/scale alignment against the canonical training contract, and writes `summary.json`, single-policy `eval_summary.json`, `per_clip.csv`, and `clips.npz`:

```bash
# Automatic device selection (cuda:0 on GPU hosts, native CPU MuJoCo on CPU-only hosts)
flashmimic-eval \
  --checkpoint runs/g1_default/actor_ema.pt \
  --manifest data/lafan1_g1/windows862/manifest.json \
  --protocol supermimic \
  --output-dir evals/g1_default

# Verify evaluation summary conservation, PD alignment, and single-weight-type integrity
python3 .agents/skills/flashmimic/scripts/check_eval.py evals/g1_default/eval_summary.json --require-pd-aligned
```

> **CPU vs GPU note**: Native CPU MuJoCo evaluation (`--device cpu`) executes exact deterministic single-clip rollouts on macOS/Linux without a GPU (supply `--mesh-dir` or `--xml-path` when external robot meshes are stored outside UniLab's asset hub); full 129k BONES-SEED sweeps require `--device cuda:0` with `mujoco-warp>=4.1.0`.

- **SuperMimic (`Uni`)**: Unified tracking success threshold, pelvis-local error `L (mm) = body_local_m × 1000` (mean pelvis-local body keypoint error), `PCK@50`, and mean pelvis `Drift` (`E_g-root`, mm). In `README.md`, `LAFAN1 Pass` (`795.7/862`) corresponds to `summary.json → unified_success_count` from an independent `--protocol supermimic` rollout.
- **Comparing `L` (`L-MPJPE`) across evaluation files**: The `README.md` / paper `L` metric (e.g., `8.34 mm` on BONES-SEED / `14.80 mm` on LAFAN1) is **`summary.json → geometry_clip_mean.body_local_m × 1000`** (pelvis-local body-frame keypoint error). By contrast, **`eval_summary.json → rows[0].mpjpe_l_mm`** (mirrored at **`summary[0].mpjpe_l_mm`**) reports `gmt_metrics_macro.mpjpe_l_mm` (translation-aligned world-axis error, typically `~9.6 mm` on BONES-SEED / `~21.7 mm` on LAFAN1) — do not compare the two directly.
- **Strict (`Nat`)**: Adaptive height/orientation/foot thresholds matching the onboard deployment safety contract. Note that on GPU MJWarp, `--protocol strict` and `--protocol supermimic` run the identical `Engine` physics loop without early partial resets; tiny borderline-clip differences across runs (e.g., 1–3 clips) reflect GPU floating-point non-associativity in MJWarp rather than a `strict` early-termination side effect.
- **Smoothness (`Jerk`)**: The `README.md` `LAFAN1 Jerk` column (`180.8 m/s³`) is a 30-body 3D jerk over each clip's surviving prefix from the paper's research evaluation harness; it is **not** emitted by the public `flashmimic-eval` CLI, and `gmt_metrics_macro.eacc_mm_per_frame2` is world-frame acceleration tracking error (`mm/frame²`), not jerk.
- **Full Cleaned BONES-SEED Evaluation (`129,430` clips)**: `flashmimic-eval` takes `--clip-indices` rather than `--clip-blacklist`. To evaluate the cleaned corpus, exclude the 350 indices/clip IDs listed in `configs/data/g1_flat_blacklist.json` from the `129,780`-clip manifest, sort the remaining `129,430` indices by `(num_frames, original_index)` for balanced batch lengths, batch them (e.g., `21 × 6,144 + 406` clips) with `--mmap-sidecar`, verify disjoint full coverage across batches, and aggregate counts / clip-weighted macro means.
- **Seeds**: Training presets default to `--seed 42`, whereas `flashmimic-eval` uses deterministic evaluation `--seed 7` by default so reported tables hold evaluation rollouts fixed across training seeds.
