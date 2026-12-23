# Training & Evaluation Guide

FlashMimic trains whole-body humanoid motion tracking policies on **UniLab `TorchEnv` (Direct mode)** or the standalone MJWarp `TrainingEngine` (`unilab==1.7.0`, `unisim-core==2.11.1`, `mujoco>=4.1.0,<4.3`, `mujoco-warp>=4.1.0,<4.3`).

## Available Presets

| Config | Robot | Role | Key Settings |
| :--- | :--- | :--- | :--- |
| `configs/g1_default.yaml` | Unitree G1 (29-DoF) | Default **FlashMimic** (`1×H200`, EMA) | 1.0 s 10-frame lookahead, dual-channel EE refinement, prototype hard-tail sampling, PER alpha curriculum |
| `configs/g1_robust.yaml` | Unitree G1 (29-DoF) | All-weather **FlashMimic-Robust** (`1×H200`, SWA) | Stronger low-friction stratification, wrist-load DR, late control-delay ramp `[0.30, 0.70]` |
| `configs/g1_terrain.yaml` | Unitree G1 (29-DoF) | **FlashMimic-Terrain** template (default OFF) | `terrain_enabled: false`, `terrain_box_slots: 0`, `terrain_prob_knots: null` |
| `configs/g1_rtx4090_24gb.yaml` | Unitree G1 (29-DoF) | Single-GPU **RTX 4090 24 GB** (`17.54 GiB`, `5.27 h`, EMA) | `motion_table_storage: cpu_pinned`, `num_envs: 3072`, `replay_buffer_n: 256`, `updates_per_env_step: 1` (1:1 UTD parity) |
| `configs/g1_rtx4090_48gb.yaml` | Unitree G1 (29-DoF) | Single-GPU **RTX 4090 48 GB** (`41.18 GiB`, `4.32 h`, EMA) | `motion_table_storage: cpu_pinned`, `num_envs: 6144`, `replay_buffer_n: 384`, `updates_per_env_step: 2` (1:1 UTD parity) |
| `configs/g1_l40s_45gb.yaml` | Unitree G1 (29-DoF) | Single-GPU **NVIDIA L40S 45 GB** (`41.29 GiB`, `4.62 h`, EMA) | `motion_table_storage: cpu_pinned`, `num_envs: 6144`, `replay_buffer_n: 384`, `updates_per_env_step: 2` (1:1 UTD parity) |
| `configs/t800_default.yaml` | EngineAI T800 (25-DoF) | Multi-robot preset (`RobotSpec`, `1×H200`, `1.50 h`, EMA) | 25-DoF ABI, per-joint VFF (`kd/kp`), per-DoF target entropy (`final_sigma: 0.12`), symmetric `J12_TORSO_YAW` mirror guard |

## 0-GPU Validation & Preflight

All presets fail closed when `source_core_index` is unset unless `--core-index` (verified against `source_core_sha256`) or explicit `--allow-uniform-fallback` is supplied:

```bash
# Validate full merged runnable config, RobotSpec, curriculum schedule & core-index SHA-256
flashmimic-train \
  --config configs/g1_default.yaml \
  --core-index "$FLASHMIMIC_CORE_INDEX" \
  --output-dir runs/g1_default \
  --validate-only

# Standalone 0-GPU contract check via the bundled Agent Skill
python3 .agents/skills/flashmimic/scripts/check_contract.py config configs/g1_default.yaml \
  --base-config configs/base.yaml \
  --allow-uniform-fallback \
  --require-runnable
```

## Launching Training

```bash
# Default: UniLab TorchEnv Direct backend
flashmimic-train \
  --config configs/g1_default.yaml \
  --motion-manifest "$FLASHMIMIC_MOTION_MANIFEST" \
  --mmap-sidecar "$FLASHMIMIC_GLOBAL_MMAP_SIDECAR" \
  --core-index "$FLASHMIMIC_CORE_INDEX" \
  --progress-clock wall_clock \
  --seed 42 \
  --output-dir runs/g1_default

# Optional: cap update count or switch to standalone native MJWarp TrainingEngine
flashmimic-train \
  --config configs/g1_robust.yaml \
  --backend native \
  --motion-manifest "$FLASHMIMIC_MOTION_MANIFEST" \
  --mmap-sidecar "$FLASHMIMIC_GLOBAL_MMAP_SIDECAR" \
  --allow-uniform-fallback \
  --progress-clock updates \
  --max-updates 1000 \
  --output-dir runs/g1_robust_smoke
```

Key runtime CLI flags:
- `--backend {direct,native}` — Choose UniLab `TorchEnv` Direct (default) or native `TrainingEngine`.
- `--motion-store-dir <path>` / `--mmap-sidecar <path>` — Bind a contiguous `mmap` sidecar prepared by `flashmimic-prepare-data mmap`.
- `--progress-clock {wall_clock,updates}` — Declare a single authoritative clock for curriculum progression.
- `--core-index <path>` / `--source-core-sha256 <hex>` / `--expected-eligible-sha256 <hex>` / `--allow-uniform-fallback` — Bind a SHA-256-verified prototype core index (with corpus order proof) or explicitly opt into failure-bin + inverse-sqrt coverage sampling.
- `--max-updates <int>` / `--max-env-steps <int>` — Bound the timed training window for short probes or smoke runs.

## Programmatic Runner Entry Point

```python
from flashmimic.config import load_config
from flashmimic.engine.runner import AssetSpec, run_training

cfg = load_config("configs/g1_default.yaml", core_index="/path/to/core_index.json")
assets = AssetSpec(
    backend="direct",
    motion_store_dir="/path/to/motion_store",
    motion_manifest_path="/path/to/motion_store/manifest.json",
)
# result = run_training(cfg, assets=assets, output_dir="runs/g1_default")
```

## Evaluation Protocols & Audit

`flashmimic-eval` evaluates portable actor packs (`actor_ema.pt` / `actor_swa.pt`) or full learner checkpoints (Unitree G1 or EngineAI T800) using native CPU MuJoCo (`--device cpu`) or batched GPU MJWarp (`--device cuda:0`, default `--device auto`), measures actual compiled MuJoCo actuator PD/torque/armature/scale alignment against the canonical training contract, and writes `summary.json`, single-policy `eval_summary.json`, `per_clip.csv`, and `clips.npz`:

```bash
# Automatic device selection (cuda:0 on GPU hosts, native CPU MuJoCo on CPU-only hosts)
flashmimic-eval \
  --checkpoint runs/g1_default/actor_ema.pt \
  --manifest /path/to/eval_manifest.json \
  --protocol supermimic \
  --output-dir evals/g1_default

# Verify evaluation summary conservation, PD alignment, and single-weight-type integrity
python3 .agents/skills/flashmimic/scripts/check_eval.py evals/g1_default/eval_summary.json --require-pd-aligned
```

> **CPU vs GPU note**: Native CPU MuJoCo evaluation (`--device cpu`) executes exact deterministic single-clip rollouts on macOS/Linux without a GPU (supply `--mesh-dir` or `--xml-path` when external robot meshes are stored outside UniLab's asset hub); full 129k BONES-SEED sweeps require `--device cuda:0` with `mujoco-warp>=4.1.0`.

- **SuperMimic (`Uni`)**: Unified tracking success threshold, pelvis-local `MPJPE-L`, `PCK@50`, and mean pelvis `Drift`.
- **Strict (`Nat`)**: Adaptive height/orientation/foot thresholds matching the onboard deployment safety contract.
