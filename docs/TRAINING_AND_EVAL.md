# Training & Evaluation Guide (`FlashMimic v2`)

`main` runs **`FlashMimic v2`** on **UniLab `TorchEnv` (Direct mode)** (`unilab==1.7.0`, `unisim-core==2.11.1`, `mujoco>=4.1.0,<4.3`, `mujoco-warp>=4.1.0,<4.3`).

> For the frozen `v1` Manager-Based (MBA) configs (`w30`/`w90`/`w120`/`w180`), historical single-variable ablations, and `v1` training loop, switch to the read-only **`legacy/v1-unilab-mba`** branch (`git checkout legacy/v1-unilab-mba`).

## Available v2 Recipes

| Config | Robot | Role | Key Settings |
| :--- | :--- | :--- | :--- |
| `configs/flashmimic_v2_f5.yaml` | Unitree G1 (29-DoF) | Default best (`F5 EMA`) | `A1-Lookahead`, `v2_dual_ee`, `v3` hard-tail, `c51_per` alpha curriculum |
| `configs/flashmimic_v2_f6_robust.yaml` | Unitree G1 (29-DoF) | Robust / high-C7 (`F6`) | Stronger low-friction stratification, wrist-load DR, late delay ramp |
| `configs/flashmimic_v2_f5_terrain.yaml` | Unitree G1 (29-DoF) | Terrain template (default OFF) | `terrain_box_slots: 0`, `terrain_elevation_grid: false`, `terrain_prob_knots: null` |
| `configs/flashmimic_v2_t800_f5.yaml` | EngineAI T800 (25-DoF) | Multi-robot migration (`RobotSpec`) | 25-DoF ABI, per-joint VFF (`kd/kp`), symmetric `J12_TORSO_YAW` mirror guard |

## Config Validation

```bash
flashmimic-train \
  --config configs/flashmimic_v2_f5.yaml \
  --motion-manifest "$FLASHMIMIC_MOTION_MANIFEST" \
  --core-index "$FLASHMIMIC_CORE_INDEX" \
  --output-dir runs/v2_f5 \
  --validate-only
```

## Launching via UniLab `TorchEnv` Direct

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

## Evaluation Protocols

```bash
flashmimic-eval \
  --checkpoint runs/v2_f5/model_ema.pt \
  --manifest /path/to/eval_manifest.json \
  --protocol supermimic \
  --output-dir evals/v2_f5
```

- **SuperMimic (`Uni`)**: Unified tracking success threshold, pelvis-local `MPJPE-L`, `PCK@50`, and mean pelvis `Drift`.
- **Strict (`Nat`)**: Adaptive height/orientation/foot thresholds matching the onboard deployment safety contract.
