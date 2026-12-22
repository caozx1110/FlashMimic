# 0-GPU Pre-Flight Contract Checklist

Run every applicable check on CPU **before** allocating GPU compute. Most expensive training failures trace back to incomplete overlay configs, silent config drops, corrupted motion frames, broken contact bitmasks/priorities, or off-policy boundary bugs.

All `check_contract.py` subcommands emit machine-readable JSON to stdout and exit `0` on pass, `1` on contract violation, and `2` on I/O or syntax error.

## 1. Configuration & Runtime Execution Path `[Contract/Check]`

For an executable pre-flight check (resolving an overlay onto a base config and verifying on-disk prototype index JSON + SHA-256):
```bash
python3 .agents/skills/flashmimic/scripts/check_contract.py config <recipe.yaml> \
  --base-config <base.yaml> --core-index <core_index.json> --verify-paths --require-runnable
# Or explicitly opt into failure-bin + coverage fallback when no prototype index is bound:
python3 .agents/skills/flashmimic/scripts/check_contract.py config <recipe.yaml> \
  --base-config <base.yaml> --allow-uniform-fallback --require-runnable
```
*(Omitting `--verify-paths` and `--require-runnable` runs a **schema-only** check; a passing schema-only check does not prove the config is runnable or that data paths exist. Note: this standalone stdlib script validates the documented static configuration schema, schedule constraints, and optional on-disk prototype index; live runtime assembly, corpus clip-order binding, and simulator buffer checks run inside the public training runner.)*

Verify all seven invariants:
1. **Overlay vs runnable completeness**: Recipe overlays (which specify only overrides over a base config) must be merged onto their base config before constructing `make_learner` or `TrainingEngine`. Fail closed if `training.use_amp`, `n_step`, `replay_batch_transform.builder`, `env.actions.joint_pos.{actuator_names,scale,decoder}`, or Critic `body_support` is missing.
2. **Fail-closed unknown keys & strict booleans**: Unknown/misspelled fields and stringified booleans (e.g., `allow_uniform_fallback: "false"`) must fail loudly rather than silently falling back or evaluating truthy.
3. **Explicit outer UTD & reachable `learning_starts`**: Pass `updates_per_env_step` explicitly (never silently defaulting to `1`), verify inner `algo.updates_per_step == 1` (unsupported inner UTD > 1 fails closed), verify `learning_starts <= replay_buffer_n` (otherwise replay never becomes ready), and reject `overlap_streams=true` combined with `env_steps_per_update > 1`.
4. **Explicit `source_core_index` semantic gate**: When prototype warm-start + failure-critical rewind (`PrototypeCriticalSampling`) is enabled, verify not only the SHA-256 digest of `source_core_index` but also its JSON semantics (`eligible` and `core` are non-empty, duplicate-free integer lists, `core` is a subset of `eligible`, and `len(eligible)` matches the training corpus clip count). If running intentionally without a prototype index, pass `allow_uniform_fallback=True` explicitly so the runner scrubs core/mode keys and logs the exact fallback distribution (`failure_bins_plus_inv_sqrt_coverage`) in the manifest.
5. **Single source of truth for curricula & clocks**: Confirm the public training runner and curriculum scheduler drive `set_schedule`, `set_delay_prob`, and `acc_weight` (shape `(1,)`) from a single declared `progress_clock` (`"wall_clock"` or `"updates"`), and assert live device tensors match at `progress = 0%, 6%, 20%, 35%, 60%, 75%, 85%, 100%`.
6. **Import path & parameter-count sanity**: Log actual `module.__file__` for learner, actor, and simulator; assert instantiated parameter counts match expectations; run a 1-step checkpoint save/load roundtrip. Never put a directory containing stale vendored packages onto `PYTHONPATH` where it shadows installed frameworks.
7. **PER-before-DirectMirror update order**: On every learner update step `s`, `per.update_beta_for_iteration(s)` and `per.update_alpha_for_iteration(s)` must execute **before** `DirectMirror` sampling and `update_cycle` (already enforced inside `FlashSAC.update()`).

## 2. Motion Corpus & Reward Scale QC `[Contract/Check]`

Run:
```bash
python3 .agents/skills/flashmimic/scripts/check_contract.py motion <clip.npz> --max-vel 120.0
```
*(This checks `.npz` array finiteness and joint velocity spikes; verify packed flat-store body/joint ordering and row width separately via store metadata.)*

- **Separate normalizer jump events & velocity origins**:
  - Under a monotonically non-decreasing running-max reward normalizer (`denom = return_max / normalized_g_max`, with `normalized_g_max = 5.0`), corrupted frames drove separate jump events such as `return_max` jumping `5.0 -> 59.7` (actual denom `11.9`) in one run and `0 -> 62,225.3` (actual denom **`12,445.0`**) in another, coinciding with sharp policy entropy surges (`<=1.1 -> 8.4–15`).
  - Distinguish **reference wraparound** (`~230 rad/s` from `120 -> 30 fps` downsampling + `±π` quaternion `slerp` without unwrapping) and **true reference flips** (`~3 rad`) from **simulated wrist impact spikes** (`549–35,129 rad/s` observed in simulation event packs) — do not conflate all three into a single quantity or assume wraparound is the sole cause of every impact spike.
- **Fixed reward denominator**: Production FlashMimic uses a fixed reward denominator (`reward_denominator_fixed: 1.58` for Unitree G1 / EngineAI T800 flat tracking) to eliminate monotonic blowup. Always re-estimate per-channel return quantiles and recalibrate the fixed denominator when porting to a new task or reward scale.
- **0-GPU physical contact QC**: Screen any new motion or paired terrain dataset on CPU for floating, penetration, and contact consistency before spending GPU compute.

## 3. MJCF Contact Bitmasks, Sole Priority & Critic Support Audit `[Contract/Check]`

Run:
```bash
python3 .agents/skills/flashmimic/scripts/check_contract.py mjcf <scene.xml> \
  --foot-bodies left_ankle_roll_link,right_ankle_roll_link \
  --support-bodies pelvis,left_hip_roll_link,left_hip_yaw_link,left_knee_link,left_ankle_roll_link,torso_link
```

- **Real floor-collision bitmask eligibility**: Non-zero `contype`/`conaffinity` alone does **not** guarantee floor contact — MuJoCo creates dynamic contacts only when `(contype_a & conaffinity_b) != 0` or `(contype_b & conaffinity_a) != 0` (and not excluded by `<exclude>`, unless overridden by explicit `<pair>`). For example, `floor (1/1)` vs `foot (2/2)` yields `0` contacts even though both are non-zero.
- **Coplanar sole geom priority**: Every floor-colliding geom on both feet must share the same `priority` strictly greater than the floor geom's priority (e.g., `priority="1"` vs floor `0`, subject to any explicit `<pair>` definitions).
  - Example (Unitree G1): **11 coplanar sole geoms per foot** (`4` spheres + `7` capsules) = **22 total** (`8` spheres + `14` capsules). Mixed priorities (`1` on spheres, `0` on capsules) cause capsules to silently inherit floor friction (`1.0`), defeating low-friction DR.
- **Runtime whole-foot friction broadcast**: Static XML checks cannot prove runtime broadcasting — always assert after environment initialization that `geom_friction[:, :, 0]` is uniform across all geoms within each environment (`shape (num_envs, 1)` broadcast). Per-geom independent sampling collapses simultaneous wet-slip probability across 11 sole geoms down to `~3.55e-7`.
- **Collision vs visual body audit**: Confirm every Critic `body_support` body mounts at least one floor-colliding geom (e.g., on Unitree G1, `shoulder_roll` is visual-only; load-bearing collision geoms live on `shoulder_yaw`, `wrist_pitch`, and `hip_yaw`). Keep ground-support filtering scoped to ground/terrain without blinding task-relevant wall/object/self contacts.

## 4. Mirror Symmetry & Asymmetric Joint Masking `[Contract/Check]`

Minimal mirror spec JSON (`mirror_spec.json`):
```json
{
  "joint_names": ["hip_l", "hip_r", "torso_yaw"],
  "mirror_joint_perm": [1, 0, 2],
  "mirror_joint_sign": [1, 1, -1],
  "joint_limits": [[-2.0, 2.0], [-2.0, 2.0], [-4.381, 1.2392]],
  "symmetric_joint_bounds": [[2, -1.2392, 1.2392]]
}
```
Run:
```bash
python3 .agents/skills/flashmimic/scripts/check_contract.py mirror mirror_spec.json
```

- Verify bijection + involution (`perm[perm[i]] == i`), paired signs (`sign[perm[i]] == sign[i]`, values in `{-1, +1}`), finite `joint_limits` (`lo <= hi`), and exact unique-index coverage of every asymmetric joint in `symmetric_joint_bounds`.
- Verify vector transform rules: polar (`Sv`), axial (`-Sω`), rotation (`SRS`), and shared mirror mask across `(obs, next_obs, critic, next_critic, actions)`.
- **Verify BOTH slow and fast paths**: A slow-path unit test does not guarantee the fused GPU `DirectMirror` path applies the row-wise asymmetric joint mask — test both.

## 5. Off-Policy Boundary Table-Driven Tests & Cold-Replay Prefill `[Contract/Check]`

Pass table-driven unit tests before trusting any new or refactored engine/replay loop:
1. **Terminal reward before carry reset**: Compute step reward on the terminal frame first, then zero episodic carry buffers (`error`, `delta`, history).
2. **Failure beats timeout**: `timeout = clip_end & (~failed)`; `done = failed | timeout`. Simultaneous failure + clip end is failure (no bootstrap).
3. **Pure-truncation bootstrap only**: Bootstrap from `terminal_obs` / `terminal_critic` (saved *before* masked auto-reset) **only** when `timeout & (~failed)`.
4. **N-step replay truncation**: 3-step accumulation must stay within the same env lane, truncate immediately at `done` or ring write frontier, and apply exact `γ^L` (`L in {1, 2, 3}`). Test ring wrap-around, simultaneous failure+timeout, untouched lanes, and terminal reference safety.
5. **1-step same-state parity (`<= 1e-6`)**: Fixed-weight rollout equivalence (`0%` eval drift) does **not** prove training-logic parity. Assert single-step same-state parity (`<= 1e-6`) on obs, reward, C51 projections, losses, and gradients.
6. **Three-phase startup (Zero-Grad Prefill -> Graph Warmup -> Timed Training)**:
   - Pure-collection prefill (`prefill_to_learning_starts=True`) must execute with **zero gradient updates**.
   - When resuming a converged checkpoint into an empty replay buffer (`Warm-Fill`), freeze learner gradients for a full cold-replay fill window (e.g., `512` env steps matching a 512-step ring capacity) before unfreezing updates — never reuse live-gradient `advance()` warmup for cold-replay fill.
   - Keep CUDA Graph / Inductor compilation warmup separate from the timed pure-training clock.

## 6. CUDA Graph Safety Checklist `[Contract/Check]`

- **Register custom CUDA RNG generators** with the captured graph so step determinism holds.
- **Persistent device tensors for dynamic schedules**: Never update dynamic schedules inside Python `reset()` once `masked_autoreset` is graphed; mutate persistent GPU tensors in-place (`acc_weight.fill_(...)` of shape `(1,)`, scalar `delay_prob_t.fill_(...)`, `p_terrain.fill_(...)`, `p_core.fill_(...)`, `p_crit.fill_(...)`) to avoid graph recapture or frozen curricula.
- **No per-step host sync in the hot loop**: Use device-side `minimum(...).clamp_min` and periodic deferred health checks; propagate real CUDA `synchronize()` `RuntimeError`s instead of swallowing them.
- **Soft vs hard solver overflow**: In MJWarp training, separate soft `LS_ITERATIONS` (`1024`) hits from hard contact/constraint overflow (`nacon > naconmax`, `nefc > njmax`, or other overflow bits) and non-finite transitions.
