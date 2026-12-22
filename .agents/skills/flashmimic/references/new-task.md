# Adapting FlashMimic to a New Task (Including FlashMimic-Terrain Co-Training)

## 1. Task Applicability Gate (By Future-Reference Availability) `[Contract/Check]`

FlashMimic's flagship humanoid tracking defaults assume **dense per-step future reference trajectories at 50 Hz**. Split decisions by whether future reference trajectories are available — do not conflate sparse rewards with absence of a reference trajectory:

| Component | Future Reference Trajectory Available | No Future Reference Trajectory (e.g., Goal-Reaching / Reference-Free Manipulation / Navigation) |
| :--- | :--- | :--- |
| **1.0 s non-uniform lookahead** (`[1,2,3,5,8,12,18,26,37,50]`) | Valid at `50 Hz` (rescale frame offsets to preserve `1.0 s` if control frequency changes) | **Do NOT use** — no future reference frames exist |
| **`reference_residual` + `VFF` action decoder** | Valid | **Do NOT use** — decode actions around neutral posture or a task-appropriate base |
| **Constant `γ = 0.96`** | `[Setup-Bounded Prior]` (~25-step / `0.5 s` effective horizon at `50 Hz`, requires dense per-step tracking reward) | **Must re-sweep `γ`** matched to physical task horizon, reward sparsity, and decision `dt` |
| **Fixed reward denominator (`1.58`) & Unitree G1 `channel_v_bounds`** | Valid for Unitree G1 / EngineAI T800 flat tracking | **Must re-estimate** from the new task's raw per-channel return quantiles |
| **Mirror augmentation (`p = 0.5`)** | Valid when robot + task goal are left-right symmetric (with row-wise asymmetric limit mask if needed) | **Disable** for asymmetric single-arm manipulation or directional tasks unless task goals mirror consistently |

## 2. Discount Horizon, Fixed Denominator & Vector-C51 Support Calibration

1. **Discount horizon by physical time**: At control period `dt`, effective geometric horizon is `dt / (1 - γ)` (`0.02 / 0.04 = 0.5 s` for `γ = 0.96` at `50 Hz`). When changing control frequency, keep physical discount time constant as an initial guess, then verify empirically.
2. **Vector-C51 true 4-channel order (`[Contract/Check]`)**:
   - `channel 0`: **`root`** (global root position/orientation/velocity/displacement + fine root terms) — G1 bounds `[-5.0, 10.0]`
   - `channel 1`: **`body`** (local body position/orientation/velocity, keypoints, limb direction cosine, fine body/joint/end-effector terms; **carries SAC entropy** via `entropy_channel_weights: [0.0, 1.0, 0.0, 0.0]`) — G1 bounds `[-12.0, 12.0]`
   - `channel 2`: **`foot`** (swing-foot clearance/lateral/contact, ankle acceleration) — G1 bounds `[-8.0, 6.0]`
   - `channel 3`: **`reg`** (residual action rate, late-window second-order action smoothness `Δ²a`, reference-aware joint limits) — G1 bounds `[-10.0, 6.0]`
   - Each channel uses `201` atoms. When redefining channels for a new task, register every reward term's raw range, weight, `dt` factor, clipping, and terminal-frame behavior.
3. **Distribution support pre-check (`[Contract/Check]`)**:
   - After 500–2,000 steps of a pilot run, verify: (a) sum of the 4 channels matches scalar reward (`<1e-5`), (b) per-channel empirical return quantiles, and (c) both lower-bound and upper-bound **endpoint clipping mass** on the C51 support (do not conflate expected value, 1-step overflow mass, and endpoint mass).
   - If a long-horizon task requires `γ = 0.99`, expand `channel_v_bounds` accordingly (e.g., `[-5, 15]` or wider per channel) to avoid clamping value gradients at support boundaries.
   - Recompute `reward_denominator_fixed` so normalized returns fit comfortably inside the chosen support without relying on an unbounded running-max normalizer.

## 3. Case Study: FlashMimic-Terrain (Flat + Paired Terrain Co-Training)

A validated workflow for extending flat whole-body tracking to static terrain traversal (platforms, stairs, obstacles) without catastrophic flat-ground forgetting:

### Pre-Training Data & Geometry Screening `[Contract/Check]`
- Verify paired motion-scene coordinate alignment, frame rate, and physical foot-terrain contact on CPU before touching a GPU.
- Represent static scene geometry with compact analytical OBB slots (`<= 12` boxes per clip) for CUDA-graph-safe raycasting and physics contact.

### Exteroceptive Architecture & Privileged Critic `[Setup-Bounded Prior]`
- **Actor (`proprio_dim + 121`)**: Append a pelvis-yaw-aligned `11x11` local height scan with `±1 cm` uniform training noise, injected through a **zero-initialized residual gate** so flat-ground initialization starts undisturbed. Requires a height-gated actor, terrain-aware mirror map, and real `terrain_pack` — never merely widen the input tensor.
  - **Observability disclosure (critical)**: The height encoding `clip(z_terrain - pelvis_z + z_nom, -1.5, 1.5)` implicitly reveals root height even on flat ground. **Do not** claim identical observability to a pure-proprioceptive actor, and verify the target hardware has an achievable exteroceptive sensor (or train an explicit `actor_blind_terrain=True` variant).
- **Asymmetric Critic (`base_critic_dim + 121 + 12 * 13`)**: Receives the noiseless `11x11` height scan plus masked OBB poses, half-sizes, and active flags (`terrain_box`). (Standalone ablation isolating only privileged box parameters has not been run separately.)
- **Terrain-relative rewards**: Measure swing-foot clearance and upright gating relative to local terrain ground height (`use_terrain_ground_z=True`).

### Anti-Forgetting Flat-to-Terrain Annealing Schedule `[Setup-Bounded Prior]`
- **Failure mode of high-tail terrain mixtures**: Ramping terrain share to `50%` and holding it through the end of training solves held-out terrain (`~37/38`) but causes severe flat-ground forgetting (`-1.63 pp` BONES Native Strict vs pure flat training).
- **Piecewise-linear tail flat-polish anneal** (configured under `schedule:` or the direct-engine config section):
  ```yaml
  schedule:
    terrain_prob_knots:
      - [0.00, 0.15]   # flat-first stabilization
      - [0.06, 0.15]
      - [0.20, 0.30]   # mid-training terrain plateau
      - [0.60, 0.30]
      - [0.85, 0.08]   # tail flat-polishing anneal
      - [1.00, 0.08]
  ```
  Mutate `p_terrain` in-place via a persistent GPU scalar tensor (`FlatTerrainMixedSampling.set_schedule(progress)`) for 100% CUDA-graph safety. On Unitree G1 (`1.5 h` on `1xH200`), tail flat-polish SWA reached `38/38` on held-out terrain across both seeds (`76/76`, vs EMA `35/38` & `36/38`) while recovering flat BONES Native Strict to `95.90%` (`+1.01 pp` over constant-50%-tail EMA, within `-0.62 pp` of pure-flat FlashMimic EMA; flat local error `+0.52 mm`, flat LAFAN Strict `-55.67`).
- **Mandatory perception-reliance ablations**: Evaluate the trained perceptual checkpoint with (1) zeroed height-scan input, and (2) constant-center height clamp. A clear pass-rate drop confirms exteroceptive reliance — note that both ablations test *reliance of a perceptual policy* and are **not** equivalent to training a blind policy from scratch (`actor_blind_terrain=True`).
- **Scope bounds**: Real sensor latency/dropout, unstructured mesh terrain, and reference-free sparse navigation are **not** covered by static-OBB paired-terrain results and require dedicated validation.

## 4. Third-Party Dataset Licensing Boundary `[Contract/Check]`

Paired terrain and motion corpora often mix incompatible licenses (e.g., `CC BY-NC 4.0`, `CC-BY-4.0`, `Apache-2.0`). Never bundle differently licensed datasets into a single redistributable archive or imply uniform commercial redistribution rights; keep download and preparation instructions separated by source and license.
