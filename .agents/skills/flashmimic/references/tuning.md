# Off-Policy FlashSAC Tuning, Clocks & Diagnostics

## 1. FlashMimic Three-Way Fusion Stack `[Setup-Bounded Prior]` / `[Cross-Robot Bundled]`

FlashMimic integrates three tightly coordinated design pillars. Do not swap individual pieces without checking clock alignment:

1. **Contention-Amortized UTD=2 Pipeline (`[Setup-Bounded Prior]`)**:
   - `num_envs = 6144`, `batch_size = 8192`, `updates_per_env_step = 2`: **1 overlapped update** (on the worker CUDA stream during physics stepping) + **1 solo update** on the main stream after commit.
   - Sample reuse per new transition is `2 * 8192 / 6144 = 2.67` (distinct from `updates_per_env_step = 2`).
   - Amortizes L2/HBM3e bandwidth contention, reaching `~151–153k FPS / 49.2–49.9 UPS` on a single H200 GPU.
2. **Sampling & Exploration (`[Setup-Bounded Prior]`)**:
   - **Prototype warm-start + failure-critical-point rewind** (`PrototypeCriticalSampling`, 4,096 training-set prototypes, rewind `15–75` frames) layered *with* PER retained.
   - **Hard-tail sampling schedule**: `0–6%` progress `100%` core prototypes -> `6–22%` linear transition to `0%` core / `40%` critical rewind -> `22–72%` linear decay to `18%` critical -> `72–100%` `18%` critical tail (vs an earlier `8%` tail). Corpus sampling, env failure resets, and replay PER are three distinct sampling layers.
   - **Stratified whole-foot friction DR** (`[n_low, lo_a, lo_b, hi_a, hi_b]` across 64 buckets, broadcast per env).
   - **PER `alpha` curriculum**: linear `0.25 -> 0.60` over the first `35%` of updates (`beta`: `0.4 -> 1.0` over `100%`), `k_cand = 4`, IS weights using the **exact same `alpha`** as sampling. (Note: `max_priority_decay = 0.999` alone does not fix ring-overwrite priority deadlock in custom ring writers — verify priority initialization spans explicitly. Also note `tanh_gradient` / straight-through is **not** installed by default in current shipped configs unless explicitly configured.)
   - **Late target entropy annealing** starting at **`30–35%`** of progress (e.g., `[0.30, 0.90]` or `[0.35, 0.92]`). Avoid aggressive early annealing (e.g., `[0.08, 0.45]`, which hurt long-horizon deployment gates even at `94.03%` BONES Nat) and never use unscaled hardcoded step windows when changing total update budgets.
3. **Dual-Channel Root/Body & End-Effector Refinement (`[Setup-Bounded Prior]`)**:
   - Refines `root` (Ch0) and `body` (Ch1) inside the 4-channel Vector-C51 structure, adding world-relative & local-frame body precision terms plus 4 end-effector mid-range kernels.

## 2. Final Paper Operating-Point Matrix (`129,430` Clips, `1× H200`, `1.50 h`) `[Setup-Bounded Prior]`

All rows below match the final paper evaluation (`129,430`-clip corpus, **Unitree G1 29-DoF**, `1.50 h` on `1× H200`, research `TrainingEngine` with frozen evaluation protocol). **Lock a single weight type (`EMA` or `SWA`) before reading test numbers — never splice EMA nominal metrics with SWA stress metrics into one row.**

| Variant & Weight | `n` | Uni (%) | Strict (%) | `L` (mm) | `Drift` (mm) | LAFAN Pass / Strict (`/862`) | `C6` Delay 60 ms | `C7` Combined |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`FlashMimic` (EMA)** *(default)* | 3 | `99.97` | `95.12` | `8.34` | `56.0` | `795.7` / `538.3` | `498.0` | `257.7` |
| **`FlashMimic` (SWA)** | 3 | — | — | — | — | — | `490.7` | `258.3` |
| **`FlashMimic +Strong-DR` (EMA)** | 2 | `99.98` | `94.65` | `8.65` | `59.9` | `800.5` / `524.0` | `519.0` | `305.5` |
| **`FlashMimic +Strong-DR` (SWA)** | 2 | — | — | — | — | — | `516.5` | `309.5` |

*Package parity scope*: The H200 presets (`g1_default`, `g1_robust`, `g1_real`, `t800_default`) and timed consumer presets (`g1_rtx4090_24gb`, `g1_rtx5090_32gb`) match their settled recipes key-for-key under semantic public keys (`channel_gammas: [0.985, 0.96, 0.96, 0.96]`, `channel_reward_scales: [0.48, 1.0, 1.0, 1.0]`, `lr_scale: 1.25`, `lr_cosine_power: 1.25`, `exact_reflection_equivariance: true` on G1, tight `acceleration_gate`, `physics_feasible_dr`, 3D `excitation_sampling`, `hardware_dr` in `configs/g1_real.yaml`, and fail-closed replay non-finite detection). `g1_terrain.yaml` aligns to the settled annealed schedule (default OFF; GRAIL box assets are hosted externally), and `g1_l40s_45gb.yaml` / `g1_rtx4090_48gb.yaml` are unmeasured workstation templates.

## 3. Four-Clock Accounting Discipline `[Contract/Check]`

Always track and log **all four clocks** explicitly (window + cumulative totals) via the curriculum scheduler:
1. `env_steps` (parallel environment transitions = `env_steps * num_envs`)
2. `critic_updates` (learner update cycles)
3. `actor_updates` (respecting `actor_update_every` phase; target entropy advances on `actor_updates * actor_update_every`)
4. `pure_train_elapsed_s` (pure training wall-clock excluding prefill, graph compilation warmup, and export, alongside total GPU-hours)

When changing GPU model, `num_envs`, `batch_size`, or `actor_update_every`:
- Measure steady-state `UPS` first (e.g., `~2565 upd/min` on `1xH200` gives `230,850` updates in `90 min`; `~2900 upd/min` on T800 gives `261,000` updates in `90 min`).
- Declare explicitly whether `progress_clock` is `"wall_clock"` or `"updates"` — never silently mix clocks or change `max_iterations` without rescaling LR decay, PER `alpha/beta` anneal steps, target entropy anneal window, EMA half-life, and `acc_weight` / SWA windows.

## 4. Key Algorithm & Regularization Nuances

- **Architecture (`[Cross-Robot Bundled]`)**: Actor uses zero-BatchNorm `SimBaV2` hyperspherical `ResRMS-1024x3` + `EmpiricalNormalization` (no 32-D `tanh` goal bottleneck, no 2-layer goal encoder). Critic retains `EnsembleUnitBatchNorm` + 4-frame Contact-Shock History (`CSH`). (Note: Critic-BN ablations changed Critic structure and private normalization jointly; treat as recipe-bounded rather than an unconditional ban.)
- **Discount factor (`[Setup-Bounded Prior]`)**: In the finalized `129,430`-clip `1.50 h` H200 discount sweep (`channel_gammas` base γ), switching away from high-γ ramping (`γ=0.99r`: `84.87%` Strict / `13.14 mm` L / `54.1 mm` Drift / `330.3` LAFAN Strict; `γ=0.98`: `92.46%` / `10.00 mm` / `51.5 mm` / `458.0`) to short-horizon constant discounts drove the large tracking gain: `γ=0.97` reached `94.65%` Strict / `8.92 mm` L / `52.4 mm` Drift / `541.3` LAFAN Strict; **`γ=0.96`** (default, paired with root channel `0.985`) reached `95.12%` Strict / `8.34 mm` L / `56.0 mm` Drift / `538.3` LAFAN Strict; and `γ=0.95` traded slightly higher Strict (`95.63%`, `573.5` LAFAN Strict) against higher root drift (`65.2 mm` vs `56.0 mm`, `8.46 mm` L). Note that `(0.03 / 0.01)^2 = 9x` is a theoretical scale estimate, not an empirically measured variance ratio.
- **Critic target reduction vs Actor Q-aggregation (`[Contract/Check]`)**: Keep these two knobs separate. Production recipes use **`critic_target_reduction: mean`** (for Critic TD targets) combined with **Actor `min` Q-aggregation** (pessimistic policy optimization).
- **Action smoothness without exploration tax (`[Setup-Bounded Prior]` / `[Cross-Robot Bundled]`)**:
  - Do **not** inflate raw `action_rate_l2` — roughly 70% of it penalizes Gaussian exploration noise, raising SAC temperature `α` ~`2.3x` while reducing effective exploration noise power by `~40%`.
  - Combine **residual action rate**, **`CAPS`** on the deterministic mean, and **`Late-Window Δ²a`** ramping over the final `25%` (`[0.75, 1.00]`). In a matched Unitree G1 single-seed `2.0 h` CPU simulation audit, late-window `Δ²a` reduced estimated `>10 Hz` torque power by `~27.8%` and eliminated non-jump hip-pitch `>79.2 Nm` spikes (`7/2500 -> 0`), while disabling `Δ²a` in ablation yielded `~0.88 mm` lower local error (real-hardware torque spectra and cross-robot single-factor gains remain unverified).
- **EMA vs SWA (`[Setup-Bounded Prior]`)**: Neither dominates universally across horizons and axes (In archived research-engine runs, SWA had lower nominal local error than EMA on combined disturbance stress and some earlier horizons, while EMA led nominal precision on default `1.5 h` FlashMimic). Pre-commit one selection rule before looking at test sets.
- **Early diagnostics & stagnation**: Do **not** invert structural auxiliary loss weights based on ultra-early (`~15`-step episode) token collapse. Conversely, when a run regresses from short (`10k`) to mid (`50k`) checkpoints under clean reward normalization, diagnose reward/scale/exploration first rather than assuming extra steps alone will recover it (recovery can occur in individual runs with confounded normalizer drift, so diagnose rather than guess).
- **Fast 10–15 min opt-in accelerators vs. 90-min capacity boundary (`[Setup-Bounded Prior]`)**:
  - **Z2 reflection-equivariant critic (`critic_equivariant_mode: paired_1x`, with `FrozenEmbed` action-only first-layer backward)**: Pairs exact Per-Q parity BatchNorm (standard BN on even features, zero-mean gain-only BN on odd features), Hadamard block-circulant hidden layers with zero-copy pooled half-BN, and an invariant even-half readout (`Q(Ms, Ma) == Q(s, a)`). Across 10–15 min fast regimes (`26k–60k` updates), it cuts critic FLOPs by `~2×`, lowers VRAM (`-0.5 GiB` on 4090 / `-0.5 to -1.0 GiB` on H200), increases 4090 UPS by `+4–6%`, and improves Strict completion and root drift across 3-seed paired runs. However, at full 90-min H200 horizon (`~230k` updates), the halved-width equivariant critic hits a capacity ceiling (`-0.50 pp` Strict on paired `seed=42`), so `g1_default.yaml` keeps the full-width dense critic.
  - **Batched actor-only Muon (`algo_params.muon`, `apply_to: actor`, `weight_decay: 0.0`)**: Stacking equal-shape actor residual matrices into a single batched 5-step BF16 Newton-Schulz pass trims learner step-time overhead to `+2.6–5.1%` (vs. `+23–32%` when applied to dense twin critics) and remains CUDA-graph safe. Scale `muon.lr` proportionally with `actor_lr` (`~21×` ratio on H200: `lr=0.02` at `actor_lr=9.5e-4..1.15e-3` on 10–15 min H200; `lr=0.005` on 15-min RTX 4090; `lr=0.008` if probing 90-min `actor_lr=3e-4` — never carry `0.02` blindly to long low-LR schedules). On 10-min RTX 4090 (`~26k` updates), pure equivariant critic without Muon still won, while at `>= 35k` updates (`g1_rtx4090_15m`, `g1_h200_10m`, `g1_h200_15m`) actor-only Muon compounded cleanly on drift and OOD LAFAN1 Strict.
  - **Asymmetric critic `time_left` (`critic_time_left_scale: 2.0`)**: Appends scalar `exp(-time_left / scale)` to the critic only (`2044D`), preserving G1 compact replay deduplication (`+0.02 GiB`) and keeping the `1749D` pure proprioceptive actor and ONNX ABI strictly untouched. Helpful on H200 10–15 min presets; leave off on 10-min RTX 4090 where it hurt aerial flip success.

## 5. Single-GPU 24–48 GB Hardware Scaling & Multi-GPU Roofline

- **Single-GPU 24–48 GB Direct MJWarp presets (`[Setup-Bounded Prior]`)**:
  - Full BONES-SEED training at exact **1:1 UTD parity** (`3,072` env steps/update, `batch_size=8192`) runs cleanly on consumer and workstation GPUs via hardened host-pinned UVA motion tables (`motion_table_storage: cpu_pinned` in `flashmimic.tasks.pinned_motion_table`, streaming the 42.49 GiB library into Warp CUDA Graphs at `0.08 GiB` VRAM) + FP16 replay + 1-pass Triton 3-step pack, with `overlap_streams: true` (`>= 64 GiB` minimum host RAM for 24–32 GB GPUs; `>= 96 GiB` recommended for 45–48 GB 6,144-env templates):
    - **RTX 5090 (32 GB)** (`configs/g1_rtx5090_32gb.yaml`): `num_envs=3072`, `replay_buffer_n=448`, `updates_per_env_step=1`, settled `180 min` / `226,800`-update schedule (`EMA 4,912`, SWA `[172, 174, 176, 178]` min) -> final `129,430`-clip `n=2` paper run: **`27.1 GiB`** peak VRAM, **`3.00 h` train / `3.06 h` wall** (`58.79k FPS`, `19.14 UPS`, `206,691.5` mean updates), `99.95%` fall-free / `94.71%` strict, `8.53 mm` L, `59.1 mm` drift (EMA; `94.75%` / `8.58 mm` / `59.0 mm` SWA); CPU `1.58 / 1.92 ms` EMA (`1.38 / 1.28 ms` SWA).
    - **RTX 4090 (24 GB)** (`configs/g1_rtx4090_24gb.yaml`): `num_envs=3072`, `replay_buffer_n=256`, `updates_per_env_step=1`, settled `90 min` / `74,250`-update schedule (`EMA 1,608`, SWA `[82, 84, 86, 88]` min) -> final `1.50 h` iso-wall-clock paper run (`61,241` updates): **`19.24 GiB`** peak VRAM, `99.89%` Uni / `92.99%` Strict, `9.70 mm` L, `76.6 mm` Drift, `90.10%` LAFAN1 pass / `54.29%` LAFAN1 Strict, `42/58` flips, `1.35 ms` mean (`1.57 ms` p99) CPU latency, export parity `1.49×10⁻⁶` (EMA). Settled extended fixed-update run (`267,840` updates, `EMA 5,801`, `6.11 h`, `19.21 GiB` peak): `99.98%` Uni / `94.72%` Strict, `8.43 mm` L, `56.4 mm` Drift, `93.35%` LAFAN1 pass / `61.91%` LAFAN1 Strict, `48/58` flips, `1.14 ms` CPU.
    - **RTX 4090 (48 GB)** (`configs/g1_rtx4090_48gb.yaml`) & **NVIDIA L40S (45 GiB)** (`configs/g1_l40s_45gb.yaml`): unmeasured workstation hardware templates (`num_envs=6144`, `replay_buffer_n=384`, `updates_per_env_step=2`, `230,850`-update horizon, `~4–4.5 h` expected). Note that the archived paper Table VIII workstation rows (`4090-48`: `41.18 GiB` peak, `4.32 h`; `L40S`: `41.29 GiB` peak, `4.62 h`; `96.54%` archived dev-1013 Strict) were measured on an earlier `267,840`-update recipe, not these finalized templates.
  - **UVA lifecycle & scope invariants**: Host-pinned UVA motion tables require exclusive host-range registration (`cudaHostRegisterMapped`), synchronize the CUDA device before unregistering in `Engine.close()`, guard CUDA Graph replay after close, and forbid pairing `cpu_pinned` with `terrain_enabled: true`.
- **Multi-GPU & hardware roofline**:
  - On NVLink/NVSwitch nodes, confirm `NCCL_P2P_DISABLE` is **not** set to `1` (removing it alongside `49,152` batch, sqrt-LR scaling, aligned schedules, and SHM settings yielded `97.6%` 4-GPU scaling; always benchmark interconnect fallback and actual wait time).
  - Profile `env_ms` vs `learner_ms` vs sync wait first. Delayed policy updates (`actor_update_every = 2`) only help meaningfully when learner-bound (not collector-bound). At MLP width `1024/2048` + MJWarp, `CUDA Green Contexts` SM splitting (`5.01–9.41 ms` contention tax, net slower) and Hopper `FP8` (`0.96–1.05x` vs compiled BF16) did not help — excluding pure SM starvation is safer than claiming a single exclusive hardware bottleneck.
  - Never assume `use_compile: false` guarantees eager execution without auditing framework compilation hooks; always judge compiler changes on end-to-end wall time at matched quality.

## 6. Symptom -> Root Cause -> Minimal Experiment Table

| Observed Symptom | Likely Root Causes | Minimal First Diagnostic |
| :--- | :--- | :--- |
| Episodes collapse (`<= 2–15` steps) immediately | Joint order mismatch, wrong action scale/decoder gain (`gain=3/6`), broken reset state or joint limits | Run `check_contract.py config --require-runnable` + 1-step CPU decode/reset parity test |
| Policy entropy surges (`<=1.1 -> 8–15`) mid-run | Running-max reward normalizer hit a motion wraparound / impact spike | Run `check_contract.py motion`; inspect `return_max` vs `denom`; switch to calibrated `reward_denominator_fixed` |
| High survival but large global root drift | Insufficient stance-phase forward propulsion (often **not** foot slip), timing offset, root vs local reward imbalance | Measure single-stance velocity ratio vs reference and additive drift decomposition before tuning friction DR |
| High train pass rate, poor held-out pass rate | Train/eval split leakage, missing mirror mask on fast path, candidate goal-encoder overfitting | Verify SHA/ID split disjointness; test mirror involution + asymmetric bounds on both slow & fast paths; remove goal bottleneck |
| Low slippery/delay stress scores despite DR enabled | Sole geom `contype`/`conaffinity` mismatch, `priority` mismatch (`0` vs `1`), or per-geom independent friction sampling | Run `check_contract.py mjcf`; assert `geom_friction[:, :, 0]` is uniform across all geoms within each env at runtime |
| Throughput far below target | Host-side sync in hot loop, unintended `CUDA_MPS` contention, collector wall, or `compile` cold-start tax | Run the `contention(...)` profiling helper in `algo.py` to separate `env_ms`, `learner_ms`, and `contention_tax_ms` |

## 7. Discount Horizon (`γ`) & Reference-Data Physical Feasibility `[Setup-Bounded Prior]`

- **Multi-horizon channel split**: At 50 Hz control, a short-horizon discount `γ = 0.95–0.96` (`~0.4–0.5 s` effective horizon) keeps local joint, contact, and regularization value targets tightly focused on immediate tracking precision and low-variance TD estimation. Pairing those channels with a longer-horizon root channel (`γ = 0.985`, `~1.3 s`, scaled by `0.48` inside 4-channel Vector-C51) preserves multi-step balance anticipation and global trajectory coherence without inflating local tracking noise.
- **Keep physically infeasible trajectories out of flat training**: Reference clips recorded with external harness forces, elevated props/platforms, or deep ground penetration cannot be reproduced on a flat floor under rigid-body dynamics. Mixing them into flat training corrupts TD targets, forces the policy to trade off nominal tracking precision against unachievable recoveries, and obscures failure diagnostics. Filter or partition physically infeasible clips into dedicated terrain or specialized corpora rather than diluting flat training data.

## 8. Model-Free RL vs World Model / Differentiable Simulation Boundaries `[Setup-Bounded Prior]`

Choose the learning formulation based on contact complexity, domain-randomization breadth, and engineering scope rather than treating one paradigm as universally superior:

- **Where world models & differentiable simulation shine**: On clean, physically consistent flat-ground motion corpora, analytical gradients through smooth dynamics or learned world models can accelerate full-corpus coverage and serve as high-recall trajectory filters or warm-start generators.
- **Where pure model-free physics RL excels**:
  - **Unstructured, sharp-edge terrain & discontinuous multi-contact recovery**: Steep box edges, sudden foot catches, and multi-limb ground contacts introduce stiff gradient discontinuities where long-horizon analytic backprop (`H=32`) becomes noisy or unstable (see [references/negative-results.md](negative-results.md)).
  - **Strong domain randomization & hardware-deployment robustness**: Broad friction stratification, variable control-delay ramps, payload perturbations, and actuator-limit randomization are absorbed directly by off-policy value learning without needing an accurate differentiable surrogate of every perturbation.
  - **Direct new-morphology transfer**: Porting to a new humanoid (such as Unitree G1 -> EngineAI T800) only requires a validated MJCF and `RobotSpec`, with no dynamics-model retraining or contact-relaxation retuning.
