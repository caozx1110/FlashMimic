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

## 2. Same-Weight Operating-Point Selection Matrix `[Setup-Bounded Prior]`

All rows below are **Unitree G1 (29-DoF)**, `1.5 h` pure training on `1xH200`, 2-seed average, evaluated on a frozen PD-aligned physics engine. **Lock a single weight type (`EMA` or `SWA`) before reading test numbers — never splice EMA nominal metrics with SWA stress metrics into one row.**

| Recipe & Weight | Reg Scale / Delay Ramp / Wrist DR / Low-Friction | BONES Nat (%) | MPJPE-L (mm) | Drift (mm) | LAFAN Strict / SM (`/862`) | Combined Stress Strict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **FlashMimic (EMA)** *(nominal default)* | `1.35x` / `0%` / `20% 0.85 kg` / `18.75% [0.25,0.62]` | **96.521** | **9.61** | **60.19** | **555.00** / 789.50 | 243.5 |
| **FlashMimic (SWA)** | same as FlashMimic | 96.465 | 9.67 | 61.09 | 552.83 / 787.00 | 250.0 |
| **FlashMimic-Balanced (EMA)** | `1.20x` / `[0.15,0.45] 0->10%` / `25% 0.90 kg` / `25% [0.22,0.56]` | 96.240 | 9.81 | 61.80 | 526.33 / **792.33** | 291.0 |
| **FlashMimic-Balanced (SWA)** | same as FlashMimic-Balanced | 96.196 | 9.88 | 62.98 | 531.50 / 790.00 | 287.5 |
| **FlashMimic-Robust (EMA)** | `1.35x` / `[0.30,0.70] 0->15%` / `25% 0.90 kg` / `25% [0.22,0.56]` | 96.204 | 9.90 | 62.56 | 521.33 / 790.83 | 291.5 |
| **FlashMimic-Robust (SWA)** *(all-weather)* | same as FlashMimic-Robust | 96.087 | 9.95 | 63.57 | 519.67 / 786.67 | **301.0** |

Note that these three operating points vary delay, friction, wrist load, and regularization together — treat them as bundled recipes, not single-factor delay ablations.

## 3. Four-Clock Accounting Discipline `[Contract/Check]`

Always track and log **all four clocks** explicitly (window + cumulative totals) via the curriculum scheduler:
1. `env_steps` (parallel environment transitions = `env_steps * num_envs`)
2. `critic_updates` (learner update cycles)
3. `actor_updates` (respecting `actor_update_every` phase; target entropy advances on `actor_updates * actor_update_every`)
4. `pure_train_elapsed_s` (pure training wall-clock excluding prefill, graph compilation warmup, and export, alongside total GPU-hours)

When changing GPU model, `num_envs`, `batch_size`, or `actor_update_every`:
- Measure steady-state `UPS` first (e.g., `~2976 upd/min` on `1xH200` gives `267,840` updates in `90 min`).
- Declare explicitly whether `progress_clock` is `"wall_clock"` or `"updates"` — never silently mix clocks or change `max_iterations` without rescaling LR decay, PER `alpha/beta` anneal steps, target entropy anneal window, EMA half-life, and `acc_weight` / SWA windows.

## 4. Key Algorithm & Regularization Nuances

- **Architecture (`[Cross-Robot Bundled]`)**: Actor uses zero-BatchNorm `SimBaV2` hyperspherical `ResRMS-1024x3` + `EmpiricalNormalization` (no 32-D `tanh` goal bottleneck, no 2-layer goal encoder). Critic retains `EnsembleUnitBatchNorm` + 4-frame Contact-Shock History (`CSH`). (Note: Critic-BN ablations changed Critic structure and private normalization jointly; treat as recipe-bounded rather than an unconditional ban.)
- **Discount factor (`[Setup-Bounded Prior]`)**: Switching from `γ-ramp` (`0.97 -> 0.99`) to **constant `γ = 0.97`** drove the large leap (`+4.33 pp` BONES Nat, `-3.14 mm`, `+94` Strict, `-40.4` Jerk). Lowering further from `0.97 -> 0.96` was a modest refinement (`+0.31 pp`, `-0.38 mm`, `+7.4` Strict, `-5.9` Jerk), while `0.95` traded slightly lower local error (`19.36 mm`) against other regressions. Note that `(0.03 / 0.01)^2 = 9x` is a theoretical scale estimate, not an empirically measured variance ratio.
- **Critic target reduction vs Actor Q-aggregation (`[Contract/Check]`)**: Keep these two knobs separate. Production recipes use **`critic_target_reduction: mean`** (for Critic TD targets) combined with **Actor `min` Q-aggregation** (pessimistic policy optimization).
- **Action smoothness without exploration tax (`[Setup-Bounded Prior]` / `[Cross-Robot Bundled]`)**:
  - Do **not** inflate raw `action_rate_l2` — roughly 70% of it penalizes Gaussian exploration noise, raising SAC temperature `α` ~`2.3x` while reducing effective exploration noise power by `~40%`.
  - Combine **residual action rate**, **`CAPS`** on the deterministic mean, and **`Late-Window Δ²a`** ramping over the final `25%` (`[0.75, 1.00]`). In a matched Unitree G1 single-seed `2.0 h` CPU simulation audit, late-window `Δ²a` reduced estimated `>10 Hz` torque power by `~27.8%` and eliminated non-jump hip-pitch `>79.2 Nm` spikes (`7/2500 -> 0`), while disabling `Δ²a` in ablation yielded `~0.88 mm` lower local error (real-hardware torque spectra and cross-robot single-factor gains remain unverified).
- **EMA vs SWA (`[Setup-Bounded Prior]`)**: Neither dominates universally across horizons and axes (SWA beat EMA on nominal local error in `1.5 h` and `2.0 h` earlier runs and on combined disturbance stress; EMA led nominal precision at `3.0 h` and on default `1.5 h` FlashMimic). Pre-commit one selection rule before looking at test sets.
- **Early diagnostics & stagnation**: Do **not** invert structural auxiliary loss weights based on ultra-early (`~15`-step episode) token collapse. Conversely, when a run regresses from short (`10k`) to mid (`50k`) checkpoints under clean reward normalization, diagnose reward/scale/exploration first rather than assuming extra steps alone will recover it (recovery can occur in individual runs with confounded normalizer drift, so diagnose rather than guess).

## 5. Single-GPU 24–48 GB Hardware Scaling & Multi-GPU Roofline

- **Single-GPU 24–48 GB Direct MJWarp presets (`[Setup-Bounded Prior]`)**:
  - Full 129k BONES-SEED training at exact **1:1 UTD parity** (`267,840` updates / `822.8M` env steps, `batch_size=8192`) runs cleanly on consumer and workstation GPUs via hardened host-pinned UVA motion tables (`motion_table_storage: cpu_pinned` in `flashmimic.tasks.pinned_motion_table`, streaming the 42.49 GiB library into Warp CUDA Graphs at `0.08 GiB` VRAM) + FP16 replay + 1-pass Triton 3-step pack, with `overlap_streams: true` (0 crashes / 0 OOM / 0 NaN across all three full parity runs):
    - **RTX 4090 (24 GB)** (`configs/g1_rtx4090_24gb.yaml`): `num_envs=3072`, `replay_buffer_n=256`, `updates_per_env_step=1` -> **`17.54 GiB`** constant VRAM, **`5.27 h`** total (`43,852 FPS`, `14.28 UPS`), `96.05%` BONES-dev1013 Strict (EMA), `7.19 mm` SM MPJPE-L, `8/8` G1 gates (`1.21 ms` CPU).
    - **RTX 4090 (48 GB)** (`configs/g1_rtx4090_48gb.yaml`): `num_envs=6144`, `replay_buffer_n=384`, `updates_per_env_step=2` -> **`41.18 GiB`** constant VRAM, **`4.32 h`** total (`54,426 FPS`, `17.72 UPS`), `96.54%` BONES-dev1013 Strict (EMA), `7.15 mm` SM MPJPE-L, `8/8` G1 gates (`1.27 ms` CPU).
    - **NVIDIA L40S (45 GB)** (`configs/g1_l40s_45gb.yaml`): `num_envs=6144`, `replay_buffer_n=384`, `updates_per_env_step=2` -> **`41.29 GiB`** constant VRAM, **`4.62 h`** total (`51,104 FPS`, `16.64 UPS`), `96.54%` BONES-dev1013 Strict (EMA), `7.14 mm` SM MPJPE-L, `8/8` G1 gates (`1.19 ms` CPU).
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
