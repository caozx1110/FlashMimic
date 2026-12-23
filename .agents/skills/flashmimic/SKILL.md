---
name: flashmimic
description: Port, tune, debug, evaluate, and export FlashMimic whole-body humanoid motion tracking policies across robots, tasks (including flat+terrain co-training), and single-GPU off-policy FlashSAC runtimes with 0-GPU contract verification and strict anti-Goodhart discipline.
---

# FlashMimic Transfer & Off-Policy Tuning Skill

Use this skill when reproducing FlashMimic recipes, porting FlashMimic to a new humanoid robot, adapting it to a new control task (such as flat+terrain co-training), tuning off-policy FlashSAC/Vector-C51/PER stability or GPU throughput, or verifying Sim2Sim export gates.

## 1. Entry Router

First inspect the target checkout (`git rev-parse HEAD`, installed `mujoco` / `mujoco-warp` / `unilab` versions, and available entry modules). Never assume optional extensions or asset bundles exist without checking the files present in the checkout.

| User Goal | Load Reference(s) | Run Verification Script(s) |
| :--- | :--- | :--- |
| Pre-flight check before GPU training | [references/preflight.md](references/preflight.md) | `scripts/check_contract.py config\|mjcf\|motion\|mirror` |
| Port to a new robot morphology | [references/new-robot.md](references/new-robot.md), [references/preflight.md](references/preflight.md) | `scripts/check_contract.py mjcf\|mirror\|motion` |
| Adapt to a new task or add terrain | [references/new-task.md](references/new-task.md), [references/preflight.md](references/preflight.md) | `scripts/check_contract.py config` |
| Tune RL quality, stability, or GPU speed | [references/tuning.md](references/tuning.md), [references/negative-results.md](references/negative-results.md) | `scripts/check_contract.py config` |
| Evaluate checkpoints, compare baselines, or export Sim2Sim | [references/evaluation.md](references/evaluation.md) | `scripts/check_eval.py` |
| Check whether a proposed change was already tested or stopped | [references/negative-results.md](references/negative-results.md) | — |

## 2. Capability & Availability Matrix

Verify which components are packaged in your checkout before running commands. Never blur packaged defaults, optional branch modules, and externally assembled assets:

| Capability Track | Runtime / Entry Interface | Availability & Scope Boundary |
| :--- | :--- | :--- |
| **FlashMimic Direct MJWarp Engine & Public CLI/Runner** | `flashmimic-train` CLI wired directly to `flashmimic.engine` (`TrainingEngine` / `make_direct_env`, `FlashSAC`, `CurriculumScheduler`, `TrainingRunner`; `mujoco >= 4.1.0`, `mujoco-warp >= 4.1.0`) | Shipped YAML presets under `configs/` include **`g1_default.yaml`** (FlashMimic nominal, 1.50 h H200), **`g1_robust.yaml`** (FlashMimic-Robust all-weather), **`g1_terrain.yaml`** (FlashMimic-Terrain analytical 12-box template, default OFF), **`g1_rtx4090_24gb.yaml`** (17.54 GiB / 5.27 h), **`g1_rtx4090_48gb.yaml`** (41.18 GiB / 4.32 h), **`g1_l40s_45gb.yaml`** (41.29 GiB / 4.62 h), and **`t800_default.yaml`** (EngineAI T800 25-DoF). **FlashMimic-Balanced** is an intermediate `10%` delay-ramp profile assemblable with the same runner. All runs fail closed when `source_core_index` is unset unless `--core-index` + SHA-256 or explicit `--allow-uniform-fallback` is supplied. |
| **UniLab TorchEnv Direct Wrapper** | Built-in `TorchEnv` Direct wrapper (`flashmimic.engine.unilab_direct.make_direct_env`, `unilab == 1.7.0`, `unisim-core == 2.11.1`, `mujoco-warp >= 4.1.0`) | Built-in `TorchEnv` wrapper retaining lifecycle ownership and forwarding `(env.world, env.as_step_graph_proxy())` into `FlashSAC`. Keep version parity explicit: MuJoCo `4.1` vs `4.2` step-50 body position differs by `~0.0119 m`; same-version native vs Direct step-50 reward differs by `~1.26e-5`; RTX 4090 step time is `+0.365%`. |
| **Single-GPU 24–48 GB Host-Pinned UVA** | `motion_table_storage: cpu_pinned` via `flashmimic.tasks.pinned_motion_table` (`cudaHostRegisterMapped` + Warp 64-bit `wp.array`) | Turnkey single-GPU presets (`g1_rtx4090_24gb.yaml`, `g1_rtx4090_48gb.yaml`, `g1_l40s_45gb.yaml`) run full 129k BONES-SEED at exact 1:1 UTD parity (`267,840` updates) with `overlap_streams: true` (0 crashes, 0 OOM, 0 NaN). Not supported with `terrain_enabled: true` (use `motion_table_storage: cuda` for terrain). |
| **FlashMimic-Terrain (Flat + Terrain Co-Training)** | Built-in analytical OBB height-scan adapter (`11x11`), zero-initialized height residual gate, privileged terrain-box Critic, and piecewise-linear flat-to-terrain annealing sampler | Shipped in-repo and defaulted strictly to OFF (`configs/g1_terrain.yaml`, `terrain_enabled: false`, `terrain_box_slots: 0`, `terrain_prob_knots: null`). Enabling terrain requires pairing a `terrain_pack`, `terrain_sampler`, height-gated actor (`height_scan_dim: 121` unless blind), and terrain mirror terms. Verified dual-seed SWA: `76/76 (100%)` unseen terrain with `95.90%` flat BONES-SEED retention. |
| **Multi-Robot `RobotSpec` (Unitree G1 & EngineAI T800)** | Single-source `RobotSpec` in `flashmimic.robots` (joint/body/contact/mirror/per-joint VFF/asymmetric limit mask) | Both **Unitree G1 (29-DoF)** and **EngineAI T800 (25-DoF)** specs, MJCF templates, and configs (`configs/g1_default.yaml`, `configs/t800_default.yaml`) are shipped in-repo. Verified 1.50 h 1xH200 T800 EMA: `92.41%` BONES Strict / `99.21%` SM, `11.00 mm` MPJPE-L, `1.22 ms` CPU MNN. |
| **Scope Boundary / Do Not Over-Claim** | — | **Sim2Sim gates** validate simulation regression and numerical/controller parity, **not** physical hardware safety certification; always perform an independent hardware safety review before real-robot operation. |

## 3. Evidence Tiers

Tag every recommendation with one of four evidence levels — never present setup-bounded priors as universal laws:

- **`[Contract/Check]`**: Mathematical identity, I/O ABI, or deterministic 0-GPU check.
- **`[Setup-Bounded Prior]`**: Empirically verified under explicit `(robot, task, engine, compute budget)`. Treat as an initial default only and confirm via a short `30 min` probe when changing setup.
- **`[Cross-Robot Bundled]`**: Validated end-to-end on both Unitree G1 (29-DoF) and EngineAI T800 (25-DoF) as a bundled stack, without isolated per-factor ablation on the second robot.
- **`[Negative/Stopped]`**: Controlled negative result, engineering stop-loss, governance retirement, or partially superseded direction. Always state which constraint changed before re-testing; never assert an unproven "sole reopen condition".

## 4. Non-Negotiable Iron Rules (Anti-Goodhart & Scientific Discipline)

1. **Never relax termination or strip DR/push to inflate metrics**: Relaxing termination thresholds on a converged policy collapsed a focused benchmark from `32/32` to `6/32` raw (`14/32` EMA); removing DR/push invalidates deployment comparability.
2. **Lock one checkpoint weight type per reported model**: EMA and SWA have no fixed winner across all horizons and stress axes. Pre-register your selection rule and report one coherent row per `(seed, weight_type)` — **never** splice EMA nominal metrics and SWA stress metrics into one headline row.
3. **Actuator PD alignment (fair comparison rule)**: Never rank or disparage cross-repo baselines under mismatched `Kp/Kd`, effort limits, rotor armature, or action scale — identical weights evaluated across mismatched PD contracts can swing by `>7 pp`. Always report native protocol and PD-aligned comparison side by side.
4. **No survival-selection bias**: Higher per-step online reward or lower error on a policy's *own* completed subset does not mean a better policy. Always report full-corpus survival/coverage alongside paired common-completed metrics, common-prefix checks, and global root drift.
5. **Fixed-weight rollout parity != training-logic equivalence**: Matching a frozen policy rollout (`0%` difference) does not prove training-code equivalence. Always verify single-step same-state numerical parity (`<= 1e-6`) across observations, rewards, losses, and gradients after engine or learner refactors.
6. **Verify live execution, not YAML presence**: Confirm resolved runnable config (after overlay merge), actual import paths, instantiated parameter counts, active sampler class, `updates_per_env_step`, runtime per-env friction broadcast, and live curriculum progression (`0%, 6%, 20%, 35%, 60%, 75%, 85%, 100%`) before launching GPU runs.

## 5. Symptom-Driven Quick Decision Tree

- **Config loads cleanly, but quality silently lags baseline** -> Run `scripts/check_contract.py config --verify-paths --require-runnable` and inspect [references/preflight.md](references/preflight.md) (overlay missing base merge, unknown-key typos, `updates_per_env_step` stuck at `1`, silent sampler downgrade, un-driven curricula, or `PYTHONPATH` shadowing).
- **Episodes collapse to a few steps early** -> Check [references/preflight.md](references/preflight.md) and [references/tuning.md](references/tuning.md) (action gain/decoder mismatch, joint-order permutation mismatch, broken reset state or joint limits).
- **Entropy jumps (`<=1.1 -> 8–15`) or value loss explodes** -> Check [references/preflight.md](references/preflight.md) (`check_contract.py motion` for `±π` wraparound / `>120 rad/s` velocity spikes, running-max reward normalizer blowup, switch to a task-calibrated fixed reward denominator).
- **High survival but large global root drift** -> Check [references/tuning.md](references/tuning.md) (measure stance-phase forward propulsion ratio before blaming foot slip; verify frame timing alignment and root vs local reward balance).
- **Strong on flat/nominal, weak on low-friction or delay stress tests** -> Check [references/preflight.md](references/preflight.md) (`check_contract.py mjcf` for sole collision bitmasks + `priority=1` + runtime per-env whole-foot friction broadcast) and [references/tuning.md](references/tuning.md) (`FlashMimic` / `FlashMimic-Balanced` / `FlashMimic-Robust` selection matrix).
- **Strong on training split, weak on held-out split** -> Check [references/evaluation.md](references/evaluation.md) (train/eval leakage, mirror equivariance + asymmetric joint masking on both slow & fast paths, goal-encoder overfitting).
- **Poor GPU throughput or VRAM OOM** -> Check [references/tuning.md](references/tuning.md) (profile `env_ms` vs `learner_ms` vs sync wait; align all 4 clocks; on 24–48 GB GPUs select `configs/g1_rtx4090_24gb.yaml`, `configs/g1_rtx4090_48gb.yaml`, or `configs/g1_l40s_45gb.yaml` with `motion_table_storage: cpu_pinned`; avoid `Green Contexts` / `FP8` at MLP width `1024/2048`).
- **ONNX/MNN export or Sim2Sim gate fails** -> Check [references/evaluation.md](references/evaluation.md) (`--fold-post-norm`, separate `actions` vs `physical_actions` parity, all 4 Sim2Sim gates, idle-host CPU latency measurement, hip `88 Nm` vs wrist `5 Nm` guardrail semantics).
