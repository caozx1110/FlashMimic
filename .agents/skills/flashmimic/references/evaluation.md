# Evaluation Integrity, Baseline Alignment & 4-Gate Sim2Sim Deployment

## 1. Evaluation Reporting & Anti-Selection-Bias Rules `[Contract/Check]`

Run automated audit on every evaluation summary JSON before publishing or deciding promotions (exits `0` on pass, `1` on contract violation, `2` on I/O or JSON error):
```bash
python3 .agents/skills/flashmimic/scripts/check_eval.py eval_summary.json --require-pd-aligned
```

Minimal conforming JSON schema (convert any raw multi-run output into explicit per-`(seed, weight_type)` `rows` first):
```json
{
  "same_frame_aligned": true,
  "pd_aligned": true,
  "rate_unit": "percent",
  "comparison_mode": "ranking",
  "actuator_alignment": {"profile": "unitree_g1_29dof_pd_aligned", "pd_aligned": true},
  "cohort_scope": {
    "full_corpus_survival": true,
    "common_paired_error": true,
    "evaluated_clips": 1000,
    "manifest_total_clips": 1000
  },
  "rows": [
    {
      "variant": "FlashMimic", "protocol": "strict", "seed": 42, "weight_type": "ema",
      "total_clips": 1000, "passed": 965, "failed": 35, "unresolved": 0,
      "pass_rate": 96.5, "mpjpe_l_mm": 9.60, "drift_mm": 60.1
    },
    {
      "variant": "Baseline", "protocol": "strict", "seed": 42, "weight_type": "ema",
      "total_clips": 1000, "passed": 963, "failed": 37, "unresolved": 0,
      "pass_rate": 96.3, "mpjpe_l_mm": 10.38, "drift_mm": 116.9
    }
  ],
  "summary": [
    {
      "variant": "FlashMimic", "protocol": "strict", "weight_type": "ema",
      "pass_rate": 96.5, "mpjpe_l_mm": 9.60,
      "metric_sources": {"pass_rate": "ema", "mpjpe_l_mm": "ema"}
    }
  ]
}
```
Converting raw multi-run artifacts (`runs: [{seed, weight_type, passed, failed, unresolved, total_clips, mpjpe_l_mm}, ...]`) into `eval_summary.json` before auditing:
```python
rows = [
    {
        "variant": "FlashMimic", "protocol": "strict",
        "seed": r["seed"], "weight_type": r["weight_type"],
        "total_clips": r["total_clips"], "passed": r["passed"],
        "failed": r["failed"], "unresolved": r["unresolved"],
        "pass_rate": 100.0 * r["passed"] / r["total_clips"],
        "mpjpe_l_mm": r["mpjpe_l_mm"],
    }
    for r in raw["runs"]
]
```
*(Note: `check_eval.py` verifies metadata completeness, clip conservation, unit consistency, and arithmetic recomputation of headlines against rows; it does not re-simulate trajectories or verify live actuator gains.)*

Enforce all six statistical contracts:
1. **Same-frame alignment & strict clip conservation**:
   - Compare `post-step sim(k)` against `ref(k)` on the exact same frame index; freeze episode error state immediately upon failure.
   - Any clip that neither fails nor reaches clip end is **`unresolved`**. Require `total_clips > 0`, non-negative integers `passed`, `failed`, `unresolved`, and `passed + failed + unresolved == total_clips` — **never** count `unresolved` as passed or drop it from the denominator.
   - Use a single consistent ratio scale (`percent` or `fraction`) across all rows — never mix `0.9` and `90` in one table. Report both clip-equal-weight (**macro**) and frame-weighted (**micro**) metrics.
2. **Full-corpus survival + paired common-completed error (dual-cohort rule)**:
   - Never compare policies using only per-step online reward or error averaged over each policy's *own* completed clips (survival-selection bias can make a far worse policy appear to have lower error).
   - Because a common-completed intersection also excludes hard clips, always report **both** full-corpus survival/coverage (`passed / total_clips`, `unresolved`), common-prefix checks, and fixed common-completed paired geometric errors + global root drift guardrail.
3. **Actuator PD alignment (fair cross-baseline rule)**:
   - Policies from different codebases often train under different `Kp/Kd`, effort limits, armature, or action scales. Evaluating the **exact same weights** across mismatched PD contracts shifted BONES Strict by `7.44 pp` (`96.48%` native vs `88.86%` unaligned transfer vs `96.30%` PD-aligned).
   - **Never** rank or criticize a baseline under unaligned direct transfer. Always report native-protocol metrics and PD-aligned metrics side by side with explicit actuator-contract metadata.
4. **Train/held-out disjointness & multi-run / multi-seed variance**:
   - Verify training and held-out splits have zero overlap (by clip ID and SHA-256). Maintain both a stratified training probe and an untouched held-out suite.
   - Historical full-parallel MuJoCo evaluation showed `~0.8–2.6` clip repeated-eval standard deviation, and training seeds vary noticeably (e.g., `~4.7%` root-error spread / `13` clips across 3 seeds). Use **3-run evaluation averages** to reduce eval noise and separate repeated-eval variance from independent training-seed variance.
5. **Strict `(seed, weight_type)` separation & fair baseline endpoints**:
   - Output one row per `(seed, weight_type)` (`ema`, `swa`, `raw`). Every headline/summary row must recompute cleanly from rows of that **single locked `weight_type`**.
   - When benchmarking external baselines, check for historical defects (e.g., an older external release collapsed under deterministic rollout — `36.0/82.7` vs `774/767` with `σ=0.1` noise, with action-noise history dependence as a supporting inference) and distinguish fixed-budget endpoints from pre-selected near-peak checkpoints (never mislabeling them as test-set oracles).
6. **Complete compute disclosure**:
   - Report `env_steps`, `critic_updates`, `actor_updates`, `pure_train_elapsed_s`, GPU model, and total `GPU-hours` for every evaluated checkpoint.

## 2. Four-Gate Zero-Trust Sim2Sim Verification Contract `[Contract/Check]`

Before deploying any exported policy, pass all **four** gates on standalone CPU MuJoCo without modifying weights or relaxing tolerances to pass:

| Gate | Exact Verification Target | Acceptance Criteria & Pitfalls |
| :--- | :--- | :--- |
| **Gate 1 — Export Numerical Parity** | PyTorch policy vs exported ONNX / MNN on **both** random inputs (`128–256` samples) **and** closed-loop trajectory observations | Max abs diff on **`actions`** **`< 1e-5`** (direct-engine target **`< 5e-6`**). Never call `< 1e-5` "bit-exact". Use `--fold-post-norm` (deep-copy actor, multiply `post_norm` scale into mean linear columns in FP64, cast back, set scale to `1`, verify against *unfolded* PyTorch) to hold exported **`actions`** within `1.19–3.22e-6`. Always report decoded **`physical_actions`** parity **separately** (e.g., the balanced EMA policy reached `5.72e-6` on `physical_actions` while `actions` stayed `< 5e-6`). |
| **Gate 2 — Python / C++ Contract Parity** | Standalone Python / C++ observation assembly & action decoding vs live simulator | Max abs diff **`< 1e-4`**. Never skip Gate 2 when validating a C++ deployment controller. |
| **Gate 3 — Closed-Loop Native Sim2Sim** | Standalone CPU MuJoCo closed-loop verification: nominal clips, long medley (`45 s`), large yaw offset (`+73°`), multi-directional external pushes | Report exact pass counts per suite and every failed scenario transparently (squats, jumps, get-ups). Passing Gate 1/2 numerical parity does **not** guarantee Gate 3 pass. |
| **Gate 4 — Idle-Host CPU Latency & Telemetry FFT** | Single-threaded CPU inference latency + `50 Hz` joint torque/acceleration FFT PSD audit | Measure serially on an **idle dedicated host** (shared-host contention degrades latency substantially). Final static CPU exports run at `1.32 ms` (H200 EMA), `1.58 / 1.92 ms` (RTX 5090 EMA), and `1.38 / 1.28 ms` (RTX 5090 SWA; `1.33 ms` mean), with `< 2×10⁻⁶` export parity; physical Unitree G1 onboard CPU runs at `2.65 ms` mean (`p50 2.61` · `p99 3.29 ms`) at `50 Hz` — well inside the `20 ms` control period. **Never** enforce `< 1 ms` as a universal hard gate. |

## 3. SWA & Hyperspherical Weight Projection `[Contract/Check]`

- When training with hyperspherical `UnitLinear` weight projection enabled (`actor_normalize_parameters` / `hyperspherical_norm`), average the 5 SWA actor checkpoints (4 pre-final snapshots + final endpoint) in **FP64**, verify exact equality of non-floating buffers, call `actor.normalize_parameters()`, and assert `||w||_2 == 1` (`rtol=1e-5, atol=1e-6`).
- If a policy was trained with weight projection disabled (no unit-norm invariant during training), do **not** apply unit-norm assertions or post-hoc projection.

## 4. Hardware Torque/Position Guardrail Semantics (Simulation Regression Only)

> **Safety boundary**: The controller guardrail described below is a **simulation regression contract** for the Unitree G1 deployment wrapper — **never** extrapolate it as a universal e-stop rule or physical-hardware safety certification. Real-robot operation always requires an independent hardware safety review.

- **Distinguish official `g1_29dof_rev_1_0` `mode 5` hardware ratings from `mode 12` simulation contracts**: Verify each joint group against the official Unitree G1-29DoF `mode 5` actuator ratings documented in `docs/DEPLOYMENT_G1.md` (`hip_pitch/hip_yaw/waist_yaw`, `hip_roll/knee`, `ankle_pr/waist_rp`, `shoulder/elbow/wrist_roll`, and `wrist_pitch/yaw`), keeping simulation benchmark `mode 12` alignment separate from hardware telemetry checks.
- **Transient impact empty-intersection behavior**: During dynamic impacts (e.g., hand support at `+10.83` to `+13.85 rad/s`, where viscous damping reached `14.80 Nm`), the joint position/torque feasibility intersection can momentarily become empty even when the commanded angle is safe and braking. (Whether an intersection is empty depends on both position and velocity, not solely `|Kd * dq| > 4.5 Nm`.)
- **Regression policy**: Prioritize the safe position window (with `±0.25 rad` tolerance outside joint limits); hard-fault immediately on NaN/non-finite values, invalid parameters, empty position window, or true position-limit violation, and fault on empty torque/position intersection only after **`> 5` consecutive empty-intersection steps** (the 6th consecutive step). Verify whether position clamping is enabled in both Python and C++ configs.
- **Uniform `1.0×` PD & deployment guard defaults**: For physical Unitree G1 deployment and real-robot Sim2Sim verification of `configs/g1_real.yaml`, align **all 29 actuators `1.0×`** (`kd_scale_parallel_roll: 1.0`, `kd_scale_parallel_pitch: 1.0`), keep `enable_joint_limit_clamp: false`, `enable_torque_guard: false`, and `use_hw_88nm_hip_pitch_limit: true`, and keep `bad_orientation_limit_rad: 1.0` for upright/daily motions (relaxing or disabling only for low-posture recovery or aerial flips under an overhead safety hoist).
