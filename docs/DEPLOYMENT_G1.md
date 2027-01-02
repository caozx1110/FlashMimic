# Unitree G1 29-DoF Deployment & Sim2Sim Guide

FlashMimic deploys directly to the **29-DoF Unitree G1** at **50 Hz** using **pure onboard proprioception** (pelvis IMU + 29 joint encoders, zero motion capture / external localization).

> **Recommended Real-Robot Recipe (`configs/g1_real.yaml`) & Uniform `1.0×` PD Contract**: Train physical Unitree G1 policies with the single-stage `3.00 h` 5-pillar [`configs/g1_real.yaml`](../configs/g1_real.yaml) preset — combining **parallel ankle series-elastic compliance (SEA) DR** (`K ∈ [200, 450] Nm/rad`, `prob=0.60`), **single-layer `torso_link` mass (`[-0.5, +2.5] kg`) and `CoM-X` (`[-0.015, +0.040] m`) DR** (eliminating the ~4.4 Hz standing limit cycle and static forward creep), substep control delay (`5–20 ms`) + compliant floor contact (`foot_condim: 4`), honest parallel-roll PD DR (`kd ∈ [0.45, 1.20]`) + `88/50 Nm` torque DR, and clean 3-hotspot unified smoothness + static settle DR (`prob=0.12`). At deployment, keep **all 29 actuators aligned `1.0×` PD** (`kd_scale_parallel_roll: 1.0`, `kd_scale_parallel_pitch: 1.0`), `enable_joint_limit_clamp: false`, `enable_torque_guard: false`, and `use_hw_88nm_hip_pitch_limit: true`; keep `bad_orientation_limit_rad: 1.0` for upright/daily motions and relax/disable (`0` or `null`) only for low-posture recovery or aerial flips under an overhead safety hoist.

---

## 1. Export Static ONNX & `deploy.yaml` (Gate 1 Parity)

```bash
flashmimic-export \
  --checkpoint runs/g1_default/actor_ema.pt \
  --output-dir bundles/g1_default
```

This produces:
- `exported/policy.onnx`: static `obs: float32[1, 1749] -> actions: float32[1, 29]` with the frozen Welford observation normalizer fused inside ONNX (static batch=1 is required by `unitree_rl_lab`'s `OrtRunner`). Pass `--fold-post-norm` to fold `post_norm` scale into the output linear layer in FP64 for tighter export parity.
- `exported/policy_with_decoder.onnx`: optional graph embedding the exact `reference_residual + soft-knee + VFF + clip(±20) + SDK target` action decoder.
- `params/deploy.yaml`: drop-in `unitree_rl_lab` G1 29-DoF config with exact `kp`/`kd`, action scales, `joint_ids_map`, and `flashmimic_decoder` parameters. By default `flashmimic-export` writes `enable_joint_limit_clamp: false`, `enable_torque_guard: false` (printing a clear terminal `[WARNING]` notice; pass `--enable-joint-limit-clamp` / `--enable-torque-guard` to opt in), and keeps Unitree G1 Rev 1.0 Mode 5 tables plus `bad_orientation_limit_rad: 1.0` enabled (set `bad_orientation_limit_rad: 0` or `null` for ground recovery or flips).
- `export_report.json`: immediate **Gate 1** PyTorch↔ONNX numerical parity receipt across 128 samples, enforcing `actions < 1e-5` (`< 2e-6` typical), `physical_actions < 2.5e-5` (spanning `[-20, 20]` with soft-knee Jacobian up to `9.0`), and `joint_pos_target < 1e-5` (`joint_pos_target_policy` and `joint_pos_target_sdk`).

You can inspect any `deploy.yaml` offline before copying to the robot:

```bash
python3 deploy/flashmimic_contract.py --verify-deploy-yaml bundles/g1_default/params/deploy.yaml
```

The verifier uses standard YAML loading, fails only on genuinely broken configs (`NaN`/`Inf`, wrong joint count, non-50 Hz `step_dt`, non-positive gains, or malformed YAML), and prints prominent `[WARNING]` summaries (without blocking) if safety guards are disabled or limits exceed Unitree G1 Rev 1.0 Mode 5 / URDF defaults.

---

## 2. Zero-Trust CPU MuJoCo Sim2Sim Verification & Interactive Viser Viewer (Gates 3 & 4)

`flashmimic-sim2sim` (wrapping [`deploy/sim2sim_mujoco.py`](../deploy/sim2sim_mujoco.py)) and the optional interactive browser viewer [`deploy/sim2sim_viser.py`](../deploy/sim2sim_viser.py) (`uv sync --extra mjwarp --extra viewer`, or `uv sync --extra viewer` on CPU-only installs) share [`deploy/sim2sim_core.py`](../deploy/sim2sim_core.py) and enforce a strict zero-trust import boundary: they **never** import `torch`, `unilab`, `unisim`, or `mjwarp`. They execute ONLY native CPU `mujoco` + `onnxruntime` + `numpy`, honoring the exact `deploy.yaml` decoder and safety settings loaded by `State_FlashMimic.cpp`. Note that CPU Sim2Sim **requires** `--mesh-dir` or `FLASHMIMIC_G1_MESH_DIR` pointing directly to the Unitree G1 `*.STL` mesh directory (omitting both exits with code `2`).

```bash
flashmimic-sim2sim \
  --policy-dir bundles/g1_default \
  --motion-dir bundles/motions \
  --mesh-dir "$FLASHMIMIC_G1_MESH_DIR" \
  --output-dir bundles/g1_default/sim2sim_report
```

Default vs. opt-in guard acceptance semantics (`--safety-guard-mode {both,configured-only,guarded-only,raw-only}`, default `both`, exit code `0` only when all executed clip, `+73°` yaw, 3-direction push, latency, and active safety-pass checks complete without fault):
- **Default export (`enable_joint_limit_clamp: false`, `enable_torque_guard: false`, `bad_orientation_limit_rad: 1.0`)**: Pass 1 runs unguarded (`raw`); Pass 2 runs the exported `deploy.yaml` profile (`configured_orientation_only`). Note that clip `07_low_impact_recovery` is an upright-start controlled knee-drop crouch and recovery stand-up (reference peak tilt `48.4° / 0.845 rad`, not a prone/supine ground get-up); actual IMU tilt can marginally exceed `bad_orientation_limit_rad: 1.0`, triggering `bad_orientation_fault` in `configured` mode while `raw` completes `500/500` (causing the overall `both`-mode CLI to exit `1`). Set `bad_orientation_limit_rad: 0` or `null` when running flips or prone/supine ground get-up motions under an overhead safety hoist.
- **Opt-in Mode 5 guards (`--enable-joint-limit-clamp --enable-torque-guard` at export, or `--safety-guard-mode guarded-only` / `--force-safety-regression`)**: Clamps commands to conservative Mode 5 torque/joint-limit envelopes (`88 Nm` hip pitch, `35 Nm` ankle/waist). Under strict guards, dynamic clips can stop early as expected safety/tracking behavior rather than policy divergence (for example, `06` jump may hit `supermimic_root_z > 0.25 m` after ankle-torque clamping, `07_low_impact_recovery` may trigger `bad_orientation_fault > 1.0 rad`, and `08` continuous medley may trigger `safety_guard_fault` on SDK joint limits). Always inspect `termination_reason` rather than only the last CSV row, because telemetry is logged before `mj_step` while pre-inference IMU and decoder guard checks execute at the start of the next control step.

Verification gates checked automatically:
1. **Nominal & 45 s Continuous Medley Clips**: full-clip completion at `dt=0.005 × 4` substeps (`50 Hz`), joint RMSE, IMU roll/pitch RMSE, peak torque margin (including Unitree G1 Rev 1.0 Mode 5 `88 Nm` hip-pitch, `35 Nm` ankle/waist, and `5 Nm` wrist ratings).
2. **Yaw Alignment Invariance (`+73°`)**: validates onboard IMU `t=0` heading alignment (`q_align = yaw(q_imu_0) * conj(yaw(q_ref_0))`) with zero mocap.
3. **3-Direction Push Recovery (`+X`, `-X`, `+Y`)**: instantaneous pelvis velocity impulse (`0.50 m/s` at `t=2.0 s`), requiring actual delivered impulse and sufficient post-push recovery frames to pass.
4. **Single-Thread CPU ONNX Latency**: verifies P99 inference time on an idle dedicated host is well below the 20 ms (50 Hz) real-time budget.

---

## 3. Telemetry & Spectral PSD Analysis

Analyze 50 Hz CSV logs from either `flashmimic-sim2sim` or real Unitree G1 hardware (`State_FlashMimic`):

```bash
python deploy/analyze_real_g1_log.py \
  bundles/g1_default/sim2sim_report/telemetry/*.csv \
  --output-json bundles/g1_default/sim2sim_report/analysis.json \
  --output-md bundles/g1_default/sim2sim_report/analysis.md
```

Reports joint tracking RMSE, IMU tilt, peak torque utilization (`%` of actuator and Mode 5 G1 hardware limits), joint-limit margins, and Hann-windowed FFT Power Spectral Density (`<5 Hz`, `5–10 Hz`, `>10 Hz`) for joint acceleration, action acceleration, and estimated motor torque.

---

## 4. C++17 `unitree_rl_lab` Onboard Adapter & Safety Policy

See [`deploy/unitree_rl_lab/INTEGRATION.md`](../deploy/unitree_rl_lab/INTEGRATION.md) for full drop-in setup:
- Drop-in file mapping into `unitreerobotics/unitree_rl_lab` (including required `#include "State_FlashMimic.h"` registration and fail-closed `rt/lowcmd` channel guard in [`main_example.cpp`](../deploy/unitree_rl_lab/src/main_example.cpp)),
- Real-G1 `Velocity -> FlashMimic -> Velocity` FSM config ([`fsm_config_snippet.yaml`](../deploy/unitree_rl_lab/config/fsm_config_snippet.yaml)) with closed-loop pre-roll (`0.5 s`), closed-loop upright `FixStand` settle (`1.5 s`), ONNX Runtime optimization + CPU core pinning, uniform `1.0×` PD defaults (`kd_scale_parallel_roll: 1.0`, `kd_scale_parallel_pitch: 1.0` — do not apply ad-hoc deployment-side damping scaling on top of `configs/g1_real.yaml`), and non-blocking `/dev/shm` telemetry logging,
- **Prominent Terminal Safety Banner (Warn, Don't Block)**: On startup and `enter()`, `State_FlashMimic` prints a boxed safety summary showing Orientation Guard, Torque Guard, Joint Limit Clamp, and active control knobs. Default `flashmimic-export` bundles set `enable_joint_limit_clamp: false` and `enable_torque_guard: false` (opt in via `--enable-joint-limit-clamp` / `--enable-torque-guard` or `deploy.yaml`) so agile jumps and continuous medleys are not artificially clipped by conservative Mode 5 software limits; disabled guards, Mode 12 torque overrides (`139 Nm` hip pitch / `50 Nm` parallel ankle/waist), or widened joint limits are never hard-blocked and always print prominent `[WARNING]` notices advising you to verify your robot's actuator mode before arming.
- **Disabling Orientation Guard for Backflips & Ground Get-Up**: By default `bad_orientation_limit_rad: 1.0` (~57.3°) protects upright walking/dancing and triggers a Passive zero-gain frame (`kp=0, kd=3.0, dq=0, tau=0`) if tilt exceeds the threshold. **To run backflips, prone/supine, or ground get-up motions**, set `bad_orientation_limit_rad: 0` (or `null`) under `flashmimic_decoder.safety:` in `deploy.yaml` (always use an overhead safety hoist). Broken/NaN/zero IMU packets still fault immediately to `Passive`.
- Optional deployment helpers ([`run_g1_ctrl.sh`](../deploy/unitree_rl_lab/scripts/run_g1_ctrl.sh), [`ram_telemetry_uploader.py`](../deploy/unitree_rl_lab/scripts/ram_telemetry_uploader.py)) and standalone `make cpp-test` verification.
