# Unitree G1 29-DoF Deployment & Sim2Sim Guide

FlashMimic deploys directly to the **29-DoF Unitree G1** at **50 Hz** using **pure onboard proprioception** (pelvis IMU + 29 joint encoders, zero motion capture / external localization).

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
- `params/deploy.yaml`: drop-in `unitree_rl_lab` G1 29-DoF config with exact `kp`/`kd`, action scales, `joint_ids_map`, and `flashmimic_decoder` parameters.
- `export_report.json`: immediate **Gate 1** PyTorch↔ONNX numerical parity receipt (asserts `max_abs < 1e-5` across 128 samples).

---

## 2. Zero-Trust CPU MuJoCo Sim2Sim Verification (Gates 3 & 4)

`flashmimic-sim2sim` (wrapping [`deploy/sim2sim_mujoco.py`](../deploy/sim2sim_mujoco.py)) enforces a strict zero-trust import boundary: it **never** imports `torch`, `unilab`, `unisim`, or `mjwarp`. It executes ONLY native CPU `mujoco` + `onnxruntime` + `numpy`, honoring the exact `deploy.yaml` decoder and safety settings loaded by `State_FlashMimic.cpp` (and reporting configured YAML safety flags separately from any opt-in `--force-safety-regression` check profile):

```bash
flashmimic-sim2sim \
  --policy-dir bundles/g1_default \
  --motion-dir bundles/motions \
  --mesh-dir "$FLASHMIMIC_G1_MESH_DIR" \
  --output-dir bundles/g1_default/sim2sim_report
```

Verification gates checked automatically:
1. **Nominal & 45 s Continuous Medley Clips**: full-clip completion at `dt=0.005 × 4` substeps (`50 Hz`), joint RMSE, IMU roll/pitch RMSE, peak torque margin (including standard G1 88 Nm hip-pitch and 5 Nm wrist-pitch/yaw ratings).
2. **Yaw Alignment Invariance (`+73°`)**: validates onboard IMU `t=0` heading alignment (`q_align = yaw(q_imu_0) * conj(yaw(q_ref_0))`) with zero mocap.
3. **3-Direction Push Recovery (`+X`, `-X`, `+Y`)**: instantaneous pelvis velocity impulse (`0.50 m/s` at `t=2.0 s`) recovery time and peak tilt error.
4. **Single-Thread CPU ONNX Latency**: verifies P99 inference time on an idle dedicated host is well below the 20 ms (50 Hz) real-time budget.

---

## 3. Telemetry & Spectral PSD Analysis

Analyze 50 Hz CSV logs from either `flashmimic-sim2sim` or real Unitree G1 hardware (`State_FlashMimic`):

```bash
python deploy/analyze_real_g1_log.py \
  --csv bundles/g1_default/sim2sim_report/telemetry/01_walk_turn_steady.csv \
  --output bundles/g1_default/sim2sim_report/analysis.json
```

Reports joint tracking RMSE, IMU tilt, peak torque utilization (`%` of actuator and 88 Nm G1 hardware limits), joint-limit margins, and Hann-windowed FFT Power Spectral Density (`<5 Hz`, `5–10 Hz`, `>10 Hz`) for joint acceleration, action acceleration, and estimated motor torque.

---

## 4. C++17 `unitree_rl_lab` Onboard Adapter

See [`deploy/unitree_rl_lab/INTEGRATION.md`](../deploy/unitree_rl_lab/INTEGRATION.md) for:
- Drop-in file mapping into `unitreerobotics/unitree_rl_lab` (including the required `#include "State_FlashMimic.h"` registration and fail-closed `rt/lowcmd` channel guard in [`main_example.cpp`](../deploy/unitree_rl_lab/src/main_example.cpp)),
- Real-G1 `Velocity -> FlashMimic -> Velocity` FSM config ([`fsm_config_snippet.yaml`](../deploy/unitree_rl_lab/config/fsm_config_snippet.yaml)) with closed-loop pre-roll (`0.5 s`), closed-loop upright `FixStand` settle (`1.5 s`), ONNX Runtime optimization + CPU core pinning, parallel 2-DoF roll damping compensation (`kd_scale_parallel_roll`), and non-blocking `/dev/shm` telemetry logging,
- Optional deployment helpers ([`run_g1_ctrl.sh`](../deploy/unitree_rl_lab/scripts/run_g1_ctrl.sh), [`ram_telemetry_uploader.py`](../deploy/unitree_rl_lab/scripts/ram_telemetry_uploader.py)) and standalone `make cpp-test` verification.
