# Unitree `unitree_rl_lab` (G1 29-DoF) Drop-In Integration Guide

This C++17 adapter integrates FlashMimic ONNX policies (`exported/policy.onnx`), deployment parameters (`params/deploy.yaml`), and 50 Hz binary motion packs (`*.bin`) directly into `unitreerobotics/unitree_rl_lab` (`deploy/robots/g1_29dof/`).

## 1. File Mapping (Drop-In)

Assuming `unitreerobotics/unitree_rl_lab` is cloned at `$UNITREE_RL_LAB`:

| FlashMimic File | Target Path in `$UNITREE_RL_LAB` | Purpose |
| --- | --- | --- |
| `include/FlashMimicMotionPack.h` | `deploy/robots/g1_29dof/include/FlashMimicMotionPack.h` | Zero-dependency C++17 reader for 50 Hz binary motion packs (`FMM1` / `FBM1`) |
| `include/FlashMimicControllerCore.h` | `deploy/robots/g1_29dof/include/FlashMimicControllerCore.h` | 1749D observation builder, 10-frame ring buffer, `t=0` IMU yaw alignment, `reference_residual + soft-knee + VFF` decoder, joint/torque safety guards, 50 Hz telemetry logger |
| `include/State_FlashMimic.h` | `deploy/robots/g1_29dof/include/State_FlashMimic.h` | `REGISTER_FSM(State_FlashMimic)` FSM state header |
| `src/State_FlashMimic.cpp` | `deploy/robots/g1_29dof/src/State_FlashMimic.cpp` | 50 Hz real-time ONNXRuntime inference loop, smooth lead-in interpolation, safety fallback |
| `exported/policy.onnx` + `params/deploy.yaml` | `deploy/robots/g1_29dof/config/policy/flashmimic/g1_default/` | Exported policy & canonical G1 PD / decoder config |
| `motions/*.bin` | `deploy/robots/g1_29dof/config/policy/flashmimic/motions/` | 50 Hz binary motion packs |

## 2. Critical Interface Contracts

1. **Static ONNX Shape**: `unitree_rl_lab`'s `OrtRunner` expects static input dimensions; `flashmimic-export` always exports static `obs: float32[1, 1749] -> actions: float32[1, 29]` with the frozen Welford observation normalizer fused inside ONNX.
2. **Physical Action History (`obs[610:900]`)**: The 10-frame action history stores the clipped physical action `u_clip = clip(u_phys, -20, 20)` in policy order — **not** the raw normalized ONNX output `a ∈ [-1, 1]`. `FlashMimicControllerCore` handles this automatically.
3. **Pure Onboard Proprioception (Zero Mocap)**: At `enter()`, `q_align = yaw(q_imu_0) * conj(yaw(q_ref_0))` aligns the reference heading to the robot's onboard pelvis IMU while preserving true gravity roll/pitch.
4. **Hardware Safety Envelopes**: Keep `Passive` (`LT + B`) bound as an unconditional emergency stop from every FlashMimic FSM state. Set `use_hw_88nm_hip_pitch_limit: true` in `deploy.yaml` for standard 88 Nm G1 hip-pitch hardware (or `false` only if equipped with 139 Nm hip-pitch actuators). When transient high-velocity impacts produce an empty `[pos] ∩ [tau]` intersection while `q_cur` remains inside `[low - joint_pos_fault_tolerance_rad, high + tol]`, the guard clamps to the closest safe position boundary and records explicit telemetry; sustained empty intersections beyond `max_consecutive_empty_intersection_steps` (default `5`), joint over-travel, or non-finite inputs trigger an immediate hard fault to `Passive`.

## 3. Standalone C++17 Verification

Build and run the zero-dependency unit test without needing `unitree_rl_lab` or `onnxruntime`:

```bash
make cpp-test
```
