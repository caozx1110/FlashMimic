# Unitree `unitree_rl_lab` (G1 29-DoF) Drop-In Integration Guide

This C++17 adapter integrates FlashMimic ONNX policies (`exported/policy.onnx`), deployment parameters (`params/deploy.yaml`), and 50 Hz binary motion packs (`*.bin`) directly into `unitreerobotics/unitree_rl_lab` (`deploy/robots/g1_29dof/`).

## 1. File Mapping (Drop-In)

Assuming `unitreerobotics/unitree_rl_lab` is cloned at `$UNITREE_RL_LAB`:

| FlashMimic File | Target Path in `$UNITREE_RL_LAB` | Purpose |
| --- | --- | --- |
| `include/FlashMimicMotionPack.h` | `deploy/robots/g1_29dof/include/FlashMimicMotionPack.h` | Zero-dependency C++17 reader for 50 Hz binary motion packs (`FMM1` / `FBM1`) |
| `include/FlashMimicControllerCore.h` | `deploy/robots/g1_29dof/include/FlashMimicControllerCore.h` | 1749D observation builder, 10-frame ring buffer, `t=0` IMU yaw alignment, `reference_residual + soft-knee + VFF` decoder, closed-loop pre-roll & settle goal builders, joint/torque safety guards, 50 Hz telemetry logger |
| `include/State_FlashMimic.h` | `deploy/robots/g1_29dof/include/State_FlashMimic.h` | `REGISTER_FSM(State_FlashMimic)` FSM state header |
| `src/State_FlashMimic.cpp` | `deploy/robots/g1_29dof/src/State_FlashMimic.cpp` | 50 Hz real-time ONNXRuntime loop with closed-loop pre-roll, closed-loop FixStand settle, ORT optimization/pinning, parallel 2-DoF damping compensation, and non-blocking async telemetry flush |
| `src/main_example.cpp` | `deploy/robots/g1_29dof/main.cpp` (reference) | Shows required `#include "State_FlashMimic.h"` linker registration and fail-closed `rt/lowcmd` channel guard |
| `config/fsm_config_snippet.yaml` | `deploy/robots/g1_29dof/config/config.yaml` (merge) | Conflict-free `Velocity -> FlashMimic -> Velocity` FSM configuration |
| `scripts/run_g1_ctrl.sh` | `deploy/robots/g1_29dof/scripts/run_g1_ctrl.sh` (optional) | Duplicate-process-safe launcher with optional relocatable `libs/` and `/dev/shm` console logging |
| `scripts/ram_telemetry_uploader.py` | `deploy/robots/g1_29dof/scripts/ram_telemetry_uploader.py` (optional) | Zero-disk-IO RAM CSV uploader to a workstation HTTP receiver |
| `exported/policy.onnx` + `params/deploy.yaml` | `deploy/robots/g1_29dof/config/policy/flashmimic/g1_default/` | Exported policy & canonical G1 PD / decoder config |
| `motions/*.bin` | `deploy/robots/g1_29dof/config/policy/flashmimic/motions/` | 50 Hz binary motion packs |

## 2. Critical Interface Contracts & Real-G1 Lessons

1. **Explicit Header Registration in `main.cpp`**: `unitree_rl_lab` compiles `src/*.cpp` into a static library before linking `g1_ctrl`. You **must** add `#include "State_FlashMimic.h"` to `main.cpp` (see `src/main_example.cpp`); otherwise the linker drops `State_FlashMimic.o` and `CtrlFSM` throws `Unknown FSM type FlashMimic`.
2. **Fail-Closed `rt/lowcmd` Ownership**: On startup, if another publisher (typically the factory motion service) is active on `rt/lowcmd`, call `unitree::robot::go2::shutdown()`, recheck, and **exit immediately** if `rt/lowcmd` is still active so two controllers never fight the actuators.
3. **Closed-Loop Pre-Roll & Settle for `Velocity` Handover**:
   - On a standing floor, avoid open-loop PD interpolation (`lead_in_duration_s: 0.0`) toward asymmetric mid-stride clip frames, which lacks active balance feedback.
   - Instead, trigger FlashMimic states from active `Velocity` balance with `closed_loop_lead_in_s: 0.5` (smoothly cosine-blending reference joints and lookahead goals from measured stance to clip frame 0 under active 50 Hz RL balance) and `settle_duration_s: 1.5` (closed-loop upright stand-up to the official `FixStand` stance with locked current yaw) before returning to `finish_state: Velocity`.
4. **Onboard Latency & Parallel 2-DoF Damping Compensation**:
   - Enabling `ort_graph_opt_all: true`, `ort_intra_op_threads: 2`, and `cpu_affinity_cores: [4, 5]` (with constructor warmup and pre-allocated ORT memory info) reduces Jetson Orin NX inference time from ~5.3 ms to ~2.6 ms.
   - Real G1 parallel 2-DoF ankle/waist linkages exhibit lower effective roll damping than serial URDF defaults. Set `kd_scale_parallel_roll: 1.70` and `kd_scale_parallel_pitch: 1.0` to compensate only SDK joints `{5, 11, 13}` in `lowcmd` while leaving hip, knee, yaw, and arm gains untouched.
5. **Non-Blocking Zero-Disk-IO Telemetry**:
   - `State_FlashMimic::exit()` moves the pre-allocated RAM telemetry buffer to a detached background writer so the `FlashMimic -> Velocity` handover never blocks on CSV I/O.
   - Point `log_output_dir` to `/dev/shm/flashmimic` (RAM tmpfs) on Jetson Orin to avoid NVMe writeback stalls during continuous testing, and optionally stream completed CSVs off the robot with `scripts/ram_telemetry_uploader.py`.
6. **Static ONNX Shape & Physical Action History**:
   - `flashmimic-export` outputs static `obs: float32[1, 1749] -> actions: float32[1, 29]` with the frozen Welford normalizer fused inside ONNX.
   - The 10-frame action history (`obs[610:900]`) stores the executed clipped physical action `u_clip = clip(u_phys, -20, 20)` in policy order — **not** the raw normalized ONNX output `a in [-1, 1]`.
7. **Hardware Safety Envelopes**:
   - Keep `Passive` (`LT + B`) bound as an unconditional emergency stop from every FlashMimic FSM state, and keep `RB + X` (`Velocity`) / `RB + Y` (`FixStand`) conflict-free from entry triggers in `Velocity`.
   - Set `use_hw_88nm_hip_pitch_limit: true` in `deploy.yaml` for standard 88 Nm G1 hip-pitch hardware. Transient empty `[pos] ∩ [tau]` intersections clamp to the nearest safe position boundary with explicit telemetry; sustained empty intersections beyond `max_consecutive_empty_intersection_steps` (default `5`), joint over-travel, bad orientation, or non-finite values fault immediately to `Passive`.

## 3. Standalone C++17 Verification

Build and run the zero-dependency unit test without needing `unitree_rl_lab` or `onnxruntime`:

```bash
make cpp-test
```
