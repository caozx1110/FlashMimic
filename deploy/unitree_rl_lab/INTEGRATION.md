# Unitree `unitree_rl_lab` (G1 29-DoF) Drop-In Integration Guide

This C++17 adapter integrates FlashMimic ONNX policies (`exported/policy.onnx`), deployment parameters (`params/deploy.yaml`), and 50 Hz binary motion packs (`*.bin`) directly into `unitreerobotics/unitree_rl_lab` (`deploy/robots/g1_29dof/`).

## 1. File Mapping (Drop-In)

Assuming `unitreerobotics/unitree_rl_lab` is cloned at `$UNITREE_RL_LAB`:

| FlashMimic File | Target Path in `$UNITREE_RL_LAB` | Purpose |
| --- | --- | --- |
| `include/FlashMimicMotionPack.h` | `deploy/robots/g1_29dof/include/FlashMimicMotionPack.h` | Zero-dependency C++17 reader for 50 Hz binary motion packs (`FMM1` / `FBM1`, enforces `\|fps - 50\| <= 1e-3`) |
| `include/FlashMimicControllerCore.h` | `deploy/robots/g1_29dof/include/FlashMimicControllerCore.h` | 1749D observation builder, 10-frame ring buffer, `t=0` IMU yaw alignment, `reference_residual + soft-knee + VFF` decoder, closed-loop pre-roll & settle goal builders, IMU/orientation checks, joint/torque safety guards, 50 Hz telemetry logger |
| `include/State_FlashMimic.h` | `deploy/robots/g1_29dof/include/State_FlashMimic.h` | `REGISTER_FSM(State_FlashMimic)` FSM state header (non-virtual destructor matching `unitree_rl_lab` `FSMState`) |
| `src/State_FlashMimic.cpp` | `deploy/robots/g1_29dof/src/State_FlashMimic.cpp` | 50 Hz real-time ONNXRuntime loop with closed-loop pre-roll, closed-loop FixStand settle, ORT optimization/pinning, parallel 2-DoF damping compensation, prominent safety banner, Passive zero-gain fault frames, and non-blocking async telemetry flush |
| `src/main_example.cpp` | `deploy/robots/g1_29dof/main.cpp` (reference) | Shows required `#include "State_FlashMimic.h"` linker registration and fail-closed `rt/lowcmd` channel guard |
| `framework_patches/FSM/{BaseState,CtrlFSM,FSMState}.h` | `deploy/include/FSM/` | Install together. The FSM locks `lowcmd` before each `enter()` and `run()` and calls `unlockAndPublish()` afterward, including initial entry and transitions. |
| `framework_patches/isaaclab/devices/keyboard/keyboard.h` | `deploy/include/isaaclab/devices/keyboard/keyboard.h` | Skips the reader thread on non-TTY stdin so detached launches with `</dev/null` leave CPU core 4 available for inference. |
| `config/fsm_config_snippet.yaml` | `deploy/robots/g1_29dof/config/config.yaml` (merge) | Conflict-free `Velocity -> FlashMimic -> Velocity` FSM configuration |
| `scripts/run_g1_ctrl.sh` | `deploy/robots/g1_29dof/scripts/run_g1_ctrl.sh` (optional) | Duplicate-process-safe launcher with optional relocatable `libs/` and `/dev/shm` console logging |
| `scripts/ram_telemetry_uploader.py` | `deploy/robots/g1_29dof/scripts/ram_telemetry_uploader.py` (optional) | Zero-disk-IO RAM CSV uploader to a workstation HTTP receiver |
| `exported/policy.onnx` + `params/deploy.yaml` | `deploy/robots/g1_29dof/config/policy/flashmimic/g1_default/` | Exported policy & canonical G1 PD / decoder config |
| `motions/*.bin` | `deploy/robots/g1_29dof/config/policy/flashmimic/motions/` | 50 Hz binary motion packs |

Copy the contents of `framework_patches/` into `$UNITREE_RL_LAB/deploy/include/` and rebuild all FSM states together. State callbacks write commands under the framework lock. Do not lock or publish `lowcmd` again inside them.

## 2. Critical Interface Contracts & Real-G1 Lessons

1. **Explicit Header Registration in `main.cpp`**: `unitree_rl_lab` compiles `src/*.cpp` into a static library before linking `g1_ctrl`. You **must** add `#include "State_FlashMimic.h"` to `main.cpp` (see `src/main_example.cpp`); otherwise the linker drops `State_FlashMimic.o` and `CtrlFSM` throws `Unknown FSM type FlashMimic`.
2. **Fail-Closed `rt/lowcmd` Ownership**: On startup, if another publisher (typically the factory motion service) is active on `rt/lowcmd`, call `unitree::robot::go2::shutdown()`, recheck, and **exit immediately** if `rt/lowcmd` is still active so two controllers never fight the actuators.
3. **Closed-Loop Pre-Roll & Settle for `Velocity` Handover**:
   - On a standing floor, avoid open-loop PD interpolation (`lead_in_duration_s: 0.0`) toward asymmetric mid-stride clip frames, which lacks active balance feedback.
   - Instead, trigger FlashMimic states from active `Velocity` balance with `closed_loop_lead_in_s: 0.5` (smoothly cosine-blending reference joints and lookahead goals from measured stance to clip frame 0 under active 50 Hz RL balance) and `settle_duration_s: 1.5` (closed-loop upright stand-up to the official `FixStand` stance with locked current yaw) before returning to `finish_state: Velocity`.
   - At clip frame 0 after pre-roll, `realign_yaw()` uses the latest IMU reading and the clip heading. It preserves the last physical action and all ten frames of observation history.
4. **Shared inference and motor gains**
   - States share one ORT environment. Matching policy paths, thread counts, graph optimization levels and CPU affinity settings share one session and three warmup runs. The snippet pins workers to cores `[4, 5]` on Linux.
   - Keep `kd_scale_parallel_roll` and `kd_scale_parallel_pitch` at `1.0` for training PD gains. Overrides apply to roll joints `{5, 11, 13}` and pitch joints `{4, 10, 14}`. Both `tau_est` and the torque guard use the commanded damping.
   - In `params/deploy.yaml`, `flashmimic_decoder.safety.enable_joint_limit_clamp` and `enable_torque_guard` default to `false`, including when the safety section is omitted. The orientation guard remains enabled by default.
5. **Non-Blocking Zero-Disk-IO Telemetry**:
   - `State_FlashMimic::exit()` moves the pre-allocated RAM telemetry buffer to a detached background writer so the `FlashMimic -> Velocity` handover never blocks on CSV I/O.
   - Point `log_output_dir` to `/dev/shm/flashmimic` (RAM tmpfs) on Jetson Orin to avoid NVMe writeback stalls during continuous testing, and optionally stream completed CSVs off the robot with `scripts/ram_telemetry_uploader.py`.
6. **Static ONNX Shape & Physical Action History**:
   - `flashmimic-export` outputs static `obs: float32[1, 1749] -> actions: float32[1, 29]` with the frozen Welford normalizer fused inside ONNX.
   - The 10-frame action history (`obs[610:900]`) stores the executed clipped physical action `u_clip = clip(u_phys, -20, 20)` in policy order — **not** the raw normalized ONNX output `a in [-1, 1]`.
7. **Safety Banner, Flip / Ground Get-Up Support & Physical Safety Floor**:
   - **Startup & Enter Safety Banner**: Both config load and `enter()` print a boxed summary of the active Orientation Guard, Torque Guard, Joint Limit Clamp, and control knobs (`vff`, `parallel_roll_kd_scale`, `parallel_pitch_kd_scale`, `action_ema_alpha`).
   - **Orientation Guard (Enabled by Default; Disable for Backflips / Ground Get-Up)**:
     - Default `bad_orientation_limit_rad: 1.0` (~57.3°) checks tilt synchronously before arming in `enter()` and on every control frame across lead-in, closed-loop pre-roll, playback, and settle. Both the startup banner and every bad-orientation fault log prominently remind you how to disable it when needed.
     - **Running Backflips, Prone/Supine, or Ground Get-Up Motions**: Set `bad_orientation_limit_rad: 0` (or `null`) in `params/deploy.yaml` under `flashmimic_decoder.safety:` to cleanly disable tilt termination (always use an overhead safety hoist). Even when tilt termination is disabled, broken/NaN/zero IMU packets still fault immediately to `Passive`.
   - **Warn-Not-Block Actuator & Joint Limit Overrides**:
     - Default limits match official Unitree G1 Rev 1.0 Mode 5 (`88 Nm` hip pitch, `35 Nm` ankle/waist roll/pitch). Custom overrides (e.g., Mode 12 `139 Nm` hip pitch, `50 Nm` parallel ankle/waist, `torque_guard_ratio > 1.0`, disabled guards, or widened joint limits) are **never hard-blocked** — instead, the terminal prints prominent `[WARNING]` messages listing the exact joints & values so you can verify your robot's actual actuator mode before arming.
   - **Passive Zero-Gain Fault Frame**: On any fault (broken IMU, `NaN`/`Inf`, orientation fault when enabled, joint over-travel, or sustained empty `[pos] ∩ [tau]` intersection), `State_FlashMimic` immediately writes a safe Passive zero-gain frame (`kp=0, kd=3.0, dq=0, tau=0`, finite `q`) and transitions to `Passive`. Always keep `Passive` (`LT + B`) bound as an unconditional emergency stop from every state.
   - **Optional ONNX Checksum**: `deploy_meta.yaml` is not required on the robot. If you want checksum verification, set `flashmimic_decoder.expected_policy_onnx_sha256` in `deploy.yaml`.

## 3. Standalone C++17 Verification

Build and run the zero-dependency unit test (and, when `yaml-cpp` is installed, the full `State_FlashMimic` adapter test):

```bash
make cpp-test
```
