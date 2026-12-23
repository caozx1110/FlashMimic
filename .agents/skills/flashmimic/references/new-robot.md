# Porting FlashMimic to a New Humanoid Robot

This guide separates **executable contracts (`[Contract/Check]`)** from **Unitree G1 runnable defaults** and **EngineAI T800 reference-design experience (`[Cross-Robot Bundled]`)**. Always verify whether your target checkout ships assets and specs for a non-G1 robot before running commands.

## 1. Define a Single-Source `RobotSpec` `[Contract/Check]`

Never scatter DoF constants or body string shims across env, learner, and export code. Centralize the robot contract in a single immutable `RobotSpec`:

| Contract Field | Unitree G1 (29-DoF, Verified Runnable) | EngineAI T800 (25-DoF, Verified Runnable) | What Must Be Audited |
| :--- | :--- | :--- | :--- |
| `dof` / `actor_dim` / `goal_dim` | `29` / `1749` / `730` | `25` / `1545` / `650` | `goal_dim = 10 * (15 + 2 * dof)`, `actor_dim = 270 + 51 * dof` |
| `ref_width` (14 tracked bodies) | `240` | `232` | `13 * num_bodies + 2 * dof` |
| `critic_dim(num_support)` | `2043` (`18` support bodies) | `1879` (`21` support bodies) | `377 + 50 * dof + 12 * num_support` |
| Joint ordering | SDK order != policy order (explicit permutation) | Native SDK order == policy order | Verify `policy_to_joint` & `joint_to_policy` bijections + axis signs |
| `foot_bodies` vs `contact_foot_bodies` | `left/right_ankle_roll_link` (identical) | `LINK_ANKLE_ROLL_L/R` vs `LINK_FOOT_L/R` | Separate kinematic foot link from contact-sensor sole body if distinct |
| `upright_anchor_z` / `head_spec` | `0.55 m` / `("torso_link", (0, 0, 0.5))` | `0.72 m` / `("LINK_WAIST_YAW", (0.0067, 0, 0.506239))` | Keep head offset `y = 0` to preserve left-right mirror invariance |
| `mass_bodies` & `torso_scale` | Torso `0.8–2.5x`, wrists `0.8–2.5x` | Waist `0.8–1.5x`, elbows `0.8–2.5x` | Calibrate torso mass scale to physical mass ratio (`~33.3 kg` vs `~84.9 kg`) |

> **Hidden constant warning (`[Contract/Check]`)**: The fused reward kernel currently assumes **14 tracked bodies** (`13` non-root bodies + `4` end-effectors: 2 feet, 2 wrists) with fixed `13.0` and `4.0` denominators. If your robot changes the tracked-body count or end-effector count, update both the fused Warp kernel and reference PyTorch reward path together and verify `<= 1e-6` single-step parity.

## 2. Actuator PD, Action Scale, VFF & Target Entropy

1. **Action scale (`[Contract/Check]`)**: Verify per-joint `Kp`, `Kd`, effort limits, rotor armature, and action scale (`0.25 * effort_limit / Kp` under implicit-actuator convention). Check base quaternion convention (`wxyz` in MuJoCo), angular velocity frame (body-local vs world), and joint axis signs.
2. **Per-joint Velocity Feedforward (VFF) (`[Cross-Robot Bundled]`)**:
   - VFF time constant `τ_j = Kd_j / Kp_j` is physically coupled to each actuator's PD ratio.
   - Unitree G1 uses a uniform scalar `0.0637 s`, whereas heterogeneous-actuator robots like EngineAI T800 require a **per-joint VFF vector** (e.g., `0.0278–0.05 s` on legs, `0.03 s` on torso, `0.006 s` on arms/head). Never blindly copy G1's `0.0637 s` onto another robot.
3. **Per-dimension target entropy (`[Setup-Bounded Prior]`)**:
   - Scale Gaussian target entropy linearly with whole-robot action dimension `d` (valid only under the same action parameterization and entropy definition):
     ```text
     H_target(d, sigma) = d * (log(sigma) + 0.5 * log(2 * pi * e))
     ```
   - At `sigma = 0.12`: `d = 29 -> -20.3384`; `d = 25 -> -17.5331`. Treat this as a principled initial default rather than a guaranteed optimum.

## 3. Asymmetric Joint Limits & Row-Wise Mirror Masking `[Contract/Check]`

- Robots with asymmetric midline or paired limits (e.g., EngineAI T800 `J12_TORSO_YAW` in `[-4.381, +1.2392] rad`) do **not** require disabling mirror augmentation completely.
- Restrict mirroring to the valid symmetric sub-range (`[-1.2392, +1.2392] rad` for `J12`) via a **row-wise mask**: rows inside the sub-range are mirrored with `p = 0.5`; rows outside remain untouched to preserve physical feasibility.
- Run `scripts/check_contract.py mirror` AND verify in unit tests that **both** the slow reference path and any fused GPU `DirectMirror` path apply the exact row-wise mask.

## 4. Retargeting QC, Sentinel Assertions & Training-Only Blacklist

Four lessons from multi-generation cross-robot retargeting on the 25-DoF EngineAI T800:
1. **Do not rely on pure-orientation differential IK (`pos_weight = 0`)**: On the 25-DoF whole-body retargeting pipeline, local SMPL rotation glitches — and even glitch-free trajectories crossing shoulder-roll singularities — caused 180° arm flip-locks lasting `371–417` frames. Add shoulder-anchored elbow/wrist 3D position constraints and rotation spike filtering.
2. **Mandatory non-zero sentinel for custom geometric parameters (`[Contract/Check]`)**: A config field present in JSON does not prove the solver consumed it (an offline retargeter parser silently dropped `local_offset`, zeroing all four elbow offsets while interactive teleop read them). For every custom offset/margin parameter:
   - Assert the parsed solver object retains the non-zero value;
   - Verify invalid values fail loudly;
   - Audit both interactive and offline batch entry points;
   - Inspect **both** tail metrics (e.g., P99 arm error, self-collision frame count) **and** mean metrics — tail lock-up drops can coexist with worse mean arm angle error.
3. **Training-only clip blacklist, zero eval deletions (`[Contract/Check]`)**: Exclude irredeemably corrupted source clips from **training** samplers only (verify exclusion across uniform, prototype coreset, and critical-rewind paths, and pin the blacklist SHA-256). **Never** delete hard or bad clips from evaluation suites.
4. **Unseen-set & cross-eval disclosure**:
   - If held-out evaluation clips were inspected while tuning retargeting collision margins, disclose that contact explicitly and hold out an untouched test split for unseen-generalization claims.
   - Cross-evaluating two pre-trained model families across two retargeted datasets (`2x2`) cannot isolate algorithm vs data vs blacklist effects without full retrained cross-cells.

## 5. Foot Strictness vs Burst Motion Tradeoff `[Setup-Bounded Prior]`

- Combining a full-cycle **worst-foot position Smooth-L1** term (`0.03 m` tolerance, `0.10 m` Smooth-L1) with **reference ankle-speed gating (`vel_std = 0.8 m/s`) applied specifically to the double-ankle airborne contact penalty** substantially improved single-seed 1.5 h T800 strict foot tracking (`323 -> 506`, cutting foot failures `520 -> 269`) while modestly reducing burst-motion pass count (`728 -> 694`). Do **not** misapply that ankle-speed gate onto worst-foot clearance or lateral error terms.
- Never use phase-shift search (`±4` frames) to silently realign reference clips during evaluation.

## 6. Native Deployment Latency & Closed-Loop Closure Checks

- Separate physics simulation rate (`200–500 Hz`), control rate (`50 Hz`), and single-step policy inference latency.
- Always benchmark CPU ONNX/MNN latency serially on an **idle dedicated host** — shared-host CPU contention (`load 60+`) inflated a `1.22 ms` policy to `5.93 ms`.
- **Verified EngineAI T800 (25-DoF, `configs/t800_default.yaml`, `1×H200`, `1.50 h`, EMA)**: BONES-129k (`129,778` clips) Strict `92.41%` / SM `99.21%`, `MPJPE-L 11.00 mm`, `Drift 92.07 mm`, body orientation `3.43°`, LAFAN-862 Strict `52.82%` (`455.3/862`) / SM `86.85%` (`748.7/862`), CPU MNN `1.22 ms` (`p50 1.217 ms`, `p95 1.239 ms`), Gate 1 static `1.22e-6` / closed-loop `4.02e-6`.
- Numerical parity does **not** guarantee closed-loop motion success: always inspect per-category failure modes (squats, jumps, get-ups) explicitly during closed-loop native Sim2Sim checks.
