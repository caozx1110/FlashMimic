// Standalone zero-dependency C++17 verification test for FlashMimicControllerCore
// and FlashMimicMotionPack. Compile with:
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -Ideploy/unitree_rl_lab/include deploy/unitree_rl_lab/tests/test_controller_core.cpp -o /tmp/flashmimic_cpp_test

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>

#include "FlashMimicControllerCore.h"
#include "FlashMimicMotionPack.h"

namespace
{

void require(bool cond, const char* msg)
{
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        std::exit(1);
    }
}

bool near(float a, float b, float tol = 1e-5f)
{
    return std::fabs(a - b) <= tol;
}

void test_joint_permutation_bijection()
{
    using namespace flashmimic;
    for (size_t i = 0; i < kNumJoints; ++i) {
        const int sdk = kJointIdsMap[i];
        require(sdk >= 0 && sdk < static_cast<int>(kNumJoints), "kJointIdsMap bounds");
        require(kJointToPolicy[static_cast<size_t>(sdk)] == static_cast<int>(i),
                "kJointToPolicy inverse of kJointIdsMap");
    }
}

void test_yaw_alignment_invariance()
{
    using namespace flashmimic;
    // Arbitrary 73-degree yaw rotation around Z axis
    const float angle = 73.0f * 3.14159265358979323846f / 180.0f;
    const std::array<float, 4> q_yaw{std::cos(0.5f * angle), 0.0f, 0.0f, std::sin(0.5f * angle)};
    const std::array<float, 4> q_ref = quat_normalize({0.98f, 0.05f, -0.07f, 0.12f});
    const std::array<float, 4> q_robot = quat_mul(q_yaw, q_ref);

    const std::array<float, 4> q_align = compute_yaw_alignment_quat(q_robot, q_ref);
    const std::array<float, 4> q_aligned_ref = quat_mul(q_align, q_ref);
    const std::array<float, 4> q_rel = quat_mul(quat_conjugate(q_robot), q_aligned_ref);
    const auto rot6 = quat_to_rot6(q_rel);
    const std::array<float, 6> expected{1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f};
    for (size_t i = 0; i < 6; ++i) {
        require(near(rot6[i], expected[i], 1e-4f), "yaw alignment identity rot6");
    }
}

void test_obs_builder_and_decoder()
{
    using namespace flashmimic;
    DecoderParams params{};
    params.reference_residual_mode = true;
    params.gain_g0 = 2.25f;
    params.has_gain_max = true;
    params.gain_max_g1 = 4.5f;
    params.vff_tau = 0.0637f;
    params.action_clip_value = 20.0f;
    require(!params.enable_joint_limit_clamp && !params.enable_torque_guard,
            "joint clamp and torque guard are opt-in");

    FlashMimicControllerCore core(params);

    std::array<float, kNumJoints> q_ref_pol{};
    std::array<float, kNumJoints> dq_ref_pol{};
    std::array<float, 4> q_ref_quat{1.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, kGoalDim> goal{};
    for (size_t i = 0; i < kNumJoints; ++i) {
        q_ref_pol[i] = kDefaultJointPosSdk[kJointIdsMap[i]] + 0.05f * std::sin(static_cast<float>(i));
        dq_ref_pol[i] = 0.2f * std::cos(static_cast<float>(i));
        goal[44 + i] = 0.1f * dq_ref_pol[i];  // scaled dq_ref(t+1)
    }

    MotionFrameView frame{q_ref_pol.data(), dq_ref_pol.data(), q_ref_quat.data(), goal.data()};
    std::array<float, 4> pelvis_quat{1.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 3> ang_vel{0.1f, -0.2f, 0.3f};
    std::array<float, kNumJoints> q_sdk = kDefaultJointPosSdk;
    std::array<float, kNumJoints> dq_sdk{};

    std::array<float, kActorObsDim> obs{};
    core.reset(pelvis_quat, ang_vel, q_sdk, dq_sdk, frame, obs);

    // Verify 10-frame backfill on reset for base_ang_vel [0:30]
    for (size_t h = 0; h < kHistoryLength; ++h) {
        require(near(obs[3 * h + 0], 0.1f), "ang_vel x backfill");
        require(near(obs[3 * h + 1], -0.2f), "ang_vel y backfill");
        require(near(obs[3 * h + 2], 0.3f), "ang_vel z backfill");
    }

    // Verify reference_residual + soft-knee + VFF decode formula
    std::array<float, kNumJoints> norm_act{};
    norm_act.fill(0.5f);
    const auto cmd = core.decode_action(norm_act, obs, q_sdk, dq_sdk);
    require(cmd.finite_ok, "decoded command finite");

    for (size_t i = 0; i < kNumJoints; ++i) {
        const float def_pol = kDefaultJointPosSdk[kJointIdsMap[i]];
        const float s_pol = kSonicActionScalePolicy[i];
        const float base = (q_ref_pol[i] - def_pol) / s_pol;
        const float vff = 0.0637f * dq_ref_pol[i] / s_pol;
        const float a = 0.5f;
        const float expected_u = base + vff + 2.25f * a + (4.5f - 2.25f) * a * a * a;
        require(near(cmd.physical_action_policy[i], expected_u, 1e-4f), "soft-knee+VFF u_phys");
    }

    // Verify next step stores clipped physical action (NOT raw normalized action) in obs[610:900]
    std::array<float, kActorObsDim> obs2{};
    core.build_observation(pelvis_quat, ang_vel, q_sdk, dq_sdk, frame, obs2);
    const size_t newest_act_offset = 610 + 9 * kNumJoints;
    for (size_t i = 0; i < kNumJoints; ++i) {
        require(near(obs2[newest_act_offset + i], cmd.clipped_physical_action_policy[i], 1e-5f),
                "last_action history stores clipped physical action");
    }

    // The pelvis drifted during pre-roll, and the clip starts at a different heading.
    const std::array<float, 4> drifted{std::cos(0.1f), 0.0f, 0.0f, std::sin(0.1f)};
    q_ref_quat = {std::cos(-0.3f), 0.0f, 0.0f, std::sin(-0.3f)};
    core.realign_yaw(drifted, frame.root_quat_ref_wxyz);
    core.build_observation(drifted, ang_vel, q_sdk, dq_sdk, frame, obs2);
    const std::array<float, 6> identity{1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f};
    for (size_t i = 0; i < identity.size(); ++i) {
        require(near(obs2[930 + 9 * 6 + i], identity[i]), "frame zero re-locks relative yaw");
    }
    for (size_t i = 0; i < kNumJoints; ++i) {
        require(near(obs2[newest_act_offset + i], cmd.clipped_physical_action_policy[i]) &&
                near(obs2[newest_act_offset - kNumJoints + i], cmd.clipped_physical_action_policy[i]),
                "yaw re-lock preserves both last action and pre-roll history");
    }

    // Negative or excessive (> action_clip_value) atanh_bound fails closed in decode_action.
    DecoderParams bad_atanh = params;
    bad_atanh.has_atanh_bound = true;
    bad_atanh.atanh_bound = -1.0f;
    FlashMimicControllerCore bad_core(bad_atanh);
    const auto bad_cmd = bad_core.decode_action(norm_act, obs, q_sdk, dq_sdk);
    require(!bad_cmd.finite_ok && bad_cmd.safety_fault, "negative atanh_bound fails closed");

    DecoderParams over_atanh = params;
    over_atanh.has_atanh_bound = true;
    over_atanh.atanh_bound = 23.0f;  // > action_clip_value (20.0f)
    FlashMimicControllerCore over_core(over_atanh);
    const auto over_cmd = over_core.decode_action(norm_act, obs, q_sdk, dq_sdk);
    require(!over_cmd.finite_ok && over_cmd.safety_fault, "atanh_bound > action_clip_value fails closed");

    // Exact 50 Hz phase tick counts (no binary32 promotion drift: 0.5 s -> 25, 1.5 s -> 75).
    const int64_t dt_ns = validate_step_dt_ns(0.02f);
    require(dt_ns == 20000000LL, "50 Hz dt_ns == 20,000,000");
    require(duration_to_policy_ticks(0.0f, dt_ns) == 0u, "0.0 s -> 0 ticks");
    require(duration_to_policy_ticks(0.5f, dt_ns) == 25u, "0.5 s @ 50 Hz -> exact 25 ticks");
    require(duration_to_policy_ticks(1.5f, dt_ns) == 75u, "1.5 s @ 50 Hz -> exact 75 ticks");
    require(duration_to_policy_ticks(0.04f, dt_ns) == 2u, "0.04 s @ 50 Hz -> exact 2 ticks");
    require(duration_to_policy_ticks(0.025f, dt_ns) == 2u, "0.025 s @ 50 Hz rounds up to 2 ticks");
}

void test_safety_guards_and_imu_floor()
{
    using namespace flashmimic;
    DecoderParams default_params{};
    require(default_params.use_hw_88nm_hip_pitch_limit, "use_hw_88nm_hip_pitch_limit defaults to true");
    require(near(kTorqueLimitG1HwSdk[0], 88.0f), "Mode 5 default hip_pitch == 88 Nm");
    require(near(kTorqueLimitG1HwSdk[4], 35.0f), "Mode 5 default ankle_pitch == 35 Nm");
    require(near(kTorqueLimitG1HwSdk[13], 35.0f), "Mode 5 default waist_roll == 35 Nm");

    DecoderParams params{};
    params.enable_joint_limit_clamp = true;
    params.joint_limit_margin_rad = 0.02f;
    params.enable_torque_guard = true;
    params.torque_guard_ratio = 0.90f;

    FlashMimicControllerCore core(params);
    std::array<float, kActorObsDim> obs{};
    std::array<float, kNumJoints> norm_act{};
    norm_act.fill(1.0f);
    std::array<float, kNumJoints> q_sdk = kDefaultJointPosSdk;
    std::array<float, kNumJoints> dq_sdk{};

    const auto cmd = core.decode_action(norm_act, obs, q_sdk, dq_sdk);
    require(cmd.finite_ok && !cmd.safety_fault && cmd.safety_clamped, "safety guard clamps extreme action");
    for (size_t j = 0; j < kNumJoints; ++j) {
        require(cmd.joint_pos_target_sdk[j] >= kJointLimitLowSdk[j] + 0.02f - 1e-5f, "joint lo limit");
        require(cmd.joint_pos_target_sdk[j] <= kJointLimitHighSdk[j] - 0.02f + 1e-5f, "joint hi limit");
        require(std::fabs(cmd.estimated_torque_sdk[j]) <= 0.90f * kTorqueLimitG1HwSdk[j] + 1e-3f,
                "Mode 5 torque guard");
    }

    // Verify post-guard last_physical_action_policy_ consistency with executed target.
    for (size_t i = 0; i < kNumJoints; ++i) {
        const int sdk_j = kJointIdsMap[i];
        const float expected_u = std::clamp(
            (cmd.joint_pos_target_sdk[sdk_j] - kDefaultJointPosSdk[sdk_j]) / kSonicActionScalePolicy[i],
            -params.action_clip_value,
            params.action_clip_value);
        require(near(core.last_physical_action_policy()[i], expected_u, 1e-4f),
                "post-guard last_physical_action_policy consistency");
    }

    // Transient disjoint [pos] ∩ [tau] clamps to safe pos boundary; sustained (>5 steps) faults cleanly.
    std::array<float, kNumJoints> dq_extreme{};
    dq_extreme[5] = 50.0f;
    std::array<float, kNumJoints> q_extreme = kDefaultJointPosSdk;
    q_extreme[5] = 0.24f;
    core.reset_safety_guard_state();
    for (uint32_t s = 1u; s <= params.max_consecutive_empty_intersection_steps; ++s) {
        const auto safe_transient = core.clamp_and_verify_target_sdk(q_extreme, q_extreme, dq_extreme);
        require(safe_transient.ok && safe_transient.empty_intersection_clamped &&
                    safe_transient.empty_intersection_joint_mask == (1u << 5) &&
                    safe_transient.consecutive_empty_intersection_steps == s,
                "transient empty intersection clamps to safe pos boundary with telemetry");
        require(near(safe_transient.joint_pos_target_sdk[5], kJointLimitHighSdk[5] - 0.02f, 1e-5f),
                "transient empty intersection clamps strictly to pos_hi");
    }
    const auto safe_disjoint = core.clamp_and_verify_target_sdk(q_extreme, q_extreme, dq_extreme);
    require(!safe_disjoint.ok && safe_disjoint.finite_ok && safe_disjoint.fault_joint == 5,
            "sustained empty intersection must trigger fault on joint 5");
    const auto prev_last_act = core.last_physical_action_policy();
    const auto cmd_disjoint = core.decode_action(norm_act, obs, q_extreme, dq_extreme);
    require(cmd_disjoint.finite_ok && cmd_disjoint.safety_fault && cmd_disjoint.fault_joint == 5,
            "decode_action must reject sustained empty safety interval");
    for (size_t i = 0; i < kNumJoints; ++i) {
        require(near(core.last_physical_action_policy()[i], prev_last_act[i], 1e-6f),
                "faulted decode_action must not mutate last_physical_action_policy");
    }

    // IMU & orientation guard: enabled (1.0 rad) rejects upside-down; disabled (0.0) allows upside-down
    // for backflips / ground get-up while STILL faulting on broken/NaN/zero IMU!
    const std::array<float, 4> q_up{1.0f, 0.0f, 0.0f, 0.0f};
    const std::array<float, 4> q_inv{0.0f, 1.0f, 0.0f, 0.0f};
    const std::array<float, 4> q_zero{0.0f, 0.0f, 0.0f, 0.0f};
    const std::array<float, 4> q_nan{std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f, 0.0f};
    const std::array<float, 3> w_ok{0.0f, 0.0f, 0.0f};
    const std::array<float, 3> w_nan{0.0f, std::numeric_limits<float>::quiet_NaN(), 0.0f};

    require(check_imu_and_orientation(q_up, w_ok, 1.0f).ok, "upright IMU passes when enabled");
    const auto inv_on = check_imu_and_orientation(q_inv, w_ok, 1.0f);
    require(!inv_on.ok && inv_on.orientation_fault, "upside-down IMU faults when enabled");

    const auto inv_off = check_imu_and_orientation(q_inv, w_ok, 0.0f);
    require(inv_off.ok && !inv_off.orientation_fault, "upside-down IMU allowed when disabled (0.0) for flips/get-up");

    require(!check_imu_and_orientation(q_zero, w_ok, 0.0f).ok, "zero-norm IMU faults even when tilt guard disabled");
    require(!check_imu_and_orientation(q_nan, w_ok, 0.0f).ok, "NaN quat faults even when tilt guard disabled");
    require(!check_imu_and_orientation(q_up, w_nan, 0.0f).ok, "NaN gyro faults even when tilt guard disabled");
}

void test_cosine_lead_in_peak_velocity()
{
    using namespace flashmimic;
    std::array<float, kNumJoints> q_start = kDefaultJointPosSdk;
    std::array<float, kNumJoints> q_target = kDefaultJointPosSdk;
    q_start[0] -= 1.2f;
    q_target[0] += 1.0f;  // delta = 2.2 rad
    q_start[3] += 1.5f;
    q_target[3] -= 0.4f;  // delta = 1.9 rad

    const float step_dt = 0.02f;
    const uint32_t steps = compute_safe_lead_in_steps(q_start, q_target, step_dt, 0.8f, 50u);
    require(steps == 216u, "exact cosine lead-in frame count");
    require(compute_safe_lead_in_steps(q_start, q_start, step_dt) == 0u,
            "zero delta returns 0 steps without silent 50-step floor");
    std::array<float, kNumJoints> q_small = q_start;
    q_small[0] += 0.02f;
    require(compute_safe_lead_in_steps(q_start, q_small, step_dt) == 2u,
            "small delta honors exact computed steps < 50");

    std::array<float, kNumJoints> prev = q_start;
    float max_discrete_vel = 0.0f;
    for (uint32_t s = 0; s < steps; ++s) {
        const float u = static_cast<float>(s + 1) / static_cast<float>(steps);
        const float alpha = 0.5f * (1.0f - std::cos(static_cast<float>(kPiDouble) * u));
        for (size_t j = 0; j < kNumJoints; ++j) {
            const float q_curr = (1.0f - alpha) * q_start[j] + alpha * q_target[j];
            const float vel = std::fabs(q_curr - prev[j]) / step_dt;
            if (vel > max_discrete_vel) {
                max_discrete_vel = vel;
            }
            prev[j] = q_curr;
        }
    }
    require(max_discrete_vel <= 0.8f + 1e-4f, "cosine lead-in discrete peak velocity <= 0.8 rad/s");

    std::array<float, kNumJoints> q_nan = q_start;
    q_nan[2] = std::numeric_limits<float>::quiet_NaN();
    require(compute_safe_lead_in_steps(q_nan, q_target, step_dt) == 0u, "NaN q_start fails closed");
    require(validate_step_dt_ns(0.02f) == 20000000LL, "50 Hz step_dt == 20,000,000 ns");
    require(validate_step_dt_ns(0.01f) == 0, "100 Hz step_dt rejected");
    require(validate_step_dt_ns(1.0e+20f) == 0, "huge step_dt rejected");
    require(validate_step_dt_ns(std::numeric_limits<float>::quiet_NaN()) == 0, "NaN step_dt rejected");
}

void test_motion_pack_binary_io()
{
    using namespace flashmimic;
    const auto tmp = std::filesystem::temp_directory_path() / "flashmimic_test_pack.bin";
    Fbm1Header hdr{};
    std::memcpy(hdr.magic, "FBM1", 4);
    hdr.version = 1;
    hdr.num_frames = 3;
    hdr.num_joints = kNumJoints;
    hdr.goal_dim = kGoalDim;
    hdr.record_floats = kRecordFloats;
    hdr.fps = 50.0f;
    hdr.safe_lead_in_frames = 50;
    hdr.flags = kFbm1FlagPolicyOrder | kFbm1FlagHasGoal;

    std::vector<float> payload(3 * kRecordFloats, 0.0f);
    payload[0] = 0.123f;
    payload[kRecordFloats + 58] = 1.0f;

    {
        std::ofstream ofs(tmp, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        ofs.write(reinterpret_cast<const char*>(payload.data()),
                  static_cast<std::streamsize>(payload.size() * sizeof(float)));
    }

    MotionPack pack;
    std::string err;
    require(pack.load(tmp.string(), &err), err.c_str());
    require(pack.num_frames() == 3, "pack num_frames");
    require(near(pack.frame(0).q_ref_policy[0], 0.123f), "pack frame 0 value");
    require(near(pack.frame(1).root_quat_ref_wxyz[0], 1.0f), "pack frame 1 quat w");

    // Reject 25 Hz motion pack (prevents double-speed playback).
    const auto tmp_25 = std::filesystem::temp_directory_path() / "flashmimic_25hz_pack.bin";
    {
        Fbm1Header hdr_25 = hdr;
        hdr_25.fps = 25.0f;
        std::ofstream ofs(tmp_25, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&hdr_25), sizeof(hdr_25));
        ofs.write(reinterpret_cast<const char*>(payload.data()),
                  static_cast<std::streamsize>(payload.size() * sizeof(float)));
    }
    MotionPack pack_25;
    std::string err_25;
    require(!pack_25.load(tmp_25.string(), &err_25), "25 Hz pack must be rejected");

    // Reject 0-frame pack and NaN payload pack upfront.
    const auto tmp_zero = std::filesystem::temp_directory_path() / "flashmimic_zero_pack.bin";
    {
        Fbm1Header hdr_zero = hdr;
        hdr_zero.num_frames = 0;
        std::ofstream ofs(tmp_zero, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&hdr_zero), sizeof(hdr_zero));
    }
    MotionPack zero_pack;
    require(!zero_pack.load(tmp_zero.string(), &err), "0-frame pack must be rejected");

    const auto tmp_nan = std::filesystem::temp_directory_path() / "flashmimic_nan_pack.bin";
    {
        std::vector<float> bad_payload = payload;
        bad_payload[kRecordFloats + 7] = std::numeric_limits<float>::quiet_NaN();
        std::ofstream ofs(tmp_nan, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        ofs.write(reinterpret_cast<const char*>(bad_payload.data()),
                  static_cast<std::streamsize>(bad_payload.size() * sizeof(float)));
    }
    MotionPack nan_pack;
    require(!nan_pack.load(tmp_nan.string(), &err), "NaN pack must be rejected");

    std::filesystem::remove(tmp);
    std::filesystem::remove(tmp_25);
    std::filesystem::remove(tmp_zero);
    std::filesystem::remove(tmp_nan);
}

void test_preroll_and_fixstand_settle_helpers()
{
    using namespace flashmimic;

    require(near(tilt_rad_from_quat({1.0f, 0.0f, 0.0f, 0.0f}), 0.0f, 1e-5f), "upright tilt == 0");
    const float ang45 = 0.25f * static_cast<float>(kPiDouble);
    const std::array<float, 4> q_p45{std::cos(0.5f * ang45), 0.0f, std::sin(0.5f * ang45), 0.0f};
    require(near(tilt_rad_from_quat(q_p45), ang45, 1e-4f), "45 deg pitch tilt");
    require(!std::isfinite(tilt_rad_from_quat({std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f, 0.0f})),
            "NaN quat tilt must be non-finite");

    const auto tmp = std::filesystem::temp_directory_path() / "flashmimic_preroll_test.bin";
    Fbm1Header hdr{};
    std::memcpy(hdr.magic, "FBM1", 4);
    hdr.version = 1;
    hdr.num_frames = 20;
    hdr.num_joints = kNumJoints;
    hdr.goal_dim = kGoalDim;
    hdr.record_floats = kRecordFloats;
    hdr.fps = 50.0f;
    hdr.safe_lead_in_frames = 50;
    hdr.flags = 3;

    std::vector<float> payload(20 * kRecordFloats, 0.0f);
    for (size_t f = 0; f < 20; ++f) {
        float* row = payload.data() + f * kRecordFloats;
        for (size_t i = 0; i < kNumJoints; ++i) {
            row[i] = 0.25f + 0.01f * static_cast<float>(f);
            row[kNumJoints + i] = 1.0f + 0.1f * static_cast<float>(f);
        }
        row[2 * kNumJoints] = 1.0f;
    }
    {
        std::ofstream ofs(tmp, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        ofs.write(reinterpret_cast<const char*>(payload.data()),
                  static_cast<std::streamsize>(payload.size() * sizeof(float)));
    }
    MotionPack pack;
    std::string err;
    require(pack.load(tmp.string(), &err), err.c_str());

    std::array<float, kNumJoints> q_start_pol{};
    q_start_pol.fill(-0.15f);
    std::array<float, kNumJoints> pr_q{}, zero_dq{};
    std::array<float, kGoalDim> pr_goal{};
    const DecoderParams dp{};

    const auto f_first = fill_closed_loop_preroll_frame(
        pack, dp.future_frame_offsets, q_start_pol, 0u, 25u, pr_q, zero_dq, pr_goal);
    require(f_first.q_ref_policy[0] > -0.15f && f_first.q_ref_policy[0] < 0.25f,
            "preroll step 0 blends between start and frame 0");
    require(near(f_first.goal_vec[3], 1.0f) && near(f_first.goal_vec[6], 1.0f),
            "early preroll lookahead slot stays upright");
    const size_t slot7 = 7 * 73;
    require(near(f_first.goal_vec[slot7 + 15], 0.26f, 1e-5f), "spliced clip lookahead q_ref");
    require(near(f_first.goal_vec[slot7 + 44], 0.11f, 1e-5f), "spliced clip lookahead dq_ref*0.1");

    const auto f_last = fill_closed_loop_preroll_frame(
        pack, dp.future_frame_offsets, q_start_pol, 24u, 25u, pr_q, zero_dq, pr_goal);
    require(near(f_last.q_ref_policy[0], 0.25f, 1e-5f), "final preroll step reaches clip frame 0");
    std::filesystem::remove(tmp);

    const float yaw_align = 0.9f;
    const float yaw_cur = -1.1f;
    const std::array<float, 4> q_align{std::cos(0.5f * yaw_align), 0.0f, 0.0f, std::sin(0.5f * yaw_align)};
    const std::array<float, 4> q_cur{std::cos(0.5f * yaw_cur), 0.0f, 0.0f, std::sin(0.5f * yaw_cur)};
    std::array<float, kNumJoints> settle_pol{}, settle_zero_dq{};
    std::array<float, 4> ref_q_stand{};
    std::array<float, kGoalDim> stand_goal{};
    fill_fixstand_settle_buffers(q_cur, q_align, true, settle_pol, settle_zero_dq, ref_q_stand, stand_goal);

    const auto q_aligned = quat_mul(q_align, ref_q_stand);
    const auto rot6 = quat_to_rot6(quat_mul(quat_conjugate(q_cur), q_aligned));
    const std::array<float, 6> id_rot6{1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f};
    for (size_t i = 0; i < 6; ++i) {
        require(near(rot6[i], id_rot6[i], 1e-4f), "settle yaw lock identity rot6");
    }
    for (size_t i = 0; i < kNumJoints; ++i) {
        require(near(settle_pol[i], kFixStandJointPosSdk[kJointIdsMap[i]], 1e-6f),
                "settle joint target matches FixStand");
        require(near(stand_goal[9 * 73 + 15 + i], settle_pol[i], 1e-6f),
                "all settle goal lookahead slots hold FixStand");
    }
}

}  // namespace

int main()
{
    test_joint_permutation_bijection();
    test_yaw_alignment_invariance();
    test_obs_builder_and_decoder();
    test_safety_guards_and_imu_floor();
    test_cosine_lead_in_peak_velocity();
    test_motion_pack_binary_io();
    test_preroll_and_fixstand_settle_helpers();
    std::cout << "[PASS] All FlashMimic C++17 controller core & motion pack checks succeeded.\n";
    return 0;
}
