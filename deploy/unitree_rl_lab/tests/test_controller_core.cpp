// Standalone zero-dependency C++17 verification test for FlashMimicControllerCore
// and FlashMimicMotionPack. Compile with:
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -Ideploy/unitree_rl_lab/include deploy/unitree_rl_lab/tests/test_controller_core.cpp -o /tmp/flashmimic_cpp_test

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>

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
    // Relative rotation must be identity: first two columns = [1, 0, 0, 1, 0, 0]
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
    params.enable_joint_limit_clamp = false;
    params.enable_torque_guard = false;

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
}

void test_safety_guards()
{
    using namespace flashmimic;
    DecoderParams params{};
    params.enable_joint_limit_clamp = true;
    params.joint_limit_margin_rad = 0.02f;
    params.enable_torque_guard = true;
    params.torque_guard_ratio = 0.90f;
    params.use_hw_88nm_hip_pitch_limit = true;

    FlashMimicControllerCore core(params);
    std::array<float, kActorObsDim> obs{};
    std::array<float, kNumJoints> norm_act{};
    norm_act.fill(1.0f);
    std::array<float, kNumJoints> q_sdk = kDefaultJointPosSdk;
    std::array<float, kNumJoints> dq_sdk{};

    const auto cmd = core.decode_action(norm_act, obs, q_sdk, dq_sdk);
    require(cmd.finite_ok && cmd.safety_clamped, "safety guard clamps extreme action");
    for (size_t j = 0; j < kNumJoints; ++j) {
        require(cmd.joint_pos_target_sdk[j] >= kJointLimitLowSdk[j] + 0.02f - 1e-5f, "joint lo limit");
        require(cmd.joint_pos_target_sdk[j] <= kJointLimitHighSdk[j] - 0.02f + 1e-5f, "joint hi limit");
        require(std::fabs(cmd.estimated_torque_sdk[j]) <= 0.90f * kTorqueLimitG1HwSdk[j] + 1e-3f,
                "88Nm torque guard");
    }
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
    hdr.flags = 3;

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

    std::filesystem::remove(tmp);
}

}  // namespace

int main()
{
    test_joint_permutation_bijection();
    test_yaw_alignment_invariance();
    test_obs_builder_and_decoder();
    test_safety_guards();
    test_motion_pack_binary_io();
    std::cout << "[PASS] All FlashMimic C++17 controller core & motion pack checks succeeded.\n";
    return 0;
}
