/*
 * Real yaml-cpp C++17 verification for State_FlashMimic (closed-loop pre-roll/settle + warn-not-block safety
 * banner + configurable flip/get-up orientation guard + Passive zero-gain fault frames + 50 Hz pack).
 * Compile & run on Linux (or macOS with yaml-cpp):
 *   g++ -std=c++17 -O2 -Wall -Wextra -Werror \
 *     -Ideploy/unitree_rl_lab/include \
 *     -Ideploy/unitree_rl_lab/tests/mock_sdk \
 *     deploy/unitree_rl_lab/src/State_FlashMimic.cpp \
 *     deploy/unitree_rl_lab/tests/test_adapter_yaml_safety.cpp \
 *     -lyaml-cpp -pthread -o /tmp/flashmimic_adapter_yaml_test
 */

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include "State_FlashMimic.h"
#include <spdlog/spdlog.h>

namespace
{

void require(bool cond, const char* msg)
{
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        std::exit(1);
    }
}

void write_text(const std::filesystem::path& p, const std::string& content)
{
    std::filesystem::create_directories(p.parent_path());
    std::ofstream ofs(p);
    require(ofs.is_open(), "open file for writing");
    ofs << content;
}

bool mock_log_contains(const std::string& level_filter, const std::string& substr)
{
    std::lock_guard<std::mutex> lock(spdlog::mock_log_mutex());
    for (const auto& entry : spdlog::mock_logs()) {
        if (!level_filter.empty() && entry.level != level_filter) {
            continue;
        }
        if (entry.rendered.find(substr) != std::string::npos) {
            return true;
        }
    }
    return false;
}

std::string make_deploy_yaml(
    const std::string& safety_block =
        "  safety:\n"
        "    enable_joint_limit_clamp: true\n"
        "    joint_limit_margin_rad: 0.02\n"
        "    enable_torque_guard: true\n"
        "    torque_guard_ratio: 0.90\n"
        "    use_hw_88nm_hip_pitch_limit: true\n"
        "    bad_orientation_limit_rad: 1.0\n",
    const std::string& extra_decoder = "",
    const std::string& step_dt_str = "0.02")
{
    std::ostringstream oss;
    oss << "step_dt: " << step_dt_str << "\n"
        << "stiffness: [99.098, 99.098, 40.179, 99.098, 28.501, 28.501, 99.098, 99.098, 40.179, 99.098, 28.501, 28.501, 40.179, 28.501, 28.501, 14.251, 14.251, 14.251, 14.251, 14.251, 16.778, 16.778, 14.251, 14.251, 14.251, 14.251, 14.251, 16.778, 16.778]\n"
        << "damping: [6.309, 6.309, 2.558, 6.309, 1.814, 1.814, 6.309, 6.309, 2.558, 6.309, 1.814, 1.814, 2.558, 1.814, 1.814, 0.907, 0.907, 0.907, 0.907, 0.907, 1.068, 1.068, 0.907, 0.907, 0.907, 0.907, 0.907, 1.068, 1.068]\n"
        << "default_joint_pos: [-0.312, -0.312, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.669, 0.669, 0.2, 0.2, -0.363, -0.363, 0.2, -0.2, 0.0, 0.0, 0.0, 0.0, 0.6, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]\n"
        << "actions:\n"
        << "  JointPositionAction:\n"
        << "    scale: [0.3506614565849304, 0.3506614565849304, 0.5475464463233948, 0.3506614565849304, 0.3506614565849304, 0.4385773241519928, 0.5475464463233948, 0.5475464463233948, 0.4385773241519928, 0.3506614565849304, 0.3506614565849304, 0.4385773241519928, 0.4385773241519928, 0.4385773241519928, 0.4385773241519928, 0.4385773241519928, 0.4385773241519928, 0.4385773241519928, 0.4385773241519928, 0.4385773241519928, 0.4385773241519928, 0.4385773241519928, 0.4385773241519928, 0.4385773241519928, 0.4385773241519928, 0.07450087368488312, 0.07450087368488312, 0.07450087368488312, 0.07450087368488312]\n"
        << "observations:\n"
        << "  flashmimic_supermimic_goal:\n"
        << "    params:\n"
        << "      future_frame_offsets: [1, 2, 3, 5, 8, 12, 18, 26, 37, 50]\n"
        << "flashmimic_decoder:\n"
        << "  normalized_action_mode: reference_residual\n"
        << "  normalized_action_gain: 2.25\n"
        << "  normalized_action_gain_max: 4.5\n"
        << "  normalized_action_atanh_bound: null\n"
        << "  reference_velocity_feedforward: 0.0637\n"
        << "  action_clip_value: 20.0\n"
        << extra_decoder
        << safety_block;
    return oss.str();
}

void write_motion_pack(const std::filesystem::path& path, uint32_t num_frames = 4, float fps = 50.0f)
{
    using namespace flashmimic;
    Fbm1Header hdr{};
    std::memcpy(hdr.magic, "FBM1", 4);
    hdr.version = 1;
    hdr.num_frames = num_frames;
    hdr.num_joints = kNumJoints;
    hdr.goal_dim = kGoalDim;
    hdr.record_floats = kRecordFloats;
    hdr.fps = fps;
    hdr.safe_lead_in_frames = 2;
    hdr.flags = kFbm1FlagPolicyOrder | kFbm1FlagHasGoal;

    std::vector<float> payload(num_frames * kRecordFloats, 0.0f);
    for (uint32_t f = 0; f < num_frames; ++f) {
        const size_t base = static_cast<size_t>(f) * kRecordFloats;
        for (size_t i = 0; i < kNumJoints; ++i) {
            payload[base + i] = kDefaultJointPosSdk[kJointIdsMap[i]];
        }
        payload[base + 58] = 1.0f;
    }
    std::filesystem::create_directories(path.parent_path());
    std::ofstream ofs(path, std::ios::binary);
    require(ofs.is_open(), "write motion pack");
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(payload.data()),
              static_cast<std::streamsize>(payload.size() * sizeof(float)));
}

std::filesystem::path make_bundle(
    const std::filesystem::path& root,
    const std::string& name,
    const std::string& yaml_content)
{
    const auto dir = root / name;
    write_text(dir / "params" / "deploy.yaml", yaml_content);
    write_text(dir / "exported" / "policy.onnx", "MOCK_ONNX_PAYLOAD");
    return dir;
}

void set_fsm_config(
    const std::filesystem::path& proj,
    const std::string& state_name,
    const std::string& policy_rel,
    const std::string& motion_rel,
    const std::string& extra_yaml = "")
{
    param::proj_dir = proj;
    std::ostringstream oss;
    oss << "FSM:\n"
        << "  " << state_name << ":\n"
        << "    policy_dir: " << policy_rel << "\n"
        << "    motion_file: " << motion_rel << "\n"
        << "    finish_state: Velocity\n"
        << extra_yaml;
    param::config = YAML::Load(oss.str());
}

void test_non_virtual_destructor_contract()
{
    static_assert(!std::has_virtual_destructor_v<FSMState>,
                  "FSMState destructor must be non-virtual (matches official unitree_rl_lab)");
    static_assert(!std::has_virtual_destructor_v<State_FlashMimic>,
                  "State_FlashMimic destructor must be non-virtual (no override)");
}

void test_warn_not_block_banner_and_overrides(const std::filesystem::path& tmp)
{
    write_motion_pack(tmp / "clip.bin", 4, 50.0f);

    // 1. Default config (NO deploy_meta.yaml required!): loads cleanly, prints startup banner + ORIENTATION TIP!
    make_bundle(tmp, "b_default", make_deploy_yaml());
    spdlog::clear_mock_logs();
    set_fsm_config(
        tmp, "FM_Default", "b_default", "clip.bin",
        "    kd_scale_parallel_roll: 1.70\n    kd_scale_parallel_pitch: 1.0\n    action_ema_alpha: 0.85\n");
    {
        State_FlashMimic st(201, "FM_Default");
        require(mock_log_contains("INFO", "FlashMimic Safety Summary"), "prints boxed safety summary");
        require(mock_log_contains("INFO", "Orientation Guard : ENABLED"), "reports orientation guard enabled");
        require(mock_log_contains("WARN", "ORIENTATION TIP"), "prints prominent flip/get-up orientation tip");
        require(mock_log_contains("WARN", "bad_orientation_limit_rad: 0"), "tip names bad_orientation_limit_rad: 0");
        require(mock_log_contains("INFO", "parallel_roll_kd_scale"), "prints active control knobs");
    }

    // 2. Mode 12 / 50 Nm ankle / 139 Nm hip / ratio > 1.0 / widened joint limits / YAML anchor:
    //    MUST LOAD CLEANLY (WARN ONLY, NEVER BLOCK!) and emit clear [WARNING]s!
    const std::string mode12_and_wide =
        "  safety:\n"
        "    enable_joint_limit_clamp: true\n"
        "    joint_limit_margin_rad: 0.02\n"
        "    joint_limit_high_sdk: [3.5, 2.9671, 2.7576, 2.8798, 0.5236, 0.2618, 2.8798, 0.5236, 2.7576, 2.8798, 0.5236, 0.2618, 2.618, 0.52, 0.52, 2.6704, 2.2515, 2.618, 2.0944, 1.97222, 1.61443, 1.61443, 2.6704, 1.5882, 2.618, 2.0944, 1.97222, 1.61443, 1.61443]\n"
        "    enable_torque_guard: true\n"
        "    torque_guard_ratio: 1.15\n"
        "    use_hw_88nm_hip_pitch_limit: false\n"
        "    use_sim_mode12_torque_profile: true\n"
        "    bad_orientation_limit_rad: 2.2\n";
    make_bundle(tmp, "b_mode12", "anchor_dt: &dt 0.02\n" + make_deploy_yaml(mode12_and_wide, "", "*dt"));
    spdlog::clear_mock_logs();
    set_fsm_config(tmp, "FM_Mode12", "b_mode12", "clip.bin");
    {
        State_FlashMimic st(202, "FM_Mode12");
        require(mock_log_contains("WARN", "exceed Unitree G1 Rev 1.0 Mode 5 defaults"),
                "warns when torque table exceeds Mode 5 defaults");
        require(mock_log_contains("WARN", "torque_guard_ratio"), "warns when torque_guard_ratio > 1.0");
        require(mock_log_contains("WARN", "exceed Rev 1.0 URDF defaults"), "warns on widened joint limits");
        require(mock_log_contains("WARN", "relaxed beyond 90 deg"), "warns on relaxed orientation limit");
    }

    // 3. Disabled torque guard + disabled joint limit clamp + disabled orientation guard (0 AND null):
    //    MUST LOAD CLEANLY (WARN ONLY) with prominent warnings!
    for (const char* ori_raw : {"0", "null"}) {
        const std::string ori_val(ori_raw);
        const std::string disabled_safety =
            "  safety:\n"
            "    enable_joint_limit_clamp: false\n"
            "    enable_torque_guard: false\n"
            "    bad_orientation_limit_rad: " + ori_val + "\n";
        make_bundle(tmp, "b_disabled_" + ori_val, make_deploy_yaml(disabled_safety));
        spdlog::clear_mock_logs();
        set_fsm_config(tmp, "FM_Dis", "b_disabled_" + ori_val, "clip.bin");
        State_FlashMimic st(203, "FM_Dis");
        require(mock_log_contains("WARN", "[WARNING] ORIENTATION GUARD DISABLED"),
                "warns orientation guard disabled with standardized [WARNING] marker");
        require(mock_log_contains("WARN", "[WARNING] TORQUE GUARD DISABLED"),
                "warns torque guard disabled with standardized [WARNING] marker");
        require(mock_log_contains("WARN", "[WARNING] JOINT LIMIT CLAMP DISABLED"),
                "warns joint limit clamp disabled with standardized [WARNING] marker");
    }

    // 4. Missing safety section keeps both guards opt-in.
    make_bundle(tmp, "b_nosafety", make_deploy_yaml(""));
    spdlog::clear_mock_logs();
    set_fsm_config(tmp, "FM_NoSafe", "b_nosafety", "clip.bin");
    {
        State_FlashMimic st(204, "FM_NoSafe");
        require(mock_log_contains("WARN", "flashmimic_decoder.safety omitted"),
                "warns when safety section omitted");
        require(mock_log_contains("WARN", "TORQUE GUARD DISABLED") &&
                mock_log_contains("WARN", "JOINT LIMIT CLAMP DISABLED"),
                "omitted safety section preserves disabled guard defaults");
    }
}

void test_shared_ort_warmup(const std::filesystem::path& tmp)
{
    write_motion_pack(tmp / "shared.bin");
    make_bundle(tmp, "shared", make_deploy_yaml());
    const int sessions = Ort::Session::created;
    const int runs = Ort::Session::runs;
    set_fsm_config(tmp, "Walk", "shared", "shared.bin");
    State_FlashMimic walk(220, "Walk");
    set_fsm_config(tmp, "Dance", "./shared", "shared.bin");
    State_FlashMimic dance(221, "Dance");
    require(Ort::Session::created == sessions + 1 && Ort::Session::runs == runs + 3,
            "same policy and options share a session warmed up exactly three times");
    set_fsm_config(tmp, "Single", "shared", "shared.bin", "    ort_intra_op_threads: 1\n");
    State_FlashMimic single(222, "Single");
    require(Ort::Env::created == 1 && Ort::Session::created == sessions + 2 &&
            Ort::Session::runs == runs + 6, "different thread counts share only the environment");
}

void test_basic_sanity_and_50hz_rejections(const std::filesystem::path& tmp)
{
    write_motion_pack(tmp / "clip.bin", 4, 50.0f);
    write_motion_pack(tmp / "clip_25hz.bin", 4, 25.0f);

    auto expect_ctor_throws = [&](const std::string& bundle_name,
                                  const std::string& motion_name,
                                  const char* label) {
        set_fsm_config(tmp, "FM_Bad", bundle_name, motion_name);
        bool threw = false;
        try {
            State_FlashMimic st(205, "FM_Bad");
        } catch (const std::exception&) {
            threw = true;
        }
        if (!threw) {
            std::cerr << "[FAIL] Expected constructor rejection for: " << label << "\n";
            std::exit(1);
        }
    };

    // 25 Hz motion pack rejected (prevents double-speed playback).
    make_bundle(tmp, "b_ok_for_25", make_deploy_yaml());
    expect_ctor_throws("b_ok_for_25", "clip_25hz.bin", "25 Hz motion pack");

    // Non-50Hz step_dt rejected.
    make_bundle(tmp, "b_bad_dt", make_deploy_yaml(
        "  safety:\n    bad_orientation_limit_rad: 1.0\n", "", "0.01"));
    expect_ctor_throws("b_bad_dt", "clip.bin", "non-50Hz step_dt");

    // NaN gain rejected.
    {
        std::string s = make_deploy_yaml();
        s.replace(s.find("normalized_action_gain: 2.25"), 28, "normalized_action_gain: .nan");
        make_bundle(tmp, "b_nan_gain", s);
        expect_ctor_throws("b_nan_gain", "clip.bin", "NaN normalized_action_gain");
    }

    // Non-positive gain rejected.
    {
        std::string s = make_deploy_yaml();
        s.replace(s.find("normalized_action_gain: 2.25"), 28, "normalized_action_gain: -1.0");
        make_bundle(tmp, "b_neg_gain", s);
        expect_ctor_throws("b_neg_gain", "clip.bin", "negative normalized_action_gain");
    }

    // Negative atanh_bound rejected.
    {
        std::string s = make_deploy_yaml();
        s.replace(s.find("normalized_action_atanh_bound: null"), 35, "normalized_action_atanh_bound: -1.0");
        make_bundle(tmp, "b_neg_atanh", s);
        expect_ctor_throws("b_neg_atanh", "clip.bin", "negative atanh_bound");
    }

    // Excessive atanh_bound (> action_clip_value) rejected (matches offline verifier).
    {
        std::string s = make_deploy_yaml();
        s.replace(s.find("normalized_action_atanh_bound: null"), 35, "normalized_action_atanh_bound: 23.0");
        make_bundle(tmp, "b_over_atanh", s);
        expect_ctor_throws("b_over_atanh", "clip.bin", "atanh_bound > action_clip_value");
    }

    // Blank / empty YAML document rejected.
    make_bundle(tmp, "b_empty_yaml", "");
    expect_ctor_throws("b_empty_yaml", "clip.bin", "empty deploy.yaml");

    // Misspelled normalized_action_mode rejected (never silently falls back to direct!).
    {
        std::string s = make_deploy_yaml();
        s.replace(s.find("normalized_action_mode: reference_residual"), 42, "normalized_action_mode: reference_residul");
        make_bundle(tmp, "b_bad_mode", s);
        expect_ctor_throws("b_bad_mode", "clip.bin", "misspelled normalized_action_mode");
    }

    // Short 28-element joint_ids_map rejected.
    {
        std::string s = "joint_ids_map: [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27]\n" +
                        make_deploy_yaml();
        make_bundle(tmp, "b_short_jmap", s);
        expect_ctor_throws("b_short_jmap", "clip.bin", "28-element joint_ids_map");
    }

    // Short 28-element actions.JointPositionAction.offset and NaN offset rejected.
    {
        std::string s = make_deploy_yaml();
        const size_t pos = s.find("  JointPositionAction:\n");
        s.insert(pos + 23, "    offset: [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]\n");
        make_bundle(tmp, "b_short_off", s);
        expect_ctor_throws("b_short_off", "clip.bin", "28-element action offset");
    }
    {
        std::string s = make_deploy_yaml();
        const size_t pos = s.find("  JointPositionAction:\n");
        s.insert(pos + 23, "    offset: [.nan,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]\n");
        make_bundle(tmp, "b_nan_off", s);
        expect_ctor_throws("b_nan_off", "clip.bin", "NaN action offset");
    }

    // Scaled damping overflow (3e38 * 1.70 = Inf on parallel roll joint SDK 5) rejected!
    {
        std::string s = make_deploy_yaml();
        const size_t p_damp = s.find("damping: [");
        const size_t p_end = s.find("]\n", p_damp);
        s.replace(
            p_damp,
            p_end - p_damp + 2,
            "damping: [6.309, 6.309, 2.558, 6.309, 1.814, 3e38, 6.309, 6.309, 2.558, 6.309, 1.814, 1.814, 2.558, 1.814, 1.814, 0.907, 0.907, 0.907, 0.907, 0.907, 1.068, 1.068, 0.907, 0.907, 0.907, 0.907, 0.907, 1.068, 1.068]\n");
        make_bundle(tmp, "b_kd_overflow", s);
        set_fsm_config(tmp, "FM_KdOvf", "b_kd_overflow", "clip.bin", "    kd_scale_parallel_roll: 1.70\n");
        bool threw = false;
        try {
            State_FlashMimic st(206, "FM_KdOvf");
        } catch (const std::exception&) {
            threw = true;
        }
        require(threw, "3e38 * 1.70 scaled kd overflow must be rejected in constructor");
    }

    // Optional expected_policy_onnx_sha256: mismatch rejected when explicitly set.
    make_bundle(
        tmp,
        "b_bad_sha",
        make_deploy_yaml(
            "  safety:\n    bad_orientation_limit_rad: 1.0\n",
            "  expected_policy_onnx_sha256: \"0000000000000000000000000000000000000000000000000000000000000000\"\n"));
    expect_ctor_throws("b_bad_sha", "clip.bin", "explicit expected_policy_onnx_sha256 mismatch");
}

void test_runtime_imu_flip_and_passive_fault_frames(const std::filesystem::path& tmp)
{
    write_motion_pack(tmp / "clip.bin", 4, 50.0f);
    make_bundle(tmp, "b_rt_on", make_deploy_yaml());
    make_bundle(
        tmp,
        "b_rt_flip",
        make_deploy_yaml(
            "  safety:\n"
            "    enable_joint_limit_clamp: true\n"
            "    enable_torque_guard: true\n"
            "    bad_orientation_limit_rad: 0\n"));

    flashmimic_mock_sdk::LowCmdHolder lowcmd_holder;
    flashmimic_mock_sdk::LowStateHolder lowstate_holder;

    auto reset_healthy = [&]() {
        std::lock_guard<std::mutex> lock(lowstate_holder.mutex_);
        lowstate_holder.msg_.imu_state().quaternion() = {1.0f, 0.0f, 0.0f, 0.0f};
        lowstate_holder.msg_.imu_state().gyroscope() = {0.0f, 0.0f, 0.0f};
        for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
            lowstate_holder.msg_.motor_state()[j].q() = flashmimic::kDefaultJointPosSdk[j];
            lowstate_holder.msg_.motor_state()[j].dq() = 0.0f;
        }
    };
    auto seed_active = [&]() {
        for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
            lowcmd_holder.msg_.motor_cmd()[j].kp() = 99.0f;
            lowcmd_holder.msg_.motor_cmd()[j].kd() = 6.0f;
            lowcmd_holder.msg_.motor_cmd()[j].tau() = 12.0f;
            lowcmd_holder.msg_.motor_cmd()[j].dq() = 1.0f;
            lowcmd_holder.msg_.motor_cmd()[j].q() = 0.0f;
        }
    };
    auto assert_passive_frame = [&](const char* ctx) {
        for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
            const auto& mc = lowcmd_holder.msg_.motor_cmd()[j];
            require(std::isfinite(mc.q_), ctx);
            require(mc.kp_ == 0.0f, ctx);
            require(std::fabs(mc.kd_ - State_FlashMimic::kPassiveSafeKd) < 1e-6f, ctx);
            require(mc.dq_ == 0.0f, ctx);
            require(mc.tau_ == 0.0f, ctx);
        }
    };

    // Case 1: Orientation guard ENABLED + upside-down IMU at enter() -> Passive frame + tip in ERROR log.
    set_fsm_config(tmp, "FM_RT", "b_rt_on", "clip.bin", "    lead_in_duration_s: 0.04\n");
    {
        State_FlashMimic st(210, "FM_RT");
        st.lowcmd = &lowcmd_holder;
        st.lowstate = &lowstate_holder;
        reset_healthy();
        seed_active();
        lowstate_holder.msg_.imu_state().quaternion() = {0.0f, 1.0f, 0.0f, 0.0f};
        spdlog::clear_mock_logs();

        st.enter();
        assert_passive_frame("upside-down enter() with guard enabled writes Passive frame");
        require(st.registered_checks.front().second == FSMStringMap.right.at("Passive"),
                "Passive fault check is at the front of registered_checks");
        require(st.registered_checks.front().first(), "fault_triggered latched on upside-down enter()");
        require(mock_log_contains("ERROR", "bad_orientation_limit_rad: 0"),
                "bad orientation fault log reminds user how to disable for flips/get-up");
        st.run();
        assert_passive_frame("run() keeps Passive frame after fault");
        st.exit();
    }

    // Case 2: Orientation guard DISABLED (bad_orientation_limit_rad: 0) + upside-down IMU at enter() -> ARMS CLEANLY (for flips / ground get-up)!
    set_fsm_config(
        tmp, "FM_Flip", "b_rt_flip", "clip.bin",
        "    closed_loop_lead_in_s: 0.04\n    settle_duration_s: 0.04\n    kd_scale_parallel_roll: 1.70\n");
    {
        State_FlashMimic st(211, "FM_Flip");
        st.lowcmd = &lowcmd_holder;
        st.lowstate = &lowstate_holder;
        reset_healthy();
        lowstate_holder.msg_.imu_state().quaternion() = {0.0f, 1.0f, 0.0f, 0.0f};
        // At this velocity only scaled damping reaches the torque guard at enter().
        lowstate_holder.msg_.motor_state()[5].dq() = 11.0f;

        st.enter();
        require(!st.registered_checks.front().first(),
                "upside-down enter() arms cleanly when bad_orientation_limit_rad == 0 (flips/get-up)");
        require(std::fabs(lowcmd_holder.msg_.motor_cmd()[0].kp_ - flashmimic::kSonicKpSdk[0]) < 1e-4f,
                "armed kp matches hip_pitch");
        // Verify parallel 2-DoF roll kd scaling (1.70x ONLY on SDK {5, 11, 13}).
        require(std::fabs(lowcmd_holder.msg_.motor_cmd()[5].kd_ - flashmimic::kSonicKdSdk[5] * 1.70f) < 1e-4f,
                "parallel roll joint 5 gets 1.70x kd");
        const auto& roll = lowcmd_holder.msg_.motor_cmd()[5];
        const float tau = roll.kp_ * (roll.q_ - flashmimic::kDefaultJointPosSdk[5]) - roll.kd_ * 11.0f;
        require(std::fabs(tau + 0.90f * flashmimic::kTorqueLimitG1HwSdk[5]) < 1e-4f,
                "controller torque guard uses exactly the commanded scaled kd");
        require(std::fabs(lowcmd_holder.msg_.motor_cmd()[4].kd_ - flashmimic::kSonicKdSdk[4]) < 1e-4f,
                "parallel pitch joint 4 keeps 1.0x kd");
        st.run();
        st.exit();
    }

    // Case 3: Orientation guard DISABLED (0) + broken/NaN/zero IMU at enter() -> STILL FAULTS to Passive!
    for (const auto& bad_imu : std::vector<std::pair<std::array<float, 4>, std::array<float, 3>>>{
             {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}},
             {{std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}},
             {{1.0f, 0.0f, 0.0f, 0.0f}, {0.0f, std::numeric_limits<float>::quiet_NaN(), 0.0f}},
         }) {
        State_FlashMimic st(212, "FM_Flip");
        st.lowcmd = &lowcmd_holder;
        st.lowstate = &lowstate_holder;
        reset_healthy();
        seed_active();
        lowstate_holder.msg_.imu_state().quaternion() = bad_imu.first;
        lowstate_holder.msg_.imu_state().gyroscope() = bad_imu.second;

        st.enter();
        assert_passive_frame("broken IMU faults to Passive even when tilt guard disabled");
        require(st.registered_checks.front().first(), "broken IMU latches fault_triggered");
        st.exit();
    }

    // Case 4: Mid-lead-in flip to upside-down with orientation guard ENABLED -> immediate Passive!
    set_fsm_config(tmp, "FM_RT", "b_rt_on", "clip.bin", "    lead_in_duration_s: 0.04\n");
    {
        State_FlashMimic st(213, "FM_RT");
        st.lowcmd = &lowcmd_holder;
        st.lowstate = &lowstate_holder;
        reset_healthy();
        spdlog::clear_mock_logs();

        st.enter();
        require(!st.registered_checks.front().first(), "healthy enter() arms without fault");
        {
            std::lock_guard<std::mutex> lock(lowstate_holder.mutex_);
            lowstate_holder.msg_.imu_state().quaternion() = {0.0f, 1.0f, 0.0f, 0.0f};
        }
        // Immediate 1 kHz run() check (ZERO sleep!) catches tilt fault on that exact tick!
        st.run();
        assert_passive_frame("run() immediately publishes Passive frame on flip without waiting for 50 Hz thread");
        require(st.registered_checks.front().first(), "mid-lead-in flip latches fault immediately in run()");
        require(mock_log_contains("ERROR", "bad_orientation_limit_rad: 0"),
                "run() orientation fault log includes flip/get-up reminder");
        st.exit();
    }

    // Case 5: Single-tick transient NaN gyro pulse between 50 Hz policy ticks (ZERO sleep!) ->
    //         immediate Passive frame (kp == 0) AND fault stays latched even after IMU recovers!
    set_fsm_config(tmp, "FM_RT", "b_rt_on", "clip.bin", "    closed_loop_lead_in_s: 0.5\n");
    {
        State_FlashMimic st(215, "FM_RT");
        st.lowcmd = &lowcmd_holder;
        st.lowstate = &lowstate_holder;
        reset_healthy();
        spdlog::clear_mock_logs();

        st.enter();
        require(!st.registered_checks.front().first(), "healthy enter() arms cleanly before transient NaN test");
        st.run();
        for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
            const auto& motor = lowcmd_holder.msg_.motor_cmd()[j];
            require(motor.kp_ == flashmimic::kSonicKpSdk[j] && motor.kd_ == flashmimic::kSonicKdSdk[j],
                    "default PD gains match training on every joint");
        }
        require(lowcmd_holder.msg_.motor_cmd()[0].kp_ > 0.0f, "healthy run() publishes active kp");

        // Inject single-tick NaN gyro and invoke run() IMMEDIATELY with ZERO sleep.
        {
            std::lock_guard<std::mutex> lock(lowstate_holder.mutex_);
            lowstate_holder.msg_.imu_state().gyroscope()[1] = std::numeric_limits<float>::quiet_NaN();
        }
        st.run();
        assert_passive_frame("single-tick transient NaN gyro immediately writes Passive frame (kp==0) on that exact tick");
        require(st.registered_checks.front().first(), "single-tick transient NaN gyro latches fault immediately");

        // Restore healthy IMU and run() again: fault MUST stay latched and Passive MUST stay published.
        reset_healthy();
        st.run();
        assert_passive_frame("fault stays latched and Passive frame remains published after IMU recovers");
        require(st.registered_checks.front().first(), "latched fault persists after IMU recovery");
        st.exit();
    }

    // Case 6: Simultaneous latched safety fault + user Velocity joystick transition ->
    //         official CtrlFSM first-match rule MUST select Passive (not Velocity)!
    {
        bool joystick_velocity_pressed = true;
        param::mock_pre_registered_checks = {
            {[&]() -> bool { return joystick_velocity_pressed; }, FSMStringMap.right.at("Velocity")},
        };
        set_fsm_config(tmp, "FM_Prio", "b_rt_on", "clip.bin", "    closed_loop_lead_in_s: 0.04\n");
        State_FlashMimic st(216, "FM_Prio");
        param::mock_pre_registered_checks.clear();

        st.lowcmd = &lowcmd_holder;
        st.lowstate = &lowstate_holder;
        reset_healthy();
        st.enter();
        {
            std::lock_guard<std::mutex> lock(lowstate_holder.mutex_);
            lowstate_holder.msg_.imu_state().quaternion() = {0.0f, 0.0f, 0.0f, 0.0f};
        }
        st.run();
        assert_passive_frame("zero quaternion writes Passive frame");

        // Official CtrlFSM first-match scan:
        int selected_next_state = -1;
        for (const auto& chk : st.registered_checks) {
            if (chk.first()) {
                selected_next_state = chk.second;
                break;
            }
        }
        require(selected_next_state == FSMStringMap.right.at("Passive"),
                "latched Passive fault MUST outrank simultaneous Velocity joystick predicate");
        st.exit();
    }

    // Case 7: Exact 50 Hz policy tick timing (0.5 s -> 25, 1.5 s -> 75, 0.06 s -> 3 closed-loop pre-roll steps).
    {
        const int64_t dt_ns = flashmimic::validate_step_dt_ns(0.02f);
        require(flashmimic::duration_to_policy_ticks(0.5f, dt_ns) == 25u, "0.5 s -> exact 25 ticks");
        require(flashmimic::duration_to_policy_ticks(1.5f, dt_ns) == 75u, "1.5 s -> exact 75 ticks");

        set_fsm_config(
            tmp, "FM_Ticks", "b_rt_on", "clip.bin",
            "    closed_loop_lead_in_s: 0.06\n    settle_duration_s: 0.0\n");
        State_FlashMimic st(217, "FM_Ticks");
        st.lowcmd = &lowcmd_holder;
        st.lowstate = &lowstate_holder;
        reset_healthy();
        spdlog::clear_mock_logs();
        // Simulate yaw drift between the final pre-roll sample and the first clip sample.
        int tick = 0;
        float frame_zero_cos = 0.0f;
        Ort::Session::observe = [&](const float* obs) {
            ++tick;
            if (tick == 3) {
                std::lock_guard<std::mutex> lock(lowstate_holder.mutex_);
                lowstate_holder.msg_.imu_state().quaternion() = {std::cos(0.1f), 0, 0, std::sin(0.1f)};
            } else if (tick == 4) {
                frame_zero_cos = obs[930 + 9 * 6];  // newest root rotation R00
            }
        };
        st.enter();
        for (int wait_i = 0; wait_i < 40; ++wait_i) {
            if (st.registered_checks.back().first()) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        require(mock_log_contains("INFO", "Closed-loop pre-roll done ({} steps") &&
                mock_log_contains("INFO", " | 3 | "),
                "0.06 s closed-loop pre-roll executes exact 3 steps (not 4)");
        st.exit();
        Ort::Session::observe = {};
        require(std::fabs(frame_zero_cos - 1.0f) < 1e-5f,
                "first clip inference sees yaw re-locked to the latest IMU sample");
    }

    // Case 8: Startup NaN motor position -> Passive zero-gain finite frame.
    set_fsm_config(tmp, "FM_RT", "b_rt_on", "clip.bin", "    lead_in_duration_s: 0.04\n");
    {
        State_FlashMimic st(214, "FM_RT");
        st.lowcmd = &lowcmd_holder;
        st.lowstate = &lowstate_holder;
        reset_healthy();
        seed_active();
        lowstate_holder.msg_.motor_state()[3].q() = std::numeric_limits<float>::quiet_NaN();
        st.enter();
        assert_passive_frame("startup NaN joint pos writes Passive finite frame");
        st.exit();
    }

    // Case 9: lead_in_duration_s == 0.0 and short 0.04 s (no silent 50-step / 1.0 s floor).
    for (const char* lead_in_str : {"0.0", "0.04"}) {
        set_fsm_config(
            tmp, "FM_ShortLead", "b_rt_on", "clip.bin",
            std::string("    lead_in_duration_s: ") + lead_in_str +
                "\n    closed_loop_lead_in_s: 0.0\n    settle_duration_s: 0.0\n");
        State_FlashMimic st(218, "FM_ShortLead");
        st.lowcmd = &lowcmd_holder;
        st.lowstate = &lowstate_holder;
        reset_healthy();
        const auto t0 = std::chrono::steady_clock::now();
        st.enter();
        for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
            require(std::isfinite(lowcmd_holder.msg_.motor_cmd()[j].q_), "tick-0 target_q_sdk finite");
        }
        bool finished = false;
        for (int wait_i = 0; wait_i < 60; ++wait_i) {
            if (st.registered_checks.back().first()) {
                finished = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                    std::chrono::steady_clock::now() - t0)
                                    .count();
        require(!st.registered_checks.front().first(), "short/zero lead-in triggers no fault");
        require(finished, "short/zero lead-in clip finishes cleanly");
        require(elapsed_ms < 600, "short/zero lead-in must not be silently padded to 50 steps (1.0 s)");
        st.exit();
    }
}

}  // namespace

int main()
{
    const auto tmp = std::filesystem::temp_directory_path() / "flashmimic_adapter_yaml_test_dir";
    std::filesystem::remove_all(tmp);
    std::filesystem::create_directories(tmp);

    test_non_virtual_destructor_contract();
    test_shared_ort_warmup(tmp);
    test_warn_not_block_banner_and_overrides(tmp);
    test_basic_sanity_and_50hz_rejections(tmp);
    test_runtime_imu_flip_and_passive_fault_frames(tmp);

    std::filesystem::remove_all(tmp);
    std::cout << "[PASS] All State_FlashMimic yaml-cpp + safety banner + warn-not-block + Passive fault-frame checks succeeded.\n";
    return 0;
}
