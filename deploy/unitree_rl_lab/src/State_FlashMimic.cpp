// Drop-in unitree_rl_lab FSM state implementation for FlashMimic on Unitree G1 29-DoF.
// Place in: unitree_rl_lab/deploy/robots/g1_29dof/src/State_FlashMimic.cpp

#include "State_FlashMimic.h"

#include <chrono>
#include <cmath>
#include <ctime>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include <spdlog/spdlog.h>
#include <yaml-cpp/yaml.h>

namespace
{

template <size_t N>
std::array<float, N> yaml_to_array_strict(
    const YAML::Node& node,
    const std::array<float, N>& fallback,
    const char* field_name)
{
    if (!node || node.IsNull()) {
        return fallback;
    }
    if (!node.IsSequence() || node.size() != N) {
        throw std::runtime_error(
            std::string("State_FlashMimic deploy.yaml field '") + field_name +
            "' must be a sequence of length " + std::to_string(N) +
            " (got size " + std::to_string(node.IsSequence() ? node.size() : 0) + ")");
    }
    std::array<float, N> out{};
    for (size_t i = 0; i < N; ++i) {
        const float val = node[i].as<float>();
        if (!std::isfinite(val)) {
            throw std::runtime_error(
                std::string("State_FlashMimic deploy.yaml field '") + field_name +
                "' has non-finite entry at index " + std::to_string(i));
        }
        out[i] = val;
    }
    return out;
}

float yaml_to_finite_float(const YAML::Node& node, const char* field_name)
{
    const float val = node.as<float>();
    if (!std::isfinite(val)) {
        throw std::runtime_error(
            std::string("State_FlashMimic deploy.yaml field '") + field_name + "' must be finite");
    }
    return val;
}

std::string make_timestamp_slug()
{
    const auto now = std::chrono::system_clock::now();
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf{};
    localtime_r(&tt, &tm_buf);
    std::ostringstream oss;
    oss << std::put_time(&tm_buf, "%Y%m%d_%H%M%S");
    return oss.str();
}

}  // namespace

State_FlashMimic::State_FlashMimic(int state_mode, std::string state_string)
    : FSMState(state_mode, state_string), state_name_(state_string)
{
    auto cfg = param::config["FSM"][state_string];
    auto policy_dir = param::parser_policy_dir(cfg["policy_dir"].as<std::string>());

    std::filesystem::path motion_bin = cfg["motion_file"].as<std::string>();
    if (!motion_bin.is_absolute()) {
        motion_bin = param::proj_dir / motion_bin;
    }
    std::string err;
    if (!motion_pack_.load(motion_bin.string(), &err)) {
        throw std::runtime_error("State_FlashMimic failed to load motion pack: " + err);
    }

    const YAML::Node deploy_cfg = YAML::LoadFile((policy_dir / "params" / "deploy.yaml").string());
    load_decoder_params_from_yaml(deploy_cfg);

    const double max_lead_in_s =
        static_cast<double>(flashmimic::kMaxLeadInSteps) * static_cast<double>(step_dt_);
    if (cfg["lead_in_duration_s"]) {
        const float raw_lead_in = yaml_to_finite_float(cfg["lead_in_duration_s"], "lead_in_duration_s");
        if (raw_lead_in < 0.0f || static_cast<double>(raw_lead_in) > max_lead_in_s) {
            throw std::runtime_error(
                "State_FlashMimic 'lead_in_duration_s' must be in [0, " +
                std::to_string(max_lead_in_s) + "]");
        }
        lead_in_duration_s_ = raw_lead_in;
    } else {
        if (motion_pack_.safe_lead_in_frames() > flashmimic::kMaxLeadInSteps) {
            throw std::runtime_error(
                "State_FlashMimic motion pack 'safe_lead_in_frames' exceeds kMaxLeadInSteps");
        }
        lead_in_duration_s_ = static_cast<float>(motion_pack_.safe_lead_in_frames()) * step_dt_;
    }

    if (cfg["log_output_dir"]) {
        log_output_dir_ = cfg["log_output_dir"].as<std::string>();
        if (!log_output_dir_.is_absolute()) {
            log_output_dir_ = param::proj_dir / log_output_dir_;
        }
    } else {
        log_output_dir_ = param::proj_dir / "logs" / "flashmimic";
    }

    init_onnx_session(policy_dir / "exported" / "policy.onnx");
    controller_ = std::make_unique<flashmimic::FlashMimicControllerCore>(decoder_params_);
    target_q_sdk_ = decoder_params_.default_joint_pos_sdk;

    spdlog::info(
        "[State_FlashMimic:{}] Loaded {} ({} frames @ {:.1f} Hz, {:.2f}s), lead_in={:.2f}s",
        state_name_, motion_bin.filename().string(),
        motion_pack_.num_frames(), motion_pack_.fps(), motion_pack_.duration_s(), lead_in_duration_s_);

    // Automatic transition back to FixStand / Velocity upon clean clip completion.
    const std::string finish_state =
        cfg["finish_state"] ? cfg["finish_state"].as<std::string>() : std::string("FixStand");
    if (FSMStringMap.right.find(finish_state) != FSMStringMap.right.end()) {
        this->registered_checks.emplace_back(
            [this]() -> bool { return motion_finished_.load(std::memory_order_acquire); },
            FSMStringMap.right.at(finish_state));
    }

    // Immediate Passive damped stop on bad orientation, NaN, or safety fault.
    this->registered_checks.emplace_back(
        [this]() -> bool { return fault_triggered_.load(std::memory_order_acquire); },
        FSMStringMap.right.at("Passive"));
}

void State_FlashMimic::load_decoder_params_from_yaml(const YAML::Node& deploy_cfg)
{
    step_dt_ = deploy_cfg["step_dt"]
                   ? yaml_to_finite_float(deploy_cfg["step_dt"], "step_dt")
                   : flashmimic::kExpectedControlDtS;
    step_dt_ns_ = flashmimic::validate_step_dt_ns(step_dt_);
    if (step_dt_ns_ <= 0) {
        throw std::runtime_error(
            "State_FlashMimic deploy.yaml 'step_dt' must be finite and within the 50 Hz control "
            "contract (0.02 +/- 1e-4 s)");
    }

    decoder_params_.kp_sdk =
        yaml_to_array_strict(deploy_cfg["stiffness"], flashmimic::kSonicKpSdk, "stiffness");
    decoder_params_.kd_sdk =
        yaml_to_array_strict(deploy_cfg["damping"], flashmimic::kSonicKdSdk, "damping");
    for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
        if (decoder_params_.kp_sdk[j] <= 0.0f || decoder_params_.kd_sdk[j] < 0.0f) {
            throw std::runtime_error(
                "State_FlashMimic deploy.yaml requires kp > 0 and kd >= 0 at joint " + std::to_string(j));
        }
    }

    // default_joint_pos in deploy.yaml is in policy order (matching unitree_rl_lab).
    if (deploy_cfg["default_joint_pos"] && !deploy_cfg["default_joint_pos"].IsNull()) {
        std::array<float, flashmimic::kNumJoints> fallback_pol{};
        for (size_t i = 0; i < flashmimic::kNumJoints; ++i) {
            fallback_pol[i] = flashmimic::kDefaultJointPosSdk[flashmimic::kJointIdsMap[i]];
        }
        const auto def_pol = yaml_to_array_strict(
            deploy_cfg["default_joint_pos"], fallback_pol, "default_joint_pos");
        for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
            decoder_params_.default_joint_pos_sdk[j] = def_pol[flashmimic::kJointToPolicy[j]];
        }
    }

    if (deploy_cfg["actions"] && deploy_cfg["actions"]["JointPositionAction"] &&
        deploy_cfg["actions"]["JointPositionAction"]["scale"]) {
        decoder_params_.action_scale_policy = yaml_to_array_strict(
            deploy_cfg["actions"]["JointPositionAction"]["scale"],
            flashmimic::kSonicActionScalePolicy,
            "actions.JointPositionAction.scale");
    }

    if (const YAML::Node dec = deploy_cfg["flashmimic_decoder"]) {
        if (dec["normalized_action_mode"]) {
            decoder_params_.reference_residual_mode =
                (dec["normalized_action_mode"].as<std::string>() == "reference_residual");
        }
        if (dec["normalized_action_gain"]) {
            decoder_params_.gain_g0 = dec["normalized_action_gain"].as<float>();
        }
        if (dec["normalized_action_gain_max"] && !dec["normalized_action_gain_max"].IsNull()) {
            decoder_params_.has_gain_max = true;
            decoder_params_.gain_max_g1 = dec["normalized_action_gain_max"].as<float>();
        } else {
            decoder_params_.has_gain_max = false;
        }
        if (dec["normalized_action_atanh_bound"] && !dec["normalized_action_atanh_bound"].IsNull()) {
            decoder_params_.has_atanh_bound = true;
            decoder_params_.atanh_bound = dec["normalized_action_atanh_bound"].as<float>();
        } else {
            decoder_params_.has_atanh_bound = false;
        }
        if (dec["normalized_action_gain_max_gate"] && !dec["normalized_action_gain_max_gate"].IsNull()) {
            decoder_params_.tracking_error_gate =
                (dec["normalized_action_gain_max_gate"].as<std::string>() == "tracking_error");
        }
        if (dec["reference_velocity_feedforward"]) {
            decoder_params_.vff_tau = dec["reference_velocity_feedforward"].as<float>();
        }
        if (dec["action_clip_value"]) {
            decoder_params_.action_clip_value = dec["action_clip_value"].as<float>();
        }
        if (const YAML::Node safe = dec["safety"]) {
            if (safe["enable_joint_limit_clamp"]) {
                decoder_params_.enable_joint_limit_clamp = safe["enable_joint_limit_clamp"].as<bool>();
            }
            if (safe["joint_limit_margin_rad"]) {
                decoder_params_.joint_limit_margin_rad = safe["joint_limit_margin_rad"].as<float>();
            }
            decoder_params_.joint_limit_low_sdk = yaml_to_array_strict(
                safe["joint_limit_low_sdk"],
                flashmimic::kJointLimitLowSdk,
                "flashmimic_decoder.safety.joint_limit_low_sdk");
            decoder_params_.joint_limit_high_sdk = yaml_to_array_strict(
                safe["joint_limit_high_sdk"],
                flashmimic::kJointLimitHighSdk,
                "flashmimic_decoder.safety.joint_limit_high_sdk");
            if (safe["enable_torque_guard"]) {
                decoder_params_.enable_torque_guard = safe["enable_torque_guard"].as<bool>();
            }
            if (safe["torque_guard_ratio"]) {
                decoder_params_.torque_guard_ratio = safe["torque_guard_ratio"].as<float>();
            }
            decoder_params_.torque_limit_model12_sdk = yaml_to_array_strict(
                safe["torque_limit_sonic_model12_sdk"],
                flashmimic::kTorqueLimitModel12Sdk,
                "flashmimic_decoder.safety.torque_limit_sonic_model12_sdk");
            decoder_params_.torque_limit_g1_hw_sdk = yaml_to_array_strict(
                safe["torque_limit_g1_hw_88nm_hip_pitch_sdk"],
                flashmimic::kTorqueLimitG1HwSdk,
                "flashmimic_decoder.safety.torque_limit_g1_hw_88nm_hip_pitch_sdk");
            if (safe["use_hw_88nm_hip_pitch_limit"]) {
                decoder_params_.use_hw_88nm_hip_pitch_limit = safe["use_hw_88nm_hip_pitch_limit"].as<bool>();
            }
            if (safe["joint_pos_fault_tolerance_rad"]) {
                decoder_params_.joint_pos_fault_tolerance_rad = safe["joint_pos_fault_tolerance_rad"].as<float>();
            }
            if (safe["max_consecutive_empty_intersection_steps"]) {
                const int max_consec = safe["max_consecutive_empty_intersection_steps"].as<int>();
                if (max_consec < 0) {
                    throw std::runtime_error(
                        "State_FlashMimic deploy.yaml 'max_consecutive_empty_intersection_steps' must be >= 0");
                }
                decoder_params_.max_consecutive_empty_intersection_steps = static_cast<uint32_t>(max_consec);
            }
            if (safe["bad_orientation_limit_rad"]) {
                decoder_params_.bad_orientation_limit_rad = safe["bad_orientation_limit_rad"].as<float>();
            }
        }
    }

    if (!std::isfinite(decoder_params_.joint_limit_margin_rad) || decoder_params_.joint_limit_margin_rad < 0.0f) {
        throw std::runtime_error("State_FlashMimic deploy.yaml 'joint_limit_margin_rad' must be finite and >= 0");
    }
    if (!std::isfinite(decoder_params_.joint_pos_fault_tolerance_rad) ||
        decoder_params_.joint_pos_fault_tolerance_rad < 0.0f) {
        throw std::runtime_error("State_FlashMimic deploy.yaml 'joint_pos_fault_tolerance_rad' must be finite and >= 0");
    }
    if (!std::isfinite(decoder_params_.torque_guard_ratio) || decoder_params_.torque_guard_ratio <= 0.0f) {
        throw std::runtime_error("State_FlashMimic deploy.yaml 'torque_guard_ratio' must be finite and > 0");
    }
    if (!std::isfinite(decoder_params_.bad_orientation_limit_rad) || decoder_params_.bad_orientation_limit_rad <= 0.0f) {
        throw std::runtime_error("State_FlashMimic deploy.yaml 'bad_orientation_limit_rad' must be finite and > 0");
    }
    for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
        const float lo = decoder_params_.joint_limit_low_sdk[j] +
                         (decoder_params_.enable_joint_limit_clamp ? decoder_params_.joint_limit_margin_rad : 0.0f);
        const float hi = decoder_params_.joint_limit_high_sdk[j] -
                         (decoder_params_.enable_joint_limit_clamp ? decoder_params_.joint_limit_margin_rad : 0.0f);
        if (lo > hi) {
            throw std::runtime_error(
                "State_FlashMimic deploy.yaml joint_limit_low_sdk > joint_limit_high_sdk (after margin) at joint " +
                std::to_string(j));
        }
        if (decoder_params_.torque_limit_model12_sdk[j] <= 0.0f ||
            decoder_params_.torque_limit_g1_hw_sdk[j] <= 0.0f) {
            throw std::runtime_error(
                "State_FlashMimic deploy.yaml torque limits must be strictly positive at joint " +
                std::to_string(j));
        }
    }
}

void State_FlashMimic::init_onnx_session(const std::filesystem::path& onnx_path)
{
    ort_opts_.SetIntraOpNumThreads(1);
    ort_opts_.SetInterOpNumThreads(1);
    ort_opts_.SetGraphOptimizationLevel(ORT_ENABLE_EXTENDED);

    ort_session_ = std::make_unique<Ort::Session>(ort_env_, onnx_path.c_str(), ort_opts_);
    if (ort_session_->GetInputCount() != 1 || ort_session_->GetOutputCount() < 1) {
        throw std::runtime_error("State_FlashMimic policy.onnx must have 1 input and >=1 output");
    }

    Ort::AllocatorWithDefaultOptions alloc;
    input_name_ = ort_session_->GetInputNameAllocated(0, alloc).get();
    output_name_ = ort_session_->GetOutputNameAllocated(0, alloc).get();

    const auto in_shape = ort_session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    const auto out_shape = ort_session_->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (in_shape.size() != 2 || in_shape[0] != 1 || in_shape[1] != static_cast<int64_t>(flashmimic::kActorObsDim)) {
        throw std::runtime_error("State_FlashMimic policy.onnx input shape must be static [1, 1749]");
    }
    if (out_shape.size() != 2 || out_shape[0] != 1 || out_shape[1] != static_cast<int64_t>(flashmimic::kNumJoints)) {
        throw std::runtime_error("State_FlashMimic policy.onnx output shape must be static [1, 29]");
    }
}

std::array<float, flashmimic::kNumJoints> State_FlashMimic::run_onnx_inference(
    const std::array<float, flashmimic::kActorObsDim>& obs,
    float& out_infer_ms)
{
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();

    static const std::array<int64_t, 2> kInShape = {1, static_cast<int64_t>(flashmimic::kActorObsDim)};
    auto mem_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
    std::array<float, flashmimic::kActorObsDim> obs_buf = obs;
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        mem_info, obs_buf.data(), obs_buf.size(), kInShape.data(), kInShape.size());

    const char* in_names[1] = {input_name_.c_str()};
    const char* out_names[1] = {output_name_.c_str()};
    auto outputs = ort_session_->Run(Ort::RunOptions{nullptr}, in_names, &input_tensor, 1, out_names, 1);

    const float* out_ptr = outputs[0].GetTensorData<float>();
    std::array<float, flashmimic::kNumJoints> action{};
    std::copy(out_ptr, out_ptr + flashmimic::kNumJoints, action.begin());

    const auto t1 = clock::now();
    out_infer_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
    return action;
}

void State_FlashMimic::enter()
{
    // Program exact canonical G1 training PD gains in SDK order (0..28).
    for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
        lowcmd->msg_.motor_cmd()[j].kp() = decoder_params_.kp_sdk[j];
        lowcmd->msg_.motor_cmd()[j].kd() = decoder_params_.kd_sdk[j];
        lowcmd->msg_.motor_cmd()[j].dq() = 0.0f;
        lowcmd->msg_.motor_cmd()[j].tau() = 0.0f;
    }

    motion_finished_.store(false, std::memory_order_release);
    fault_triggered_.store(false, std::memory_order_release);

    // Seed target_q_sdk_ synchronously from the actual startup posture (guarded) before
    // spawning policy_thread_ so run() never snaps toward default_joint_pos_sdk on tick 0.
    {
        std::array<float, flashmimic::kNumJoints> q_init{};
        std::array<float, flashmimic::kNumJoints> dq_init{};
        {
            std::lock_guard<std::mutex> lock(lowstate->mutex_);
            for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
                q_init[j] = lowstate->msg_.motor_state()[j].q();
                dq_init[j] = lowstate->msg_.motor_state()[j].dq();
            }
        }
        const auto init_safe = controller_->clamp_and_verify_target_sdk(q_init, q_init, dq_init);
        if (!init_safe.ok) {
            spdlog::error(
                "[State_FlashMimic:{}] Startup posture failed safety verification on joint {}; entering Passive.",
                state_name_, init_safe.fault_joint);
            fault_triggered_.store(true, std::memory_order_release);
            return;
        }
        std::lock_guard<std::mutex> lock(cmd_mtx_);
        target_q_sdk_ = init_safe.joint_pos_target_sdk;
    }

    const int64_t validated_dt_ns = flashmimic::validate_step_dt_ns(step_dt_);
    if (validated_dt_ns <= 0) {
        spdlog::error(
            "[State_FlashMimic:{}] Invalid step_dt={} violated 50 Hz timing contract; entering Passive.",
            state_name_, step_dt_);
        fault_triggered_.store(true, std::memory_order_release);
        return;
    }
    const auto steady_dt =
        std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::nanoseconds(validated_dt_ns));
    if (steady_dt <= std::chrono::steady_clock::duration::zero()) {
        spdlog::error(
            "[State_FlashMimic:{}] Resolved non-positive steady_clock tick duration; entering Passive.",
            state_name_);
        fault_triggered_.store(true, std::memory_order_release);
        return;
    }

    const double configured_steps_d =
        std::round(static_cast<double>(lead_in_duration_s_) / static_cast<double>(step_dt_));
    if (!std::isfinite(configured_steps_d) || configured_steps_d < 0.0 ||
        configured_steps_d > static_cast<double>(flashmimic::kMaxLeadInSteps)) {
        spdlog::error(
            "[State_FlashMimic:{}] Configured lead_in_duration_s={:.3f}s exceeds safe step bound; entering Passive.",
            state_name_, lead_in_duration_s_);
        fault_triggered_.store(true, std::memory_order_release);
        return;
    }
    const uint32_t configured_lead_in_steps = static_cast<uint32_t>(configured_steps_d);
    telemetry_.reserve(static_cast<size_t>(motion_pack_.num_frames()) + configured_lead_in_steps + 256);

    policy_thread_running_.store(true, std::memory_order_release);
    policy_thread_ = std::thread([this, configured_lead_in_steps, steady_dt]() {
        using clock = std::chrono::steady_clock;
        const auto dt = steady_dt;
        auto next_tick = clock::now() + dt;

        auto read_state = [&](std::array<float, 4>& quat_wxyz,
                              std::array<float, 3>& gyro_b,
                              std::array<float, flashmimic::kNumJoints>& q_sdk,
                              std::array<float, flashmimic::kNumJoints>& dq_sdk) {
            std::lock_guard<std::mutex> lock(lowstate->mutex_);
            const auto& imu = lowstate->msg_.imu_state();
            quat_wxyz = {
                imu.quaternion()[0], imu.quaternion()[1], imu.quaternion()[2], imu.quaternion()[3]};
            gyro_b = {imu.gyroscope()[0], imu.gyroscope()[1], imu.gyroscope()[2]};
            for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
                q_sdk[j] = lowstate->msg_.motor_state()[j].q();
                dq_sdk[j] = lowstate->msg_.motor_state()[j].dq();
            }
        };

        std::array<float, 4> quat_wxyz{};
        std::array<float, 3> gyro_b{};
        std::array<float, flashmimic::kNumJoints> q_sdk{};
        std::array<float, flashmimic::kNumJoints> dq_sdk{};
        read_state(quat_wxyz, gyro_b, q_sdk, dq_sdk);

        // Phase A: Cosine-eased lead-in from actual startup posture to motion frame 0.
        // Duration enforces exact cosine peak velocity <= 0.8 rad/s (min 50 frames) from q0_start,
        // and EVERY lead-in target passes through the unified final command safety checker.
        const auto frame0 = motion_pack_.frame(0);
        const std::array<float, flashmimic::kNumJoints> q0_start = q_sdk;
        std::array<float, flashmimic::kNumJoints> q0_ref_sdk{};
        for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
            q0_ref_sdk[j] = frame0.q_ref_policy[flashmimic::kJointToPolicy[j]];
        }
        const uint32_t required_lead_in_steps =
            flashmimic::compute_safe_lead_in_steps(q0_start, q0_ref_sdk, step_dt_);
        if (required_lead_in_steps == 0u) {
            spdlog::error(
                "[State_FlashMimic:{}] Non-finite startup pose or invalid timing prevented safe lead-in computation; entering Passive.",
                state_name_);
            fault_triggered_.store(true, std::memory_order_release);
            return;
        }
        const uint32_t lead_in_steps = std::max(configured_lead_in_steps, required_lead_in_steps);

        controller_->reset_safety_guard_state();
        for (uint32_t s = 0; s < lead_in_steps && policy_thread_running_.load(std::memory_order_acquire); ++s) {
            read_state(quat_wxyz, gyro_b, q_sdk, dq_sdk);
            const float u = static_cast<float>(s + 1) / static_cast<float>(lead_in_steps);
            const float alpha =
                0.5f * (1.0f - std::cos(static_cast<float>(flashmimic::kPiDouble) * u));
            std::array<float, flashmimic::kNumJoints> q_blend{};
            for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
                q_blend[j] = (1.0f - alpha) * q0_start[j] + alpha * q0_ref_sdk[j];
            }
            const auto safe = controller_->clamp_and_verify_target_sdk(q_blend, q_sdk, dq_sdk);
            if (!safe.ok) {
                spdlog::error(
                    "[State_FlashMimic:{}] Lead-in command safety fault on joint {} at step {}/{} (consec_empty={}); entering Passive.",
                    state_name_, safe.fault_joint, s, lead_in_steps, safe.consecutive_empty_intersection_steps);
                fault_triggered_.store(true, std::memory_order_release);
                break;
            }
            if (safe.empty_intersection_clamped) {
                spdlog::warn(
                    "[State_FlashMimic:{}] Transient empty-intersection clamped to safe pos boundary during lead-in step {} (joint_mask=0x{:x}, consec={}).",
                    state_name_, s, safe.empty_intersection_joint_mask, safe.consecutive_empty_intersection_steps);
            }
            {
                std::lock_guard<std::mutex> lock(cmd_mtx_);
                target_q_sdk_ = safe.joint_pos_target_sdk;
            }
            std::this_thread::sleep_until(next_tick);
            next_tick += dt;
        }
        if (fault_triggered_.load(std::memory_order_acquire) ||
            !policy_thread_running_.load(std::memory_order_acquire)) {
            return;
        }

        // Phase B: Reset controller (locks onboard IMU t=0 yaw alignment & backfills 10-frame history).
        read_state(quat_wxyz, gyro_b, q_sdk, dq_sdk);
        std::array<float, flashmimic::kActorObsDim> obs{};
        controller_->reset(quat_wxyz, gyro_b, q_sdk, dq_sdk, frame0, obs);

        // Phase C: 50 Hz closed-loop RL execution.
        for (uint32_t step_idx = 0;
             step_idx < motion_pack_.num_frames() && policy_thread_running_.load(std::memory_order_acquire);
             ++step_idx) {
            const auto ref_frame = motion_pack_.frame(step_idx);
            if (step_idx > 0) {
                read_state(quat_wxyz, gyro_b, q_sdk, dq_sdk);
                controller_->build_observation(quat_wxyz, gyro_b, q_sdk, dq_sdk, ref_frame, obs);
            }

            if (controller_->bad_orientation()) {
                spdlog::error("[State_FlashMimic:{}] Bad orientation detected at step {}; entering Passive.",
                              state_name_, step_idx);
                fault_triggered_.store(true, std::memory_order_release);
                break;
            }

            float infer_ms = 0.0f;
            const auto norm_action = run_onnx_inference(obs, infer_ms);
            const auto decoded = controller_->decode_action(norm_action, obs, q_sdk, dq_sdk);
            if (!decoded.finite_ok || decoded.safety_fault) {
                spdlog::error(
                    "[State_FlashMimic:{}] Command safety/finiteness fault (joint {}) at step {} (consec_empty={}); entering Passive.",
                    state_name_, decoded.fault_joint, step_idx, decoded.consecutive_empty_intersection_steps);
                fault_triggered_.store(true, std::memory_order_release);
                break;
            }
            if (decoded.empty_intersection_clamped) {
                spdlog::warn(
                    "[State_FlashMimic:{}] Transient empty-intersection clamped to safe pos boundary at step {} (joint_mask=0x{:x}, consec={}, total={}).",
                    state_name_, step_idx, decoded.empty_intersection_joint_mask,
                    decoded.consecutive_empty_intersection_steps,
                    controller_->empty_intersection_clamped_steps());
            }

            {
                std::lock_guard<std::mutex> lock(cmd_mtx_);
                target_q_sdk_ = decoded.joint_pos_target_sdk;
            }

            // Record 50 Hz telemetry in pre-allocated RAM buffer (zero disk I/O in RT thread).
            flashmimic::TelemetryRow row{};
            row.t = static_cast<double>(step_idx) * static_cast<double>(step_dt_);
            row.q = q_sdk;
            row.dq = dq_sdk;
            for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
                const int pol_id = flashmimic::kJointToPolicy[j];
                row.q_ref[j] = ref_frame.q_ref_policy[pol_id];
                row.dq_ref[j] = ref_frame.dq_ref_policy[pol_id];
            }
            row.tau_est = decoded.estimated_torque_sdk;
            row.imu_rpy = flashmimic::quat_to_rpy_xyz(quat_wxyz);
            row.imu_gyro = gyro_b;
            row.action = norm_action;
            row.infer_ms = infer_ms;
            row.empty_intersection_clamped = decoded.empty_intersection_clamped ? 1u : 0u;
            telemetry_.append(row);

            std::this_thread::sleep_until(next_tick);
            next_tick += dt;
        }

        if (!fault_triggered_.load(std::memory_order_acquire) &&
            policy_thread_running_.load(std::memory_order_acquire)) {
            motion_finished_.store(true, std::memory_order_release);
        }
    });
}

void State_FlashMimic::run()
{
    std::array<float, flashmimic::kNumJoints> q_cmd{};
    {
        std::lock_guard<std::mutex> lock(cmd_mtx_);
        q_cmd = target_q_sdk_;
    }
    for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
        lowcmd->msg_.motor_cmd()[j].q() = q_cmd[j];
    }
}

void State_FlashMimic::exit()
{
    policy_thread_running_.store(false, std::memory_order_release);
    if (policy_thread_.joinable()) {
        policy_thread_.join();
    }

    if (telemetry_.size() > 0) {
        std::error_code ec;
        std::filesystem::create_directories(log_output_dir_, ec);
        const auto log_path = log_output_dir_ / (state_name_ + "_" + make_timestamp_slug() + ".csv");
        if (telemetry_.flush_csv(log_path.string())) {
            spdlog::info(
                "[State_FlashMimic:{}] Saved {} telemetry frames to {} (empty_intersection_clamped_steps={}, max_consec_empty={})",
                state_name_, telemetry_.size(), log_path.string(),
                controller_ ? controller_->empty_intersection_clamped_steps() : 0u,
                controller_ ? controller_->max_consecutive_empty_intersection_steps_seen() : 0u);
        } else {
            spdlog::warn("[State_FlashMimic:{}] Failed to write telemetry CSV to {}",
                         state_name_, log_path.string());
        }
    }
}
