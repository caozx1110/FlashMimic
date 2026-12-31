// Drop-in unitree_rl_lab FSM state implementation for FlashMimic on Unitree G1 29-DoF.
// Place in: unitree_rl_lab/deploy/robots/g1_29dof/src/State_FlashMimic.cpp

#include "State_FlashMimic.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <tuple>

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

#include <spdlog/spdlog.h>
#include <yaml-cpp/yaml.h>

namespace
{

constexpr float kMode5CompareTolNm = 1e-3f;
constexpr float kUrdfLimitCompareTolRad = 1e-4f;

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

std::string to_lower_ascii(std::string s)
{
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

// Standalone FIPS-180-4 SHA-256 used ONLY when user explicitly sets expected_policy_onnx_sha256.
std::string sha256_file_hex(const std::filesystem::path& path)
{
    static constexpr uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    auto rotr = [](uint32_t x, uint32_t n) -> uint32_t { return (x >> n) | (x << (32u - n)); };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    auto compress = [&](const uint8_t block[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
                   (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
                   static_cast<uint32_t>(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = hh + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            hh = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        throw std::runtime_error("State_FlashMimic failed to open ONNX file for SHA-256 check: " + path.string());
    }
    uint8_t buf[64];
    size_t buf_len = 0;
    uint64_t total_bytes = 0;
    uint8_t chunk[8192];
    while (ifs.good()) {
        ifs.read(reinterpret_cast<char*>(chunk), sizeof(chunk));
        const std::streamsize got = ifs.gcount();
        if (got <= 0) break;
        total_bytes += static_cast<uint64_t>(got);
        size_t off = 0;
        const size_t n = static_cast<size_t>(got);
        while (off < n) {
            const size_t take = std::min(64 - buf_len, n - off);
            std::memcpy(buf + buf_len, chunk + off, take);
            buf_len += take;
            off += take;
            if (buf_len == 64) {
                compress(buf);
                buf_len = 0;
            }
        }
    }
    const uint64_t total_bits = total_bytes * 8ull;
    buf[buf_len++] = 0x80u;
    if (buf_len > 56) {
        std::memset(buf + buf_len, 0, 64 - buf_len);
        compress(buf);
        buf_len = 0;
    }
    std::memset(buf + buf_len, 0, 56 - buf_len);
    for (int i = 0; i < 8; ++i) {
        buf[56 + i] = static_cast<uint8_t>((total_bits >> (56 - 8 * i)) & 0xffu);
    }
    compress(buf);

    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (int i = 0; i < 8; ++i) {
        oss << std::setw(8) << h[i];
    }
    return oss.str();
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

bool set_current_thread_affinity(const std::vector<int>& cores)
{
#ifdef __linux__
    if (cores.empty()) {
        return true;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c : cores) {
        if (c >= 0 && c < CPU_SETSIZE) {
            CPU_SET(c, &set);
        }
    }
    return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
#else
    (void)cores;
    return true;
#endif
}

std::string format_cores(const std::vector<int>& cores)
{
    if (cores.empty()) {
        return "none";
    }
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < cores.size(); ++i) {
        if (i > 0) oss << ",";
        oss << cores[i];
    }
    oss << "]";
    return oss.str();
}

}  // namespace

State_FlashMimic::State_FlashMimic(int state_mode, std::string state_string)
    : FSMState(state_mode, state_string), state_name_(state_string)
{
    auto cfg = param::config["FSM"][state_string];
    if (!cfg || !cfg.IsMap()) {
        throw std::runtime_error(
            "State_FlashMimic missing FSM config mapping for state '" + state_string + "'");
    }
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
        lead_in_duration_s_ = 0.0f;
    }

    if (cfg["closed_loop_lead_in_s"]) {
        const float raw_cl = yaml_to_finite_float(cfg["closed_loop_lead_in_s"], "closed_loop_lead_in_s");
        if (raw_cl < 0.0f || static_cast<double>(raw_cl) > max_lead_in_s) {
            throw std::runtime_error(
                "State_FlashMimic 'closed_loop_lead_in_s' must be in [0, " +
                std::to_string(max_lead_in_s) + "]");
        }
        closed_loop_lead_in_s_ = raw_cl;
    } else {
        closed_loop_lead_in_s_ = (lead_in_duration_s_ > 0.0f) ? 0.0f : 0.5f;
    }

    if (cfg["settle_duration_s"]) {
        const float raw_settle = yaml_to_finite_float(cfg["settle_duration_s"], "settle_duration_s");
        if (raw_settle < 0.0f || static_cast<double>(raw_settle) > max_lead_in_s) {
            throw std::runtime_error(
                "State_FlashMimic 'settle_duration_s' must be in [0, " +
                std::to_string(max_lead_in_s) + "]");
        }
        settle_duration_s_ = raw_settle;
    } else {
        settle_duration_s_ = 1.5f;
    }

    if (cfg["ort_intra_op_threads"]) {
        ort_intra_op_threads_ = std::clamp(cfg["ort_intra_op_threads"].as<int>(), 1, 4);
    }
    if (cfg["ort_graph_opt_all"]) {
        ort_graph_opt_all_ = cfg["ort_graph_opt_all"].as<bool>();
    }
    if (cfg["cpu_affinity_cores"]) {
        cpu_affinity_cores_.clear();
        if (cfg["cpu_affinity_cores"].IsSequence()) {
            for (const auto& c : cfg["cpu_affinity_cores"]) {
                const int core_id = c.as<int>();
                if (core_id >= 0) {
                    cpu_affinity_cores_.push_back(core_id);
                }
            }
        }
    }

    if (cfg["kd_scale_parallel_roll"]) {
        kd_scale_parallel_roll_ = yaml_to_finite_float(cfg["kd_scale_parallel_roll"], "kd_scale_parallel_roll");
        if (kd_scale_parallel_roll_ <= 0.0f || kd_scale_parallel_roll_ > 3.0f) {
            throw std::runtime_error("State_FlashMimic 'kd_scale_parallel_roll' must be in (0, 3.0]");
        }
    }
    if (cfg["kd_scale_parallel_pitch"]) {
        kd_scale_parallel_pitch_ = yaml_to_finite_float(cfg["kd_scale_parallel_pitch"], "kd_scale_parallel_pitch");
        if (kd_scale_parallel_pitch_ <= 0.0f || kd_scale_parallel_pitch_ > 3.0f) {
            throw std::runtime_error("State_FlashMimic 'kd_scale_parallel_pitch' must be in (0, 3.0]");
        }
    }
    if (cfg["action_ema_alpha"]) {
        action_ema_alpha_ = yaml_to_finite_float(cfg["action_ema_alpha"], "action_ema_alpha");
        if (action_ema_alpha_ <= 0.0f || action_ema_alpha_ > 1.0f) {
            throw std::runtime_error("State_FlashMimic 'action_ema_alpha' must be in (0, 1.0]");
        }
    }

    // Build commanded motor kd array: adjust ONLY the 6 parallel 2-DoF joints
    // (L/R ankle pitch/roll and waist pitch/roll); leave hip/knee/arm/wrist untouched.
    cmd_kd_sdk_ = decoder_params_.kd_sdk;
    for (size_t j : flashmimic::kParallelRollJointsSdk) {
        cmd_kd_sdk_[j] = decoder_params_.kd_sdk[j] * kd_scale_parallel_roll_;
    }
    for (size_t j : flashmimic::kParallelPitchJointsSdk) {
        cmd_kd_sdk_[j] = decoder_params_.kd_sdk[j] * kd_scale_parallel_pitch_;
    }
    for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
        if (!std::isfinite(decoder_params_.kp_sdk[j]) || decoder_params_.kp_sdk[j] <= 0.0f ||
            !std::isfinite(cmd_kd_sdk_[j]) || cmd_kd_sdk_[j] < 0.0f) {
            throw std::runtime_error(
                "State_FlashMimic computed non-finite or invalid actuator gains (kp/scaled kd) at SDK joint " +
                std::to_string(j));
        }
    }

    // Use the commanded damping for both telemetry and the torque guard.
    decoder_params_.kd_sdk = cmd_kd_sdk_;

    if (cfg["log_output_dir"]) {
        log_output_dir_ = cfg["log_output_dir"].as<std::string>();
        if (!log_output_dir_.is_absolute()) {
            log_output_dir_ = param::proj_dir / log_output_dir_;
        }
    } else {
        log_output_dir_ = param::proj_dir / "logs" / "flashmimic";
    }

    const auto onnx_path = policy_dir / "exported" / "policy.onnx";
    if (!decoder_params_.expected_policy_onnx_sha256.empty()) {
        const std::string actual_sha = sha256_file_hex(onnx_path);
        const std::string expected_sha = to_lower_ascii(decoder_params_.expected_policy_onnx_sha256);
        if (actual_sha != expected_sha) {
            throw std::runtime_error(
                "State_FlashMimic policy.onnx SHA-256 mismatch: expected " + expected_sha +
                ", got " + actual_sha);
        }
    }

    init_onnx_session(onnx_path);
    controller_ = std::make_unique<flashmimic::FlashMimicControllerCore>(decoder_params_);
    target_q_sdk_ = decoder_params_.default_joint_pos_sdk;
    last_valid_q_sdk_ = decoder_params_.default_joint_pos_sdk;

    spdlog::info(
        "[State_FlashMimic:{}] Loaded {} ({} frames @ {:.1f} Hz, {:.2f}s) | "
        "lead_in={:.2f}s, cl_preroll={:.2f}s, settle={:.2f}s | "
        "ort={} t={} cores={} | kd_pr=(r:{:.2f}x[{:.3f}], p:{:.2f}x[{:.3f}]) | ema={:.2f}",
        state_name_, motion_bin.filename().string(),
        motion_pack_.num_frames(), motion_pack_.fps(), motion_pack_.duration_s(),
        lead_in_duration_s_, closed_loop_lead_in_s_, settle_duration_s_,
        ort_graph_opt_all_ ? "ALL" : "EXT", ort_intra_op_threads_, format_cores(cpu_affinity_cores_),
        kd_scale_parallel_roll_, cmd_kd_sdk_[13],
        kd_scale_parallel_pitch_, cmd_kd_sdk_[14],
        action_ema_alpha_);

    log_safety_banner("STARTUP");

    // Automatic transition back to Velocity / FixStand upon clean clip completion.
    const std::string finish_state =
        cfg["finish_state"] ? cfg["finish_state"].as<std::string>() : std::string("Velocity");
    if (FSMStringMap.right.find(finish_state) != FSMStringMap.right.end()) {
        this->registered_checks.emplace_back(
            [this]() -> bool { return motion_finished_.load(std::memory_order_acquire); },
            FSMStringMap.right.at(finish_state));
    }

    // Immediate Passive damped stop on bad orientation (when enabled), broken IMU, NaN, or safety fault.
    // Prepended to the FRONT of registered_checks so under official CtrlFSM's first-match rule,
    // a latched safety fault ALWAYS outranks user joystick transitions (Velocity/FixStand) and completion.
    this->registered_checks.insert(
        this->registered_checks.begin(),
        {
            [this]() -> bool { return fault_triggered_.load(std::memory_order_acquire); },
            FSMStringMap.right.at("Passive"),
        });
}

State_FlashMimic::~State_FlashMimic()
{
    policy_thread_running_.store(false, std::memory_order_release);
    if (policy_thread_.joinable()) {
        policy_thread_.join();
    }
}

void State_FlashMimic::load_decoder_params_from_yaml(const YAML::Node& deploy_cfg)
{
    if (!deploy_cfg || deploy_cfg.IsNull() || !deploy_cfg.IsMap()) {
        throw std::runtime_error("State_FlashMimic deploy.yaml must be a non-empty YAML mapping");
    }

    step_dt_ = deploy_cfg["step_dt"]
                   ? yaml_to_finite_float(deploy_cfg["step_dt"], "step_dt")
                   : flashmimic::kExpectedControlDtS;
    step_dt_ns_ = flashmimic::validate_step_dt_ns(step_dt_);
    if (step_dt_ns_ <= 0) {
        throw std::runtime_error(
            "State_FlashMimic deploy.yaml 'step_dt' must be finite and within the 50 Hz control "
            "contract (0.02 +/- 1e-4 s)");
    }

    if (const YAML::Node jmap = deploy_cfg["joint_ids_map"]; jmap && !jmap.IsNull()) {
        if (!jmap.IsSequence() || jmap.size() != flashmimic::kNumJoints) {
            throw std::runtime_error(
                "State_FlashMimic deploy.yaml 'joint_ids_map' must be a sequence of length 29");
        }
        for (size_t i = 0; i < flashmimic::kNumJoints; ++i) {
            const int idx = jmap[i].as<int>();
            if (idx < 0 || idx >= static_cast<int>(flashmimic::kNumJoints)) {
                throw std::runtime_error(
                    "State_FlashMimic deploy.yaml 'joint_ids_map' entry out of range 0..28 at index " +
                    std::to_string(i));
            }
        }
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

    if (const YAML::Node actions = deploy_cfg["actions"]; actions && !actions.IsNull()) {
        if (!actions.IsMap()) {
            throw std::runtime_error("State_FlashMimic deploy.yaml 'actions' must be a mapping");
        }
        if (const YAML::Node jpa = actions["JointPositionAction"]; jpa && !jpa.IsNull()) {
            if (!jpa.IsMap()) {
                throw std::runtime_error(
                    "State_FlashMimic deploy.yaml 'actions.JointPositionAction' must be a mapping");
            }
            if (jpa["scale"] && !jpa["scale"].IsNull()) {
                decoder_params_.action_scale_policy = yaml_to_array_strict(
                    jpa["scale"],
                    flashmimic::kSonicActionScalePolicy,
                    "actions.JointPositionAction.scale");
                for (size_t i = 0; i < flashmimic::kNumJoints; ++i) {
                    if (decoder_params_.action_scale_policy[i] <= 0.0f) {
                        throw std::runtime_error(
                            "State_FlashMimic deploy.yaml 'actions.JointPositionAction.scale' must be > 0 at index " +
                            std::to_string(i));
                    }
                }
            }
            if (jpa["offset"] && !jpa["offset"].IsNull()) {
                std::array<float, flashmimic::kNumJoints> fallback_pol{};
                for (size_t i = 0; i < flashmimic::kNumJoints; ++i) {
                    fallback_pol[i] = flashmimic::kDefaultJointPosSdk[flashmimic::kJointIdsMap[i]];
                }
                (void)yaml_to_array_strict(
                    jpa["offset"], fallback_pol, "actions.JointPositionAction.offset");
            }
        }
    }

    if (deploy_cfg["observations"] && deploy_cfg["observations"]["flashmimic_supermimic_goal"] &&
        deploy_cfg["observations"]["flashmimic_supermimic_goal"]["params"] &&
        deploy_cfg["observations"]["flashmimic_supermimic_goal"]["params"]["future_frame_offsets"]) {
        const YAML::Node offsets_node =
            deploy_cfg["observations"]["flashmimic_supermimic_goal"]["params"]["future_frame_offsets"];
        if (!offsets_node.IsSequence() || offsets_node.size() != decoder_params_.future_frame_offsets.size()) {
            throw std::runtime_error(
                "State_FlashMimic deploy.yaml 'future_frame_offsets' must be a sequence of 10 integers");
        }
        for (size_t i = 0; i < decoder_params_.future_frame_offsets.size(); ++i) {
            const int v = offsets_node[i].as<int>();
            if (v < 1 || (i > 0 && v <= decoder_params_.future_frame_offsets[i - 1])) {
                throw std::runtime_error(
                    "State_FlashMimic deploy.yaml 'future_frame_offsets' must be strictly increasing >= 1");
            }
            decoder_params_.future_frame_offsets[i] = v;
        }
    }

    safety_section_missing_ = true;
    if (const YAML::Node dec = deploy_cfg["flashmimic_decoder"]; dec && !dec.IsNull()) {
        if (!dec.IsMap()) {
            throw std::runtime_error("State_FlashMimic deploy.yaml 'flashmimic_decoder' must be a mapping");
        }
        if (dec["normalized_action_mode"] && !dec["normalized_action_mode"].IsNull()) {
            const std::string mode_str = dec["normalized_action_mode"].as<std::string>();
            if (mode_str == "reference_residual") {
                decoder_params_.reference_residual_mode = true;
            } else if (mode_str == "direct") {
                decoder_params_.reference_residual_mode = false;
            } else {
                throw std::runtime_error(
                    "State_FlashMimic deploy.yaml unsupported 'normalized_action_mode': '" + mode_str +
                    "' (expected 'reference_residual' or 'direct')");
            }
        }
        if (dec["normalized_action_gain"]) {
            decoder_params_.gain_g0 = yaml_to_finite_float(dec["normalized_action_gain"], "normalized_action_gain");
        }
        if (dec["normalized_action_gain_max"] && !dec["normalized_action_gain_max"].IsNull()) {
            decoder_params_.has_gain_max = true;
            decoder_params_.gain_max_g1 =
                yaml_to_finite_float(dec["normalized_action_gain_max"], "normalized_action_gain_max");
        } else {
            decoder_params_.has_gain_max = false;
        }
        if (dec["normalized_action_atanh_bound"] && !dec["normalized_action_atanh_bound"].IsNull()) {
            decoder_params_.has_atanh_bound = true;
            decoder_params_.atanh_bound =
                yaml_to_finite_float(dec["normalized_action_atanh_bound"], "normalized_action_atanh_bound");
        } else {
            decoder_params_.has_atanh_bound = false;
        }
        if (dec["normalized_action_gain_max_gate"] && !dec["normalized_action_gain_max_gate"].IsNull()) {
            decoder_params_.tracking_error_gate =
                (dec["normalized_action_gain_max_gate"].as<std::string>() == "tracking_error");
        }
        if (dec["reference_velocity_feedforward"]) {
            decoder_params_.vff_tau =
                yaml_to_finite_float(dec["reference_velocity_feedforward"], "reference_velocity_feedforward");
        }
        if (dec["action_clip_value"]) {
            decoder_params_.action_clip_value =
                yaml_to_finite_float(dec["action_clip_value"], "action_clip_value");
        }
        if (dec["expected_policy_onnx_sha256"] && !dec["expected_policy_onnx_sha256"].IsNull()) {
            decoder_params_.expected_policy_onnx_sha256 = dec["expected_policy_onnx_sha256"].as<std::string>();
        }
        if (const YAML::Node safe = dec["safety"]; safe && !safe.IsNull()) {
            if (!safe.IsMap()) {
                throw std::runtime_error(
                    "State_FlashMimic deploy.yaml 'flashmimic_decoder.safety' must be a mapping or null");
            }
            safety_section_missing_ = false;
            if (safe["enable_joint_limit_clamp"]) {
                decoder_params_.enable_joint_limit_clamp = safe["enable_joint_limit_clamp"].as<bool>();
            }
            if (safe["joint_limit_margin_rad"]) {
                decoder_params_.joint_limit_margin_rad =
                    yaml_to_finite_float(safe["joint_limit_margin_rad"], "joint_limit_margin_rad");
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
                decoder_params_.torque_guard_ratio =
                    yaml_to_finite_float(safe["torque_guard_ratio"], "torque_guard_ratio");
            }
            if (safe["hardware_torque_revision"] && !safe["hardware_torque_revision"].IsNull()) {
                decoder_params_.hardware_torque_revision = safe["hardware_torque_revision"].as<std::string>();
            }
            if (safe["use_sim_mode12_torque_profile"]) {
                decoder_params_.use_sim_mode12_torque_profile = safe["use_sim_mode12_torque_profile"].as<bool>();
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
                decoder_params_.joint_pos_fault_tolerance_rad =
                    yaml_to_finite_float(safe["joint_pos_fault_tolerance_rad"], "joint_pos_fault_tolerance_rad");
            }
            if (safe["max_consecutive_empty_intersection_steps"] &&
                !safe["max_consecutive_empty_intersection_steps"].IsNull()) {
                const int max_consec = safe["max_consecutive_empty_intersection_steps"].as<int>();
                if (max_consec < 0) {
                    throw std::runtime_error(
                        "State_FlashMimic deploy.yaml 'max_consecutive_empty_intersection_steps' must be >= 0");
                }
                decoder_params_.max_consecutive_empty_intersection_steps = static_cast<uint32_t>(max_consec);
            }
            if (safe["bad_orientation_limit_rad"].IsDefined()) {
                if (safe["bad_orientation_limit_rad"].IsNull()) {
                    // Explicit null disables tilt termination (e.g. backflips / ground get-up).
                    decoder_params_.bad_orientation_limit_rad = 0.0f;
                } else {
                    const float raw_ori =
                        yaml_to_finite_float(safe["bad_orientation_limit_rad"], "bad_orientation_limit_rad");
                    decoder_params_.bad_orientation_limit_rad = (raw_ori <= 0.0f) ? 0.0f : raw_ori;
                }
            }
        }
    }

    // Essential basic sanity checks only (no bureaucratic schema/mode rejections).
    if (!std::isfinite(decoder_params_.gain_g0) || decoder_params_.gain_g0 <= 0.0f) {
        throw std::runtime_error("State_FlashMimic deploy.yaml 'normalized_action_gain' must be finite and > 0");
    }
    if (decoder_params_.has_gain_max &&
        (!std::isfinite(decoder_params_.gain_max_g1) || decoder_params_.gain_max_g1 <= 0.0f)) {
        throw std::runtime_error("State_FlashMimic deploy.yaml 'normalized_action_gain_max' must be finite and > 0");
    }
    if (decoder_params_.has_atanh_bound &&
        (!std::isfinite(decoder_params_.atanh_bound) ||
         decoder_params_.atanh_bound <= 0.0f ||
         decoder_params_.atanh_bound > decoder_params_.action_clip_value)) {
        throw std::runtime_error(
            "State_FlashMimic deploy.yaml 'normalized_action_atanh_bound' must be finite and in (0, action_clip_value]");
    }
    if (!std::isfinite(decoder_params_.vff_tau) || decoder_params_.vff_tau < 0.0f) {
        throw std::runtime_error("State_FlashMimic deploy.yaml 'reference_velocity_feedforward' must be finite and >= 0");
    }
    if (!std::isfinite(decoder_params_.action_clip_value) || decoder_params_.action_clip_value <= 0.0f) {
        throw std::runtime_error("State_FlashMimic deploy.yaml 'action_clip_value' must be finite and > 0");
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
    if (!std::isfinite(decoder_params_.bad_orientation_limit_rad)) {
        throw std::runtime_error("State_FlashMimic deploy.yaml 'bad_orientation_limit_rad' must be finite (or <= 0 / null to disable)");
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

void State_FlashMimic::log_safety_banner(const char* phase) const
{
    const char* border = "========================================================================";
    spdlog::info("{}", border);
    spdlog::info("  FlashMimic Safety Summary [{} | {}]", state_name_, phase);
    spdlog::info("{}", border);

    if (safety_section_missing_) {
        spdlog::warn(
            "  [WARNING] flashmimic_decoder.safety omitted in deploy.yaml. "
            "Using defaults (clamp=OFF, torque_guard=OFF, bad_orientation=1.00 rad).");
    }

    // 1. Orientation Guard (prominently remind users about flips / ground get-up in BOTH states)
    if (decoder_params_.bad_orientation_limit_rad <= 0.0f) {
        spdlog::warn(
            "  Orientation Guard : [WARNING] ORIENTATION GUARD DISABLED "
            "(bad_orientation_limit_rad <= 0) -- USE ONLY FOR FLIPS / GROUND GET-UP "
            "WITH OVERHEAD HOIST! (Broken/NaN IMU check remains active)");
    } else {
        const float deg = decoder_params_.bad_orientation_limit_rad *
                          (180.0f / static_cast<float>(flashmimic::kPiDouble));
        spdlog::info(
            "  Orientation Guard : ENABLED (limit={:.2f} rad / {:.1f} deg)",
            decoder_params_.bad_orientation_limit_rad, deg);
        if (decoder_params_.bad_orientation_limit_rad > flashmimic::kRelaxedOrientationWarnRad) {
            spdlog::warn(
                "  [WARNING] Orientation limit ({:.2f} rad / {:.1f} deg) is relaxed beyond 90 deg "
                "for dynamic/inverted motions -- use overhead hoist!",
                decoder_params_.bad_orientation_limit_rad, deg);
        }
        spdlog::warn(
            "  *** ORIENTATION TIP: For backflips, prone/supine, or ground get-up motions, "
            "disable orientation protection by setting 'bad_orientation_limit_rad: 0' "
            "(or null) in deploy.yaml (with overhead hoist)! ***");
    }

    // 2. Torque Guard & Mode 5 Advisory Check (WARN ONLY, NEVER BLOCK)
    const auto& active_tau = decoder_params_.active_torque_limit_sdk();
    const bool using_mode12_table =
        decoder_params_.use_sim_mode12_torque_profile || !decoder_params_.use_hw_88nm_hip_pitch_limit;
    if (!decoder_params_.enable_torque_guard) {
        spdlog::warn(
            "  Torque Guard      : [WARNING] TORQUE GUARD DISABLED -- "
            "RELYING ON MOTOR HARDWARE LIMITS");
    } else {
        spdlog::info(
            "  Torque Guard      : ENABLED (ratio={:.2f}, table={})",
            decoder_params_.torque_guard_ratio,
            using_mode12_table ? "model12/139Nm-hip" : "g1_hw_default");
        if (decoder_params_.torque_guard_ratio > 1.0f) {
            spdlog::warn(
                "  [WARNING] torque_guard_ratio={:.2f} exceeds 1.00 (>100% of active torque table)!",
                decoder_params_.torque_guard_ratio);
        }
    }

    std::vector<std::string> over_mode5;
    for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
        const float mode5_nm = flashmimic::kTorqueLimitG1HwSdk[j];
        const float eff_nm = decoder_params_.enable_torque_guard
                                 ? (active_tau[j] * decoder_params_.torque_guard_ratio)
                                 : active_tau[j];
        if (active_tau[j] > mode5_nm + kMode5CompareTolNm ||
            eff_nm > mode5_nm + kMode5CompareTolNm) {
            std::ostringstream oss;
            oss << flashmimic::kJointNamesSdk[j] << "[" << j << "]="
                << std::fixed << std::setprecision(1) << active_tau[j]
                << "Nm (Mode5=" << mode5_nm << "Nm)";
            over_mode5.push_back(oss.str());
        }
    }
    if (!over_mode5.empty()) {
        std::ostringstream list_oss;
        for (size_t i = 0; i < over_mode5.size(); ++i) {
            if (i > 0) list_oss << ", ";
            list_oss << over_mode5[i];
        }
        spdlog::warn(
            "  [WARNING] Active torque limits exceed Unitree G1 Rev 1.0 Mode 5 defaults "
            "on {} joint(s): {} -- verify your robot's actual actuator mode before arming!",
            over_mode5.size(), list_oss.str());
    }

    // 3. Joint Limit Clamp & Rev 1.0 URDF Advisory Check (WARN ONLY, NEVER BLOCK)
    if (!decoder_params_.enable_joint_limit_clamp) {
        spdlog::warn("  Joint Limit Clamp : [WARNING] JOINT LIMIT CLAMP DISABLED");
    } else {
        spdlog::info(
            "  Joint Limit Clamp : ENABLED (margin={:.3f} rad, fault_tol={:.2f} rad)",
            decoder_params_.joint_limit_margin_rad,
            decoder_params_.joint_pos_fault_tolerance_rad);
    }

    std::vector<std::string> widened_joints;
    for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
        const bool lo_wide =
            decoder_params_.joint_limit_low_sdk[j] < flashmimic::kJointLimitLowSdk[j] - kUrdfLimitCompareTolRad;
        const bool hi_wide =
            decoder_params_.joint_limit_high_sdk[j] > flashmimic::kJointLimitHighSdk[j] + kUrdfLimitCompareTolRad;
        if (lo_wide || hi_wide) {
            std::ostringstream oss;
            oss << flashmimic::kJointNamesSdk[j] << "[" << j << "]("
                << std::fixed << std::setprecision(3)
                << decoder_params_.joint_limit_low_sdk[j] << ","
                << decoder_params_.joint_limit_high_sdk[j] << ")";
            widened_joints.push_back(oss.str());
        }
    }
    if (!widened_joints.empty()) {
        std::ostringstream list_oss;
        for (size_t i = 0; i < widened_joints.size(); ++i) {
            if (i > 0) list_oss << ", ";
            list_oss << widened_joints[i];
        }
        spdlog::warn(
            "  [WARNING] Configured joint limits exceed Rev 1.0 URDF defaults on {} joint(s): {} "
            "-- verify mechanical stops before running!",
            widened_joints.size(), list_oss.str());
    }

    // 4. Active Control Knobs
    spdlog::info(
        "  Control Knobs     : vff={:.4f}, parallel_roll_kd_scale={:.2f}, "
        "parallel_pitch_kd_scale={:.2f}, action_ema_alpha={:.2f}",
        decoder_params_.vff_tau,
        kd_scale_parallel_roll_,
        kd_scale_parallel_pitch_,
        action_ema_alpha_);
    spdlog::info("{}", border);
}

void State_FlashMimic::write_passive_safe_lowcmd(
    const std::array<float, flashmimic::kNumJoints>* preferred_q_sdk)
{
    if (!lowcmd) {
        return;
    }
    std::array<float, flashmimic::kNumJoints> fallback_q{};
    {
        std::lock_guard<std::mutex> lock(cmd_mtx_);
        fallback_q = last_valid_q_sdk_;
    }
    for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
        float safe_q = 0.0f;
        if (preferred_q_sdk && std::isfinite((*preferred_q_sdk)[j])) {
            safe_q = (*preferred_q_sdk)[j];
        } else if (std::isfinite(fallback_q[j])) {
            safe_q = fallback_q[j];
        } else if (std::isfinite(decoder_params_.default_joint_pos_sdk[j])) {
            safe_q = decoder_params_.default_joint_pos_sdk[j];
        }
        lowcmd->msg_.motor_cmd()[j].q() = safe_q;
        lowcmd->msg_.motor_cmd()[j].kp() = 0.0f;
        lowcmd->msg_.motor_cmd()[j].kd() = kPassiveSafeKd;
        lowcmd->msg_.motor_cmd()[j].dq() = 0.0f;
        lowcmd->msg_.motor_cmd()[j].tau() = 0.0f;
    }
}

void State_FlashMimic::init_onnx_session(const std::filesystem::path& onnx_path)
{
    struct CachedSession {
        std::shared_ptr<Ort::Session> session;
        std::string input_name;
        std::string output_name;
    };
    using Key = std::tuple<std::filesystem::path, int, bool, std::vector<int>>;
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "flashmimic_policy");
    static std::mutex cache_mutex;
    static std::map<Key, CachedSession> cache;
    const Key key{std::filesystem::canonical(onnx_path), ort_intra_op_threads_,
                  ort_graph_opt_all_, cpu_affinity_cores_};
    // Serialize construction through warmup so concurrent states create only one worker pool.
    std::lock_guard<std::mutex> lock(cache_mutex);
    if (const auto it = cache.find(key); it != cache.end()) {
        ort_session_ = it->second.session;
        input_name_ = it->second.input_name;
        output_name_ = it->second.output_name;
        return;
    }

    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(ort_intra_op_threads_);
    opts.SetInterOpNumThreads(1);
    opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    opts.SetGraphOptimizationLevel(
        ort_graph_opt_all_ ? GraphOptimizationLevel::ORT_ENABLE_ALL
                           : GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
    opts.AddConfigEntry("session.intra_op.allow_spinning", "1");

    // Temporarily pin the calling thread during Session creation so ORT intra-op workers
    // inherit the requested dedicated CPU cores, then restore the caller's original affinity.
#ifdef __linux__
    cpu_set_t orig_set;
    const bool saved_orig =
        !cpu_affinity_cores_.empty() &&
        (pthread_getaffinity_np(pthread_self(), sizeof(orig_set), &orig_set) == 0);
    if (saved_orig) {
        (void)set_current_thread_affinity(cpu_affinity_cores_);
    }
#endif
    try {
        ort_session_ = std::make_shared<Ort::Session>(env, onnx_path.c_str(), opts);
    } catch (...) {
#ifdef __linux__
        if (saved_orig) {
            pthread_setaffinity_np(pthread_self(), sizeof(orig_set), &orig_set);
        }
#endif
        throw;
    }
#ifdef __linux__
    if (saved_orig) {
        pthread_setaffinity_np(pthread_self(), sizeof(orig_set), &orig_set);
    }
#endif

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

    // Warm up ONNX Runtime in constructor to eliminate first-step JIT latency spike on robot.
    std::array<float, flashmimic::kActorObsDim> dummy_obs{};
    float warmup_ms = 0.0f;
    for (int w = 0; w < 3; ++w) {
        (void)run_onnx_inference(dummy_obs, warmup_ms);
    }
    cache.emplace(key, CachedSession{ort_session_, input_name_, output_name_});
}

std::array<float, flashmimic::kNumJoints> State_FlashMimic::run_onnx_inference(
    const std::array<float, flashmimic::kActorObsDim>& obs,
    float& out_infer_ms)
{
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();

    static const std::array<int64_t, 2> kInShape = {1, static_cast<int64_t>(flashmimic::kActorObsDim)};
    static const std::array<int64_t, 2> kOutShape = {1, static_cast<int64_t>(flashmimic::kNumJoints)};
    std::array<float, flashmimic::kActorObsDim> obs_buf = obs;
    std::array<float, flashmimic::kNumJoints> action{};

    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        ort_mem_info_, obs_buf.data(), obs_buf.size(), kInShape.data(), kInShape.size());
    Ort::Value output_tensor = Ort::Value::CreateTensor<float>(
        ort_mem_info_, action.data(), action.size(), kOutShape.data(), kOutShape.size());

    const char* in_names[1] = {input_name_.c_str()};
    const char* out_names[1] = {output_name_.c_str()};
    ort_session_->Run(ort_run_opts_, in_names, &input_tensor, 1, out_names, &output_tensor, 1);

    const auto t1 = clock::now();
    out_infer_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
    return action;
}

// FSMState holds the lowcmd lock across enter() and run(), including Passive fault writes.
// The policy thread only updates target_q_sdk_ under cmd_mtx_.
void State_FlashMimic::enter()
{
    motion_finished_.store(false, std::memory_order_release);
    fault_triggered_.store(false, std::memory_order_release);
    startup_target_ready_.store(false, std::memory_order_release);

    log_safety_banner("ENTER");

    // Synchronously read and validate BOTH IMU (quat/gyro + tilt when enabled) AND startup motor
    // posture BEFORE enabling active PD gains. Any failure writes a Passive zero-gain frame.
    std::array<float, 4> quat_init{};
    std::array<float, 3> gyro_init{};
    std::array<float, flashmimic::kNumJoints> q_init{};
    std::array<float, flashmimic::kNumJoints> dq_init{};
    {
        std::lock_guard<std::mutex> lock(lowstate->mutex_);
        const auto& imu = lowstate->msg_.imu_state();
        quat_init = {
            imu.quaternion()[0], imu.quaternion()[1], imu.quaternion()[2], imu.quaternion()[3]};
        gyro_init = {imu.gyroscope()[0], imu.gyroscope()[1], imu.gyroscope()[2]};
        for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
            q_init[j] = lowstate->msg_.motor_state()[j].q();
            dq_init[j] = lowstate->msg_.motor_state()[j].dq();
        }
    }

    const auto imu_init = controller_->check_imu_orientation(quat_init, gyro_init);
    if (!imu_init.ok) {
        if (imu_init.orientation_fault) {
            const float tilt_deg = imu_init.tilt_rad * (180.0f / static_cast<float>(flashmimic::kPiDouble));
            const float lim_deg = decoder_params_.bad_orientation_limit_rad *
                                  (180.0f / static_cast<float>(flashmimic::kPiDouble));
            spdlog::error(
                "[State_FlashMimic:{}] Pre-arm bad orientation fault ({:.1f} deg > limit {:.1f} deg); "
                "entering Passive. TIP: To run backflips, prone/supine, or ground get-up motions, "
                "disable orientation protection by setting 'bad_orientation_limit_rad: 0' (or null) in deploy.yaml.",
                state_name_, tilt_deg, lim_deg);
        } else {
            spdlog::error(
                "[State_FlashMimic:{}] Pre-arm IMU sensor fault ({}); entering Passive.",
                state_name_, imu_init.reason);
        }
        fault_triggered_.store(true, std::memory_order_release);
        write_passive_safe_lowcmd(&q_init);
        return;
    }

    const auto init_safe = controller_->clamp_and_verify_target_sdk(q_init, q_init, dq_init);
    if (!init_safe.ok) {
        spdlog::error(
            "[State_FlashMimic:{}] Startup posture failed safety verification on joint {}; entering Passive.",
            state_name_, init_safe.fault_joint);
        fault_triggered_.store(true, std::memory_order_release);
        write_passive_safe_lowcmd(&q_init);
        return;
    }

    const int64_t validated_dt_ns = flashmimic::validate_step_dt_ns(step_dt_);
    if (validated_dt_ns <= 0) {
        spdlog::error(
            "[State_FlashMimic:{}] Invalid step_dt={} violated 50 Hz timing contract; entering Passive.",
            state_name_, step_dt_);
        fault_triggered_.store(true, std::memory_order_release);
        write_passive_safe_lowcmd(&init_safe.joint_pos_target_sdk);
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
        write_passive_safe_lowcmd(&init_safe.joint_pos_target_sdk);
        return;
    }

    const uint32_t configured_lead_in_steps =
        flashmimic::duration_to_policy_ticks(lead_in_duration_s_, validated_dt_ns);
    const uint32_t cl_preroll_steps =
        flashmimic::duration_to_policy_ticks(closed_loop_lead_in_s_, validated_dt_ns);
    const uint32_t settle_steps =
        flashmimic::duration_to_policy_ticks(settle_duration_s_, validated_dt_ns);
    if (configured_lead_in_steps > flashmimic::kMaxLeadInSteps ||
        cl_preroll_steps > flashmimic::kMaxLeadInSteps ||
        settle_steps > flashmimic::kMaxLeadInSteps) {
        spdlog::error(
            "[State_FlashMimic:{}] Configured phase duration exceeds safe step bound; entering Passive.",
            state_name_);
        fault_triggered_.store(true, std::memory_order_release);
        write_passive_safe_lowcmd(&init_safe.joint_pos_target_sdk);
        return;
    }

    for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
        if (!std::isfinite(init_safe.joint_pos_target_sdk[j]) ||
            !std::isfinite(decoder_params_.kp_sdk[j]) || decoder_params_.kp_sdk[j] <= 0.0f ||
            !std::isfinite(cmd_kd_sdk_[j]) || cmd_kd_sdk_[j] < 0.0f) {
            spdlog::error(
                "[State_FlashMimic:{}] Non-finite or invalid active command field at enter() joint {}; entering Passive.",
                state_name_, j);
            fault_triggered_.store(true, std::memory_order_release);
            write_passive_safe_lowcmd(&init_safe.joint_pos_target_sdk);
            return;
        }
    }

    {
        std::lock_guard<std::mutex> lock(cmd_mtx_);
        target_q_sdk_ = init_safe.joint_pos_target_sdk;
        last_valid_q_sdk_ = init_safe.joint_pos_target_sdk;
    }
    startup_target_ready_.store(true, std::memory_order_release);

    // Program PD gains in SDK order (0..28), applying parallel 2-DoF kd compensation if configured.
    for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
        lowcmd->msg_.motor_cmd()[j].q() = init_safe.joint_pos_target_sdk[j];
        lowcmd->msg_.motor_cmd()[j].kp() = decoder_params_.kp_sdk[j];
        lowcmd->msg_.motor_cmd()[j].kd() = cmd_kd_sdk_[j];
        lowcmd->msg_.motor_cmd()[j].dq() = 0.0f;
        lowcmd->msg_.motor_cmd()[j].tau() = 0.0f;
    }

    telemetry_.reserve(
        static_cast<size_t>(motion_pack_.num_frames()) + static_cast<size_t>(settle_steps) + 64);

    policy_thread_running_.store(true, std::memory_order_release);
    policy_thread_ = std::thread(
        [this, configured_lead_in_steps, cl_preroll_steps, settle_steps, steady_dt]() {
            if (!cpu_affinity_cores_.empty()) {
                (void)set_current_thread_affinity(cpu_affinity_cores_);
            }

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

            auto check_imu_or_fault = [&](const std::array<float, 4>& quat_wxyz,
                                          const std::array<float, 3>& gyro_b,
                                          const char* phase_label,
                                          uint32_t step_num) -> bool {
                const auto imu_chk = controller_->check_imu_orientation(quat_wxyz, gyro_b);
                if (imu_chk.ok) {
                    return true;
                }
                if (imu_chk.orientation_fault) {
                    const float tilt_deg =
                        imu_chk.tilt_rad * (180.0f / static_cast<float>(flashmimic::kPiDouble));
                    const float lim_deg =
                        decoder_params_.bad_orientation_limit_rad *
                        (180.0f / static_cast<float>(flashmimic::kPiDouble));
                    spdlog::error(
                        "[State_FlashMimic:{}] Bad orientation fault during {} step {} "
                        "({:.1f} deg > limit {:.1f} deg); entering Passive. "
                        "TIP: To run backflips, prone/supine, or ground get-up motions, disable "
                        "orientation protection by setting 'bad_orientation_limit_rad: 0' (or null) in deploy.yaml.",
                        state_name_, phase_label, step_num, tilt_deg, lim_deg);
                } else {
                    spdlog::error(
                        "[State_FlashMimic:{}] IMU sensor fault during {} step {} ({}); entering Passive.",
                        state_name_, phase_label, step_num, imu_chk.reason);
                }
                fault_triggered_.store(true, std::memory_order_release);
                return false;
            };

            // Optional pre-decode action EMA (shared across pre-roll -> clip -> settle).
            bool ema_initialized = false;
            std::array<float, flashmimic::kNumJoints> ema_action{};
            auto filter_action = [&](const std::array<float, flashmimic::kNumJoints>& raw_act)
                -> std::array<float, flashmimic::kNumJoints> {
                if (action_ema_alpha_ >= 1.0f) {
                    return raw_act;
                }
                if (!ema_initialized) {
                    ema_action = raw_act;
                    ema_initialized = true;
                } else {
                    const float one_minus_a = 1.0f - action_ema_alpha_;
                    for (size_t i = 0; i < flashmimic::kNumJoints; ++i) {
                        ema_action[i] = action_ema_alpha_ * raw_act[i] + one_minus_a * ema_action[i];
                    }
                }
                return ema_action;
            };

            std::array<float, 4> quat_wxyz{};
            std::array<float, 3> gyro_b{};
            std::array<float, flashmimic::kNumJoints> q_sdk{};
            std::array<float, flashmimic::kNumJoints> dq_sdk{};
            read_state(quat_wxyz, gyro_b, q_sdk, dq_sdk);

            const auto frame0 = motion_pack_.frame(0);

            // Phase A (optional): Open-loop cosine lead-in ONLY when lead_in_duration_s > 0.
            if (configured_lead_in_steps > 0u) {
                const std::array<float, flashmimic::kNumJoints> q0_start = q_sdk;
                std::array<float, flashmimic::kNumJoints> q0_ref_sdk{};
                for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
                    q0_ref_sdk[j] = frame0.q_ref_policy[flashmimic::kJointToPolicy[j]];
                    if (!std::isfinite(q0_start[j]) || !std::isfinite(q0_ref_sdk[j])) {
                        spdlog::error(
                            "[State_FlashMimic:{}] Non-finite startup pose prevented safe lead-in computation; entering Passive.",
                            state_name_);
                        fault_triggered_.store(true, std::memory_order_release);
                        return;
                    }
                }
                const uint32_t required_lead_in_steps =
                    flashmimic::compute_safe_lead_in_steps(
                        q0_start, q0_ref_sdk, step_dt_, flashmimic::kDefaultMaxLeadInVelRadS, 0u);
                const uint32_t lead_in_steps = std::max(configured_lead_in_steps, required_lead_in_steps);

                controller_->reset_safety_guard_state();
                for (uint32_t s = 0; s < lead_in_steps && policy_thread_running_.load(std::memory_order_acquire); ++s) {
                    if (s > 0u) {
                        read_state(quat_wxyz, gyro_b, q_sdk, dq_sdk);
                    }
                    if (!check_imu_or_fault(quat_wxyz, gyro_b, "lead-in", s)) {
                        return;
                    }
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
                        return;
                    }
                    if (safe.empty_intersection_clamped) {
                        spdlog::warn(
                            "[State_FlashMimic:{}] Transient empty-intersection clamped to safe pos boundary during lead-in step {} (joint_mask=0x{:x}, consec={}).",
                            state_name_, s, safe.empty_intersection_joint_mask, safe.consecutive_empty_intersection_steps);
                    }
                    {
                        std::lock_guard<std::mutex> lock(cmd_mtx_);
                        target_q_sdk_ = safe.joint_pos_target_sdk;
                        last_valid_q_sdk_ = safe.joint_pos_target_sdk;
                    }
                    std::this_thread::sleep_until(next_tick);
                    next_tick = std::max(next_tick + dt, clock::now());
                }
                if (fault_triggered_.load(std::memory_order_acquire) ||
                    !policy_thread_running_.load(std::memory_order_acquire)) {
                    return;
                }
                read_state(quat_wxyz, gyro_b, q_sdk, dq_sdk);
            }

            std::array<float, flashmimic::kActorObsDim> obs{};
            bool did_cl_preroll = false;

            // Phase B: Closed-loop pre-roll (recommended on standing floor).
            if (cl_preroll_steps > 0u) {
                if (!check_imu_or_fault(quat_wxyz, gyro_b, "closed-loop pre-roll", 0u)) {
                    return;
                }
                std::array<float, flashmimic::kNumJoints> q_start_pol{};
                std::array<float, flashmimic::kNumJoints> zero_dq{};
                zero_dq.fill(0.0f);
                for (size_t i = 0; i < flashmimic::kNumJoints; ++i) {
                    q_start_pol[i] = q_sdk[flashmimic::kJointIdsMap[i]];
                }
                std::array<float, flashmimic::kNumJoints> pr_q_pol{};
                std::array<float, flashmimic::kGoalDim> pr_goal{};

                const auto pr_frame0 = flashmimic::fill_closed_loop_preroll_frame(
                    motion_pack_, decoder_params_.future_frame_offsets, q_start_pol,
                    0u, cl_preroll_steps, pr_q_pol, zero_dq, pr_goal);
                controller_->reset(quat_wxyz, gyro_b, q_sdk, dq_sdk, pr_frame0, obs);

                float pr_max_tilt_deg = 0.0f;
                float pr_infer_sum_ms = 0.0f;
                uint32_t pr_done = 0u;
                for (uint32_t s = 0u;
                     s < cl_preroll_steps && policy_thread_running_.load(std::memory_order_acquire);
                     ++s) {
                    if (s > 0u) {
                        read_state(quat_wxyz, gyro_b, q_sdk, dq_sdk);
                        if (!check_imu_or_fault(quat_wxyz, gyro_b, "closed-loop pre-roll", s)) {
                            break;
                        }
                        const auto pr_frame_s = flashmimic::fill_closed_loop_preroll_frame(
                            motion_pack_, decoder_params_.future_frame_offsets, q_start_pol,
                            s, cl_preroll_steps, pr_q_pol, zero_dq, pr_goal);
                        controller_->build_observation(quat_wxyz, gyro_b, q_sdk, dq_sdk, pr_frame_s, obs);
                    }
                    const float td = flashmimic::tilt_rad_from_quat(quat_wxyz) *
                                     (180.0f / static_cast<float>(flashmimic::kPiDouble));
                    if (td > pr_max_tilt_deg) pr_max_tilt_deg = td;

                    float infer_ms = 0.0f;
                    const auto raw_action = run_onnx_inference(obs, infer_ms);
                    const auto norm_action = filter_action(raw_action);
                    const auto decoded = controller_->decode_action(norm_action, obs, q_sdk, dq_sdk);
                    if (!decoded.finite_ok || decoded.safety_fault) {
                        spdlog::error(
                            "[State_FlashMimic:{}] Command safety/finiteness fault (joint {}) at closed-loop pre-roll step {} (consec_empty={}); entering Passive.",
                            state_name_, decoded.fault_joint, s, decoded.consecutive_empty_intersection_steps);
                        fault_triggered_.store(true, std::memory_order_release);
                        break;
                    }
                    {
                        std::lock_guard<std::mutex> lock(cmd_mtx_);
                        target_q_sdk_ = decoded.joint_pos_target_sdk;
                        last_valid_q_sdk_ = decoded.joint_pos_target_sdk;
                    }
                    pr_infer_sum_ms += infer_ms;
                    ++pr_done;

                    std::this_thread::sleep_until(next_tick);
                    next_tick = std::max(next_tick + dt, clock::now());
                }
                if (fault_triggered_.load(std::memory_order_acquire) ||
                    !policy_thread_running_.load(std::memory_order_acquire)) {
                    return;
                }
                did_cl_preroll = true;
                spdlog::info(
                    "[State_FlashMimic:{}] Closed-loop pre-roll done ({} steps, max_tilt={:.1f} deg, mean_infer={:.2f} ms)",
                    state_name_, pr_done, pr_max_tilt_deg,
                    pr_done > 0u ? (pr_infer_sum_ms / static_cast<float>(pr_done)) : 0.0f);
            } else {
                if (!check_imu_or_fault(quat_wxyz, gyro_b, "clip init", 0u)) {
                    return;
                }
                controller_->reset(quat_wxyz, gyro_b, q_sdk, dq_sdk, frame0, obs);
            }

            // Phase C: 50 Hz closed-loop RL clip execution.
            uint32_t total_logged_steps = 0u;
            for (uint32_t step_idx = 0;
                 step_idx < motion_pack_.num_frames() && policy_thread_running_.load(std::memory_order_acquire);
                 ++step_idx) {
                const auto ref_frame = motion_pack_.frame(step_idx);
                if (step_idx > 0u || did_cl_preroll) {
                    read_state(quat_wxyz, gyro_b, q_sdk, dq_sdk);
                    if (!check_imu_or_fault(quat_wxyz, gyro_b, "clip", step_idx)) {
                        break;
                    }
                    if (step_idx == 0u) {
                        controller_->realign_yaw(quat_wxyz, ref_frame.root_quat_ref_wxyz);
                    }
                    controller_->build_observation(quat_wxyz, gyro_b, q_sdk, dq_sdk, ref_frame, obs);
                } else if (!check_imu_or_fault(quat_wxyz, gyro_b, "clip", step_idx)) {
                    break;
                }

                float infer_ms = 0.0f;
                const auto raw_action = run_onnx_inference(obs, infer_ms);
                const auto norm_action = filter_action(raw_action);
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
                    last_valid_q_sdk_ = decoded.joint_pos_target_sdk;
                }

                // Record 50 Hz telemetry in pre-allocated RAM buffer (zero disk I/O in RT thread).
                flashmimic::TelemetryRow row{};
                row.t = static_cast<double>(total_logged_steps) * static_cast<double>(step_dt_);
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
                ++total_logged_steps;

                std::this_thread::sleep_until(next_tick);
                next_tick = std::max(next_tick + dt, clock::now());
            }

            // Phase D: Closed-loop upright stand-up settle to FixStand posture for smooth
            // handover back to the Velocity policy without leg-pose snap or stumble.
            if (settle_steps > 0u &&
                !fault_triggered_.load(std::memory_order_acquire) &&
                policy_thread_running_.load(std::memory_order_acquire)) {
                read_state(quat_wxyz, gyro_b, q_sdk, dq_sdk);
                if (!check_imu_or_fault(quat_wxyz, gyro_b, "settle", 0u)) {
                    return;
                }
                std::array<float, flashmimic::kNumJoints> settle_pol{};
                std::array<float, flashmimic::kNumJoints> zero_dq{};
                std::array<float, 4> ref_q_stand{};
                std::array<float, flashmimic::kGoalDim> stand_goal{};
                flashmimic::fill_fixstand_settle_buffers(
                    quat_wxyz,
                    controller_->q_align(),
                    decoder_params_.enable_yaw_alignment,
                    settle_pol,
                    zero_dq,
                    ref_q_stand,
                    stand_goal);
                const flashmimic::MotionFrameView stand_frame{
                    settle_pol.data(), zero_dq.data(), ref_q_stand.data(), stand_goal.data()};

                for (uint32_t s = 0u;
                     s < settle_steps && policy_thread_running_.load(std::memory_order_acquire);
                     ++s) {
                    if (s > 0u) {
                        read_state(quat_wxyz, gyro_b, q_sdk, dq_sdk);
                        if (!check_imu_or_fault(quat_wxyz, gyro_b, "settle", s)) {
                            break;
                        }
                    }
                    controller_->build_observation(quat_wxyz, gyro_b, q_sdk, dq_sdk, stand_frame, obs);
                    float infer_ms = 0.0f;
                    const auto raw_action = run_onnx_inference(obs, infer_ms);
                    const auto norm_action = filter_action(raw_action);
                    const auto decoded = controller_->decode_action(norm_action, obs, q_sdk, dq_sdk);
                    if (!decoded.finite_ok || decoded.safety_fault) {
                        spdlog::error(
                            "[State_FlashMimic:{}] Command safety/finiteness fault (joint {}) at settle step {} (consec_empty={}); entering Passive.",
                            state_name_, decoded.fault_joint, s, decoded.consecutive_empty_intersection_steps);
                        fault_triggered_.store(true, std::memory_order_release);
                        break;
                    }
                    {
                        std::lock_guard<std::mutex> lock(cmd_mtx_);
                        target_q_sdk_ = decoded.joint_pos_target_sdk;
                        last_valid_q_sdk_ = decoded.joint_pos_target_sdk;
                    }
                    flashmimic::TelemetryRow row{};
                    row.t = static_cast<double>(total_logged_steps) * static_cast<double>(step_dt_);
                    row.q = q_sdk;
                    row.dq = dq_sdk;
                    row.q_ref = flashmimic::kFixStandJointPosSdk;
                    row.dq_ref.fill(0.0f);
                    row.tau_est = decoded.estimated_torque_sdk;
                    row.imu_rpy = flashmimic::quat_to_rpy_xyz(quat_wxyz);
                    row.imu_gyro = gyro_b;
                    row.action = norm_action;
                    row.infer_ms = infer_ms;
                    row.empty_intersection_clamped = decoded.empty_intersection_clamped ? 1u : 0u;
                    telemetry_.append(row);
                    ++total_logged_steps;

                    std::this_thread::sleep_until(next_tick);
                    next_tick = std::max(next_tick + dt, clock::now());
                }
            }

            if (!fault_triggered_.load(std::memory_order_acquire) &&
                policy_thread_running_.load(std::memory_order_acquire)) {
                motion_finished_.store(true, std::memory_order_release);
            }
        });
}

void State_FlashMimic::run()
{
    if (fault_triggered_.load(std::memory_order_acquire)) {
        write_passive_safe_lowcmd();
        return;
    }

    // Synchronous 1 kHz IMU check BEFORE authorizing any active PD command frame:
    // catches even single-tick transient NaN/zero IMU packets or tilt faults between 50 Hz policy ticks.
    if (lowstate) {
        std::array<float, 4> quat_now{};
        std::array<float, 3> gyro_now{};
        {
            std::lock_guard<std::mutex> lock(lowstate->mutex_);
            const auto& imu = lowstate->msg_.imu_state();
            quat_now = {
                imu.quaternion()[0], imu.quaternion()[1], imu.quaternion()[2], imu.quaternion()[3]};
            gyro_now = {imu.gyroscope()[0], imu.gyroscope()[1], imu.gyroscope()[2]};
        }
        const auto imu_now = controller_->check_imu_orientation(quat_now, gyro_now);
        if (!imu_now.ok) {
            if (imu_now.orientation_fault) {
                const float tilt_deg =
                    imu_now.tilt_rad * (180.0f / static_cast<float>(flashmimic::kPiDouble));
                const float lim_deg =
                    decoder_params_.bad_orientation_limit_rad *
                    (180.0f / static_cast<float>(flashmimic::kPiDouble));
                spdlog::error(
                    "[State_FlashMimic:{}] Bad orientation fault in run() "
                    "({:.1f} deg > limit {:.1f} deg); entering Passive. "
                    "TIP: To run backflips, prone/supine, or ground get-up motions, disable "
                    "orientation protection by setting 'bad_orientation_limit_rad: 0' (or null) in deploy.yaml.",
                    state_name_, tilt_deg, lim_deg);
            } else {
                spdlog::error(
                    "[State_FlashMimic:{}] IMU sensor fault in run() ({}); entering Passive.",
                    state_name_, imu_now.reason);
            }
            fault_triggered_.store(true, std::memory_order_release);
            write_passive_safe_lowcmd();
            return;
        }
    }

    if (!startup_target_ready_.load(std::memory_order_acquire)) {
        std::array<float, flashmimic::kNumJoints> q_hold{};
        bool all_finite = true;
        if (lowstate) {
            std::lock_guard<std::mutex> lock(lowstate->mutex_);
            for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
                q_hold[j] = lowstate->msg_.motor_state()[j].q();
                if (!std::isfinite(q_hold[j])) {
                    all_finite = false;
                }
            }
        }
        if (!all_finite) {
            spdlog::error(
                "[State_FlashMimic:{}] Non-finite joint position before enter() completed; entering Passive.",
                state_name_);
            fault_triggered_.store(true, std::memory_order_release);
            write_passive_safe_lowcmd(&q_hold);
            return;
        }
        for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
            lowcmd->msg_.motor_cmd()[j].q() = q_hold[j];
        }
        return;
    }

    std::array<float, flashmimic::kNumJoints> q_cmd{};
    {
        std::lock_guard<std::mutex> lock(cmd_mtx_);
        q_cmd = target_q_sdk_;
    }
    for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
        if (!std::isfinite(q_cmd[j]) ||
            !std::isfinite(decoder_params_.kp_sdk[j]) || decoder_params_.kp_sdk[j] <= 0.0f ||
            !std::isfinite(cmd_kd_sdk_[j]) || cmd_kd_sdk_[j] < 0.0f) {
            spdlog::error(
                "[State_FlashMimic:{}] Non-finite or invalid active command detected in run() at joint {}; entering Passive.",
                state_name_, j);
            fault_triggered_.store(true, std::memory_order_release);
            write_passive_safe_lowcmd();
            return;
        }
    }
    for (size_t j = 0; j < flashmimic::kNumJoints; ++j) {
        lowcmd->msg_.motor_cmd()[j].q() = q_cmd[j];
        lowcmd->msg_.motor_cmd()[j].kp() = decoder_params_.kp_sdk[j];
        lowcmd->msg_.motor_cmd()[j].kd() = cmd_kd_sdk_[j];
        lowcmd->msg_.motor_cmd()[j].dq() = 0.0f;
        lowcmd->msg_.motor_cmd()[j].tau() = 0.0f;
    }
}

void State_FlashMimic::exit()
{
    policy_thread_running_.store(false, std::memory_order_release);
    if (policy_thread_.joinable()) {
        policy_thread_.join();
    }
    startup_target_ready_.store(false, std::memory_order_release);

    if (telemetry_.size() > 0) {
        // Move telemetry into a detached background writer so CtrlFSM never stalls
        // on CSV formatting or filesystem I/O during FlashMimic -> Velocity handover.
        auto dump = std::make_shared<flashmimic::TelemetryLogger>(std::move(telemetry_));
        const auto out_dir = log_output_dir_;
        const auto st_name = state_name_;
        const auto empty_steps = controller_ ? controller_->empty_intersection_clamped_steps() : 0u;
        const auto max_consec = controller_ ? controller_->max_consecutive_empty_intersection_steps_seen() : 0u;
        std::thread([dump, out_dir, st_name, empty_steps, max_consec]() {
            std::error_code ec;
            std::filesystem::create_directories(out_dir, ec);
            const auto log_path = out_dir / (st_name + "_" + make_timestamp_slug() + ".csv");
            if (dump->flush_csv(log_path.string())) {
                spdlog::info(
                    "[State_FlashMimic:{}] Saved {} telemetry frames to {} "
                    "(empty_intersection_clamped_steps={}, max_consec_empty={})",
                    st_name, dump->size(), log_path.string(), empty_steps, max_consec);
            } else {
                spdlog::warn("[State_FlashMimic:{}] Failed to write telemetry CSV to {}",
                             st_name, log_path.string());
            }
        }).detach();
    }
}
