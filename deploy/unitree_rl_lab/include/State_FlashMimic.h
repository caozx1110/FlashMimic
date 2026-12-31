#pragma once

// Drop-in unitree_rl_lab FSM state for FlashMimic on Unitree G1 29-DoF.
// Place in: unitree_rl_lab/deploy/robots/g1_29dof/include/State_FlashMimic.h

#include <atomic>
#include <array>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "FSM/State_RLBase.h"
#include "FlashMimicControllerCore.h"
#include "FlashMimicMotionPack.h"
#include "onnxruntime_cxx_api.h"

class State_FlashMimic final : public FSMState
{
public:
    // Passive damped fallback kd written when a fault occurs (kp=0, dq=0, tau=0, finite q).
    static constexpr float kPassiveSafeKd = 3.0f;

    State_FlashMimic(int state_mode, std::string state_string);
    // Deliberately non-virtual (no override) to match official unitree_rl_lab FSMState.
    ~State_FlashMimic();

    void enter() override;
    void run() override;
    void exit() override;

private:
    void load_decoder_params_from_yaml(const YAML::Node& deploy_cfg);
    void init_onnx_session(const std::filesystem::path& onnx_path);
    void log_safety_banner(const char* phase) const;
    void write_passive_safe_lowcmd(const std::array<float, flashmimic::kNumJoints>* preferred_q_sdk = nullptr);
    std::array<float, flashmimic::kNumJoints> run_onnx_inference(
        const std::array<float, flashmimic::kActorObsDim>& obs,
        float& out_infer_ms);

    std::string state_name_;
    float step_dt_ = flashmimic::kExpectedControlDtS;
    int64_t step_dt_ns_ = 20000000LL;
    float lead_in_duration_s_ = 0.0f;
    float closed_loop_lead_in_s_ = 0.5f;
    float settle_duration_s_ = 1.5f;
    int ort_intra_op_threads_ = 2;
    bool ort_graph_opt_all_ = true;
    std::vector<int> cpu_affinity_cores_;
    float kd_scale_parallel_roll_ = 1.0f;
    float kd_scale_parallel_pitch_ = 1.0f;
    float action_ema_alpha_ = 1.0f;
    bool safety_section_missing_ = false;
    std::filesystem::path log_output_dir_;

    flashmimic::MotionPack motion_pack_;
    flashmimic::DecoderParams decoder_params_;
    std::array<float, flashmimic::kNumJoints> cmd_kd_sdk_{};
    std::unique_ptr<flashmimic::FlashMimicControllerCore> controller_;
    flashmimic::TelemetryLogger telemetry_;

    // Only the session is shared across states. Each state owns its inference buffers.
    Ort::MemoryInfo ort_mem_info_{Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)};
    Ort::RunOptions ort_run_opts_{nullptr};
    std::shared_ptr<Ort::Session> ort_session_;
    std::string input_name_ = "obs";
    std::string output_name_ = "actions";

    // Real-time policy loop state
    std::thread policy_thread_;
    std::atomic<bool> policy_thread_running_{false};
    std::atomic<bool> motion_finished_{false};
    std::atomic<bool> fault_triggered_{false};
    std::atomic<bool> startup_target_ready_{false};

    std::mutex cmd_mtx_;
    std::array<float, flashmimic::kNumJoints> target_q_sdk_{};
    std::array<float, flashmimic::kNumJoints> last_valid_q_sdk_{};
};

REGISTER_FSM(State_FlashMimic)
