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

#include "FSM/State_RLBase.h"
#include "FlashMimicControllerCore.h"
#include "FlashMimicMotionPack.h"
#include "onnxruntime_cxx_api.h"

class State_FlashMimic final : public FSMState
{
public:
    State_FlashMimic(int state_mode, std::string state_string);

    void enter() override;
    void run() override;
    void exit() override;

private:
    void load_decoder_params_from_yaml(const YAML::Node& deploy_cfg);
    void init_onnx_session(const std::filesystem::path& onnx_path);
    std::array<float, flashmimic::kNumJoints> run_onnx_inference(
        const std::array<float, flashmimic::kActorObsDim>& obs,
        float& out_infer_ms);

    std::string state_name_;
    float step_dt_ = flashmimic::kExpectedControlDtS;
    int64_t step_dt_ns_ = 20000000LL;
    float lead_in_duration_s_ = 1.5f;
    std::filesystem::path log_output_dir_;

    flashmimic::MotionPack motion_pack_;
    flashmimic::DecoderParams decoder_params_;
    std::unique_ptr<flashmimic::FlashMimicControllerCore> controller_;
    flashmimic::TelemetryLogger telemetry_;

    // ONNX Runtime (single-threaded deterministic CPU execution)
    Ort::Env ort_env_{ORT_LOGGING_LEVEL_WARNING, "flashmimic_policy"};
    Ort::SessionOptions ort_opts_;
    std::unique_ptr<Ort::Session> ort_session_;
    std::string input_name_ = "obs";
    std::string output_name_ = "actions";

    // Real-time policy loop state
    std::thread policy_thread_;
    std::atomic<bool> policy_thread_running_{false};
    std::atomic<bool> motion_finished_{false};
    std::atomic<bool> fault_triggered_{false};

    std::mutex cmd_mtx_;
    std::array<float, flashmimic::kNumJoints> target_q_sdk_{};
};

REGISTER_FSM(State_FlashMimic)
