#pragma once

// Zero-dependency C++17 core for FlashMimic on Unitree G1 29-DoF.
// Matches flashmimic / flashmimic_contract.py bit-for-bit:
//   1. Pure-proprioceptive 1749D 8-term observation vector with history_length=10 ring buffer
//      (chronological oldest -> newest, frame-0 backfill on reset).
//   2. Onboard pelvis IMU t=0 yaw alignment (zero mocap; preserves physical gravity roll/pitch).
//   3. Exact reference_residual + soft-knee (g0, g1) + VFF (tau * dq_ref(t+1)) + clip(+-20)
//      action decoding + optional joint-limit & torque-equivalent PD safety guards.
//   4. Pre-allocated 50 Hz real-time telemetry recorder compatible with analyze_real_g1_log.py.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <string>
#include <vector>

#include "FlashMimicMotionPack.h"

namespace flashmimic
{

constexpr size_t kActorObsDim = 1749;
constexpr size_t kHistoryLength = 10;
constexpr double kPiDouble = 3.14159265358979323846;
constexpr float kDefaultMaxLeadInVelRadS = 0.8f;
constexpr uint32_t kMinLeadInSteps = 50u;

// Exact policy -> SDK index map (identical to unitree_rl_lab joint_ids_map & SONIC_POLICY_TO_JOINT).
constexpr std::array<int, kNumJoints> kJointIdsMap = {
    0,  6, 12,  1,  7, 13,  2,  8, 14,  3,
    9, 15, 22,  4, 10, 16, 23,  5, 11, 17,
   24, 18, 25, 19, 26, 20, 27, 21, 28
};

// Exact SDK -> policy index map (SONIC_JOINT_TO_POLICY).
constexpr std::array<int, kNumJoints> kJointToPolicy = {
    0,  3,  6,  9, 13, 17,
    1,  4,  7, 10, 14, 18,
    2,  5,  8,
   11, 15, 19, 21, 23, 25, 27,
   12, 16, 20, 22, 24, 26, 28
};

// Default stand joint positions from locomotion_task.xml (SDK order, rad).
constexpr std::array<float, kNumJoints> kDefaultJointPosSdk = {
    -0.312f, 0.0f, 0.0f, 0.669f, -0.363f, 0.0f,
    -0.312f, 0.0f, 0.0f, 0.669f, -0.363f, 0.0f,
     0.0f,   0.0f, 0.0f,
     0.2f,   0.2f, 0.0f, 0.6f,    0.0f,   0.0f, 0.0f,
     0.2f,  -0.2f, 0.0f, 0.6f,    0.0f,   0.0f, 0.0f
};

// SONIC model-12 PD gains from g1_flashmimic.xml (SDK order).
constexpr std::array<float, kNumJoints> kSonicKpSdk = {
    99.098f, 99.098f, 40.179f, 99.098f, 28.501f, 28.501f,
    99.098f, 99.098f, 40.179f, 99.098f, 28.501f, 28.501f,
    40.179f, 28.501f, 28.501f,
    14.251f, 14.251f, 14.251f, 14.251f, 14.251f, 16.778f, 16.778f,
    14.251f, 14.251f, 14.251f, 14.251f, 14.251f, 16.778f, 16.778f
};

constexpr std::array<float, kNumJoints> kSonicKdSdk = {
    6.309f, 6.309f, 2.558f, 6.309f, 1.814f, 1.814f,
    6.309f, 6.309f, 2.558f, 6.309f, 1.814f, 1.814f,
    2.558f, 1.814f, 1.814f,
    0.907f, 0.907f, 0.907f, 0.907f, 0.907f, 1.068f, 1.068f,
    0.907f, 0.907f, 0.907f, 0.907f, 0.907f, 1.068f, 1.068f
};

// SONIC model-12 action scale (policy order).
constexpr std::array<float, kNumJoints> kSonicActionScalePolicy = {
    0.3506614565849304f, 0.3506614565849304f, 0.5475464463233948f,
    0.3506614565849304f, 0.3506614565849304f, 0.4385773241519928f,
    0.5475464463233948f, 0.5475464463233948f, 0.4385773241519928f,
    0.3506614565849304f, 0.3506614565849304f, 0.4385773241519928f,
    0.4385773241519928f, 0.4385773241519928f, 0.4385773241519928f,
    0.4385773241519928f, 0.4385773241519928f, 0.4385773241519928f,
    0.4385773241519928f, 0.4385773241519928f, 0.4385773241519928f,
    0.4385773241519928f, 0.4385773241519928f, 0.4385773241519928f,
    0.4385773241519928f, 0.07450087368488312f, 0.07450087368488312f,
    0.07450087368488312f, 0.07450087368488312f
};

constexpr std::array<float, kNumJoints> kJointLimitLowSdk = {
    -2.5307f, -0.5236f, -2.7576f, -0.087267f, -0.87267f, -0.2618f,
    -2.5307f, -2.9671f, -2.7576f, -0.087267f, -0.87267f, -0.2618f,
    -2.618f,  -0.52f,   -0.52f,
    -3.0892f, -1.5882f, -2.618f,  -1.0472f,   -1.97222f, -1.61443f, -1.61443f,
    -3.0892f, -2.2515f, -2.618f,  -1.0472f,   -1.97222f, -1.61443f, -1.61443f
};

constexpr std::array<float, kNumJoints> kJointLimitHighSdk = {
    2.8798f, 2.9671f, 2.7576f, 2.8798f, 0.5236f, 0.2618f,
    2.8798f, 0.5236f, 2.7576f, 2.8798f, 0.5236f, 0.2618f,
    2.618f,  0.52f,   0.52f,
    2.6704f, 2.2515f, 2.618f,  2.0944f, 1.97222f, 1.61443f, 1.61443f,
    2.6704f, 1.5882f, 2.618f,  2.0944f, 1.97222f, 1.61443f, 1.61443f
};

constexpr std::array<float, kNumJoints> kTorqueLimitModel12Sdk = {
    139.0f, 139.0f, 88.0f, 139.0f, 50.0f, 50.0f,
    139.0f, 139.0f, 88.0f, 139.0f, 50.0f, 50.0f,
     88.0f,  50.0f, 50.0f,
     25.0f,  25.0f, 25.0f,  25.0f, 25.0f,  5.0f,  5.0f,
     25.0f,  25.0f, 25.0f,  25.0f, 25.0f,  5.0f,  5.0f
};

constexpr std::array<float, kNumJoints> kTorqueLimitG1HwSdk = {
     88.0f, 139.0f, 88.0f, 139.0f, 50.0f, 50.0f,
     88.0f, 139.0f, 88.0f, 139.0f, 50.0f, 50.0f,
     88.0f,  50.0f, 50.0f,
     25.0f,  25.0f, 25.0f,  25.0f, 25.0f,  5.0f,  5.0f,
     25.0f,  25.0f, 25.0f,  25.0f, 25.0f,  5.0f,  5.0f
};

// ---------------------------------------------------------------------------
// Quaternion helpers (wxyz convention, matching unisim.utils.math)
// ---------------------------------------------------------------------------

inline std::array<float, 4> quat_normalize(const std::array<float, 4>& q)
{
    const float n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    const float inv = (n > 1e-12f) ? (1.0f / n) : 1.0f;
    return {q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv};
}

inline std::array<float, 4> quat_conjugate(const std::array<float, 4>& q)
{
    return {q[0], -q[1], -q[2], -q[3]};
}

inline std::array<float, 4> quat_mul(const std::array<float, 4>& a, const std::array<float, 4>& b)
{
    return {
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    };
}

inline std::array<float, 3> quat_apply_inverse(const std::array<float, 4>& q, const std::array<float, 3>& v)
{
    const float w = q[0], x = q[1], y = q[2], z = q[3];
    const float vx = v[0], vy = v[1], vz = v[2];
    const float tx = 2.0f * (y * vz - z * vy);
    const float ty = 2.0f * (z * vx - x * vz);
    const float tz = 2.0f * (x * vy - y * vx);
    return {
        vx - w * tx + y * tz - z * ty,
        vy - w * ty + z * tx - x * tz,
        vz - w * tz + x * ty - y * tx,
    };
}

// First two columns of rotation matrix, row-major: [R00, R01, R10, R11, R20, R21]
inline std::array<float, 6> quat_to_rot6(const std::array<float, 4>& q)
{
    const float w = q[0], x = q[1], y = q[2], z = q[3];
    const float xx = x * x, yy = y * y, zz = z * z;
    const float xy = x * y, xz = x * z, yz = y * z;
    const float wx = w * x, wy = w * y, wz = w * z;
    return {
        1.0f - 2.0f * (yy + zz),
        2.0f * (xy - wz),
        2.0f * (xy + wz),
        1.0f - 2.0f * (xx + zz),
        2.0f * (xz - wy),
        2.0f * (yz + wx),
    };
}

inline std::array<float, 4> yaw_only_quat(const std::array<float, 4>& q)
{
    const float w = q[0], x = q[1], y = q[2], z = q[3];
    const float half = 0.5f * std::atan2(2.0f * (w * z + x * y), 1.0f - 2.0f * (y * y + z * z));
    return {std::cos(half), 0.0f, 0.0f, std::sin(half)};
}

inline std::array<float, 4> compute_yaw_alignment_quat(
    const std::array<float, 4>& robot_quat_0_wxyz,
    const std::array<float, 4>& ref_quat_0_wxyz)
{
    const auto q_rob_yaw = yaw_only_quat(quat_normalize(robot_quat_0_wxyz));
    const auto q_ref_yaw = yaw_only_quat(quat_normalize(ref_quat_0_wxyz));
    return quat_normalize(quat_mul(q_rob_yaw, quat_conjugate(q_ref_yaw)));
}

inline std::array<float, 3> quat_to_rpy_xyz(const std::array<float, 4>& q)
{
    const float w = q[0], x = q[1], y = q[2], z = q[3];
    const float roll = std::atan2(2.0f * (w * x + y * z), 1.0f - 2.0f * (x * x + y * y));
    const float sinp = std::clamp(2.0f * (w * y - z * x), -1.0f, 1.0f);
    const float pitch = std::asin(sinp);
    const float yaw = std::atan2(2.0f * (w * z + x * y), 1.0f - 2.0f * (y * y + z * z));
    return {roll, pitch, yaw};
}

// ---------------------------------------------------------------------------
// Fixed-capacity chronological ring buffer (oldest -> newest, backfill on reset)
// ---------------------------------------------------------------------------

template <size_t Dim, size_t History = kHistoryLength>
class RingHistoryBuffer
{
public:
    void reset(const float* first_frame)
    {
        for (size_t h = 0; h < History; ++h) {
            std::copy(first_frame, first_frame + Dim, slots_[h].begin());
        }
        head_ = 0;  // oldest slot index
    }

    void push(const float* frame)
    {
        std::copy(frame, frame + Dim, slots_[head_].begin());
        head_ = (head_ + 1) % History;
    }

    // Write chronological oldest -> newest into dst (History * Dim floats).
    void write_chronological(float* dst) const
    {
        for (size_t i = 0; i < History; ++i) {
            const size_t slot = (head_ + i) % History;
            std::copy(slots_[slot].begin(), slots_[slot].end(), dst + i * Dim);
        }
    }

private:
    std::array<std::array<float, Dim>, History> slots_{};
    size_t head_ = 0;
};

// ---------------------------------------------------------------------------
// Lead-In Duration Helper (Exact Cosine Peak Velocity <= 0.8 rad/s)
// ---------------------------------------------------------------------------

// Cosine blend q(u) = q_start + 0.5 * (1 - cos(pi * u)) * (q_target - q_start), u in [0, 1],
// has continuous peak speed pi * |dq| / (2 * T) and discrete peak speed
// |dq| / dt * sin(pi / (2 * N)) <= pi * |dq| / (2 * N * dt).
// Choosing N >= ceil(pi * max_dq / (2 * max_vel_rad_s * step_dt)) guarantees both <= max_vel_rad_s.
inline uint32_t compute_safe_lead_in_steps(
    const std::array<float, kNumJoints>& q_start_sdk,
    const std::array<float, kNumJoints>& q_target_sdk,
    float step_dt,
    float max_vel_rad_s = kDefaultMaxLeadInVelRadS,
    uint32_t min_steps = kMinLeadInSteps)
{
    double max_dq = 0.0;
    for (size_t j = 0; j < kNumJoints; ++j) {
        if (!std::isfinite(q_start_sdk[j]) || !std::isfinite(q_target_sdk[j])) {
            return min_steps;
        }
        const double dq = std::fabs(
            static_cast<double>(q_target_sdk[j]) - static_cast<double>(q_start_sdk[j]));
        if (dq > max_dq) {
            max_dq = dq;
        }
    }
    if (!std::isfinite(step_dt) || step_dt <= 0.0f || !std::isfinite(max_vel_rad_s) || max_vel_rad_s <= 0.0f) {
        return min_steps;
    }
    const double needed = std::ceil(
        (kPiDouble * max_dq) / (2.0 * static_cast<double>(max_vel_rad_s) * static_cast<double>(step_dt)));
    const uint32_t computed = (needed > 0.0) ? static_cast<uint32_t>(needed) : 0u;
    return std::max(min_steps, computed);
}

// ---------------------------------------------------------------------------
// Decoder & Safety Configuration
// ---------------------------------------------------------------------------

struct DecoderParams
{
    bool reference_residual_mode = true;
    float gain_g0 = 2.25f;
    bool has_gain_max = true;
    float gain_max_g1 = 4.5f;
    bool has_atanh_bound = false;
    float atanh_bound = 20.0f;
    bool tracking_error_gate = false;
    float vff_tau = 0.0637f;
    float action_clip_value = 20.0f;

    bool enable_yaw_alignment = true;
    bool enable_joint_limit_clamp = false;
    float joint_limit_margin_rad = 0.02f;
    bool enable_torque_guard = false;
    float torque_guard_ratio = 0.90f;
    bool use_hw_88nm_hip_pitch_limit = true;
    float bad_orientation_limit_rad = 1.0f;

    std::array<float, kNumJoints> default_joint_pos_sdk = kDefaultJointPosSdk;
    std::array<float, kNumJoints> action_scale_policy = kSonicActionScalePolicy;
    std::array<float, kNumJoints> kp_sdk = kSonicKpSdk;
    std::array<float, kNumJoints> kd_sdk = kSonicKdSdk;
    std::array<float, kNumJoints> joint_limit_low_sdk = kJointLimitLowSdk;
    std::array<float, kNumJoints> joint_limit_high_sdk = kJointLimitHighSdk;
    std::array<float, kNumJoints> torque_limit_model12_sdk = kTorqueLimitModel12Sdk;
    std::array<float, kNumJoints> torque_limit_g1_hw_sdk = kTorqueLimitG1HwSdk;
};

struct SafeTargetResult
{
    std::array<float, kNumJoints> joint_pos_target_sdk{};
    std::array<float, kNumJoints> estimated_torque_sdk{};
    bool safety_clamped = false;
    bool ok = true;
    int fault_joint = -1;
};

struct DecodedCommand
{
    std::array<float, kNumJoints> physical_action_policy{};
    std::array<float, kNumJoints> clipped_physical_action_policy{};
    std::array<float, kNumJoints> joint_pos_target_policy{};
    std::array<float, kNumJoints> joint_pos_target_sdk{};
    std::array<float, kNumJoints> estimated_torque_sdk{};
    bool safety_clamped = false;
    bool finite_ok = true;
    bool safety_fault = false;
    int fault_joint = -1;
};

// ---------------------------------------------------------------------------
// Core Controller (Obs Builder + Action Decoder + Watchdog)
// ---------------------------------------------------------------------------

class FlashMimicControllerCore
{
public:
    explicit FlashMimicControllerCore(const DecoderParams& params = DecoderParams{})
        : params_(params)
    {
        for (size_t i = 0; i < kNumJoints; ++i) {
            default_joint_pos_policy_[i] = params_.default_joint_pos_sdk[kJointIdsMap[i]];
        }
        for (size_t j = 0; j < kNumJoints; ++j) {
            action_scale_sdk_[j] = params_.action_scale_policy[kJointToPolicy[j]];
        }
        last_physical_action_policy_.fill(0.0f);
    }

    void reset(
        const std::array<float, 4>& pelvis_quat_wxyz,
        const std::array<float, 3>& pelvis_ang_vel_b,
        const std::array<float, kNumJoints>& joint_pos_sdk,
        const std::array<float, kNumJoints>& joint_vel_sdk,
        const MotionFrameView& ref_frame,
        std::array<float, kActorObsDim>& out_obs)
    {
        std::array<float, 4> ref_q{
            ref_frame.root_quat_ref_wxyz[0],
            ref_frame.root_quat_ref_wxyz[1],
            ref_frame.root_quat_ref_wxyz[2],
            ref_frame.root_quat_ref_wxyz[3],
        };
        if (params_.enable_yaw_alignment) {
            q_align_ = compute_yaw_alignment_quat(pelvis_quat_wxyz, ref_q);
        } else {
            q_align_ = {1.0f, 0.0f, 0.0f, 0.0f};
        }
        last_physical_action_policy_.fill(0.0f);

        SingleFrameTerms terms = compute_terms(
            pelvis_quat_wxyz, pelvis_ang_vel_b, joint_pos_sdk, joint_vel_sdk, ref_q);
        hist_ang_vel_.reset(terms.ang_vel.data());
        hist_joint_pos_.reset(terms.q_rel_pol.data());
        hist_joint_vel_.reset(terms.dq_rel_pol.data());
        hist_actions_.reset(terms.u_clip.data());
        hist_gravity_.reset(terms.gravity_b.data());
        hist_root_rot_.reset(terms.root_rot6.data());
        last_gravity_b_ = terms.gravity_b;
        initialized_ = true;

        assemble_obs(ref_frame, out_obs);
    }

    void build_observation(
        const std::array<float, 4>& pelvis_quat_wxyz,
        const std::array<float, 3>& pelvis_ang_vel_b,
        const std::array<float, kNumJoints>& joint_pos_sdk,
        const std::array<float, kNumJoints>& joint_vel_sdk,
        const MotionFrameView& ref_frame,
        std::array<float, kActorObsDim>& out_obs)
    {
        if (!initialized_) {
            reset(pelvis_quat_wxyz, pelvis_ang_vel_b, joint_pos_sdk, joint_vel_sdk, ref_frame, out_obs);
            return;
        }
        std::array<float, 4> ref_q{
            ref_frame.root_quat_ref_wxyz[0],
            ref_frame.root_quat_ref_wxyz[1],
            ref_frame.root_quat_ref_wxyz[2],
            ref_frame.root_quat_ref_wxyz[3],
        };
        SingleFrameTerms terms = compute_terms(
            pelvis_quat_wxyz, pelvis_ang_vel_b, joint_pos_sdk, joint_vel_sdk, ref_q);
        hist_ang_vel_.push(terms.ang_vel.data());
        hist_joint_pos_.push(terms.q_rel_pol.data());
        hist_joint_vel_.push(terms.dq_rel_pol.data());
        hist_actions_.push(terms.u_clip.data());
        hist_gravity_.push(terms.gravity_b.data());
        hist_root_rot_.push(terms.root_rot6.data());
        last_gravity_b_ = terms.gravity_b;

        assemble_obs(ref_frame, out_obs);
    }

    // Unified final command safety checker used by BOTH cosine lead-in and closed-loop RL targets.
    // Computes the exact intersection [q_pos_lo, q_pos_hi] ∩ [q_tau_lo, q_tau_hi] when both guards
    // are enabled. If the intersection is empty (lo > hi) or any input/parameter/output is
    // non-finite, returns ok=false with fault_joint set rather than allowing torque clamping to
    // push commands outside joint position limits.
    SafeTargetResult clamp_and_verify_target_sdk(
        const std::array<float, kNumJoints>& raw_target_sdk,
        const std::array<float, kNumJoints>& current_joint_pos_sdk,
        const std::array<float, kNumJoints>& current_joint_vel_sdk) const
    {
        SafeTargetResult res{};
        const auto& tau_rated =
            params_.use_hw_88nm_hip_pitch_limit
                ? params_.torque_limit_g1_hw_sdk
                : params_.torque_limit_model12_sdk;

        for (size_t j = 0; j < kNumJoints; ++j) {
            const float q_raw = raw_target_sdk[j];
            const float q_cur = current_joint_pos_sdk[j];
            const float dq_cur = current_joint_vel_sdk[j];
            const float kp = params_.kp_sdk[j];
            const float kd = params_.kd_sdk[j];
            const float rated = tau_rated[j];
            if (!std::isfinite(q_raw) || !std::isfinite(q_cur) || !std::isfinite(dq_cur) ||
                !std::isfinite(kp) || !std::isfinite(kd) || !std::isfinite(rated) || rated <= 0.0f) {
                res.ok = false;
                res.fault_joint = static_cast<int>(j);
                return res;
            }

            float lo = -std::numeric_limits<float>::infinity();
            float hi = std::numeric_limits<float>::infinity();

            if (params_.enable_joint_limit_clamp) {
                if (!std::isfinite(params_.joint_limit_margin_rad) || params_.joint_limit_margin_rad < 0.0f) {
                    res.ok = false;
                    res.fault_joint = static_cast<int>(j);
                    return res;
                }
                const float pos_lo = params_.joint_limit_low_sdk[j] + params_.joint_limit_margin_rad;
                const float pos_hi = params_.joint_limit_high_sdk[j] - params_.joint_limit_margin_rad;
                if (!std::isfinite(pos_lo) || !std::isfinite(pos_hi) || pos_lo > pos_hi) {
                    res.ok = false;
                    res.fault_joint = static_cast<int>(j);
                    return res;
                }
                lo = std::max(lo, pos_lo);
                hi = std::min(hi, pos_hi);
            }

            if (params_.enable_torque_guard) {
                if (kp <= 0.0f || !std::isfinite(params_.torque_guard_ratio) || params_.torque_guard_ratio <= 0.0f) {
                    res.ok = false;
                    res.fault_joint = static_cast<int>(j);
                    return res;
                }
                const float tau_cap = params_.torque_guard_ratio * rated;
                const float q_tau_lo = q_cur + (kd * dq_cur - tau_cap) / kp;
                const float q_tau_hi = q_cur + (kd * dq_cur + tau_cap) / kp;
                if (!std::isfinite(q_tau_lo) || !std::isfinite(q_tau_hi) || q_tau_lo > q_tau_hi) {
                    res.ok = false;
                    res.fault_joint = static_cast<int>(j);
                    return res;
                }
                lo = std::max(lo, q_tau_lo);
                hi = std::min(hi, q_tau_hi);
            }

            if (lo > hi) {
                // Disjoint safety intersection [q_pos_lo, q_pos_hi] ∩ [q_tau_lo, q_tau_hi] = empty.
                res.ok = false;
                res.fault_joint = static_cast<int>(j);
                return res;
            }

            float q_cmd = q_raw;
            if (q_cmd < lo) {
                q_cmd = lo;
                res.safety_clamped = true;
            } else if (q_cmd > hi) {
                q_cmd = hi;
                res.safety_clamped = true;
            }
            if (!std::isfinite(q_cmd)) {
                res.ok = false;
                res.fault_joint = static_cast<int>(j);
                return res;
            }
            res.joint_pos_target_sdk[j] = q_cmd;
            const float tau_raw = kp * (q_cmd - q_cur) - kd * dq_cur;
            if (!std::isfinite(tau_raw)) {
                res.ok = false;
                res.fault_joint = static_cast<int>(j);
                return res;
            }
            res.estimated_torque_sdk[j] = std::clamp(tau_raw, -rated, rated);
        }
        return res;
    }

    DecodedCommand decode_action(
        const std::array<float, kNumJoints>& normalized_action_policy,
        const std::array<float, kActorObsDim>& obs,
        const std::array<float, kNumJoints>& current_joint_pos_sdk,
        const std::array<float, kNumJoints>& current_joint_vel_sdk)
    {
        DecodedCommand out{};
        for (size_t i = 0; i < kNumJoints; ++i) {
            if (!std::isfinite(normalized_action_policy[i])) {
                out.finite_ok = false;
                out.safety_fault = true;
                out.fault_joint = static_cast<int>(i);
                return out;
            }
        }

        // Slice offsets matching ACTOR_OBS_LAYOUT in flashmimic_contract.py:
        constexpr size_t kOffsetNewestQRel = 320 - 29;
        constexpr size_t kOffsetRefQ = 990;
        constexpr size_t kOffsetVffDqScaled = 1019 + 44;  // 1063

        for (size_t i = 0; i < kNumJoints; ++i) {
            const float a = std::clamp(normalized_action_policy[i], -1.0f, 1.0f);
            float u_phys = 0.0f;
            if (!params_.reference_residual_mode) {
                u_phys = params_.gain_g0 * a;
            } else {
                const float q_ref = obs[kOffsetRefQ + i];
                const float s_pol = params_.action_scale_policy[i];
                const float base = (q_ref - default_joint_pos_policy_[i]) / s_pol;
                float base_with_vff = base;
                if (params_.vff_tau > 0.0f) {
                    const float dq_ref_next = obs[kOffsetVffDqScaled + i] * 10.0f;
                    base_with_vff += params_.vff_tau * dq_ref_next / s_pol;
                }
                if (!params_.has_atanh_bound) {
                    u_phys = base_with_vff + params_.gain_g0 * a;
                } else {
                    const float a_safe = std::clamp(a, -1.0f + 1e-6f, 1.0f - 1e-6f);
                    const float res = std::clamp(
                        params_.gain_g0 * std::atanh(a_safe), -params_.atanh_bound, params_.atanh_bound);
                    u_phys = base_with_vff + res;
                }
                if (params_.has_gain_max) {
                    float outer = (params_.gain_max_g1 - params_.gain_g0) * a * a * a;
                    if (params_.tracking_error_gate) {
                        const float err = std::fabs(obs[kOffsetNewestQRel + i] / s_pol - base);
                        outer *= std::clamp(err / params_.gain_g0, 0.0f, 1.0f);
                    }
                    u_phys += outer;
                }
            }
            if (!std::isfinite(u_phys)) {
                out.finite_ok = false;
                out.safety_fault = true;
                out.fault_joint = static_cast<int>(i);
                return out;
            }
            out.physical_action_policy[i] = u_phys;
            out.clipped_physical_action_policy[i] =
                std::clamp(u_phys, -params_.action_clip_value, params_.action_clip_value);
        }

        std::array<float, kNumJoints> q_raw_sdk{};
        for (size_t j = 0; j < kNumJoints; ++j) {
            const float u_sdk = out.clipped_physical_action_policy[kJointToPolicy[j]];
            q_raw_sdk[j] = params_.default_joint_pos_sdk[j] + action_scale_sdk_[j] * u_sdk;
        }

        const SafeTargetResult safe =
            clamp_and_verify_target_sdk(q_raw_sdk, current_joint_pos_sdk, current_joint_vel_sdk);
        if (!safe.ok) {
            out.finite_ok = false;
            out.safety_fault = true;
            out.fault_joint = safe.fault_joint;
            return out;
        }

        out.joint_pos_target_sdk = safe.joint_pos_target_sdk;
        out.estimated_torque_sdk = safe.estimated_torque_sdk;
        out.safety_clamped = safe.safety_clamped;
        for (size_t i = 0; i < kNumJoints; ++i) {
            out.joint_pos_target_policy[i] = out.joint_pos_target_sdk[kJointIdsMap[i]];
        }

        // CRITICAL: sonic_last_action history stores the executed clipped physical action in [-20, 20],
        // NOT raw normalized ONNX output a in [-1, 1]. When safety clamping altered the motor target,
        // project the post-guard target back to physical action coordinates so the policy's history
        // matches what was actually commanded on the actuators (preserving exact u_clip when unclamped).
        if (out.safety_clamped) {
            for (size_t i = 0; i < kNumJoints; ++i) {
                const float s_pol = params_.action_scale_policy[i];
                if (std::isfinite(s_pol) && std::fabs(s_pol) > 1e-12f) {
                    const float u_exec =
                        (out.joint_pos_target_policy[i] - default_joint_pos_policy_[i]) / s_pol;
                    out.clipped_physical_action_policy[i] =
                        std::clamp(u_exec, -params_.action_clip_value, params_.action_clip_value);
                }
            }
        }
        last_physical_action_policy_ = out.clipped_physical_action_policy;
        return out;
    }

    bool bad_orientation() const
    {
        if (!std::isfinite(last_gravity_b_[2])) {
            return true;
        }
        const float gz = std::clamp(-last_gravity_b_[2], -1.0f, 1.0f);
        return std::fabs(std::acos(gz)) > params_.bad_orientation_limit_rad;
    }

    const std::array<float, 4>& q_align() const { return q_align_; }
    const std::array<float, kNumJoints>& last_physical_action_policy() const
    {
        return last_physical_action_policy_;
    }
    const DecoderParams& params() const { return params_; }

private:
    struct SingleFrameTerms
    {
        std::array<float, 3> ang_vel{};
        std::array<float, kNumJoints> q_rel_pol{};
        std::array<float, kNumJoints> dq_rel_pol{};
        std::array<float, kNumJoints> u_clip{};
        std::array<float, 3> gravity_b{};
        std::array<float, 6> root_rot6{};
    };

    SingleFrameTerms compute_terms(
        const std::array<float, 4>& pelvis_quat_wxyz,
        const std::array<float, 3>& pelvis_ang_vel_b,
        const std::array<float, kNumJoints>& joint_pos_sdk,
        const std::array<float, kNumJoints>& joint_vel_sdk,
        const std::array<float, 4>& ref_quat_wxyz) const
    {
        SingleFrameTerms t{};
        t.ang_vel = pelvis_ang_vel_b;
        for (size_t i = 0; i < kNumJoints; ++i) {
            const int sdk_id = kJointIdsMap[i];
            t.q_rel_pol[i] = joint_pos_sdk[sdk_id] - params_.default_joint_pos_sdk[sdk_id];
            t.dq_rel_pol[i] = joint_vel_sdk[sdk_id];
            t.u_clip[i] = std::clamp(
                last_physical_action_policy_[i], -params_.action_clip_value, params_.action_clip_value);
        }
        t.gravity_b = quat_apply_inverse(pelvis_quat_wxyz, {0.0f, 0.0f, -1.0f});
        const auto q_ref_aligned =
            params_.enable_yaw_alignment ? quat_mul(q_align_, ref_quat_wxyz) : ref_quat_wxyz;
        t.root_rot6 = quat_to_rot6(quat_mul(quat_conjugate(pelvis_quat_wxyz), q_ref_aligned));
        return t;
    }

    void assemble_obs(const MotionFrameView& ref_frame, std::array<float, kActorObsDim>& out_obs) const
    {
        float* ptr = out_obs.data();
        hist_ang_vel_.write_chronological(ptr);      ptr += 30;
        hist_joint_pos_.write_chronological(ptr);    ptr += 290;
        hist_joint_vel_.write_chronological(ptr);    ptr += 290;
        hist_actions_.write_chronological(ptr);      ptr += 290;
        hist_gravity_.write_chronological(ptr);      ptr += 30;
        hist_root_rot_.write_chronological(ptr);     ptr += 60;
        std::copy(ref_frame.q_ref_policy, ref_frame.q_ref_policy + kNumJoints, ptr);
        ptr += kNumJoints;
        std::copy(ref_frame.goal_vec, ref_frame.goal_vec + kGoalDim, ptr);
    }

    DecoderParams params_;
    std::array<float, kNumJoints> default_joint_pos_policy_{};
    std::array<float, kNumJoints> action_scale_sdk_{};
    std::array<float, kNumJoints> last_physical_action_policy_{};
    std::array<float, 4> q_align_{1.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 3> last_gravity_b_{0.0f, 0.0f, -1.0f};
    bool initialized_ = false;

    RingHistoryBuffer<3, kHistoryLength> hist_ang_vel_;
    RingHistoryBuffer<kNumJoints, kHistoryLength> hist_joint_pos_;
    RingHistoryBuffer<kNumJoints, kHistoryLength> hist_joint_vel_;
    RingHistoryBuffer<kNumJoints, kHistoryLength> hist_actions_;
    RingHistoryBuffer<3, kHistoryLength> hist_gravity_;
    RingHistoryBuffer<6, kHistoryLength> hist_root_rot_;
};

// ---------------------------------------------------------------------------
// Pre-allocated 50 Hz Onboard Telemetry Logger (zero disk I/O in RT loop)
// ---------------------------------------------------------------------------

struct TelemetryRow
{
    double t = 0.0;
    std::array<float, kNumJoints> q{};
    std::array<float, kNumJoints> dq{};
    std::array<float, kNumJoints> q_ref{};
    std::array<float, kNumJoints> dq_ref{};
    std::array<float, kNumJoints> tau_est{};
    std::array<float, 3> imu_rpy{};
    std::array<float, 3> imu_gyro{};
    std::array<float, kNumJoints> action{};
    float infer_ms = 0.0f;
};

class TelemetryLogger
{
public:
    void reserve(size_t max_rows)
    {
        rows_.clear();
        rows_.reserve(max_rows);
    }

    void append(const TelemetryRow& row)
    {
        if (rows_.size() < rows_.capacity()) {
            rows_.push_back(row);
        }
    }

    bool flush_csv(const std::string& path) const
    {
        std::ofstream ofs(path);
        if (!ofs.is_open()) return false;
        ofs << "t";
        auto write_hdr = [&](const char* prefix, size_t n) {
            for (size_t i = 0; i < n; ++i) ofs << "," << prefix << "_" << i;
        };
        write_hdr("q", kNumJoints);
        write_hdr("dq", kNumJoints);
        write_hdr("q_ref", kNumJoints);
        write_hdr("dq_ref", kNumJoints);
        write_hdr("tau_est", kNumJoints);
        write_hdr("imu_rpy", 3);
        write_hdr("imu_gyro", 3);
        write_hdr("action", kNumJoints);
        ofs << ",infer_ms\n";

        ofs << std::fixed << std::setprecision(6);
        for (const auto& r : rows_) {
            ofs << r.t;
            auto write_arr = [&](const auto& arr) {
                for (float v : arr) ofs << "," << v;
            };
            write_arr(r.q);
            write_arr(r.dq);
            write_arr(r.q_ref);
            write_arr(r.dq_ref);
            write_arr(r.tau_est);
            write_arr(r.imu_rpy);
            write_arr(r.imu_gyro);
            write_arr(r.action);
            ofs << "," << r.infer_ms << "\n";
        }
        return ofs.good();
    }

    size_t size() const { return rows_.size(); }

private:
    std::vector<TelemetryRow> rows_;
};

}  // namespace flashmimic
