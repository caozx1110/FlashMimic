#pragma once

// Zero-dependency C++17 reader for FlashMimic FBM1 50 Hz binary motion packs.
// Binary format matches deploy/flashmimic_contract.py bit-for-bit.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace flashmimic
{

constexpr uint32_t kNumJoints = 29;
constexpr uint32_t kGoalDim = 730;
constexpr uint32_t kRecordFloats = kNumJoints + kNumJoints + 4 + kGoalDim;  // 792
constexpr size_t kHeaderBytes = 64;

#pragma pack(push, 1)
struct Fbm1Header
{
    char magic[4];
    uint32_t version;
    uint32_t num_frames;
    uint32_t num_joints;
    uint32_t goal_dim;
    uint32_t record_floats;
    float fps;
    uint32_t safe_lead_in_frames;
    uint32_t flags;
    uint32_t reserved[7];
};
#pragma pack(pop)
static_assert(sizeof(Fbm1Header) == kHeaderBytes, "Fbm1Header must be exactly 64 bytes");

struct MotionFrameView
{
    const float* q_ref_policy;        // [29]
    const float* dq_ref_policy;       // [29]
    const float* root_quat_ref_wxyz;  // [4]
    const float* goal_vec;            // [730]
};

class MotionPack
{
public:
    bool load(const std::string& path, std::string* err_msg = nullptr)
    {
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs.is_open()) {
            if (err_msg) *err_msg = "Failed to open motion pack: " + path;
            return false;
        }
        const std::streamsize file_size = ifs.tellg();
        if (file_size < static_cast<std::streamsize>(kHeaderBytes)) {
            if (err_msg) *err_msg = "Motion pack file truncated (<64B): " + path;
            return false;
        }
        ifs.seekg(0, std::ios::beg);

        Fbm1Header hdr{};
        if (!ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) {
            if (err_msg) *err_msg = "Failed to read FBM1 header: " + path;
            return false;
        }
        const bool valid_magic =
            (std::memcmp(hdr.magic, "FBM1", 4) == 0) || (std::memcmp(hdr.magic, "FMM1", 4) == 0);
        if (!valid_magic || hdr.version != 1u) {
            if (err_msg) *err_msg = "Invalid motion pack magic or version in: " + path;
            return false;
        }
        if (hdr.num_frames == 0u) {
            if (err_msg) *err_msg = "Motion pack contains zero frames: " + path;
            return false;
        }
        if (!std::isfinite(hdr.fps) || hdr.fps <= 0.0f) {
            if (err_msg) *err_msg = "Motion pack has non-positive or non-finite fps: " + path;
            return false;
        }
        if (hdr.num_joints != kNumJoints || hdr.goal_dim != kGoalDim || hdr.record_floats != kRecordFloats) {
            if (err_msg) *err_msg = "Unexpected FBM1 geometry in: " + path;
            return false;
        }
        const uint64_t expected_bytes =
            static_cast<uint64_t>(kHeaderBytes) +
            static_cast<uint64_t>(hdr.num_frames) * static_cast<uint64_t>(hdr.record_floats) * sizeof(float);
        if (static_cast<uint64_t>(file_size) != expected_bytes) {
            if (err_msg) *err_msg = "FBM1 payload byte-length mismatch in: " + path;
            return false;
        }

        std::vector<float> payload(static_cast<size_t>(hdr.num_frames) * kRecordFloats);
        if (!ifs.read(reinterpret_cast<char*>(payload.data()),
                      static_cast<std::streamsize>(payload.size() * sizeof(float)))) {
            if (err_msg) *err_msg = "Failed to read FBM1 float32 payload: " + path;
            return false;
        }
        for (size_t idx = 0; idx < payload.size(); ++idx) {
            if (!std::isfinite(payload[idx])) {
                if (err_msg) {
                    *err_msg = "FBM1 payload contains non-finite float at index " +
                               std::to_string(idx) + " in: " + path;
                }
                return false;
            }
        }

        data_ = std::move(payload);
        num_frames_ = hdr.num_frames;
        fps_ = hdr.fps;
        safe_lead_in_frames_ = hdr.safe_lead_in_frames;
        return true;
    }

    MotionFrameView frame(uint32_t idx) const
    {
        if (num_frames_ == 0) {
            throw std::runtime_error("MotionPack is empty");
        }
        const uint32_t clamped = std::min(idx, num_frames_ - 1u);
        const float* base = data_.data() + static_cast<size_t>(clamped) * kRecordFloats;
        return MotionFrameView{
            base,
            base + kNumJoints,
            base + 2 * kNumJoints,
            base + 2 * kNumJoints + 4,
        };
    }

    uint32_t num_frames() const { return num_frames_; }
    float fps() const { return fps_; }
    float duration_s() const { return fps_ > 0.0f ? static_cast<float>(num_frames_) / fps_ : 0.0f; }
    uint32_t safe_lead_in_frames() const { return safe_lead_in_frames_; }

private:
    uint32_t num_frames_ = 0;
    float fps_ = 50.0f;
    uint32_t safe_lead_in_frames_ = 50;
    std::vector<float> data_;
};

}  // namespace flashmimic
