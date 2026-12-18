"""Canonical Unitree G1 29-DoF joint, body, keypoint, and contact-support constants."""

from __future__ import annotations

import numpy as np

# Canonical Unitree G1 29-DoF SDK / MJCF joint order.
G1_JOINT_ORDER: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)
SONIC_JOINT_ORDER = G1_JOINT_ORDER

# Canonical 14 tracked bodies.
TRACKED_BODY_ORDER: tuple[str, ...] = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)

# Ground contact-support layout (18 support bodies against floor geom) for asymmetric CSH critic.
GROUND_GEOM_NAMES: tuple[str, ...] = ("floor",)
GROUND_SUPPORT_BODY_NAMES: tuple[str, ...] = (
    "pelvis",
    "left_hip_roll_link",
    "left_hip_yaw_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_hip_yaw_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_yaw_link",
    "left_elbow_link",
    "left_wrist_pitch_link",
    "left_wrist_yaw_link",
    "right_shoulder_yaw_link",
    "right_elbow_link",
    "right_wrist_pitch_link",
    "right_wrist_yaw_link",
)


def support_feature_groups(include_log_force: bool) -> int:
    return 3 if include_log_force else 2


# Multiscale keypoint & limb reward geometry constants.
SONIC_VR_POINT_BODY_NAMES: tuple[str, ...] = (
    "torso_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
)
SONIC_VR_POINT_OFFSETS = np.asarray(
    ((0.0, 0.0, 0.5), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    dtype=np.float32,
)
SONIC_VR_POINT_OFFSETS.setflags(write=False)

SONIC_WHOLEBODY_5POINT_BODY_NAMES: tuple[str, ...] = (
    "torso_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
)
SONIC_WHOLEBODY_5POINT_OFFSETS = np.asarray(
    (
        (0.0, 0.0, 0.5),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
    ),
    dtype=np.float32,
)
SONIC_WHOLEBODY_5POINT_OFFSETS.setflags(write=False)

SONIC_WHOLEBODY_7POINT_BODY_NAMES: tuple[str, ...] = (
    "torso_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
    "left_knee_link",
    "right_knee_link",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
)
SONIC_WHOLEBODY_7POINT_OFFSETS = np.asarray(
    (
        (0.0, 0.0, 0.5),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
    ),
    dtype=np.float32,
)
SONIC_WHOLEBODY_7POINT_OFFSETS.setflags(write=False)

SONIC_WHOLEBODY_7POINT_DISTAL_MASK: tuple[bool, ...] = (
    False,  # torso_link (virtual head point)
    True,   # left_wrist_yaw_link
    True,   # right_wrist_yaw_link
    False,  # left_knee_link
    False,  # right_knee_link
    True,   # left_ankle_roll_link
    True,   # right_ankle_roll_link
)

SONIC_WHOLEBODY_14BODY_BODY_NAMES: tuple[str, ...] = (
    "torso_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
    "left_knee_link",
    "right_knee_link",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "right_shoulder_roll_link",
    "left_elbow_link",
    "right_elbow_link",
    "left_hip_roll_link",
    "right_hip_roll_link",
)
SONIC_WHOLEBODY_14BODY_OFFSETS = np.asarray(
    ((0.0, 0.0, 0.5),) + ((0.0, 0.0, 0.0),) * 13,
    dtype=np.float32,
)
SONIC_WHOLEBODY_14BODY_OFFSETS.setflags(write=False)

_RAW_14BODY_WEIGHTS = np.asarray((1.0,) * 7 + (0.5,) * 7, dtype=np.float32)
SONIC_WHOLEBODY_14BODY_WEIGHTS = (_RAW_14BODY_WEIGHTS / _RAW_14BODY_WEIGHTS.sum()).astype(
    np.float32
)
SONIC_WHOLEBODY_14BODY_WEIGHTS.setflags(write=False)

SONIC_FOOT_BODY_NAMES: tuple[str, ...] = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
)
SONIC_KNEE_BODY_NAMES: tuple[str, ...] = (
    "left_knee_link",
    "right_knee_link",
)
SONIC_LIMB_SEGMENT_PAIRS: tuple[tuple[str, str], ...] = (
    ("left_knee_link", "left_ankle_roll_link"),
    ("right_knee_link", "right_ankle_roll_link"),
    ("left_elbow_link", "left_wrist_yaw_link"),
    ("right_elbow_link", "right_wrist_yaw_link"),
)
SONIC_ANKLE_JOINT_NAMES: tuple[str, ...] = (
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
)

# Observation VR/tokenizer offsets (used by optional tokenizer compatibility path).
SONIC_VR_BODY_OFFSETS = np.asarray(
    ((0.18, -0.025, 0.0), (0.18, 0.025, 0.0), (0.0, 0.0, 0.35)),
    dtype=np.float32,
)
SONIC_VR_BODY_OFFSETS.setflags(write=False)
