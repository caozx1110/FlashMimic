"""Shared ground contact-support layout constants for the asymmetric CSH critic.

Canonical robot joint and body orders live in ``flashmimic.robots``.
"""

from __future__ import annotations

# Ground contact-support layout (18 Unitree G1 support bodies against floor geom)
# for the asymmetric CSH critic.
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
    """Return per-support-body feature group count (3 with log-force, else 2)."""
    return 3 if include_log_force else 2
