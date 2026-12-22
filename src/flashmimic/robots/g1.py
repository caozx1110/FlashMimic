"""G1 release layout and canonical training actuator scales (policy order)."""
import math

import numpy as np

from .base import RobotSpec

SONIC_JOINT_ORDER: tuple[str, ...] = (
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

SONIC_POLICY_JOINT_ORDER: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "waist_yaw_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "waist_roll_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "waist_pitch_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
)


def sonic_action_scale() -> np.ndarray:
    """Return fixed release action scales in ``SONIC_POLICY_JOINT_ORDER``.

    IsaacLab's implicit actuators use ``0.25 * effort_limit / stiffness``.
    The release's canonical actuator choices are explicit here rather than inferred
    from the XML, so construction is backend-independent and control steps do
    not inspect assets or model metadata.
    """

    natural_frequency = 10.0 * 2.0 * math.pi
    stiffness_5020 = 0.003609725 * natural_frequency**2
    stiffness_7520_14 = 0.010177520 * natural_frequency**2
    stiffness_7520_22 = 0.025101925 * natural_frequency**2
    stiffness_4010 = 0.00425 * natural_frequency**2
    values: dict[str, float] = {}
    for side in ("left", "right"):
        values[f"{side}_hip_pitch_joint"] = 0.25 * 139.0 / stiffness_7520_22
        values[f"{side}_hip_roll_joint"] = 0.25 * 139.0 / stiffness_7520_22
        values[f"{side}_hip_yaw_joint"] = 0.25 * 88.0 / stiffness_7520_14
        values[f"{side}_knee_joint"] = 0.25 * 139.0 / stiffness_7520_22
        values[f"{side}_ankle_pitch_joint"] = 0.25 * 50.0 / (2.0 * stiffness_5020)
        values[f"{side}_ankle_roll_joint"] = 0.25 * 50.0 / (2.0 * stiffness_5020)
        values[f"{side}_shoulder_pitch_joint"] = 0.25 * 25.0 / stiffness_5020
        values[f"{side}_shoulder_roll_joint"] = 0.25 * 25.0 / stiffness_5020
        values[f"{side}_shoulder_yaw_joint"] = 0.25 * 25.0 / stiffness_5020
        values[f"{side}_elbow_joint"] = 0.25 * 25.0 / stiffness_5020
        values[f"{side}_wrist_roll_joint"] = 0.25 * 25.0 / stiffness_5020
        values[f"{side}_wrist_pitch_joint"] = 0.25 * 5.0 / stiffness_4010
        values[f"{side}_wrist_yaw_joint"] = 0.25 * 5.0 / stiffness_4010
    values["waist_yaw_joint"] = 0.25 * 88.0 / stiffness_7520_14
    values["waist_roll_joint"] = 0.25 * 50.0 / (2.0 * stiffness_5020)
    values["waist_pitch_joint"] = 0.25 * 50.0 / (2.0 * stiffness_5020)
    return np.asarray([values[name] for name in SONIC_POLICY_JOINT_ORDER], dtype=np.float32)


def _other(name):
    return name.replace("left_", "right_") if name.startswith("left_") else name.replace("right_", "left_")


# Physical joint limits from g1_sonic.xml in SONIC_POLICY_JOINT_ORDER (rad).
SONIC_POLICY_JOINT_LIMITS: tuple[tuple[float, float], ...] = (
    (-2.5307, 2.8798),    # left_hip_pitch_joint
    (-2.5307, 2.8798),    # right_hip_pitch_joint
    (-2.618, 2.618),      # waist_yaw_joint
    (-0.5236, 2.9671),    # left_hip_roll_joint
    (-2.9671, 0.5236),    # right_hip_roll_joint
    (-0.52, 0.52),        # waist_roll_joint
    (-2.7576, 2.7576),    # left_hip_yaw_joint
    (-2.7576, 2.7576),    # right_hip_yaw_joint
    (-0.52, 0.52),        # waist_pitch_joint
    (-0.087267, 2.8798),  # left_knee_joint
    (-0.087267, 2.8798),  # right_knee_joint
    (-3.0892, 2.6704),    # left_shoulder_pitch_joint
    (-3.0892, 2.6704),    # right_shoulder_pitch_joint
    (-0.87267, 0.5236),   # left_ankle_pitch_joint
    (-0.87267, 0.5236),   # right_ankle_pitch_joint
    (-1.5882, 2.2515),    # left_shoulder_roll_joint
    (-2.2515, 1.5882),    # right_shoulder_roll_joint
    (-0.2618, 0.2618),    # left_ankle_roll_joint
    (-0.2618, 0.2618),    # right_ankle_roll_joint
    (-2.618, 2.618),      # left_shoulder_yaw_joint
    (-2.618, 2.618),      # right_shoulder_yaw_joint
    (-1.0472, 2.0944),    # left_elbow_joint
    (-1.0472, 2.0944),    # right_elbow_joint
    (-1.97222, 1.97222),  # left_wrist_roll_joint
    (-1.97222, 1.97222),  # right_wrist_roll_joint
    (-1.61443, 1.61443),  # left_wrist_pitch_joint
    (-1.61443, 1.61443),  # right_wrist_pitch_joint
    (-1.61443, 1.61443),  # left_wrist_yaw_joint
    (-1.61443, 1.61443),  # right_wrist_yaw_joint
)


G1_UPPER_BODY_JOINT_INDICES: tuple[int, ...] = tuple(
    idx
    for idx, name in enumerate(SONIC_POLICY_JOINT_ORDER)
    if any(tok in name for tok in ("shoulder", "elbow", "wrist"))
)


G1 = RobotSpec(
    "g1_29dof", SONIC_JOINT_ORDER, SONIC_POLICY_JOINT_ORDER,
    ("pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
     "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
     "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
     "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link"),
    tuple(map(float, sonic_action_scale())),
    tuple(SONIC_POLICY_JOINT_ORDER.index(_other(n)) for n in SONIC_POLICY_JOINT_ORDER),
    tuple(-1 if "roll" in n or "yaw" in n else 1 for n in SONIC_POLICY_JOINT_ORDER),
    0.55, ("torso_link", "left_wrist_yaw_link", "right_wrist_yaw_link"), (0.8, 2.5),
    joint_limits=SONIC_POLICY_JOINT_LIMITS,
    foot_bodies=("left_ankle_roll_link", "right_ankle_roll_link"),
    contact_foot_bodies=("left_ankle_roll_link", "right_ankle_roll_link"),
    knee_bodies=("left_knee_link", "right_knee_link"),
    wrist_bodies=("left_wrist_yaw_link", "right_wrist_yaw_link"),
    proximal_bodies=(
        "torso_link",
        "left_shoulder_roll_link",
        "right_shoulder_roll_link",
        "left_elbow_link",
        "right_elbow_link",
        "left_hip_roll_link",
        "right_hip_roll_link",
    ),
    ankle_joints=(
        "left_ankle_pitch_joint",
        "left_ankle_roll_joint",
        "right_ankle_pitch_joint",
        "right_ankle_roll_joint",
    ),
    limb_segment_pairs=(
        ("left_knee_link", "left_ankle_roll_link"),
        ("right_knee_link", "right_ankle_roll_link"),
        ("left_elbow_link", "left_wrist_yaw_link"),
        ("right_elbow_link", "right_wrist_yaw_link"),
    ),
    upper_body_joint_indices=G1_UPPER_BODY_JOINT_INDICES,
    head_spec=("torso_link", (0.0, 0.0, 0.5)),
    nominal_height_m=0.793,
    total_mass_kg=33.341142,
)
