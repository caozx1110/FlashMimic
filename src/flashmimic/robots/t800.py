"""EngineAI serial T800 (tracking_t800), native SDK joint order."""
from .base import RobotSpec

JOINTS = (
    "J00_HIP_PITCH_L",
    "J01_HIP_ROLL_L",
    "J02_HIP_YAW_L",
    "J03_KNEE_PITCH_L",
    "J04_ANKLE_PITCH_L",
    "J05_ANKLE_ROLL_L",
    "J06_HIP_PITCH_R",
    "J07_HIP_ROLL_R",
    "J08_HIP_YAW_R",
    "J09_KNEE_PITCH_R",
    "J10_ANKLE_PITCH_R",
    "J11_ANKLE_ROLL_R",
    "J12_TORSO_YAW",
    "J13_SHOULDER_PITCH_L",
    "J14_SHOULDER_ROLL_L",
    "J15_SHOULDER_YAW_L",
    "J16_ELBOW_PITCH_L",
    "J17_ELBOW_YAW_L",
    "J18_SHOULDER_PITCH_R",
    "J19_SHOULDER_ROLL_R",
    "J20_SHOULDER_YAW_R",
    "J21_ELBOW_PITCH_R",
    "J22_ELBOW_YAW_R",
    "J23_HEAD_PITCH",
    "J24_HEAD_YAW",
)
KP = (180, 100, 100, 180, 40, 40) * 2 + (100,) + (50,) * 12
KD = (5, 3, 3, 5, 2, 2) * 2 + (3,) + (0.3,) * 12
EFFORTS = (394.25, 370, 222, 394.25, 160, 160) * 2 + (222,) + (160, 160, 160, 160, 52) * 2 + (52, 52)
# Physical joint limits from t800_sonic.xml in native SDK / policy order (rad).
JOINT_LIMITS: tuple[tuple[float, float], ...] = (
    (-3.316, 2.269),      # J00_HIP_PITCH_L
    (-1.082, 2.059),      # J01_HIP_ROLL_L
    (-1.42245, 3.60228),  # J02_HIP_YAW_L
    (-0.261667, 2.355),   # J03_KNEE_PITCH_L
    (-0.68068, 0.68068),  # J04_ANKLE_PITCH_L
    (-0.3491, 0.1745),    # J05_ANKLE_ROLL_L
    (-3.316, 2.269),      # J06_HIP_PITCH_R
    (-2.059, 1.082),      # J07_HIP_ROLL_R
    (-3.60228, 1.42245),  # J08_HIP_YAW_R
    (-0.261667, 2.355),   # J09_KNEE_PITCH_R
    (-0.68068, 0.68068),  # J10_ANKLE_PITCH_R
    (-0.1745, 0.3491),    # J11_ANKLE_ROLL_R
    (-4.381, 1.2392),     # J12_TORSO_YAW (mirror-asymmetric -> symmetric sub-range [-1.2392, +1.2392])
    (-2.967, 2.793),      # J13_SHOULDER_PITCH_L
    (-0.384, 2.443),      # J14_SHOULDER_ROLL_L
    (-2.618, 2.618),      # J15_SHOULDER_YAW_L
    (-2.286, 0.262),      # J16_ELBOW_PITCH_L
    (-2.618, 2.618),      # J17_ELBOW_YAW_L
    (-2.967, 2.793),      # J18_SHOULDER_PITCH_R
    (-2.443, 0.384),      # J19_SHOULDER_ROLL_R
    (-2.618, 2.618),      # J20_SHOULDER_YAW_R
    (-2.286, 0.262),      # J21_ELBOW_PITCH_R
    (-2.618, 2.618),      # J22_ELBOW_YAW_R
    (-0.523, 0.523),      # J23_HEAD_PITCH
    (-1.222, 1.222),      # J24_HEAD_YAW
)
# Head collision sphere center relative to tracked torso/chest body LINK_WAIST_YAW
# from t800_sonic.xml: LINK_HEAD_PITCH (-0.0113, 0, 0.38604) + LINK_HEAD_YAW (0, 0, 0.040199)
# + collision_head (0.018, 0, 0.08) = (0.0067, 0.0, 0.506239) m (y=0 preserves mirror invariance).
T800_HEAD_OFFSET_IN_CHEST: tuple[float, float, float] = (0.0067, 0.0, 0.506239)

T800 = RobotSpec(
    "engineai_t800_25dof", JOINTS, JOINTS,
    ("LINK_BASE", "LINK_HIP_ROLL_L", "LINK_KNEE_PITCH_L", "LINK_ANKLE_ROLL_L",
     "LINK_HIP_ROLL_R", "LINK_KNEE_PITCH_R", "LINK_ANKLE_ROLL_R", "LINK_WAIST_YAW",
     "LINK_SHOULDER_ROLL_L", "LINK_ELBOW_PITCH_L", "LINK_WRIST_END_L",
     "LINK_SHOULDER_ROLL_R", "LINK_ELBOW_PITCH_R", "LINK_WRIST_END_R"),
    tuple(0.25 * t / k for t, k in zip(EFFORTS, KP, strict=True)),
    (*range(6, 12), *range(6), 12, *range(18, 23), *range(13, 18), 23, 24),
    tuple(1 if "PITCH" in n else -1 for n in JOINTS),
    0.72, ("LINK_WAIST_YAW", "LINK_ELBOW_YAW_L", "LINK_ELBOW_YAW_R"), (0.8, 1.5),
    KP, KD, EFFORTS, (12, -4.381, 1.2392),
    joint_limits=JOINT_LIMITS,
    foot_bodies=("LINK_ANKLE_ROLL_L", "LINK_ANKLE_ROLL_R"),
    contact_foot_bodies=("LINK_FOOT_L", "LINK_FOOT_R"),
    knee_bodies=("LINK_KNEE_PITCH_L", "LINK_KNEE_PITCH_R"),
    wrist_bodies=("LINK_WRIST_END_L", "LINK_WRIST_END_R"),
    proximal_bodies=(
        "LINK_WAIST_YAW",
        "LINK_SHOULDER_ROLL_L",
        "LINK_SHOULDER_ROLL_R",
        "LINK_ELBOW_PITCH_L",
        "LINK_ELBOW_PITCH_R",
        "LINK_HIP_ROLL_L",
        "LINK_HIP_ROLL_R",
    ),
    ankle_joints=(
        "J04_ANKLE_PITCH_L",
        "J05_ANKLE_ROLL_L",
        "J10_ANKLE_PITCH_R",
        "J11_ANKLE_ROLL_R",
    ),
    limb_segment_pairs=(
        ("LINK_KNEE_PITCH_L", "LINK_ANKLE_ROLL_L"),
        ("LINK_KNEE_PITCH_R", "LINK_ANKLE_ROLL_R"),
        ("LINK_ELBOW_PITCH_L", "LINK_WRIST_END_L"),
        ("LINK_ELBOW_PITCH_R", "LINK_WRIST_END_R"),
    ),
    upper_body_joint_indices=tuple(range(13, 25)),
    head_spec=("LINK_WAIST_YAW", T800_HEAD_OFFSET_IN_CHEST),
    nominal_height_m=1.0201,
    total_mass_kg=84.91746,
)
