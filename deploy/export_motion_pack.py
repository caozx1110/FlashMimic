#!/usr/bin/env python3
"""Export curated 50 Hz Unitree G1 real-robot motion packs (.npz + C++ FBM1 .bin + manifest.json).

Zero-dependency (NumPy only): reads LAFAN1 / BONES-SEED motion manifests,
reorders joints into canonical SDK & policy order, precomputes 730D SuperMimic
lookahead goals, builds a 45 s continuous multi-motion medley with yaw-continuous
cosine-eased transitions, and emits safe neutral-stance lead-in metadata.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from collections.abc import Sequence
from pathlib import Path
import sys
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from flashmimic_contract import (  # noqa: E402
    POLICY_TO_JOINT_ARR,
    SONIC_DEFAULT_JOINT_POS_SDK,
    SONIC_JOINT_ORDER,
    SONIC_POLICY_JOINT_ORDER,
    compute_supermimic_goal_sequence,
    extract_future_frame_offsets,
    quat_apply,
    quat_conjugate,
    quat_mul,
    quat_normalize,
    quat_to_rpy_xyz,
    write_motion_pack_bin,
    yaw_only_quat,
)


LEAD_IN_MAX_VEL_RAD_S = 0.8
LEAD_IN_MIN_FRAMES = 50


def compute_cosine_lead_in_frames(
    q_start_sdk: np.ndarray,
    q_target_sdk: np.ndarray,
    fps: float,
    *,
    max_vel_rad_s: float = LEAD_IN_MAX_VEL_RAD_S,
    min_frames: int = LEAD_IN_MIN_FRAMES,
) -> int:
    """Return minimum cosine lead-in frames guaranteeing peak velocity <= max_vel_rad_s.

    For cosine ease alpha(u) = 0.5 * (1 - cos(pi * u)) over duration T = N / fps,
    the continuous peak velocity is (pi * |dq|_max) / (2 * T) and the exact discrete
    step peak velocity is strictly bounded above by the same quantity.
    """
    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError(f"fps must be positive finite, got {fps}")
    if not math.isfinite(max_vel_rad_s) or max_vel_rad_s <= 0.0:
        raise ValueError(f"max_vel_rad_s must be positive finite, got {max_vel_rad_s}")
    q0 = np.asarray(q_start_sdk, dtype=np.float64)
    q1 = np.asarray(q_target_sdk, dtype=np.float64)
    if not (np.isfinite(q0).all() and np.isfinite(q1).all()):
        raise ValueError("Lead-in start/target poses must be finite")
    max_delta = float(np.abs(q1 - q0).max())
    needed = int(math.ceil((math.pi * max_delta) / (2.0 * max_vel_rad_s) * fps))
    return max(int(min_frames), needed)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class ClipSpec:
    name: str
    category: str
    exp_tag: str
    safety_tier: str
    description: str
    clip_idx: int | None = None
    clip_id: str | None = None
    medley_members: tuple[int, ...] | None = None
    blend_frames: int = 75  # 1.5 s smooth neutral-stance transition at 50 Hz
    settle_frames: int = 25  # 0.5 s final settle at 50 Hz


# Curated 8-clip real-G1 verification suite covering Exp 1-4 from LAFAN40-seg10 (50 Hz).
DEFAULT_G1_SUITE: tuple[ClipSpec, ...] = (
    ClipSpec(
        name="01_walk_turn_steady",
        category="walk_turn",
        exp_tag="Exp1_Locomotion_PushAnchor",
        safety_tier="Tier1_StandardFloor",
        description="Upright steady walking with smooth 206 deg turn; Exp 1 & 3-dir push recovery anchor",
        clip_idx=638,
        clip_id="walk1_subject5_seg07",
    ),
    ClipSpec(
        name="02_walk_sharp_turn",
        category="walk_sharp_turn",
        exp_tag="Exp1_SharpTurn",
        safety_tier="Tier1_StandardFloor",
        description="Brisk walking with sharp 374 deg turn and elevated foot clearance",
        clip_idx=807,
        clip_id="walk3_subject4_seg09",
    ),
    ClipSpec(
        name="03_squat_com_shift",
        category="squat_com_shift",
        exp_tag="Exp2_DeepSquat_CoMShift",
        safety_tier="Tier2_GantryRecommended",
        description="Upright start into deep knee-flexion squat / large vertical CoM excursion (0.79m -> 0.42m -> 0.82m)",
        clip_idx=674,
        clip_id="walk2_subject1_seg17",
    ),
    ClipSpec(
        name="04_kick_single_leg_balance",
        category="single_leg_kick",
        exp_tag="Exp2_SingleLeg_HighKick",
        safety_tier="Tier2_GantryRequired",
        description="Single-leg balance with high kick (peak foot z ~0.83m; screened in native CPU MuJoCo)",
        clip_idx=240,
        clip_id="fight1_subject2_seg01",
    ),
    ClipSpec(
        name="05_dance_wholebody_coord",
        category="wholebody_dance",
        exp_tag="Exp2_WholeBody_Exp4_Smoothness",
        safety_tier="Tier1_StandardFloor",
        description="Coordinated upper/lower-body dance with gentle trunk tilt (<15 deg); Exp 4 PSD smoothness target",
        clip_idx=102,
        clip_id="dance2_subject3_seg19",
    ),
    ClipSpec(
        name="06_agile_jump_step",
        category="agile_stepping",
        exp_tag="Exp2_DynamicAgility",
        safety_tier="Tier2_GantryRecommended",
        description="Dynamic athletic stepping and vertical hop (upright start, dq_max ~9.5 rad/s)",
        clip_idx=386,
        clip_id="jumps1_subject2_seg03",
    ),
    ClipSpec(
        name="07_low_impact_recovery",
        category="low_impact_recovery",
        exp_tag="Exp3_RecoveryCandidate",
        safety_tier="Tier3_PaddedMatAndGantry",
        description="Upright-start controlled knee-drop crouch and recovery stand-up (z0=0.70m -> 0.26m -> upright, max tilt 48.4 deg)",
        clip_idx=168,
        clip_id="fallAndGetUp1_subject4_seg03",
    ),
    ClipSpec(
        name="08_medley_45s_continuous",
        category="long_horizon_medley",
        exp_tag="Exp3_Continuous45s_MultiMotion",
        safety_tier="Tier2_GantryRecommended",
        description="45.0 s (2250-frame) continuous multi-motion medley: walk -> dance -> squat/CoM shift -> agile step with 1.5 s yaw-aligned blends",
        medley_members=(638, 102, 674, 386),
        blend_frames=75,
        settle_frames=25,
    ),
)


def _quat_slerp_single(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    a = quat_normalize(q0)
    b = quat_normalize(q1)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9999:
        return quat_normalize((1.0 - alpha) * a + alpha * b)
    theta_0 = math.acos(max(-1.0, min(1.0, dot)))
    sin_theta_0 = math.sin(theta_0)
    s0 = math.sin((1.0 - alpha) * theta_0) / sin_theta_0
    s1 = math.sin(alpha * theta_0) / sin_theta_0
    return quat_normalize(s0 * a + s1 * b)


def _ensure_quat_continuity(quats: np.ndarray) -> np.ndarray:
    out = quat_normalize(quats).copy()
    for t in range(1, out.shape[0]):
        if float(np.dot(out[t - 1], out[t])) < 0.0:
            out[t] = -out[t]
    return out


def _quat_ang_vel_world(quats_wxyz: np.ndarray, dt: float) -> np.ndarray:
    """Compute world-frame angular velocity from unit quaternion sequence (wxyz)."""
    q = _ensure_quat_continuity(quats_wxyz)
    n = q.shape[0]
    omega = np.zeros((n, 3), dtype=np.float32)
    for t in range(n - 1):
        # q_{t+1} = exp(0.5 * dt * omega_w) * q_t  =>  dq = q_{t+1} * conj(q_t)
        dq = quat_mul(q[t + 1], quat_conjugate(q[t]))
        if dq[0] < 0.0:
            dq = -dq
        v = dq[1:4]
        v_norm = float(np.linalg.norm(v))
        if v_norm > 1e-8:
            angle = 2.0 * math.atan2(v_norm, float(dq[0]))
            omega[t] = (angle / dt) * (v / v_norm)
    if n > 1:
        omega[-1] = omega[-2]
    return omega


def _load_manifest_clip(manifest: dict[str, Any], manifest_dir: Path, clip_idx: int) -> dict[str, Any]:
    clip_meta = manifest["clips"][clip_idx]
    joint_order = list(manifest["joint_order"])
    body_order = list(manifest["body_order"])
    if set(joint_order) != set(SONIC_JOINT_ORDER):
        raise ValueError(f"Manifest joint_order mismatch: {joint_order}")
    joint_perm = np.asarray([joint_order.index(name) for name in SONIC_JOINT_ORDER], dtype=np.int64)
    pelvis_idx = body_order.index("pelvis")

    clip_path = manifest_dir / clip_meta["path"]
    with np.load(clip_path, allow_pickle=False) as arc:
        q_sdk = np.asarray(arc["joint_pos"], dtype=np.float32)[:, joint_perm]
        dq_sdk = np.asarray(arc["joint_vel"], dtype=np.float32)[:, joint_perm]
        root_pos = np.asarray(arc["body_pos_w"], dtype=np.float32)[:, pelvis_idx, :]
        root_quat = _ensure_quat_continuity(np.asarray(arc["body_quat_w"], dtype=np.float32)[:, pelvis_idx, :])
        root_lin_vel = np.asarray(arc["body_lin_vel_w"], dtype=np.float32)[:, pelvis_idx, :]
        root_ang_vel = np.asarray(arc["body_ang_vel_w"], dtype=np.float32)[:, pelvis_idx, :]

    return {
        "clip_idx": int(clip_idx),
        "clip_id": str(clip_meta.get("id", f"clip_{clip_idx:04d}")),
        "source_path": str(clip_path.resolve()),
        "source_sha256": str(clip_meta.get("sha256") or sha256_file(clip_path)),
        "fps": float(clip_meta["fps"]),
        "q_sdk": q_sdk,
        "dq_sdk": dq_sdk,
        "root_pos": root_pos,
        "root_quat": root_quat,
        "root_lin_vel": root_lin_vel,
        "root_ang_vel": root_ang_vel,
    }


def _build_stitched_medley(
    manifest: dict[str, Any],
    manifest_dir: Path,
    member_indices: tuple[int, ...],
    *,
    blend_frames: int,
    settle_frames: int,
) -> dict[str, Any]:
    """Stitch multiple clips with yaw-continuous XY anchoring & minimum-jerk cosine transitions."""
    members = [_load_manifest_clip(manifest, manifest_dir, idx) for idx in member_indices]
    fps = members[0]["fps"]
    dt = 1.0 / fps

    q_chunks: list[np.ndarray] = []
    pos_chunks: list[np.ndarray] = []
    quat_chunks: list[np.ndarray] = []

    for seg_i, seg in enumerate(members):
        if seg_i == 0:
            q_seg = seg["q_sdk"].copy()
            pos_seg = seg["root_pos"].copy()
            quat_seg = seg["root_quat"].copy()
            q_chunks.append(q_seg)
            pos_chunks.append(pos_seg)
            quat_chunks.append(quat_seg)
            continue

        prev_q = q_chunks[-1][-1]
        prev_pos = pos_chunks[-1][-1]
        prev_quat = quat_chunks[-1][-1]

        # Align incoming clip's initial yaw & horizontal XY to the previous segment's end pose.
        q_align = quat_mul(yaw_only_quat(prev_quat), quat_conjugate(yaw_only_quat(seg["root_quat"][0])))
        q_align_b = np.broadcast_to(q_align, seg["root_quat"].shape)
        rel_pos = seg["root_pos"] - seg["root_pos"][0:1]
        pos_aligned = quat_apply(q_align_b, rel_pos)
        pos_aligned[:, 0] += prev_pos[0]
        pos_aligned[:, 1] += prev_pos[1]
        pos_aligned[:, 2] = seg["root_pos"][:, 2]
        quat_aligned = _ensure_quat_continuity(quat_mul(q_align_b, seg["root_quat"]))

        next_q = seg["q_sdk"][0]
        next_pos = pos_aligned[0]
        next_quat = quat_aligned[0]

        # Cosine-eased (C1 zero-endpoint-velocity) transition via neutral stand midpoint.
        mid_q = SONIC_DEFAULT_JOINT_POS_SDK.copy()
        mid_pos = np.asarray([prev_pos[0], prev_pos[1], 0.754], dtype=np.float32)
        mid_quat = yaw_only_quat(prev_quat)

        half_n = blend_frames // 2
        rem_n = blend_frames - half_n
        b_q = np.empty((blend_frames, 29), dtype=np.float32)
        b_pos = np.empty((blend_frames, 3), dtype=np.float32)
        b_quat = np.empty((blend_frames, 4), dtype=np.float32)

        for k in range(half_n):
            u = (k + 1) / (half_n + 1)
            s = 0.5 * (1.0 - math.cos(math.pi * u))
            b_q[k] = (1.0 - s) * prev_q + s * mid_q
            b_pos[k] = (1.0 - s) * prev_pos + s * mid_pos
            b_quat[k] = _quat_slerp_single(prev_quat, mid_quat, s)
        for k in range(rem_n):
            u = (k + 1) / (rem_n + 1)
            s = 0.5 * (1.0 - math.cos(math.pi * u))
            b_q[half_n + k] = (1.0 - s) * mid_q + s * next_q
            b_pos[half_n + k] = (1.0 - s) * mid_pos + s * next_pos
            b_quat[half_n + k] = _quat_slerp_single(mid_quat, next_quat, s)

        q_chunks.extend([b_q, seg["q_sdk"].copy()])
        pos_chunks.extend([b_pos, pos_aligned])
        quat_chunks.extend([b_quat, quat_aligned])

    if settle_frames > 0:
        end_q = q_chunks[-1][-1]
        end_pos = pos_chunks[-1][-1]
        end_quat = quat_chunks[-1][-1]
        target_pos = np.asarray([end_pos[0], end_pos[1], 0.754], dtype=np.float32)
        target_quat = yaw_only_quat(end_quat)
        s_q = np.empty((settle_frames, 29), dtype=np.float32)
        s_pos = np.empty((settle_frames, 3), dtype=np.float32)
        s_quat = np.empty((settle_frames, 4), dtype=np.float32)
        for k in range(settle_frames):
            u = (k + 1) / settle_frames
            s = 0.5 * (1.0 - math.cos(math.pi * u))
            s_q[k] = (1.0 - s) * end_q + s * SONIC_DEFAULT_JOINT_POS_SDK
            s_pos[k] = (1.0 - s) * end_pos + s * target_pos
            s_quat[k] = _quat_slerp_single(end_quat, target_quat, s)
        q_chunks.append(s_q)
        pos_chunks.append(s_pos)
        quat_chunks.append(s_quat)

    q_all = np.concatenate(q_chunks, axis=0).astype(np.float32)
    pos_all = np.concatenate(pos_chunks, axis=0).astype(np.float32)
    quat_all = _ensure_quat_continuity(np.concatenate(quat_chunks, axis=0))

    # Recompute exact velocities using central/forward differences so stitched transitions are smooth.
    dq_all = np.gradient(q_all, dt, axis=0).astype(np.float32)
    lin_vel_all = np.gradient(pos_all, dt, axis=0).astype(np.float32)
    ang_vel_all = _quat_ang_vel_world(quat_all, dt).astype(np.float32)

    return {
        "clip_idx": list(member_indices),
        "clip_id": "+".join(m["clip_id"] for m in members),
        "source_path": [m["source_path"] for m in members],
        "source_sha256": [m["source_sha256"] for m in members],
        "fps": fps,
        "q_sdk": q_all,
        "dq_sdk": dq_all,
        "root_pos": pos_all,
        "root_quat": quat_all,
        "root_lin_vel": lin_vel_all,
        "root_ang_vel": ang_vel_all,
    }


def _export_single_pack(
    spec: ClipSpec,
    data: dict[str, Any],
    output_dir: Path,
    *,
    future_frame_offsets: Sequence[int] | None = None,
) -> dict[str, Any]:
    fps = float(data["fps"])
    if abs(fps - 50.0) > 1e-3:
        raise ValueError(f"Expected 50 Hz motion data for {spec.name}, got fps={fps}")
    offsets_used = extract_future_frame_offsets(
        {"env": {"commands": {"motion": {"params": {"future_frame_offsets": future_frame_offsets}}}}},
        fps=fps,
    )

    q_sdk = np.ascontiguousarray(data["q_sdk"], dtype=np.float32)
    dq_sdk = np.ascontiguousarray(data["dq_sdk"], dtype=np.float32)
    q_pol = np.ascontiguousarray(q_sdk[:, POLICY_TO_JOINT_ARR], dtype=np.float32)
    dq_pol = np.ascontiguousarray(dq_sdk[:, POLICY_TO_JOINT_ARR], dtype=np.float32)
    root_pos = np.ascontiguousarray(data["root_pos"], dtype=np.float32)
    root_quat = np.ascontiguousarray(data["root_quat"], dtype=np.float32)
    root_lin_vel = np.ascontiguousarray(data["root_lin_vel"], dtype=np.float32)
    root_ang_vel = np.ascontiguousarray(data["root_ang_vel"], dtype=np.float32)

    goal_vec = compute_supermimic_goal_sequence(
        root_pos,
        root_quat,
        root_lin_vel,
        root_ang_vel,
        q_pol,
        dq_pol,
        frame_step=1,
        future_frame_offsets=offsets_used,
    )

    # Safe neutral-stance cosine lead-in: enforce peak velocity (pi * |dq|_max) / (2 * T) <= 0.8 rad/s.
    delta_from_stand = np.abs(q_sdk[0] - SONIC_DEFAULT_JOINT_POS_SDK)
    max_delta_stand = float(delta_from_stand.max())
    recommended_lead_in_frames = compute_cosine_lead_in_frames(
        SONIC_DEFAULT_JOINT_POS_SDK,
        q_sdk[0],
        fps,
        max_vel_rad_s=LEAD_IN_MAX_VEL_RAD_S,
        min_frames=LEAD_IN_MIN_FRAMES,
    )
    rpy_deg = np.degrees(quat_to_rpy_xyz(root_quat))
    tilt_deg = np.degrees(
        np.arccos(np.clip(1.0 - 2.0 * (root_quat[:, 1] ** 2 + root_quat[:, 2] ** 2), -1.0, 1.0))
    )

    npz_path = output_dir / f"{spec.name}.npz"
    bin_path = output_dir / f"{spec.name}.bin"

    np.savez_compressed(
        npz_path,
        q_ref_sdk=q_sdk,
        dq_ref_sdk=dq_sdk,
        q_ref_policy=q_pol,
        dq_ref_policy=dq_pol,
        root_pos_ref=root_pos,
        root_quat_ref=root_quat,
        root_lin_vel_ref=root_lin_vel,
        root_ang_vel_ref=root_ang_vel,
        goal_vec=goal_vec,
        future_frame_offsets=np.asarray(offsets_used, dtype=np.int32),
        control_dt=np.float32(1.0 / fps),
        fps=np.float32(fps),
        stand_q_sdk=SONIC_DEFAULT_JOINT_POS_SDK,
        recommended_lead_in_frames=np.int32(recommended_lead_in_frames),
        joint_order_sdk=np.asarray(SONIC_JOINT_ORDER),
        joint_order_policy=np.asarray(SONIC_POLICY_JOINT_ORDER),
    )

    write_motion_pack_bin(
        bin_path,
        q_ref_policy=q_pol,
        dq_ref_policy=dq_pol,
        root_quat_ref_wxyz=root_quat,
        goal_vec=goal_vec,
        fps=fps,
        safe_lead_in_frames=recommended_lead_in_frames,
    )

    num_frames = int(q_sdk.shape[0])
    return {
        "name": spec.name,
        "category": spec.category,
        "exp_tag": spec.exp_tag,
        "safety_tier": spec.safety_tier,
        "description": spec.description,
        "source_clip_idx": data["clip_idx"],
        "source_clip_id": data["clip_id"],
        "source_sha256": data["source_sha256"],
        "fps": fps,
        "num_frames": num_frames,
        "duration_s": round(num_frames / fps, 3),
        "npz_file": npz_path.name,
        "npz_sha256": sha256_file(npz_path),
        "npz_size_bytes": npz_path.stat().st_size,
        "bin_file": bin_path.name,
        "bin_sha256": sha256_file(bin_path),
        "bin_size_bytes": bin_path.stat().st_size,
        "safe_start": {
            "frame0_pelvis_z_m": round(float(root_pos[0, 2]), 4),
            "frame0_tilt_deg": round(float(tilt_deg[0]), 2),
            "max_abs_delta_from_stand_rad": round(max_delta_stand, 4),
            "recommended_lead_in_frames": recommended_lead_in_frames,
            "recommended_lead_in_s": round(recommended_lead_in_frames / fps, 2),
        },
        "kinematics_summary": {
            "pelvis_z_min_m": round(float(root_pos[:, 2].min()), 4),
            "pelvis_z_max_m": round(float(root_pos[:, 2].max()), 4),
            "max_tilt_deg": round(float(tilt_deg.max()), 2),
            "max_abs_roll_deg": round(float(np.abs(rpy_deg[:, 0]).max()), 2),
            "max_abs_pitch_deg": round(float(np.abs(rpy_deg[:, 1]).max()), 2),
            "max_abs_joint_vel_rad_s": round(float(np.abs(dq_sdk).max()), 3),
            "max_root_speed_xy_m_s": round(
                float(np.linalg.norm(root_lin_vel[:, :2], axis=-1).max()), 3
            ),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-manifest",
        type=Path,
        required=True,
        help=(
            "Path to the 862-clip LAFAN1 segmented motion manifest.json "
            "(DEFAULT_G1_SUITE indexes clips up to 807 with verified clip IDs)"
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for motion pack")
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help=(
            "Optional subset of clip names from the 8-clip LAFAN1 DEFAULT_G1_SUITE to export "
            "(e.g. --only 01_walk_turn_steady 05_dance_wholebody_coord)"
        ),
    )
    parser.add_argument(
        "--run-config",
        type=Path,
        default=None,
        help=(
            "Resolved run config.json or recipe YAML to read future_frame_offsets "
            "(required to match 1.0 s multi-scale policies [1,2,3,5,8,12,18,26,37,50])"
        ),
    )
    parser.add_argument(
        "--future-frame-offsets",
        type=int,
        nargs="+",
        default=None,
        help="Explicit 1-indexed future frame offsets (10 strictly increasing ints; overrides --run-config)",
    )
    args = parser.parse_args(argv)

    if args.future_frame_offsets is not None:
        future_offsets = extract_future_frame_offsets(
            {"env": {"commands": {"motion": {"params": {"future_frame_offsets": args.future_frame_offsets}}}}}
        )
    elif args.run_config is not None:
        rc_text = args.run_config.read_text(encoding="utf-8")
        if args.run_config.suffix.lower() in (".yaml", ".yml"):
            import yaml

            run_doc = yaml.safe_load(rc_text)
        else:
            run_doc = json.loads(rc_text)
        future_offsets = extract_future_frame_offsets(run_doc)
    else:
        future_offsets = list(range(1, 11))
        print(
            "WARNING: Neither --run-config nor --future-frame-offsets was supplied; "
            "defaulting to legacy 0.2 s lookahead offsets [1..10]. Standard FlashMimic "
            "policies use 1.0 s multi-scale offsets [1,2,3,5,8,12,18,26,37,50] and "
            "flashmimic-sim2sim will reject mismatched packs. Pass --run-config runs/<run>/config.json.",
            file=sys.stderr,
        )

    manifest_path = args.source_manifest.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_dir = manifest_path.parent
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    selected = DEFAULT_G1_SUITE
    if args.only:
        only_set = set(args.only)
        selected = tuple(s for s in DEFAULT_G1_SUITE if s.name in only_set)
        if not selected:
            raise ValueError(f"No clips matched --only {args.only}")

    entries: list[dict[str, Any]] = []
    for spec in selected:
        if spec.medley_members is not None:
            data = _build_stitched_medley(
                manifest,
                manifest_dir,
                spec.medley_members,
                blend_frames=spec.blend_frames,
                settle_frames=spec.settle_frames,
            )
        else:
            assert spec.clip_idx is not None
            data = _load_manifest_clip(manifest, manifest_dir, spec.clip_idx)
            if spec.clip_id is not None and data["clip_id"] != spec.clip_id:
                raise ValueError(
                    f"Clip index {spec.clip_idx} expected id={spec.clip_id!r}, got {data['clip_id']!r}"
                )
        entry = _export_single_pack(spec, data, out_dir, future_frame_offsets=future_offsets)
        entries.append(entry)
        print(
            f"Exported {entry['name']}: frames={entry['num_frames']} ({entry['duration_s']:.1f}s) "
            f"bin={entry['bin_size_bytes']/1e6:.2f}MB npz={entry['npz_size_bytes']/1e6:.2f}MB"
        )

    pack_manifest = {
        "schema": "flashmimic.motion_pack.v1",
        "fps": 50.0,
        "control_dt": 0.02,
        "future_frame_offsets": [int(x) for x in future_offsets],
        "binary_format": {
            "magic": "FBM1",
            "version": 1,
            "header_bytes": 64,
            "record_floats": 792,
            "record_layout": "q_ref_policy[29], dq_ref_policy[29], root_quat_ref_wxyz[4], goal_vec[730]",
            "endianness": "little",
        },
        "source_manifest": {
            "path": str(manifest_path),
            "sha256": sha256_file(manifest_path),
        },
        "joint_order_sdk": list(SONIC_JOINT_ORDER),
        "joint_order_policy": list(SONIC_POLICY_JOINT_ORDER),
        "clips": entries,
    }
    manifest_out = out_dir / "manifest.json"
    manifest_out.write_text(json.dumps(pack_manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {manifest_out} ({len(entries)} clips)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
