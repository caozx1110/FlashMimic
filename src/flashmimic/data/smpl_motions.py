"""Bones-SEED ``smpl_filtered`` pairing and offline human-motion observation conversion.

Follows pinned GEAR-SONIC ``MotionLibBase.load_motion_with_skeleton`` and
``MotionCommand.smpl_root_quat_w`` without fabricating missing human poses from robot data.
Takes the released 50 Hz ``pose_aa`` and ``smpl_joints`` directly; ``original_*`` metadata is unused.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np


def pair_official_smpl(
    robot_records: Sequence[Mapping[str, Any]], smpl_root: str | Path
) -> list[dict[str, Any]]:
    """Pair robot clips with top-level SMPL PKLs by basename without dropping unpaired clips.

    Requires unique ``id`` values and preserves input ordering.
    """
    root = Path(smpl_root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for record in robot_records:
        motion_id = str(record["id"])
        if not motion_id or Path(motion_id).name != motion_id or motion_id in seen:
            raise ValueError(f"Invalid or duplicate motion id: {motion_id!r}")
        seen.add(motion_id)
        path = root / f"{motion_id}.pkl"
        result.append(
            dict(record)
            | {"smpl_path": str(path) if path.is_file() else None, "has_smpl": path.is_file()}
        )
    return result


def official_smpl_root_quat(pose_aa: np.ndarray) -> np.ndarray:
    """Convert Y-up root axis-angle to Z-up wxyz quaternion with SMPL base rotation removed.

    Matches upstream ``smpl_y_up=true`` without re-rotating already localized ``smpl_joints``.
    """
    import torch
    from gear_sonic.isaac_utils import rotations
    from gear_sonic.trl.utils.torch_transform import angle_axis_to_quaternion

    axis_angle = np.asarray(pose_aa, dtype=np.float32)[..., :3]
    root = angle_axis_to_quaternion(torch.from_numpy(np.ascontiguousarray(axis_angle)))
    # Delegate directly to upstream helpers matching smpl_y_up=true.
    root = rotations.smpl_root_ytoz_up(root)
    root = rotations.remove_smpl_base_rot(root, w_last=False)
    return np.ascontiguousarray(root.detach().cpu().numpy(), dtype=np.float32)


def _finite_array(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"Invalid {name}: expected finite {shape}, got {array.shape}")
    return np.ascontiguousarray(array)


def convert_official_smpl(
    data: Mapping[str, Any] | None,
    target_frame_count: int,
    humanoid: Any = None,
) -> tuple[dict[str, np.ndarray], bool]:
    """Generate the four store human-motion fields and return the explicit pairing flag.

    Uses 50 Hz frames directly and delegates non-50 Hz pose interpolation to upstream
    ``Humanoid_Batch.interploate_pose``. Callers must record ``has_smpl`` in the manifest
    for per-clip encoder gating rather than treating zero-filled arrays as valid pairs.
    """
    if isinstance(target_frame_count, bool) or target_frame_count < 1:
        raise ValueError("target_frame_count must be a positive integer")
    if int(target_frame_count) != target_frame_count:
        raise ValueError("target_frame_count must be a positive integer")
    count = int(target_frame_count)
    has_smpl = data is not None
    if data is None:
        pose = np.zeros((count, 72), dtype=np.float32)
        joints = np.zeros((count, 24, 3), dtype=np.float32)
        transl = np.zeros((count, 3), dtype=np.float32)
    else:
        fps = float(data["fps"])
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid SMPL fps")
        pose = np.asarray(data["pose_aa"], dtype=np.float32)
        if pose.ndim != 2 or pose.shape[1] != 72 or not np.isfinite(pose).all():
            raise ValueError("Expected finite SMPL pose_aa [frames, 72]")
        pose = pose.copy()
        pose[:, -6:] = 0.0  # Upstream masks the last two hand joints.
        if fps != 50.0:
            if humanoid is None:
                raise ValueError("Non-50Hz SMPL requires the official humanoid interpolator")
            import torch

            pose = (
                humanoid.interploate_pose(None, torch.from_numpy(pose)[None], fps, 50.0)[1][0]
                .detach()
                .cpu()
                .numpy()
            )
        pose = _finite_array(pose, (count, 72), "pose_aa after official interpolation")
        joints = _finite_array(
            data.get("smpl_joints", np.zeros((count, 24, 3), dtype=np.float32)),
            (count, 24, 3),
            "smpl_joints",
        )
        # Preserve raw PKL translation without Y->Z root quaternion rotation.
        transl = _finite_array(
            data.get("transl", np.zeros((count, 3), dtype=np.float32)),
            (count, 3),
            "transl",
        )
    return {
        "smpl_pose": pose,
        "smpl_joints": joints,
        "smpl_transl": transl,
        "smpl_root_quat_w": official_smpl_root_quat(pose),
    }, has_smpl


def load_official_smpl(
    path_or_none: str | Path | None,
    target_frame_count: int,
    humanoid: Any = None,
) -> tuple[dict[str, np.ndarray], bool]:
    """Load a verified SMPL PKL (or return zero placeholders when explicitly ``None``).

    Keeps ``joblib`` confined to offline data preparation and fails closed on missing or
    corrupt declared paths rather than silently downgrading to unpaired.
    """
    if path_or_none is None:
        return convert_official_smpl(None, target_frame_count, humanoid)
    import joblib

    data = joblib.load(Path(path_or_none))
    if not isinstance(data, Mapping):
        raise ValueError("Official SMPL PKL must contain a field mapping")
    return convert_official_smpl(data, target_frame_count, humanoid)
