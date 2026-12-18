"""官方 Bones-SEED ``smpl_filtered`` 配对与离线观测字段转换。

依据 GEAR-SONIC c374bae5b9 的 MotionLibBase.load_motion_with_skeleton 和
MotionCommand.smpl_root_quat_w；不从机器人姿态推断缺失的人体动作。
官方已经生成的 50 Hz ``pose_aa`` / ``smpl_joints`` 是输入，
``original_pose_aa`` / ``original_fps`` 仅为来源信息，不参与转换。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np


def pair_official_smpl(
    robot_records: Sequence[Mapping[str, Any]], smpl_root: str | Path
) -> list[dict[str, Any]]:
    """按官方 basename 配对；缺失 SMPL 不删除机器人片段。

    输入记录需有唯一 ``id``，返回顺序与输入一致。只有根目录下的同名
    PKL 算配对，与官方目录模式实际构造的路径一致。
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
    """Y-up 根轴角 → Z-up wxyz，再右乘 SMPL base 的共轭。

    匹配官方 sonic_release 的 smpl_y_up=true；不对已局部化的
    smpl_joints 再做坐标旋转。
    """
    import torch
    from gear_sonic.isaac_utils import rotations
    from gear_sonic.trl.utils.torch_transform import angle_axis_to_quaternion

    axis_angle = np.asarray(pose_aa, dtype=np.float32)[..., :3]
    root = angle_axis_to_quaternion(torch.from_numpy(np.ascontiguousarray(axis_angle)))
    # 直接使用官方函数，与 commands.py 的 smpl_y_up=true 调用组合一致。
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
    """生成 store 的四列人体观测并返回真实配对标记。

    50 Hz 数据逐帧直接使用，不裁剪、不补尾、不读取 original_*。
    非 50 Hz pose 仅委托官方 Humanoid_Batch.interploate_pose；官方不
    重采样 smpl_joints/transl，长度不一致时拒绝。零填充不是有效配对：
    调用方必须把 has_smpl 写入 manifest 并用于每片段的 encoder gating。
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
        pose[:, -6:] = 0.0  # 官方屏蔽最后两个手部关节。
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
        # transl 是发布PKL的原始平移，不做root quaternion的Y→Z变换。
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
    """仅加载可信官方 PKL；None 显式表示源目录中没有配对。

    joblib 属于离线数据准备依赖，不在训练热路径导入。
    已声明路径缺失或损坏应报错，不能静默退化成未配对片段。
    """
    if path_or_none is None:
        return convert_official_smpl(None, target_frame_count, humanoid)
    import joblib

    data = joblib.load(Path(path_or_none))
    if not isinstance(data, Mapping):
        raise ValueError("Official SMPL PKL must contain a field mapping")
    return convert_official_smpl(data, target_frame_count, humanoid)
