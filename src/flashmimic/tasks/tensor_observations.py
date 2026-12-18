"""SONIC release ABI 的张量观测；不在热路径访问 CPU motion 数据。"""

from __future__ import annotations

import torch
from unilab.utils.math import (
    quat_apply,
    quat_apply_inverse,
    quat_conjugate,
    quat_mul,
    quat_to_rot6,
)

from .actions import SONIC_LOWER_BODY_POLICY_INDICES, SONIC_WRIST_JOINT_INDICES
from .constants import SONIC_VR_BODY_OFFSETS
from .tensor_command import SonicTensorMotionCommand, future_indices


def _command(env, command_name):
    command = env.command_manager.get_term(command_name)
    if not isinstance(command, SonicTensorMotionCommand):
        raise TypeError("SONIC TorchEnv observations require SonicTensorMotionCommand")
    return command


def sonic_joint_pos_rel(env, command_name="motion"):
    c = _command(env, command_name)
    return (c.robot_joint_pos - c._sonic_default_joint_pos - c.joint_default_bias).index_select(
        1, c.policy_to_joint
    )


def sonic_joint_vel_rel(env, command_name="motion"):
    c = _command(env, command_name)
    return (c.robot_joint_vel - c._sonic_default_joint_vel).index_select(1, c.policy_to_joint)


def sonic_last_action(env, action_clip_value=20.0):
    return env.action_manager.action.clamp(-action_clip_value, action_clip_value)


def sonic_base_lin_vel(env, command_name="motion"):
    c = _command(env, command_name)
    return quat_apply_inverse(c.robot_anchor_quat_w, c.robot_anchor_lin_vel_w)


def sonic_base_ang_vel(env, command_name="motion"):
    c = _command(env, command_name)
    return quat_apply_inverse(c.robot_anchor_quat_w, c.robot_anchor_ang_vel_w)


def sonic_projected_gravity(env, command_name="motion"):
    c = _command(env, command_name)
    down = torch.zeros_like(c.robot_anchor_pos_w)
    down[:, 2] = -1
    return quat_apply_inverse(c.robot_anchor_quat_w, down)


def sonic_future_command(env, command_name="motion"):
    c = _command(env, command_name)
    fields = c.future_fields()
    return torch.cat(
        [
            fields[name].index_select(-1, c.policy_to_joint).flatten(1)
            for name in ("joint_pos", "joint_vel")
        ],
        -1,
    )


def motion_anchor_pos_b(env, command_name="motion"):
    return _command(env, command_name).motion_anchor_pos_b


def motion_anchor_ori_b(env, command_name="motion"):
    return _command(env, command_name).motion_anchor_ori_b


# 1749D pure-proprioceptive actor observations (no tokenizer): consumes only reference goal,
# onboard pelvis IMU orientation/angular velocity, joint encoders, and previous actions.
SUPERMIMIC_GOAL_FRAMES = 10
SUPERMIMIC_GOAL_FRAME_DIM = 3 + 6 + 3 + 3 + 29 + 29
SUPERMIMIC_GOAL_DIM = SUPERMIMIC_GOAL_FRAMES * SUPERMIMIC_GOAL_FRAME_DIM
CRITIC_GRAVITY_HISTORY = 10


def critic_goal_gravity_width_delta(term_names):
    """CCG 的 goal 替换首项 future_command，gravity_dir 紧跟动作历史。"""
    from .observations import SONIC_FUTURE_COMMAND_DIM

    if "goal" not in term_names and "gravity_dir" not in term_names:
        return 0
    if (
        term_names[0] != "goal"
        or "future_command" in term_names
        or "actions" not in term_names
        or "gravity_dir" not in term_names
        or term_names.index("gravity_dir") != term_names.index("actions") + 1
    ):
        raise ValueError(f"Goal/gravity critic layout mismatch: {term_names}")
    return SUPERMIMIC_GOAL_DIM - SONIC_FUTURE_COMMAND_DIM + 3 * CRITIC_GRAVITY_HISTORY


# actor 观测布局（名称, 维数）：前五项与 Y 相同（10 帧历史），随后根相对旋转（10 帧历史）、
# 当前参考 q（reference_residual 基准）与 10 帧目标。
SUPERMIMIC_ACTOR_LAYOUT = (
    ("base_ang_vel", 30),
    ("joint_pos", 290),
    ("joint_vel", 290),
    ("actions", 290),
    ("gravity_dir", 30),
    ("root_rotation", 60),
    ("reference_joint_pos", 29),
    ("goal", SUPERMIMIC_GOAL_DIM),
)
SUPERMIMIC_ACTOR_OBS_DIM = sum(dim for _, dim in SUPERMIMIC_ACTOR_LAYOUT)
SUPERMIMIC_REFERENCE_JOINT_SLICE = slice(
    SUPERMIMIC_ACTOR_OBS_DIM - SUPERMIMIC_GOAL_DIM - 29, SUPERMIMIC_ACTOR_OBS_DIM - SUPERMIMIC_GOAL_DIM
)


def _heading_only(quat):
    w, x, y, z = quat.unbind(-1)
    half = 0.5 * torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y.square() + z.square()))
    zero = torch.zeros_like(half)
    return torch.stack((torch.cos(half), zero, zero, torch.sin(half)), -1)


def supermimic_root_relative_rotation(env, command_name="motion"):
    """机器人根相对当前参考根的 6D 旋转 rot6(R_robot^T R_ref)；只用 IMU 姿态（含航向）与参考。"""
    c = _command(env, command_name)
    return quat_to_rot6(quat_mul(quat_conjugate(c.robot_anchor_quat_w), c.anchor_quat_w))


def supermimic_reference_joint_pos(env, command_name="motion"):
    """当前参考关节角（policy 顺序）；reference_residual 动作以它为基准。"""
    c = _command(env, command_name)
    return c.joint_pos.index_select(1, c.policy_to_joint)


def supermimic_goal_from_frames(root_pos, root_quat, root_lin_vel, root_ang_vel, joint_pos, joint_vel):
    """纯张量函数：输入第 0 帧（当前参考）与未来 K 帧的参考根位姿/速度和关节，均为参考自身数据。

    每帧特征（按 SuperMimic motion.goal）：当前参考航向系下的根位置差 3、根旋转 6D，
    未来帧自身根系下的线/角速度 3+3，q 29，qd×0.1 29。
    """
    heading = _heading_only(root_quat[:, 0])[:, None].expand_as(root_quat[:, 1:])
    inverse_heading = quat_conjugate(heading)
    future_quat = root_quat[:, 1:]
    inverse_future = quat_conjugate(future_quat)
    features = torch.cat(
        (
            quat_apply(inverse_heading, root_pos[:, 1:] - root_pos[:, :1]),
            quat_to_rot6(quat_mul(inverse_heading, future_quat)),
            quat_apply(inverse_future, root_lin_vel[:, 1:]),
            quat_apply(inverse_future, root_ang_vel[:, 1:]),
            joint_pos[:, 1:],
            joint_vel[:, 1:] * 0.1,
        ),
        -1,
    )
    return features.flatten(1)


def _supermimic_offsets(c):
    offsets = getattr(c, "_supermimic_goal_offsets", None)
    if offsets is None:
        dt = getattr(c.cfg.params, "supermimic_goal_dt", None)
        if dt is None:
            dt = 0.02
        elif isinstance(dt, bool) or not isinstance(dt, (int, float)) or not 0.02 <= float(dt) <= 0.2:
            raise ValueError("supermimic_goal_dt must be None or in [0.02, 0.2] s")
        steps = float(dt) * float(c.motion.fps)
        step = int(round(steps))
        if step < 1 or abs(steps - step) > 1e-6:
            raise ValueError(f"SuperMimic goal needs integral control-step frames, fps={c.motion.fps}")
        offsets = torch.arange(SUPERMIMIC_GOAL_FRAMES + 1, device=c.time_steps.device) * step
        c._supermimic_goal_offsets = offsets
    return offsets


def supermimic_goal(env, command_name="motion"):
    c = _command(env, command_name)
    n = c.time_steps.shape[0]
    offsets = _supermimic_offsets(c)
    if hasattr(c, "reference_packet"):
        packet = c.reference_packet(offsets)
    else:
        packet = c._motion_packet(future_indices(c.time_steps, c.current_clip_end_frames, offsets).flatten())
    k = offsets.numel()

    def field(name):
        sl, shape = c.core_slices[name]
        return packet[:, sl].reshape(n, k, *shape)

    a = c.anchor_body_idx
    return supermimic_goal_from_frames(
        field("body_pos_w")[:, :, a],
        field("body_quat_w")[:, :, a],
        field("body_lin_vel_w")[:, :, a],
        field("body_ang_vel_w")[:, :, a],
        field("joint_pos").index_select(-1, c.policy_to_joint),
        field("joint_vel").index_select(-1, c.policy_to_joint),
    )


def robot_body_pos_b(env, command_name="motion"):
    return _command(env, command_name).robot_body_pos_b.flatten(1)


def robot_body_ori_b(env, command_name="motion"):
    return _command(env, command_name).robot_body_ori_b.flatten(1)


def assemble_tokenizer(
    fields,
    smpl_fields,
    *,
    policy_to_joint,
    encoder_index,
    robot_anchor_quat,
    anchor_body_idx,
    vr_body_indices,
    corruption=None,
):
    """纯张量函数：保留1761列顺序，支持独立CPU数值fixture。"""
    n = encoder_index.shape[0]
    device = encoder_index.device
    q = fields["joint_pos"].index_select(-1, policy_to_joint)
    v = fields["joint_vel"].index_select(-1, policy_to_joint)
    body_pos, body_quat = fields["body_pos_w"], fields["body_quat_w"]
    future_rot = quat_to_rot6(
        quat_mul(quat_conjugate(robot_anchor_quat)[:, None], body_quat[:, :, anchor_body_idx])
    )
    z = body_pos[:, :, anchor_body_idx, 2]
    lower, wrists, offsets = _tokenizer_constants(device)
    vr_pos = body_pos[:, 0].index_select(1, vr_body_indices)
    vr_quat = body_quat[:, 0].index_select(1, vr_body_indices)
    anchor = body_quat[:, 0, anchor_body_idx, None]
    vr_pos = quat_apply_inverse(
        anchor, vr_pos + quat_apply(vr_quat, offsets[None]) - body_pos[:, 0, anchor_body_idx, None]
    )
    vr_quat = quat_mul(quat_conjugate(anchor), vr_quat)
    smpl_joints = smpl_fields.get("smpl_joints")
    smpl_quat = smpl_fields.get("smpl_root_quat_w")
    if smpl_joints is None:
        smpl_joints = torch.zeros((n, 10, 24, 3), device=device)
        smpl_quat = torch.zeros((n, 10, 4), device=device)
        smpl_quat[..., 0] = 1
    smpl_local = quat_apply_inverse(smpl_quat[:, :, None], smpl_joints)
    smpl_ori = quat_to_rot6(quat_mul(quat_conjugate(robot_anchor_quat)[:, None], smpl_quat))
    current_rot = future_rot[:, 0]
    if corruption is not None:
        # Noise is passed explicitly to keep formula tests independent of RNG.
        current_rot = current_rot + corruption[:, :6]
        future_rot = future_rot + corruption[:, 6:66].reshape(n, 10, 6)
        smpl_local = smpl_local + corruption[:, 66:786].reshape(n, 10, 24, 3)
        smpl_ori = smpl_ori + corruption[:, 786:846].reshape(n, 10, 6)
    result = torch.cat(
        (
            encoder_index,
            q.flatten(1),
            v.flatten(1),
            z,
            z[:, :1],
            current_rot,
            future_rot.flatten(1),
            q.index_select(-1, lower).flatten(1),
            v.index_select(-1, lower).flatten(1),
            vr_pos.flatten(1),
            vr_quat.flatten(1),
            smpl_local.flatten(1),
            smpl_ori.flatten(1),
            smpl_fields["joint_pos"].index_select(-1, wrists).flatten(1),
        ),
        -1,
    )
    if result.shape != (n, 1761):
        raise RuntimeError(f"SONIC tokenizer ABI mismatch: {result.shape}")
    return result


_TOKENIZER_CONSTANTS: dict[torch.device, tuple[torch.Tensor, ...]] = {}


def _tokenizer_constants(device) -> tuple[torch.Tensor, ...]:
    """Device copies of the tokenizer index/offset tables, uploaded once.

    Uploading them per call costs a pageable host-to-device copy (a host
    synchronization) on every observation.
    """
    device = torch.device(device)
    cached = _TOKENIZER_CONSTANTS.get(device)
    if cached is None:
        cached = tuple(
            torch.as_tensor(table.copy(), device=device)
            for table in (
                SONIC_LOWER_BODY_POLICY_INDICES,
                SONIC_WRIST_JOINT_INDICES,
                SONIC_VR_BODY_OFFSETS,
            )
        )
        _TOKENIZER_CONSTANTS[device] = cached
    return cached


def sonic_tokenizer_observation(env, command_name="motion"):
    c = _command(env, command_name)
    if c._tokenizer_valid:
        return c.tokenizer_buffer
    if getattr(env, "_sonic_skip_unused_tokenizer", False):
        # Strictly opt-in when policy/critic groups do not consume tokenizer (e.g., 1749D SuperMimic FlashSAC).
        # Preserves fixed-address finite tokenizer_buffer and _tokenizer_valid contract for ObsGraph & AutoresetGraph.
        c._tokenizer_valid = True
        return c.tokenizer_buffer
    mask = getattr(c, "_tokenizer_mask", None)
    rows = c._tensor_all_rows if c._tokenizer_rows is None else c._tokenizer_rows
    corruption = None
    if c.cfg.params.tokenizer_enable_corruption:
        corruption = (
            torch.rand((rows.numel(), 846), device=c._device, generator=env.rng.generator)
            * 0.1
            - 0.05
        )
    values = assemble_tokenizer(
        c.future_fields(rows=rows),
        c.future_fields(smpl=True, rows=rows),
        policy_to_joint=c.policy_to_joint,
        encoder_index=c.encoder_index[rows],
        robot_anchor_quat=c.robot_anchor_quat_w[rows],
        anchor_body_idx=c.anchor_body_idx,
        vr_body_indices=c.vr_body_indices,
        corruption=corruption,
    )
    if mask is not None:
        # Fixed-shape reset: full-width values; only the reset rows land.
        c.tokenizer_buffer.copy_(torch.where(mask[:, None], values, c.tokenizer_buffer))
    else:
        c.tokenizer_buffer.index_copy_(0, rows, values)
    c._tokenizer_valid = True
    return c.tokenizer_buffer
