"""SuperMimic 式确定性评测配置；不改变训练或历史 strict 协议。

论文附录 A/F：https://arxiv.org/pdf/2610.28480v1 。这里复用失败定义与
无随机化评测条件，仍使用 SONIC 的物理模型、观测和动作 ABI。固定 G1
encoder 是本实现的明确选择，论文未规定 SONIC 的 tokenizer 模态。
"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import math
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict

try:
    from unilab.utils.math import quat_apply_inverse
except ImportError:

    def quat_apply_inverse(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        """Rotate ``vec`` by the inverse of unit quaternion ``quat`` (wxyz convention)."""
        w = quat[..., :1]
        xyz = -quat[..., 1:]
        t = 2.0 * torch.cross(xyz, vec, dim=-1)
        return vec + w * t + torch.cross(xyz, t, dim=-1)

from flashmimic.evaluation.gmt_metrics import ANKLES, BODY_NAMES, PELVIS, WRISTS, geodesic
from flashmimic.robots import from_cfg

PROTOCOL_ID = "sonic.supermimic-evaluation.v1"
STRICT_PROTOCOL_ID = "sonic.strict-evaluation.v1"
PAPER_URL = "https://arxiv.org/pdf/2610.28480v1"
ROOT_Z_THRESHOLD_M = 0.25
GRAVITY_Z_THRESHOLD = 0.8
TERMINATION_NAMES = ("time_out", "supermimic_root_z", "supermimic_gravity_z")

# SONIC Strict 4-term tracking failure constants.
STRICT_ADAPTIVE_THRESHOLD_M = 0.15
STRICT_ADAPTIVE_DOWN_THRESHOLD_M = 0.75
STRICT_ROOT_HEIGHT_THRESHOLD_M = 0.50
STRICT_ANCHOR_ORI_SQ_THRESHOLD = 0.20
STRICT_FOOT_POS_XYZ_THRESHOLD_M = 0.20
STRICT_EE_BODY_INDICES = (*ANKLES, *WRISTS)
STRICT_EE_BODY_NAMES = tuple(BODY_NAMES[i] for i in STRICT_EE_BODY_INDICES)
STRICT_FOOT_BODY_NAMES = tuple(BODY_NAMES[i] for i in ANKLES)
STRICT_TERMINATION_NAMES = (
    "time_out",
    "anchor_pos",
    "anchor_ori",
    "ee_body_pos",
    "foot_pos_xyz",
)


def tracking_errors(ref_pos, robot_pos, ref_quat, robot_quat):
    """世界系根高度差与各自 pelvis 系重力 z 差；四元数为 wxyz。"""
    gravity = torch.zeros_like(ref_quat[..., 1:])
    gravity[..., 2] = -1
    height = (ref_pos[..., 2] - robot_pos[..., 2]).abs()
    tilt = (
        quat_apply_inverse(ref_quat, gravity)[..., 2]
        - quat_apply_inverse(robot_quat, gravity)[..., 2]
    ).abs()
    return height, tilt


def tracking_failures(ref_pos, robot_pos, ref_quat, robot_quat):
    """严格大于阈值才失败；第二项是 abs(ref_R22-robot_R22)，不是弧度。

    yaw、水平位移和末端误差不参与此判定。
    """
    height, tilt = tracking_errors(ref_pos, robot_pos, ref_quat, robot_quat)
    return height > ROOT_Z_THRESHOLD_M, tilt > GRAVITY_Z_THRESHOLD


def supermimic_root_z(env, command_name="motion"):
    command = env.command_manager.get_term(command_name)
    return (command.anchor_pos_w[:, 2] - command.robot_anchor_pos_w[:, 2]).abs() > (
        ROOT_Z_THRESHOLD_M
    )


def supermimic_gravity_z(env, command_name="motion"):
    command = env.command_manager.get_term(command_name)
    return tracking_failures(
        command.anchor_pos_w,
        command.robot_anchor_pos_w,
        command.anchor_quat_w,
        command.robot_anchor_quat_w,
    )[1]


def strict_failure_terms(
    sim_p: torch.Tensor,
    sim_R: torch.Tensor,
    ref_p: torch.Tensor,
    ref_R: torch.Tensor,
    *,
    ref_body_pos_relative_w: torch.Tensor | None = None,
    ref_root_z: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Compute the 4 SONIC Strict tracking failure terms on synchronized BODY_NAMES tensors.

    Args:
        sim_p: ``(B, 14, 3)`` robot world body positions ordered by ``BODY_NAMES``.
        sim_R: ``(B, 14, 3, 3)`` robot world body rotation matrices ordered by ``BODY_NAMES``.
        ref_p: ``(B, 14, 3)`` reference world body positions ordered by ``BODY_NAMES``.
        ref_R: ``(B, 14, 3, 3)`` reference world body rotation matrices ordered by ``BODY_NAMES``.
        ref_body_pos_relative_w: Optional precomputed ``(B, 14, 3)`` yaw+XY pelvis-aligned
            reference positions with world z (matches ``MotionCommand.body_pos_relative_w``).
        ref_root_z: Optional ``(B,)`` reference pelvis height (e.g. ``running_ref_root_height``)
            used for adaptive ``0.15 / 0.75 m`` threshold selection at ``< 0.50 m``.
    """
    sim_p64 = sim_p.to(dtype=torch.float64)
    sim_R64 = sim_R.to(dtype=torch.float64)
    ref_p64 = ref_p.to(dtype=torch.float64)
    ref_R64 = ref_R.to(dtype=torch.float64)

    if ref_root_z is None:
        root_z = ref_p64[:, PELVIS, 2]
    else:
        root_z = ref_root_z.to(device=sim_p64.device, dtype=torch.float64)

    adaptive_limit = torch.where(
        root_z < STRICT_ROOT_HEIGHT_THRESHOLD_M,
        torch.full_like(root_z, STRICT_ADAPTIVE_DOWN_THRESHOLD_M),
        torch.full_like(root_z, STRICT_ADAPTIVE_THRESHOLD_M),
    )

    anchor_pos_fail = (ref_p64[:, PELVIS, 2] - sim_p64[:, PELVIS, 2]).abs() > adaptive_limit
    anchor_angle = geodesic(ref_R64[:, PELVIS], sim_R64[:, PELVIS])
    anchor_ori_fail = anchor_angle.square() > STRICT_ANCHOR_ORI_SQ_THRESHOLD

    if ref_body_pos_relative_w is not None:
        rel_pos = ref_body_pos_relative_w.to(device=sim_p64.device, dtype=torch.float64)
    else:
        m = sim_R64[:, PELVIS] @ ref_R64[:, PELVIS].transpose(-1, -2)
        yaw = torch.atan2(m[:, 1, 0], m[:, 0, 0])
        c, si = yaw.cos(), yaw.sin()
        rz = torch.zeros_like(m)
        rz[:, 0, 0], rz[:, 0, 1], rz[:, 1, 0], rz[:, 1, 1], rz[:, 2, 2] = c, -si, si, c, 1.0
        local = ref_p64 - ref_p64[:, PELVIS : PELVIS + 1]
        rel_pos = sim_p64[:, PELVIS : PELVIS + 1] + (rz[:, None] @ local[..., None])[..., 0]
        rel_pos = rel_pos.clone()
        rel_pos[..., 2] = ref_p64[..., 2]

    ee_ids = list(STRICT_EE_BODY_INDICES)
    ee_z_err = (rel_pos[:, ee_ids, 2] - sim_p64[:, ee_ids, 2]).abs()
    ee_body_pos_fail = (ee_z_err > adaptive_limit[:, None]).any(dim=-1)

    foot_ids = list(ANKLES)
    foot_xyz_err = (rel_pos[:, foot_ids] - sim_p64[:, foot_ids]).norm(dim=-1)
    foot_pos_xyz_fail = (foot_xyz_err > STRICT_FOOT_POS_XYZ_THRESHOLD_M).any(dim=-1)

    return {
        "anchor_pos": anchor_pos_fail,
        "anchor_ori": anchor_ori_fail,
        "ee_body_pos": ee_body_pos_fail,
        "foot_pos_xyz": foot_pos_xyz_fail,
    }


def strict_failure(
    sim_p: torch.Tensor,
    sim_R: torch.Tensor,
    ref_p: torch.Tensor,
    ref_R: torch.Tensor,
    *,
    ref_body_pos_relative_w: torch.Tensor | None = None,
    ref_root_z: torch.Tensor | None = None,
) -> torch.Tensor:
    """Boolean union of the 4 SONIC Strict tracking failure terms."""
    terms = strict_failure_terms(
        sim_p,
        sim_R,
        ref_p,
        ref_R,
        ref_body_pos_relative_w=ref_body_pos_relative_w,
        ref_root_z=ref_root_z,
    )
    return (
        terms["anchor_pos"]
        | terms["anchor_ori"]
        | terms["ee_body_pos"]
        | terms["foot_pos_xyz"]
    )


def _configure_deterministic_eval_env(cfg: Any, *, protocol_label: str) -> dict[str, Any]:
    """Strip all stochastic noise, DR, reset perturbations, and action latency for deterministic eval."""
    full_cfg = OmegaConf.to_container(cfg, resolve=True)
    spec = from_cfg(full_cfg if isinstance(full_cfg, Mapping) else None)
    before = OmegaConf.to_container(cfg.env, resolve=True)
    expected_anchor = spec.bodies[0]
    actual_anchor = cfg.env.commands.motion.params.anchor_body_name
    if actual_anchor != expected_anchor:
        raise ValueError(
            f"{protocol_label} protocol requires anchor body {expected_anchor!r} for robot "
            f"{spec.name!r} (got {actual_anchor!r})"
        )
    if (
        OmegaConf.select(cfg, "env.scene.entity_variant") is not None
        or OmegaConf.select(cfg, "env.fixed_model_variants") is not None
    ):
        raise ValueError(f"{protocol_label} evaluation forbids fixed model variants")
    with open_dict(cfg):
        for group in cfg.env.observations.values():
            if group is None:
                continue
            group.enable_corruption = False
            for term in group.terms.values():
                if term is None:
                    continue
                term.noise = None
                term.delay_min_lag = 0
                term.delay_max_lag = 0
                term.delay_hold_prob = 0.0
                term.delay_update_period = 0
        for field in ("events", "curriculum", "reset_owners"):
            previous = cfg.env.get(field) or {}
            cfg.env[field] = {name: None for name in previous}
        params = cfg.env.commands.motion.params
        params.tokenizer_enable_corruption = False
        params.pose_range = {axis: [0.0, 0.0] for axis in ("x", "y", "z", "roll", "pitch", "yaw")}
        params.velocity_range = {axis: [0.0, 0.0] for axis in params.pose_range}
        params.joint_position_range = [0.0, 0.0]
        params.joint_default_position_range = [0.0, 0.0]
        params.encoder_sample_probs = [1.0, 0.0, 0.0]
        params.teleop_sample_prob_when_smpl = 0.0
        params.sampling_start_ratio = 0.0
        params.truncate_on_clip_end = True
        cfg.env.commands.motion.resampling_time_range = [1.0e9, 1.0e9]
        # Latency is a separate action-side randomization switch.
        cfg.env.actions.joint_pos.simulate_action_latency = False
        cfg.env.is_finite_horizon = False
    return before


def configure_supermimic(cfg):
    """仅在明确选中协议时调用，返回完整覆盖记录供审计。

    group corruption 与 tokenizer corruption 是不同开关；delay 也能在
    corruption=false 时随机采样。所有 manager 随机事件和 curriculum
    禁用，初态扰动范围为零，固定 sampler 仍由原 evaluation lane 实现。
    """
    before = _configure_deterministic_eval_env(cfg, protocol_label="SuperMimic SONIC")
    with open_dict(cfg):
        cfg.env.terminations = {
            "time_out": {
                "func": "unilab.tasks.motion_tracking.common.manager_terms.motion_clip_end",
                "time_out": True,
                "params": {"command_name": "motion"},
            },
            "supermimic_root_z": {
                "func": "flashmimic.evaluation.protocols.supermimic_root_z",
                "params": {"command_name": "motion"},
            },
            "supermimic_gravity_z": {
                "func": "flashmimic.evaluation.protocols.supermimic_gravity_z",
                "params": {"command_name": "motion"},
            },
        }
    after = OmegaConf.to_container(cfg.env, resolve=True)
    return {
        "schema": PROTOCOL_ID,
        "reference": PAPER_URL,
        "root_z_failure": {"comparison": ">", "threshold": ROOT_Z_THRESHOLD_M, "unit": "m"},
        "gravity_z_failure": {
            "comparison": ">",
            "threshold": GRAVITY_Z_THRESHOLD,
            "unit": "dimensionless",
            "formula": "abs(ref_R22 - robot_R22)",
        },
        "active_terminations": list(TERMINATION_NAMES),
        "end_effector_termination": False,
        "obs_noise_enabled": False,
        "sliding_friction": 1.0,
        "start": "first frame of each explicit full clip; fixed lane identity",
        "policy": "deterministic action; checkpoint observation/action ABI and gain retained",
        "encoder": {
            "mode": "G1",
            "encoder_index": [1.0, 0.0, 0.0],
            "scope": "Implementation choice shared by official/candidate; not specified by paper",
        },
        "physics": "fixed model and sliding friction1; no DR or stochastic reset perturbation",
        "determinism_scope": "No intentional stochastic variation; GPU bitwise repeatability requires measurement",
        "comparability": "SONIC-specific implementation; paper's reported results are not presumed reproduced",
        "env_overrides": {
            key: {"before": before.get(key), "after": value}
            for key, value in after.items()
            if before.get(key) != value
        },
    }


def configure_strict(cfg):
    """Configure deterministic clean-physics SONIC Strict evaluation (4-term failure union).

    Disables all observation corruption/noise/delay, DR events, reset perturbations,
    and action latency (matching SuperMimic physics at sliding friction 1.0), and sets
    the 4 SONIC Strict failure criteria plus clip-end timeout.
    """
    before = _configure_deterministic_eval_env(cfg, protocol_label="Strict SONIC")
    full_cfg = OmegaConf.to_container(cfg, resolve=True)
    spec = from_cfg(full_cfg if isinstance(full_cfg, Mapping) else None)
    foot_bodies = list(spec.foot_bodies) if spec.foot_bodies else list(STRICT_FOOT_BODY_NAMES)
    wrist_bodies = list(spec.wrist_bodies) if spec.wrist_bodies else list(STRICT_EE_BODY_NAMES[len(ANKLES) :])
    ee_bodies = [*foot_bodies, *wrist_bodies]
    with open_dict(cfg):
        cfg.env.terminations = {
            "time_out": {
                "func": "motion_clip_end",
                "time_out": True,
                "params": {"command_name": "motion"},
            },
            "anchor_pos": {
                "func": "sonic_anchor_height_adaptive",
                "params": {
                    "command_name": "motion",
                    "threshold": STRICT_ADAPTIVE_THRESHOLD_M,
                    "threshold_adaptive": True,
                    "down_threshold": STRICT_ADAPTIVE_DOWN_THRESHOLD_M,
                    "root_height_threshold": STRICT_ROOT_HEIGHT_THRESHOLD_M,
                },
            },
            "anchor_ori": {
                "func": "sonic_anchor_ori_full",
                "params": {
                    "command_name": "motion",
                    "threshold": STRICT_ANCHOR_ORI_SQ_THRESHOLD,
                },
            },
            "ee_body_pos": {
                "func": "sonic_body_height_adaptive",
                "params": {
                    "command_name": "motion",
                    "threshold": STRICT_ADAPTIVE_THRESHOLD_M,
                    "threshold_adaptive": True,
                    "down_threshold": STRICT_ADAPTIVE_DOWN_THRESHOLD_M,
                    "root_height_threshold": STRICT_ROOT_HEIGHT_THRESHOLD_M,
                    "body_names": ee_bodies,
                },
            },
            "foot_pos_xyz": {
                "func": "sonic_foot_pos_xyz",
                "params": {
                    "command_name": "motion",
                    "threshold": STRICT_FOOT_POS_XYZ_THRESHOLD_M,
                    "body_names": foot_bodies,
                },
            },
        }
    after = OmegaConf.to_container(cfg.env, resolve=True)
    return {
        "schema": STRICT_PROTOCOL_ID,
        "anchor_pos_failure": {
            "comparison": ">",
            "threshold_upright_m": STRICT_ADAPTIVE_THRESHOLD_M,
            "threshold_low_m": STRICT_ADAPTIVE_DOWN_THRESHOLD_M,
            "root_height_threshold_m": STRICT_ROOT_HEIGHT_THRESHOLD_M,
        },
        "anchor_ori_failure": {
            "comparison": ">",
            "threshold_rad_sq": STRICT_ANCHOR_ORI_SQ_THRESHOLD,
            "formula": "geodesic_angle(ref_pelvis, sim_pelvis)^2",
        },
        "ee_body_pos_failure": {
            "comparison": ">",
            "threshold_upright_m": STRICT_ADAPTIVE_THRESHOLD_M,
            "threshold_low_m": STRICT_ADAPTIVE_DOWN_THRESHOLD_M,
            "root_height_threshold_m": STRICT_ROOT_HEIGHT_THRESHOLD_M,
            "body_names": list(STRICT_EE_BODY_NAMES),
        },
        "foot_pos_xyz_failure": {
            "comparison": ">",
            "threshold_m": STRICT_FOOT_POS_XYZ_THRESHOLD_M,
            "body_names": list(STRICT_FOOT_BODY_NAMES),
        },
        "active_terminations": list(STRICT_TERMINATION_NAMES),
        "native_failure_union": "failed_strict | failed_unified",
        "end_effector_termination": True,
        "obs_noise_enabled": False,
        "sliding_friction": 1.0,
        "start": "first frame of each explicit full clip; fixed lane identity",
        "policy": "deterministic action; checkpoint observation/action ABI and gain retained",
        "physics": "fixed model and sliding friction 1.0; no DR or stochastic reset perturbation",
        "env_overrides": {
            key: {"before": before.get(key), "after": value}
            for key, value in after.items()
            if before.get(key) != value
        },
    }


def _identity(path):
    path = Path(path)
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def materialize_friction_scene(source, output, *, friction: float = 1.0):
    """通过独立 MJCF 冷路径改变滑动摩擦，绝不原地改旧 XML/活跃 backend。"""
    import mujoco

    if isinstance(friction, bool) or not isinstance(friction, (int, float)):
        raise ValueError(f"friction must be a positive finite number, got {friction!r}")
    friction_val = float(friction)
    if not math.isfinite(friction_val) or friction_val <= 0.0:
        raise ValueError(f"friction must be a positive finite number, got {friction!r}")
    friction_str = f"{friction_val:g}"

    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    source = Path(source).resolve(strict=True)
    original = mujoco.MjModel.from_xml_path(str(source))
    old_friction = original.geom_friction.copy()
    old_pair = original.pair_friction.copy()
    includes = []

    def expanded(path, ancestors=()):
        path = Path(path).resolve(strict=True)
        if path in ancestors:
            raise ValueError("Cyclic MJCF include")
        includes.append(_identity(path))
        root = ET.parse(path).getroot()
        for parent in list(root.iter()):
            for node in list(parent):
                if node.tag != "include":
                    continue
                child = expanded(path.parent / node.attrib["file"], (*ancestors, path))
                index = list(parent).index(node)
                parent.remove(node)
                for offset, element in enumerate(child):
                    parent.insert(index + offset, element)
        return root

    tree = expanded(source)
    compilers = list(tree.iter("compiler"))
    if not compilers:
        compilers = [ET.SubElement(tree, "compiler")]
    for compiler in compilers:
        for directory in ("meshdir", "texturedir"):
            compiler.set(directory, str((source.parent / compiler.get(directory, ".")).resolve()))
    # Preserve all numeric source strings. mj_saveLastXML rounds some model
    # quaternions to six decimals, changing contact geometry on real SONIC assets.
    # MuJoCo's default sliding friction is 1.0; update every explicit declaration
    # (and set an explicit sliding friction on unannotated worldbody geoms when
    # friction != 1.0) rather than modifying torsional/rolling axes.
    for tag, components in (("geom", 1), ("pair", 2)):
        for element in tree.iter(tag):
            declared = element.get("friction")
            if declared is not None:
                values = declared.split()
                values[: min(components, len(values))] = [friction_str] * min(components, len(values))
                element.set("friction", " ".join(values))
            elif tag == "geom" and friction_val != 1.0 and element.get("class") is None:
                element.set("friction", friction_str)
    ET.ElementTree(tree).write(output, encoding="utf-8", xml_declaration=True)
    actual = mujoco.MjModel.from_xml_path(str(output))
    np.testing.assert_allclose(actual.geom_friction[:, 0], friction_val, rtol=0.0, atol=1e-7)
    np.testing.assert_array_equal(actual.geom_friction[:, 1:], old_friction[:, 1:])
    np.testing.assert_allclose(actual.pair_friction[:, :2], friction_val, rtol=0.0, atol=1e-7)
    np.testing.assert_array_equal(actual.pair_friction[:, 2:], old_pair[:, 2:])
    # Only friction may change; the independently loaded physical model must
    # match bit-for-bit for these state, actuation and contact-geometry fields.
    fields = (
        "qpos0",
        "key_qpos",
        "body_mass",
        "body_inertia",
        "body_pos",
        "body_quat",
        "jnt_range",
        "dof_damping",
        "dof_armature",
        "dof_frictionloss",
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_ctrlrange",
        "actuator_gear",
        "geom_size",
        "geom_pos",
        "geom_quat",
        "geom_solref",
        "geom_solimp",
    )
    max_errors = {}
    for field in fields:
        left, right = np.asarray(getattr(original, field)), np.asarray(getattr(actual, field))
        np.testing.assert_array_equal(right, left, err_msg=field)
        max_errors[field] = float(np.max(np.abs(right - left), initial=0.0))
    physics_options = {}
    for field in (
        "timestep",
        "gravity",
        "integrator",
        "solver",
        "cone",
        "iterations",
        "ls_iterations",
        "tolerance",
        "ls_tolerance",
        "impratio",
        "disableflags",
        "enableflags",
    ):
        left, right = getattr(original.opt, field), getattr(actual.opt, field)
        np.testing.assert_array_equal(right, left, err_msg=field)
        physics_options[field] = np.asarray(right).tolist()
    return {
        "source": _identity(source),
        "materialized": _identity(output),
        "source_xmls": includes,
        "method": "expanded independent MJCF; only explicit sliding-friction values and asset-directory paths changed",
        "sliding_coefficient": friction_val,
        "scope": "all geoms and both explicit-pair tangential coefficients",
        "torsional_rolling": "unchanged",
        "geom_friction_before": old_friction.tolist(),
        "geom_friction_after": actual.geom_friction.tolist(),
        "pair_friction_before": old_pair.tolist(),
        "pair_friction_after": actual.pair_friction.tolist(),
        "non_friction_roundtrip_max_abs": max_errors,
        "unchanged_physics_options": physics_options,
    }


def _array(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    if hasattr(value, "numpy"):
        return value.numpy()
    return np.asarray(value)


def runtime_evidence(env, command, clip_indices, *, initial):
    """读取已构造的 manager 与设备物理参数；仅 config 声明不能代替此证据。"""
    from flashmimic.tasks.tensor_command import SonicEvaluationMotionSampler

    if not isinstance(command.tensor_sampler, SonicEvaluationMotionSampler):
        raise ValueError("SuperMimic evaluation requires the fixed full-clip sampler")
    expected_frames = command.motion.clip_offsets[clip_indices]
    np.testing.assert_array_equal(_array(command.tensor_sampler.evaluation_frames), expected_frames)
    if initial:
        np.testing.assert_array_equal(_array(command.time_steps), expected_frames)
        np.testing.assert_array_equal(_array(env.state.info["steps"]), 0)
    params = command.cfg.params
    if params.tokenizer_enable_corruption or not params.truncate_on_clip_end:
        raise ValueError("SuperMimic tokenizer/clip-end settings differ at runtime")
    ranges = {
        "pose_range": params.pose_range,
        "velocity_range": params.velocity_range,
        "joint_position_range": params.joint_position_range,
        "joint_default_position_range": params.joint_default_position_range,
    }
    for name, value in ranges.items():
        values = list(value.values()) if isinstance(value, dict) else value
        if np.asarray(values).size and np.any(np.asarray(values) != 0):
            raise ValueError(f"SuperMimic runtime reset perturbation remains: {name}")
    np.testing.assert_array_equal(params.encoder_sample_probs, [1, 0, 0])
    np.testing.assert_array_equal(_array(command.encoder_index), [[1, 0, 0]] * env.num_envs)
    observations = {}
    for name, group in env.observation_manager.cfg.items():
        if group is None:
            continue
        if group.enable_corruption:
            raise ValueError(f"Runtime observation corruption remains in {name}")
        observations[name] = {"enable_corruption": False, "terms": {}}
        for term_name, term in group.terms.items():
            if term is None:
                continue
            if term.noise is not None or term.delay_max_lag or term.delay_hold_prob:
                raise ValueError(f"Runtime observation noise/delay remains in {name}/{term_name}")
            observations[name]["terms"][term_name] = {"noise": None, "delay_max_lag": 0}
    events = {str(k): list(v) for k, v in env.event_manager.active_terms.items()}
    if any(events.values()):
        raise ValueError("SuperMimic evaluation has active event randomization")
    for field in ("curriculum", "reset_owners"):
        if any(value is not None for value in getattr(env.cfg, field).values()):
            raise ValueError(f"SuperMimic evaluation has active {field}")
    if set(env.termination_manager.active_terms) != set(TERMINATION_NAMES):
        raise ValueError("SuperMimic runtime termination terms differ from the protocol")
    action = env.cfg.actions["joint_pos"]
    if action.simulate_action_latency:
        raise ValueError("SuperMimic evaluation has action latency enabled")
    backend = env.backend
    # Public MJWarp.model is the actual device model. get_geom_friction alone
    # only returns the canonical CPU model and cannot establish live values.
    device_model = backend.model
    device_friction = _array(device_model.geom_friction)
    canonical_friction = backend.get_geom_friction()
    np.testing.assert_array_equal(device_friction[..., 0], 1.0)
    np.testing.assert_array_equal(canonical_friction[..., 0], 1.0)
    np.testing.assert_array_equal(
        device_friction, np.broadcast_to(canonical_friction, device_friction.shape)
    )
    device_pairs = _array(device_model.pair_friction)
    if device_pairs.size:
        np.testing.assert_array_equal(device_pairs[..., :2], 1.0)
    options = {}
    for name in ("timestep", "gravity", "integrator", "solver", "iterations", "tolerance"):
        if hasattr(device_model.opt, name):
            options[name] = _array(getattr(device_model.opt, name)).tolist()
    return {
        "phase": "after_initial_reset" if initial else "after_replay",
        "backend": backend.backend_type,
        "scene_model": _identity(backend.get_scene_model_file()),
        "physics_readback_api": "backend.model device fields + backend.get_geom_friction",
        "device_geom_friction": device_friction.tolist(),
        "canonical_geom_friction": np.asarray(canonical_friction).tolist(),
        "device_pair_friction": device_pairs.tolist(),
        "device_physics_options": options,
        "fixed_clip_start_frames": _array(command.tensor_sampler.evaluation_frames).tolist(),
        "observations": observations,
        "tokenizer_enable_corruption": params.tokenizer_enable_corruption,
        "reset_perturbation_ranges": {
            k: dict(v) if isinstance(v, dict) else list(v) for k, v in ranges.items()
        },
        "encoder_index": _array(command.encoder_index).tolist(),
        "active_events": events,
        "termination_terms": list(env.termination_manager.active_terms),
        "simulate_action_latency": action.simulate_action_latency,
        "action_gain": getattr(action, "normalized_action_gain", None),
        "action_mode": getattr(action, "normalized_action_mode", None),
        "sim_dt": env.cfg.sim_dt,
        "ctrl_dt": env.cfg.ctrl_dt,
        "reset_joint_limit_note": "Native motion reset retains its joint soft-limit clamp; zero perturbation does not remove this deterministic constraint",
    }


def disable_training_terms(cfg: Any) -> dict[str, Any]:
    """Disable training-only failure sampling, DR events, and push perturbations for evaluation."""
    params = cfg.env.commands.motion.params
    before: dict[str, bool] = {}
    for key in (
        "official_failure_sampling",
        "official_physics_randomization",
        "return_sampling",
        "return_replay_weights",
        "q_disagreement_coverage",
    ):
        if key in params:
            before[key] = bool(params[key])
            params[key] = False
    for key in ("official_push", "official_partial_physics", "parity_friction"):
        if "events" in cfg.env and key in cfg.env.events:
            before[key] = cfg.env.events[key] is not None
            cfg.env.events[key] = None
    return {"training": before, "evaluation": {key: False for key in before}}
