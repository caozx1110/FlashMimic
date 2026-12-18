"""保持 SONIC release 定义的 TorchEnv reward 和 termination。"""

from __future__ import annotations

import math

import torch
from unilab.base.reset_selection import is_reset_selection
from unilab.managers import ManagerTermBase
from unilab.utils.math import (
    quat_apply,
    quat_apply_inverse,
    quat_conjugate,
    quat_mul,
)

from .constants import (
    SONIC_ANKLE_JOINT_NAMES,
    SONIC_VR_POINT_BODY_NAMES,
    SONIC_VR_POINT_OFFSETS,
    SONIC_FOOT_BODY_NAMES,
    SONIC_KNEE_BODY_NAMES,
    SONIC_LIMB_SEGMENT_PAIRS,
    SONIC_WHOLEBODY_5POINT_BODY_NAMES,
    SONIC_WHOLEBODY_5POINT_OFFSETS,
    SONIC_WHOLEBODY_7POINT_BODY_NAMES,
    SONIC_WHOLEBODY_7POINT_DISTAL_MASK,
    SONIC_WHOLEBODY_7POINT_OFFSETS,
    SONIC_WHOLEBODY_14BODY_BODY_NAMES,
    SONIC_WHOLEBODY_14BODY_OFFSETS,
)
from .tensor_observations import _command


def sonic_anchor_height_adaptive(
    env,
    command_name,
    threshold,
    threshold_adaptive=False,
    down_threshold=0.5,
    root_height_threshold=1.0,
):
    c = _command(env, command_name)
    error = (c.anchor_pos_w[:, 2] - c.robot_anchor_pos_w[:, 2]).abs()
    limit = (
        torch.where(c.running_ref_root_height < root_height_threshold, down_threshold, threshold)
        if threshold_adaptive
        else threshold
    )
    return error > limit


def sonic_anchor_ori_full(env, command_name, threshold, asset_cfg=None):
    c = _command(env, command_name)
    diff = quat_mul(c.anchor_quat_w, quat_conjugate(c.robot_anchor_quat_w))
    # atan2形式与旧NumPy quaternion error一致，q和-q表示同一旋转。
    angle = 2 * torch.atan2(torch.linalg.vector_norm(diff[:, 1:], dim=-1), diff[:, 0].abs())
    return angle.square() > threshold


class _BodyTerm(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(env)
        self.command_name = cfg.params.get("command_name", "motion")
        c = _command(env, self.command_name)
        self.body_ids = torch.tensor(
            [c.cfg.body_names.index(name) for name in cfg.params["body_names"]], device=env.device
        )

    def command(self, env, command_name):
        if command_name != self.command_name:
            raise ValueError("SONIC term command identity changed after binding")
        return _command(env, command_name)


class sonic_body_height_adaptive(_BodyTerm):
    def __call__(
        self,
        env,
        command_name,
        threshold,
        threshold_adaptive=False,
        down_threshold=0.5,
        root_height_threshold=0.5,
        body_names=None,
    ):
        c = self.command(env, command_name)
        error = (
            c.body_pos_relative_w.index_select(1, self.body_ids)[..., 2]
            - c.robot_body_pos_w.index_select(1, self.body_ids)[..., 2]
        ).abs()
        limit = (
            torch.where(
                c.running_ref_root_height[:, None] < root_height_threshold,
                down_threshold,
                threshold,
            )
            if threshold_adaptive
            else threshold
        )
        return (error > limit).any(-1)


class sonic_foot_pos_xyz(_BodyTerm):
    def __call__(self, env, command_name, threshold, body_names=None):
        c = self.command(env, command_name)
        error = c.body_pos_relative_w.index_select(
            1, self.body_ids
        ) - c.robot_body_pos_w.index_select(1, self.body_ids)
        return (torch.linalg.vector_norm(error, dim=-1) > threshold).any(-1)


class anti_shake_ang_vel(_BodyTerm):
    def __call__(self, env, command_name, body_names, threshold=1.5):
        c = self.command(env, command_name)
        speed = torch.linalg.vector_norm(
            c.robot_body_ang_vel_w.index_select(1, self.body_ids), dim=-1
        )
        return (speed - threshold).clamp_min(0).square().mean(-1)


class tracking_vr_5point_local(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(env)
        c = _command(env, cfg.params["command_name"])
        self.body_ids = torch.tensor(
            [c.cfg.body_names.index(n) for n in SONIC_VR_POINT_BODY_NAMES], device=env.device
        )
        self.offsets = torch.tensor(SONIC_VR_POINT_OFFSETS.copy(), device=env.device)[None]

    def __call__(self, env, command_name, std=0.1, body_names=SONIC_VR_POINT_BODY_NAMES):
        if tuple(body_names) != SONIC_VR_POINT_BODY_NAMES:
            raise ValueError("SONIC VR reward requires release point names")
        c = _command(env, command_name)
        ref = c.body_pos_w.index_select(1, self.body_ids) + quat_apply(
            c.body_quat_w.index_select(1, self.body_ids), self.offsets
        )
        robot = c.robot_body_pos_w.index_select(1, self.body_ids) + quat_apply(
            c.robot_body_quat_w.index_select(1, self.body_ids), self.offsets
        )
        ref = quat_apply_inverse(c.anchor_quat_w[:, None], ref - c.anchor_pos_w[:, None])
        robot = quat_apply_inverse(
            c.robot_anchor_quat_w[:, None], robot - c.robot_anchor_pos_w[:, None]
        )
        return torch.exp(-(ref - robot).square().sum(-1).mean(-1) / std**2)


class tracking_wholebody_5point_local(ManagerTermBase):
    """Whole-body symmetric 5-point pelvis-local tracking (head + 2 wrists + 2 ankles)."""

    def __init__(self, cfg, env):
        super().__init__(env)
        c = _command(env, cfg.params["command_name"])
        self.body_ids = torch.tensor(
            [c.cfg.body_names.index(n) for n in SONIC_WHOLEBODY_5POINT_BODY_NAMES],
            device=env.device,
        )
        self.offsets = torch.tensor(
            SONIC_WHOLEBODY_5POINT_OFFSETS.copy(), device=env.device
        )[None]

    def __call__(
        self, env, command_name, std=0.1, body_names=SONIC_WHOLEBODY_5POINT_BODY_NAMES
    ):
        if tuple(body_names) != SONIC_WHOLEBODY_5POINT_BODY_NAMES:
            raise ValueError("SONIC wholebody 5-point reward requires wholebody 5-point names")
        c = _command(env, command_name)
        ref = c.body_pos_w.index_select(1, self.body_ids) + quat_apply(
            c.body_quat_w.index_select(1, self.body_ids), self.offsets
        )
        robot = c.robot_body_pos_w.index_select(1, self.body_ids) + quat_apply(
            c.robot_body_quat_w.index_select(1, self.body_ids), self.offsets
        )
        ref = quat_apply_inverse(c.anchor_quat_w[:, None], ref - c.anchor_pos_w[:, None])
        robot = quat_apply_inverse(
            c.robot_anchor_quat_w[:, None], robot - c.robot_anchor_pos_w[:, None]
        )
        return torch.exp(-(ref - robot).square().sum(-1).mean(-1) / std**2)


class tracking_wholebody_7point_multiscale_local(ManagerTermBase):
    """Per-point multiscale pelvis-local 7-point tracking (head + 2 wrists + 2 knees + 2 ankles).

    Computes the narrow + wide Gaussian kernel per keypoint before averaging across the 7 points,
    preserving the exact 1.0 zero-error ceiling (weight 2.0 -> 2.0) while eliminating both 1/5
    single-limb dilution and Gaussian gradient vanishing above 25 cm.
    """

    def __init__(self, cfg, env):
        super().__init__(env)
        c = _command(env, cfg.params["command_name"])
        self.body_ids = torch.tensor(
            [c.cfg.body_names.index(n) for n in SONIC_WHOLEBODY_7POINT_BODY_NAMES],
            device=env.device,
        )
        self.offsets = torch.tensor(
            SONIC_WHOLEBODY_7POINT_OFFSETS.copy(), device=env.device
        )[None]
        self._init_std = float(cfg.params.get("std", 0.1))
        raw_distal = cfg.params.get("distal_std", None)
        if raw_distal is not None:
            if isinstance(raw_distal, bool) or not isinstance(raw_distal, (int, float)):
                raise TypeError(
                    f"tracking_wholebody_7point_multiscale_local distal_std must be a real number, got {raw_distal!r}"
                )
            d_val = float(raw_distal)
            if not (math.isfinite(d_val) and d_val > 0.0):
                raise ValueError(
                    f"tracking_wholebody_7point_multiscale_local distal_std must be finite and positive, got {raw_distal!r}"
                )
            self._init_distal_std: float | None = d_val
            self.narrow_denom: torch.Tensor | None = torch.tensor(
                [
                    (d_val * d_val) if is_distal else (self._init_std * self._init_std)
                    for is_distal in SONIC_WHOLEBODY_7POINT_DISTAL_MASK
                ],
                dtype=torch.float32,
                device=env.device,
            )[None]
        else:
            self._init_distal_std = None
            self.narrow_denom = None

    def __call__(
        self,
        env,
        command_name,
        std=0.1,
        std_wide=0.3,
        wide_fraction=0.3,
        body_names=SONIC_WHOLEBODY_7POINT_BODY_NAMES,
        distal_std=None,
    ):
        if tuple(body_names) != SONIC_WHOLEBODY_7POINT_BODY_NAMES:
            raise ValueError("SONIC wholebody 7-point reward requires wholebody 7-point names")
        if not (std > 0.0 and std_wide > 0.0 and 0.0 <= wide_fraction <= 1.0):
            raise ValueError(
                f"multiscale 7-point kernel: std={std}, std_wide={std_wide}, wide_fraction={wide_fraction}"
            )
        if distal_std is not None:
            if isinstance(distal_std, bool) or not isinstance(distal_std, (int, float)):
                raise TypeError(
                    f"tracking_wholebody_7point_multiscale_local distal_std must be a real number, got {distal_std!r}"
                )
            d_val = float(distal_std)
            if not (math.isfinite(d_val) and d_val > 0.0):
                raise ValueError(
                    f"tracking_wholebody_7point_multiscale_local distal_std must be finite and positive, got {distal_std!r}"
                )
        else:
            d_val = None
        c = _command(env, command_name)
        ref = c.body_pos_w.index_select(1, self.body_ids) + quat_apply(
            c.body_quat_w.index_select(1, self.body_ids), self.offsets
        )
        robot = c.robot_body_pos_w.index_select(1, self.body_ids) + quat_apply(
            c.robot_body_quat_w.index_select(1, self.body_ids), self.offsets
        )
        ref = quat_apply_inverse(c.anchor_quat_w[:, None], ref - c.anchor_pos_w[:, None])
        robot = quat_apply_inverse(
            c.robot_anchor_quat_w[:, None], robot - c.robot_anchor_pos_w[:, None]
        )
        err_sq = (ref - robot).square().sum(dim=-1)
        if d_val is None:
            narrow = torch.exp(-err_sq / (std * std))
        else:
            if (
                self.narrow_denom is not None
                and float(std) == self._init_std
                and d_val == self._init_distal_std
            ):
                denom = self.narrow_denom
            else:
                denom = err_sq.new_tensor(
                    [
                        (d_val * d_val) if is_distal else (float(std) * float(std))
                        for is_distal in SONIC_WHOLEBODY_7POINT_DISTAL_MASK
                    ]
                )[None]
            narrow = torch.exp(-err_sq / denom)
        if wide_fraction == 0.0:
            return narrow.mean(dim=-1)
        wide = torch.exp(-err_sq / (std_wide * std_wide))
        return ((1.0 - wide_fraction) * narrow + wide_fraction * wide).mean(dim=-1)


class tracking_wholebody_14body_multiscale_local(ManagerTermBase):
    """Per-point multiscale pelvis-local 14-body tracking (7 distal + 7 proximal, normalized 2:1).

    Covers all 13 non-pelvis SONIC tracked bodies plus the virtual head point (torso_link + 0.5z),
    using per-point dual-scale Gaussian kernels (narrow + wide) weighted 2:1 (distal:proximal)
    and normalized to sum to 1.0 so the exact zero-error ceiling remains 1.0 (weight 2.0 -> 2.0).
    """

    supports_reset_selection = True

    def __init__(self, cfg, env):
        super().__init__(env)
        c = _command(env, cfg.params["command_name"])
        self.body_ids = torch.tensor(
            [c.cfg.body_names.index(n) for n in SONIC_WHOLEBODY_14BODY_BODY_NAMES],
            device=env.device,
        )
        self.offsets = torch.tensor(
            SONIC_WHOLEBODY_14BODY_OFFSETS.copy(), device=env.device
        )[None]
        pw = float(cfg.params.get("proximal_weight", 0.5))
        if not (pw > 0.0) or pw != pw or pw == float("inf"):
            raise ValueError(f"14-body proximal_weight must be finite and positive, got {pw!r}")
        self._init_proximal_weight = pw
        raw_w = torch.tensor((1.0,) * 7 + (pw,) * 7, dtype=torch.float32, device=env.device)
        self.point_weights = (raw_w / raw_w.sum())[None]

    def reset(self, env_ids=None):
        del env_ids

    def __call__(
        self,
        env,
        command_name,
        std=0.1,
        std_wide=0.3,
        wide_fraction=0.3,
        proximal_weight=0.5,
        body_names=SONIC_WHOLEBODY_14BODY_BODY_NAMES,
    ):
        if tuple(body_names) != SONIC_WHOLEBODY_14BODY_BODY_NAMES:
            raise ValueError("SONIC wholebody 14-body reward requires wholebody 14-body names")
        if float(proximal_weight) != self._init_proximal_weight:
            raise ValueError(
                f"proximal_weight mismatch: init={self._init_proximal_weight}, call={proximal_weight}"
            )
        if not (std > 0.0 and std_wide > 0.0 and 0.0 <= wide_fraction <= 1.0):
            raise ValueError(
                f"multiscale 14-body kernel: std={std}, std_wide={std_wide}, wide_fraction={wide_fraction}"
            )
        c = _command(env, command_name)
        ref = c.body_pos_w.index_select(1, self.body_ids) + quat_apply(
            c.body_quat_w.index_select(1, self.body_ids), self.offsets
        )
        robot = c.robot_body_pos_w.index_select(1, self.body_ids) + quat_apply(
            c.robot_body_quat_w.index_select(1, self.body_ids), self.offsets
        )
        ref = quat_apply_inverse(c.anchor_quat_w[:, None], ref - c.anchor_pos_w[:, None])
        robot = quat_apply_inverse(
            c.robot_anchor_quat_w[:, None], robot - c.robot_anchor_pos_w[:, None]
        )
        err_sq = (ref - robot).square().sum(dim=-1)
        narrow = torch.exp(-err_sq / (std * std))
        if wide_fraction == 0.0:
            return (narrow * self.point_weights).sum(dim=-1)
        wide = torch.exp(-err_sq / (std_wide * std_wide))
        kernel = (1.0 - wide_fraction) * narrow + wide_fraction * wide
        return (kernel * self.point_weights).sum(dim=-1)


class motion_body_ori_multiscale(ManagerTermBase):
    """Per-body dual-scale geodesic orientation kernel over all 14 tracked bodies.

    Upgrades single-scale MotionRelativeBodyOrientationErrorExp (std=0.4) in-place with
    0.5 * exp(-theta_i^2 / 0.20^2) + 0.5 * exp(-theta_i^2 / 0.45^2), keeping the exact
    1.0 zero-error ceiling and total positive reward weight unchanged.
    """

    supports_reset_selection = True

    def __init__(self, cfg, env):
        super().__init__(env)
        self.command_name = cfg.params.get("command_name", "motion")
        c = _command(env, self.command_name)
        body_names = cfg.params.get("body_names")
        if body_names is None:
            self.body_ids = None
        else:
            missing = [n for n in body_names if n not in c.cfg.body_names]
            if missing:
                raise ValueError(f"Unknown body names for motion_body_ori_multiscale: {missing}")
            self.body_ids = torch.tensor(
                [c.cfg.body_names.index(n) for n in body_names],
                dtype=torch.long,
                device=env.device,
            )

    def reset(self, env_ids=None):
        del env_ids

    def __call__(
        self,
        env,
        command_name="motion",
        std=0.2,
        std_wide=0.45,
        wide_fraction=0.5,
        body_names=None,
    ):
        del body_names
        if not (std > 0.0 and std_wide > 0.0 and 0.0 <= wide_fraction <= 1.0):
            raise ValueError(
                f"motion_body_ori_multiscale: std={std}, std_wide={std_wide}, wide_fraction={wide_fraction}"
            )
        c = _command(env, command_name)
        if self.body_ids is None:
            reference = c.body_quat_relative_w
            actual = c.robot_body_quat_w
        else:
            reference = c.body_quat_relative_w.index_select(1, self.body_ids)
            actual = c.robot_body_quat_w.index_select(1, self.body_ids)
        rel = quat_mul(quat_conjugate(reference), actual)
        xyz = torch.linalg.vector_norm(rel[..., 1:4], dim=-1)
        angle = 2.0 * torch.atan2(xyz, rel[..., 0].abs().clamp(max=1.0))
        angle_sq = angle.square()
        narrow = torch.exp(-angle_sq / (std * std))
        if wide_fraction == 0.0:
            return narrow.mean(dim=-1)
        wide = torch.exp(-angle_sq / (std_wide * std_wide))
        return ((1.0 - wide_fraction) * narrow + wide_fraction * wide).mean(dim=-1)


class upright_swing_foot_clearance_penalty(ManagerTermBase):
    """Upright-gated swing-foot clearance deficit (Smooth-L1) + airborne ground-contact penalty.

    Exempts fallAndGetUp / low crawling via sigmoid((ref_anchor_z - 0.55) / 0.04) and activates
    per foot only when ref_foot_z > 0.12 m. Returns a non-negative penalty (pair with negative weight).
    """

    supports_reset_selection = True

    def __init__(self, cfg, env):
        super().__init__(env)
        self.command_name = cfg.params.get("command_name", "motion")
        names = tuple(cfg.params.get("body_names", SONIC_FOOT_BODY_NAMES))
        if names != SONIC_FOOT_BODY_NAMES:
            raise ValueError(
                f"upright_swing_foot_clearance_penalty requires body_names={SONIC_FOOT_BODY_NAMES}"
            )
        knee_names = tuple(cfg.params.get("knee_body_names", SONIC_KNEE_BODY_NAMES))
        if knee_names != SONIC_KNEE_BODY_NAMES:
            raise ValueError(
                f"upright_swing_foot_clearance_penalty requires knee_body_names={SONIC_KNEE_BODY_NAMES}"
            )
        c = _command(env, self.command_name)
        self.foot_body_ids = torch.tensor(
            [c.cfg.body_names.index(n) for n in names], device=env.device
        )
        if all(n in c.cfg.body_names for n in knee_names):
            self.knee_body_ids = torch.tensor(
                [c.cfg.body_names.index(n) for n in knee_names], device=env.device
            )
        elif float(cfg.params.get("knee_ext3d_weight", 0.0)) > 0.0:
            raise ValueError(
                f"upright_swing_foot_clearance_penalty knee_ext3d_weight>0 requires {knee_names} in command.cfg.body_names"
            )
        else:
            self.knee_body_ids = None
        self.physics = env.backend.bind_physics_step_tensor_data(
            body_names=names,
            history_length=int(cfg.params.get("force_history", 4)),
            device=env.device,
        )

    def reset(self, env_ids=None):
        self.physics.reset(env_ids.mask if is_reset_selection(env_ids) else env_ids)

    def __call__(
        self,
        env,
        command_name="motion",
        body_names=SONIC_FOOT_BODY_NAMES,
        upright_anchor_z=0.55,
        upright_temp=0.04,
        swing_z_min=0.12,
        swing_z_span=0.08,
        clearance_margin=0.02,
        smooth_l1_beta=0.10,
        contact_z_threshold=0.15,
        contact_force_scale=25.0,
        contact_weight=1.0,
        force_history=4,
        z_weight=1.0,
        ext3d_weight=0.0,
        ext3d_margin=0.03,
        quadratic_pos=False,
        knee_body_names=SONIC_KNEE_BODY_NAMES,
        knee_ext3d_weight=0.0,
        knee_ext3d_margin=0.03,
        pos_clip_max=None,
    ):
        del force_history
        if tuple(body_names) != SONIC_FOOT_BODY_NAMES:
            raise ValueError(
                f"upright_swing_foot_clearance_penalty requires body_names={SONIC_FOOT_BODY_NAMES}"
            )
        if tuple(knee_body_names) != SONIC_KNEE_BODY_NAMES:
            raise ValueError(
                f"upright_swing_foot_clearance_penalty requires knee_body_names={SONIC_KNEE_BODY_NAMES}"
            )
        if not (upright_temp > 0.0 and swing_z_span > 0.0 and smooth_l1_beta > 0.0 and contact_force_scale > 0.0):
            raise ValueError("upright_swing_foot_clearance_penalty scale parameters must be positive")
        if (
            contact_weight < 0.0
            or z_weight < 0.0
            or ext3d_weight < 0.0
            or ext3d_margin < 0.0
            or knee_ext3d_weight < 0.0
            or knee_ext3d_margin < 0.0
        ):
            raise ValueError("upright_swing_foot_clearance_penalty weights and margins must be non-negative")
        if pos_clip_max is not None and not (math.isfinite(pos_clip_max) and pos_clip_max > 0.0):
            raise ValueError("upright_swing_foot_clearance_penalty pos_clip_max must be finite and positive")
        c = _command(env, command_name)
        u = torch.sigmoid((c.anchor_pos_w[:, 2] - upright_anchor_z) / upright_temp)
        ref_pos_w = c.body_pos_w.index_select(1, self.foot_body_ids)
        robot_pos_w = c.robot_body_pos_w.index_select(1, self.foot_body_ids)
        ref_z = ref_pos_w[..., 2]
        robot_z = robot_pos_w[..., 2]
        s = ((ref_z - swing_z_min) / swing_z_span).clamp(0.0, 1.0)
        deficit = (ref_z - robot_z - clearance_margin).clamp_min(0.0)
        if quadratic_pos:
            z_pen = deficit.square()
        else:
            z_pen = torch.where(
                deficit < smooth_l1_beta,
                0.5 * deficit.square() / smooth_l1_beta,
                deficit - 0.5 * smooth_l1_beta,
            )
        pos_pen = z_weight * z_pen
        if ext3d_weight > 0.0:
            ref_local = quat_apply_inverse(c.anchor_quat_w[:, None], ref_pos_w - c.anchor_pos_w[:, None])
            robot_local = quat_apply_inverse(
                c.robot_anchor_quat_w[:, None], robot_pos_w - c.robot_anchor_pos_w[:, None]
            )
            err3d = (robot_local - ref_local).square().sum(dim=-1).clamp_min(1e-12).sqrt()
            ext3d_deficit = (err3d - ext3d_margin).clamp_min(0.0)
            if quadratic_pos:
                ext3d_pen = ext3d_deficit.square()
            else:
                ext3d_pen = torch.where(
                    ext3d_deficit < smooth_l1_beta,
                    0.5 * ext3d_deficit.square() / smooth_l1_beta,
                    ext3d_deficit - 0.5 * smooth_l1_beta,
                )
            pos_pen = pos_pen + ext3d_weight * ext3d_pen
        if knee_ext3d_weight > 0.0:
            if self.knee_body_ids is None:
                raise ValueError(
                    f"upright_swing_foot_clearance_penalty knee_ext3d_weight>0 requires {SONIC_KNEE_BODY_NAMES}"
                )
            ref_knee_w = c.body_pos_w.index_select(1, self.knee_body_ids)
            robot_knee_w = c.robot_body_pos_w.index_select(1, self.knee_body_ids)
            ref_knee_local = quat_apply_inverse(
                c.anchor_quat_w[:, None], ref_knee_w - c.anchor_pos_w[:, None]
            )
            robot_knee_local = quat_apply_inverse(
                c.robot_anchor_quat_w[:, None], robot_knee_w - c.robot_anchor_pos_w[:, None]
            )
            knee_err3d = (robot_knee_local - ref_knee_local).square().sum(dim=-1).clamp_min(1e-12).sqrt()
            knee_deficit = (knee_err3d - knee_ext3d_margin).clamp_min(0.0)
            if quadratic_pos:
                knee_pen = knee_deficit.square()
            else:
                knee_pen = torch.where(
                    knee_deficit < smooth_l1_beta,
                    0.5 * knee_deficit.square() / smooth_l1_beta,
                    knee_deficit - 0.5 * smooth_l1_beta,
                )
            pos_pen = pos_pen + knee_ext3d_weight * knee_pen
        if pos_clip_max is not None:
            pos_pen = pos_pen.clamp(max=float(pos_clip_max))
        force = torch.linalg.vector_norm(self.physics.contact_force_history, dim=-1).amax(1)
        airborne = (ref_z > contact_z_threshold).to(force.dtype)
        contact_pen = airborne * torch.log1p(force / contact_force_scale)
        return u * (s * (pos_pen + contact_weight * contact_pen)).sum(dim=-1)


class limb_segment_direction_cosine(ManagerTermBase):
    """Generic pelvis-local distal limb bone direction cosine in [0, 1].

    Averages 0.5 * (1 + u_k . u_{k,ref}) across L/R shins (knee->ankle) and L/R forearms
    (elbow->wrist), keeping maximal sine gradient at 90-degree orientation deviations.
    """

    def __init__(self, cfg, env):
        super().__init__(env)
        self.command_name = cfg.params.get("command_name", "motion")
        raw_pairs = cfg.params.get("segment_pairs", SONIC_LIMB_SEGMENT_PAIRS)
        pairs = tuple((str(p), str(d)) for p, d in raw_pairs)
        if pairs != SONIC_LIMB_SEGMENT_PAIRS:
            raise ValueError(
                f"limb_segment_direction_cosine requires segment_pairs={SONIC_LIMB_SEGMENT_PAIRS}"
            )
        c = _command(env, self.command_name)
        self.prox_ids = torch.tensor(
            [c.cfg.body_names.index(p) for p, _ in pairs], device=env.device
        )
        self.dist_ids = torch.tensor(
            [c.cfg.body_names.index(d) for _, d in pairs], device=env.device
        )

    def __call__(
        self,
        env,
        command_name="motion",
        segment_pairs=SONIC_LIMB_SEGMENT_PAIRS,
        eps=1e-6,
    ):
        pairs = tuple((str(p), str(d)) for p, d in segment_pairs)
        if pairs != SONIC_LIMB_SEGMENT_PAIRS:
            raise ValueError(
                f"limb_segment_direction_cosine requires segment_pairs={SONIC_LIMB_SEGMENT_PAIRS}"
            )
        if not (eps > 0.0):
            raise ValueError("limb_segment_direction_cosine eps must be positive")
        c = _command(env, command_name)
        ref_vec_w = c.body_pos_w.index_select(1, self.dist_ids) - c.body_pos_w.index_select(
            1, self.prox_ids
        )
        rob_vec_w = c.robot_body_pos_w.index_select(
            1, self.dist_ids
        ) - c.robot_body_pos_w.index_select(1, self.prox_ids)
        ref_vec_l = quat_apply_inverse(c.anchor_quat_w[:, None], ref_vec_w)
        rob_vec_l = quat_apply_inverse(c.robot_anchor_quat_w[:, None], rob_vec_w)
        ref_u = ref_vec_l / torch.linalg.vector_norm(ref_vec_l, dim=-1, keepdim=True).clamp_min(eps)
        rob_u = rob_vec_l / torch.linalg.vector_norm(rob_vec_l, dim=-1, keepdim=True).clamp_min(eps)
        cos = (rob_u * ref_u).sum(dim=-1).clamp(-1.0, 1.0)
        return (0.5 * (1.0 + cos)).mean(dim=-1)


def sonic_action_rate_l2(env, action_clip_value=20.0):
    current = env.action_manager.action.clamp(-action_clip_value, action_clip_value)
    previous = env.action_manager.prev_action.clamp(-action_clip_value, action_clip_value)
    return (current - previous).square().sum(-1)


class sonic_residual_action_rate_l2(ManagerTermBase):
    """Frame-to-frame L2 change of the physical residual action (physical - base_ref).

    Decouples action-rate smoothing from reference motion velocity, eliminating the
    2 <Delta base_ref, Delta res> cross-term that otherwise rewards canceling fast
    reference leg lifts.
    """

    supports_reset_selection = True

    def __init__(self, cfg, env):
        super().__init__(env)
        del cfg
        action_dim = int(env.action_manager.total_action_dim)
        self.prev_residual = torch.zeros(
            (env.num_envs, action_dim), dtype=torch.float32, device=env.device
        )
        self._weight_scale_tensor: torch.Tensor | None = None

    def set_weight_scale_tensor(self, tensor: torch.Tensor | None) -> None:
        if tensor is not None:
            if not isinstance(tensor, torch.Tensor) or tensor.ndim != 0:
                raise ValueError("weight_scale_tensor must be a 0-D torch.Tensor or None")
            if tensor.device != self.prev_residual.device:
                raise ValueError(
                    f"weight_scale_tensor device {tensor.device} != term device {self.prev_residual.device}"
                )
        self._weight_scale_tensor = tensor

    def reset(self, env_ids=None):
        if env_ids is None:
            self.prev_residual.zero_()
        elif is_reset_selection(env_ids):
            self.prev_residual.masked_fill_(env_ids.mask[:, None], 0.0)
        else:
            self.prev_residual[env_ids] = 0.0

    def __call__(self, env, action_clip_value=20.0):
        base = getattr(env, "_sonic_last_base_action", None)
        if base is None:
            residual = env.action_manager.action
        else:
            residual = env.action_manager.action - base
        current = residual.clamp(-action_clip_value, action_clip_value)
        delta_sq = (current - self.prev_residual).square().sum(-1)
        self.prev_residual.copy_(current)
        if self._weight_scale_tensor is not None:
            delta_sq = delta_sq * self._weight_scale_tensor
        return delta_sq


class sonic_residual_action_acc_l2(ManagerTermBase):
    """Frequency-selective 2nd-order residual action acceleration penalty ||Delta^2 r_t||_2^2.

    Penalizes ||r_t - 2 r_{t-1} + r_{t-2}||_2^2 where r_t = clip(a_t - a_{base,t}, -c, c).
    Transfer function |H(e^{j omega})|^2 = 16 sin^4(omega / 2) vanishes on constant-velocity
    ramps and strongly attenuates >10 Hz jitter while sparing <=5 Hz smooth motion control.
    Supports persistent 0-D CUDA tensor weight scaling (``set_weight_scale_tensor``)
    for zero-recapture, zero-recompile CUDA-Graph delayed ramps.
    """

    supports_reset_selection = True

    def __init__(self, cfg, env):
        super().__init__(env)
        del cfg
        action_dim = int(env.action_manager.total_action_dim)
        self.prev_residual = torch.zeros(
            (env.num_envs, action_dim), dtype=torch.float32, device=env.device
        )
        self.prev2_residual = torch.zeros(
            (env.num_envs, action_dim), dtype=torch.float32, device=env.device
        )
        self._steps = torch.zeros(
            (env.num_envs,), dtype=torch.int32, device=env.device
        )
        self._weight_scale_tensor: torch.Tensor | None = None

    def set_weight_scale_tensor(self, tensor: torch.Tensor | None) -> None:
        if tensor is not None:
            if not isinstance(tensor, torch.Tensor) or tensor.ndim != 0:
                raise ValueError("weight_scale_tensor must be a 0-D torch.Tensor or None")
            if tensor.device != self.prev_residual.device:
                raise ValueError(
                    f"weight_scale_tensor device {tensor.device} != term device {self.prev_residual.device}"
                )
        self._weight_scale_tensor = tensor

    def reset(self, env_ids=None):
        if env_ids is None:
            self.prev_residual.zero_()
            self.prev2_residual.zero_()
            self._steps.zero_()
        elif is_reset_selection(env_ids):
            self.prev_residual.masked_fill_(env_ids.mask[:, None], 0.0)
            self.prev2_residual.masked_fill_(env_ids.mask[:, None], 0.0)
            self._steps.masked_fill_(env_ids.mask, 0)
        else:
            self.prev_residual[env_ids] = 0.0
            self.prev2_residual[env_ids] = 0.0
            self._steps[env_ids] = 0

    def __call__(self, env, action_clip_value=20.0):
        base = getattr(env, "_sonic_last_base_action", None)
        if base is None:
            residual = env.action_manager.action
        else:
            residual = env.action_manager.action - base
        current = residual.clamp(-action_clip_value, action_clip_value)
        valid = (self._steps >= 2).to(current.dtype)
        acc = current - 2.0 * self.prev_residual + self.prev2_residual
        penalty = acc.square().sum(-1) * valid
        self.prev2_residual.copy_(self.prev_residual)
        self.prev_residual.copy_(current)
        self._steps.add_(1).clamp_max_(2)
        if self._weight_scale_tensor is not None:
            penalty = penalty * self._weight_scale_tensor
        return penalty


class sonic_joint_pos_limits(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(env)
        asset = cfg.params["asset_cfg"]
        self.indices = asset.joint_ids
        self.limits = env.scene[asset.name].data.soft_joint_pos_limits(env.device)[
            self.indices
        ].clone()

    def __call__(
        self,
        env,
        asset_cfg=None,
        soft_limit_factor=0.9,
        reference_aware=False,
        command_name="motion",
        reference_margin=0.03,
        hard_limit_margin=0.02,
    ):
        del asset_cfg
        if reference_margin < 0.0 or hard_limit_margin < 0.0:
            raise ValueError("sonic_joint_pos_limits margins must be non-negative")
        c = _command(env, command_name)
        pos = c.robot_joint_pos[:, self.indices]
        middle = self.limits.mean(-1)
        half = (self.limits[:, 1] - self.limits[:, 0]) * (0.5 * soft_limit_factor)
        low_eff = middle - half
        high_eff = middle + half
        if reference_aware:
            q_ref = c.joint_pos[:, self.indices]
            low_floor = torch.minimum(self.limits[:, 0] + hard_limit_margin, low_eff)
            high_ceil = torch.maximum(self.limits[:, 1] - hard_limit_margin, high_eff)
            low_eff = torch.minimum(low_eff, torch.maximum(low_floor, q_ref - reference_margin))
            high_eff = torch.maximum(high_eff, torch.minimum(high_ceil, q_ref + reference_margin))
        return ((low_eff - pos).clamp_min(0) + (pos - high_eff).clamp_min(0)).sum(-1)


class sonic_feet_acc_l2(ManagerTermBase):
    supports_reset_selection = True

    def __init__(self, cfg, env):
        super().__init__(env)
        asset = cfg.params["asset_cfg"]
        if tuple(asset.joint_names) != SONIC_ANKLE_JOINT_NAMES:
            raise ValueError("SONIC feet_acc requires the four release ankle joints")
        self.physics = env.backend.bind_physics_step_tensor_data(
            joint_names=SONIC_ANKLE_JOINT_NAMES, device=env.device
        )

    def reset(self, env_ids=None):
        # A ResetSelection clears through the view's full-width bool mask.
        self.physics.reset(env_ids.mask if is_reset_selection(env_ids) else env_ids)

    def __call__(self, env, asset_cfg=None):
        return self.physics.joint_acceleration.square().sum(-1)


class sonic_swing_gated_feet_acc_l2(ManagerTermBase):
    """Per-leg reference-ankle-speed-gated ankle joint acceleration L2 penalty.

    Keeps full stance anti-shake damping (||v_ref|| ~ 0 => gate ~ 1) while releasing
    explosive swing-leg ankle acceleration (||v_ref|| > 1.5 m/s => gate -> 0).
    """

    supports_reset_selection = True

    def __init__(self, cfg, env):
        super().__init__(env)
        asset = cfg.params["asset_cfg"]
        if tuple(asset.joint_names) != SONIC_ANKLE_JOINT_NAMES:
            raise ValueError("SONIC swing-gated feet_acc requires the four release ankle joints")
        self.command_name = cfg.params.get("command_name", "motion")
        c = _command(env, self.command_name)
        self.ankle_body_ids = torch.tensor(
            [c.cfg.body_names.index(n) for n in SONIC_FOOT_BODY_NAMES], device=env.device
        )
        self.physics = env.backend.bind_physics_step_tensor_data(
            joint_names=SONIC_ANKLE_JOINT_NAMES, device=env.device
        )

    def reset(self, env_ids=None):
        self.physics.reset(env_ids.mask if is_reset_selection(env_ids) else env_ids)

    def __call__(self, env, asset_cfg=None, command_name="motion", vel_std=0.8):
        del asset_cfg
        if vel_std <= 0.0:
            raise ValueError(f"sonic_swing_gated_feet_acc_l2 vel_std must be positive, got {vel_std!r}")
        c = _command(env, command_name)
        ref_vel = c.body_lin_vel_w.index_select(1, self.ankle_body_ids)
        gate = torch.exp(-ref_vel.square().sum(dim=-1) / (vel_std * vel_std))
        acc_sq = self.physics.joint_acceleration.square()
        return gate[:, 0] * (acc_sq[:, 0] + acc_sq[:, 1]) + gate[:, 1] * (acc_sq[:, 2] + acc_sq[:, 3])


class sonic_undesired_contacts(ManagerTermBase):
    supports_reset_selection = True

    def __init__(self, cfg, env):
        super().__init__(env)
        self.physics = env.backend.bind_physics_step_tensor_data(
            body_names=tuple(cfg.params["body_names"]),
            history_length=int(cfg.params.get("history_length", 3)),
            device=env.device,
        )

    def reset(self, env_ids=None):
        # A ResetSelection clears through the view's full-width bool mask.
        self.physics.reset(env_ids.mask if is_reset_selection(env_ids) else env_ids)

    def __call__(self, env, body_names, threshold=1.0, history_length=3):
        return (
            (
                torch.linalg.vector_norm(self.physics.contact_force_history, dim=-1).amax(1)
                > threshold
            )
            .sum(-1)
            .float()
        )


def _reward_ramp(env, ramp_steps):
    """Linear reward warmup: ``min(1, common_step_counter / ramp_steps)``.

    Scales a reward term linearly from 0 to its configured weight using
    ``env.common_step_counter`` without interfering with CUDA-graph masked autoreset.
    """
    if isinstance(ramp_steps, bool) or not isinstance(ramp_steps, int) or ramp_steps <= 0:
        raise ValueError(f"ramp_steps must be a positive int, got {ramp_steps!r}")
    return min(1.0, env.common_step_counter / ramp_steps)


def motion_anchor_lin_vel_xy(env, command_name="motion", std=0.25, ramp_steps=0):
    """水平锚点线速度跟踪：参考与机器人使用 motion_global_root_pos 的同一 anchor。ramp_steps>0 时乘 _reward_ramp；0 时与原项逐位相同。"""
    c = _command(env, command_name)
    error = c.anchor_lin_vel_w[:, :2] - c.robot_anchor_lin_vel_w[:, :2]
    value = torch.exp(-error.square().sum(-1) / std**2)
    return value if ramp_steps == 0 else value * _reward_ramp(env, ramp_steps)


def motion_global_anchor_position_multiscale_exp(env, command_name="motion", std=0.3, std_wide=1.0, wide_fraction=0.5):
    """Multiscale global anchor position kernel: ``(1 - f) * exp(-e^2 / std^2) + f * exp(-e^2 / std_wide^2)``.

    Uses the same squared 3D anchor position error as UniLab's
    ``motion_global_anchor_position_error_exp``; ``wide_fraction=0`` reduces identically to it.
    """
    if not (std > 0 and std_wide > 0 and 0.0 <= wide_fraction <= 1.0):
        raise ValueError(f"multiscale root kernel: std={std}, std_wide={std_wide}, wide_fraction={wide_fraction}")
    c = _command(env, command_name)
    error = (c.anchor_pos_w - c.robot_anchor_pos_w).square().sum(dim=-1)
    narrow = torch.exp(-error / (std * std))
    if wide_fraction == 0.0:
        return narrow
    return (1.0 - wide_fraction) * narrow + wide_fraction * torch.exp(-error / (std_wide * std_wide))


def motion_anchor_ang_vel_z(env, command_name="motion", std=0.5):
    """锚点偏航角速度跟踪：参考与机器人使用 motion_anchor_lin_vel_xy 的同一 anchor。"""
    c = _command(env, command_name)
    error = c.anchor_ang_vel_w[:, 2] - c.robot_anchor_ang_vel_w[:, 2]
    return torch.exp(-error.square() / std**2)


class motion_anchor_displacement_xy(ManagerTermBase):
    """窗口位移一致性：最近 window 个控制步内锚点水平位移与参考位移之差；重置后从重置时刻起算。"""

    def __init__(self, cfg, env):
        super().__init__(env)
        self.window = int(cfg.params.get("window", 25))
        if self.window < 1:
            raise ValueError("displacement window must be positive")
        shape = (env.num_envs, self.window, 2)
        self.robot_history = torch.zeros(shape, device=env.device)
        self.reference_history = torch.zeros(shape, device=env.device)
        self.steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.cursor = torch.zeros(1, dtype=torch.long, device=env.device)
        # 最近一次调用的窗口位移误差，供 critic 观测读取；重置后为零。
        self.last_error = torch.zeros((env.num_envs, 2), device=env.device)

    supports_reset_selection = True

    def reset(self, env_ids=None):
        if env_ids is None:
            self.steps.zero_()
            self.last_error.zero_()
        elif hasattr(env_ids, "mask") and not isinstance(env_ids, torch.Tensor):
            # UniLab 1.5.10 ResetSelection (graph mode): masked full-width write.
            self.steps.masked_fill_(env_ids.mask, 0)
            self.last_error.masked_fill_(env_ids.mask[:, None], 0.0)
        else:
            self.steps[env_ids] = 0
            self.last_error[env_ids] = 0

    def __call__(self, env, command_name="motion", std=0.1, window=25, ramp_steps=0):
        c = _command(env, command_name)
        robot = c.robot_anchor_pos_w[:, :2]
        reference = c.anchor_pos_w[:, :2]
        # 张量游标与 where 赋值，避免主机同步，兼容图捕获。
        fresh = (self.steps == 0)[:, None, None]
        self.robot_history.copy_(torch.where(fresh, robot[:, None], self.robot_history))
        self.reference_history.copy_(torch.where(fresh, reference[:, None], self.reference_history))
        old_robot = self.robot_history.index_select(1, self.cursor).squeeze(1)
        old_reference = self.reference_history.index_select(1, self.cursor).squeeze(1)
        error = (robot - old_robot) - (reference - old_reference)
        self.robot_history.index_copy_(1, self.cursor, robot[:, None])
        self.reference_history.index_copy_(1, self.cursor, reference[:, None])
        self.cursor.add_(1).remainder_(self.window)
        self.steps.add_(1)
        self.last_error.copy_(error)
        value = torch.exp(-error.square().sum(-1) / std**2)
        # 升温只缩放奖励值；窗口状态与 critic 读取的 last_error 不变。
        return value if ramp_steps == 0 else value * _reward_ramp(env, ramp_steps)


def reward_group_sum(env, term_names=()):
    """Trailing critic scalar channel carrying the weighted sum of selected reward terms."""
    manager = getattr(env, "reward_manager", None)
    if manager is None:
        return torch.zeros((env.num_envs, 1), device=env.device)
    index = [manager.step_reward_names.index(name) for name in term_names]
    if not index:
        raise ValueError("reward_group_sum needs at least one reward term")
    scale = env.step_dt if manager._scale_by_dt else 1.0
    # Python-int slices only: list indexing builds a CPU index tensor, and that host-to-device copy is
    # illegal inside masked-autoreset CUDA graph capture.
    rewards = manager.step_rewards
    total = rewards[:, index[0] : index[0] + 1]
    for i in index[1:]:
        total = total + rewards[:, i : i + 1]
    return total * scale


def motion_anchor_displacement_error(env, term_name="motion_anchor_displacement_xy", std=0.1):
    """critic 特权观测：同名窗口位移奖励项最近一次的位移误差（除以 std，截断到 ±5），使该奖励对 critic 可预测；actor 不用。"""
    manager = getattr(env, "reward_manager", None)
    if manager is None:
        # 观测管理器先于奖励管理器构造，初始化时还没有窗口状态。
        return torch.zeros((env.num_envs, 2), device=env.device)
    return (manager.get_term_cfg(term_name).func.last_error / std).clamp(-5.0, 5.0)
