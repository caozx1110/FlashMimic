"""SONIC 的 release 顺序到 TorchEnv actuator 顺序映射。"""

import math
from dataclasses import dataclass
from numbers import Real

import torch
from unilab.tasks.motion_tracking.common.manager_terms import MotionJointPositionAction

from .actions import SONIC_JOINT_ORDER, SONIC_JOINT_TO_POLICY, SonicMotionJointPositionActionCfg
from .device_checks import require


def normalized_action_parameters(cfg) -> tuple[str, float]:
    mode = getattr(cfg, "normalized_action_mode", "direct")
    if mode == "reference_residual" and not hasattr(cfg, "normalized_action_gain"):
        raise ValueError("reference_residual requires explicit normalized_action_gain")
    gain = getattr(cfg, "normalized_action_gain", 20.0)
    if not isinstance(mode, str) or mode not in {"direct", "reference_residual"}:
        raise ValueError("normalized_action_mode must be direct or reference_residual")
    if isinstance(gain, bool) or not isinstance(gain, Real) or not math.isfinite(gain):
        raise ValueError("normalized_action_gain must be finite and in (0,20]")
    if not 0 < gain <= 20:
        raise ValueError("normalized_action_gain must be finite and in (0,20]")
    if mode == "direct" and gain != 20:
        raise ValueError("direct normalized actions require gain 20")
    gmax = getattr(cfg, "normalized_action_gain_max", None)
    if gmax is not None and (
        mode != "reference_residual" or isinstance(gmax, bool) or not isinstance(gmax, Real)
        or not math.isfinite(gmax) or not gain <= gmax <= 20
    ):
        raise ValueError("normalized_action_gain_max needs reference_residual and gain <= max <= 20")
    bound = getattr(cfg, "normalized_action_atanh_bound", None)
    if bound is not None and (
        mode != "reference_residual" or gmax is not None or isinstance(bound, bool)
        or not isinstance(bound, Real) or not math.isfinite(bound) or not gain < bound <= 20
    ):
        raise ValueError("normalized_action_atanh_bound needs reference_residual, no gain_max, gain < bound <= 20")
    gate = getattr(cfg, "normalized_action_gain_max_gate", None)
    if gate is not None and (gmax is None or not isinstance(gate, str) or gate != "tracking_error"):
        raise ValueError("normalized_action_gain_max_gate must be None or tracking_error and needs gain_max")
    return mode, float(gain)


@dataclass(kw_only=True)
class SonicTensorJointPositionActionCfg(SonicMotionJointPositionActionCfg):
    normalized_action_mode: str = "direct"
    normalized_action_gain: float = 20.0
    # Reference joint-velocity feedforward time constant tau = Kd/Kp (s). The PD target
    # becomes q_ref + tau*qd_ref + residual, so kp*(q* - q) - kd*qd == kp*(q_ref+res-q) + kd*(qd_ref-qd):
    # the position actuator damps toward the reference velocity instead of zero. 0 disables.
    reference_velocity_feedforward: float = 0.0
    # Soft-knee residual map: physical residual = g0*a + (g1 - g0)*a*|a|^2 with g0 =
    # normalized_action_gain and g1 = this value. Slope at a=0 stays g0 (resolution and exploration
    # noise as the linear map), reach at |a|=1 is g1. None keeps the linear map.
    normalized_action_gain_max: float | None = None
    # Training-only execution-side disturbance. i.i.d. Gaussian noise with this std (same
    # residual units as normalized_action_gain * a) is added to the physical residual after the
    # policy's action; the policy, its log-prob and the replay action are unchanged. Disabled when the
    # motion command runs full-clip evaluation (evaluation_clip_indices set). 0 disables.
    execution_noise_std: float = 0.0
    # Constant-physical-noise residual map: physical residual = clamp(g0*atanh(a), +-bound)
    # with a clamped to +-(1-1e-6). Since a = tanh(u) for the actor Gaussian pre-activation u, this
    # makes the residual linear in u (slope g0) up to |u| = bound/g0, so exploration noise in physical
    # units no longer collapses by tanh'(u) near the action bound. Actor, log-prob and replay action are
    # unchanged (the map is a fixed bijection of a inside the bound). None keeps the linear map.
    normalized_action_atanh_bound: float | None = None
    # Error-gated outer range of the soft knee. "tracking_error" sets, per joint,
    # g_eff = g0 + (g1 - g0)*clip(e, 0, 1) with e = |q - q_ref| / (g0*scale), i.e. the current joint
    # error in residual units over the base gain's full-scale correction, and residual =
    # g0*a + (g_eff - g0)*a*|a|^2. q is the newest noisy actor joint_pos frame (q - default, policy
    # order), q_ref the actor reference slice, so the map stays a function of the actor observation:
    # tracking well it is the linear g0 map, lagging by >= g0 full scale it is the full g1 soft knee.
    # Needs normalized_action_gain_max. None keeps the ungated soft knee.
    normalized_action_gain_max_gate: str | None = None

    def __post_init__(self):
        super().__post_init__()
        normalized_action_parameters(self)
        std = self.execution_noise_std
        if isinstance(std, bool) or not isinstance(std, Real) or not math.isfinite(std) or not 0.0 <= std <= 5.0:
            raise ValueError("execution_noise_std must be finite and in [0, 5]")
        if std > 0.0 and self.normalized_action_mode != "reference_residual":
            raise ValueError("execution_noise_std needs reference_residual actions")

    def build(self, env):
        return SonicTensorJointPositionAction(self, env)


class SonicTensorJointPositionAction(MotionJointPositionAction):
    def __init__(self, cfg, env):
        cfg.__post_init__()
        super().__init__(cfg, env)
        if tuple(self.target_names) != SONIC_JOINT_ORDER:
            raise ValueError("SONIC actuator targets must have canonical joint order")
        self._policy_to_target = torch.tensor(SONIC_JOINT_TO_POLICY, device=self._device)

    def refresh_default_position_offset(self):
        """Startup 校准偏置同步到实际 actuator 顺序，保持逐环境默认值。"""
        if not self.cfg.use_default_offset:
            raise ValueError("Official default-position randomization requires use_default_offset")
        self._offset = (
            self._entity.data.default_joint_pos(self._device)
            .index_select(1, self._target_index)
            .clone()
        )

    def process_actions(self, actions):
        if not isinstance(actions, torch.Tensor) or actions.shape != self._raw_actions.shape:
            raise ValueError("SONIC action must be a device tensor with shape (num_envs,29)")
        require(
            self._env,
            torch.isfinite(actions).all(),
            "sonic_action_finite",
            "SONIC action contains NaN or Inf",
        )
        super().process_actions(
            actions.clamp(-self.cfg.action_clip_value, self.cfg.action_clip_value).index_select(
                1, self._policy_to_target
            )
        )


FlashMimicJointPositionActionCfg = SonicTensorJointPositionActionCfg
FlashMimicJointPositionAction = SonicTensorJointPositionAction
