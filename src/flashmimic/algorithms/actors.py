"""FlashMimic actor networks: SuperMimic-style MLP and SimBaV2 hyperspherical ResRMS actors."""

from __future__ import annotations

import math
import types
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from unilab.rl.algos.flash_sac.layers import (
    NormalTanhPolicy,
    UnitBatchNorm,
    UnitLinear,
    UnitRMSNorm,
    safe_tanh_log_det_jacobian,
)
from unilab.rl.algos.flash_sac.network import FlashSACActor


def _mlp(in_dim: int, hidden: tuple[int, ...], out_dim: int | None) -> nn.Sequential:
    layers: list[nn.Module] = []
    dim = in_dim
    for width in hidden:
        layers += [nn.Linear(dim, width), nn.ELU()]
        dim = width
    if out_dim is not None:
        layers.append(nn.Linear(dim, out_dim))
    return nn.Sequential(*layers)


@torch.no_grad()
def _inplace_row_unit_ball_clamp(weight: torch.Tensor) -> None:
    """One-sided upper-bound L2 row projection: w_row /= max(1.0, ||w_row||_2)."""
    norms = torch.linalg.vector_norm(weight, ord=2, dim=-1, keepdim=True)
    weight.div_(norms.clamp_min(1.0))


def _normalize_mean_w_unit_ball(module: nn.Module) -> None:
    """Bound method for UnitLinear.normalize_parameters() that survives copy.deepcopy."""
    _inplace_row_unit_ball_clamp(module.w.weight)  # type: ignore[union-attr]


def _normalize_mean_w_noop(module: nn.Module) -> None:
    """Bound no-op normalize_parameters() for mean_init_scale != 1.0 without unit-ball clamp."""
    del module


class SuperMimicStyleActor(FlashSACActor):
    action_transform_id = "tanh"

    def __init__(
        self,
        *,
        input_dim: int,
        goal_dim: int,
        action_dim: int,
        hidden: tuple[int, ...],
        z_dim: int,
        noise_zeta_mu: float,
        noise_zeta_max: int,
        device,
        goal_bottleneck: bool = True,
        temporal_smoothness_weight: float = 0.0,
        mean_init_scale: float = 1.0,
        mean_unit_ball_clamp: bool = False,
    ):
        if not 0 < goal_dim < input_dim:
            raise ValueError("SuperMimic actor goal must be a strict trailing part of the input")
        if (
            isinstance(mean_init_scale, bool)
            or not isinstance(mean_init_scale, (int, float))
            or not math.isfinite(float(mean_init_scale))
            or float(mean_init_scale) <= 0.0
        ):
            raise ValueError(f"mean_init_scale must be a positive finite float, got {mean_init_scale!r}")
        if not isinstance(mean_unit_ball_clamp, bool):
            raise ValueError(
                f"mean_unit_ball_clamp must be a bool, got {mean_unit_ball_clamp!r}"
            )
        if (
            isinstance(temporal_smoothness_weight, bool)
            or not isinstance(temporal_smoothness_weight, (int, float))
            or not math.isfinite(float(temporal_smoothness_weight))
            or float(temporal_smoothness_weight) < 0.0
        ):
            raise ValueError(
                f"temporal_smoothness_weight must be a finite float >= 0, got {temporal_smoothness_weight!r}"
            )
        # Inherit exploration and export hooks from parent; replace embedder/encoder below.
        super().__init__(
            num_blocks=0,
            input_dim=1,
            hidden_dim=hidden[-1],
            action_dim=action_dim,
            noise_zeta_mu=noise_zeta_mu,
            noise_zeta_max=noise_zeta_max,
            device="cpu",
        )
        del self.embedder
        self.encoder = nn.ModuleList()
        self.goal_dim = int(goal_dim)
        self.obs_dim = int(input_dim) - self.goal_dim
        self.obs_norm = UnitBatchNorm(self.obs_dim)
        self.goal_norm = UnitBatchNorm(self.goal_dim)
        self.goal_bottleneck = bool(goal_bottleneck)
        self.temporal_smoothness_weight = float(temporal_smoothness_weight)
        self.register_buffer("_temporal_smoothness_weight_tensor", None, persistent=False)
        if self.goal_bottleneck:
            self.goal_encoder = _mlp(self.goal_dim, tuple(hidden), z_dim)
            self.decoder = _mlp(z_dim + self.obs_dim, tuple(hidden), None)
        else:
            # Without the 32-D goal bottleneck, concatenate normalized goal and proprioception directly.
            self.decoder = _mlp(self.obs_dim + self.goal_dim, tuple(hidden), None)
        self.post_norm = UnitRMSNorm(hidden[-1])
        self.predictor = NormalTanhPolicy(hidden_dim=hidden[-1], action_dim=action_dim)
        self.mean_init_scale = float(mean_init_scale)
        self.mean_unit_ball_clamp = bool(mean_unit_ball_clamp)
        self.to(device)
        self.normalize_parameters()
        if self.mean_init_scale != 1.0:
            with torch.no_grad():
                self.predictor.mean_w.w.weight.mul_(self.mean_init_scale)
        if self.mean_unit_ball_clamp:
            self.predictor.mean_w._unit_ball_clamp = True
            self.predictor.mean_w.normalize_parameters = types.MethodType(
                _normalize_mean_w_unit_ball, self.predictor.mean_w
            )  # type: ignore[method-assign]
        elif self.mean_init_scale != 1.0:
            self.predictor.mean_w._skip_unit_norm = True
            self.predictor.mean_w.normalize_parameters = types.MethodType(
                _normalize_mean_w_noop, self.predictor.mean_w
            )  # type: ignore[method-assign]

    def _encode(self, observations: torch.Tensor, training: bool) -> torch.Tensor:
        obs = self.obs_norm(observations[:, : self.obs_dim], training=training)
        goal = self.goal_norm(observations[:, self.obs_dim :], training=training)
        if not self.goal_bottleneck:
            return cast(torch.Tensor, self.post_norm(self.decoder(torch.cat((obs, goal), -1))))
        latent = torch.tanh(self.goal_encoder(goal))
        return cast(torch.Tensor, self.post_norm(self.decoder(torch.cat((latent, obs), -1))))

    def set_temporal_smoothness_weight_tensor(self, tensor: torch.Tensor | None) -> None:
        if tensor is not None:
            if not isinstance(tensor, torch.Tensor) or tensor.ndim != 0:
                raise ValueError(
                    "temporal_smoothness_weight_tensor must be a 0-D torch.Tensor or None"
                )
        self.register_buffer("_temporal_smoothness_weight_tensor", tensor, persistent=False)

    def forward(
        self, observations: torch.Tensor, training: bool
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        actions, info = super().forward(observations, training=training)
        ts_tensor = self._temporal_smoothness_weight_tensor
        if training and (ts_tensor is not None or self.temporal_smoothness_weight > 0.0):
            mean = info["mean"]
            if mean.shape[0] % 2 != 0:
                raise ValueError(
                    "SuperMimicStyleActor temporal_smoothness requires concatenated "
                    f"[obs; next_obs] with even batch size, got {mean.shape[0]}"
                )
            mu_t, mu_next = torch.tanh(mean).chunk(2, dim=0)
            ts_weight: torch.Tensor | float = (
                ts_tensor if ts_tensor is not None else self.temporal_smoothness_weight
            )
            ts_loss = ts_weight * (mu_next - mu_t).square().sum(-1).mean()
            info = {**info, "aux_losses": {"temporal_smoothness": ts_loss}}
        return actions, info

    def forward_actor_update(
        self, obs: torch.Tensor, next_obs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Single-path actor update forward: sample/log_prob on ``obs``, deterministic mean on ``next_obs``.

        Preserves exact BatchNorm statistics over ``[obs; next_obs]`` and bitwise-identical
        ``tanh(mean)`` temporal smoothness loss while skipping unused ``std``, ``rsample``,
        ``tanh(raw_action)``, and ``log_prob`` Jacobian on the ``next_obs`` half.
        """
        obs_all = torch.cat((obs, next_obs), dim=0)
        encoded = self._encode(obs_all, training=True)
        half = obs.shape[0]
        encoded_t = encoded[:half]
        pred = self.predictor
        mean_all = F.linear(encoded, pred.mean_w.w.weight, pred.mean_bias)
        mean_t = mean_all[:half]
        raw_log_std_t = F.linear(encoded_t, pred.std_w.w.weight, pred.std_bias)
        log_std_t = pred.log_std_min + (pred.log_std_max - pred.log_std_min) * 0.5 * (
            1.0 + torch.tanh(raw_log_std_t)
        )
        std_t = torch.exp(log_std_t)
        dist_t = torch.distributions.Normal(mean_t, std_t, validate_args=False)
        raw_action_t = dist_t.rsample()
        actions_t = torch.tanh(raw_action_t)
        log_prob_t = (
            dist_t.log_prob(raw_action_t) - safe_tanh_log_det_jacobian(raw_action_t)
        ).sum(dim=-1)
        aux_losses: dict[str, torch.Tensor] = {}
        ts_tensor = self._temporal_smoothness_weight_tensor
        if ts_tensor is not None or self.temporal_smoothness_weight > 0.0:
            mu_t, mu_next = torch.tanh(mean_all).chunk(2, dim=0)
            ts_weight: torch.Tensor | float = (
                ts_tensor if ts_tensor is not None else self.temporal_smoothness_weight
            )
            aux_losses["temporal_smoothness"] = (
                ts_weight * (mu_next - mu_t).square().sum(-1).mean()
            )
        return actions_t, log_prob_t, aux_losses


def build_actor(
    *,
    obs_dim,
    action_dim,
    device,
    goal_dim,
    hidden=(2048, 1024, 512, 256),
    z_dim=32,
    noise_zeta_mu=2.0,
    noise_zeta_max=16,
    goal_bottleneck=True,
    temporal_smoothness_weight=0.0,
    mean_init_scale=1.0,
    mean_unit_ball_clamp=False,
):
    return SuperMimicStyleActor(
        input_dim=obs_dim,
        goal_dim=goal_dim,
        action_dim=action_dim,
        hidden=tuple(int(h) for h in hidden),
        z_dim=int(z_dim),
        noise_zeta_mu=noise_zeta_mu,
        noise_zeta_max=noise_zeta_max,
        device=device,
        goal_bottleneck=bool(goal_bottleneck),
        temporal_smoothness_weight=float(temporal_smoothness_weight),
        mean_init_scale=mean_init_scale,
        mean_unit_ball_clamp=mean_unit_ball_clamp,
    )


def _l2_normalize(x: torch.Tensor, eps: float) -> torch.Tensor:
    """FP32-accumulated smooth unit-hypersphere projection (0 host-sync, CUDA Graph & BF16 safe)."""
    inv_norm = torch.rsqrt(x.float().square().sum(dim=-1, keepdim=True) + eps)
    return (x.float() * inv_norm).to(x.dtype)


class PreRMSNormResBlock(nn.Module):
    """Simba-style equal-width Pre-RMSNorm residual block (zero BatchNorm).

    When ``hyperspherical_norm=True`` (SimBaV2, ICML 2025),
    uses ``UnitLinear`` weights (unit-row-norm projected in ``normalize_parameters()``)
    and hyperspherical LERP residual projection onto the unit sphere.
    """

    def __init__(
        self,
        width: int,
        alpha_init: float = 0.2,
        *,
        hyperspherical_norm: bool = False,
        hs_eps: float = 1e-6,
        hs_lerp_init: float | None = None,
    ):
        super().__init__()
        if not isinstance(hyperspherical_norm, bool):
            raise ValueError(
                f"hyperspherical_norm must be a bool, got {hyperspherical_norm!r}"
            )
        if (
            isinstance(hs_eps, bool)
            or not isinstance(hs_eps, (int, float))
            or not math.isfinite(float(hs_eps))
            or float(hs_eps) <= 0.0
        ):
            raise ValueError(f"hs_eps must be a positive finite float, got {hs_eps!r}")
        self.hyperspherical_norm = bool(hyperspherical_norm)
        self.hs_eps = float(hs_eps)
        self.norm = UnitRMSNorm(width)
        if self.hyperspherical_norm:
            lerp_init = float(alpha_init if hs_lerp_init is None else hs_lerp_init)
            if (
                isinstance(hs_lerp_init, bool)
                or not math.isfinite(lerp_init)
                or not (0.0 < lerp_init <= 1.0)
            ):
                raise ValueError(
                    f"hs_lerp_init must be finite and in (0, 1], got {hs_lerp_init!r}"
                )
            self.fc1: nn.Module = UnitLinear(width, width)
            self.fc2: nn.Module = UnitLinear(width, width)
            self.alpha = nn.Parameter(torch.full((width,), lerp_init))
        else:
            self.fc1 = nn.Linear(width, width)
            self.fc2 = nn.Linear(width, width)
            self.alpha = nn.Parameter(torch.full((width,), float(alpha_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc2(F.silu(self.fc1(self.norm(x))))
        if not self.hyperspherical_norm:
            return x + self.alpha * h
        h_norm = _l2_normalize(h, self.hs_eps)
        alpha = self.alpha.clamp(0.0, 1.0)
        return _l2_normalize(x + alpha * (h_norm - x), self.hs_eps)


class ResRMSSuperMimicActor(FlashSACActor):
    """Equal-width Pre-RMSNorm residual actor (zero BatchNorm).

    Eliminates both the 384-dim inverted-pyramid readout bottleneck and Actor-side
    BatchNorm train/eval distribution drift (train == eval identically). Pair with
    ``algo.obs_normalization = true`` (EmpiricalNormalization) for input standardization.
    """

    action_transform_id = "tanh"

    def __init__(
        self,
        *,
        input_dim: int,
        goal_dim: int,
        action_dim: int,
        hidden_dim: int = 1536,
        num_blocks: int = 3,
        alpha_init: float = 0.2,
        noise_zeta_mu: float = 2.0,
        noise_zeta_max: int = 16,
        device="cpu",
        goal_bottleneck: bool = False,
        temporal_smoothness_weight: float = 0.0,
        temporal_acc_weight: float = 0.0,
        mean_init_scale: float = 1.0,
        mean_unit_ball_clamp: bool = False,
        hyperspherical_norm: bool = False,
        hs_eps: float = 1e-6,
        hs_lerp_init: float = 0.2,
        height_scan_dim: int = 0,
        height_hidden_dim: int = 256,
        height_gate_init: float = 0.0,
    ):
        if isinstance(height_scan_dim, bool) or not isinstance(height_scan_dim, int) or height_scan_dim < 0:
            raise ValueError(f"height_scan_dim must be a non-negative int, got {height_scan_dim!r}")
        if isinstance(height_hidden_dim, bool) or not isinstance(height_hidden_dim, int) or height_hidden_dim <= 0:
            raise ValueError(f"height_hidden_dim must be a positive int, got {height_hidden_dim!r}")
        if (
            isinstance(height_gate_init, bool)
            or not isinstance(height_gate_init, (int, float))
            or not math.isfinite(float(height_gate_init))
        ):
            raise ValueError(f"height_gate_init must be a finite float, got {height_gate_init!r}")
        proprio_dim = int(input_dim) - int(height_scan_dim)
        if not 0 < goal_dim < proprio_dim:
            raise ValueError("ResRMS actor goal must be a strict trailing part of the proprio+goal input")
        if (
            isinstance(mean_init_scale, bool)
            or not isinstance(mean_init_scale, (int, float))
            or not math.isfinite(float(mean_init_scale))
            or float(mean_init_scale) <= 0.0
        ):
            raise ValueError(f"mean_init_scale must be a positive finite float, got {mean_init_scale!r}")
        if not isinstance(mean_unit_ball_clamp, bool):
            raise ValueError(
                f"mean_unit_ball_clamp must be a bool, got {mean_unit_ball_clamp!r}"
            )
        if not isinstance(hyperspherical_norm, bool):
            raise ValueError(
                f"hyperspherical_norm must be a bool, got {hyperspherical_norm!r}"
            )
        if (
            isinstance(hs_eps, bool)
            or not isinstance(hs_eps, (int, float))
            or not math.isfinite(float(hs_eps))
            or float(hs_eps) <= 0.0
        ):
            raise ValueError(f"hs_eps must be a positive finite float, got {hs_eps!r}")
        if (
            isinstance(hs_lerp_init, bool)
            or not isinstance(hs_lerp_init, (int, float))
            or not math.isfinite(float(hs_lerp_init))
            or not (0.0 < float(hs_lerp_init) <= 1.0)
        ):
            raise ValueError(
                f"hs_lerp_init must be a finite float in (0, 1], got {hs_lerp_init!r}"
            )
        if goal_bottleneck:
            raise ValueError("ResRMSSuperMimicActor requires goal_bottleneck=False")
        if int(hidden_dim) <= 0 or int(num_blocks) < 1:
            raise ValueError(f"ResRMS requires hidden_dim>0 and num_blocks>=1, got {hidden_dim}, {num_blocks}")
        if not math.isfinite(float(alpha_init)) or float(alpha_init) <= 0.0:
            raise ValueError(f"ResRMS alpha_init must be finite and positive, got {alpha_init!r}")
        if (
            isinstance(temporal_smoothness_weight, bool)
            or not isinstance(temporal_smoothness_weight, (int, float))
            or not math.isfinite(float(temporal_smoothness_weight))
            or float(temporal_smoothness_weight) < 0.0
        ):
            raise ValueError(
                f"temporal_smoothness_weight must be a finite float >= 0, got {temporal_smoothness_weight!r}"
            )
        if (
            isinstance(temporal_acc_weight, bool)
            or not isinstance(temporal_acc_weight, (int, float))
            or not math.isfinite(float(temporal_acc_weight))
            or float(temporal_acc_weight) < 0.0
        ):
            raise ValueError(
                f"temporal_acc_weight must be a finite float >= 0, got {temporal_acc_weight!r}"
            )
        super().__init__(
            num_blocks=0,
            input_dim=1,
            hidden_dim=int(hidden_dim),
            action_dim=action_dim,
            noise_zeta_mu=noise_zeta_mu,
            noise_zeta_max=noise_zeta_max,
            device="cpu",
        )
        del self.embedder
        self.goal_dim = int(goal_dim)
        self.height_scan_dim = int(height_scan_dim)
        self.height_hidden_dim = int(height_hidden_dim)
        self.height_gate_init = float(height_gate_init)
        self.proprio_dim = proprio_dim
        self.obs_dim = proprio_dim - self.goal_dim
        self.goal_bottleneck = False
        self.hidden_dim = int(hidden_dim)
        self.num_blocks = int(num_blocks)
        self.alpha_init = float(alpha_init)
        self.temporal_smoothness_weight = float(temporal_smoothness_weight)
        self.temporal_acc_weight = float(temporal_acc_weight)
        self.register_buffer("_temporal_smoothness_weight_tensor", None, persistent=False)
        self.register_buffer("_temporal_acc_weight_tensor", None, persistent=False)
        self.hyperspherical_norm = bool(hyperspherical_norm)
        self.hs_eps = float(hs_eps)
        self.hs_lerp_init = float(hs_lerp_init)
        in_width = self.proprio_dim if self.height_scan_dim > 0 else int(input_dim)
        if self.hyperspherical_norm:
            self.in_proj: nn.Module = UnitLinear(in_width, self.hidden_dim)
        else:
            self.in_proj = nn.Linear(in_width, self.hidden_dim)
        if self.height_scan_dim > 0:
            # Opt-in zero-initialized height residual gate: preserves exact flat-ground
            # representation at init while opening smoothly during terrain co-training.
            if self.hyperspherical_norm:
                self.height_in: nn.Module | None = UnitLinear(self.height_scan_dim, self.height_hidden_dim)
                self.height_proj: nn.Module | None = UnitLinear(self.height_hidden_dim, self.hidden_dim)
            else:
                self.height_in = nn.Linear(self.height_scan_dim, self.height_hidden_dim)
                self.height_proj = nn.Linear(self.height_hidden_dim, self.hidden_dim)
            self.height_norm: nn.Module | None = UnitRMSNorm(self.height_hidden_dim)
            self.height_gate: nn.Parameter | None = nn.Parameter(
                torch.full((self.hidden_dim,), self.height_gate_init)
            )
        else:
            self.height_in = None
            self.height_norm = None
            self.height_proj = None
            self.height_gate = None
        self.in_norm = UnitRMSNorm(self.hidden_dim)
        self.encoder = nn.ModuleList(
            [
                PreRMSNormResBlock(
                    self.hidden_dim,
                    alpha_init=self.alpha_init,
                    hyperspherical_norm=self.hyperspherical_norm,
                    hs_eps=self.hs_eps,
                    hs_lerp_init=self.hs_lerp_init if self.hyperspherical_norm else None,
                )
                for _ in range(self.num_blocks)
            ]
        )
        self.post_norm = UnitRMSNorm(self.hidden_dim)
        self.predictor = NormalTanhPolicy(hidden_dim=self.hidden_dim, action_dim=action_dim)
        self.mean_init_scale = float(mean_init_scale)
        self.mean_unit_ball_clamp = bool(mean_unit_ball_clamp)
        self.to(device)
        self.normalize_parameters()
        if self.mean_init_scale != 1.0:
            with torch.no_grad():
                self.predictor.mean_w.w.weight.mul_(self.mean_init_scale)
        if self.mean_unit_ball_clamp:
            self.predictor.mean_w._unit_ball_clamp = True
            self.predictor.mean_w.normalize_parameters = types.MethodType(
                _normalize_mean_w_unit_ball, self.predictor.mean_w
            )  # type: ignore[method-assign]
        elif self.mean_init_scale != 1.0:
            self.predictor.mean_w._skip_unit_norm = True
            self.predictor.mean_w.normalize_parameters = types.MethodType(
                _normalize_mean_w_noop, self.predictor.mean_w
            )  # type: ignore[method-assign]

    def _encode(self, observations: torch.Tensor, training: bool) -> torch.Tensor:
        del training  # Zero BatchNorm: train == eval identically
        if self.height_scan_dim > 0:
            assert (
                self.height_in is not None
                and self.height_norm is not None
                and self.height_proj is not None
                and self.height_gate is not None
            )
            h_main = self.in_proj(observations[:, : self.proprio_dim])
            h_terr = self.height_proj(
                F.silu(self.height_norm(self.height_in(observations[:, self.proprio_dim :])))
            )
            h = F.silu(self.in_norm(h_main + self.height_gate * h_terr))
        else:
            h = F.silu(self.in_norm(self.in_proj(observations)))
        if self.hyperspherical_norm:
            h = _l2_normalize(h, self.hs_eps)
        for block in self.encoder:
            h = block(h)
        return cast(torch.Tensor, self.post_norm(h))

    def set_temporal_smoothness_weight_tensor(self, tensor: torch.Tensor | None) -> None:
        if tensor is not None:
            if not isinstance(tensor, torch.Tensor) or tensor.ndim != 0:
                raise ValueError(
                    "temporal_smoothness_weight_tensor must be a 0-D torch.Tensor or None"
                )
        self.register_buffer("_temporal_smoothness_weight_tensor", tensor, persistent=False)

    def set_temporal_acc_weight_tensor(self, tensor: torch.Tensor | None) -> None:
        if tensor is not None:
            if not isinstance(tensor, torch.Tensor) or tensor.ndim != 0:
                raise ValueError(
                    "temporal_acc_weight_tensor must be a 0-D torch.Tensor or None"
                )
        self.register_buffer("_temporal_acc_weight_tensor", tensor, persistent=False)

    def forward(
        self, observations: torch.Tensor, training: bool
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        actions, info = super().forward(observations, training=training)
        ts_tensor = self._temporal_smoothness_weight_tensor
        if training and (ts_tensor is not None or self.temporal_smoothness_weight > 0.0):
            mean = info["mean"]
            if mean.shape[0] % 2 != 0:
                raise ValueError(
                    "ResRMSSuperMimicActor temporal_smoothness requires concatenated "
                    f"[obs; next_obs] with even batch size, got {mean.shape[0]}"
                )
            mu_t, mu_next = torch.tanh(mean).chunk(2, dim=0)
            ts_weight: torch.Tensor | float = (
                ts_tensor if ts_tensor is not None else self.temporal_smoothness_weight
            )
            ts_loss = ts_weight * (mu_next - mu_t).square().sum(-1).mean()
            info = {**info, "aux_losses": {"temporal_smoothness": ts_loss}}
        return actions, info

    def forward_actor_update(
        self,
        obs: torch.Tensor,
        next_obs: torch.Tensor,
        obs_t2: torch.Tensor | None = None,
        active_t2: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Single-path actor update forward: sample/log_prob on ``obs``, deterministic mean on future obs.

        Preserves bitwise-identical ``tanh(mean)`` temporal smoothness loss when ``temporal_acc_weight == 0``
        (2-way ``[obs; next_obs]`` concat). When ``temporal_acc_weight > 0``,
        evaluates deterministic ``[obs; next_obs; obs_t2]`` in one fused RMSNorm encoder pass and adds
        ``temporal_acc = lambda_2 * (||mu(s_{t+2}) - 2 mu(s_{t+1}) + mu(s_t)||_2^2 * active_t2).mean()``.
        """
        acc_tensor = self._temporal_acc_weight_tensor
        use_acc = acc_tensor is not None or self.temporal_acc_weight > 0.0
        half = obs.shape[0]
        if use_acc:
            if obs_t2 is None or active_t2 is None:
                raise ValueError(
                    "ResRMSSuperMimicActor temporal_acc_weight > 0 requires obs_t2 and active_t2"
                )
            obs_all = torch.cat((obs, next_obs, obs_t2), dim=0)
        else:
            obs_all = torch.cat((obs, next_obs), dim=0)
        encoded = self._encode(obs_all, training=True)
        encoded_t = encoded[:half]
        pred = self.predictor
        mean_all = F.linear(encoded, pred.mean_w.w.weight, pred.mean_bias)
        mean_t = mean_all[:half]
        raw_log_std_t = F.linear(encoded_t, pred.std_w.w.weight, pred.std_bias)
        log_std_t = pred.log_std_min + (pred.log_std_max - pred.log_std_min) * 0.5 * (
            1.0 + torch.tanh(raw_log_std_t)
        )
        std_t = torch.exp(log_std_t)
        dist_t = torch.distributions.Normal(mean_t, std_t, validate_args=False)
        raw_action_t = dist_t.rsample()
        actions_t = torch.tanh(raw_action_t)
        log_prob_t = (
            dist_t.log_prob(raw_action_t) - safe_tanh_log_det_jacobian(raw_action_t)
        ).sum(dim=-1)
        aux_losses: dict[str, torch.Tensor] = {}
        ts_tensor = self._temporal_smoothness_weight_tensor
        use_ts = ts_tensor is not None or self.temporal_smoothness_weight > 0.0
        if use_acc:
            mu_t, mu_next, mu_t2 = torch.tanh(mean_all).chunk(3, dim=0)
            if use_ts:
                ts_weight: torch.Tensor | float = (
                    ts_tensor if ts_tensor is not None else self.temporal_smoothness_weight
                )
                aux_losses["temporal_smoothness"] = (
                    ts_weight * (mu_next - mu_t).square().sum(-1).mean()
                )
            acc_weight: torch.Tensor | float = (
                acc_tensor if acc_tensor is not None else self.temporal_acc_weight
            )
            mask_t2 = active_t2.reshape(-1).to(dtype=mu_t.dtype)
            acc = mu_t2 - 2.0 * mu_next + mu_t
            aux_losses["temporal_acc"] = (
                acc_weight * (acc.square().sum(-1) * mask_t2).mean()
            )
        elif use_ts:
            mu_t, mu_next = torch.tanh(mean_all).chunk(2, dim=0)
            ts_weight = ts_tensor if ts_tensor is not None else self.temporal_smoothness_weight
            aux_losses["temporal_smoothness"] = (
                ts_weight * (mu_next - mu_t).square().sum(-1).mean()
            )
        return actions_t, log_prob_t, aux_losses


def build_resrms_actor(
    *,
    obs_dim,
    action_dim,
    device,
    goal_dim,
    hidden_dim=1536,
    num_blocks=3,
    alpha_init=0.2,
    noise_zeta_mu=2.0,
    noise_zeta_max=16,
    goal_bottleneck=False,
    temporal_smoothness_weight=0.0,
    temporal_acc_weight=0.0,
    mean_init_scale=1.0,
    mean_unit_ball_clamp=False,
    hyperspherical_norm=False,
    hs_eps=1e-6,
    hs_lerp_init=0.2,
    height_scan_dim=0,
    height_hidden_dim=256,
    height_gate_init=0.0,
):
    return ResRMSSuperMimicActor(
        input_dim=obs_dim,
        goal_dim=goal_dim,
        action_dim=action_dim,
        hidden_dim=int(hidden_dim),
        num_blocks=int(num_blocks),
        alpha_init=float(alpha_init),
        noise_zeta_mu=noise_zeta_mu,
        noise_zeta_max=noise_zeta_max,
        device=device,
        goal_bottleneck=bool(goal_bottleneck),
        temporal_smoothness_weight=float(temporal_smoothness_weight),
        temporal_acc_weight=float(temporal_acc_weight),
        mean_init_scale=mean_init_scale,
        mean_unit_ball_clamp=mean_unit_ball_clamp,
        hyperspherical_norm=bool(hyperspherical_norm),
        hs_eps=float(hs_eps),
        hs_lerp_init=float(hs_lerp_init),
        height_scan_dim=int(height_scan_dim),
        height_hidden_dim=int(height_hidden_dim),
        height_gate_init=float(height_gate_init),
    )


ACTOR_BUILDERS = {
    "build_resrms_actor": build_resrms_actor,
    "build_actor": build_actor,
}


def resolve_actor_builder(builder_spec: str):
    """Resolve a FlashMimic actor builder by canonical or legacy builder specifier.

    Matches known safe builder names (``build_resrms_actor``, ``build_actor``) by
    trailing symbol name so checkpoints from previous releases load seamlessly without
    requiring external package aliases or arbitrary module imports.
    """
    spec = str(builder_spec).strip()
    fn_name = spec.rsplit(":", 1)[-1] if ":" in spec else spec.rsplit(".", 1)[-1]
    if fn_name in ACTOR_BUILDERS:
        return ACTOR_BUILDERS[fn_name]
    raise ValueError(f"Unsupported actor builder specifier: {builder_spec!r}")
