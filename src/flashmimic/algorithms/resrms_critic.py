"""Zero-BN Pre-RMSNorm residual C51 double critic.

Replaces the 5 cross-batch ``EnsembleUnitBatchNorm`` layers in UniLab's
``FlashSACDoubleCritic`` with equal-width ``EnsemblePreRMSNormResBlock``
blocks (matching ``ResRMSSuperMimicActor``), paired with a learner-owned
``critic_obs`` ``EmpiricalNormalization`` module.

Properties:
- Strictly opt-in via ``algo.algo_params.critic_config`` (default ``None`` = OFF).
- ``critic_bn_count == 0`` (zero BatchNorm modules anywhere in the critic).
- ``train == eval`` bit-for-bit identical (``max_abs_diff == 0.0``).
- Preserves ``EnsembleUnitRMSNorm`` parameter normalization and the C51
  ``EnsembleCategoricalValue`` head (``num_atoms=201``, ``[-5, 15]``).
- Compatible with ``target_critic`` Polyak EMA, ``torch.compile``,
  ``whole_cycle_cuda_graph`` (zero recompiles), and ``Split2G`` (``critic_obs_normalizer``
  lives exclusively on GPU 1 Learner; zero P2P sync to GPU 0 Collector).
"""

from __future__ import annotations

import copy
import importlib
import math
from collections.abc import Mapping
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from unilab.rl.algos.common.normalization import EmpiricalNormalization
from unilab.rl.algos.flash_sac.layers import (
    EnsembleCategoricalValue,
    EnsembleUnitBatchNorm,
    EnsembleUnitRMSNorm,
    UnitBatchNorm,
)
from unilab.rl.algos.flash_sac.network import _normalize_module_tree

from .value_heads import _rebuild_critic_optimizer

_BATCH_NORM_TYPES = (
    UnitBatchNorm,
    EnsembleUnitBatchNorm,
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
)


def count_critic_batch_norm_modules(module: nn.Module) -> int:
    """Count all BatchNorm (Unit, EnsembleUnit, or torch.nn) modules under ``module``."""
    return sum(isinstance(child, _BATCH_NORM_TYPES) for child in module.modules())


class EnsembleLinear(nn.Module):
    """Batched ensemble linear layer with per-member independent Kaiming init."""

    def __init__(
        self,
        num_ensemble: int,
        input_dim: int,
        output_dim: int,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if int(num_ensemble) < 1 or int(input_dim) <= 0 or int(output_dim) <= 0:
            raise ValueError(
                f"EnsembleLinear requires positive dims, got "
                f"({num_ensemble}, {input_dim}, {output_dim})"
            )
        self.num_ensemble = int(num_ensemble)
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.weight = nn.Parameter(
            torch.empty(self.num_ensemble, self.output_dim, self.input_dim)
        )
        if bias:
            self.bias: nn.Parameter | None = nn.Parameter(
                torch.empty(self.num_ensemble, self.output_dim)
            )
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for idx in range(self.num_ensemble):
            nn.init.kaiming_uniform_(self.weight[idx], a=math.sqrt(5))
            if self.bias is not None:
                fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight[idx])
                bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
                nn.init.uniform_(self.bias[idx], -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.bmm(x, self.weight.transpose(1, 2))
        if self.bias is not None:
            out = out + self.bias.unsqueeze(1)
        return out


class EnsemblePreRMSNormResBlock(nn.Module):
    """Simba-style equal-width batched Pre-RMSNorm residual block (zero BatchNorm)."""

    def __init__(
        self,
        num_ensemble: int,
        width: int,
        alpha_init: float = 0.2,
    ) -> None:
        super().__init__()
        if int(num_ensemble) < 1 or int(width) <= 0:
            raise ValueError(
                f"EnsemblePreRMSNormResBlock requires positive dims, got ({num_ensemble}, {width})"
            )
        if (
            isinstance(alpha_init, bool)
            or not isinstance(alpha_init, (int, float))
            or not math.isfinite(float(alpha_init))
            or float(alpha_init) <= 0.0
        ):
            raise ValueError(f"alpha_init must be finite and positive, got {alpha_init!r}")
        self.num_ensemble = int(num_ensemble)
        self.width = int(width)
        self.alpha_init = float(alpha_init)
        self.norm = EnsembleUnitRMSNorm(self.num_ensemble, self.width)
        self.fc1 = EnsembleLinear(self.num_ensemble, self.width, self.width)
        self.fc2 = EnsembleLinear(self.num_ensemble, self.width, self.width)
        self.alpha = nn.Parameter(
            torch.full((self.num_ensemble, self.width), self.alpha_init)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc2(F.silu(self.fc1(self.norm(x))))
        return x + self.alpha.unsqueeze(1) * h


class EnsembleResRMSDoubleCritic(nn.Module):
    """Zero-BN equal-width Pre-RMSNorm residual C51 ensemble critic.

    Matches ``FlashSACDoubleCritic``'s forward contract ``(observations, actions, training)``
    and exposes ``predictor.support`` and ``normalize_parameters()``. Every row is
    computed independently (``is_batch_independent = True``), so ``training=True`` and
    ``training=False`` produce bit-identical outputs (``max_abs_diff == 0.0``).
    """

    is_batch_independent = True

    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dim: int = 1024,
        num_blocks: int = 2,
        num_bins: int = 201,
        min_v: float = -5.0,
        max_v: float = 15.0,
        num_qs: int = 2,
        alpha_init: float = 0.2,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        if int(input_dim) <= 0 or int(hidden_dim) <= 0 or int(num_blocks) < 1:
            raise ValueError(
                f"EnsembleResRMSDoubleCritic requires input_dim>0, hidden_dim>0, num_blocks>=1; "
                f"got ({input_dim}, {hidden_dim}, {num_blocks})"
            )
        if int(num_qs) < 1 or int(num_bins) < 2 or not float(min_v) < float(max_v):
            raise ValueError(
                f"Invalid C51 critic head spec: num_qs={num_qs}, num_bins={num_bins}, "
                f"range=[{min_v}, {max_v}]"
            )
        if (
            isinstance(alpha_init, bool)
            or not isinstance(alpha_init, (int, float))
            or not math.isfinite(float(alpha_init))
            or float(alpha_init) <= 0.0
        ):
            raise ValueError(f"alpha_init must be finite and positive, got {alpha_init!r}")

        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_blocks = int(num_blocks)
        self.num_qs = int(num_qs)
        self.alpha_init = float(alpha_init)

        self.in_proj = EnsembleLinear(self.num_qs, self.input_dim, self.hidden_dim)
        self.in_norm = EnsembleUnitRMSNorm(self.num_qs, self.hidden_dim)
        self.encoder = nn.ModuleList(
            [
                EnsemblePreRMSNormResBlock(
                    self.num_qs, self.hidden_dim, alpha_init=self.alpha_init
                )
                for _ in range(self.num_blocks)
            ]
        )
        self.post_norm = EnsembleUnitRMSNorm(self.num_qs, self.hidden_dim)
        self.predictor = EnsembleCategoricalValue(
            num_ensemble=self.num_qs,
            hidden_dim=self.hidden_dim,
            num_bins=int(num_bins),
            min_v=float(min_v),
            max_v=float(max_v),
        )
        self.to(device)
        self.normalize_parameters()

    def normalize_parameters(self) -> None:
        _normalize_module_tree(self)

    def forward(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        training: bool,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        del training  # Zero BatchNorm: train == eval bit-for-bit
        x = torch.cat((observations, actions), dim=-1)
        x = x.unsqueeze(0).expand(self.num_qs, -1, -1)
        h = F.silu(self.in_norm(self.in_proj(x)))
        for block in self.encoder:
            h = block(h)
        h = self.post_norm(h)
        return cast(tuple[torch.Tensor, dict[str, torch.Tensor]], self.predictor(h))


def build_resrms_critic(
    *,
    critic_obs_dim: int,
    action_dim: int,
    num_bins: int,
    min_v: float,
    max_v: float,
    num_qs: int = 2,
    hidden_dim: int = 1024,
    num_blocks: int = 2,
    alpha_init: float = 0.2,
    device: str | torch.device = "cpu",
) -> EnsembleResRMSDoubleCritic:
    """Factory callable for ``algo.algo_params.critic_config``."""
    return EnsembleResRMSDoubleCritic(
        input_dim=int(critic_obs_dim) + int(action_dim),
        hidden_dim=int(hidden_dim),
        num_blocks=int(num_blocks),
        num_bins=int(num_bins),
        min_v=float(min_v),
        max_v=float(max_v),
        num_qs=int(num_qs),
        alpha_init=float(alpha_init),
        device=device,
    )


def _resolve_builder(spec: str):
    if not isinstance(spec, str) or ":" not in spec:
        raise ValueError(f"critic_config.builder must be 'module:callable', got {spec!r}")
    module_name, attr_name = spec.split(":", 1)
    if not module_name or not attr_name:
        raise ValueError(f"critic_config.builder must be 'module:callable', got {spec!r}")
    module = importlib.import_module(module_name)
    builder = getattr(module, attr_name, None)
    if not callable(builder):
        raise TypeError(f"critic_config.builder {spec!r} is not callable")
    return builder


def validate_critic_config(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize an opt-in ``critic_config`` mapping."""
    if not isinstance(spec, Mapping):
        raise TypeError(f"critic_config must be a mapping, got {type(spec).__name__}")
    allowed = {"builder", "kwargs", "obs_normalization", "obs_norm_eps"}
    extra = set(spec) - allowed
    if extra:
        raise ValueError(f"Unknown critic_config keys: {sorted(extra)}")
    builder = spec.get("builder")
    if not isinstance(builder, str) or ":" not in builder:
        raise ValueError(f"critic_config.builder must be 'module:callable', got {builder!r}")
    kwargs = spec.get("kwargs", {})
    if not isinstance(kwargs, Mapping):
        raise TypeError(f"critic_config.kwargs must be a mapping, got {type(kwargs).__name__}")
    obs_norm = spec.get("obs_normalization", True)
    if not isinstance(obs_norm, bool):
        raise ValueError(f"critic_config.obs_normalization must be bool, got {obs_norm!r}")
    eps = float(spec.get("obs_norm_eps", 1e-2))
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"critic_config.obs_norm_eps must be positive finite, got {eps!r}")
    return {
        "builder": builder,
        "kwargs": dict(kwargs),
        "obs_normalization": obs_norm,
        "obs_norm_eps": eps,
    }


def apply_critic_config(learner: Any, spec: Mapping[str, Any] | None) -> None:
    """Install opt-in custom critic + optional learner-owned ``critic_obs_normalizer``.

    ``None`` is a strict no-op, preserving 100% of default FlashSAC critic behavior.
    """
    if spec is None:
        return
    cfg = validate_critic_config(spec)
    if getattr(learner, "value_heads", None) is not None:
        raise ValueError("critic_config cannot be combined with value_heads")
    if getattr(learner, "critic_config", None) is not None:
        raise ValueError("critic_config has already been installed on this learner")
    if int(getattr(learner, "update_count", 0)) != 0:
        raise ValueError("critic_config must be installed before the first update")

    old = learner.critic
    num_qs, num_bins, _old_hidden = (int(x) for x in old.predictor.logit_w.weight.shape)
    support = old.predictor.support
    builder = _resolve_builder(cfg["builder"])
    critic = builder(
        critic_obs_dim=int(learner.critic_obs_dim),
        action_dim=int(learner.action_dim),
        num_bins=num_bins,
        min_v=float(support[0]),
        max_v=float(support[-1]),
        num_qs=num_qs,
        device=learner.device,
        **cfg["kwargs"],
    )
    if not getattr(learner, "critic_normalize_parameters", True):
        from unilab.rl.algos.flash_sac.learner import _disable_parameter_normalization

        _disable_parameter_normalization(critic)

    learner.critic = critic
    learner.target_critic = copy.deepcopy(critic).to(learner.device)
    learner.target_critic.eval()

    # Clear any zero-initialized pre-capture optimizer state before rebuilding.
    if learner.critic_optimizer.state:
        learner.critic_optimizer.state.clear()
    _rebuild_critic_optimizer(learner)

    if cfg["obs_normalization"]:
        learner.critic_obs_normalizer = EmpiricalNormalization(
            shape=int(learner.critic_obs_dim),
            device=learner.device,
            eps=float(cfg["obs_norm_eps"]),
        )
    else:
        learner.critic_obs_normalizer = None
    learner.critic_config = cfg

    # If whole-cycle compile was already materialized (e.g. direct use_whole_cycle_cuda_graph=True),
    # re-materialize optimizer state for the new critic parameters.
    if getattr(learner, "_compile_full_update_cycle", False) and any(
        not opt.state for opt in learner._whole_cycle_optimizers()
    ):
        learner._materialize_capturable_optimizer_state()
