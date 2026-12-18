"""Optional critic architecture and discount-schedule helpers for FlashSAC.

MHC (``value_heads``): two distributional value heads on one critic trunk.
  * Rewards split into a long group (``long_terms``, discount ``long_gamma``) and a short
    group (everything else, discount ``learner.gamma``). The long-group reward reaches the
    learner through the last critic observation column ``reward_group_global``
    (``tensor_terms.reward_group_sum``: the same per-step weighted, dt-scaled reward the
    total is summed from); the critic network never sees that column. r_short = r_total - r_long.
  * Each head keeps the two ensemble members and the min-Q target of UniLab; terminations
    bootstrap 0 in both heads (same dones/truncated mask).
  * Each head has its own fixed reward denominator (``short_denominator`` /
    ``long_denominator``) from step 0. The entropy bonus is carried by the short head only,
    rescaled so it has the same real-unit size as in the single-head critic with
    ``actor_denominator`` (the base recipe's fixed denominator).
  * Actor maximizes Q_short + Q_long in real units, divided by ``actor_denominator``:
    (D_S * min Q_S + D_L * min Q_L) / D_0. With long_gamma == gamma and D_S + D_L == D_0 this
    is the single-head objective up to per-head min and support clipping.
  * Requires ``reward_denominator_fixed: 1.0`` so the learner receives raw rewards.

GLG (``gamma_schedule``): gamma rises from ``learner.gamma`` to ``end`` over the first
``ramp_iterations`` learner iterations, linear in the effective horizon 1/(1-gamma); the fixed
reward denominator rises in sync (linear in the same fraction) from its configured value to
``denominator_end``. gamma and the denominator are 0-dim device tensors updated in place
before each critic update, so compiled objectives / CUDA graphs read the live value.
Progress = critic_scheduler.last_epoch / (ramp_iterations * updates_per_step) (restored with
the scheduler on resume)."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import nn, optim
from unilab.rl.algos.flash_sac.layers import EnsembleCategoricalValue, EnsembleUnitLinear
from unilab.rl.algos.flash_sac.network import FlashSACDoubleCritic

VALUE_HEAD_KEYS = {"long_gamma", "long_terms", "short_denominator", "long_denominator", "actor_denominator"}
GAMMA_SCHEDULE_KEYS = {"end", "ramp_iterations", "updates_per_step", "denominator_end"}


class EnsembleMultiHeadCategoricalValue(EnsembleCategoricalValue):
    """``num_heads`` categorical heads per ensemble member on one shared support.

    values: [E, B, H]; log_prob: [E, B, H, num_bins]."""

    def __init__(self, num_ensemble: int, hidden_dim: int, num_bins: int, min_v: float, max_v: float, num_heads: int):
        super().__init__(num_ensemble, hidden_dim, num_bins, min_v, max_v)
        self.num_heads = int(num_heads)
        self.num_bins = int(num_bins)
        self.logit_w = EnsembleUnitLinear(num_ensemble, hidden_dim, num_heads * num_bins)
        self.logit_bias = nn.Parameter(torch.zeros(num_ensemble, num_heads * num_bins))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        logits = self.logit_w(x) + self.logit_bias.unsqueeze(1)
        logits = logits.unflatten(-1, (self.num_heads, self.num_bins))
        log_probs = F.log_softmax(logits, dim=-1)
        values = cast(torch.Tensor, torch.sum(log_probs.exp() * self.support, dim=-1))
        return values, {"log_prob": log_probs}


class MultiHeadDoubleCritic(FlashSACDoubleCritic):
    """FlashSAC double critic with multi-head output; drops the trailing reward channel(s)."""

    def __init__(self, *, num_blocks, input_dim, hidden_dim, num_bins, min_v, max_v, num_qs, device,
                 num_heads: int, drop_last: int):
        super().__init__(num_blocks=num_blocks, input_dim=input_dim, hidden_dim=hidden_dim, num_bins=num_bins,
                         min_v=min_v, max_v=max_v, num_qs=num_qs, device="cpu")
        self.drop_last = int(drop_last)
        self.predictor = EnsembleMultiHeadCategoricalValue(num_qs, hidden_dim, num_bins, min_v, max_v, num_heads)
        self.to(device)
        self.normalize_parameters()

    def forward(self, observations: torch.Tensor, actions: torch.Tensor, training: bool):
        if self.drop_last:
            observations = observations[..., : observations.shape[-1] - self.drop_last]
        return super().forward(observations, actions, training)


def validate_value_heads(spec: Mapping[str, Any]) -> dict[str, Any]:
    spec = dict(spec)
    if set(spec) != VALUE_HEAD_KEYS:
        raise ValueError(f"value_heads keys must be {sorted(VALUE_HEAD_KEYS)}, got {sorted(spec)}")
    gamma = float(spec["long_gamma"])
    if not 0.0 < gamma < 1.0:
        raise ValueError("value_heads.long_gamma must be in (0, 1)")
    terms = list(spec["long_terms"])
    if not terms or len(set(terms)) != len(terms) or not all(isinstance(t, str) for t in terms):
        raise ValueError("value_heads.long_terms must be distinct reward term names")
    out = {"long_gamma": gamma, "long_terms": terms}
    for key in ("short_denominator", "long_denominator", "actor_denominator"):
        value = float(spec[key])
        if not (value > 0.0 and math.isfinite(value)):
            raise ValueError(f"value_heads.{key} must be positive and finite")
        out[key] = value
    return out


def _rebuild_critic_optimizer(learner: Any) -> None:
    old = learner.critic_optimizer
    if old.state:
        raise ValueError("value heads must be installed before the first critic update")
    learner.critic_optimizer = type(old)(learner.critic.parameters(), **old.defaults)
    learner.critic_scheduler = optim.lr_scheduler.LambdaLR(
        learner.critic_optimizer, learner.critic_scheduler.lr_lambdas[0]
    )


def apply_critic_num_qs(learner: Any, num_qs: Any) -> None:
    """Configure the number of critic ensemble members (default 2: clipped double Q).

    ``None`` or 2 is a no-op. ``1`` rebuilds critic, target and critic optimizer with one member and the same
    embedder / blocks / atoms / parameter normalisation; with one member the min and mean reductions (actor
    objective, target mixture) are the same value. Call right after construction, before critic_expansion."""
    if num_qs is None:
        return
    if isinstance(num_qs, bool) or not isinstance(num_qs, int) or num_qs not in (1, 2):
        raise ValueError(f"critic_num_qs must be 1 or 2, got {num_qs!r}")
    if num_qs == 2:
        return
    if getattr(learner, "value_heads", None) is not None:
        raise ValueError("critic_num_qs=1 with value heads is not implemented (per-head min over two members)")
    old = learner.critic
    members, num_bins, hidden_dim = (int(x) for x in old.predictor.logit_w.weight.shape)
    if members != 2:
        raise ValueError(f"critic_num_qs expects the stock two-member critic, found {members}")
    support = old.predictor.support
    critic = FlashSACDoubleCritic(
        num_blocks=len(old.encoder), input_dim=int(old.embedder.w.weight.shape[-1]), hidden_dim=hidden_dim,
        num_bins=num_bins, min_v=float(support[0]), max_v=float(support[-1]), num_qs=1, device="cpu",
    )
    critic.to(learner.device)
    critic.normalize_parameters()
    if not getattr(learner, "critic_normalize_parameters", True):
        from unilab.rl.algos.flash_sac.learner import _disable_parameter_normalization

        _disable_parameter_normalization(critic)
    learner.critic = critic
    learner.target_critic = copy.deepcopy(critic).to(learner.device)
    learner.target_critic.eval()
    _rebuild_critic_optimizer(learner)
    learner.critic_num_qs = 1


def apply_critic_expansion(learner: Any, expansion: Any) -> None:
    """Configure critic block inner width = hidden_dim * expansion (UniLab default 4).

    ``None`` or 4 is a no-op. Rebuilds critic, target and critic optimizer; call right after construction."""
    if expansion is None:
        return
    if isinstance(expansion, bool) or not isinstance(expansion, int) or expansion < 1:
        raise ValueError(f"critic_expansion must be a positive int, got {expansion!r}")
    if expansion == 4:
        return
    if getattr(learner, "value_heads", None) is not None:
        raise ValueError("critic_expansion with value heads is not implemented")
    if getattr(learner, "critic_num_qs", 2) != 2:
        raise ValueError("critic_expansion with critic_num_qs=1 is not implemented")
    from torch import nn

    from unilab.rl.algos.flash_sac.layers import EnsembleBlock

    old = learner.critic
    num_qs, num_bins, hidden_dim = (int(x) for x in old.predictor.logit_w.weight.shape)
    support = old.predictor.support
    critic = FlashSACDoubleCritic(
        num_blocks=len(old.encoder), input_dim=int(old.embedder.w.weight.shape[-1]), hidden_dim=hidden_dim,
        num_bins=num_bins, min_v=float(support[0]), max_v=float(support[-1]), num_qs=num_qs, device="cpu",
    )
    critic.encoder = nn.ModuleList(EnsembleBlock(num_qs, hidden_dim, expansion=expansion) for _ in range(len(old.encoder)))
    critic.to(learner.device)
    critic.normalize_parameters()
    if not getattr(learner, "critic_normalize_parameters", True):
        from unilab.rl.algos.flash_sac.learner import _disable_parameter_normalization

        _disable_parameter_normalization(critic)
    learner.critic = critic
    learner.target_critic = copy.deepcopy(critic).to(learner.device)
    learner.target_critic.eval()
    _rebuild_critic_optimizer(learner)
    learner.critic_expansion = expansion


def apply_value_heads(learner: Any, spec: Mapping[str, Any] | None, *, require_raw_rewards: bool = True) -> None:
    """Install the two-head critic (MHC). ``None`` is a no-op. Call right after construction."""
    if spec is None:
        return
    spec = validate_value_heads(spec)
    if getattr(learner, "value_heads", None) is not None:
        raise ValueError("value heads already installed")
    if learner.n_step != 1:
        raise ValueError("value heads assume n_step == 1")
    if require_raw_rewards and getattr(learner, "reward_denominator_fixed", None) != 1.0:
        raise ValueError("value heads need reward_denominator_fixed: 1.0 (raw rewards reach the learner)")
    old = learner.critic
    num_qs, num_bins, hidden_dim = (int(x) for x in old.predictor.logit_w.weight.shape)
    support = old.predictor.support
    critic = MultiHeadDoubleCritic(
        num_blocks=len(old.encoder), input_dim=learner.critic_obs_dim - 1 + learner.action_dim, hidden_dim=hidden_dim,
        num_bins=num_bins, min_v=float(support[0]), max_v=float(support[-1]), num_qs=num_qs, device=learner.device,
        num_heads=2, drop_last=1,
    )
    if not getattr(learner, "critic_normalize_parameters", True):
        from unilab.rl.algos.flash_sac.learner import _disable_parameter_normalization

        _disable_parameter_normalization(critic)
    learner.critic = critic
    learner.target_critic = copy.deepcopy(critic).to(learner.device)
    learner.target_critic.eval()
    _rebuild_critic_optimizer(learner)
    learner.value_heads = spec
    dev = learner.device
    learner._vh_long_gamma = torch.tensor(spec["long_gamma"], device=dev, dtype=torch.float32)
    learner._vh_short_denominator = torch.tensor(spec["short_denominator"], device=dev, dtype=torch.float32)
    learner._vh_long_denominator = torch.tensor(spec["long_denominator"], device=dev, dtype=torch.float32)
    learner._vh_actor_denominator = torch.tensor(spec["actor_denominator"], device=dev, dtype=torch.float32)


def validate_gamma_schedule(spec: Mapping[str, Any], start_gamma: float) -> dict[str, Any]:
    spec = dict(spec)
    if set(spec) != GAMMA_SCHEDULE_KEYS:
        raise ValueError(f"gamma_schedule keys must be {sorted(GAMMA_SCHEDULE_KEYS)}, got {sorted(spec)}")
    end = float(spec["end"])
    if not start_gamma < end < 1.0:
        raise ValueError("gamma_schedule.end must lie in (gamma, 1)")
    ramp, updates = spec["ramp_iterations"], spec["updates_per_step"]
    for name, value in (("ramp_iterations", ramp), ("updates_per_step", updates)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"gamma_schedule.{name} must be a positive int")
    d_end = float(spec["denominator_end"])
    if not (d_end > 0.0 and math.isfinite(d_end)):
        raise ValueError("gamma_schedule.denominator_end must be positive and finite")
    return {"end": end, "ramp_iterations": ramp, "updates_per_step": updates, "denominator_end": d_end}


def gamma_schedule_values(spec: Mapping[str, Any], start_gamma: float, d_start: float, critic_updates: int) -> tuple[float, float, float]:
    """(fraction, gamma, denominator) after ``critic_updates`` critic optimizer steps."""
    p = min(1.0, critic_updates / (spec["ramp_iterations"] * spec["updates_per_step"]))
    h0, h1 = 1.0 / (1.0 - start_gamma), 1.0 / (1.0 - spec["end"])
    gamma = 1.0 - 1.0 / (h0 + (h1 - h0) * p)
    return p, gamma, d_start + (spec["denominator_end"] - d_start) * p


def apply_gamma_schedule(learner: Any, spec: Mapping[str, Any] | None, *, updates_per_step: int | None = None) -> None:
    """Install the GLG gamma / denominator curriculum. ``None`` is a no-op."""
    if spec is None:
        return
    if getattr(learner, "value_heads", None) is not None:
        raise ValueError("gamma_schedule and value_heads are separate arms")
    start = float(learner.gamma)
    spec = validate_gamma_schedule(spec, start)
    if updates_per_step is not None and updates_per_step != spec["updates_per_step"]:
        raise ValueError("gamma_schedule.updates_per_step must equal algo.updates_per_step")
    d_start = getattr(learner, "reward_denominator_fixed", None)
    if d_start is None or getattr(learner, "_reward_denominator_tensor", None) is None:
        raise ValueError("gamma_schedule needs reward_denominator_fixed")
    if learner.n_step != 1:
        raise ValueError("gamma_schedule assumes n_step == 1")
    learner.gamma_schedule = {**spec, "start": start, "denominator_start": float(d_start)}
    learner.gamma = torch.tensor(start, device=learner.device, dtype=torch.float32)
    refresh_gamma_schedule(learner)


def refresh_gamma_schedule(learner: Any) -> None:
    spec = learner.gamma_schedule
    _, gamma, denominator = gamma_schedule_values(
        spec, spec["start"], spec["denominator_start"], int(learner.critic_scheduler.last_epoch)
    )
    learner.gamma.fill_(gamma)
    learner._reward_denominator_tensor.fill_(denominator)
