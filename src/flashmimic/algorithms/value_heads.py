"""Critic architecture expansion helpers for FlashSAC."""

from __future__ import annotations

import copy
from typing import Any

from torch import nn, optim
from unilab.rl.algos.flash_sac.layers import EnsembleBlock
from unilab.rl.algos.flash_sac.network import FlashSACDoubleCritic


def _rebuild_critic_optimizer(learner: Any) -> None:
    old = learner.critic_optimizer
    if old.state:
        raise ValueError("critic expansion must be installed before the first critic update")
    learner.critic_optimizer = type(old)(learner.critic.parameters(), **old.defaults)
    learner.critic_scheduler = optim.lr_scheduler.LambdaLR(
        learner.critic_optimizer, learner.critic_scheduler.lr_lambdas[0]
    )


def apply_critic_expansion(learner: Any, expansion: Any) -> None:
    """Configure critic block inner width = hidden_dim * expansion (UniLab default 4).

    ``None`` or 4 is a no-op. Rebuilds critic, target, and critic optimizer; call right
    after learner construction.
    """
    if expansion is None:
        return
    if isinstance(expansion, bool) or not isinstance(expansion, int) or expansion < 1:
        raise ValueError(f"critic_expansion must be a positive int, got {expansion!r}")
    if expansion == 4:
        return
    old = learner.critic
    num_qs, num_bins, hidden_dim = (int(x) for x in old.predictor.logit_w.weight.shape)
    support = old.predictor.support
    critic = FlashSACDoubleCritic(
        num_blocks=len(old.encoder),
        input_dim=int(old.embedder.w.weight.shape[-1]),
        hidden_dim=hidden_dim,
        num_bins=num_bins,
        min_v=float(support[0]),
        max_v=float(support[-1]),
        num_qs=num_qs,
        device="cpu",
    )
    critic.encoder = nn.ModuleList(
        EnsembleBlock(num_qs, hidden_dim, expansion=expansion) for _ in range(len(old.encoder))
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
    learner.critic_expansion = expansion
