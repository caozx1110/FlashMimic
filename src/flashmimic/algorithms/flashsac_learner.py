"""FlashMimic FlashSAC learner: SimBaV2 actor, 4-ch Vector-C51, SIR-PER, EMA, and FastLearner.

Subclasses UniLab's ``FlashSACLearner`` (Apache-2.0) and adds:

- learner actor EMA (``actor_ema_half_lives``);
- explicit custom-actor compile options, detached auxiliary-loss diagnostics in
  the deferred metric transfer, and whole-cycle CUDA-graph replay support;
- 4-channel Vector-C51 distributional critic, SIR-PER importance-sampled replay,
  and lossless FastLearner Triton/CUDA-graph optimizations.
"""

from __future__ import annotations

import copy
import inspect
import json
import logging
import math
import warnings
from collections.abc import Mapping, Sequence
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import nn
from unilab.rl.algos.common.compile import get_torch_compile_for_device
from unilab.rl.algos.common.normalization import EmpiricalNormalization
from unilab.rl.algos.flash_sac.layers import NormalTanhPolicy, UnitBatchNorm
from unilab.rl.algos.flash_sac.learner import FlashSACLearner
from unilab.rl.algos.flash_sac.objectives import (
    build_lr_lambda,
    compute_categorical_td_target,
    select_min_q_log_probs,
)
from unilab.rl.runtime.device import sync_device

from .actor_ema import ActorEMA
from .resrms_critic import apply_critic_config, count_critic_batch_norm_modules
from .vector_c51 import (
    VECTOR_CHANNEL_NAMES,
    accumulate_n_step_vec_returns,
    evaluate_vector_c51_actor_q,
    refresh_vector_c51_causal_mask,
    vector_c51_critic_losses,
    vector_c51_critic_losses_with_per,
)

_LOGGER = logging.getLogger(__name__)

_BASE_ACTOR_METRICS = ("Loss/actor", "Loss/entropy", "Policy/temperature", "Loss/temperature")


def target_entropy_from_sigma(action_dim: int, sigma: float) -> float:
    """Compute per-DoF isotropic Gaussian target entropy ``D * 0.5 * ln(2 * pi * e * sigma^2)``.

    Examples at ``sigma=0.12``: 29-DoF G1 -> ``-20.338425``, 25-DoF T800 -> ``-17.533125``.
    """
    if isinstance(action_dim, bool) or not isinstance(action_dim, int) or action_dim <= 0:
        raise ValueError(f"action_dim must be a positive int, got {action_dim!r}")
    if isinstance(sigma, bool) or not isinstance(sigma, (int, float)):
        raise TypeError(f"final_sigma must be a real number, got {sigma!r}")
    s = float(sigma)
    if not (math.isfinite(s) and s > 0.0):
        raise ValueError(f"final_sigma must be finite and positive, got {sigma!r}")
    return float(action_dim) * 0.5 * math.log(2.0 * math.pi * math.e * s * s)


@torch.compiler.disable()
def _native_batch_norm(
    x: torch.Tensor,
    running_mean: torch.Tensor,
    running_var: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    training: bool,
    momentum: float,
    eps: float,
) -> torch.Tensor:
    """Keep native BN arithmetic and autograd across an explicit graph break."""
    return F.batch_norm(x, running_mean, running_var, weight, bias, training, momentum, eps)


class NativeUnitBatchNorm(UnitBatchNorm):
    """``UnitBatchNorm`` whose forward stays outside compiled graphs."""

    preserve_native_execution = True

    @classmethod
    def sharing(cls, source: UnitBatchNorm) -> NativeUnitBatchNorm:
        """Build a native-forward module that aliases ``source``'s tensors.

        The parameters and buffers are the same objects, so optimizer state,
        state_dict keys and EMA snapshots are unaffected by the swap.
        """
        module = cls(int(source.weight.shape[0]), momentum=source.momentum, eps=source.eps)
        module.weight = source.weight
        module.bias = source.bias
        module.register_buffer("running_mean", source.running_mean)
        module.register_buffer("running_var", source.running_var)
        module.train(source.training)
        return module

    def forward(self, x: torch.Tensor, training: bool) -> torch.Tensor:
        return cast(
            torch.Tensor,
            _native_batch_norm(
                x,
                self.running_mean,
                self.running_var,
                self.weight,
                self.bias,
                training,
                self.momentum,
                self.eps,
            ),
        )


def install_native_batch_norm(module: nn.Module) -> int:
    """Swap every ``UnitBatchNorm`` under ``module`` for a native-forward alias."""
    count = 0
    for parent in list(module.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, UnitBatchNorm) and not isinstance(child, NativeUnitBatchNorm):
                setattr(parent, name, NativeUnitBatchNorm.sharing(child))
                count += 1
    return count


class InGraphUnitBatchNorm(UnitBatchNorm):
    """``UnitBatchNorm`` using pure in-graph FP32 stats and static buffer EMA updates.

    Removes ``@torch.compiler.disable`` graph breaks so Inductor fuses actor
    BatchNorm into the compiled objective and whole-cycle CUDA Graph capture
    succeeds with zero recompilations.
    """

    @classmethod
    def sharing(cls, source: UnitBatchNorm) -> InGraphUnitBatchNorm:
        """Build an in-graph module that aliases ``source``'s tensors."""
        module = cls(int(source.weight.shape[0]), momentum=source.momentum, eps=source.eps)
        module.weight = source.weight
        module.bias = source.bias
        module.register_buffer("running_mean", source.running_mean)
        module.register_buffer("running_var", source.running_var)
        module.train(source.training)
        return module

    def forward(self, x: torch.Tensor, training: bool) -> torch.Tensor:
        x_f = x.float()
        weight_f = self.weight.float()
        bias_f = self.bias.float()
        if training:
            mean = x_f.mean(dim=0)
            diff = x_f - mean
            var = (diff * diff).mean(dim=0)
            with torch.no_grad():
                n = x.shape[0]
                correction = float(n) / float(max(n - 1, 1))
                unbiased_var = var * correction
                self.running_mean.lerp_(mean.detach(), self.momentum)
                self.running_var.lerp_(unbiased_var.detach(), self.momentum)
            invstd = torch.rsqrt(var + self.eps)
            out = diff * invstd * weight_f + bias_f
        else:
            invstd = torch.rsqrt(self.running_var.float() + self.eps)
            out = (x_f - self.running_mean.float()) * invstd * weight_f + bias_f
        return out.to(x.dtype)


def install_in_graph_batch_norm(module: nn.Module) -> int:
    """Swap every ``UnitBatchNorm`` under ``module`` for an in-graph alias."""
    count = 0
    for parent in list(module.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, UnitBatchNorm) and not isinstance(child, InGraphUnitBatchNorm):
                setattr(parent, name, InGraphUnitBatchNorm.sharing(child))
                count += 1
    return count


class SonicFlashSACLearner(FlashSACLearner):
    """``FlashSACLearner`` with SONIC's actor EMA and compile runtime options."""

    #: "min" (UniLab clipped double Q) or "mean" (holosoma FastSAC; set by apply_fastsac_paper_options).
    q_aggregation = "min"
    #: Target distribution reduction: "min" (argmin member's distribution) or "mean" (equal mixture of the two
    #: target members' categorical distributions; its expectation is the mean of the two target Qs).
    #: Target only; the actor keeps UniLab's min(Q1, Q2). Set by apply_fastsac_paper_options.
    critic_target_reduction = "min"
    #: Print one SONIC-Q-AUDIT line every Q_AUDIT_EVERY critic updates (eager, no_grad, RNG
    #: forked, no BN stat updates); training numerics are unchanged. Off by default.
    q_audit = False
    Q_AUDIT_EVERY = 10000
    #: Critic-update counts at which one "[NStep] sample" diagnostic line is printed (host sync).
    N_STEP_SAMPLE_LOG_UPDATES = (0, 100, 400, 2000)
    #: Optional two-head critic / gamma curriculum (algorithms/value_heads.py); None = off.
    value_heads: dict[str, Any] | None = None
    gamma_schedule: dict[str, Any] | None = None
    #: Tanh-space entropy-target anneal {"start", "end", "final"} on the actor-update
    #: clock: protocol target until start, linear to final at end, then final. None = off.
    target_entropy_anneal: dict[str, Any] | None = None
    #: Linear actor temporal_smoothness_weight ramp {"start", "end", "final",
    #: optional "initial"} on the training-iteration clock (actor_updates * actor_update_every), backed
    #: by a persistent 0-D device tensor for zero-recompile CUDA Graph replay. None = off.
    temporal_smoothness_ramp: dict[str, Any] | None = None
    #: Linear env reward weight ramp backed by persistent 0-D CUDA
    #: tensors inside reward terms (bound & stepped by SingleProcessFlashSACRunner). None = off.
    residual_action_acc_ramp: dict[str, Any] | None = None
    #: critic-update counts at which value-head diagnostics print one SONIC-VALUE-AUDIT line.
    VALUE_AUDIT_UPDATES = (0, 2000, 40000, 100000, 199000)
    #: 4-channel Vector-C51 + optional KT-Causal gradient mask (algorithms/vector_c51.py); None = off.
    vector_c51: Any = None

    def _full_critic_objective(
        self,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_obs: torch.Tensor,
        dones: torch.Tensor,
        truncated: torch.Tensor,
        critic_obs: torch.Tensor,
        critic_next_obs: torch.Tensor,
        bootstrap_discount: torch.Tensor | None = None,
        mid_obs: torch.Tensor | None = None,
        mid_weight: torch.Tensor | None = None,
        tdl_raw_cum_rewards: torch.Tensor | None = None,
        tdl_active: torch.Tensor | None = None,
        tdl_step_dones: torch.Tensor | None = None,
        tdl_step_truncated: torch.Tensor | None = None,
        tdl_all_next_obs: torch.Tensor | None = None,
        tdl_all_next_critic: torch.Tensor | None = None,
        tdl_discount_powers: torch.Tensor | None = None,
        vec_rewards: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if vec_rewards is not None:
            assert bootstrap_discount is not None and mid_obs is not None and mid_weight is not None
            return self._vector_c51_n_step_critic_objective(
                actions,
                vec_rewards,
                next_obs,
                dones,
                truncated,
                critic_obs,
                critic_next_obs,
                bootstrap_discount,
                mid_obs,
                mid_weight,
            )
        if tdl_raw_cum_rewards is not None:
            assert (
                tdl_active is not None
                and tdl_step_dones is not None
                and tdl_step_truncated is not None
                and tdl_all_next_obs is not None
                and tdl_all_next_critic is not None
                and tdl_discount_powers is not None
            )
            return self._td_lambda_critic_objective(
                actions,
                critic_obs,
                critic_next_obs,
                tdl_raw_cum_rewards,
                tdl_active,
                tdl_step_dones,
                tdl_step_truncated,
                tdl_all_next_obs,
                tdl_all_next_critic,
                tdl_discount_powers,
            )
        if bootstrap_discount is not None:
            assert mid_obs is not None and mid_weight is not None
            return self._n_step_critic_objective(
                actions, rewards, next_obs, dones, truncated, critic_obs, critic_next_obs,
                bootstrap_discount, mid_obs, mid_weight,
            )
        if self.value_heads is None:
            if getattr(self.critic, "is_batch_independent", False):
                gamma = self.gamma**self.n_step
                with torch.no_grad():
                    with self._autocast():
                        next_actions, actor_info = self.actor(next_obs, training=False)
                        actor_entropy = self.temperature().detach() * actor_info["log_prob"]
                        next_q_values, next_q_info = self.target_critic(
                            critic_next_obs, next_actions, training=False
                        )
                        next_q_log_probs_full = next_q_info["log_prob"]
                        support = cast(torch.Tensor, self.target_critic.predictor.support)
                with self._autocast():
                    _, pred_info = self.critic(critic_obs, actions, training=True)
                    pred_log_probs = pred_info["log_prob"]
                    critic_loss = self._critic_objective(
                        next_q_values,
                        next_q_log_probs_full,
                        support,
                        rewards,
                        dones,
                        truncated,
                        actor_entropy,
                        pred_log_probs,
                        gamma,
                    )
                reward_scale_std = (
                    torch.sqrt(self.reward_normalizer.rms.var)
                    if self.reward_normalizer is not None
                    else torch.ones((), device=self.device)
                )
                return critic_loss, reward_scale_std
            if self._crossq_no_target:
                gamma = self.gamma**self.n_step
                obs_all = torch.cat([critic_obs, critic_next_obs], dim=0)
                with torch.no_grad():
                    with self._autocast():
                        next_actions, actor_info = self.actor(next_obs, training=False)
                        actor_entropy = self.temperature().detach() * actor_info["log_prob"]
                        act_all = torch.cat([actions, next_actions], dim=0)
                with self._autocast():
                    pred_qs_all, pred_info_all = self.critic(obs_all, act_all, training=True)
                    pred_log_probs = pred_info_all["log_prob"].chunk(2, dim=1)[0]
                    next_q_values = pred_qs_all.chunk(2, dim=1)[1].detach()
                    next_q_log_probs_full = pred_info_all["log_prob"].chunk(2, dim=1)[1].detach()
                    support = cast(torch.Tensor, self.critic.predictor.support)
                    critic_loss = self._critic_objective(
                        next_q_values,
                        next_q_log_probs_full,
                        support,
                        rewards,
                        dones,
                        truncated,
                        actor_entropy,
                        pred_log_probs,
                        gamma,
                    )
                reward_scale_std = (
                    torch.sqrt(self.reward_normalizer.rms.var)
                    if self.reward_normalizer is not None
                    else torch.ones((), device=self.device)
                )
                return critic_loss, reward_scale_std
            return super()._full_critic_objective(
                actions, rewards, next_obs, dones, truncated, critic_obs, critic_next_obs
            )
        # MHC: rewards are raw (reward_denominator_fixed 1.0); the last next-critic column is the
        # long-group reward of this transition. Each head: own denominator, own gamma, min-Q target.
        r_long = critic_next_obs[:, -1]
        r_short = (rewards - r_long) / self._vh_short_denominator
        r_long = r_long / self._vh_long_denominator
        obs_all = torch.cat([critic_obs, critic_next_obs], dim=0)
        with torch.no_grad():
            with self._autocast():
                next_actions, actor_info = self.actor(next_obs, training=False)
                actor_entropy = self.temperature().detach() * actor_info["log_prob"]
                act_all = torch.cat([actions, next_actions], dim=0)
                qs_all, q_info_all = self.target_critic(obs_all, act_all, training=True)
                next_q_values = qs_all.chunk(2, dim=1)[1]
                next_q_log_probs_full = q_info_all["log_prob"].chunk(2, dim=1)[1]
                support = cast(torch.Tensor, self.target_critic.predictor.support)
        with self._autocast():
            _, pred_info_all = self.critic(obs_all, act_all, training=True)
            pred_log_probs = pred_info_all["log_prob"].chunk(2, dim=1)[0]
            # Entropy only in the short head, same real-unit size as the single-head critic.
            short_entropy = actor_entropy * (self._vh_actor_denominator / self._vh_short_denominator)
            heads = (
                (r_short, self.gamma**self.n_step, short_entropy),
                (r_long, self._vh_long_gamma, torch.zeros_like(actor_entropy)),
            )
            critic_loss = torch.zeros((), device=rewards.device, dtype=pred_log_probs.dtype)
            for head, (reward, gamma, entropy) in enumerate(heads):
                selected = select_min_q_log_probs(next_q_values[..., head], next_q_log_probs_full[..., head, :])
                target = compute_categorical_td_target(
                    support=support, target_log_probs=selected, reward=reward, dones=dones,
                    truncated=truncated, actor_entropy=entropy, gamma=gamma,
                )
                critic_loss = critic_loss - (target.unsqueeze(0) * pred_log_probs[..., head, :]).sum(dim=-1).mean()
        reward_scale_std = (
            torch.sqrt(self.reward_normalizer.rms.var)
            if self.reward_normalizer is not None
            else torch.ones((), device=self.device)
        )
        return critic_loss, reward_scale_std

    def _n_step_critic_objective(
        self,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_obs: torch.Tensor,
        dones: torch.Tensor,
        truncated: torch.Tensor,
        critic_obs: torch.Tensor,
        critic_next_obs: torch.Tensor,
        bootstrap_discount: torch.Tensor,
        mid_obs: torch.Tensor,
        mid_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Soft n-step categorical Bellman target (UniLab objective otherwise unchanged).

        target = rewards/den - sum_{k=1}^{L-1} gamma^k alpha log pi(a~_k | s_{t+k})
                 + bootstrap * gamma^L * (support - alpha log pi(a~ | s_{t+L})).
        ``rewards`` arrive already summed and normalized; a~ are fresh samples from the
        current actor, like the bootstrap action of the one-step target.
        """
        if self.value_heads is not None:
            raise ValueError("value heads assume n_step == 1")
        batch_size = next_obs.shape[0]
        mids = mid_weight.shape[1]
        if getattr(self.critic, "is_batch_independent", False):
            with torch.no_grad():
                with self._autocast():
                    if mids > 0:
                        actor_in = torch.cat(
                            [next_obs, mid_obs.reshape(batch_size * mids, next_obs.shape[1])],
                            dim=0,
                        )
                        sampled, actor_info = self.actor(actor_in, training=False)
                        temperature = self.temperature().detach().reshape(())
                        log_prob = actor_info["log_prob"].reshape(-1)
                        actor_entropy = temperature * log_prob[:batch_size]
                        mid_entropy = (temperature * log_prob[batch_size:].float()).view(
                            batch_size, mids
                        )
                        next_actions = sampled[:batch_size]
                    else:
                        next_actions, actor_info = self.actor(next_obs, training=False)
                        actor_entropy = self.temperature().detach() * actor_info["log_prob"]
                        mid_entropy = None
                    next_q_values, next_q_info = self.target_critic(
                        critic_next_obs, next_actions, training=False
                    )
                    next_q_log_probs_full = next_q_info["log_prob"]
                    support = cast(torch.Tensor, self.target_critic.predictor.support)
                if mid_entropy is not None:
                    soft_rewards = rewards.float() - (mid_weight.float() * mid_entropy).sum(dim=1)
                else:
                    soft_rewards = rewards
            with self._autocast():
                _, pred_info = self.critic(critic_obs, actions, training=True)
                pred_log_probs = pred_info["log_prob"]
                gamma_arg = (
                    self.gamma
                    if (mids == 0 and self.gamma_ramp is None)
                    else bootstrap_discount.view(-1, 1)
                )
                critic_loss = self._critic_objective(
                    next_q_values,
                    next_q_log_probs_full,
                    support,
                    soft_rewards,
                    dones,
                    truncated,
                    actor_entropy,
                    pred_log_probs,
                    gamma_arg,
                )
            reward_scale_std = (
                torch.sqrt(self.reward_normalizer.rms.var)
                if self.reward_normalizer is not None
                else torch.ones((), device=self.device)
            )
            return critic_loss, reward_scale_std
        obs_all = torch.cat([critic_obs, critic_next_obs], dim=0)
        with torch.no_grad():
            with self._autocast():
                if mids > 0:
                    actor_in = torch.cat([next_obs, mid_obs.reshape(batch_size * mids, next_obs.shape[1])], dim=0)
                    sampled, actor_info = self.actor(actor_in, training=False)
                    temperature = self.temperature().detach().reshape(())
                    log_prob = actor_info["log_prob"].reshape(-1)
                    actor_entropy = temperature * log_prob[:batch_size]
                    mid_entropy = (temperature * log_prob[batch_size:].float()).view(batch_size, mids)
                    next_actions = sampled[:batch_size]
                else:
                    next_actions, actor_info = self.actor(next_obs, training=False)
                    actor_entropy = self.temperature().detach() * actor_info["log_prob"]
                    mid_entropy = None
                act_all = torch.cat([actions, next_actions], dim=0)
                if not self._crossq_no_target:
                    qs_all, q_info_all = self.target_critic(obs_all, act_all, training=True)
                    next_q_values = qs_all.chunk(2, dim=1)[1]
                    next_q_log_probs_full = q_info_all["log_prob"].chunk(2, dim=1)[1]
                    support = cast(torch.Tensor, self.target_critic.predictor.support)
            if mid_entropy is not None:
                soft_rewards = rewards.float() - (mid_weight.float() * mid_entropy).sum(dim=1)
            else:
                soft_rewards = rewards
        with self._autocast():
            pred_qs_all, pred_info_all = self.critic(obs_all, act_all, training=True)
            pred_log_probs = pred_info_all["log_prob"].chunk(2, dim=1)[0]
            if self._crossq_no_target:
                next_q_values = pred_qs_all.chunk(2, dim=1)[1].detach()
                next_q_log_probs_full = pred_info_all["log_prob"].chunk(2, dim=1)[1].detach()
                support = cast(torch.Tensor, self.critic.predictor.support)
            gamma_arg = self.gamma if (mids == 0 and self.gamma_ramp is None) else bootstrap_discount.view(-1, 1)
            critic_loss = self._critic_objective(
                next_q_values,
                next_q_log_probs_full,
                support,
                soft_rewards,
                dones,
                truncated,
                actor_entropy,
                pred_log_probs,
                gamma_arg,
            )
        reward_scale_std = (
            torch.sqrt(self.reward_normalizer.rms.var)
            if self.reward_normalizer is not None
            else torch.ones((), device=self.device)
        )
        return critic_loss, reward_scale_std

    def _vector_c51_n_step_critic_objective(
        self,
        actions: torch.Tensor,
        vec_rewards: torch.Tensor,
        next_obs: torch.Tensor,
        dones: torch.Tensor,
        truncated: torch.Tensor,
        critic_obs: torch.Tensor,
        critic_next_obs: torch.Tensor,
        bootstrap_discount: torch.Tensor,
        mid_obs: torch.Tensor,
        mid_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """4-channel Vector-C51 n-step soft categorical Bellman objective."""
        cfg = self.vector_c51
        assert cfg is not None and self._vec_c51_entropy_weights is not None
        batch_size = next_obs.shape[0]
        mids = mid_weight.shape[1]
        ent_w = self._vec_c51_entropy_weights.view(1, cfg.num_channels)
        obs_all = torch.cat([critic_obs, critic_next_obs], dim=0)
        with torch.no_grad():
            with self._autocast():
                if mids > 0:
                    actor_in = torch.cat(
                        [next_obs, mid_obs.reshape(batch_size * mids, next_obs.shape[1])],
                        dim=0,
                    )
                    sampled, actor_info = self.actor(actor_in, training=False)
                    temperature = self.temperature().detach().reshape(())
                    log_prob = actor_info["log_prob"].reshape(-1)
                    actor_entropy = temperature * log_prob[:batch_size]
                    mid_entropy = (temperature * log_prob[batch_size:].float()).view(
                        batch_size, mids
                    )
                    next_actions = sampled[:batch_size]
                else:
                    next_actions, actor_info = self.actor(next_obs, training=False)
                    actor_entropy = self.temperature().detach() * actor_info["log_prob"]
                    mid_entropy = None
                act_all = torch.cat([actions, next_actions], dim=0)
                use_half = bool(getattr(self, "_critic_half_predictor", False))
                use_fused = bool(getattr(self, "_fused_vector_c51", False))
                if use_half or use_fused:
                    from .fast_learner_ops import (
                        can_use_fused_vector_c51,
                        can_use_half_predictor,
                        critic_trunk_forward,
                        fused_vector_c51_critic_losses,
                        vector_c51_head_log_probs_only,
                        vector_c51_head_raw_lw,
                    )

                    can_split = can_use_half_predictor(self.target_critic) and can_use_half_predictor(
                        self.critic
                    )
                    use_half = use_half and can_split
                    use_fused = (
                        use_fused
                        and can_split
                        and can_use_fused_vector_c51(
                            num_ensemble=int(self.critic.predictor.logit_w.weight.shape[0]),
                            num_bins=int(self.critic.predictor.num_bins),
                            device=obs_all.device,
                            q_aggregation=self.q_aggregation,
                            critic_target_reduction=self.critic_target_reduction,
                        )
                    )
                if use_half or use_fused:
                    x_t = critic_trunk_forward(self.target_critic, obs_all, act_all, training=True)
                    if use_half:
                        x_t = x_t[:, batch_size:]
                    x_t = self.target_critic.post_norm(x_t)
                    if use_fused:
                        next_lw, next_bias = vector_c51_head_raw_lw(self.target_critic.predictor, x_t)
                        if not use_half:
                            next_lw = next_lw[:, batch_size:]
                        next_q_values = None
                        next_q_log_probs_full = None
                    elif self.q_aggregation != "mean" and self.critic_target_reduction == "mean":
                        next_q_log_probs_full = vector_c51_head_log_probs_only(
                            self.target_critic.predictor, x_t
                        )
                        next_q_values = torch.empty(
                            (next_q_log_probs_full.shape[0], batch_size, cfg.num_channels),
                            device=obs_all.device,
                            dtype=next_q_log_probs_full.dtype,
                        )
                    else:
                        next_q_values, q_info_half = self.target_critic.predictor(x_t)
                        next_q_log_probs_full = q_info_half["log_prob"]
                else:
                    qs_all, q_info_all = self.target_critic(obs_all, act_all, training=True)
                    next_q_values = qs_all.chunk(2, dim=1)[1]
                    next_q_log_probs_full = q_info_all["log_prob"].chunk(2, dim=1)[1]
                channel_supports = cast(torch.Tensor, self.target_critic.predictor.channel_supports)
            if mid_entropy is not None:
                mid_ent_sum = (mid_weight.float() * mid_entropy).sum(dim=1, keepdim=True)
                soft_vec_rewards = vec_rewards.float() - mid_ent_sum * ent_w
            else:
                soft_vec_rewards = vec_rewards.float()
            vec_actor_entropy = actor_entropy.float().reshape(batch_size, 1) * ent_w
        with self._autocast():
            gamma_arg = (
                self.gamma
                if (mids == 0 and self.gamma_ramp is None)
                else bootstrap_discount.view(-1, 1)
            )
            if use_fused:
                x_o = critic_trunk_forward(self.critic, obs_all, act_all, training=True)
                if use_half:
                    x_o = x_o[:, :batch_size]
                x_o = self.critic.post_norm(x_o)
                pred_lw, pred_bias = vector_c51_head_raw_lw(self.critic.predictor, x_o)
                if not use_half:
                    pred_lw = pred_lw[:, :batch_size]
                critic_loss, _, _ = fused_vector_c51_critic_losses(
                    next_lw,
                    next_bias,
                    pred_lw,
                    pred_bias,
                    channel_supports,
                    soft_vec_rewards,
                    dones,
                    truncated,
                    vec_actor_entropy,
                    gamma_arg,
                    is_weights=None,
                    loss_reduction=cfg.loss_reduction,
                    v_min=getattr(self, "_vec_c51_v_min", None),
                    dz=getattr(self, "_vec_c51_dz", None),
                )
            elif use_half:
                x_o = critic_trunk_forward(self.critic, obs_all, act_all, training=True)
                x_o = self.critic.post_norm(x_o[:, :batch_size])
                pred_log_probs = vector_c51_head_log_probs_only(self.critic.predictor, x_o)
                critic_loss, _ = vector_c51_critic_losses(
                    next_q_values,
                    next_q_log_probs_full,
                    channel_supports,
                    soft_vec_rewards,
                    dones,
                    truncated,
                    vec_actor_entropy,
                    pred_log_probs,
                    gamma_arg,
                    q_aggregation=self.q_aggregation,
                    critic_target_reduction=self.critic_target_reduction,
                    loss_reduction=cfg.loss_reduction,
                )
            else:
                _, pred_info_all = self.critic(obs_all, act_all, training=True)
                pred_log_probs = pred_info_all["log_prob"].chunk(2, dim=1)[0]
                critic_loss, _ = vector_c51_critic_losses(
                    next_q_values,
                    next_q_log_probs_full,
                    channel_supports,
                    soft_vec_rewards,
                    dones,
                    truncated,
                    vec_actor_entropy,
                    pred_log_probs,
                    gamma_arg,
                    q_aggregation=self.q_aggregation,
                    critic_target_reduction=self.critic_target_reduction,
                    loss_reduction=cfg.loss_reduction,
                )
        reward_scale_std = (
            torch.sqrt(self.reward_normalizer.rms.var)
            if self.reward_normalizer is not None
            else torch.ones((), device=self.device)
        )
        return critic_loss, reward_scale_std

    def _vector_c51_n_step_critic_objective_with_per(
        self,
        actions: torch.Tensor,
        vec_rewards: torch.Tensor,
        next_obs: torch.Tensor,
        dones: torch.Tensor,
        truncated: torch.Tensor,
        critic_obs: torch.Tensor,
        critic_next_obs: torch.Tensor,
        is_weights: torch.Tensor,
        bootstrap_discount: torch.Tensor,
        mid_obs: torch.Tensor,
        mid_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """4-channel Vector-C51 x SIR-PER bridged n-step critic objective.

        Computes IS-weighted 4-channel Vector-C51 critic loss and detached ``(B,)`` scalar
        per-sample cross-entropy sum (``sum_{c=0..3} CE_c(s, a)``) to drive SIR-C51-PER
        priority writeback with zero host sync and full CUDA-Graph safety.
        """
        cfg = self.vector_c51
        assert cfg is not None and self._vec_c51_entropy_weights is not None
        batch_size = next_obs.shape[0]
        mids = mid_weight.shape[1]
        ent_w = self._vec_c51_entropy_weights.view(1, cfg.num_channels)
        obs_all = torch.cat([critic_obs, critic_next_obs], dim=0)
        with torch.no_grad():
            with self._autocast():
                if mids > 0:
                    actor_in = torch.cat(
                        [next_obs, mid_obs.reshape(batch_size * mids, next_obs.shape[1])],
                        dim=0,
                    )
                    sampled, actor_info = self.actor(actor_in, training=False)
                    temperature = self.temperature().detach().reshape(())
                    log_prob = actor_info["log_prob"].reshape(-1)
                    actor_entropy = temperature * log_prob[:batch_size]
                    mid_entropy = (temperature * log_prob[batch_size:].float()).view(
                        batch_size, mids
                    )
                    next_actions = sampled[:batch_size]
                else:
                    next_actions, actor_info = self.actor(next_obs, training=False)
                    actor_entropy = self.temperature().detach() * actor_info["log_prob"]
                    mid_entropy = None
                act_all = torch.cat([actions, next_actions], dim=0)
                use_half = bool(getattr(self, "_critic_half_predictor", False))
                use_fused = bool(getattr(self, "_fused_vector_c51", False))
                if use_half or use_fused:
                    from .fast_learner_ops import (
                        can_use_fused_vector_c51,
                        can_use_half_predictor,
                        critic_trunk_forward,
                        fused_vector_c51_critic_losses,
                        vector_c51_head_log_probs_only,
                        vector_c51_head_raw_lw,
                    )

                    can_split = can_use_half_predictor(self.target_critic) and can_use_half_predictor(
                        self.critic
                    )
                    use_half = use_half and can_split
                    use_fused = (
                        use_fused
                        and can_split
                        and can_use_fused_vector_c51(
                            num_ensemble=int(self.critic.predictor.logit_w.weight.shape[0]),
                            num_bins=int(self.critic.predictor.num_bins),
                            device=obs_all.device,
                            q_aggregation=self.q_aggregation,
                            critic_target_reduction=self.critic_target_reduction,
                        )
                    )
                if use_half or use_fused:
                    x_t = critic_trunk_forward(self.target_critic, obs_all, act_all, training=True)
                    if use_half:
                        x_t = x_t[:, batch_size:]
                    x_t = self.target_critic.post_norm(x_t)
                    if use_fused:
                        next_lw, next_bias = vector_c51_head_raw_lw(self.target_critic.predictor, x_t)
                        if not use_half:
                            next_lw = next_lw[:, batch_size:]
                        next_q_values = None
                        next_q_log_probs_full = None
                    elif self.q_aggregation != "mean" and self.critic_target_reduction == "mean":
                        next_q_log_probs_full = vector_c51_head_log_probs_only(
                            self.target_critic.predictor, x_t
                        )
                        next_q_values = torch.empty(
                            (next_q_log_probs_full.shape[0], batch_size, cfg.num_channels),
                            device=obs_all.device,
                            dtype=next_q_log_probs_full.dtype,
                        )
                    else:
                        next_q_values, q_info_half = self.target_critic.predictor(x_t)
                        next_q_log_probs_full = q_info_half["log_prob"]
                else:
                    qs_all, q_info_all = self.target_critic(obs_all, act_all, training=True)
                    next_q_values = qs_all.chunk(2, dim=1)[1]
                    next_q_log_probs_full = q_info_all["log_prob"].chunk(2, dim=1)[1]
                channel_supports = cast(torch.Tensor, self.target_critic.predictor.channel_supports)
            if mid_entropy is not None:
                mid_ent_sum = (mid_weight.float() * mid_entropy).sum(dim=1, keepdim=True)
                soft_vec_rewards = vec_rewards.float() - mid_ent_sum * ent_w
            else:
                soft_vec_rewards = vec_rewards.float()
            vec_actor_entropy = actor_entropy.float().reshape(batch_size, 1) * ent_w
        with self._autocast():
            gamma_arg = (
                self.gamma
                if (mids == 0 and self.gamma_ramp is None)
                else bootstrap_discount.view(-1, 1)
            )
            if use_fused:
                x_o = critic_trunk_forward(self.critic, obs_all, act_all, training=True)
                if use_half:
                    x_o = x_o[:, :batch_size]
                x_o = self.critic.post_norm(x_o)
                pred_lw, pred_bias = vector_c51_head_raw_lw(self.critic.predictor, x_o)
                if not use_half:
                    pred_lw = pred_lw[:, :batch_size]
                critic_loss, _, sample_losses = fused_vector_c51_critic_losses(
                    next_lw,
                    next_bias,
                    pred_lw,
                    pred_bias,
                    channel_supports,
                    soft_vec_rewards,
                    dones,
                    truncated,
                    vec_actor_entropy,
                    gamma_arg,
                    is_weights,
                    loss_reduction=cfg.loss_reduction,
                    per_channel_weights=self._vec_c51_per_channel_weights,
                    v_min=getattr(self, "_vec_c51_v_min", None),
                    dz=getattr(self, "_vec_c51_dz", None),
                )
            elif use_half:
                x_o = critic_trunk_forward(self.critic, obs_all, act_all, training=True)
                x_o = self.critic.post_norm(x_o[:, :batch_size])
                pred_log_probs = vector_c51_head_log_probs_only(self.critic.predictor, x_o)
                critic_loss, _, sample_losses = vector_c51_critic_losses_with_per(
                    next_q_values,
                    next_q_log_probs_full,
                    channel_supports,
                    soft_vec_rewards,
                    dones,
                    truncated,
                    vec_actor_entropy,
                    pred_log_probs,
                    gamma_arg,
                    is_weights,
                    q_aggregation=self.q_aggregation,
                    critic_target_reduction=self.critic_target_reduction,
                    loss_reduction=cfg.loss_reduction,
                    per_channel_weights=self._vec_c51_per_channel_weights,
                )
            else:
                _, pred_info_all = self.critic(obs_all, act_all, training=True)
                pred_log_probs = pred_info_all["log_prob"].chunk(2, dim=1)[0]
                critic_loss, _, sample_losses = vector_c51_critic_losses_with_per(
                    next_q_values,
                    next_q_log_probs_full,
                    channel_supports,
                    soft_vec_rewards,
                    dones,
                    truncated,
                    vec_actor_entropy,
                    pred_log_probs,
                    gamma_arg,
                    is_weights,
                    q_aggregation=self.q_aggregation,
                    critic_target_reduction=self.critic_target_reduction,
                    loss_reduction=cfg.loss_reduction,
                    per_channel_weights=self._vec_c51_per_channel_weights,
                )
        reward_scale_std = (
            torch.sqrt(self.reward_normalizer.rms.var)
            if self.reward_normalizer is not None
            else torch.ones((), device=self.device)
        )
        return critic_loss, reward_scale_std, sample_losses

    def _n_step_update_critic(self, batch: dict[str, torch.Tensor], **kwargs: Any) -> dict[str, float]:
        """Run UniLab's update_critic on the n-step batch with the extra objective inputs bound."""
        from .n_step import n_step_critic_inputs

        critic_batch, (discount, mid_obs, mid_weight) = n_step_critic_inputs(
            batch, gamma=self.gamma, n_step=self.n_step, device=self.device,
            discount_powers=self._discount_powers,
        )
        raw_critic_batch = critic_batch
        if self.critic_obs_normalizer is not None:
            norm_critic_obs = self._maybe_normalize_critic_obs(
                critic_batch["critic"].to(self.device), update=True
            )
            norm_critic_next = self._maybe_normalize_critic_obs(
                critic_batch["next_critic"].to(self.device), update=False
            )
            critic_batch = {
                **critic_batch,
                "critic": norm_critic_obs,
                "next_critic": norm_critic_next,
            }
        mid_obs = self._maybe_normalize_obs(
            mid_obs.reshape(-1, batch["obs"].shape[1]), update=False
        ).reshape(mid_obs.shape)
        count = int(self.critic_scheduler.last_epoch)
        if count in self.N_STEP_SAMPLE_LOG_UPDATES and not getattr(self, "_capture_update_cycle", False) and not getattr(self, "_in_update_cycle", False):
            self._log_n_step_sample(batch, critic_batch, discount, mid_weight, count)
        qd = getattr(self, "qd_stats", None)
        if qd is not None:  # Optional per-cell disagreement update before critic step
            qd.update(self.critic, critic_batch)
        sp = getattr(self, "critic_sp", None)
        if sp is not None and not getattr(self, "_capture_update_cycle", False):  # Optional shrink-and-perturb stats
            sp.observe(batch, count)
        compiled = self.__dict__.get("_full_critic_objective")
        if self._c51_per_enabled and self.vector_c51 is not None:
            is_weights = self._c51_per_is_weights_for_batch(batch)
            if "nstep_vec_rewards" not in batch:
                raise KeyError("vector_c51 n_step critic update requires 'nstep_vec_rewards' in batch")
            vec_returns = accumulate_n_step_vec_returns(
                batch["nstep_vec_rewards"],
                batch["nstep_active"],
                gamma=self.gamma,
                n_step=self.n_step,
                device=self.device,
                discount_powers=self._discount_powers,
            )
            if self.reward_normalizer is not None:
                vec_returns = self.reward_normalizer.normalize(vec_returns.reshape(-1)).view_as(
                    vec_returns
                )
            per_objective = (
                self._compiled_critic_objective_per
                if self._compiled_critic_objective_per is not None
                else self._full_critic_objective_with_per
            )

            def _wrapped_vec_c51_per_objective(*args: Any) -> tuple[torch.Tensor, torch.Tensor]:
                critic_loss, reward_scale_std, sample_losses = per_objective(
                    *args, is_weights, discount, mid_obs, mid_weight, vec_returns
                )
                self._record_critic_sample_losses(sample_losses)
                return critic_loss, reward_scale_std

            self.__dict__["_full_critic_objective"] = _wrapped_vec_c51_per_objective
        elif self._c51_per_enabled:
            is_weights = self._c51_per_is_weights_for_batch(batch)
            per_objective = (
                self._compiled_critic_objective_per
                if self._compiled_critic_objective_per is not None
                else self._full_critic_objective_with_per
            )

            def _wrapped_c51_per_objective(*args: Any) -> tuple[torch.Tensor, torch.Tensor]:
                critic_loss, reward_scale_std, sample_losses = per_objective(
                    *args, is_weights, discount, mid_obs, mid_weight
                )
                self._record_critic_sample_losses(sample_losses)
                return critic_loss, reward_scale_std

            self.__dict__["_full_critic_objective"] = _wrapped_c51_per_objective
        elif self.vector_c51 is not None:
            objective = compiled if compiled is not None else self._full_critic_objective
            if "nstep_vec_rewards" not in batch:
                raise KeyError("vector_c51 n_step critic update requires 'nstep_vec_rewards' in batch")
            vec_returns = accumulate_n_step_vec_returns(
                batch["nstep_vec_rewards"],
                batch["nstep_active"],
                gamma=self.gamma,
                n_step=self.n_step,
                device=self.device,
                discount_powers=self._discount_powers,
            )
            if self.reward_normalizer is not None:
                vec_returns = self.reward_normalizer.normalize(vec_returns.reshape(-1)).view_as(
                    vec_returns
                )
            self.__dict__["_full_critic_objective"] = lambda *args: objective(
                *args, discount, mid_obs, mid_weight, vec_rewards=vec_returns
            )
        else:
            objective = compiled if compiled is not None else self._full_critic_objective
            self.__dict__["_full_critic_objective"] = lambda *args: objective(*args, discount, mid_obs, mid_weight)
        try:
            metrics = super().update_critic(critic_batch, **kwargs)
        finally:
            if compiled is None:
                del self.__dict__["_full_critic_objective"]
            else:
                self.__dict__["_full_critic_objective"] = compiled
        if self.c51_audit_iteration == self._ramp_iteration and not getattr(self, "_capture_update_cycle", False):
            self._log_atom_mass(raw_critic_batch, self._ramp_iteration)
        return metrics

    @torch.no_grad()
    def _log_atom_mass(self, batch, iteration: int) -> None:
        critic_obs = self._maybe_normalize_critic_obs(
            batch["critic"].to(self.device), update=False
        )
        q_vals, info = self.critic(critic_obs, batch["actions"].to(self.device), training=False)
        if self.vector_c51 is not None:
            ch_mass = info["log_prob"].float().exp().mean(dim=(0, 1))  # (K, num_bins)
            ch_supports = self.critic.predictor.channel_supports.float()
            support = self.critic.predictor.support
            mean_mass = ch_mass.mean(dim=0)
            ch_min = [float(ch_mass[k, 0]) for k in range(ch_mass.shape[0])]
            ch_max = [float(ch_mass[k, -1]) for k in range(ch_mass.shape[0])]
            ch_q_mean = [float(x) for x in q_vals.float().mean(dim=(0, 1)).tolist()]
            row: dict[str, Any] = {
                "iteration": iteration,
                "rows": batch["actions"].shape[0],
                "vector_c51": True,
                "channel_names": list(VECTOR_CHANNEL_NAMES),
                "support": support.tolist(),
                "mean_mass": mean_mass.tolist(),
                "mass_above_5": float(mean_mass[support > 5].sum()),
                "mass_at_min": float(max(ch_min)),
                "mass_at_max": float(max(ch_max)),
                "max_endpoint_mass": float(max(max(ch_min), max(ch_max))),
                "channel_q_mean": ch_q_mean,
                "channel_mass_at_min": ch_min,
                "channel_mass_at_max": ch_max,
                "channel_supports": ch_supports.tolist(),
                "channel_mean_mass": ch_mass.tolist(),
            }
            print("SONIC-C51-ATOMS " + json.dumps(row, allow_nan=False), flush=True)
            return
        mass = info["log_prob"].float().exp().mean(dim=(0, 1))
        support = self.critic.predictor.support
        row = {
            "iteration": iteration,
            "rows": batch["actions"].shape[0],
            "support": support.tolist(),
            "mean_mass": mass.tolist(),
            "mass_above_5": float(mass[support > 5].sum()),
            "mass_at_max": float(mass[-1]),
        }
        print("SONIC-C51-ATOMS " + json.dumps(row, allow_nan=False), flush=True)

    @torch.no_grad()
    def _log_n_step_sample(self, batch, critic_batch, discount, mid_weight, count: int) -> None:
        """One line on the n-step windows actually sampled (discount mean ~ gamma^n without early cuts)."""
        active = batch["nstep_active"].float()
        length = active.sum(dim=1)
        dones = critic_batch["dones"].float()
        trunc = critic_batch["truncated"].float()
        print(
            f"[NStep] sample critic_updates={count} rows={int(active.shape[0])} "
            f"disc_mean={float(discount.float().mean()):.6g} gamma^n={self._diagnostic_gamma() ** self.n_step:.6g} "
            f"len_mean={float(length.mean()):.4g} full_frac={float((length == self.n_step).float().mean()):.4g} "
            f"done_frac={float(dones.mean()):.4g} trunc_frac={float(trunc.mean()):.4g} "
            f"R_mean={float(critic_batch['rewards'].float().mean()):.5g} "
            f"r1_mean={float(batch['rewards'].float().mean()):.5g} "
            f"mid_w_mean={float(mid_weight.float().sum(dim=1).mean()):.4g} "
            f"target_reduction={self.critic_target_reduction}",
            flush=True,
        )

    def _td_lambda_critic_objective(
        self,
        actions: torch.Tensor,
        critic_obs: torch.Tensor,
        critic_next_obs: torch.Tensor,
        raw_cum_rewards: torch.Tensor,
        active: torch.Tensor,
        step_dones: torch.Tensor,
        step_truncated: torch.Tensor,
        all_next_obs: torch.Tensor,
        all_next_critic: torch.Tensor,
        discount_powers: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Truncated soft distributional TD(lambda) C51 target mixed in linear probability space.

        For each horizon n = 1..N (0-indexed k = 0..N-1), projects the soft n-step return
        distribution onto the C51 support (strict stop at done, bootstrap on timeout/frontier),
        then forms target_probs = sum_{k=0}^{N-1} w_k * probs_k in FP32 linear probability space.
        """
        if self.value_heads is not None:
            raise ValueError("value heads assume n_step == 1")
        if self.q_aggregation == "mean":
            raise ValueError("td_lambda is not implemented with q_aggregation='mean'")
        assert self._td_lambda_weights_tensor is not None
        batch_size = actions.shape[0]
        n = int(self.n_step)
        obs_dim = all_next_obs.shape[2]
        crit_dim = critic_obs.shape[1]
        if self.reward_normalizer is not None:
            norm_cum_rewards = self.reward_normalizer.normalize(raw_cum_rewards.reshape(-1)).view(batch_size, n)
        else:
            norm_cum_rewards = raw_cum_rewards
        with torch.no_grad():
            with self._autocast():
                actor_in = all_next_obs.transpose(0, 1).reshape(n * batch_size, obs_dim)
                sampled, actor_info = self.actor(actor_in, training=False)
                temperature = self.temperature().detach().reshape(())
                ent = (temperature * actor_info["log_prob"].reshape(-1).float()).view(n, batch_size)
                target_obs_all = torch.cat(
                    [critic_obs, all_next_critic.transpose(0, 1).reshape(n * batch_size, crit_dim)], dim=0
                )
                target_act_all = torch.cat([actions, sampled], dim=0)
                qs_all, q_info_all = self.target_critic(target_obs_all, target_act_all, training=True)
                num_ens = qs_all.shape[0]
                num_bins = q_info_all["log_prob"].shape[-1]
                next_qs = qs_all[:, batch_size:].view(num_ens, n, batch_size)
                next_lps = q_info_all["log_prob"][:, batch_size:].view(num_ens, n, batch_size, num_bins)
                support = cast(torch.Tensor, self.target_critic.predictor.support).float()
            mid_terms = active[:, 1:].float() * discount_powers[1:n].view(1, n - 1) * ent[: n - 1].transpose(0, 1)
            mid_cum = torch.cumsum(mid_terms, dim=1)
            zero_col = torch.zeros((batch_size, 1), device=actions.device, dtype=torch.float32)
            soft_rewards = norm_cum_rewards.float() - torch.cat([zero_col, mid_cum], dim=1)
            cum_lengths = torch.cumsum(active.long(), dim=1)
            discounts = discount_powers.index_select(0, cum_lengths.reshape(-1)).view(batch_size, n)
            if self.critic_target_reduction == "mean":
                selected_lps = (torch.logsumexp(next_lps.float(), dim=0) - math.log(num_ens)).reshape(
                    n * batch_size, num_bins
                )
            else:
                selected_lps = select_min_q_log_probs(
                    next_qs.reshape(num_ens, n * batch_size),
                    next_lps.reshape(num_ens, n * batch_size, num_bins),
                ).float()
            probs_all = compute_categorical_td_target(
                support=support,
                target_log_probs=selected_lps,
                reward=soft_rewards.transpose(0, 1).reshape(n * batch_size),
                dones=step_dones.transpose(0, 1).reshape(n * batch_size).float(),
                truncated=step_truncated.transpose(0, 1).reshape(n * batch_size).float(),
                actor_entropy=ent.reshape(n * batch_size),
                gamma=discounts.transpose(0, 1).reshape(n * batch_size, 1),
            ).view(n, batch_size, num_bins)
            w = self._td_lambda_weights_tensor.view(n, 1, 1)
            target_probs = (w * probs_all).sum(dim=0)
            next_actions_last = sampled[(n - 1) * batch_size :]
        online_obs_all = torch.cat([critic_obs, critic_next_obs], dim=0)
        online_act_all = torch.cat([actions, next_actions_last], dim=0)
        with self._autocast():
            _, pred_info_all = self.critic(online_obs_all, online_act_all, training=True)
            pred_log_probs = pred_info_all["log_prob"].chunk(2, dim=1)[0]
            critic_loss = cast(
                torch.Tensor,
                -(target_probs.to(pred_log_probs.dtype).unsqueeze(0) * pred_log_probs).sum(dim=-1).mean(),
            )
        reward_scale_std = (
            torch.sqrt(self.reward_normalizer.rms.var)
            if self.reward_normalizer is not None
            else torch.ones((), device=self.device)
        )
        return critic_loss, reward_scale_std

    def _td_lambda_update_critic(self, batch: dict[str, torch.Tensor], **kwargs: Any) -> dict[str, float]:
        """Run critic update with truncated soft distributional TD(lambda) targets."""
        from .n_step import td_lambda_critic_inputs

        critic_batch, (
            step_rewards,
            active,
            step_dones,
            step_truncated,
            all_next_obs,
            all_next_critic,
            mid_obs,
            powers,
        ) = td_lambda_critic_inputs(
            batch,
            gamma=self.gamma,
            n_step=self.n_step,
            device=self.device,
            discount_powers=self._discount_powers,
        )
        obs_dim = batch["obs"].shape[1]
        active_horizons = self._td_lambda_active_horizons
        count = int(self.critic_scheduler.last_epoch)
        qd = getattr(self, "qd_stats", None)
        if qd is not None:
            qd.update(self.critic, batch)
        sp = getattr(self, "critic_sp", None)
        if sp is not None and not getattr(self, "_capture_update_cycle", False):
            sp.observe(batch, count)

        # Single active horizon (e.g. lambda=0 -> 1-step, or w_3=1 -> n_step=3): exact equivalence path.
        if len(active_horizons) == 1:
            h = active_horizons[0]
            sub_active = active[:, : h + 1]
            sub_r = step_rewards[:, : h + 1]
            sub_weights = sub_active * powers[: h + 1]
            sub_lengths = sub_active.sum(dim=1)
            sub_discount = powers.index_select(0, sub_lengths.long())
            sub_batch = dict(batch)
            sub_batch["rewards"] = batch["rewards"] if h == 0 else (sub_r * sub_weights).sum(dim=1)
            sub_batch["next_obs"] = batch["next_obs"] if h == 0 else all_next_obs[:, h]
            sub_batch["dones"] = batch["dones"] if h == 0 else step_dones[:, h]
            sub_batch["truncated"] = batch["truncated"] if h == 0 else step_truncated[:, h]
            if "nstep_all_next_critic" in batch:
                sub_batch["next_critic"] = batch["next_critic"] if h == 0 else all_next_critic[:, h]
            if h == 0:
                sub_mid_obs = mid_obs[:, :0]
                sub_mid_weight = sub_weights[:, 1:1]
            else:
                sub_mid_obs = self._maybe_normalize_obs(
                    mid_obs[:, : h * obs_dim].reshape(-1, obs_dim), update=False
                ).reshape(batch["obs"].shape[0], h * obs_dim)
                sub_mid_weight = sub_weights[:, 1:]
            compiled = self.__dict__.get("_full_critic_objective")
            objective = compiled if compiled is not None else self._full_critic_objective
            self.__dict__["_full_critic_objective"] = lambda *args: objective(
                *args, sub_discount, sub_mid_obs, sub_mid_weight
            )
            try:
                metrics = super().update_critic(sub_batch, **kwargs)
            finally:
                if compiled is None:
                    del self.__dict__["_full_critic_objective"]
                else:
                    self.__dict__["_full_critic_objective"] = compiled
            if self.c51_audit_iteration == self._ramp_iteration:
                self._log_atom_mass(sub_batch, self._ramp_iteration)
            return metrics

        # General multi-horizon truncated TD(lambda) path.
        all_next_obs = self._maybe_normalize_obs(
            all_next_obs.reshape(-1, obs_dim), update=False
        ).reshape(all_next_obs.shape)
        n = int(self.n_step)
        raw_cum_rewards = torch.cumsum(step_rewards * active * powers[:n], dim=1)
        if count in self.N_STEP_SAMPLE_LOG_UPDATES and not getattr(self, "_capture_update_cycle", False):
            full_lengths = active.sum(dim=1)
            full_disc = powers.index_select(0, full_lengths.long())
            self._log_n_step_sample(batch, critic_batch, full_disc, (active * powers[:n])[:, 1:], count)
        compiled = self.__dict__.get("_full_critic_objective")
        objective = compiled if compiled is not None else self._full_critic_objective
        self.__dict__["_full_critic_objective"] = lambda *args: objective(
            *args,
            None,
            None,
            None,
            raw_cum_rewards,
            active,
            step_dones,
            step_truncated,
            all_next_obs,
            all_next_critic,
            powers,
        )
        try:
            metrics = super().update_critic(critic_batch, **kwargs)
        finally:
            if compiled is None:
                del self.__dict__["_full_critic_objective"]
            else:
                self.__dict__["_full_critic_objective"] = compiled
        if self.c51_audit_iteration == self._ramp_iteration:
            self._log_atom_mass(critic_batch, self._ramp_iteration)
        return metrics

    def update_critic(self, batch: dict[str, torch.Tensor], **kwargs: Any) -> dict[str, float]:
        obs_cache = getattr(self, "_obs_norm_cycle_cache", None)
        if obs_cache is not None:
            obs_cache.clear()
        if self.q_audit and not getattr(self, "_capture_update_cycle", False) and not getattr(self, "_in_update_cycle", False):
            count = int(self.critic_scheduler.last_epoch)
            if count % self.Q_AUDIT_EVERY == 0:
                self._q_audit(batch, count)
        if self.n_step != 1:
            if self.td_lambda is not None:
                return self._td_lambda_update_critic(batch, **kwargs)
            return self._n_step_update_critic(batch, **kwargs)
        if self.gamma_schedule is not None:
            from .value_heads import refresh_gamma_schedule

            refresh_gamma_schedule(self)
        if self.value_heads is not None or self.gamma_schedule is not None:
            count = int(self.critic_scheduler.last_epoch)
            if count in self.VALUE_AUDIT_UPDATES:
                self._value_audit(batch, count)
        if self.critic_obs_normalizer is not None:
            c_obs = self._maybe_normalize_critic_obs(batch["critic"].to(self.device), update=True)
            c_next = self._maybe_normalize_critic_obs(batch["next_critic"].to(self.device), update=False)
            batch = {**batch, "critic": c_obs, "next_critic": c_next}
        if self._c51_per_enabled:
            is_weights = self._c51_per_is_weights_for_batch(batch)
            compiled = self.__dict__.get("_full_critic_objective")
            per_objective = (
                self._compiled_critic_objective_per
                if self._compiled_critic_objective_per is not None
                else self._full_critic_objective_with_per
            )

            def _wrapped_c51_per_objective(*args: Any) -> tuple[torch.Tensor, torch.Tensor]:
                critic_loss, reward_scale_std, sample_losses = per_objective(*args, is_weights)
                self._record_critic_sample_losses(sample_losses)
                return critic_loss, reward_scale_std

            self.__dict__["_full_critic_objective"] = _wrapped_c51_per_objective
            try:
                return super().update_critic(batch, **kwargs)
            finally:
                if compiled is None:
                    del self.__dict__["_full_critic_objective"]
                else:
                    self.__dict__["_full_critic_objective"] = compiled
        return super().update_critic(batch, **kwargs)

    @torch.no_grad()
    def _q_audit_row(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        """Online Q(s, a) on replay pairs vs one-step soft Bellman references (normalized reward units).

        Uses running BN statistics (training=False), so no module state changes; the caller forks the RNG.
        ``target_min`` / ``target_mean`` are the expectations of the projected one-step targets with each
        reduction (same next action), so min and mean arms report comparable numbers. ``r_over_1mg`` is the
        steady-state scale r_mean / (1 - gamma). No Monte-Carlo return reference (needs episode tracking).
        """
        dev = self.device
        next_obs = self._maybe_normalize_obs(batch["next_obs"].to(dev), update=False)
        actions = batch["actions"].to(dev)
        rewards = batch["rewards"].to(dev)
        if self.reward_normalizer is not None:
            rewards = self.reward_normalizer.normalize(rewards)
        rewards = rewards.float()
        dones, truncated = batch["dones"].to(dev).float(), batch["truncated"].to(dev).float()
        critic_obs = self._maybe_normalize_critic_obs(batch["critic"].to(dev), update=False)
        critic_next = self._maybe_normalize_critic_obs(batch["next_critic"].to(dev), update=False)
        q, q_info = self.critic(critic_obs, actions, training=False)
        if self.vector_c51 is not None:
            from .n_step import n_step_critic_inputs
            from .vector_c51 import (
                VECTOR_CHANNEL_NAMES,
                accumulate_n_step_vec_returns,
                vector_c51_critic_losses,
            )

            cfg = self.vector_c51
            q_vec = q.float()  # (E, B, K)
            q_sum = q_vec.sum(dim=-1)  # (E, B)
            next_actions, info = self.actor(next_obs, training=False)
            entropy = (self.temperature().detach() * info["log_prob"]).float().reshape(-1)
            nq_vec, nq_info = self.target_critic(critic_next, next_actions, training=False)
            nq_vec = nq_vec.float()  # (E, B, K)
            nq_sum = nq_vec.sum(dim=-1)  # (E, B)
            ch_mass = q_info["log_prob"].float().exp().mean(dim=(0, 1))  # (K, num_bins)
            ch_supports = self.target_critic.predictor.channel_supports.float()
            gamma = self._diagnostic_gamma()
            q_min, q_mean = q_sum.min(0).values, q_sum.mean(0)
            q2 = q_sum[1] if q_sum.shape[0] > 1 else q_sum[0]
            row: dict[str, float] = {
                "q1": float(q_sum[0].mean()),
                "q2": float(q2.mean()),
                "q_min": float(q_min.mean()),
                "q_mean": float(q_mean.mean()),
                "q_gap": float((q_sum[0] - q2).abs().mean()),
                "target_q_min": float(nq_sum.min(0).values.mean()),
                "target_q_mean": float(nq_sum.mean(0).mean()),
                "r_mean": float(rewards.mean()),
                "r_over_1mg": float(rewards.mean()) / max(1.0 - gamma, 1e-6),
                "w_foot": float(self._vec_c51_foot_arm_weight.item()),
                "w_root": float(self._vec_c51_root_arm_weight.item()),
                "max_endpoint_mass": float(max(ch_mass[:, 0].max(), ch_mass[:, -1].max())),
            }
            for k, cname in enumerate(VECTOR_CHANNEL_NAMES):
                row[f"q_{cname}"] = float(q_vec[:, :, k].mean())
                row[f"mmin_{cname}"] = float(ch_mass[k, 0])
                row[f"mmax_{cname}"] = float(ch_mass[k, -1])
            if "nstep_vec_rewards" in batch and "nstep_active" in batch:
                cb, (disc, m_obs, m_w) = n_step_critic_inputs(
                    batch,
                    gamma=self.gamma,
                    n_step=self.n_step,
                    device=dev,
                    discount_powers=self._discount_powers,
                )
                vr = accumulate_n_step_vec_returns(
                    batch["nstep_vec_rewards"],
                    batch["nstep_active"],
                    gamma=self.gamma,
                    n_step=self.n_step,
                    device=dev,
                    discount_powers=self._discount_powers,
                )
                if self.reward_normalizer is not None:
                    vr = self.reward_normalizer.normalize(vr.reshape(-1)).view_as(vr)
                n_obs = self._maybe_normalize_obs(cb["next_obs"].to(dev), update=False)
                n_crit = self._maybe_normalize_critic_obs(cb["next_critic"].to(dev), update=False)
                n_act, n_info = self.actor(n_obs, training=False)
                n_ent = (self.temperature().detach() * n_info["log_prob"]).float().reshape(-1)
                ent_w = self._vec_c51_entropy_weights.view(1, cfg.num_channels)
                mids = m_w.shape[1]
                if mids > 0:
                    b_sz = n_obs.shape[0]
                    m_obs_n = self._maybe_normalize_obs(
                        m_obs.reshape(-1, batch["obs"].shape[1]), update=False
                    )
                    _, m_info = self.actor(m_obs_n, training=False)
                    m_ent = (self.temperature().detach() * m_info["log_prob"].reshape(-1).float()).view(
                        b_sz, mids
                    )
                    soft_vr = vr.float() - (m_w.float() * m_ent).sum(dim=1, keepdim=True) * ent_w
                else:
                    soft_vr = vr.float()
                tnq, tnq_info = self.target_critic(n_crit, n_act, training=False)
                _, per_ch = vector_c51_critic_losses(
                    tnq.float(),
                    tnq_info["log_prob"].float(),
                    ch_supports,
                    soft_vr,
                    cb["dones"].to(dev).float(),
                    cb["truncated"].to(dev).float(),
                    n_ent.unsqueeze(-1) * ent_w,
                    q_info["log_prob"].float(),
                    disc.view(-1, 1),
                    q_aggregation=self.q_aggregation,
                    critic_target_reduction=self.critic_target_reduction,
                    loss_reduction=cfg.loss_reduction,
                )
                for k, cname in enumerate(VECTOR_CHANNEL_NAMES):
                    row[f"loss_{cname}"] = float(per_ch[k])
            return row
        q = q.float().reshape(q.shape[0], -1)
        next_actions, info = self.actor(next_obs, training=False)
        entropy = (self.temperature().detach() * info["log_prob"]).float().reshape(-1)
        target_net = self.critic if self._crossq_no_target else self.target_critic
        nq, nq_info = target_net(critic_next, next_actions, training=False)
        nq = nq.float().reshape(nq.shape[0], -1)
        log_probs = nq_info["log_prob"].float().reshape(nq.shape[0], nq.shape[1], -1)
        support = cast(torch.Tensor, target_net.predictor.support).float()
        gamma = self._diagnostic_gamma()
        row: dict[str, float] = {}
        for name, lp in (
            ("target_min", select_min_q_log_probs(nq, log_probs)),
            ("target_mean", torch.logsumexp(log_probs, dim=0) - math.log(log_probs.shape[0])),
        ):
            probs = compute_categorical_td_target(
                support=support, target_log_probs=lp, reward=rewards, dones=dones,
                truncated=truncated, actor_entropy=entropy, gamma=gamma,
            )
            row[name] = float((probs * support).sum(-1).mean())
        q_min, q_mean = q.min(0).values, q.mean(0)
        q2 = q[1] if q.shape[0] > 1 else q[0]  # Single-member critic fallback (q2 = q1, gap 0)
        row.update(
            q1=float(q[0].mean()), q2=float(q2.mean()), q_min=float(q_min.mean()), q_mean=float(q_mean.mean()),
            q_gap=float((q[0] - q2).abs().mean()), target_q_min=float(nq.min(0).values.mean()),
            target_q_mean=float(nq.mean(0).mean()), r_mean=float(rewards.mean()),
            r_over_1mg=float(rewards.mean()) / max(1.0 - gamma, 1e-6),
            support_hi_frac=float((q_mean >= 0.95 * float(support[-1])).float().mean()),
        )
        return row

    def _q_audit(self, batch: dict[str, torch.Tensor], count: int) -> None:
        import json

        devices = [self.device] if torch.device(self.device).type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            row = self._q_audit_row(batch)
        row = {
            "critic_updates": count, "gamma": self._diagnostic_gamma(), "n_step": int(self.n_step),
            "reduction": self.critic_target_reduction, **{k: round(v, 5) for k, v in row.items()},
        }
        print("SONIC-Q-AUDIT " + json.dumps(row), flush=True)

    @torch.no_grad()
    def _value_audit(self, batch: dict[str, torch.Tensor], count: int) -> None:
        import json

        row: dict[str, Any] = {"critic_updates": count, "gamma": float(self.gamma)}
        denominator = getattr(self, "_reward_denominator_tensor", None)
        if denominator is not None:
            row["reward_denominator"] = float(denominator)
        if self.value_heads is not None:
            rewards = batch["rewards"].to(self.device).float()
            r_long = batch["next_critic"].to(self.device).float()[:, -1]
            r_short = rewards - r_long
            q, _ = self.critic(batch["critic"].to(self.device), batch["actions"].to(self.device), training=False)
            q_min = q.float().min(0).values
            row.update(
                r_total=float(rewards.mean()), r_long=float(r_long.mean()), r_long_min=float(r_long.min()),
                r_long_max=float(r_long.max()), r_short=float(r_short.mean()),
                r_short_norm=float(r_short.mean() / self._vh_short_denominator),
                r_long_norm=float(r_long.mean() / self._vh_long_denominator),
                long_gamma=float(self._vh_long_gamma),
                q_short_norm=float(q_min[:, 0].mean()), q_long_norm=float(q_min[:, 1].mean()),
                q_short_norm_max=float(q_min[:, 0].max()), q_long_norm_max=float(q_min[:, 1].max()),
            )
        print("SONIC-VALUE-AUDIT " + json.dumps(row), flush=True)

    def _critic_objective(
        self,
        next_q_values: torch.Tensor,
        next_q_log_probs_full: torch.Tensor,
        support: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        truncated: torch.Tensor,
        actor_entropy: torch.Tensor,
        pred_log_probs: torch.Tensor,
        gamma: float,
    ) -> torch.Tensor:
        if self.q_aggregation != "mean":
            if self.critic_target_reduction == "mean":
                # Equal mixture of the twin target members' categorical distributions,
                # log(0.5 * (p1 + p2)); the projection is linear, so this target is the average of
                # the two members' projected targets and its expectation is the mean of the two Qs
                # (up to support clipping). Shared by the one-step and n-step objectives.
                mixture = torch.logsumexp(next_q_log_probs_full, dim=0) - math.log(next_q_log_probs_full.shape[0])
                target_probs = compute_categorical_td_target(
                    support=support,
                    target_log_probs=mixture,
                    reward=rewards,
                    dones=dones,
                    truncated=truncated,
                    actor_entropy=actor_entropy,
                    gamma=gamma,
                )
                return cast(torch.Tensor, -(target_probs.unsqueeze(0) * pred_log_probs).sum(dim=-1).mean())
            return super()._critic_objective(
                next_q_values, next_q_log_probs_full, support, rewards, dones, truncated,
                actor_entropy, pred_log_probs, gamma,
            )
        # holosoma FastSAC: each critic is trained on the projection of its own target critic.
        targets = torch.stack(
            [
                compute_categorical_td_target(
                    support=support,
                    target_log_probs=next_q_log_probs_full[i],
                    reward=rewards,
                    dones=dones,
                    truncated=truncated,
                    actor_entropy=actor_entropy,
                    gamma=gamma,
                )
                for i in range(next_q_log_probs_full.shape[0])
            ]
        )
        return cast(torch.Tensor, -(targets * pred_log_probs).sum(dim=-1).mean())

    def _critic_objective_with_per(
        self,
        next_q_values: torch.Tensor,
        next_q_log_probs_full: torch.Tensor,
        support: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        truncated: torch.Tensor,
        actor_entropy: torch.Tensor,
        pred_log_probs: torch.Tensor,
        gamma: float | torch.Tensor,
        is_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Distributional C51 critic loss returning both IS-weighted scalar and detached (B,) losses."""
        if self.q_aggregation == "mean":
            targets = torch.stack(
                [
                    compute_categorical_td_target(
                        support=support,
                        target_log_probs=next_q_log_probs_full[i],
                        reward=rewards,
                        dones=dones,
                        truncated=truncated,
                        actor_entropy=actor_entropy,
                        gamma=gamma,
                    )
                    for i in range(next_q_log_probs_full.shape[0])
                ]
            )
            ce = -(targets * pred_log_probs).sum(dim=-1)
        elif self.critic_target_reduction == "mean":
            mixture = torch.logsumexp(next_q_log_probs_full, dim=0) - math.log(
                next_q_log_probs_full.shape[0]
            )
            target_probs = compute_categorical_td_target(
                support=support,
                target_log_probs=mixture,
                reward=rewards,
                dones=dones,
                truncated=truncated,
                actor_entropy=actor_entropy,
                gamma=gamma,
            )
            ce = -(target_probs.unsqueeze(0) * pred_log_probs).sum(dim=-1)
        else:
            next_q_log_probs = select_min_q_log_probs(next_q_values, next_q_log_probs_full)
            target_probs = compute_categorical_td_target(
                support=support,
                target_log_probs=next_q_log_probs,
                reward=rewards,
                dones=dones,
                truncated=truncated,
                actor_entropy=actor_entropy,
                gamma=gamma,
            )
            ce = -(target_probs.unsqueeze(0) * pred_log_probs).sum(dim=-1)
        per_sample_loss = ce.mean(dim=0)
        critic_loss = (per_sample_loss * is_weights.to(per_sample_loss.dtype)).mean()
        return cast(torch.Tensor, critic_loss), per_sample_loss.detach().float()

    def _full_critic_objective_with_per(
        self,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_obs: torch.Tensor,
        dones: torch.Tensor,
        truncated: torch.Tensor,
        critic_obs: torch.Tensor,
        critic_next_obs: torch.Tensor,
        is_weights: torch.Tensor,
        bootstrap_discount: torch.Tensor | None = None,
        mid_obs: torch.Tensor | None = None,
        mid_weight: torch.Tensor | None = None,
        vec_rewards: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compiled opt-in critic objective exposing detached (B,) C51 cross-entropy losses."""
        if self.value_heads is not None:
            raise ValueError("c51_per does not support value_heads")
        if vec_rewards is not None:
            assert bootstrap_discount is not None and mid_obs is not None and mid_weight is not None
            return self._vector_c51_n_step_critic_objective_with_per(
                actions,
                vec_rewards,
                next_obs,
                dones,
                truncated,
                critic_obs,
                critic_next_obs,
                is_weights,
                bootstrap_discount,
                mid_obs,
                mid_weight,
            )
        if bootstrap_discount is not None:
            assert mid_obs is not None and mid_weight is not None
            batch_size = next_obs.shape[0]
            mids = mid_weight.shape[1]
            if getattr(self.critic, "is_batch_independent", False):
                with torch.no_grad():
                    with self._autocast():
                        if mids > 0:
                            actor_in = torch.cat(
                                [next_obs, mid_obs.reshape(batch_size * mids, next_obs.shape[1])],
                                dim=0,
                            )
                            sampled, actor_info = self.actor(actor_in, training=False)
                            temperature = self.temperature().detach().reshape(())
                            log_prob = actor_info["log_prob"].reshape(-1)
                            actor_entropy = temperature * log_prob[:batch_size]
                            mid_entropy = (temperature * log_prob[batch_size:].float()).view(
                                batch_size, mids
                            )
                            next_actions = sampled[:batch_size]
                        else:
                            next_actions, actor_info = self.actor(next_obs, training=False)
                            actor_entropy = self.temperature().detach() * actor_info["log_prob"]
                            mid_entropy = None
                        next_q_values, next_q_info = self.target_critic(
                            critic_next_obs, next_actions, training=False
                        )
                        next_q_log_probs_full = next_q_info["log_prob"]
                        support = cast(torch.Tensor, self.target_critic.predictor.support)
                    soft_rewards = (
                        rewards.float() - (mid_weight.float() * mid_entropy).sum(dim=1)
                        if mid_entropy is not None
                        else rewards
                    )
                with self._autocast():
                    _, pred_info = self.critic(critic_obs, actions, training=True)
                    pred_log_probs = pred_info["log_prob"]
                    gamma_arg = (
                        self.gamma
                        if (mids == 0 and self.gamma_ramp is None)
                        else bootstrap_discount.view(-1, 1)
                    )
                    critic_loss, sample_losses = self._critic_objective_with_per(
                        next_q_values,
                        next_q_log_probs_full,
                        support,
                        soft_rewards,
                        dones,
                        truncated,
                        actor_entropy,
                        pred_log_probs,
                        gamma_arg,
                        is_weights,
                    )
            else:
                obs_all = torch.cat([critic_obs, critic_next_obs], dim=0)
                with torch.no_grad():
                    with self._autocast():
                        if mids > 0:
                            actor_in = torch.cat(
                                [next_obs, mid_obs.reshape(batch_size * mids, next_obs.shape[1])],
                                dim=0,
                            )
                            sampled, actor_info = self.actor(actor_in, training=False)
                            temperature = self.temperature().detach().reshape(())
                            log_prob = actor_info["log_prob"].reshape(-1)
                            actor_entropy = temperature * log_prob[:batch_size]
                            mid_entropy = (temperature * log_prob[batch_size:].float()).view(
                                batch_size, mids
                            )
                            next_actions = sampled[:batch_size]
                        else:
                            next_actions, actor_info = self.actor(next_obs, training=False)
                            actor_entropy = self.temperature().detach() * actor_info["log_prob"]
                            mid_entropy = None
                        act_all = torch.cat([actions, next_actions], dim=0)
                        if not self._crossq_no_target:
                            qs_all, q_info_all = self.target_critic(obs_all, act_all, training=True)
                            next_q_values = qs_all.chunk(2, dim=1)[1]
                            next_q_log_probs_full = q_info_all["log_prob"].chunk(2, dim=1)[1]
                            support = cast(torch.Tensor, self.target_critic.predictor.support)
                    soft_rewards = (
                        rewards.float() - (mid_weight.float() * mid_entropy).sum(dim=1)
                        if mid_entropy is not None
                        else rewards
                    )
                with self._autocast():
                    pred_qs_all, pred_info_all = self.critic(obs_all, act_all, training=True)
                    pred_log_probs = pred_info_all["log_prob"].chunk(2, dim=1)[0]
                    if self._crossq_no_target:
                        next_q_values = pred_qs_all.chunk(2, dim=1)[1].detach()
                        next_q_log_probs_full = pred_info_all["log_prob"].chunk(2, dim=1)[1].detach()
                        support = cast(torch.Tensor, self.critic.predictor.support)
                    gamma_arg = (
                        self.gamma
                        if (mids == 0 and self.gamma_ramp is None)
                        else bootstrap_discount.view(-1, 1)
                    )
                    critic_loss, sample_losses = self._critic_objective_with_per(
                        next_q_values,
                        next_q_log_probs_full,
                        support,
                        soft_rewards,
                        dones,
                        truncated,
                        actor_entropy,
                        pred_log_probs,
                        gamma_arg,
                        is_weights,
                    )
        else:
            gamma = self.gamma**self.n_step
            if getattr(self.critic, "is_batch_independent", False):
                with torch.no_grad():
                    with self._autocast():
                        next_actions, actor_info = self.actor(next_obs, training=False)
                        actor_entropy = self.temperature().detach() * actor_info["log_prob"]
                        next_q_values, next_q_info = self.target_critic(
                            critic_next_obs, next_actions, training=False
                        )
                        next_q_log_probs_full = next_q_info["log_prob"]
                        support = cast(torch.Tensor, self.target_critic.predictor.support)
                with self._autocast():
                    _, pred_info = self.critic(critic_obs, actions, training=True)
                    pred_log_probs = pred_info["log_prob"]
                    critic_loss, sample_losses = self._critic_objective_with_per(
                        next_q_values,
                        next_q_log_probs_full,
                        support,
                        rewards,
                        dones,
                        truncated,
                        actor_entropy,
                        pred_log_probs,
                        gamma,
                        is_weights,
                    )
            else:
                obs_all = torch.cat([critic_obs, critic_next_obs], dim=0)
                with torch.no_grad():
                    with self._autocast():
                        next_actions, actor_info = self.actor(next_obs, training=False)
                        actor_entropy = self.temperature().detach() * actor_info["log_prob"]
                        act_all = torch.cat([actions, next_actions], dim=0)
                        if not self._crossq_no_target:
                            qs_all, q_info_all = self.target_critic(obs_all, act_all, training=True)
                            next_q_values = qs_all.chunk(2, dim=1)[1]
                            next_q_log_probs_full = q_info_all["log_prob"].chunk(2, dim=1)[1]
                            support = cast(torch.Tensor, self.target_critic.predictor.support)
                with self._autocast():
                    pred_qs_all, pred_info_all = self.critic(obs_all, act_all, training=True)
                    pred_log_probs = pred_info_all["log_prob"].chunk(2, dim=1)[0]
                    if self._crossq_no_target:
                        next_q_values = pred_qs_all.chunk(2, dim=1)[1].detach()
                        next_q_log_probs_full = pred_info_all["log_prob"].chunk(2, dim=1)[1].detach()
                        support = cast(torch.Tensor, self.critic.predictor.support)
                    critic_loss, sample_losses = self._critic_objective_with_per(
                        next_q_values,
                        next_q_log_probs_full,
                        support,
                        rewards,
                        dones,
                        truncated,
                        actor_entropy,
                        pred_log_probs,
                        gamma,
                        is_weights,
                    )
        reward_scale_std = (
            torch.sqrt(self.reward_normalizer.rms.var)
            if self.reward_normalizer is not None
            else torch.ones((), device=self.device)
        )
        return critic_loss, reward_scale_std, sample_losses

    def preallocate_c51_per_buffers(self, batch_size: int, updates_per_step: int = 1) -> None:
        if not self._c51_per_enabled:
            return
        b = int(batch_size)
        u = int(updates_per_step)
        if (
            self._last_critic_sample_losses is None
            or self._last_critic_sample_losses.shape != (b,)
            or self._last_critic_sample_losses.device != self.device
        ):
            self._last_critic_sample_losses = torch.zeros(
                (b,), dtype=torch.float32, device=self.device
            )
        if u > 1:
            if (
                self._last_cycle_critic_sample_losses is None
                or self._last_cycle_critic_sample_losses.shape != (u, b)
                or self._last_cycle_critic_sample_losses.device != self.device
            ):
                self._last_cycle_critic_sample_losses = torch.zeros(
                    (u, b), dtype=torch.float32, device=self.device
                )
        else:
            self._last_cycle_critic_sample_losses = None
        self._c51_per_cycle_slot = 0
        ones = self._c51_per_ones_cache.get(b)
        if ones is None or ones.device != self.device:
            self._c51_per_ones_cache[b] = torch.ones((b,), dtype=torch.float32, device=self.device)

    def _c51_per_is_weights_for_batch(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        w = batch.get("c51_per_is_weights")
        if w is not None:
            return w.to(device=self.device, dtype=torch.float32)
        b = int(batch["actions"].shape[0])
        ones = self._c51_per_ones_cache.get(b)
        if ones is None or ones.device != self.device:
            ones = torch.ones((b,), dtype=torch.float32, device=self.device)
            self._c51_per_ones_cache[b] = ones
        return ones

    def _record_critic_sample_losses(self, sample_losses: torch.Tensor) -> None:
        buf = self._last_critic_sample_losses
        if buf is None or buf.shape != sample_losses.shape or buf.device != sample_losses.device:
            buf = torch.empty(sample_losses.shape, dtype=torch.float32, device=sample_losses.device)
            self._last_critic_sample_losses = buf
        buf.copy_(sample_losses)
        cycle_buf = self._last_cycle_critic_sample_losses
        if cycle_buf is not None:
            slot = self._c51_per_cycle_slot
            cycle_buf[slot].copy_(sample_losses)
            self._c51_per_cycle_slot = (slot + 1) % int(cycle_buf.shape[0])

    def last_critic_cycle_sample_losses(self) -> torch.Tensor | None:
        if self._last_cycle_critic_sample_losses is not None:
            return self._last_cycle_critic_sample_losses.reshape(-1)
        return self._last_critic_sample_losses

    def _actor_objective(
        self,
        log_probs: torch.Tensor,
        q_values: torch.Tensor,
        actions: torch.Tensor,
        expert_actions: torch.Tensor,
        temp_value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.value_heads is not None:
            # MHC: per-head min over the two members, recombined in real units / actor_denominator.
            q_short = torch.min(q_values[0, ..., 0], q_values[1, ..., 0])
            q_long = torch.min(q_values[0, ..., 1], q_values[1, ..., 1])
            min_q = (
                self._vh_short_denominator * q_short + self._vh_long_denominator * q_long
            ) / self._vh_actor_denominator
            actor_loss = (temp_value.detach() * log_probs - min_q).mean()
            if self.actor_bc_alpha > 0:
                bc_loss = torch.mean((actions - expert_actions) ** 2)
                actor_loss = actor_loss + self.actor_bc_alpha * min_q.abs().mean().detach() * bc_loss
            return actor_loss, -log_probs.detach().mean()
        if self.q_aggregation != "mean" and q_values.shape[0] > 1:
            # UniLab clipped double-Q min; for a single-member critic (critic_num_qs=1), min == mean below.
            return super()._actor_objective(log_probs, q_values, actions, expert_actions, temp_value)
        mean_q = q_values.mean(dim=0)
        actor_loss = (temp_value.detach() * log_probs - mean_q).mean()
        if self.actor_bc_alpha > 0:
            bc_loss = torch.mean((actions - expert_actions) ** 2)
            actor_loss = actor_loss + self.actor_bc_alpha * mean_q.abs().mean().detach() * bc_loss
        entropy = -log_probs.detach().mean()
        return actor_loss, entropy

    def __init__(
        self,
        *args: Any,
        actor_ema_half_lives: Sequence[float] = (),
        compile_options: Mapping[str, Any] | None = None,
        compile_actor_inference: bool = False,
        compile_native_batch_norm: bool = False,
        compile_in_graph_batch_norm: bool = False,
        single_path_actor_next_obs: bool = False,
        use_learner_cuda_graph: bool = False,
        compile_actor_inference_cudagraph: bool = False,
        actor_update_every: int = 1,
        critic_config: Mapping[str, Any] | None = None,
        c51_per: Mapping[str, Any] | None = None,
        crossq_joint_bn: bool = False,
        crossq_use_target_net: bool = False,
        actor_lr_decay_steps: int | None = None,
        actor_lr_warmup_steps: int | None = None,
        temperature_lr: float | None = None,
        temperature_lr_end: float | None = None,
        **kwargs: Any,
    ) -> None:
        from .c51_per import parse_c51_per_config

        # Read by the overridden _compile_training_methods during super().__init__.
        self.c51_per_config = parse_c51_per_config(c51_per)
        self._c51_per_enabled = bool(self.c51_per_config.enabled)
        self._compiled_critic_objective_per: Any = None
        self._last_critic_sample_losses: torch.Tensor | None = None
        self._last_cycle_critic_sample_losses: torch.Tensor | None = None
        self._c51_per_cycle_slot: int = 0
        self._c51_per_ones_cache: dict[int, torch.Tensor] = {}
        self.compile_options = dict(compile_options or {})
        self.compile_actor_inference = bool(compile_actor_inference)
        self.compile_native_batch_norm = bool(compile_native_batch_norm)
        self.compile_in_graph_batch_norm = bool(compile_in_graph_batch_norm)
        self.single_path_actor_next_obs = bool(single_path_actor_next_obs)
        self.use_learner_cuda_graph = bool(use_learner_cuda_graph)
        self.compile_actor_inference_cudagraph = bool(compile_actor_inference_cudagraph)
        self.crossq_joint_bn = bool(crossq_joint_bn)
        self.crossq_use_target_net = bool(crossq_use_target_net)
        if type(actor_update_every) is not int or actor_update_every < 1:
            raise ValueError(f"actor_update_every must be a positive int, got {actor_update_every!r}")
        self.actor_update_every = actor_update_every
        if self.compile_native_batch_norm and self.compile_in_graph_batch_norm:
            raise ValueError(
                "compile_native_batch_norm and compile_in_graph_batch_norm are mutually exclusive"
            )
        if self.use_learner_cuda_graph and self.compile_native_batch_norm:
            raise ValueError(
                "use_learner_cuda_graph requires in-graph BatchNorm; disable compile_native_batch_norm"
            )
        self._compiled_actor_objective: Any = None
        self._last_actor_aux_losses: dict[str, torch.Tensor] = {}
        self._obs_norm_batch_counts: dict[int, torch.Tensor] = {}
        self._critic_obs_norm_batch_counts: dict[int, torch.Tensor] = {}
        self.critic_config: dict[str, Any] | None = None
        self.critic_obs_normalizer: EmpiricalNormalization | None = None
        self._target_entropy_tensor: torch.Tensor | None = None
        self._temporal_smoothness_weight_tensor: torch.Tensor | None = None
        self._update_cycle_replay_submitted = False
        self._full_cycle_graph: torch.cuda.CUDAGraph | None = None
        self._critic_only_cycle_graph: torch.cuda.CUDAGraph | None = None
        self._full_cycle_lr_specs: list[tuple[Any, Any, torch.Tensor, int]] = []
        self._critic_only_lr_specs: list[tuple[Any, Any, torch.Tensor, int]] = []
        self._full_cycle_metric_buf: torch.Tensor | None = None
        self._critic_only_metric_buf: torch.Tensor | None = None
        self._dual_cycle_full_replays = 0
        self._dual_cycle_critic_only_replays = 0
        self.gamma_ramp: tuple[int, int, float] | None = None
        self._discount_powers: torch.Tensor | None = None
        self.c51_audit_iteration: int | None = None
        self._ramp_iteration = 0
        self.td_lambda: dict[str, Any] | None = None
        self._td_lambda_weights: tuple[float, ...] | None = None
        self._td_lambda_active_horizons: tuple[int, ...] = ()
        self._td_lambda_weights_tensor: torch.Tensor | None = None
        self.vector_c51: Any = None
        self._vec_c51_entropy_weights: torch.Tensor | None = None
        self._vec_c51_per_channel_weights: torch.Tensor | None = None
        self._vec_c51_arm_mask: torch.Tensor | None = None
        self._vec_c51_lower_mask: torch.Tensor | None = None
        self._vec_c51_foot_arm_weight: torch.Tensor | None = None
        self._vec_c51_root_arm_weight: torch.Tensor | None = None
        super().__init__(*args, **kwargs)
        if critic_config is not None:
            apply_critic_config(self, critic_config)
        if self.crossq_joint_bn and getattr(self.critic, "is_batch_independent", False):
            raise ValueError(
                "crossq_joint_bn requires a BatchNorm critic (incompatible with batch-independent critic)"
            )
        if self.actor_update_every > 1 and self._dp_whole_cycle_cuda_graph:
            raise ValueError(
                "actor_update_every > 1 is not supported with dp_whole_cycle_cuda_graph"
            )
        bound = inspect.signature(FlashSACLearner.__init__).bind_partial(None, *args, **kwargs)
        bound.apply_defaults()
        ba = bound.arguments
        self._lr_init = float(ba["learning_rate_init"])
        self._lr_end = float(ba["learning_rate_end"])
        self._lr_warmup_steps = max(int(ba["learning_rate_warmup_steps"]), 0)
        self._lr_decay_steps = int(ba["learning_rate_decay_steps"])
        self._actor_lr_schedule_fn = self._lr_schedule_fn
        self._actor_lr_decay_steps: int | None = None
        self._actor_lr_warmup_steps: int | None = None
        self._actor_lr_explicit = False
        if actor_lr_decay_steps is not None or actor_lr_warmup_steps is not None:
            self.configure_actor_lr_schedule(
                decay_steps=actor_lr_decay_steps,
                warmup_steps=actor_lr_warmup_steps,
            )
        elif self.actor_update_every > 1:
            actor_warmup = self._lr_warmup_steps // self.actor_update_every
            actor_decay = max(actor_warmup + 1, self._lr_decay_steps // self.actor_update_every)
            actor_scheduler_fn = build_lr_lambda(
                init_lr=self._lr_init,
                peak_lr=float(self._lr_peak),
                end_lr=self._lr_end,
                warmup_steps=actor_warmup,
                decay_steps=actor_decay,
            )
            self._actor_lr_schedule_fn = actor_scheduler_fn
            self._actor_lr_decay_steps = actor_decay
            self._actor_lr_warmup_steps = actor_warmup
            self.actor_scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.actor_optimizer, actor_scheduler_fn
            )
            self.temperature_scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.temperature_optimizer, actor_scheduler_fn
            )
        self._temp_lr_schedule_fn = self._actor_lr_schedule_fn
        self._temp_lr_peak = float(self._lr_peak)
        self._temp_lr_init = float(self._lr_init)
        self._temp_lr_end = float(self._lr_end)
        self._temp_lr_warmup_steps: int = (
            int(self._actor_lr_warmup_steps)
            if self._actor_lr_warmup_steps is not None
            else int(self._lr_warmup_steps)
        )
        self._temp_lr_decay_steps: int = (
            int(self._actor_lr_decay_steps)
            if self._actor_lr_decay_steps is not None
            else int(self._lr_decay_steps)
        )
        self._temp_lr_explicit = False
        if temperature_lr is not None or temperature_lr_end is not None:
            self.configure_temperature_lr_schedule(
                temperature_lr=temperature_lr,
                temperature_lr_end=temperature_lr_end,
            )
        requested = kwargs.get("use_whole_cycle_cuda_graph")
        graph_requested = self._nvidia_cuda if requested is None else bool(requested)
        whole_cycle = graph_requested or self._dp_whole_cycle_cuda_graph
        if self.compile_native_batch_norm and whole_cycle:
            raise ValueError(
                "compile_native_batch_norm introduces explicit actor graph breaks; "
                "set use_whole_cycle_cuda_graph=false and dp_whole_cycle_cuda_graph=false"
            )
        self.actor_ema = ActorEMA(self.actor, actor_ema_half_lives)
        if self.actor_ema.half_lives and whole_cycle:
            raise ValueError(
                "Actor EMA requires eager update cycles; disable whole-cycle CUDA graph capture"
            )
        if self.use_learner_cuda_graph and self.use_compile and self._nvidia_cuda:
            if self.scaler is not None:
                raise ValueError(
                    "use_learner_cuda_graph requires bf16 or fp32 (fp16 GradScaler is unsupported)"
                )
            self._compile_full_update_cycle = True

        self._fast_param_ops_info: dict[str, Any] | None = None
        self._fast_learner_ops_info: dict[str, Any] | None = None
        self._freeze_critic_in_actor = False
        self._critic_half_predictor = False
        self._fused_vector_c51 = False
        from .fast_param_ops import fast_param_ops_enabled, install_fast_param_ops

        if fast_param_ops_enabled():
            install_fast_param_ops(self)
        from .fast_learner_ops import any_fast_learner_opt_enabled, install_fast_learner_ops

        if any_fast_learner_opt_enabled():
            install_fast_learner_ops(self)

    @torch.no_grad()
    def _update_obs_normalizer(self, obs: torch.Tensor) -> None:
        if isinstance(self.obs_normalizer, nn.Identity):
            return
        normalizer = cast(EmpiricalNormalization, self.obs_normalizer)
        if not self.use_learner_cuda_graph:
            normalizer.update(obs)
            return
        # CUDA-Graph-safe Welford update: avoid Python-int -> CUDA H2D copy inside
        # EmpiricalNormalization.update_from_moments(batch_size) by caching a persistent
        # device scalar per batch_size (populated during graph warmup before capture).
        batch_size = int(obs.shape[0])
        count_t = self._obs_norm_batch_counts.get(batch_size)
        if count_t is None or count_t.device != normalizer.count.device:
            count_t = torch.tensor(
                batch_size, dtype=normalizer.count.dtype, device=normalizer.count.device
            )
            self._obs_norm_batch_counts[batch_size] = count_t
        batch_mean = torch.mean(obs, dim=0, keepdim=True)
        batch_var = torch.var(obs, dim=0, keepdim=True, unbiased=False)
        normalizer.update_from_moments(batch_mean, batch_var, count_t)

    @torch.no_grad()
    def _update_critic_obs_normalizer(self, critic_obs: torch.Tensor) -> None:
        if self.critic_obs_normalizer is None:
            return
        normalizer = self.critic_obs_normalizer
        if not self.use_learner_cuda_graph and not getattr(self, "_compile_full_update_cycle", False):
            normalizer.update(critic_obs)
            return
        # CUDA-Graph-safe Welford update: persistent device scalar count avoids H2D copy inside capture.
        batch_size = int(critic_obs.shape[0])
        count_t = self._critic_obs_norm_batch_counts.get(batch_size)
        if count_t is None or count_t.device != normalizer.count.device:
            count_t = torch.tensor(
                batch_size, dtype=normalizer.count.dtype, device=normalizer.count.device
            )
            self._critic_obs_norm_batch_counts[batch_size] = count_t
        batch_mean = torch.mean(critic_obs, dim=0, keepdim=True)
        batch_var = torch.var(critic_obs, dim=0, keepdim=True, unbiased=False)
        normalizer.update_from_moments(batch_mean, batch_var, count_t)

    def _maybe_normalize_critic_obs(
        self, critic_obs: torch.Tensor, *, update: bool
    ) -> torch.Tensor:
        if self.critic_obs_normalizer is None:
            return critic_obs
        if update:
            self._update_critic_obs_normalizer(critic_obs)
        return cast(torch.Tensor, self.critic_obs_normalizer(critic_obs, update=False))

    def configure_actor_lr_schedule(
        self,
        *,
        decay_steps: int | None = None,
        warmup_steps: int | None = None,
    ) -> None:
        """Install opt-in independent Actor/Temperature LR warmup & cosine decay schedule."""
        if decay_steps is None and warmup_steps is None:
            return
        if decay_steps is not None:
            if isinstance(decay_steps, bool) or not isinstance(decay_steps, int) or decay_steps < 1:
                raise ValueError(
                    f"actor_lr_decay_steps must be an int >= 1, got {decay_steps!r}"
                )
        if warmup_steps is not None:
            if (
                isinstance(warmup_steps, bool)
                or not isinstance(warmup_steps, int)
                or warmup_steps < 0
            ):
                raise ValueError(
                    f"actor_lr_warmup_steps must be an int >= 0, got {warmup_steps!r}"
                )
        eff_warmup = int(warmup_steps) if warmup_steps is not None else int(self._lr_warmup_steps)
        eff_decay = int(decay_steps) if decay_steps is not None else int(self._lr_decay_steps)
        if eff_decay <= eff_warmup:
            raise ValueError(
                f"actor_lr_decay_steps ({eff_decay}) must be > actor_lr_warmup_steps ({eff_warmup})"
            )
        actor_scheduler_fn = build_lr_lambda(
            init_lr=float(self._lr_init),
            peak_lr=float(self._lr_peak),
            end_lr=float(self._lr_end),
            warmup_steps=eff_warmup,
            decay_steps=eff_decay,
        )
        self._actor_lr_schedule_fn = actor_scheduler_fn
        self._actor_lr_decay_steps = eff_decay
        self._actor_lr_warmup_steps = eff_warmup
        self._actor_lr_explicit = True
        temp_explicit = bool(getattr(self, "_temp_lr_explicit", False))
        opts = (self.actor_optimizer,) if temp_explicit else (self.actor_optimizer, self.temperature_optimizer)
        for opt in opts:
            for group in opt.param_groups:
                group["initial_lr"] = float(self._lr_peak)
                group["lr"] = float(self._lr_peak)
        self.actor_scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.actor_optimizer, actor_scheduler_fn
        )
        if temp_explicit:
            self.configure_temperature_lr_schedule(
                temperature_lr=self._temp_lr_peak,
                temperature_lr_end=self._temp_lr_end,
            )
        else:
            self.temperature_scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.temperature_optimizer, actor_scheduler_fn
            )

    def configure_temperature_lr_schedule(
        self,
        *,
        temperature_lr: float | None = None,
        temperature_lr_end: float | None = None,
    ) -> None:
        """Install opt-in independent Temperature (log_alpha) peak/end cosine LR schedule.

        When both arguments are ``None`` this is a complete no-op (bitwise identical to default).
        Preserves a single param group on ``self.temperature_optimizer`` and tracks the same
        warmup/decay update clock as ``self.actor_scheduler`` without perturbing Actor/Critic LRs.
        """
        if temperature_lr is None and temperature_lr_end is None:
            return
        if temperature_lr is not None:
            if (
                isinstance(temperature_lr, bool)
                or not isinstance(temperature_lr, (int, float))
                or not math.isfinite(float(temperature_lr))
                or float(temperature_lr) <= 0.0
            ):
                raise ValueError(
                    f"temperature_lr must be a positive finite float, got {temperature_lr!r}"
                )
        if temperature_lr_end is not None:
            if (
                isinstance(temperature_lr_end, bool)
                or not isinstance(temperature_lr_end, (int, float))
                or not math.isfinite(float(temperature_lr_end))
                or float(temperature_lr_end) <= 0.0
            ):
                raise ValueError(
                    f"temperature_lr_end must be a positive finite float, got {temperature_lr_end!r}"
                )
        if self.temperature_optimizer.state:
            raise ValueError("temperature_lr must be configured before the first temperature update")

        base_peak = float(self._lr_peak)
        eff_peak = float(temperature_lr) if temperature_lr is not None else base_peak
        if temperature_lr_end is not None:
            eff_end = float(temperature_lr_end)
        else:
            eff_end = eff_peak * (float(self._lr_end) / base_peak)
        eff_init = eff_peak * (float(self._lr_init) / base_peak)
        eff_warmup = (
            int(self._actor_lr_warmup_steps)
            if self._actor_lr_warmup_steps is not None
            else int(self._lr_warmup_steps)
        )
        eff_decay = (
            int(self._actor_lr_decay_steps)
            if self._actor_lr_decay_steps is not None
            else int(self._lr_decay_steps)
        )
        temp_scheduler_fn = build_lr_lambda(
            init_lr=eff_init,
            peak_lr=eff_peak,
            end_lr=eff_end,
            warmup_steps=eff_warmup,
            decay_steps=eff_decay,
        )
        self._temp_lr_peak = eff_peak
        self._temp_lr_init = eff_init
        self._temp_lr_end = eff_end
        self._temp_lr_warmup_steps = eff_warmup
        self._temp_lr_decay_steps = eff_decay
        self._temp_lr_schedule_fn = temp_scheduler_fn
        self._temp_lr_explicit = True
        for group in self.temperature_optimizer.param_groups:
            group["initial_lr"] = eff_peak
            group["lr"] = eff_peak
        self.temperature_scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.temperature_optimizer, temp_scheduler_fn
        )

    @property
    def _crossq_no_target(self) -> bool:
        """True when opt-in CrossQ-C51 runs live joint-BN critic without slow target network."""
        return bool(self.crossq_joint_bn and not self.crossq_use_target_net)

    def soft_update_target(self) -> None:
        if self._crossq_no_target:
            return
        super().soft_update_target()

    @property
    def critic_batch_norm_module_count(self) -> int:
        """Count BatchNorm modules in ``self.critic`` (0 for ZeroBN ResRMS Critic)."""
        return count_critic_batch_norm_modules(self.critic)

    def configure_target_entropy_anneal(self, spec: Mapping[str, Any]) -> None:
        """Install opt-in linear target-entropy annealing backed by a 0-D device tensor.

        Accepts either per-DoF ``final_sigma`` (preferred, robot-agnostic:
        ``final = action_dim * 0.5 * ln(2 * pi * e * final_sigma^2)``) or explicit total
        entropy ``final`` (emits a warning on non-29-DoF robots).
        Using a persistent 0-D tensor (``self._target_entropy_tensor``) updated in place
        guarantees ``whole_cycle_cuda_graph`` reads the live per-step target entropy
        with zero recompilations and zero graph breaks.
        """
        keys = set(spec)
        if keys not in ({"start", "end", "final"}, {"start", "end", "final_sigma"}):
            raise ValueError(
                "temp_target_entropy_anneal needs start < end and exactly one of final or final_sigma"
            )
        start, end = spec["start"], spec["end"]
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, int)
            or not isinstance(end, int)
            or not 0 <= start < end
        ):
            raise ValueError("temp_target_entropy_anneal needs integer start < end with start >= 0")
        if getattr(self, "explicit_target_entropy", None) is not None:
            raise ValueError(
                "temp_target_entropy_anneal starts from the protocol target and cannot be combined with explicit temp_target_entropy"
            )
        action_dim = int(self.action_dim)
        if "final_sigma" in spec:
            final_sigma = (
                float(spec["final_sigma"])
                if not isinstance(spec["final_sigma"], bool)
                else float("nan")
            )
            final = target_entropy_from_sigma(action_dim, spec["final_sigma"])
            self.target_entropy_anneal = {
                "start": start,
                "end": end,
                "final": final,
                "final_sigma": final_sigma,
            }
        else:
            raw_final = spec["final"]
            if isinstance(raw_final, bool) or not isinstance(raw_final, (int, float)):
                raise ValueError(
                    "temp_target_entropy_anneal starts from the protocol target and needs a finite final"
                )
            final = float(raw_final)
            if not math.isfinite(final):
                raise ValueError(
                    "temp_target_entropy_anneal starts from the protocol target and needs a finite final"
                )
            if action_dim != 29:
                msg = (
                    f"temp_target_entropy_anneal uses explicit total final={final:.6g} on "
                    f"action_dim={action_dim} (non-29-DoF robot); prefer per-DoF 'final_sigma' "
                    "to avoid leaking G1's 29-DoF target entropy onto other robots."
                )
                warnings.warn(msg, UserWarning, stacklevel=2)
                _LOGGER.warning(msg)
            self.target_entropy_anneal = {"start": start, "end": end, "final": final}
        self._target_entropy_tensor = torch.tensor(
            float(self.target_entropy), device=self.device, dtype=torch.float32
        )

    def configure_temporal_smoothness_ramp(self, spec: Mapping[str, Any]) -> None:
        """Install opt-in linear actor temporal_smoothness_weight ramp backed by a 0-D device tensor.

        Updates in place via ``.fill_()`` on the training-iteration clock
        (``step = actor_updates * actor_update_every``), keeping CUDA Graph capture and
        torch.compile at zero recompiles and zero per-step overhead.
        """
        keys = set(spec)
        if not ({"start", "end", "final"} <= keys <= {"start", "end", "initial", "final"}):
            raise ValueError(
                "temporal_smoothness_ramp needs start < end, final, and optional initial"
            )
        start, end = spec["start"], spec["end"]
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, int)
            or not isinstance(end, int)
            or not 0 <= start < end
        ):
            raise ValueError(
                "temporal_smoothness_ramp needs integer start < end with start >= 0"
            )
        raw_final = spec["final"]
        if (
            isinstance(raw_final, bool)
            or not isinstance(raw_final, (int, float))
            or not math.isfinite(float(raw_final))
            or float(raw_final) < 0.0
        ):
            raise ValueError(
                f"temporal_smoothness_ramp final must be a finite float >= 0, got {raw_final!r}"
            )
        final = float(raw_final)
        setter = getattr(self.actor, "set_temporal_smoothness_weight_tensor", None)
        if not callable(setter) or not hasattr(self.actor, "temporal_smoothness_weight"):
            raise ValueError(
                "temporal_smoothness_ramp requires an actor supporting "
                "set_temporal_smoothness_weight_tensor()"
            )
        actor_init = float(self.actor.temporal_smoothness_weight)
        if "initial" in spec:
            raw_initial = spec["initial"]
            if (
                isinstance(raw_initial, bool)
                or not isinstance(raw_initial, (int, float))
                or not math.isfinite(float(raw_initial))
                or float(raw_initial) < 0.0
            ):
                raise ValueError(
                    f"temporal_smoothness_ramp initial must be a finite float >= 0, got {raw_initial!r}"
                )
            initial = float(raw_initial)
            if not math.isclose(initial, actor_init, rel_tol=1e-6, abs_tol=1e-9):
                raise ValueError(
                    f"temporal_smoothness_ramp initial={initial} does not match actor "
                    f"temporal_smoothness_weight={actor_init}"
                )
        else:
            initial = actor_init
        self.temporal_smoothness_ramp = {
            "start": start,
            "end": end,
            "initial": initial,
            "final": final,
        }
        self._temporal_smoothness_weight_tensor = torch.tensor(
            initial, device=self.device, dtype=torch.float32
        )
        setter(self._temporal_smoothness_weight_tensor)

    def configure_gamma_ramp(self, spec: Mapping[str, Any]) -> None:
        if set(spec) != {"start_iteration", "end_iteration", "final_gamma"}:
            raise ValueError("gamma_ramp needs start_iteration, end_iteration and final_gamma")
        start, end = spec["start_iteration"], spec["end_iteration"]
        final = float(spec["final_gamma"])
        if type(start) is not int or type(end) is not int or not 0 <= start < end:
            raise ValueError("gamma_ramp needs integer iterations with 0 <= start < end")
        if not 0 < self.gamma <= final < 1:
            raise ValueError("gamma_ramp needs 0 < initial gamma <= final_gamma < 1")
        if self.n_step < 2 or self.gamma_schedule is not None or self.value_heads is not None:
            raise ValueError("gamma_ramp requires single-head n-step targets without another schedule")
        if not hasattr(self, "_reward_denominator_tensor"):
            raise ValueError("gamma_ramp requires a fixed reward denominator")
        self.gamma_ramp = (start, end, final)
        self._discount_powers = torch.empty(self.n_step + 1, device=self.device, dtype=torch.float32)
        # Stable scalar views, including gamma ** n_step and the shorter discounts
        # needed when a terminal or the replay frontier cuts an n-step window.
        self._discount_scalars = self._discount_powers.unbind()
        self._current_ramp_gamma: float | None = None
        self.update_gamma_for_iteration(0)

    def update_gamma_for_iteration(self, iteration: int) -> None:
        assert self.gamma_ramp is not None
        self._ramp_iteration = iteration
        start, end, final = self.gamma_ramp
        fraction = min(1.0, max(0.0, (iteration - start) / (end - start)))
        gamma = self.gamma + (final - self.gamma) * fraction
        if gamma != self._current_ramp_gamma:
            for exponent, scalar in enumerate(self._discount_scalars):
                scalar.fill_(gamma ** exponent)
            self._current_ramp_gamma = gamma

    def configure_td_lambda(self, spec: Mapping[str, Any]) -> None:
        from .n_step import resolve_td_lambda_weights

        if self.n_step < 2 or self.gamma_schedule is not None or self.value_heads is not None:
            raise ValueError("td_lambda requires single-head n_step >= 2 without gamma_schedule")
        if self.q_aggregation == "mean":
            raise ValueError("td_lambda is not implemented with q_aggregation='mean'")
        lam, weights = resolve_td_lambda_weights(self.n_step, spec)
        active = tuple(i for i, w in enumerate(weights) if w > 0.0)
        self.td_lambda = {"lambda": lam, "weights": list(weights), "active_horizons": list(active)}
        self._td_lambda_weights = weights
        self._td_lambda_active_horizons = active
        self._td_lambda_weights_tensor = torch.tensor(weights, device=self.device, dtype=torch.float32)
        print(
            f"[TDLambda] n_step={self.n_step} lambda={lam} "
            f"weights={[round(w, 6) for w in weights]} active_horizons={list(active)}",
            flush=True,
        )

    def _diagnostic_gamma(self) -> float:
        if self.gamma_ramp is not None:
            return float(self._current_ramp_gamma)
        return float(self.gamma)

    # -- compile runtime ---------------------------------------------------

    @property
    def native_batch_norm_module_count(self) -> int:
        """Actual actor BN modules deliberately outside compiled graphs."""
        return sum(isinstance(module, NativeUnitBatchNorm) for module in self.actor.modules())

    @property
    def in_graph_batch_norm_module_count(self) -> int:
        """Actual actor BN modules converted to in-graph FP32 EMA updates."""
        return sum(isinstance(module, InGraphUnitBatchNorm) for module in self.actor.modules())

    def _compile_training_methods(self) -> None:
        compile_fn = get_torch_compile_for_device(self.device, warn=True)
        if compile_fn is None:
            return
        if self._compile_full_update_cycle:
            if (
                self.compile_options
                or self.compile_actor_inference
                or self.compile_native_batch_norm
            ):
                raise ValueError(
                    "Explicit compile options/inference require whole-cycle CUDA graphs disabled"
                )
            # The raw whole-cycle graph must not nest Inductor CUDA Graph Trees.
            compile_kwargs: dict[str, Any] = {
                "dynamic": False,
                "mode": "max-autotune-no-cudagraphs",
            }
        elif self.use_learner_cuda_graph:
            # Outer whole-cycle static CUDA Graph owns capture; disable Inductor
            # CUDAGraph Trees inside objectives while keeping explicit compile_options.
            compile_kwargs = {
                "dynamic": False,
                "options": {**self.compile_options, "triton.cudagraphs": False},
            }
        else:
            compile_kwargs = {
                "dynamic": False,
                "options": {"triton.cudagraphs": True, **self.compile_options},
            }
        if self.compile_native_batch_norm:
            install_native_batch_norm(self.actor)
        elif self.compile_in_graph_batch_norm:
            install_in_graph_batch_norm(self.actor)
        if self.compile_actor_inference or not self.compile_full_objectives:
            infer_kwargs = (
                {
                    "dynamic": False,
                    "options": {**self.compile_options, "triton.cudagraphs": True},
                }
                if self.compile_actor_inference_cudagraph
                else compile_kwargs
            )
            compiled_infer = compile_fn(self.actor.get_mean_and_std, **infer_kwargs)
            if self.compile_actor_inference_cudagraph:
                def _marked_get_mean_and_std(*a: Any, _fn=compiled_infer, **kw: Any):
                    torch.compiler.cudagraph_mark_step_begin()
                    return _fn(*a, **kw)

                _marked_get_mean_and_std._torchdynamo_orig_callable = getattr(  # type: ignore[attr-defined]
                    compiled_infer, "_torchdynamo_orig_callable", self.actor.get_mean_and_std
                )
                self.actor.get_mean_and_std = _marked_get_mean_and_std  # type: ignore[method-assign]
            else:
                self.actor.get_mean_and_std = compiled_infer  # type: ignore[method-assign]
        if self.compile_full_objectives:
            if self._c51_per_enabled:
                self._compiled_critic_objective_per = compile_fn(
                    self._full_critic_objective_with_per, **compile_kwargs
                )
            else:
                self.__dict__["_full_critic_objective"] = compile_fn(
                    self._full_critic_objective, **compile_kwargs
                )
            self._compiled_actor_objective = compile_fn(
                self._detached_actor_objective, **compile_kwargs
            )
            return
        self.__dict__["_critic_objective"] = compile_fn(self._critic_objective, **compile_kwargs)
        self.__dict__["_actor_objective"] = compile_fn(self._actor_objective, **compile_kwargs)

    def _actor_uses_temporal_acc(self) -> bool:
        return bool(
            getattr(self.actor, "_temporal_acc_weight_tensor", None) is not None
            or float(getattr(self.actor, "temporal_acc_weight", 0.0)) > 0.0
        )

    def _detached_actor_objective(
        self,
        obs: torch.Tensor,
        next_obs: torch.Tensor,
        expert_actions: torch.Tensor,
        critic_obs: torch.Tensor,
        obs_t2: torch.Tensor | None = None,
        active_t2: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Upstream objective with diagnostics-only aux outputs detached.

        The aux losses stay inside ``actor_loss``; detaching the separately
        returned copies keeps unused differentiable outputs out of AOT
        backward (actor-owned detached aliases can leave ``None`` tangents).
        """
        fast_forward = getattr(self.actor, "forward_actor_update", None)
        if (
            self.single_path_actor_next_obs
            and callable(fast_forward)
            and type(getattr(self.actor, "predictor", None)) is NormalTanhPolicy
        ):
            with self._autocast():
                if obs_t2 is not None:
                    actions, log_probs, aux_losses = fast_forward(
                        obs, next_obs, obs_t2=obs_t2, active_t2=active_t2
                    )
                else:
                    actions, log_probs, aux_losses = fast_forward(obs, next_obs)
                if self.vector_c51 is not None:
                    q_values = evaluate_vector_c51_actor_q(
                        self.critic,
                        critic_obs,
                        actions,
                        causal_mask=self.vector_c51.causal_mask,
                        arm_mask=self._vec_c51_arm_mask,
                        lower_waist_mask=self._vec_c51_lower_mask,
                        foot_arm_weight=self._vec_c51_foot_arm_weight,
                        root_arm_weight=self._vec_c51_root_arm_weight,
                    )
                else:
                    q_values, _ = self.critic(critic_obs, actions, training=False)
                actor_loss, entropy = self._actor_objective(
                    log_probs, q_values, actions, expert_actions, self.temperature()
                )
                for aux_loss in aux_losses.values():
                    actor_loss = actor_loss + aux_loss
            return actor_loss, entropy, {name: loss.detach() for name, loss in aux_losses.items()}
        if obs_t2 is not None:
            raise ValueError(
                "temporal_acc_weight > 0 requires single_path_actor_next_obs=True and "
                "an actor implementing forward_actor_update(..., obs_t2=..., active_t2=...)"
            )
        if self.vector_c51 is not None:
            from unilab.rl.algos.flash_sac.learner import validate_aux_losses

            obs_all = torch.cat([obs, next_obs], dim=0)
            with self._autocast():
                actions_all, actor_info_all = self.actor(obs_all, training=True)
                actions = actions_all.chunk(2, dim=0)[0]
                log_probs = actor_info_all["log_prob"].chunk(2, dim=0)[0]
                q_values = evaluate_vector_c51_actor_q(
                    self.critic,
                    critic_obs,
                    actions,
                    causal_mask=self.vector_c51.causal_mask,
                    arm_mask=self._vec_c51_arm_mask,
                    lower_waist_mask=self._vec_c51_lower_mask,
                    foot_arm_weight=self._vec_c51_foot_arm_weight,
                    root_arm_weight=self._vec_c51_root_arm_weight,
                )
                actor_loss, entropy = self._actor_objective(
                    log_probs, q_values, actions, expert_actions, self.temperature()
                )
                aux_losses = validate_aux_losses(
                    actor_info_all.get("aux_losses"), context="FlashSAC actor"
                )
                for aux_loss in aux_losses.values():
                    actor_loss = actor_loss + aux_loss
            return actor_loss, entropy, {name: loss.detach() for name, loss in aux_losses.items()}
        actor_loss, entropy, aux_losses = FlashSACLearner._full_actor_objective(
            self, obs, next_obs, expert_actions, critic_obs
        )
        return actor_loss, entropy, {name: loss.detach() for name, loss in aux_losses.items()}

    def _full_actor_objective(
        self,
        obs: torch.Tensor,
        next_obs: torch.Tensor,
        expert_actions: torch.Tensor,
        critic_obs: torch.Tensor,
        obs_t2: torch.Tensor | None = None,
        active_t2: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        objective = self._compiled_actor_objective or self._detached_actor_objective
        if obs_t2 is not None:
            assert active_t2 is not None
            actor_loss, entropy, aux_losses = objective(
                obs, next_obs, expert_actions, critic_obs, obs_t2, active_t2
            )
        else:
            actor_loss, entropy, aux_losses = objective(obs, next_obs, expert_actions, critic_obs)
        self._last_actor_aux_losses = aux_losses
        return actor_loss, entropy, aux_losses

    def update_actor(
        self,
        batch: dict[str, torch.Tensor],
        *,
        read_metrics: bool = True,
    ) -> dict[str, float]:
        self._last_actor_aux_losses = {}
        if self.critic_obs_normalizer is not None:
            c_obs = self._maybe_normalize_critic_obs(
                batch["critic"].to(self.device), update=False
            )
            batch = {**batch, "critic": c_obs}
        if self.target_entropy_anneal is not None:
            if not getattr(self, "_capture_update_cycle", False) and not getattr(
                self, "_in_update_cycle", False
            ):
                self._refresh_target_entropy_anneal(log=True)
        if self.temporal_smoothness_ramp is not None:
            if not getattr(self, "_capture_update_cycle", False) and not getattr(
                self, "_in_update_cycle", False
            ):
                self._refresh_temporal_smoothness_ramp(log=True)
        if self.vector_c51 is not None:
            if not getattr(self, "_capture_update_cycle", False) and not getattr(
                self, "_in_update_cycle", False
            ):
                refresh_vector_c51_causal_mask(self, log=True)
        use_temporal_acc = self._actor_uses_temporal_acc()
        saved_full_actor_obj = self.__dict__.get("_full_actor_objective")
        if use_temporal_acc:
            if self.n_step < 3:
                raise ValueError(
                    f"temporal_acc_weight > 0 requires n_step >= 3, got n_step={self.n_step}"
                )
            if "nstep_mid_obs" not in batch or "nstep_active" not in batch:
                raise KeyError(
                    "temporal_acc_weight > 0 requires n-step replay batch with "
                    "'nstep_mid_obs' and 'nstep_active'"
                )
            obs_dim = int(batch["obs"].shape[1])
            obs_t2 = self._maybe_normalize_obs(
                batch["nstep_mid_obs"][:, obs_dim : 2 * obs_dim].to(self.device),
                update=False,
            )
            active_t2 = batch["nstep_active"][:, 2].to(self.device)
            base_full_actor_obj = (
                saved_full_actor_obj
                if saved_full_actor_obj is not None
                else self._full_actor_objective
            )
            self.__dict__["_full_actor_objective"] = lambda *args: base_full_actor_obj(
                *args, obs_t2, active_t2
            )
        freeze_critic = bool(getattr(self, "_freeze_critic_in_actor", False))
        saved_critic_req_grad: list[tuple[torch.nn.Parameter, bool]] | None = None
        if freeze_critic:
            saved_critic_req_grad = [(p, p.requires_grad) for p in self.critic.parameters()]
            for p, _ in saved_critic_req_grad:
                p.requires_grad_(False)
        try:
            if self._target_entropy_tensor is not None:
                saved_scalar = float(self.target_entropy)
                self.target_entropy = self._target_entropy_tensor  # type: ignore[assignment]
                try:
                    metrics = super().update_actor(batch, read_metrics=read_metrics)
                finally:
                    self.target_entropy = saved_scalar
            else:
                metrics = super().update_actor(batch, read_metrics=read_metrics)
        finally:
            if saved_critic_req_grad is not None:
                for p, req in saved_critic_req_grad:
                    p.requires_grad_(req)
            obs_cache = getattr(self, "_obs_norm_cycle_cache", None)
            if obs_cache is not None:
                obs_cache.clear()
            if use_temporal_acc:
                if saved_full_actor_obj is None:
                    self.__dict__.pop("_full_actor_objective", None)
                else:
                    self.__dict__["_full_actor_objective"] = saved_full_actor_obj
        pending = self._pending_actor_metric_values
        names = self._aux_loss_names or ()
        if not read_metrics and pending is not None and names:
            # Keep custom-actor diagnostics in the same deferred transfer; the
            # objective and gradients are unchanged.
            aux = self._last_actor_aux_losses
            self._pending_actor_metric_values = torch.cat(
                [pending, torch.stack([aux[name].detach().reshape(()) for name in names])]
            )
        if self.actor_ema.half_lives:
            self.actor_ema.update(
                self.actor,
                increment_updates=not getattr(self, "_capture_update_cycle", False),
            )
        return metrics

    def _refresh_target_entropy_anneal(self, *, log: bool = True) -> None:
        spec = self.target_entropy_anneal
        assert spec is not None
        actor_updates = int(self.actor_scheduler.last_epoch)
        # Align with training-iteration schedules (learning_rate_decay_steps, gamma_ramp):
        # under cross-iteration delayed policy updates (actor_update_every > 1), actor_scheduler
        # steps once every `actor_update_every` training iterations, so scale by actor_update_every.
        # For actor_update_every == 1, step == actor_updates (100% identical to prior behavior).
        step = actor_updates * self.actor_update_every
        if "initial" not in spec:
            spec["initial"] = float(self.target_entropy)  # protocol target in force at the first update
        frac = min(1.0, max(0.0, (step - spec["start"]) / (spec["end"] - spec["start"])))
        value = float(spec["initial"]) + frac * (float(spec["final"]) - float(spec["initial"]))
        self.target_entropy = value
        if self._target_entropy_tensor is not None:
            self._target_entropy_tensor.fill_(value)
        if log and (step in (0, spec["start"], spec["end"]) or step % 5000 == 0):
            suffix = f" step={step}" if self.actor_update_every > 1 else ""
            print(
                f"[EntropyAnneal] actor_updates={actor_updates} target_entropy={value:.6g}{suffix}",
                flush=True,
            )

    def _refresh_temporal_smoothness_ramp(self, *, log: bool = True) -> None:
        spec = self.temporal_smoothness_ramp
        assert spec is not None
        actor_updates = int(self.actor_scheduler.last_epoch)
        step = actor_updates * self.actor_update_every
        frac = min(1.0, max(0.0, (step - spec["start"]) / (spec["end"] - spec["start"])))
        value = float(spec["initial"]) + frac * (float(spec["final"]) - float(spec["initial"]))
        self.actor.temporal_smoothness_weight = value
        if self._temporal_smoothness_weight_tensor is not None:
            self._temporal_smoothness_weight_tensor.fill_(value)
        if log and (step in (0, spec["start"], spec["end"]) or step % 5000 == 0):
            suffix = f" step={step}" if self.actor_update_every > 1 else ""
            print(
                f"[TemporalSmoothnessRamp] actor_updates={actor_updates} weight={value:.6g}{suffix}",
                flush=True,
            )

    def read_deferred_actor_metrics(self) -> dict[str, float]:
        values = self._pending_actor_metric_values
        self._pending_actor_metric_values = None
        if values is None:
            return {}
        names = (*_BASE_ACTOR_METRICS, *(f"Loss/aux_{n}" for n in (self._aux_loss_names or ())))
        if values.numel() == len(_BASE_ACTOR_METRICS):
            names = _BASE_ACTOR_METRICS
        return {
            name: float(value) for name, value in zip(names, values.cpu().tolist(), strict=True)
        }

    def discard_deferred_cycle_metrics(self) -> None:
        """Clear pending cycle metric tensor refs without forcing a D2H host sync."""
        self._pending_cycle_critic_metric_values = None
        self._pending_actor_metric_values = None
        self._pending_cycle_metric_values = None

    def read_deferred_cycle_metrics(self) -> dict[str, float]:
        if getattr(self, "_skip_deferred_cycle_metric_read", False):
            self.discard_deferred_cycle_metrics()
            return {}
        values = self._pending_cycle_metric_values
        self._pending_cycle_critic_metric_values = None
        self._pending_actor_metric_values = None
        self._pending_cycle_metric_values = None
        if values is None:
            return {}
        critic_names: tuple[str, ...] = ("Loss/critic",)
        if self.reward_normalizer is not None:
            critic_names = (*critic_names, "Train/reward_scale_std")
        aux_names = tuple(f"Loss/aux_{n}" for n in (self._aux_loss_names or ()))
        if values.numel() == len(critic_names):
            names = critic_names
        elif values.numel() == len(critic_names) + len(_BASE_ACTOR_METRICS):
            names = (*critic_names, *_BASE_ACTOR_METRICS)
        elif values.numel() == len(critic_names) + len(_BASE_ACTOR_METRICS) + len(aux_names):
            names = (*critic_names, *_BASE_ACTOR_METRICS, *aux_names)
        else:
            raise RuntimeError(
                f"Unexpected deferred cycle metric count {values.numel()} "
                f"(critic={len(critic_names)}, base_actor={len(_BASE_ACTOR_METRICS)}, aux={len(aux_names)})"
            )
        return {
            name: float(value) for name, value in zip(names, values.cpu().tolist(), strict=True)
        }

    def prepare_for_collection(self, warmup_context: Any) -> None:
        if self._c51_per_enabled:
            self.preallocate_c51_per_buffers(
                int(warmup_context.batch_size),
                int(warmup_context.updates_per_step),
            )
        if (
            self.use_update_cycle
            and self.n_step > 1
            and (
                warmup_context.replay_batch is None
                or "nstep_rewards" not in warmup_context.replay_batch
            )
        ):
            return
        super().prepare_for_collection(warmup_context)

    def _lr_fn_for_scheduler(self, scheduler: Any) -> Any:
        if scheduler is self.temperature_scheduler and getattr(self, "_temp_lr_explicit", False):
            return self._temp_lr_schedule_fn
        if scheduler is self.actor_scheduler or scheduler is self.temperature_scheduler:
            return self._actor_lr_schedule_fn
        return self._lr_schedule_fn

    def _lr_for_scheduler_step(self, scheduler: Any, step: int) -> float:
        if scheduler is self.temperature_scheduler and getattr(self, "_temp_lr_explicit", False):
            return float(self._temp_lr_peak) * float(self._temp_lr_schedule_fn(step))
        return float(self._lr_peak) * float(self._lr_fn_for_scheduler(scheduler)(step))

    def _prepare_lr_specs_for_mode(
        self,
        *,
        updates_per_step: int,
        policy_frequency: int,
        include_actor: bool,
    ) -> list[tuple[Any, Any, torch.Tensor, int]]:
        specs: list[tuple[Any, Any, torch.Tensor, int]] = []
        pairs: list[tuple[Any, Any, int]] = [
            (self.critic_scheduler, self.critic_optimizer, updates_per_step),
        ]
        if include_actor:
            actor_updates = len(range(0, updates_per_step, policy_frequency))
            pairs.extend(
                [
                    (self.actor_scheduler, self.actor_optimizer, actor_updates),
                    (self.temperature_scheduler, self.temperature_optimizer, actor_updates),
                ]
            )
        for scheduler, optimizer, count in pairs:
            for offset in range(count):
                tensor = torch.empty((), device=self.device, dtype=torch.float32)
                specs.append((optimizer, scheduler, tensor, offset))
        return specs

    def _fill_lr_specs(
        self, specs: list[tuple[Any, Any, torch.Tensor, int]], *, zero: bool
    ) -> None:
        for _optimizer, scheduler, tensor, offset in specs:
            if zero:
                tensor.zero_()
                continue
            lr = self._lr_for_scheduler_step(scheduler, scheduler.last_epoch + offset)
            tensor.fill_(float(lr))

    def _fill_update_cycle_lr_specs(self, *, zero: bool) -> None:
        self._fill_lr_specs(self._update_cycle_lr_specs, zero=zero)

    @staticmethod
    def _advance_schedulers_for_specs(
        specs: list[tuple[Any, Any, torch.Tensor, int]],
    ) -> None:
        counts: dict[int, tuple[Any, int]] = {}
        for _optimizer, scheduler, _tensor, offset in specs:
            key = id(scheduler)
            _sched, current = counts.get(key, (scheduler, 0))
            counts[key] = (scheduler, max(current, offset + 1))
        for scheduler, count in counts.values():
            for _ in range(count):
                scheduler.step()

    def _run_update_cycle_core_with_actor(
        self,
        large_batch: dict[str, torch.Tensor],
        *,
        updates_per_step: int,
        policy_frequency: int,
        target_frequency: int,
        policy_before_critic: bool,
        include_actor: bool,
    ) -> None:
        if include_actor:
            self._run_update_cycle_core(
                large_batch,
                updates_per_step=updates_per_step,
                policy_frequency=policy_frequency,
                target_frequency=target_frequency,
                policy_before_critic=policy_before_critic,
            )
            return
        self._begin_update_cycle_metrics()
        batch_size = int(next(iter(large_batch.values())).shape[0]) // updates_per_step
        for update_idx in range(updates_per_step):
            start = update_idx * batch_size
            end = start + batch_size
            batch = {key: value[start:end] for key, value in large_batch.items()}
            self.update_critic(batch, read_metrics=False)
            if update_idx % target_frequency == 0:
                self.soft_update_target()
        critic_values = self._pending_cycle_critic_metric_values
        if critic_values is not None:
            self._pending_cycle_metric_values = critic_values

    def _warm_dual_update_cycle_graphs(
        self,
        large_batch: dict[str, torch.Tensor],
        *,
        updates_per_step: int,
        policy_frequency: int,
        target_frequency: int,
        policy_before_critic: bool,
    ) -> tuple[tuple[torch.Size, torch.dtype] | None, tuple[torch.Size, torch.dtype] | None]:
        modules = self._whole_cycle_modules()
        optimizers = self._whole_cycle_optimizers()
        schedulers = self._whole_cycle_schedulers()
        saved_models = [copy.deepcopy(module.state_dict()) for module in modules]
        saved_optimizers = [copy.deepcopy(optimizer.state_dict()) for optimizer in optimizers]
        saved_schedulers = [copy.deepcopy(scheduler.state_dict()) for scheduler in schedulers]
        saved_groups = self._snapshot_optimizer_groups(optimizers)
        saved_obs = (
            copy.deepcopy(self.obs_normalizer.state_dict())
            if hasattr(self.obs_normalizer, "state_dict")
            else None
        )
        saved_critic_obs = (
            copy.deepcopy(self.critic_obs_normalizer.state_dict())
            if self.critic_obs_normalizer is not None
            else None
        )
        saved_target_entropy = float(self.target_entropy)
        saved_target_entropy_tensor = (
            self._target_entropy_tensor.detach().clone()
            if self._target_entropy_tensor is not None
            else None
        )
        saved_ts_weight = getattr(self.actor, "temporal_smoothness_weight", None)
        saved_ts_tensor = (
            self._temporal_smoothness_weight_tensor.detach().clone()
            if self._temporal_smoothness_weight_tensor is not None
            else None
        )
        saved_vec_foot = (
            self._vec_c51_foot_arm_weight.detach().clone()
            if self._vec_c51_foot_arm_weight is not None
            else None
        )
        saved_vec_root = (
            self._vec_c51_root_arm_weight.detach().clone()
            if self._vec_c51_root_arm_weight is not None
            else None
        )
        saved_ema = self.actor_ema.state_dict() if self.actor_ema.half_lives else None
        saved_aux_names = self._aux_loss_names
        saved_found_inf = self._optimizer_found_inf.detach().clone()
        saved_critic_finite = self._critic_update_finite.detach().clone()
        cpu_rng_state = torch.random.get_rng_state()
        cuda_rng_state = torch.cuda.get_rng_state(self.device)
        stream = torch.cuda.Stream(device=self.device)
        full_metric_spec: tuple[torch.Size, torch.dtype] | None = None
        critic_metric_spec: tuple[torch.Size, torch.dtype] | None = None
        try:
            self._capture_update_cycle = True
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                full_specs = self._prepare_lr_specs_for_mode(
                    updates_per_step=updates_per_step,
                    policy_frequency=policy_frequency,
                    include_actor=True,
                )
                self._update_cycle_lr_specs = full_specs
                self._fill_lr_specs(full_specs, zero=True)
                for _ in range(2):
                    self._run_update_cycle_core_with_actor(
                        large_batch,
                        updates_per_step=updates_per_step,
                        policy_frequency=policy_frequency,
                        target_frequency=target_frequency,
                        policy_before_critic=policy_before_critic,
                        include_actor=True,
                    )
                if self._pending_cycle_metric_values is not None:
                    full_metric_spec = (
                        self._pending_cycle_metric_values.shape,
                        self._pending_cycle_metric_values.dtype,
                    )
                critic_specs = self._prepare_lr_specs_for_mode(
                    updates_per_step=updates_per_step,
                    policy_frequency=policy_frequency,
                    include_actor=False,
                )
                self._update_cycle_lr_specs = critic_specs
                self._fill_lr_specs(critic_specs, zero=True)
                self._run_update_cycle_core_with_actor(
                    large_batch,
                    updates_per_step=updates_per_step,
                    policy_frequency=policy_frequency,
                    target_frequency=target_frequency,
                    policy_before_critic=policy_before_critic,
                    include_actor=False,
                )
                if self._pending_cycle_metric_values is not None:
                    critic_metric_spec = (
                        self._pending_cycle_metric_values.shape,
                        self._pending_cycle_metric_values.dtype,
                    )
            torch.cuda.current_stream(self.device).wait_stream(stream)
            sync_device(self.device)
        finally:
            self._capture_update_cycle = False
            self._restore_optimizer_groups(optimizers, saved_groups)
            for module, state_dict in zip(modules, saved_models, strict=True):
                module.load_state_dict(state_dict)
            for optimizer, state_dict in zip(optimizers, saved_optimizers, strict=True):
                optimizer.load_state_dict(state_dict)
            for scheduler, state_dict in zip(schedulers, saved_schedulers, strict=True):
                scheduler.load_state_dict(state_dict)
            if saved_obs is not None:
                self.obs_normalizer.load_state_dict(saved_obs)
            if saved_critic_obs is not None and self.critic_obs_normalizer is not None:
                self.critic_obs_normalizer.load_state_dict(saved_critic_obs)
            self.target_entropy = saved_target_entropy
            if saved_target_entropy_tensor is not None and self._target_entropy_tensor is not None:
                self._target_entropy_tensor.copy_(saved_target_entropy_tensor)
            if saved_ts_weight is not None:
                self.actor.temporal_smoothness_weight = saved_ts_weight
            if saved_ts_tensor is not None and self._temporal_smoothness_weight_tensor is not None:
                self._temporal_smoothness_weight_tensor.copy_(saved_ts_tensor)
            if saved_vec_foot is not None and self._vec_c51_foot_arm_weight is not None:
                self._vec_c51_foot_arm_weight.copy_(saved_vec_foot)
            if saved_vec_root is not None and self._vec_c51_root_arm_weight is not None:
                self._vec_c51_root_arm_weight.copy_(saved_vec_root)
            if saved_ema is not None:
                self.actor_ema.load_state_dict(saved_ema)
            self._optimizer_found_inf.copy_(saved_found_inf)
            self._critic_update_finite.copy_(saved_critic_finite)
            self._aux_loss_names = saved_aux_names
            self._last_actor_aux_losses = {}
            self._c51_per_cycle_slot = 0
            self._clear_warmup_pending_state()
            torch.random.set_rng_state(cpu_rng_state)
            torch.cuda.set_rng_state(cuda_rng_state, self.device)
            for optimizer in optimizers:
                self._zero_optimizer_gradients(optimizer)
            sync_device(self.device)
        return full_metric_spec, critic_metric_spec

    def _ensure_dual_update_cycle_graphs(
        self,
        large_batch: dict[str, torch.Tensor],
        *,
        updates_per_step: int,
        policy_frequency: int,
        target_frequency: int,
        policy_before_critic: bool,
    ) -> None:
        key = (
            self._update_cycle_graph_key(
                large_batch,
                updates_per_step=updates_per_step,
                policy_frequency=policy_frequency,
                target_frequency=target_frequency,
                policy_before_critic=policy_before_critic,
            ),
            self.actor_update_every,
        )
        if (
            self._update_cycle_graph_cache_key == key
            and self._full_cycle_graph is not None
            and self._critic_only_cycle_graph is not None
        ):
            assert self._update_cycle_static_batch is not None
            if large_batch is not self._update_cycle_static_batch:
                for input_key, tensor in self._update_cycle_static_batch.items():
                    tensor.copy_(large_batch[input_key])
            return

        if any(not opt.state for opt in self._whole_cycle_optimizers()):
            self._materialize_capturable_optimizer_state()

        self._update_cycle_graph_cache_key = key
        self._update_cycle_graph = None
        self._full_cycle_graph = None
        self._critic_only_cycle_graph = None
        self._update_cycle_static_batch = {
            k: v.detach().clone() for k, v in large_batch.items()
        }
        static_batch = self._update_cycle_static_batch
        optimizers = self._whole_cycle_optimizers()
        saved_groups = self._snapshot_optimizer_groups(optimizers)

        try:
            full_metric_spec, critic_metric_spec = self._warm_dual_update_cycle_graphs(
                static_batch,
                updates_per_step=updates_per_step,
                policy_frequency=policy_frequency,
                target_frequency=target_frequency,
                policy_before_critic=policy_before_critic,
            )
            full_metric_buf = (
                torch.empty(full_metric_spec[0], device=self.device, dtype=full_metric_spec[1])
                if full_metric_spec is not None
                else None
            )
            critic_metric_buf = (
                torch.empty(critic_metric_spec[0], device=self.device, dtype=critic_metric_spec[1])
                if critic_metric_spec is not None
                else None
            )
            pool = torch.cuda.graph_pool_handle()
            error_mode = self._update_cycle_capture_error_mode

            def _graph_ctx(graph: torch.cuda.CUDAGraph) -> Any:
                if error_mode is None:
                    return torch.cuda.graph(graph, pool=pool)
                return torch.cuda.graph(graph, pool=pool, capture_error_mode=error_mode)

            # 1) Capture full cycle graph (obs_norm + critic + target + actor/CAPS/temp + actor_ema)
            full_graph = torch.cuda.CUDAGraph()
            full_specs = self._prepare_lr_specs_for_mode(
                updates_per_step=updates_per_step,
                policy_frequency=policy_frequency,
                include_actor=True,
            )
            self._update_cycle_lr_specs = full_specs
            self._fill_lr_specs(full_specs, zero=False)
            self._capture_update_cycle = True
            with torch.cuda.device(self.device), _graph_ctx(full_graph):
                self._run_update_cycle_core_with_actor(
                    static_batch,
                    updates_per_step=updates_per_step,
                    policy_frequency=policy_frequency,
                    target_frequency=target_frequency,
                    policy_before_critic=policy_before_critic,
                    include_actor=True,
                )
                if full_metric_buf is not None and self._pending_cycle_metric_values is not None:
                    full_metric_buf.copy_(self._pending_cycle_metric_values)
            self._capture_update_cycle = False
            self._restore_optimizer_groups(optimizers, saved_groups)

            # 2) Capture critic-only cycle graph (obs_norm + critic + target; skips actor/CAPS/temp/EMA)
            critic_graph = torch.cuda.CUDAGraph()
            critic_specs = self._prepare_lr_specs_for_mode(
                updates_per_step=updates_per_step,
                policy_frequency=policy_frequency,
                include_actor=False,
            )
            self._update_cycle_lr_specs = critic_specs
            self._fill_lr_specs(critic_specs, zero=False)
            self._capture_update_cycle = True
            with torch.cuda.device(self.device), _graph_ctx(critic_graph):
                self._run_update_cycle_core_with_actor(
                    static_batch,
                    updates_per_step=updates_per_step,
                    policy_frequency=policy_frequency,
                    target_frequency=target_frequency,
                    policy_before_critic=policy_before_critic,
                    include_actor=False,
                )
                if critic_metric_buf is not None and self._pending_cycle_metric_values is not None:
                    critic_metric_buf.copy_(self._pending_cycle_metric_values)
            self._capture_update_cycle = False
            self._restore_optimizer_groups(optimizers, saved_groups)
        except torch.AcceleratorError:
            if not self._whole_cycle_capture_fallback:
                raise
            self._update_cycle_capture_failed = True
            self._update_cycle_graph = None
            self._full_cycle_graph = None
            self._critic_only_cycle_graph = None
            warnings.warn(self._whole_cycle_capture_failure_message(), stacklevel=2)
            return
        finally:
            self._capture_update_cycle = False
            self._restore_optimizer_groups(optimizers, saved_groups)

        self._full_cycle_graph = full_graph
        self._critic_only_cycle_graph = critic_graph
        self._update_cycle_graph = full_graph
        self._full_cycle_lr_specs = full_specs
        self._critic_only_lr_specs = critic_specs
        self._update_cycle_lr_specs = full_specs
        self._full_cycle_metric_buf = full_metric_buf
        self._critic_only_metric_buf = critic_metric_buf
        self._update_cycle_graph_metric_values = full_metric_buf

    def _ensure_update_cycle_graph(
        self,
        large_batch: dict[str, torch.Tensor],
        **kwargs: Any,
    ) -> None:
        if (
            self.n_step >= 2
            and self._discount_powers is None
            and self.gamma_schedule is None
            and self.value_heads is None
            and not isinstance(self.gamma, torch.Tensor)
        ):
            # Precompute constant n-step discount powers on device before CUDA Graph
            # capture so n_step_critic_inputs never performs a host-to-device copy.
            self._discount_powers = torch.pow(
                torch.as_tensor(float(self.gamma), device=self.device, dtype=torch.float32),
                torch.arange(self.n_step + 1, device=self.device, dtype=torch.float32),
            )
        if self._c51_per_enabled:
            updates_per_step = int(kwargs.get("updates_per_step", 1))
            batch_size = int(next(iter(large_batch.values())).shape[0]) // max(updates_per_step, 1)
            self.preallocate_c51_per_buffers(batch_size, updates_per_step)
        if self.actor_update_every > 1:
            self._ensure_dual_update_cycle_graphs(large_batch, **kwargs)
            return
        if (
            self._update_cycle_graph is not None
            and self._update_cycle_static_batch is not None
            and large_batch is self._update_cycle_static_batch
            and self._update_cycle_graph_cache_key == self._update_cycle_graph_key(large_batch, **kwargs)
        ):
            return
        if self._update_cycle_graph is None and any(
            not opt.state for opt in self._whole_cycle_optimizers()
        ):
            self._materialize_capturable_optimizer_state()
        super()._ensure_update_cycle_graph(large_batch, **kwargs)

    def _warm_update_cycle_graph(
        self,
        large_batch: dict[str, torch.Tensor],
        *,
        updates_per_step: int,
        policy_frequency: int,
        target_frequency: int,
        policy_before_critic: bool,
    ) -> None:
        saved_ema = self.actor_ema.state_dict() if self.actor_ema.half_lives else None
        saved_critic_obs = (
            copy.deepcopy(self.critic_obs_normalizer.state_dict())
            if self.critic_obs_normalizer is not None
            else None
        )
        saved_target_entropy = float(self.target_entropy)
        saved_target_entropy_tensor = (
            self._target_entropy_tensor.detach().clone()
            if self._target_entropy_tensor is not None
            else None
        )
        saved_ts_weight = getattr(self.actor, "temporal_smoothness_weight", None)
        saved_ts_tensor = (
            self._temporal_smoothness_weight_tensor.detach().clone()
            if self._temporal_smoothness_weight_tensor is not None
            else None
        )
        saved_vec_foot = (
            self._vec_c51_foot_arm_weight.detach().clone()
            if self._vec_c51_foot_arm_weight is not None
            else None
        )
        saved_vec_root = (
            self._vec_c51_root_arm_weight.detach().clone()
            if self._vec_c51_root_arm_weight is not None
            else None
        )
        saved_aux_names = self._aux_loss_names
        try:
            # Two passes: pass 1 triggers Inductor compilation; pass 2 stabilizes
            # CUDA caching allocator pools before static CUDA Graph capture.
            for _ in range(2):
                super()._warm_update_cycle_graph(
                    large_batch,
                    updates_per_step=updates_per_step,
                    policy_frequency=policy_frequency,
                    target_frequency=target_frequency,
                    policy_before_critic=policy_before_critic,
                )
        finally:
            if saved_ema is not None:
                self.actor_ema.load_state_dict(saved_ema)
            if saved_critic_obs is not None and self.critic_obs_normalizer is not None:
                self.critic_obs_normalizer.load_state_dict(saved_critic_obs)
            self.target_entropy = saved_target_entropy
            if saved_target_entropy_tensor is not None and self._target_entropy_tensor is not None:
                self._target_entropy_tensor.copy_(saved_target_entropy_tensor)
            if saved_ts_weight is not None:
                self.actor.temporal_smoothness_weight = saved_ts_weight
            if saved_ts_tensor is not None and self._temporal_smoothness_weight_tensor is not None:
                self._temporal_smoothness_weight_tensor.copy_(saved_ts_tensor)
            if saved_vec_foot is not None and self._vec_c51_foot_arm_weight is not None:
                self._vec_c51_foot_arm_weight.copy_(saved_vec_foot)
            if saved_vec_root is not None and self._vec_c51_root_arm_weight is not None:
                self._vec_c51_root_arm_weight.copy_(saved_vec_root)
            self._aux_loss_names = saved_aux_names
            self._last_actor_aux_losses = {}
            self._c51_per_cycle_slot = 0

    def update_cycle(self, large_batch: dict[str, torch.Tensor], **kwargs: Any) -> None:
        if self._c51_per_enabled:
            self._c51_per_cycle_slot = 0
        count = int(self.critic_scheduler.last_epoch)
        if not self._update_cycle_capture_failed:
            if self.q_audit and count % self.Q_AUDIT_EVERY == 0:
                self._q_audit(large_batch, count)
            if self.n_step != 1 and count in self.N_STEP_SAMPLE_LOG_UPDATES:
                from .n_step import n_step_critic_inputs

                updates_per_step = int(kwargs.get("updates_per_step", 1))
                batch_size = int(next(iter(large_batch.values())).shape[0]) // max(updates_per_step, 1)
                first_slice = {k: v[:batch_size] for k, v in large_batch.items()}
                critic_batch, (discount, _, mid_weight) = n_step_critic_inputs(
                    first_slice,
                    gamma=self.gamma,
                    n_step=self.n_step,
                    device=self.device,
                    discount_powers=self._discount_powers,
                )
                self._log_n_step_sample(first_slice, critic_batch, discount, mid_weight, count)
        if self.actor_update_every == 1:
            if self.target_entropy_anneal is not None:
                self._refresh_target_entropy_anneal(log=True)
            if self.temporal_smoothness_ramp is not None:
                self._refresh_temporal_smoothness_ramp(log=True)
            if self.vector_c51 is not None:
                refresh_vector_c51_causal_mask(self, log=True)
            self._in_update_cycle = True
            try:
                super().update_cycle(large_batch, **kwargs)
            finally:
                self._in_update_cycle = False
            if self._update_cycle_graph is not None and not self._update_cycle_capture_failed:
                self._update_cycle_replay_submitted = True
                if self.actor_ema.half_lives:
                    updates_per_step = int(kwargs.get("updates_per_step", 1))
                    policy_frequency = int(kwargs.get("policy_frequency", 1))
                    self.actor_ema.updates += len(range(0, updates_per_step, policy_frequency))
                if self.c51_audit_iteration is not None and self.c51_audit_iteration == self._ramp_iteration:
                    updates_per_step = int(kwargs.get("updates_per_step", 1))
                    batch_size = int(next(iter(large_batch.values())).shape[0]) // max(updates_per_step, 1)
                    first_slice = {k: v[:batch_size] for k, v in large_batch.items()}
                    self._log_atom_mass(first_slice, self._ramp_iteration)
            return

        if not self.use_update_cycle:
            raise RuntimeError(
                "FlashSAC update_cycle() with actor_update_every > 1 requires the NVIDIA CUDA whole-cycle path"
            )
        updates_per_step = int(kwargs.get("updates_per_step", 1))
        policy_frequency = int(kwargs.get("policy_frequency", 1))
        target_frequency = int(kwargs.get("target_frequency", 1))
        policy_before_critic = bool(kwargs.get("policy_before_critic", False))
        completed_cycles = count // max(updates_per_step, 1)
        include_actor = ((completed_cycles + 1) % self.actor_update_every == 0)

        self._in_update_cycle = True
        try:
            if not self._update_cycle_capture_failed:
                self._ensure_dual_update_cycle_graphs(
                    large_batch,
                    updates_per_step=updates_per_step,
                    policy_frequency=policy_frequency,
                    target_frequency=target_frequency,
                    policy_before_critic=policy_before_critic,
                )
            if self._update_cycle_capture_failed:
                if include_actor and self.target_entropy_anneal is not None:
                    self._refresh_target_entropy_anneal(log=True)
                if include_actor and self.temporal_smoothness_ramp is not None:
                    self._refresh_temporal_smoothness_ramp(log=True)
                if include_actor and self.vector_c51 is not None:
                    refresh_vector_c51_causal_mask(self, log=True)
                self._run_update_cycle_core_with_actor(
                    large_batch,
                    updates_per_step=updates_per_step,
                    policy_frequency=policy_frequency,
                    target_frequency=target_frequency,
                    policy_before_critic=policy_before_critic,
                    include_actor=include_actor,
                )
                return
            if include_actor:
                assert self._full_cycle_graph is not None
                if self.target_entropy_anneal is not None:
                    self._refresh_target_entropy_anneal(log=True)
                if self.temporal_smoothness_ramp is not None:
                    self._refresh_temporal_smoothness_ramp(log=True)
                if self.vector_c51 is not None:
                    refresh_vector_c51_causal_mask(self, log=True)
                self._fill_lr_specs(self._full_cycle_lr_specs, zero=False)
                self._full_cycle_graph.replay()
                self._advance_schedulers_for_specs(self._full_cycle_lr_specs)
                self._pending_cycle_metric_values = self._full_cycle_metric_buf
                self._dual_cycle_full_replays += 1
                if self.actor_ema.half_lives:
                    self.actor_ema.updates += len(range(0, updates_per_step, policy_frequency))
            else:
                assert self._critic_only_cycle_graph is not None
                self._fill_lr_specs(self._critic_only_lr_specs, zero=False)
                self._critic_only_cycle_graph.replay()
                self._advance_schedulers_for_specs(self._critic_only_lr_specs)
                self._pending_cycle_metric_values = self._critic_only_metric_buf
                self._dual_cycle_critic_only_replays += 1
            self._update_cycle_replay_submitted = True
        finally:
            self._in_update_cycle = False
        if self.c51_audit_iteration is not None and self.c51_audit_iteration == self._ramp_iteration:
            batch_size = int(next(iter(large_batch.values())).shape[0]) // max(updates_per_step, 1)
            first_slice = {k: v[:batch_size] for k, v in large_batch.items()}
            self._log_atom_mass(first_slice, self._ramp_iteration)

    def _reset_update_cycle_graph(self) -> None:
        super()._reset_update_cycle_graph()
        self._update_cycle_replay_submitted = False
        self._full_cycle_graph = None
        self._critic_only_cycle_graph = None
        self._full_cycle_lr_specs = []
        self._critic_only_lr_specs = []
        self._full_cycle_metric_buf = None
        self._critic_only_metric_buf = None
        self._dual_cycle_full_replays = 0
        self._dual_cycle_critic_only_replays = 0

    # -- actor EMA -------------------------------------------------------------

    def dp_initial_sync(self) -> dict[str, torch.Tensor]:
        tensors = super().dp_initial_sync()
        for half_life, state in zip(self.actor_ema.half_lives, self.actor_ema.live_state_dicts()):
            for key, value in state.items():
                tensors[f"actor_ema.{half_life:g}.{key}"] = value
        return tensors

    def get_state_dict(self) -> dict[str, Any]:
        state = super().get_state_dict()
        state["actor_ema"] = self.actor_ema.state_dict()
        if self.critic_obs_normalizer is not None:
            state["critic_obs_normalizer"] = self.critic_obs_normalizer.state_dict()
        return state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        super().load_state_dict(state_dict)
        if self.critic_obs_normalizer is not None:
            saved_critic_obs = state_dict.get("critic_obs_normalizer")
            if saved_critic_obs is not None:
                self.critic_obs_normalizer.load_state_dict(saved_critic_obs)
        saved_ema = state_dict.get("actor_ema")
        saved_half_lives = (
            tuple(float(value) for value in saved_ema.get("half_lives", ()))
            if isinstance(saved_ema, dict)
            else None
        )
        if saved_half_lives != self.actor_ema.half_lives:
            if self.actor_ema.half_lives:
                _LOGGER.warning(
                    "Checkpoint EMA state is missing or uses half-lives %s; "
                    "reinitializing EMA from the restored actor with %s",
                    saved_half_lives,
                    self.actor_ema.half_lives,
                )
            self.actor_ema = ActorEMA(self.actor, self.actor_ema.half_lives)
        elif saved_ema is not None:
            self.actor_ema.load_state_dict(saved_ema)


def _public_signature() -> inspect.Signature:
    """Expose UniLab's learner parameters plus SONIC's keyword-only options.

    The subclass forwards ``*args/**kwargs``; callers that filter config keys
    through ``inspect.signature`` must still see every accepted parameter.
    """
    variadic = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    base = [
        parameter
        for name, parameter in inspect.signature(FlashSACLearner.__init__).parameters.items()
        if name != "self" and parameter.kind not in variadic
    ]
    names = {parameter.name for parameter in base}
    own = [
        parameter
        for parameter in inspect.signature(SonicFlashSACLearner.__init__).parameters.values()
        if parameter.kind is inspect.Parameter.KEYWORD_ONLY and parameter.name not in names
    ]
    return inspect.Signature([*base, *own])


SonicFlashSACLearner.__signature__ = _public_signature()  # type: ignore[attr-defined]
