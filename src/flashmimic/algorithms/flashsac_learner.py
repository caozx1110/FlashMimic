"""FlashMimic FlashSAC learner: SimBaV2 actor, 4-ch Vector-C51, SIR-PER, EMA, and FastLearner.

Subclasses UniLab's ``FlashSACLearner`` (Apache-2.0) and adds:

- learner actor EMA (``actor_ema_half_lives``);
- explicit custom-actor compile options, detached auxiliary-loss diagnostics in
  the deferred metric transfer, and single/dual whole-cycle CUDA-graph replay;
- 4-channel Vector-C51 distributional critic, SIR-PER importance-sampled replay,
  and lossless FastLearner Triton/CUDA-graph optimizations.
"""

from __future__ import annotations

import copy
import inspect
import logging
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

import torch
from torch import nn
from unilab.rl.algos.common.compile import get_torch_compile_for_device
from unilab.rl.algos.common.normalization import EmpiricalNormalization
from unilab.rl.algos.flash_sac.layers import NormalTanhPolicy
from unilab.rl.algos.flash_sac.learner import FlashSACLearner
from unilab.rl.algos.flash_sac.objectives import (
    build_lr_lambda,
    compute_categorical_td_target,
)
from unilab.rl.runtime.device import sync_device

from .actor_ema import ActorEMA
from .vector_c51 import (
    accumulate_n_step_vec_returns,
    compute_channel_n_step_discounts,
    evaluate_vector_c51_actor_q,
    refresh_vector_c51_causal_mask,
    vector_c51_critic_losses,
    vector_c51_critic_losses_with_per,
)

_LOGGER = logging.getLogger(__name__)

_BASE_ACTOR_METRICS = ("Loss/actor", "Loss/entropy", "Policy/temperature", "Loss/temperature")


def _build_powered_cosine_lambda(
    init_lr: float,
    peak_lr: float,
    end_lr: float,
    warmup_steps: int,
    decay_steps: int,
    cosine_power: float,
) -> Callable[[int | float], float]:
    """Linear warmup followed by powered cosine decay."""
    if cosine_power == 1.0:
        return build_lr_lambda(init_lr, peak_lr, end_lr, warmup_steps, decay_steps)
    init_ratio = init_lr / peak_lr if peak_lr > 0 else 1.0
    end_ratio = end_lr / peak_lr if peak_lr > 0 else 1.0
    warmup_steps = max(int(warmup_steps), 0)
    decay_steps = max(int(decay_steps), warmup_steps + 1)

    def schedule(step: int | float) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return init_ratio + (1.0 - init_ratio) * (float(step) / float(warmup_steps))
        progress = min(max((float(step) - warmup_steps) / float(decay_steps - warmup_steps), 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return end_ratio + (1.0 - end_ratio) * cosine**cosine_power

    return schedule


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


class SonicFlashSACLearner(FlashSACLearner):
    """``FlashSACLearner`` with Vector-C51, SIR-PER, actor EMA, and CUDA-graph runtime."""

    #: "min" (UniLab clipped double Q) or "mean" (set by apply_fastsac_paper_options).
    q_aggregation = "min"
    #: Target distribution reduction: "min" or "mean" (equal mixture of target twin distributions).
    critic_target_reduction = "min"
    #: Tanh-space entropy-target anneal {"start", "end", "final"|"final_sigma"} on actor-update clock.
    target_entropy_anneal: dict[str, Any] | None = None
    #: Linear env reward weight ramp bound & stepped by the training runner. None = off.
    residual_action_acc_ramp: dict[str, Any] | None = None
    #: 4-channel Vector-C51 + optional KT-Causal gradient mask (algorithms/vector_c51.py); None = off.
    vector_c51: Any = None

    def _vector_c51_n_step_critic_core(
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
        *,
        is_weights: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Shared 4-channel Vector-C51 n-step soft categorical Bellman objective (with or without PER)."""
        cfg = self.vector_c51
        assert cfg is not None and self._vec_c51_entropy_weights is not None
        batch_size = next_obs.shape[0]
        mids = mid_weight.shape[1]
        ent_w = self._vec_c51_entropy_weights.view(1, cfg.num_channels)
        single = self.critic_single_batch_bn
        if single:
            obs_o, obs_t = critic_obs, critic_next_obs
        else:
            obs_o = obs_t = torch.cat([critic_obs, critic_next_obs], dim=0)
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
                if single:
                    act_o, act_t = actions, next_actions
                else:
                    act_o = act_t = torch.cat([actions, next_actions], dim=0)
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
                            device=obs_t.device,
                            q_aggregation=self.q_aggregation,
                            critic_target_reduction=self.critic_target_reduction,
                        )
                    )
                if use_half or use_fused:
                    x_t = critic_trunk_forward(self.target_critic, obs_t, act_t, training=True)
                    if use_half and not single:
                        x_t = x_t[:, batch_size:]
                    x_t = self.target_critic.post_norm(x_t)
                    if use_fused:
                        next_lw, next_bias = vector_c51_head_raw_lw(self.target_critic.predictor, x_t)
                        if not use_half and not single:
                            next_lw = next_lw[:, batch_size:]
                        next_q_values = None
                        next_q_log_probs_full = None
                    elif self.q_aggregation != "mean" and self.critic_target_reduction == "mean":
                        next_q_log_probs_full = vector_c51_head_log_probs_only(
                            self.target_critic.predictor, x_t
                        )
                        next_q_values = torch.empty(
                            (next_q_log_probs_full.shape[0], batch_size, cfg.num_channels),
                            device=obs_t.device,
                            dtype=next_q_log_probs_full.dtype,
                        )
                    else:
                        next_q_values, q_info_half = self.target_critic.predictor(x_t)
                        next_q_log_probs_full = q_info_half["log_prob"]
                else:
                    qs_all, q_info_all = self.target_critic(obs_t, act_t, training=True)
                    next_q_values = qs_all
                    next_q_log_probs_full = q_info_all["log_prob"]
                    if not single:
                        next_q_values = next_q_values.chunk(2, dim=1)[1]
                        next_q_log_probs_full = next_q_log_probs_full.chunk(2, dim=1)[1]
                channel_supports = cast(torch.Tensor, self.target_critic.predictor.channel_supports)
            if mid_entropy is not None:
                if mid_weight.ndim == 3:
                    mid_ent_sum = (mid_weight.float() * mid_entropy.unsqueeze(-1)).sum(dim=1)
                else:
                    mid_ent_sum = (mid_weight.float() * mid_entropy).sum(dim=1, keepdim=True)
                soft_vec_rewards = vec_rewards.float() - mid_ent_sum * ent_w
            else:
                soft_vec_rewards = vec_rewards.float()
            vec_actor_entropy = actor_entropy.float().reshape(batch_size, 1) * ent_w
        sample_losses: torch.Tensor | None = None
        with self._autocast():
            if bootstrap_discount.ndim == 2:
                gamma_arg: torch.Tensor | float = bootstrap_discount
            else:
                gamma_arg = (
                    self.gamma
                    if (mids == 0 and self.gamma_ramp is None)
                    else bootstrap_discount.view(-1, 1)
                )
            if use_fused:
                x_o = critic_trunk_forward(self.critic, obs_o, act_o, training=True)
                if use_half and not single:
                    x_o = x_o[:, :batch_size]
                x_o = self.critic.post_norm(x_o)
                pred_lw, pred_bias = vector_c51_head_raw_lw(self.critic.predictor, x_o)
                if not use_half and not single:
                    pred_lw = pred_lw[:, :batch_size]
                critic_loss, _, fused_sample_losses = fused_vector_c51_critic_losses(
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
                    is_weights=is_weights,
                    loss_reduction=cfg.loss_reduction,
                    per_channel_weights=(
                        self._vec_c51_per_channel_weights if is_weights is not None else None
                    ),
                    v_min=getattr(self, "_vec_c51_v_min", None),
                    dz=getattr(self, "_vec_c51_dz", None),
                )
                if is_weights is not None:
                    sample_losses = fused_sample_losses
            else:
                if use_half:
                    x_o = critic_trunk_forward(self.critic, obs_o, act_o, training=True)
                    x_o = self.critic.post_norm(x_o if single else x_o[:, :batch_size])
                    pred_log_probs = vector_c51_head_log_probs_only(self.critic.predictor, x_o)
                else:
                    _, pred_info_all = self.critic(obs_o, act_o, training=True)
                    pred_log_probs = pred_info_all["log_prob"]
                    if not single:
                        pred_log_probs = pred_log_probs.chunk(2, dim=1)[0]
                if is_weights is None:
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
        vec_rewards: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if vec_rewards is not None:
            assert bootstrap_discount is not None and mid_obs is not None and mid_weight is not None
            critic_loss, reward_scale_std, _ = self._vector_c51_n_step_critic_core(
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
                is_weights=None,
            )
            return critic_loss, reward_scale_std
        return super()._full_critic_objective(
            actions, rewards, next_obs, dones, truncated, critic_obs, critic_next_obs
        )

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
        """Compiled opt-in Vector-C51 critic objective exposing detached (B,) PER losses."""
        if (
            vec_rewards is None
            or bootstrap_discount is None
            or mid_obs is None
            or mid_weight is None
        ):
            raise ValueError(
                "C51-PER critic updates require 4-channel vector_c51 with n_step >= 2"
            )
        critic_loss, reward_scale_std, sample_losses = self._vector_c51_n_step_critic_core(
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
            is_weights=is_weights,
        )
        assert sample_losses is not None
        return critic_loss, reward_scale_std, sample_losses

    def _prepare_vector_c51_nstep_inputs(
        self,
        batch: dict[str, torch.Tensor],
        discount: torch.Tensor,
        mid_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if "nstep_vec_rewards" not in batch:
            raise KeyError("vector_c51 n_step critic update requires 'nstep_vec_rewards' in batch")
        ch_dp = getattr(self, "_vec_c51_discount_powers", None)
        ch_rs = getattr(self, "_vec_c51_channel_reward_scales", None)
        vec_returns = accumulate_n_step_vec_returns(
            batch["nstep_vec_rewards"],
            batch["nstep_active"],
            gamma=self.gamma,
            n_step=self.n_step,
            device=self.device,
            discount_powers=self._discount_powers,
            channel_discount_powers=ch_dp,
            channel_reward_scales=ch_rs,
        )
        if ch_dp is not None:
            vec_disc, vec_mid_w = compute_channel_n_step_discounts(batch["nstep_active"], ch_dp)
        else:
            vec_disc, vec_mid_w = discount, mid_weight
        if self.reward_normalizer is not None:
            vec_returns = self.reward_normalizer.normalize(vec_returns.reshape(-1)).view_as(
                vec_returns
            )
        return vec_returns, vec_disc, vec_mid_w

    def _n_step_update_critic(self, batch: dict[str, torch.Tensor], **kwargs: Any) -> dict[str, float]:
        """Run UniLab's update_critic on the n-step Vector-C51 batch with extra inputs bound."""
        from .n_step import n_step_critic_inputs

        if self.vector_c51 is None:
            raise ValueError("n_step > 1 critic updates require vector_c51 to be configured")
        critic_batch, (discount, mid_obs, mid_weight) = n_step_critic_inputs(
            batch,
            gamma=self.gamma,
            n_step=self.n_step,
            device=self.device,
            discount_powers=self._discount_powers,
        )
        mid_obs = self._maybe_normalize_obs(
            mid_obs.reshape(-1, batch["obs"].shape[1]), update=False
        ).reshape(mid_obs.shape)
        vec_returns, vec_disc, vec_mid_w = self._prepare_vector_c51_nstep_inputs(
            batch, discount, mid_weight
        )
        compiled = self.__dict__.get("_full_critic_objective")
        if self._c51_per_enabled:
            is_weights = self._c51_per_is_weights_for_batch(batch)
            per_objective = (
                self._compiled_critic_objective_per
                if self._compiled_critic_objective_per is not None
                else self._full_critic_objective_with_per
            )

            def _wrapped_vec_c51_per_objective(*args: Any) -> tuple[torch.Tensor, torch.Tensor]:
                critic_loss, reward_scale_std, sample_losses = per_objective(
                    *args, is_weights, vec_disc, mid_obs, vec_mid_w, vec_returns
                )
                self._record_critic_sample_losses(sample_losses)
                return critic_loss, reward_scale_std

            self.__dict__["_full_critic_objective"] = _wrapped_vec_c51_per_objective
        else:
            objective = compiled if compiled is not None else self._full_critic_objective
            self.__dict__["_full_critic_objective"] = lambda *args: objective(
                *args, vec_disc, mid_obs, vec_mid_w, vec_rewards=vec_returns
            )
        try:
            return super().update_critic(critic_batch, **kwargs)
        finally:
            if compiled is None:
                del self.__dict__["_full_critic_objective"]
            else:
                self.__dict__["_full_critic_objective"] = compiled

    def update_critic(self, batch: dict[str, torch.Tensor], **kwargs: Any) -> dict[str, float]:
        obs_cache = getattr(self, "_obs_norm_cycle_cache", None)
        if obs_cache is not None:
            obs_cache.clear()
        from .muon import HybridMuonAdamW

        def _run() -> dict[str, float]:
            if self.n_step != 1:
                return self._n_step_update_critic(batch, **kwargs)
            if self._c51_per_enabled:
                raise ValueError("C51-PER requires vector_c51 with n_step >= 2")
            return super(SonicFlashSACLearner, self).update_critic(batch, **kwargs)

        if (
            not isinstance(getattr(self, "critic_optimizer", None), HybridMuonAdamW)
            or self.scaler is not None
        ):
            return _run()

        # Default to rejected until _arm_optimizer_finite_gate verifies both loss and gradients,
        # so a non-finite loss or gradient skips critic parameter projection and target Polyak update.
        self._critic_update_finite.zero_()
        raw_norm = self.critic.normalize_parameters

        def _guarded_norm() -> None:
            skipped_t = torch.logical_not(self._critic_update_finite.detach())
            self._normalize_critic_parameters_if_not_skipped(raw_norm, skipped_t)

        self.critic.normalize_parameters = _guarded_norm  # type: ignore[method-assign]
        try:
            return _run()
        finally:
            self.critic.normalize_parameters = raw_norm  # type: ignore[method-assign]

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
                return cast(
                    torch.Tensor,
                    -(target_probs.unsqueeze(0) * pred_log_probs).sum(dim=-1).mean(),
                )
            return super()._critic_objective(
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
        if self.q_aggregation != "mean" and q_values.shape[0] > 1:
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
        c51_per: Mapping[str, Any] | None = None,
        critic_single_batch_bn: bool = False,
        crossq_joint_bn: bool = False,
        crossq_use_target_net: bool = False,
        actor_lr_decay_steps: int | None = None,
        actor_lr_warmup_steps: int | None = None,
        temperature_lr: float | None = None,
        temperature_lr_end: float | None = None,
        min_log_temp: float | None = None,
        lr_cosine_power: float = 1.0,
        critic_lr_scale: float = 1.0,
        **kwargs: Any,
    ) -> None:
        from .c51_per import parse_c51_per_config

        if bool(compile_native_batch_norm) or bool(compile_in_graph_batch_norm):
            raise ValueError(
                "compile_native_batch_norm and compile_in_graph_batch_norm are not supported; "
                "use the SimBaV2 ResRMS actor (no BatchNorm)"
            )
        if bool(crossq_joint_bn) or bool(crossq_use_target_net):
            raise ValueError("crossq_joint_bn and crossq_use_target_net are not supported")

        # Read by the overridden _compile_training_methods during super().__init__.
        if not isinstance(critic_single_batch_bn, bool):
            raise ValueError("critic_single_batch_bn must be bool")
        self.critic_single_batch_bn = critic_single_batch_bn
        self.c51_per_config = parse_c51_per_config(c51_per)
        self._c51_per_enabled = bool(self.c51_per_config.enabled)
        self._compiled_critic_objective_per: Any = None
        self._last_critic_sample_losses: torch.Tensor | None = None
        self._last_cycle_critic_sample_losses: torch.Tensor | None = None
        self._c51_per_cycle_slot: int = 0
        self._c51_per_ones_cache: dict[int, torch.Tensor] = {}
        self.compile_options = dict(compile_options or {})
        self.compile_actor_inference = bool(compile_actor_inference)
        self.single_path_actor_next_obs = bool(single_path_actor_next_obs)
        self.use_learner_cuda_graph = bool(use_learner_cuda_graph)
        self.compile_actor_inference_cudagraph = bool(compile_actor_inference_cudagraph)
        if type(actor_update_every) is not int or actor_update_every < 1:
            raise ValueError(
                f"actor_update_every must be a positive int, got {actor_update_every!r}"
            )
        self.actor_update_every = actor_update_every
        self._compiled_actor_objective: Any = None
        self._last_actor_aux_losses: dict[str, torch.Tensor] = {}
        self._obs_norm_batch_counts: dict[int, torch.Tensor] = {}
        self._target_entropy_tensor: torch.Tensor | None = None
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
        self._ramp_iteration = 0
        self.vector_c51: Any = None
        self._vec_c51_entropy_weights: torch.Tensor | None = None
        self._vec_c51_per_channel_weights: torch.Tensor | None = None
        self._vec_c51_arm_mask: torch.Tensor | None = None
        self._vec_c51_lower_mask: torch.Tensor | None = None
        self._vec_c51_foot_arm_weight: torch.Tensor | None = None
        self._vec_c51_root_arm_weight: torch.Tensor | None = None
        super().__init__(*args, **kwargs)
        self._actor_skip_streak = torch.zeros((), dtype=torch.int64, device=self.device)
        self._actor_skipped_total = torch.zeros((), dtype=torch.int64, device=self.device)
        self._zero_i64 = torch.zeros((), dtype=torch.int64, device=self.device)
        self._one_i64 = torch.ones((), dtype=torch.int64, device=self.device)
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
        if isinstance(lr_cosine_power, bool) or not isinstance(lr_cosine_power, (int, float)):
            raise ValueError(
                f"lr_cosine_power must be positive and finite, got {lr_cosine_power!r}"
            )
        self._lr_cosine_power = float(lr_cosine_power)
        if not (math.isfinite(self._lr_cosine_power) and self._lr_cosine_power > 0.0):
            raise ValueError(
                f"lr_cosine_power must be positive and finite, got {lr_cosine_power!r}"
            )
        if self._lr_cosine_power != 1.0:
            self._lr_schedule_fn = _build_powered_cosine_lambda(
                self._lr_init,
                float(self._lr_peak),
                self._lr_end,
                self._lr_warmup_steps,
                self._lr_decay_steps,
                self._lr_cosine_power,
            )
            self.critic_scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.critic_optimizer, self._lr_schedule_fn
            )
            self.actor_scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.actor_optimizer, self._lr_schedule_fn
            )
            self.temperature_scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.temperature_optimizer, self._lr_schedule_fn
            )
        if (
            isinstance(critic_lr_scale, bool)
            or not isinstance(critic_lr_scale, (int, float))
            or not math.isfinite(float(critic_lr_scale))
            or float(critic_lr_scale) <= 0.0
        ):
            raise ValueError(
                f"critic_lr_scale must be a positive finite float, got {critic_lr_scale!r}"
            )
        self._critic_lr_scale = float(critic_lr_scale)
        if self._critic_lr_scale != 1.0:
            for g in self.critic_optimizer.param_groups:
                g["lr"] = float(self._lr_peak) * self._critic_lr_scale
                if "initial_lr" in g:
                    g["initial_lr"] = g["lr"]
            self.critic_scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.critic_optimizer, self._lr_schedule_fn
            )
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
            actor_scheduler_fn = _build_powered_cosine_lambda(
                init_lr=self._lr_init,
                peak_lr=float(self._lr_peak),
                end_lr=self._lr_end,
                warmup_steps=actor_warmup,
                decay_steps=actor_decay,
                cosine_power=self._lr_cosine_power,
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
        if min_log_temp is None:
            self._min_log_temp: float | None = None
        else:
            if isinstance(min_log_temp, bool) or not isinstance(min_log_temp, (int, float)):
                raise ValueError(
                    f"min_log_temp must be a finite float or None, got {min_log_temp!r}"
                )
            min_lt = float(min_log_temp)
            if not math.isfinite(min_lt):
                raise ValueError(f"min_log_temp must be finite, got {min_log_temp!r}")
            self._min_log_temp = min_lt
            with torch.no_grad():
                self.temperature.log_temp.clamp_(min=min_lt)
        requested = kwargs.get("use_whole_cycle_cuda_graph")
        graph_requested = self._nvidia_cuda if requested is None else bool(requested)
        whole_cycle = graph_requested or self._dp_whole_cycle_cuda_graph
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
        self._wall_clock_progress: float | None = None
        self._wall_clock_total_updates: int | None = None
        from .fast_param_ops import fast_param_ops_enabled, install_fast_param_ops

        if fast_param_ops_enabled():
            install_fast_param_ops(self)
        from .fast_learner_ops import any_fast_learner_opt_enabled, install_fast_learner_ops

        if any_fast_learner_opt_enabled():
            install_fast_learner_ops(self)

    @property
    def _crossq_no_target(self) -> bool:
        """Retained for ``fast_learner_ops`` compatibility; always False."""
        return False

    @torch.no_grad()
    def _update_obs_normalizer(self, obs: torch.Tensor) -> None:
        if isinstance(self.obs_normalizer, nn.Identity):
            return
        normalizer = cast(EmpiricalNormalization, self.obs_normalizer)
        if not self.use_learner_cuda_graph:
            normalizer.update(obs)
            if getattr(self.actor, "exact_reflection_equivariance", False):
                from .actors import symmetrize_obs_normalizer_

                symmetrize_obs_normalizer_(
                    normalizer, self.actor._eq_obs_perm, self.actor._eq_obs_sign
                )
            return
        # CUDA-Graph-safe Welford update: persistent device scalar count avoids H2D copy inside capture.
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
        if getattr(self.actor, "exact_reflection_equivariance", False):
            from .actors import symmetrize_obs_normalizer_

            symmetrize_obs_normalizer_(normalizer, self.actor._eq_obs_perm, self.actor._eq_obs_sign)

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
                raise ValueError(f"actor_lr_decay_steps must be an int >= 1, got {decay_steps!r}")
        if warmup_steps is not None:
            if (
                isinstance(warmup_steps, bool)
                or not isinstance(warmup_steps, int)
                or warmup_steps < 0
            ):
                raise ValueError(f"actor_lr_warmup_steps must be an int >= 0, got {warmup_steps!r}")
        eff_warmup = int(warmup_steps) if warmup_steps is not None else int(self._lr_warmup_steps)
        eff_decay = int(decay_steps) if decay_steps is not None else int(self._lr_decay_steps)
        if eff_decay <= eff_warmup:
            raise ValueError(
                f"actor_lr_decay_steps ({eff_decay}) must be > actor_lr_warmup_steps ({eff_warmup})"
            )
        actor_scheduler_fn = _build_powered_cosine_lambda(
            init_lr=float(self._lr_init),
            peak_lr=float(self._lr_peak),
            end_lr=float(self._lr_end),
            warmup_steps=eff_warmup,
            decay_steps=eff_decay,
            cosine_power=self._lr_cosine_power,
        )
        self._actor_lr_schedule_fn = actor_scheduler_fn
        self._actor_lr_decay_steps = eff_decay
        self._actor_lr_warmup_steps = eff_warmup
        self._actor_lr_explicit = True
        temp_explicit = bool(getattr(self, "_temp_lr_explicit", False))
        opts = (
            (self.actor_optimizer,)
            if temp_explicit
            else (self.actor_optimizer, self.temperature_optimizer)
        )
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
        """Install opt-in independent Temperature (log_alpha) peak/end cosine LR schedule."""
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
        eff_end = (
            float(temperature_lr_end)
            if temperature_lr_end is not None
            else eff_peak * (float(self._lr_end) / base_peak)
        )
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
        temp_scheduler_fn = _build_powered_cosine_lambda(
            init_lr=eff_init,
            peak_lr=eff_peak,
            end_lr=eff_end,
            warmup_steps=eff_warmup,
            decay_steps=eff_decay,
            # Shipped every-step presets use standard cosine for independent temperature LR.
            cosine_power=self._lr_cosine_power if self.actor_update_every > 1 else 1.0,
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

    def configure_target_entropy_anneal(self, spec: Mapping[str, Any]) -> None:
        """Install opt-in linear target-entropy annealing backed by a 0-D device tensor."""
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

    def configure_gamma_ramp(self, spec: Mapping[str, Any]) -> None:
        if set(spec) != {"start_iteration", "end_iteration", "final_gamma"}:
            raise ValueError("gamma_ramp needs start_iteration, end_iteration and final_gamma")
        start, end = spec["start_iteration"], spec["end_iteration"]
        final = float(spec["final_gamma"])
        if type(start) is not int or type(end) is not int or not 0 <= start < end:
            raise ValueError("gamma_ramp needs integer iterations with 0 <= start < end")
        if not 0 < self.gamma <= final < 1:
            raise ValueError("gamma_ramp needs 0 < initial gamma <= final_gamma < 1")
        if self.n_step < 2:
            raise ValueError("gamma_ramp requires n_step >= 2")
        if not hasattr(self, "_reward_denominator_tensor"):
            raise ValueError("gamma_ramp requires a fixed reward denominator")
        if getattr(self, "_vec_c51_channel_gammas", None) is not None and not math.isclose(
            final, float(self.gamma), rel_tol=0.0, abs_tol=1e-9
        ):
            raise ValueError(
                "vector_c51.channel_gammas cannot be combined with a non-constant gamma_ramp"
            )
        self.gamma_ramp = (start, end, final)
        self._discount_powers = torch.empty(self.n_step + 1, device=self.device, dtype=torch.float32)
        self._discount_scalars = self._discount_powers.unbind()
        self._current_ramp_gamma: float | None = None
        self.update_gamma_for_iteration(0)

    def update_gamma_for_iteration(self, iteration: int | float) -> None:
        assert self.gamma_ramp is not None
        self._ramp_iteration = iteration
        start, end, final = self.gamma_ramp
        fraction = min(1.0, max(0.0, (float(iteration) - start) / (end - start)))
        gamma = self.gamma + (final - self.gamma) * fraction
        if gamma != self._current_ramp_gamma:
            for exponent, scalar in enumerate(self._discount_scalars):
                scalar.fill_(gamma**exponent)
            self._current_ramp_gamma = gamma

    def _wall_clock_step_for_scheduler(self, scheduler: Any) -> float | None:
        if self._wall_clock_progress is None:
            return None
        base_u = float(
            self._wall_clock_total_updates
            if self._wall_clock_total_updates is not None
            else self._lr_decay_steps
        )
        v_critic = self._wall_clock_progress * base_u
        if scheduler is self.actor_scheduler or scheduler is self.temperature_scheduler:
            return v_critic / float(self.actor_update_every)
        return v_critic

    def set_wall_clock_progress(
        self,
        progress: float | None,
        *,
        total_updates: int | None = None,
        refresh_tensors: bool = False,
    ) -> None:
        """Drive LR, entropy anneal, and gamma_ramp from normalized wall-clock progress in [0, 1]."""
        if progress is None:
            self._wall_clock_progress = None
            return
        p = float(progress)
        if not math.isfinite(p):
            raise ValueError(f"wall_clock progress must be finite, got {progress!r}")
        p = min(1.0, max(0.0, p))
        self._wall_clock_progress = p
        if total_updates is not None:
            self._wall_clock_total_updates = int(total_updates)
        if refresh_tensors:
            base_u = float(
                self._wall_clock_total_updates
                if self._wall_clock_total_updates is not None
                else self._lr_decay_steps
            )
            if self.target_entropy_anneal is not None:
                self._refresh_target_entropy_anneal(log=False)
            if self.gamma_ramp is not None:
                self.update_gamma_for_iteration(p * base_u)
            for opt, sched in (
                (self.critic_optimizer, self.critic_scheduler),
                (self.actor_optimizer, self.actor_scheduler),
                (self.temperature_optimizer, self.temperature_scheduler),
            ):
                wc_step = self._wall_clock_step_for_scheduler(sched)
                if wc_step is not None:
                    lr = self._lr_for_scheduler_step(sched, wc_step)
                    for group in opt.param_groups:
                        ratio = float(group.get("lr_ratio", 1.0))
                        group["lr"] = float(lr) * ratio

    # -- compile runtime ---------------------------------------------------

    def _compile_training_methods(self) -> None:
        compile_fn = get_torch_compile_for_device(self.device, warn=True)
        if compile_fn is None:
            return
        if self._compile_full_update_cycle:
            if self.compile_options or self.compile_actor_inference:
                raise ValueError(
                    "Explicit compile options/inference require whole-cycle CUDA graphs disabled"
                )
            compile_kwargs: dict[str, Any] = {
                "dynamic": False,
                "mode": "max-autotune-no-cudagraphs",
            }
        elif self.use_learner_cuda_graph:
            compile_kwargs = {
                "dynamic": False,
                "options": {**self.compile_options, "triton.cudagraphs": False},
            }
        else:
            compile_kwargs = {
                "dynamic": False,
                "options": {"triton.cudagraphs": True, **self.compile_options},
            }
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
        """Actor objective with diagnostics-only auxiliary losses detached."""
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
        in_graph_or_cycle = getattr(self, "_capture_update_cycle", False) or getattr(
            self, "_in_update_cycle", False
        )
        if not in_graph_or_cycle:
            if self.target_entropy_anneal is not None:
                self._refresh_target_entropy_anneal(log=True)
            if self.vector_c51 is not None:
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
        if self._min_log_temp is not None:
            with torch.no_grad():
                self.temperature.log_temp.clamp_(min=self._min_log_temp)
        pending = self._pending_actor_metric_values
        names = self._aux_loss_names or ()
        if not read_metrics and pending is not None and names:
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
        if self._wall_clock_progress is not None:
            base_u = float(
                self._wall_clock_total_updates
                if self._wall_clock_total_updates is not None
                else self._lr_decay_steps
            )
            step_val: int | float = self._wall_clock_progress * base_u
            should_log = actor_updates == 0 or actor_updates % 5000 == 0
        else:
            step_val = actor_updates * self.actor_update_every
            should_log = step_val in (0, spec["start"], spec["end"]) or step_val % 5000 == 0
        if "initial" not in spec:
            spec["initial"] = float(self.target_entropy)
        frac = min(1.0, max(0.0, (float(step_val) - spec["start"]) / (spec["end"] - spec["start"])))
        value = float(spec["initial"]) + frac * (float(spec["final"]) - float(spec["initial"]))
        self.target_entropy = value
        if self._target_entropy_tensor is not None:
            self._target_entropy_tensor.fill_(value)
        if log and should_log:
            suffix = (
                f" wc_step={step_val:.1f}"
                if self._wall_clock_progress is not None
                else (f" step={step_val}" if self.actor_update_every > 1 else "")
            )
            print(
                f"[EntropyAnneal] actor_updates={actor_updates} target_entropy={value:.6g}{suffix}",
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

    def _lr_for_scheduler_step(self, scheduler: Any, step: int | float) -> float:
        if scheduler is self.temperature_scheduler and getattr(self, "_temp_lr_explicit", False):
            return float(self._temp_lr_peak) * float(self._temp_lr_schedule_fn(step))
        scale = float(getattr(self, "_critic_lr_scale", 1.0)) if scheduler is self.critic_scheduler else 1.0
        return scale * float(self._lr_peak) * float(self._lr_fn_for_scheduler(scheduler)(step))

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
            wc_step = self._wall_clock_step_for_scheduler(scheduler)
            step: int | float = wc_step if wc_step is not None else (scheduler.last_epoch + offset)
            lr = self._lr_for_scheduler_step(scheduler, step)
            tensor.fill_(float(lr))

    def _fill_update_cycle_lr_specs(self, *, zero: bool) -> None:
        self._fill_lr_specs(self._update_cycle_lr_specs, zero=zero)

    def _stage_update_cycle_lr(self, optimizer: torch.optim.Optimizer) -> None:
        """Bind preallocated LR tensor during CUDA-graph capture, supporting multi-group Muon."""
        if not self._capture_update_cycle:
            return
        if hasattr(optimizer, "stage_lr_tensor"):
            cursor = self._update_cycle_lr_cursors.get(id(optimizer), 0)
            specs = [spec for spec in self._update_cycle_lr_specs if spec[0] is optimizer]
            if cursor >= len(specs):
                raise RuntimeError("FlashSAC update-cycle LR staging exhausted")
            optimizer.stage_lr_tensor(specs[cursor][2])
            self._update_cycle_lr_cursors[id(optimizer)] = cursor + 1
            return
        super()._stage_update_cycle_lr(optimizer)

    @staticmethod
    def _restore_optimizer_groups(
        optimizers: tuple[torch.optim.Optimizer, ...],
        saved_groups: Sequence[dict[str, Any]],
    ) -> None:
        FlashSACLearner._restore_optimizer_groups(optimizers, saved_groups)
        for optimizer in optimizers:
            if hasattr(optimizer, "clear_staged_lr"):
                optimizer.clear_staged_lr()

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
        saved_target_entropy = float(self.target_entropy)
        saved_target_entropy_tensor = (
            self._target_entropy_tensor.detach().clone()
            if self._target_entropy_tensor is not None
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
        saved_actor_skip_streak = self._actor_skip_streak.detach().clone()
        saved_actor_skipped_total = self._actor_skipped_total.detach().clone()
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
            self.target_entropy = saved_target_entropy
            if saved_target_entropy_tensor is not None and self._target_entropy_tensor is not None:
                self._target_entropy_tensor.copy_(saved_target_entropy_tensor)
            if saved_vec_foot is not None and self._vec_c51_foot_arm_weight is not None:
                self._vec_c51_foot_arm_weight.copy_(saved_vec_foot)
            if saved_vec_root is not None and self._vec_c51_root_arm_weight is not None:
                self._vec_c51_root_arm_weight.copy_(saved_vec_root)
            if saved_ema is not None:
                self.actor_ema.load_state_dict(saved_ema)
            self._optimizer_found_inf.copy_(saved_found_inf)
            self._actor_skip_streak.copy_(saved_actor_skip_streak)
            self._actor_skipped_total.copy_(saved_actor_skipped_total)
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
            and not isinstance(self.gamma, torch.Tensor)
        ):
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
            and self._update_cycle_graph_cache_key
            == self._update_cycle_graph_key(large_batch, **kwargs)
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
        saved_target_entropy = float(self.target_entropy)
        saved_target_entropy_tensor = (
            self._target_entropy_tensor.detach().clone()
            if self._target_entropy_tensor is not None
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
        saved_actor_skip_streak = self._actor_skip_streak.detach().clone()
        saved_actor_skipped_total = self._actor_skipped_total.detach().clone()
        try:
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
            self.target_entropy = saved_target_entropy
            if saved_target_entropy_tensor is not None and self._target_entropy_tensor is not None:
                self._target_entropy_tensor.copy_(saved_target_entropy_tensor)
            if saved_vec_foot is not None and self._vec_c51_foot_arm_weight is not None:
                self._vec_c51_foot_arm_weight.copy_(saved_vec_foot)
            if saved_vec_root is not None and self._vec_c51_root_arm_weight is not None:
                self._vec_c51_root_arm_weight.copy_(saved_vec_root)
            self._aux_loss_names = saved_aux_names
            self._actor_skip_streak.copy_(saved_actor_skip_streak)
            self._actor_skipped_total.copy_(saved_actor_skipped_total)
            self._last_actor_aux_losses = {}
            self._c51_per_cycle_slot = 0

    def actor_skip_stats(self) -> tuple[int, int]:
        """Return ``(actor_skip_streak, actor_skipped_total)`` reflecting actual skipped actor steps."""
        return int(self._actor_skip_streak.item()), int(self._actor_skipped_total.item())

    def _arm_optimizer_finite_gate(
        self,
        optimizer: torch.optim.Optimizer,
        loss: torch.Tensor,
    ) -> None:
        super()._arm_optimizer_finite_gate(optimizer, loss)
        from .muon import HybridMuonAdamW

        is_critic_muon = optimizer is getattr(self, "critic_optimizer", None) and isinstance(
            optimizer, HybridMuonAdamW
        )
        if self._host_finite_checks or self._device_type != "cuda":
            if is_critic_muon:
                loss_ok = bool(torch.isfinite(loss.detach()).all().item())
                grads_ok = loss_ok and all(
                    bool(torch.isfinite(p.grad.detach()).all().item())
                    for group in optimizer.param_groups
                    for p in group["params"]
                    if p.grad is not None
                )
                self._optimizer_found_inf.fill_(0.0 if grads_ok else 1.0)
                self._critic_update_finite.fill_(1 if grads_ok else 0)
                setattr(optimizer, "grad_scale", self._optimizer_grad_scale)
                setattr(optimizer, "found_inf", self._optimizer_found_inf)
            return
        is_actor = optimizer is getattr(self, "actor_optimizer", None)
        if (is_actor or is_critic_muon) and self._gradient_sync is None:
            gradients = [
                p.grad
                for group in optimizer.param_groups
                for p in group["params"]
                if p.grad is not None
            ]
            if gradients:
                if gradients[0].is_cuda:
                    torch._amp_foreach_non_finite_check_and_unscale_(
                        gradients,
                        self._optimizer_found_inf,
                        self._optimizer_grad_scale,
                    )
                else:
                    all_finite = torch.ones(
                        (), device=self._optimizer_found_inf.device, dtype=torch.bool
                    )
                    for g in gradients:
                        all_finite = all_finite & torch.isfinite(g).all()
                    self._optimizer_found_inf.copy_(
                        torch.where(
                            all_finite,
                            self._optimizer_found_inf,
                            torch.ones_like(self._optimizer_found_inf),
                        )
                    )
            if is_critic_muon:
                self._critic_update_finite.copy_(
                    torch.logical_not(self._optimizer_found_inf.detach())
                )

    def _normalize_critic_parameters_if_not_skipped(
        self,
        raw_normalize: Any,
        skipped_t: torch.Tensor,
    ) -> None:
        """Normalize critic parameters only when the critic Muon step was not skipped."""
        if not self._capture_update_cycle:
            if not bool(skipped_t.detach().item()):
                raw_normalize()
            return
        from .fast_learner_ops import SonicRowRenormalizer

        if isinstance(raw_normalize, SonicRowRenormalizer) and raw_normalize.supports_skip_flag:
            raw_normalize(skip_flag=skipped_t)
            return
        saved = [p.detach().clone() for p in self.critic.parameters()]
        raw_normalize()
        with torch.no_grad():
            for p, prev in zip(self.critic.parameters(), saved, strict=True):
                p.copy_(torch.where(skipped_t, prev, p))

    def _normalize_actor_parameters_if_not_skipped(self, skipped_t: torch.Tensor) -> None:
        """Normalize actor parameters only when the actor step was not skipped."""
        if not self._capture_update_cycle:
            if not bool(skipped_t.detach().item()):
                cast(Any, self.actor).normalize_parameters()
            return
        from .fast_learner_ops import SonicRowRenormalizer

        normalize = getattr(self.actor, "normalize_parameters", None)
        if isinstance(normalize, SonicRowRenormalizer) and normalize.supports_skip_flag:
            normalize(skip_flag=skipped_t)
            return
        saved = [p.detach().clone() for p in self.actor.parameters()]
        cast(Any, self.actor).normalize_parameters()
        with torch.no_grad():
            for p, prev in zip(self.actor.parameters(), saved, strict=True):
                p.copy_(torch.where(skipped_t, prev, p))

    def _update_actor(
        self,
        batch: dict[str, torch.Tensor],
        *,
        read_metrics: bool = True,
    ) -> dict[str, float]:
        obs = batch["obs"].to(self.device)
        next_obs = batch["next_obs"].to(self.device)
        expert_actions = batch["actions"].to(self.device)
        critic_obs = batch["critic"].to(self.device)

        obs = self._maybe_normalize_obs(obs, update=False)
        next_obs = self._maybe_normalize_obs(next_obs, update=False)

        self._pending_actor_metric_values = None
        actor_loss, entropy, aux_losses = self._full_actor_objective(
            obs,
            next_obs,
            expert_actions,
            critic_obs,
        )
        aux_names = tuple(sorted(aux_losses))
        if self._aux_loss_names is None:
            self._aux_loss_names = aux_names
        elif aux_names != self._aux_loss_names:
            raise RuntimeError(
                "FlashSAC actor auxiliary loss names changed between updates: "
                f"expected {self._aux_loss_names}, got {aux_names}. Auxiliary "
                "losses must be structurally stable across training."
            )

        actor_step_executed = False
        self._zero_optimizer_gradients(self.actor_optimizer)
        if self._finite_check_ok(actor_loss, read_metrics):
            if self.scaler is not None:
                self.scaler.scale(actor_loss).backward()
                self._sync_loss_gradients(self.actor.parameters(), actor_loss)
                self.scaler.unscale_(self.actor_optimizer)
                prev_scale = self.scaler.get_scale()
                self.scaler.step(self.actor_optimizer)
                self.scaler.update()
                if self.scaler.get_scale() < prev_scale:
                    self._actor_skip_streak.add_(1)
                    self._actor_skipped_total.add_(1)
                else:
                    self._actor_skip_streak.zero_()
                    actor_step_executed = True
            else:
                actor_loss.backward(inputs=list(self.actor.parameters()))
                self._sync_loss_gradients(self.actor.parameters(), actor_loss)
                if self._host_finite_checks or self._device_type != "cuda":
                    loss_ok = bool(torch.isfinite(actor_loss.detach()).all().item())
                    grads_ok = loss_ok and all(
                        bool(torch.isfinite(p.grad.detach()).all().item())
                        for group in self.actor_optimizer.param_groups
                        for p in group["params"]
                        if p.grad is not None
                    )
                    if grads_ok:
                        self._stage_update_cycle_lr(self.actor_optimizer)
                        self.actor_optimizer.step()
                        self._actor_skip_streak.zero_()
                        actor_step_executed = True
                    else:
                        self._zero_optimizer_gradients(self.actor_optimizer)
                        self._actor_skip_streak.add_(1)
                        self._actor_skipped_total.add_(1)
                else:
                    self._arm_optimizer_finite_gate(self.actor_optimizer, actor_loss)
                    self._stage_update_cycle_lr(self.actor_optimizer)
                    self.actor_optimizer.step()
                    skipped_t = self._optimizer_found_inf > 0
                    self._actor_skip_streak.copy_(
                        torch.where(
                            skipped_t,
                            self._actor_skip_streak + self._one_i64,
                            self._zero_i64,
                        )
                    )
                    self._actor_skipped_total.add_(skipped_t.to(torch.int64))
                    self._normalize_actor_parameters_if_not_skipped(skipped_t)
                    actor_step_executed = False
        else:
            self._actor_skip_streak.add_(1)
            self._actor_skipped_total.add_(1)
        if not self._capture_update_cycle:
            self.actor_scheduler.step()
        if actor_step_executed:
            cast(Any, self.actor).normalize_parameters()

        temp_value = self.temperature()
        temp_loss = temp_value * (entropy - self.target_entropy)
        self._zero_optimizer_gradients(self.temperature_optimizer)
        if self._finite_check_ok(temp_loss, read_metrics):
            temp_loss.backward(inputs=list(self.temperature.parameters()))
            self._sync_loss_gradients(self.temperature.parameters(), temp_loss)
            self._arm_optimizer_finite_gate(self.temperature_optimizer, temp_loss)
            self._stage_update_cycle_lr(self.temperature_optimizer)
            self.temperature_optimizer.step()
        if self._min_log_temp is not None:
            with torch.no_grad():
                self.temperature.log_temp.clamp_(min=self._min_log_temp)
        if not self._capture_update_cycle:
            self.temperature_scheduler.step()

        post_update_temperature = self.temperature()
        actor_metric_tensors = (actor_loss, entropy, post_update_temperature, temp_loss)
        if not read_metrics:
            self._pending_actor_metric_values = torch.stack(
                [tensor.detach().reshape(()) for tensor in actor_metric_tensors]
            )
            return {}
        aux_metric_names = tuple(f"Loss/aux_{name}" for name in aux_names)
        aux_metric_tensors = tuple(aux_losses[name] for name in aux_names)
        return self._read_metric_tensors(
            (
                "Loss/actor",
                "Loss/entropy",
                "Policy/temperature",
                "Loss/temperature",
                *aux_metric_names,
            ),
            (*actor_metric_tensors, *aux_metric_tensors),
        )

    def update_cycle(self, large_batch: dict[str, torch.Tensor], **kwargs: Any) -> None:
        if self._c51_per_enabled:
            self._c51_per_cycle_slot = 0
        count = int(self.critic_scheduler.last_epoch)
        if self.actor_update_every == 1:
            if self.target_entropy_anneal is not None:
                self._refresh_target_entropy_anneal(log=True)
            if self.vector_c51 is not None:
                refresh_vector_c51_causal_mask(self, log=True)
            self._in_update_cycle = True
            try:
                super().update_cycle(large_batch, **kwargs)
            finally:
                self._in_update_cycle = False
            updates_per_step = int(kwargs.get("updates_per_step", 1))
            if self._update_cycle_graph is not None and not self._update_cycle_capture_failed:
                self._update_cycle_replay_submitted = True
                if self.actor_ema.half_lives:
                    policy_frequency = int(kwargs.get("policy_frequency", 1))
                    self.actor_ema.updates += len(range(0, updates_per_step, policy_frequency))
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
        include_actor = (completed_cycles + 1) % self.actor_update_every == 0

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

    def get_state_dict(self) -> dict[str, Any]:
        state = super().get_state_dict()
        state["actor_ema"] = self.actor_ema.state_dict()
        return state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        super().load_state_dict(state_dict)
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
    """Expose UniLab's learner parameters plus FlashMimic's keyword-only options."""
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
