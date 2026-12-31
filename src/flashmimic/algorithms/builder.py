"""FlashSAC learner configuration helpers (Vector-C51, critic expansion, reward scaling, optimizer options)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from omegaconf import DictConfig

from .flashsac_learner import SonicFlashSACLearner


def _algo_param(algo_cfg: DictConfig | Mapping[str, Any], name: str, default: Any) -> Any:
    params = algo_cfg.get("algo_params", {})
    if name in params:
        return params[name]
    return algo_cfg.get(name, default)


def apply_configured_critic_expansion(
    learner: SonicFlashSACLearner, algo_cfg: DictConfig | Mapping[str, Any]
) -> None:
    """Apply configured LR schedules, critic width expansion, and 4-channel Vector-C51 heads."""
    actor_lr_decay = _algo_param(algo_cfg, "actor_lr_decay_steps", None)
    actor_lr_warmup = _algo_param(algo_cfg, "actor_lr_warmup_steps", None)
    if (
        (actor_lr_decay is not None or actor_lr_warmup is not None)
        and hasattr(learner, "configure_actor_lr_schedule")
        and getattr(learner, "_actor_lr_explicit", False) is False
    ):
        learner.configure_actor_lr_schedule(
            decay_steps=actor_lr_decay,
            warmup_steps=actor_lr_warmup,
        )
    temp_lr = _algo_param(algo_cfg, "temperature_lr", None)
    temp_lr_end = _algo_param(algo_cfg, "temperature_lr_end", None)
    if (
        (temp_lr is not None or temp_lr_end is not None)
        and hasattr(learner, "configure_temperature_lr_schedule")
        and getattr(learner, "_temp_lr_explicit", False) is False
    ):
        learner.configure_temperature_lr_schedule(
            temperature_lr=temp_lr,
            temperature_lr_end=temp_lr_end,
        )
    from .equiv_critic import (
        apply_critic_split_first_layer,
        apply_equivariant_critic,
        resolve_critic_reflection_tables,
    )
    from .value_heads import apply_critic_expansion

    expansion = _algo_param(algo_cfg, "critic_expansion", 4)
    equiv_mode = str(_algo_param(algo_cfg, "critic_equivariant_mode", "none") or "none").strip().lower()
    split_first = bool(_algo_param(algo_cfg, "critic_split_first_layer", False))
    if equiv_mode != "none":
        c_perm, c_sign, a_perm, a_sign = resolve_critic_reflection_tables(
            algo_cfg,
            critic_obs_dim=int(learner.critic_obs_dim),
            action_dim=int(learner.action_dim),
            spec=getattr(learner, "robot_spec", None),
        )
        apply_equivariant_critic(
            learner,
            mode=equiv_mode,
            expansion=int(4 if expansion is None else expansion),
            obs_perm=c_perm,
            obs_sign=c_sign,
            act_perm=a_perm,
            act_sign=a_sign,
        )
    else:
        apply_critic_expansion(learner, expansion)
        if split_first:
            apply_critic_split_first_layer(learner)
    vec_spec = _algo_param(algo_cfg, "vector_c51", None)
    if vec_spec is not None:
        from omegaconf import OmegaConf

        from .vector_c51 import apply_vector_c51

        plain_spec = (
            OmegaConf.to_container(vec_spec, resolve=True)
            if isinstance(vec_spec, DictConfig)
            else vec_spec
        )
        apply_vector_c51(learner, plain_spec, robot_spec=getattr(learner, "robot_spec", None))


def apply_fixed_reward_denominator(learner: Any, value: Any) -> None:
    """Divide critic-target rewards by a fixed positive constant.

    ``None`` keeps UniLab's running denominator. Running statistics still
    update and log; only ``reward_normalizer.normalize`` is replaced.
    """
    if value is None:
        return
    import torch

    value = float(value)
    if not value > 0.0 or value != value or value == float("inf"):
        raise ValueError("reward_denominator_fixed must be a positive finite number")
    normalizer = getattr(learner, "reward_normalizer", None)
    if normalizer is None or getattr(learner, "reward_groups", None):
        raise ValueError("reward_denominator_fixed needs the single-channel reward normalizer")
    denominator = torch.tensor(value, device=learner.device, dtype=torch.float32)
    normalizer.normalize = lambda rewards: rewards / denominator
    learner.reward_denominator_fixed = value
    learner._reward_denominator_tensor = denominator


def apply_fastsac_paper_options(
    learner: Any,
    *,
    optimizer_betas: Any = None,
    optimizer_weight_decay: Any = None,
    temperature_weight_decay: Any = None,
    actor_log_std_bounds: Any = None,
    q_aggregation: Any = None,
    critic_target_reduction: Any = None,
) -> None:
    """Apply FastSAC (arXiv 2512.01996) optimizer and critic-target reduction settings.

    Must run right after learner construction, before the first compiled forward or optimizer step.
    """
    if optimizer_betas is not None:
        betas = tuple(float(x) for x in optimizer_betas)
        if len(betas) != 2 or not all(0.0 <= x < 1.0 for x in betas):
            raise ValueError("optimizer_betas must be two numbers in [0, 1)")
    else:
        betas = None
    groups = {
        "actor_optimizer": optimizer_weight_decay,
        "critic_optimizer": optimizer_weight_decay,
        "temperature_optimizer": temperature_weight_decay,
    }
    for name, decay in groups.items():
        optimizer = getattr(learner, name)
        for group in optimizer.param_groups:
            if betas is not None:
                group["betas"] = betas
            if decay is not None:
                if not float(decay) >= 0.0:
                    raise ValueError(f"{name} weight decay must be >= 0")
                group["weight_decay"] = float(decay)
                group["decoupled_weight_decay"] = True
    if actor_log_std_bounds is not None:
        low, high = (float(x) for x in actor_log_std_bounds)
        if not low < high:
            raise ValueError("actor_log_std_bounds must be [min, max] with min < max")
        heads = [
            m
            for m in learner.actor.modules()
            if hasattr(m, "log_std_min") and hasattr(m, "log_std_max")
        ]
        if len(heads) != 1:
            raise ValueError(f"expected one actor log-std head, found {len(heads)}")
        heads[0].log_std_min, heads[0].log_std_max = low, high
    if q_aggregation is not None:
        if q_aggregation not in ("min", "mean"):
            raise ValueError("q_aggregation must be 'min' or 'mean'")
        learner.q_aggregation = q_aggregation
    if critic_target_reduction is not None:
        if critic_target_reduction not in ("min", "mean"):
            raise ValueError("critic_target_reduction must be 'min' or 'mean'")
        learner.critic_target_reduction = critic_target_reduction
    if learner.q_aggregation == "mean" and learner.critic_target_reduction != "min":
        raise ValueError(
            "q_aggregation='mean' already trains each critic on its own target; "
            "critic_target_reduction must stay 'min'"
        )
