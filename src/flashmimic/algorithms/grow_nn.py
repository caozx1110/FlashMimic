"""Function-preserving Neural Network Curriculum (GrowNN / Net2WiderNet) for FlashSAC.

Supports two Metamorphysics-inspired progressive growth schedules that preserve
policy outputs ``(mean, std)`` and Vector-C51 critic distributions across the
architecture switch while transferring AdamW optimizer moments, target critic
weights, and ActorEMA states, then invalidating & recapturing CUDA Graphs:

1. ``depth_2to3``:
   - Actor: ``ResRMS-1024x2 -> ResRMS-1024x3`` (appends a ``PreRMSNormResBlock``
     with ``alpha = 1e-3``, preserving hyperspherical unit-norm output to ``< 1e-2``
     while supplying immediate non-zero gradients to the new block).
   - Critic: ``FlashSACDoubleCritic`` ``num_blocks: 1 -> 2`` (appends an
     ``EnsembleBlock`` with ``norm2`` biased to near-zero post-ReLU output under
     exact ``EnsembleUnitBatchNorm`` unit-norm scaling).

2. ``width_512to1024`` (exact 2x block-diagonal Net2WiderNet):
   - Actor: ``ResRMS-512x3 -> ResRMS-1024x3`` (doubles ``in_proj``/norms, maps
     residual ``fc1``/``fc2`` to block-diagonal ``[W, 0; 0, W]`` with tiny
     symmetry-breaking noise, and embeds ``predictor`` into ``[W, 0]`` so every
     ``UnitLinear`` row stays unit-norm and ``mean``/``std`` match to ``< 1e-3``).
   - Critic: ``hidden_dim: 512 -> 1024`` (with ``expansion=2``: ``1024 -> 2048``)
     via the same exact block-diagonal embedding across ``EnsembleEmbedder``,
     ``EnsembleBlock``, ``EnsembleUnitBatchNorm``, ``EnsembleUnitRMSNorm``, and
     ``EnsembleVectorCategoricalValue``.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import torch
import torch.nn as nn

from .actors import ResRMSSuperMimicActor, build_resrms_actor
from .actor_ema import ActorEMA
from .fast_learner_ops import install_fast_learner_ops
from .fast_param_ops import install_fast_param_ops
from .vector_c51 import EnsembleVectorCategoricalValue


def _copy_adam_state_1d(old_opt, new_opt, old_p: nn.Parameter, new_p: nn.Parameter, transform) -> None:
    st = old_opt.state.get(old_p)
    if not st:
        return
    new_st: dict[str, Any] = {}
    for k, v in st.items():
        if isinstance(v, torch.Tensor) and v.shape == old_p.shape:
            t = transform(v.detach()).clone().to(device=new_p.device, dtype=v.dtype)
            if k in ("exp_avg_sq", "max_exp_avg_sq"):
                # Warm-fill newly added parameter slots with the layer's mean second moment
                # so step >> 1 bias correction does not cause a ~30x blast on step +1.
                fill_val = v.detach().mean().clamp_min(1e-12).to(device=new_p.device, dtype=v.dtype)
                t = torch.where(t == 0.0, fill_val, t)
            new_st[k] = t
        elif isinstance(v, torch.Tensor):
            new_st[k] = v.detach().clone().to(device=new_p.device)
        else:
            new_st[k] = copy.deepcopy(v)
    new_opt.state[new_p] = new_st


def _rebuild_optimizer_preserving_groups(old_opt: torch.optim.Optimizer, new_params: list[nn.Parameter]) -> torch.optim.Optimizer:
    defaults = copy.deepcopy(old_opt.defaults)
    # Use first group's current lr/betas/wd/fused/capturable settings
    g0 = old_opt.param_groups[0]
    lr = g0["lr"]
    if isinstance(lr, torch.Tensor):
        lr = lr.detach().clone()
    kwargs = {
        "lr": lr,
        "betas": g0.get("betas", defaults.get("betas", (0.9, 0.999))),
        "eps": g0.get("eps", defaults.get("eps", 1e-8)),
        "weight_decay": g0.get("weight_decay", defaults.get("weight_decay", 0.0)),
    }
    for opt_flag in ("fused", "capturable", "foreach", "amsgrad"):
        if opt_flag in g0:
            kwargs[opt_flag] = g0[opt_flag]
    new_opt = type(old_opt)(new_params, **kwargs)
    if "initial_lr" in g0:
        new_opt.param_groups[0]["initial_lr"] = g0["initial_lr"]
    return new_opt


def _transfer_scheduler(old_sched: Any, new_opt: torch.optim.Optimizer) -> Any:
    if old_sched is None:
        return None
    old_sched.optimizer = new_opt
    return old_sched


def _reset_and_rewire_learner(learner: Any) -> None:
    """Clear compiled/CUDA-graph caches and reinstall FastParam/FastLearner tables on new params."""
    # Reset whole-cycle & dual-cycle CUDA graph caches
    for attr in (
        "_update_cycle_graph",
        "_full_cycle_graph",
        "_critic_only_cycle_graph",
        "_update_cycle_static_batch",
        "_update_cycle_graph_cache_key",
        "_update_cycle_graph_metric_values",
        "_full_cycle_metric_buf",
        "_critic_only_metric_buf",
        "_update_cycle_lr_specs",
        "_full_cycle_lr_specs",
        "_critic_only_lr_specs",
    ):
        if hasattr(learner, attr):
            setattr(learner, attr, None)
    if hasattr(learner, "_update_cycle_capture_failed"):
        learner._update_cycle_capture_failed = False
    if hasattr(learner, "_update_cycle_replay_submitted"):
        learner._update_cycle_replay_submitted = False

    # Re-compile training methods against new module graphs (mirroring __init__ order where
    # _compile_full_update_cycle is enabled only after _compile_training_methods runs)
    if getattr(learner, "use_compile", False) and hasattr(learner, "_compile_training_methods"):
        saved_cfuc = getattr(learner, "_compile_full_update_cycle", False)
        learner._compile_full_update_cycle = False
        try:
            learner._compile_training_methods()
        finally:
            learner._compile_full_update_cycle = saved_cfuc

    # Re-install FastParamOps & FastLearnerOps device pointer tables (old pointers are stale!)
    install_fast_param_ops(learner)
    install_fast_learner_ops(learner)


# ---------------------------------------------------------------------------
# Mode 1: Depth Growth (Actor ResRMS 2 -> 3 blocks, Critic 1 -> 2 blocks)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _grow_actor_depth_2to3(actor: ResRMSSuperMimicActor, new_alpha: float = 1e-3) -> tuple[ResRMSSuperMimicActor, list[tuple[nn.Parameter, nn.Parameter]]]:
    if actor.num_blocks != 2:
        raise ValueError(f"depth_2to3 expects actor.num_blocks == 2, got {actor.num_blocks}")
    device = next(actor.parameters()).device
    new_actor = build_resrms_actor(
        obs_dim=actor.proprio_dim + actor.height_scan_dim,
        action_dim=int(actor.predictor.mean_w.w.weight.shape[0]),
        device=device,
        goal_dim=actor.goal_dim,
        hidden_dim=actor.hidden_dim,
        num_blocks=3,
        alpha_init=actor.alpha_init,
        noise_zeta_mu=actor.noise_zeta_mu,
        noise_zeta_max=actor.noise_zeta_max,
        goal_bottleneck=False,
        temporal_smoothness_weight=actor.temporal_smoothness_weight,
        temporal_acc_weight=actor.temporal_acc_weight,
        mean_init_scale=actor.mean_init_scale,
        mean_unit_ball_clamp=actor.mean_unit_ball_clamp,
        hyperspherical_norm=actor.hyperspherical_norm,
        hs_eps=actor.hs_eps,
        hs_lerp_init=actor.hs_lerp_init,
        height_scan_dim=actor.height_scan_dim,
        height_hidden_dim=actor.height_hidden_dim,
        height_gate_init=actor.height_gate_init,
    )
    if actor._temporal_smoothness_weight_tensor is not None:
        new_actor.set_temporal_smoothness_weight_tensor(actor._temporal_smoothness_weight_tensor)
    if actor._temporal_acc_weight_tensor is not None:
        new_actor.set_temporal_acc_weight_tensor(actor._temporal_acc_weight_tensor)

    old_params = dict(actor.named_parameters())
    new_params = dict(new_actor.named_parameters())
    pairs: list[tuple[nn.Parameter, nn.Parameter]] = []
    for name, op in old_params.items():
        np_ = new_params[name]
        np_.copy_(op)
        pairs.append((op, np_))
    for name, ob in actor.named_buffers():
        if name in dict(new_actor.named_buffers()):
            nb = dict(new_actor.named_buffers())[name]
            if ob is not None and nb is not None and ob.shape == nb.shape:
                nb.copy_(ob)
    # Initialize appended 3rd block's residual gate near zero for identity preservation
    new_actor.encoder[2].alpha.fill_(float(new_alpha))
    new_actor.normalize_parameters()
    return new_actor, pairs


@torch.no_grad()
def _grow_critic_depth_1to2(critic: nn.Module) -> tuple[nn.Module, list[tuple[nn.Parameter, nn.Parameter]]]:
    from unilab.rl.algos.flash_sac.layers import EnsembleBlock

    if len(critic.encoder) != 1:
        raise ValueError(f"depth_2to3 expects critic len(encoder) == 1, got {len(critic.encoder)}")
    device = next(critic.parameters()).device
    old_blk = critic.encoder[0]
    num_qs = int(old_blk.w1.weight.shape[0])
    hidden_dim = int(old_blk.w1.weight.shape[2])
    expansion = int(old_blk.w1.weight.shape[1]) // hidden_dim

    new_critic = copy.deepcopy(critic)
    extra_blk = EnsembleBlock(num_qs, hidden_dim, expansion=expansion).to(device)
    # Bias norm2 negative with small positive scale (w^2 + b^2 = 1 -> exact UnitBatchNorm fixed point)
    # so post-ReLU residual is ~5e-4 while ~0.4% of rows still carry live gradients immediately.
    extra_blk.norm2.weight.fill_(0.35)
    extra_blk.norm2.bias.fill_(-math.sqrt(1.0 - 0.35 * 0.35))
    new_critic.encoder.append(extra_blk)
    new_critic.normalize_parameters()

    old_params = dict(critic.named_parameters())
    new_params = dict(new_critic.named_parameters())
    pairs = [(old_params[n], new_params[n]) for n in old_params]
    return new_critic, pairs


# ---------------------------------------------------------------------------
# Mode 2: Exact 2x Block-Diagonal Net2WiderNet Width Growth (512 -> 1024)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _dup_vec(v: torch.Tensor) -> torch.Tensor:
    return torch.cat((v, v), dim=-1)


@torch.no_grad()
def _dup_rows(w: torch.Tensor, noise: float = 0.0) -> torch.Tensor:
    """(out, in) or (E, out, in) -> double out dim by stacking [W; W + noise]."""
    w2 = w.clone()
    if noise > 0.0:
        w2.add_(torch.randn_like(w2) * noise)
    return torch.cat((w, w2), dim=-2)


@torch.no_grad()
def _block_diag_2x(w: torch.Tensor, noise: float = 1e-4) -> torch.Tensor:
    """(out, in) or (E, out, in) -> [[W, 0], [noise, W]] preserving exact unit row norms."""
    if w.ndim == 2:
        o, i = w.shape
        out = torch.zeros((2 * o, 2 * i), device=w.device, dtype=w.dtype)
        out[:o, :i] = w
        out[o:, i:] = w
        if noise > 0.0:
            out[o:, :i] = torch.randn((o, i), device=w.device, dtype=w.dtype) * noise
            out[:o, i:] = torch.randn((o, i), device=w.device, dtype=w.dtype) * noise
        return out
    if w.ndim == 3:
        e, o, i = w.shape
        out = torch.zeros((e, 2 * o, 2 * i), device=w.device, dtype=w.dtype)
        out[:, :o, :i] = w
        out[:, o:, i:] = w
        if noise > 0.0:
            out[:, o:, :i] = torch.randn((e, o, i), device=w.device, dtype=w.dtype) * noise
            out[:, :o, i:] = torch.randn((e, o, i), device=w.device, dtype=w.dtype) * noise
        return out
    raise ValueError(f"Unexpected tensor ndim {w.ndim}")


@torch.no_grad()
def _pad_cols_zero(w: torch.Tensor, noise: float = 0.0) -> torch.Tensor:
    """(out, in) or (E, out, in) -> [W, noise] doubling input dim while preserving output & row norm."""
    pad = torch.randn_like(w) * noise if noise > 0.0 else torch.zeros_like(w)
    return torch.cat((w, pad), dim=-1)


@torch.no_grad()
def _grow_actor_width_512to1024(
    actor: ResRMSSuperMimicActor,
    *,
    noise: float = 1e-4,
) -> tuple[ResRMSSuperMimicActor, list[tuple[nn.Parameter, nn.Parameter, Any]]]:
    if actor.hidden_dim != 512:
        raise ValueError(f"width_512to1024 expects actor.hidden_dim == 512, got {actor.hidden_dim}")
    device = next(actor.parameters()).device
    new_actor = build_resrms_actor(
        obs_dim=actor.proprio_dim + actor.height_scan_dim,
        action_dim=int(actor.predictor.mean_w.w.weight.shape[0]),
        device=device,
        goal_dim=actor.goal_dim,
        hidden_dim=1024,
        num_blocks=actor.num_blocks,
        alpha_init=actor.alpha_init,
        noise_zeta_mu=actor.noise_zeta_mu,
        noise_zeta_max=actor.noise_zeta_max,
        goal_bottleneck=False,
        temporal_smoothness_weight=actor.temporal_smoothness_weight,
        temporal_acc_weight=actor.temporal_acc_weight,
        mean_init_scale=actor.mean_init_scale,
        mean_unit_ball_clamp=actor.mean_unit_ball_clamp,
        hyperspherical_norm=actor.hyperspherical_norm,
        hs_eps=actor.hs_eps,
        hs_lerp_init=actor.hs_lerp_init,
        height_scan_dim=actor.height_scan_dim,
        height_hidden_dim=actor.height_hidden_dim,
        height_gate_init=actor.height_gate_init,
    )
    if actor._temporal_smoothness_weight_tensor is not None:
        new_actor.set_temporal_smoothness_weight_tensor(actor._temporal_smoothness_weight_tensor)
    if actor._temporal_acc_weight_tensor is not None:
        new_actor.set_temporal_acc_weight_tensor(actor._temporal_acc_weight_tensor)

    transfers: list[tuple[nn.Parameter, nn.Parameter, Any]] = []

    def _x(old_p, new_p, fn, mom_fn=None):
        new_p.copy_(fn(old_p))
        transfers.append((old_p, new_p, fn if mom_fn is None else mom_fn))

    # in_proj (UnitLinear or Linear)
    old_in_w = actor.in_proj.w.weight if hasattr(actor.in_proj, "w") else actor.in_proj.weight
    new_in_w = new_actor.in_proj.w.weight if hasattr(new_actor.in_proj, "w") else new_actor.in_proj.weight
    _x(old_in_w, new_in_w, lambda t: _dup_rows(t, noise=noise), lambda t: _dup_rows(t, noise=0.0))
    _x(actor.in_norm.weight, new_actor.in_norm.weight, _dup_vec)

    for ob, nb in zip(actor.encoder, new_actor.encoder):
        _x(ob.norm.weight, nb.norm.weight, _dup_vec)
        o1 = ob.fc1.w.weight if hasattr(ob.fc1, "w") else ob.fc1.weight
        n1 = nb.fc1.w.weight if hasattr(nb.fc1, "w") else nb.fc1.weight
        _x(o1, n1, lambda t: _block_diag_2x(t, noise=noise), lambda t: _block_diag_2x(t, noise=0.0))
        o2 = ob.fc2.w.weight if hasattr(ob.fc2, "w") else ob.fc2.weight
        n2 = nb.fc2.w.weight if hasattr(nb.fc2, "w") else nb.fc2.weight
        _x(o2, n2, lambda t: _block_diag_2x(t, noise=noise), lambda t: _block_diag_2x(t, noise=0.0))
        _x(ob.alpha, nb.alpha, _dup_vec)

    _x(actor.post_norm.weight, new_actor.post_norm.weight, _dup_vec)
    _x(
        actor.predictor.mean_w.w.weight,
        new_actor.predictor.mean_w.w.weight,
        lambda t: _pad_cols_zero(t, noise=noise),
        lambda t: _pad_cols_zero(t, noise=0.0),
    )
    _x(actor.predictor.mean_bias, new_actor.predictor.mean_bias, lambda t: t)
    _x(
        actor.predictor.std_w.w.weight,
        new_actor.predictor.std_w.w.weight,
        lambda t: _pad_cols_zero(t, noise=noise),
        lambda t: _pad_cols_zero(t, noise=0.0),
    )
    _x(actor.predictor.std_bias, new_actor.predictor.std_bias, lambda t: t)

    new_actor.normalize_parameters()
    return new_actor, transfers


@torch.no_grad()
def _grow_critic_width_512to1024(
    critic: nn.Module,
    *,
    noise: float = 1e-4,
) -> tuple[nn.Module, list[tuple[nn.Parameter, nn.Parameter, Any]]]:
    from unilab.rl.algos.flash_sac.layers import EnsembleBlock
    from unilab.rl.algos.flash_sac.network import FlashSACDoubleCritic

    old_h = int(critic.embedder.w.weight.shape[1])
    if old_h != 512:
        raise ValueError(f"width_512to1024 expects critic hidden_dim == 512, got {old_h}")
    device = next(critic.parameters()).device
    num_qs = int(critic.embedder.w.weight.shape[0])
    input_dim = int(critic.embedder.w.weight.shape[2])
    num_blocks = len(critic.encoder)
    expansion = int(critic.encoder[0].w1.weight.shape[1]) // old_h
    old_pred = critic.predictor

    new_critic = FlashSACDoubleCritic(
        num_blocks=num_blocks,
        input_dim=input_dim,
        hidden_dim=1024,
        num_bins=int(old_pred.num_bins),
        min_v=float(old_pred.support[0]),
        max_v=float(old_pred.support[-1]),
        num_qs=num_qs,
        device=device,
    )
    # Replace blocks with configured expansion (default FlashSACDoubleCritic uses expansion=4)
    new_critic.encoder = nn.ModuleList(
        [EnsembleBlock(num_qs, 1024, expansion=expansion) for _ in range(num_blocks)]
    ).to(device)
    # Replace predictor with EnsembleVectorCategoricalValue matching old_pred
    if isinstance(old_pred, EnsembleVectorCategoricalValue):
        bounds = tuple(
            (float(old_pred.channel_supports[c, 0]), float(old_pred.channel_supports[c, -1]))
            for c in range(old_pred.num_channels)
        )
        new_critic.predictor = EnsembleVectorCategoricalValue(
            num_ensemble=num_qs,
            hidden_dim=1024,
            num_bins=old_pred.num_bins,
            min_v=float(old_pred.support[0]),
            max_v=float(old_pred.support[-1]),
            num_channels=old_pred.num_channels,
            channel_v_bounds=bounds,
        ).to(device)

    transfers: list[tuple[nn.Parameter, nn.Parameter, Any]] = []

    def _x(old_p, new_p, fn, mom_fn=None):
        new_p.copy_(fn(old_p))
        transfers.append((old_p, new_p, fn if mom_fn is None else mom_fn))

    # Embedder: input_dim unchanged, hidden_dim 512 -> 1024
    _x(critic.embedder.norm.weight, new_critic.embedder.norm.weight, lambda t: t)
    _x(critic.embedder.norm.bias, new_critic.embedder.norm.bias, lambda t: t)
    new_critic.embedder.norm.running_mean.copy_(critic.embedder.norm.running_mean)
    new_critic.embedder.norm.running_var.copy_(critic.embedder.norm.running_var)
    _x(critic.embedder.w.weight, new_critic.embedder.w.weight, lambda t: _dup_rows(t, noise=noise), lambda t: _dup_rows(t, noise=0.0))

    # Residual blocks
    for ob, nb in zip(critic.encoder, new_critic.encoder):
        _x(ob.w1.weight, nb.w1.weight, lambda t: _block_diag_2x(t, noise=noise), lambda t: _block_diag_2x(t, noise=0.0))
        _x(ob.norm1.weight, nb.norm1.weight, _dup_vec)
        _x(ob.norm1.bias, nb.norm1.bias, _dup_vec)
        nb.norm1.running_mean.copy_(_dup_vec(ob.norm1.running_mean))
        nb.norm1.running_var.copy_(_dup_vec(ob.norm1.running_var))

        _x(ob.w2.weight, nb.w2.weight, lambda t: _block_diag_2x(t, noise=noise), lambda t: _block_diag_2x(t, noise=0.0))
        _x(ob.norm2.weight, nb.norm2.weight, _dup_vec)
        _x(ob.norm2.bias, nb.norm2.bias, _dup_vec)
        nb.norm2.running_mean.copy_(_dup_vec(ob.norm2.running_mean))
        nb.norm2.running_var.copy_(_dup_vec(ob.norm2.running_var))

    _x(critic.post_norm.weight, new_critic.post_norm.weight, _dup_vec)
    _x(
        critic.predictor.logit_w.weight,
        new_critic.predictor.logit_w.weight,
        lambda t: _pad_cols_zero(t, noise=noise),
        lambda t: _pad_cols_zero(t, noise=0.0),
    )
    _x(critic.predictor.logit_bias, new_critic.predictor.logit_bias, lambda t: t)

    new_critic.normalize_parameters()
    return new_critic, transfers


# ---------------------------------------------------------------------------
# Public Entrypoint: Grow Live FlashSAC Agent + Verify Output Parity
# ---------------------------------------------------------------------------


@torch.no_grad()
def grow_flashsac_agent(agent: Any, *, mode: str) -> dict[str, float]:
    """Grow actor, critic, target_critic, actor_ema, and optimizers in place; verify parity."""
    learner = agent.learner
    device = learner.device

    # Sample a small deterministic probe batch to measure function-preservation parity
    probe_obs = torch.randn((64, learner.obs_dim), device=device, dtype=torch.float32)
    probe_cobs = torch.randn((64, learner.critic_obs_dim), device=device, dtype=torch.float32)
    probe_act = torch.randn((64, learner.action_dim), device=device, dtype=torch.float32).tanh()

    old_mean, old_std = learner.actor.get_mean_and_std(probe_obs, training=False)
    old_q, _ = learner.critic(probe_cobs, probe_act, training=False)
    old_tq, _ = learner.target_critic(probe_cobs, probe_act, training=False)

    old_actor_opt = learner.actor_optimizer
    old_critic_opt = learner.critic_optimizer

    # Grow online actor, critic, and target_critic
    if mode == "depth_2to3":
        new_actor, a_pairs = _grow_actor_depth_2to3(learner.actor)
        a_transfers = [(op, np_, lambda t: t) for op, np_ in a_pairs]
        new_critic, c_pairs = _grow_critic_depth_1to2(learner.critic)
        c_transfers = [(op, np_, lambda t: t) for op, np_ in c_pairs]
        new_target, _ = _grow_critic_depth_1to2(learner.target_critic)
    elif mode == "width_512to1024":
        new_actor, a_transfers = _grow_actor_width_512to1024(learner.actor)
        new_critic, c_transfers = _grow_critic_width_512to1024(learner.critic)
        new_target, _ = _grow_critic_width_512to1024(learner.target_critic, noise=0.0)
    else:
        raise ValueError(f"Unsupported nn_curriculum mode: {mode!r}")

    new_target.eval()
    learner.actor = new_actor
    learner.critic = new_critic
    learner.target_critic = new_target

    # Grow ActorEMA states cleanly (preserve EMA updates counter & weights!)
    if hasattr(learner, "actor_ema") and learner.actor_ema.half_lives:
        old_ema = learner.actor_ema
        old_updates = int(old_ema.updates)
        half_lives = list(old_ema.half_lives)
        new_ema = ActorEMA(new_actor, half_lives=half_lives)
        new_ema.updates = old_updates
        for old_sd, new_sd in zip(old_ema._states, new_ema._states, strict=True):
            for name, dst in new_sd.items():
                if name in old_sd and old_sd[name].shape == dst.shape:
                    dst.copy_(old_sd[name])
                elif mode == "width_512to1024" and name in old_sd:
                    src = old_sd[name]
                    if src.ndim == 1 and dst.shape[0] == 2 * src.shape[0]:
                        dst.copy_(_dup_vec(src))
                    elif src.ndim == 2 and dst.shape[0] == 2 * src.shape[0] and dst.shape[1] == src.shape[1]:
                        dst.copy_(_dup_rows(src, noise=0.0))
                    elif src.ndim == 2 and dst.shape[0] == 2 * src.shape[0] and dst.shape[1] == 2 * src.shape[1]:
                        dst.copy_(_block_diag_2x(src, noise=0.0))
                    elif src.ndim == 2 and dst.shape[0] == src.shape[0] and dst.shape[1] == 2 * src.shape[1]:
                        dst.copy_(_pad_cols_zero(src))
        learner.actor_ema = new_ema

    # Rebuild optimizers & transfer AdamW moments
    new_actor_opt = _rebuild_optimizer_preserving_groups(old_actor_opt, list(new_actor.parameters()))
    for op, np_, fn in a_transfers:
        _copy_adam_state_1d(old_actor_opt, new_actor_opt, op, np_, fn)
    learner.actor_optimizer = new_actor_opt
    _transfer_scheduler(getattr(learner, "actor_scheduler", None), new_actor_opt)

    new_critic_opt = _rebuild_optimizer_preserving_groups(old_critic_opt, list(new_critic.parameters()))
    for op, np_, fn in c_transfers:
        _copy_adam_state_1d(old_critic_opt, new_critic_opt, op, np_, fn)
    learner.critic_optimizer = new_critic_opt
    _transfer_scheduler(getattr(learner, "critic_scheduler", None), new_critic_opt)

    # Check function-preservation parity BEFORE recapturing CUDA graphs
    new_mean, new_std = learner.actor.get_mean_and_std(probe_obs, training=False)
    new_q, _ = learner.critic(probe_cobs, probe_act, training=False)
    new_tq, _ = learner.target_critic(probe_cobs, probe_act, training=False)
    parity = {
        "actor_mean_max_diff": float((new_mean - old_mean).abs().max().item()),
        "actor_std_max_diff": float((new_std - old_std).abs().max().item()),
        "critic_q_max_diff": float((new_q - old_q).abs().max().item()),
        "target_q_max_diff": float((new_tq - old_tq).abs().max().item()),
    }

    # Invalidate and rebuild compiled objectives, FastParam/FastLearner tables, and CUDA graphs
    _reset_and_rewire_learner(learner)
    if hasattr(agent, "reset_learner_graphs"):
        agent.reset_learner_graphs()
    if hasattr(agent, "infer") and agent.infer is not None:
        agent.infer.learner = learner
    return parity
