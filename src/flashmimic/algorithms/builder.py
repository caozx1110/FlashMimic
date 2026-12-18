"""SONIC FlashSAC builder: UniLab's device-replay builder with SONIC classes.

Owned by SONIC. Mirrors ``unilab.rl.algos.flash_sac.double_buffer`` at UniLab
1.5.10 (Apache-2.0), which hardcodes ``FlashSACLearner`` and
``DoubleBufferOffPolicyRunner``. This copy builds ``SonicFlashSACLearner``,
``SonicDoubleBufferRunner`` and the pausable replay pipeline, and forwards the
SONIC-only learner options (actor EMA, compile options/inference, native BN).
Keep the shared argument list in sync with upstream on every UniLab bump.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from functools import partial
from typing import TYPE_CHECKING, Any

from omegaconf import DictConfig

from unilab.base.contracts.env import EnvFactory
from unilab.base.contracts.observations import get_obs_dims
from unilab.rl.runtime.device import get_default_device
from unilab.rl.runtime.ipc.replay_pipelines.device import require_offpolicy_replay_device
from unilab.rl.runtime.offpolicy.double_buffer_runner import (
    validate_no_inference_request_timeout,
)
from unilab.rl.runtime.placement import InferencePlacement
from unilab.rl.runtime.seed import apply_worker_seed
from unilab.rl.runtime.settings import RuntimeSettings

from .flashsac_learner import SonicFlashSACLearner
from .replay import (
    PausableAgeBiasedReplayPipeline,
    build_replay_batch_transform,
    install_storage_dtype_preflight,
    normalize_replay_storage_dtype,
)
from .runner import SonicDoubleBufferRunner

if TYPE_CHECKING:
    from unilab.rl.runtime.distributed.sync import DpParameterSync


def _algo_param(algo_cfg: DictConfig | Mapping[str, Any], name: str, default: Any) -> Any:
    params = algo_cfg.get("algo_params", {})
    if name in params:
        return params[name]
    return algo_cfg.get(name, default)


def apply_configured_critic_expansion(
    learner: SonicFlashSACLearner, algo_cfg: DictConfig | Mapping[str, Any]
) -> None:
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
    if getattr(learner, "critic_config", None) is not None:
        return
    from .value_heads import apply_critic_expansion

    apply_critic_expansion(learner, _algo_param(algo_cfg, "critic_expansion", 4))
    vec_spec = _algo_param(algo_cfg, "vector_c51", None)
    if vec_spec is not None:
        from omegaconf import OmegaConf

        from .vector_c51 import apply_vector_c51

        plain_spec = OmegaConf.to_container(vec_spec, resolve=True) if isinstance(vec_spec, DictConfig) else vec_spec
        apply_vector_c51(learner, plain_spec)


def _validate_flashsac_double_buffer_runtime(
    cfg: DictConfig,
    *,
    replay_prefetch_mode: str,
) -> None:
    if replay_prefetch_mode != "one_tick":
        raise ValueError("FlashSAC device replay requires replay_prefetch_mode='one_tick'")
    n_step = cfg.algo.algo_params.n_step
    if type(n_step) is not int or n_step < 1:
        raise ValueError("algo.algo_params.n_step must be a positive int")
    if n_step == 1:
        return
    # Multi-step n-step targets via algorithms/n_step.py (device ring, eager or compiled objectives).
    if int(cfg.algo.replay_buffer_n) < n_step or int(cfg.algo.learning_starts) < n_step:
        raise ValueError("n_step needs replay_buffer_n and learning_starts >= n_step")
    for name in ("replay_next_dedup", "replay_return_weighting"):
        if bool(_algo_param(cfg.algo, name, False)):
            raise ValueError(f"n_step > 1 is not implemented with {name}")
    # replay_batch_transform (the CMB mirror) is applied to the n-step fields too (mirror_augmentation.py).
    for name in ("value_heads", "gamma_schedule"):
        if _algo_param(cfg.algo, name, None) is not None:
            raise ValueError(f"n_step > 1 is not implemented with {name}")
    if _algo_param(cfg.algo, "td_lambda", None) is not None:
        if bool(_algo_param(cfg.algo, "n_step_replay_triton", False)):
            raise ValueError("td_lambda does not support n_step_replay_triton")


def build_sonic_flashsac_runner(
    cfg: DictConfig,
    *,
    env_factory: EnvFactory,
    env_cfg_override: dict[str, Any] | None,
    replay_prefetch_mode: str,
    device: str | None = None,
    nan_guard_cfg: Any | None = None,
    nan_guard_factory: Callable[[Any, int, bool], Any] | None = None,
    torch_thread_runtime: dict[str, Any] | None = None,
    collector_cpu_ids: list[int] | None = None,
    dp_sync: DpParameterSync | None = None,
    backend_device_resolver: Callable[[str, str | None], str | None] | None = None,
    backend_device_configurer: Callable[[str, str | None], str | None] | None = None,
    runtime_settings: RuntimeSettings | None = None,
    inference_placement: InferencePlacement | None = None,
) -> Any:
    """Build SONIC FlashSAC with the bounded-ingress device replay pipeline.

    ``runtime_settings`` and ``inference_placement`` are resolved from
    the owner config by the training assembly layer
    (:mod:`unilab.training.tensor_runtime`) and injected here; when omitted the
    runner-side defaults apply. Backend process-device resolution/binding is
    likewise injected by the owner layer (e.g.
    :mod:`unilab.base.process_device`).
    """
    device = require_offpolicy_replay_device(device or get_default_device())
    apply_worker_seed(cfg.algo.seed, torch_runtime=True, cuda=True)
    _validate_flashsac_double_buffer_runtime(
        cfg,
        replay_prefetch_mode=replay_prefetch_mode,
    )
    if runtime_settings is not None:
        batch_size = runtime_settings.batch_size
        updates_per_step = runtime_settings.updates_per_step
    else:
        batch_size = int(cfg.algo.batch_size)
        updates_per_step = int(cfg.algo.updates_per_step)

    validate_no_inference_request_timeout(cfg.training)
    env = env_factory(1, env_cfg_override)
    try:
        obs_dim, critic_obs_dim = get_obs_dims(dict(env.obs_groups_spec))
        action_shape = env.action_space.shape
        assert action_shape is not None
        action_dim = int(action_shape[0])
    finally:
        env.close()

    from omegaconf import OmegaConf

    def _plain(value: Any) -> Any:
        return OmegaConf.to_container(value, resolve=True) if isinstance(value, DictConfig) else value

    learner_kwargs = {
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "critic_obs_dim": critic_obs_dim,
        "gamma": cfg.algo.gamma,
        "tau": cfg.algo.tau,
        "actor_lr": cfg.algo.actor_lr,
        "critic_lr": cfg.algo.critic_lr,
        "actor_hidden_dim": cfg.algo.actor_hidden_dim,
        "critic_hidden_dim": cfg.algo.critic_hidden_dim,
        "actor_num_blocks": cfg.algo.algo_params.actor_num_blocks,
        "critic_num_blocks": cfg.algo.algo_params.critic_num_blocks,
        "num_atoms": cfg.algo.num_atoms,
        "critic_min_v": cfg.algo.algo_params.critic_min_v,
        "critic_max_v": cfg.algo.algo_params.critic_max_v,
        "temp_initial_value": cfg.algo.algo_params.temp_initial_value,
        "temp_target_sigma": cfg.algo.algo_params.temp_target_sigma,
        "temp_target_entropy": cfg.algo.algo_params.temp_target_entropy,
        "actor_bc_alpha": cfg.algo.algo_params.actor_bc_alpha,
        "actor_noise_zeta_mu": cfg.algo.algo_params.actor_noise_zeta_mu,
        "actor_noise_zeta_max": cfg.algo.algo_params.actor_noise_zeta_max,
        "actor_config": _algo_param(cfg.algo, "actor_config", None),
        "critic_config": _plain(_algo_param(cfg.algo, "critic_config", None)),
        "c51_per": _plain(_algo_param(cfg.algo, "c51_per", None)),
        "actor_ema_half_lives": _algo_param(cfg.algo, "actor_ema_half_lives", ()),
        "learning_rate_init": cfg.algo.algo_params.learning_rate_init,
        "learning_rate_peak": cfg.algo.algo_params.learning_rate_peak,
        "learning_rate_end": cfg.algo.algo_params.learning_rate_end,
        "learning_rate_warmup_steps": cfg.algo.algo_params.learning_rate_warmup_steps,
        "learning_rate_decay_steps": cfg.algo.algo_params.learning_rate_decay_steps,
        "actor_lr_warmup_steps": _algo_param(cfg.algo, "actor_lr_warmup_steps", None),
        "actor_lr_decay_steps": _algo_param(cfg.algo, "actor_lr_decay_steps", None),
        "temperature_lr": _algo_param(cfg.algo, "temperature_lr", None),
        "temperature_lr_end": _algo_param(cfg.algo, "temperature_lr_end", None),
        "normalize_reward": cfg.algo.algo_params.normalize_reward,
        "normalized_g_max": cfg.algo.algo_params.normalized_g_max,
        "n_step": cfg.algo.algo_params.n_step,
        "obs_normalization": cfg.algo.obs_normalization,
        "use_amp": cfg.training.use_amp,
        "amp_dtype": cfg.algo.algo_params.amp_dtype,
        "use_compile": cfg.algo.algo_params.use_compile,
        "compile_full_objectives": _algo_param(cfg.algo, "compile_full_objectives", None),
        "compile_options": _algo_param(cfg.algo, "compile_options", None),
        "compile_actor_inference": _algo_param(cfg.algo, "compile_actor_inference", False),
        "compile_native_batch_norm": _algo_param(cfg.algo, "compile_native_batch_norm", False),
        "compile_in_graph_batch_norm": _algo_param(cfg.algo, "compile_in_graph_batch_norm", False),
        "single_path_actor_next_obs": _algo_param(cfg.algo, "single_path_actor_next_obs", False),
        "use_learner_cuda_graph": _algo_param(cfg.algo, "use_learner_cuda_graph", False),
        "actor_update_every": _algo_param(cfg.algo, "actor_update_every", 1),
        "compile_actor_inference_cudagraph": _algo_param(
            cfg.algo, "compile_actor_inference_cudagraph", False
        ),
        "use_whole_cycle_cuda_graph": _algo_param(cfg.algo, "use_whole_cycle_cuda_graph", None),
        "dp_whole_cycle_cuda_graph": _algo_param(cfg.algo, "dp_whole_cycle_cuda_graph", False),
        "actor_normalize_parameters": bool(
            _algo_param(cfg.algo, "actor_normalize_parameters", True)
        ),
        "critic_normalize_parameters": bool(
            _algo_param(cfg.algo, "critic_normalize_parameters", True)
        ),
        "crossq_joint_bn": bool(_algo_param(cfg.algo, "crossq_joint_bn", False)),
        "crossq_use_target_net": bool(_algo_param(cfg.algo, "crossq_use_target_net", False)),
    }
    learner = SonicFlashSACLearner(device=device, **learner_kwargs)
    if learner.actor_update_every > 1 and not learner.use_update_cycle:
        raise ValueError(
            "actor_update_every > 1 requires use_learner_cuda_graph=true (whole-cycle update path)"
        )
    # Keep an explicit entropy target through the training lifecycle schedule.
    explicit_entropy = cfg.algo.algo_params.temp_target_entropy
    learner.explicit_target_entropy = None if explicit_entropy is None else float(explicit_entropy)
    apply_fixed_reward_denominator(learner, _algo_param(cfg.algo, "reward_denominator_fixed", None))

    from .value_heads import apply_critic_num_qs, apply_gamma_schedule, apply_value_heads

    apply_value_heads(learner, _plain(_algo_param(cfg.algo, "value_heads", None)))
    apply_critic_num_qs(learner, _plain(_algo_param(cfg.algo, "critic_num_qs", None)))
    apply_configured_critic_expansion(learner, cfg.algo)
    apply_gamma_schedule(
        learner,
        _plain(_algo_param(cfg.algo, "gamma_schedule", None)),
        updates_per_step=int(cfg.algo.updates_per_step),
    )
    ramp = _plain(_algo_param(cfg.algo, "gamma_ramp", None))
    if ramp is not None:
        learner.configure_gamma_ramp(ramp)
        audit_iteration = _algo_param(cfg.algo, "c51_audit_iteration", None)
        if audit_iteration is not None:
            if int(cfg.algo.updates_per_step) != 1 and not bool(
                getattr(learner, "use_update_cycle", False)
            ):
                raise ValueError("c51_audit_iteration requires one critic update per iteration")
            learner.c51_audit_iteration = int(audit_iteration)
    anneal = _plain(_algo_param(cfg.algo, "temp_target_entropy_anneal", None))
    if anneal is not None:
        learner.configure_target_entropy_anneal(anneal)
    ts_ramp = _plain(_algo_param(cfg.algo, "temporal_smoothness_ramp", None))
    if ts_ramp is not None:
        learner.configure_temporal_smoothness_ramp(ts_ramp)
    acc_ramp_raw = _plain(_algo_param(cfg.algo, "residual_action_acc_ramp", None))
    if acc_ramp_raw is not None:
        from .reward_ramp import parse_residual_action_acc_ramp

        learner.residual_action_acc_ramp = parse_residual_action_acc_ramp(acc_ramp_raw)
    apply_fastsac_paper_options(
        learner,
        optimizer_betas=_algo_param(cfg.algo, "optimizer_betas", None),
        optimizer_weight_decay=_algo_param(cfg.algo, "optimizer_weight_decay", None),
        temperature_weight_decay=_algo_param(cfg.algo, "temperature_weight_decay", None),
        actor_log_std_bounds=_algo_param(cfg.algo, "actor_log_std_bounds", None),
        q_aggregation=_algo_param(cfg.algo, "q_aggregation", None),
        critic_target_reduction=_algo_param(cfg.algo, "critic_target_reduction", None),
    )
    if learner.crossq_joint_bn:
        print(
            f"[CrossQ] crossq_joint_bn=True tau={float(learner.tau):.6g} "
            f"no_target={learner._crossq_no_target}",
            flush=True,
        )
    if getattr(learner, "_actor_lr_explicit", False):
        print(
            f"[ActorLRSchedule] critic_warmup={learner._lr_warmup_steps} "
            f"critic_decay={learner._lr_decay_steps} "
            f"actor_warmup={learner._actor_lr_warmup_steps} "
            f"actor_decay={learner._actor_lr_decay_steps}",
            flush=True,
        )
    if getattr(learner, "_temp_lr_explicit", False):
        print(
            f"[TemperatureLRSchedule] init={learner._temp_lr_init:.6g} "
            f"peak={learner._temp_lr_peak:.6g} end={learner._temp_lr_end:.6g} "
            f"warmup={learner._temp_lr_warmup_steps} decay={learner._temp_lr_decay_steps}",
            flush=True,
        )
    td_lambda_spec = _plain(_algo_param(cfg.algo, "td_lambda", None))
    if td_lambda_spec is not None:
        if getattr(learner, "_c51_per_enabled", False):
            raise ValueError("c51_per does not support td_lambda")
        learner.configure_td_lambda(td_lambda_spec)
    if learner.value_heads is not None and (
        learner.q_aggregation != "min" or learner.critic_target_reduction != "min"
    ):
        raise ValueError("value_heads use per-head min-Q; q_aggregation / critic_target_reduction must stay min")
    learner.q_audit = bool(_algo_param(cfg.algo, "q_audit", False))
    from .fast_param_ops import fast_param_ops_enabled, install_fast_param_ops

    if fast_param_ops_enabled():
        install_fast_param_ops(learner)
    from .fast_learner_ops import any_fast_learner_opt_enabled, install_fast_learner_ops

    if any_fast_learner_opt_enabled():
        fl_info = install_fast_learner_ops(learner)
        print(f"[FastLearnerOps] {fl_info}", flush=True)
    print(
        f"[NStep] n_step={learner.n_step} gamma={float(learner.gamma):.6g} "
        f"gamma^n={float(learner.gamma) ** int(learner.n_step):.6g} "
        f"target_reduction={learner.critic_target_reduction} q_audit={learner.q_audit}",
        flush=True,
    )
    if (
        int(cfg.algo.algo_params.n_step) > 1
        and getattr(learner, "use_update_cycle", False)
        and not getattr(learner, "use_learner_cuda_graph", False)
    ):
        raise ValueError("n_step > 1 is not implemented on the whole-cycle update path")

    replay_batch_transform = build_replay_batch_transform(
        _algo_param(cfg.algo, "replay_batch_transform", None)
    )
    if (
        replay_batch_transform is not None
        and getattr(learner, "use_update_cycle", False)
        and not getattr(learner, "use_learner_cuda_graph", False)
    ):
        raise ValueError("replay_batch_transform is not applied on the whole-cycle update path")
    storage_dtype = _replay_storage_dtype(cfg)
    replay_pipeline_factory = partial(
        *_replay_pipeline_class(cfg, storage_dtype=storage_dtype),
        replay_batch_transform=replay_batch_transform,
        transform_batch_size=batch_size,
        decay_step=int(_algo_param(cfg.algo, "decay_step", 0)),
        min_weight=float(_algo_param(cfg.algo, "replay_min_weight", 0.1)),
        num_buckets=int(_algo_param(cfg.algo, "replay_num_buckets", 2000)),
        storage_dtype=storage_dtype,
    )
    # Enforce n_step > 1 uses NStepAgeBiasedReplayPipeline exclusively.
    from .n_step import NStepAgeBiasedReplayPipeline

    nstep_pipeline = replay_pipeline_factory.func is NStepAgeBiasedReplayPipeline
    if (
        nstep_pipeline != (learner.n_step > 1)
        or (nstep_pipeline and replay_pipeline_factory.keywords.get("n_step") != learner.n_step)
        or (
            nstep_pipeline
            and bool(replay_pipeline_factory.keywords.get("all_horizons", False))
            != (learner.td_lambda is not None)
        )
    ):
        raise ValueError(f"learner n_step={learner.n_step} does not match the replay pipeline {replay_pipeline_factory}")
    return SonicDoubleBufferRunner(
        learner=learner,
        env_name=cfg.training.task_name,
        algo_type="flashsac",
        env_factory=env_factory,
        num_envs=cfg.algo.num_envs,
        replay_buffer_n=cfg.algo.replay_buffer_n,
        batch_size=batch_size,
        learning_starts=cfg.algo.learning_starts,
        updates_per_step=updates_per_step,
        policy_frequency=cfg.algo.policy_frequency,
        target_frequency=int(_algo_param(cfg.algo, "target_frequency", 1)),
        policy_before_critic=bool(_algo_param(cfg.algo, "policy_before_critic", False)),
        env_steps_per_sync=cfg.training.env_steps_per_sync,
        device=device,
        obs_normalization=cfg.algo.obs_normalization,
        sim_backend=cfg.training.sim_backend,
        env_cfg_override=env_cfg_override,
        seed=cfg.algo.seed,
        trace_enabled=cfg.training.trace_enabled,
        trace_output_dir=cfg.training.trace_output_dir,
        trace_thread_time=cfg.training.trace_thread_time,
        trace_cuda_events=cfg.training.trace_cuda_events,
        replay_prefetch_mode=replay_prefetch_mode,
        nan_guard_cfg=nan_guard_cfg,
        nan_guard_factory=nan_guard_factory,
        torch_thread_runtime=torch_thread_runtime,
        collector_cpu_ids=collector_cpu_ids,
        dp_sync=dp_sync,
        backend_device_resolver=backend_device_resolver,
        backend_device_configurer=backend_device_configurer,
        inference_placement=inference_placement,
        runtime_settings=runtime_settings,
        log_interval=int(cfg.training.log_interval),
        async_checkpoint=bool(OmegaConf.select(cfg, "training.async_checkpoint", default=False)),
        replay_pipeline_factory=replay_pipeline_factory,
    )


def _replay_storage_dtype(cfg: DictConfig):
    """Resolve optional device replay ring storage dtype (default float32)."""
    from omegaconf import OmegaConf

    training_val = OmegaConf.select(cfg, "training.replay_storage_dtype", default=None)
    algo_val = _algo_param(cfg.algo, "replay_storage_dtype", None)
    if training_val is not None and algo_val is not None:
        dt_t = normalize_replay_storage_dtype(training_val)
        dt_a = normalize_replay_storage_dtype(algo_val)
        if dt_t != dt_a:
            raise ValueError(
                f"Conflicting replay_storage_dtype: training={training_val!r} vs algo={algo_val!r}"
            )
        return dt_t
    raw = training_val if training_val is not None else (algo_val if algo_val is not None else "float32")
    return normalize_replay_storage_dtype(raw)


def _replay_pipeline_class(cfg: DictConfig, *, storage_dtype=None) -> tuple[Any, ...]:
    """Select the device replay pipeline (3-step Triton pack or 1-step age-biased)."""
    import torch

    dtype = torch.float32 if storage_dtype is None else normalize_replay_storage_dtype(storage_dtype)
    install_storage_dtype_preflight(storage_dtype=dtype)
    n_step = int(cfg.algo.algo_params.n_step)
    triton_pack = bool(_algo_param(cfg.algo, "n_step_replay_triton", False))
    if triton_pack and n_step != 3:
        raise ValueError("n_step_replay_triton requires n_step=3")
    if n_step > 1:
        from .n_step import NStepAgeBiasedReplayPipeline

        td_lambda_on = _algo_param(cfg.algo, "td_lambda", None) is not None
        if triton_pack and td_lambda_on:
            raise ValueError("n_step_replay_triton does not support td_lambda")
        return (
            partial(
                NStepAgeBiasedReplayPipeline,
                num_envs=int(cfg.algo.num_envs),
                n_step=n_step,
                triton_pack=triton_pack,
                all_horizons=td_lambda_on,
            ),
        )
    return (PausableAgeBiasedReplayPipeline,)


def apply_fixed_reward_denominator(learner: Any, value: Any) -> None:
    """Divide critic-target rewards by a fixed positive constant.

    ``None`` keeps UniLab's running denominator. The running statistics still
    update and are logged; only ``reward_normalizer.normalize`` is replaced.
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
    # Optional gamma curriculum updates this tensor in place (value_heads.refresh_gamma_schedule).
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
    """Apply FastSAC (arXiv 2512.01996) optimizer and policy settings.

    All ``None`` (the default) is a no-op, so existing recipes are unchanged.

    - ``optimizer_betas``: Adam betas for actor, critic and temperature optimizers.
    - ``optimizer_weight_decay``: decoupled (AdamW) weight decay for actor and critic;
      ``temperature_weight_decay`` for the temperature optimizer (holosoma uses AdamW defaults).
    - ``actor_log_std_bounds``: ``[min, max]`` pre-tanh log-std range of the actor head.
    - ``q_aggregation``: ``"mean"`` trains each critic on its own target distribution and
      uses the mean of the two Q values in the actor loss (holosoma FastSAC); ``"min"`` is UniLab.
    - ``critic_target_reduction``: ``"mean"`` builds the shared critic target from the
      equal mixture of the two target members' categorical distributions (expectation = mean of the two
      target Qs); the actor keeps min(Q1, Q2). ``"min"`` (default) is UniLab.
    Must run right after construction, before the first (compiled) forward or optimizer step.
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
        heads = [m for m in learner.actor.modules() if hasattr(m, "log_std_min") and hasattr(m, "log_std_max")]
        if len(heads) != 1:
            raise ValueError(f"expected one actor log-std head, found {len(heads)}")
        heads[0].log_std_min, heads[0].log_std_max = low, high
    if q_aggregation is not None:
        if q_aggregation not in ("min", "mean"):
            raise ValueError("q_aggregation must be 'min' or 'mean'")
        learner.q_aggregation = q_aggregation
    # Target-only reduction of the twin target critics (flashsac_learner._critic_objective).
    if critic_target_reduction is not None:
        if critic_target_reduction not in ("min", "mean"):
            raise ValueError("critic_target_reduction must be 'min' or 'mean'")
        learner.critic_target_reduction = critic_target_reduction
    if learner.q_aggregation == "mean" and learner.critic_target_reduction != "min":
        raise ValueError("q_aggregation='mean' already trains each critic on its own target; "
                         "critic_target_reduction must stay 'min'")
