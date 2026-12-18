"""SONIC FlashSAC training entry: UniLab assembly with SONIC-owned algorithm classes.

Owned by SONIC. ``build_runner`` and ``main`` mirror UniLab 1.5.10
``unilab.scripts.train_offpolicy`` (Apache-2.0), whose builder dispatch is
hardcoded to UniLab's FlashSAC classes. Differences:

- ``build_runner`` always builds ``build_sonic_flashsac_runner`` (FlashSAC only);
- ``main`` resolves ``training.lifecycle`` and passes it to ``runner.learn``.

Everything else (DP rank supervision, device binding, CUDA MPS, tracker,
playback) is imported from UniLab unchanged. DP ranks re-enter the current
entry command, so every rank runs this module. Re-diff on every UniLab bump.
"""

from __future__ import annotations

import os
from contextlib import nullcontext
from pathlib import Path
from typing import Any, cast

from omegaconf import DictConfig, OmegaConf
from unilab.scripts.train_offpolicy import (
    DpRankSupervisor,
    ExperimentTracker,
    _attach_cuda_process_sharing_manifest,
    _build_dp_rank_supervisor,
    _export_inferred_dp_world_size,
    _genesis_probe_para_level,
    _normalize_mps_cuda_visibility,
    _prepare_rank_zero_dp_visibility,
    _requested_dp_world_size,
    _select_cuda_mps_daemon_environment,
    apply_backend_env_device_override,
    apply_configured_training_seed,
    apply_dp_rank_config,
    assert_offpolicy_task_choice_matches_algo,
    build_failure_summary,
    build_offpolicy_env_cfg_override,
    configure_backend_process_device,
    current_dp_rank,
    current_dp_world_size,
    default_device,
    enable_faulthandler,
    ensure_registries,
    pin_genesis_device_before_cuda_init,
    play_offpolicy,
    probe_cuda_process_sharing,
    rank_local_cuda_device,
    registry_env_factory,
    resolve_backend_process_device,
    resolve_collector_cpu_ids,
    resolve_collector_tensor_placement,
    resolve_dp_rendezvous_path,
    resolve_nan_guard_cfg,
    resolve_recorded_collector_tensor_device,
    resolve_run_log_dir,
    resolve_runtime_settings,
    resolve_train_resume_checkpoint,
    select_collector_tensor_device,
    selected_visible_entries,
    should_run_playback,
)

from .builder import build_sonic_flashsac_runner
from .lifecycle import resolve_offpolicy_lifecycle


def build_runner(algo_name: str, cfg: DictConfig, log_dir: str | None = None):
    """Build the SONIC FlashSAC runner from the unified Hydra config.

    Same rank/device/probe assembly as UniLab 1.5.10
    ``unilab.scripts.train_offpolicy.build_runner``; only the algorithm
    builder differs (SONIC learner, runner and replay pipeline).
    """
    if algo_name != "flashsac":
        raise ValueError(f"SONIC off-policy training supports flashsac only, got {algo_name!r}")
    from .single_process_1g import build_single_process_1g_runner, is_single_process_1g_enabled

    if is_single_process_1g_enabled(cfg) and current_dp_world_size() == 1:
        return build_single_process_1g_runner(cfg, log_dir=log_dir)
    # Cold-path DP CPU partition: each rank's collector owns one contiguous
    # CPU block (single rank keeps the legacy unset behavior). The ids only
    # reach the collector env override — never the num_envs=1 probe envs,
    # whose MuJoCo pool would size itself from len(cpu_ids).
    # World size comes from the launcher environment (rank 0 has no UNILAB_DP_*
    # env; spawned ranks carry it).
    dp_world_size = current_dp_world_size()
    dp_rank = current_dp_rank()
    from unilab.utils.device import get_default_device

    rank_device = rank_local_cuda_device(rank=dp_rank) or get_default_device()
    # Bind backend-global device state before algorithm builders materialize
    # their probe envs. The spawned collector repeats this binding in its own
    # process using the same rank-local device.  A non-zero Genesis request
    # pins CUDA_VISIBLE_DEVICES for the whole rank process (Quadrants only
    # honors the first visible device), so the bound in-process device
    # replaces rank_device for the learner, the probe, and the override below.
    bound_device = configure_backend_process_device(
        str(cfg.training.sim_backend),
        rank_device,
    )
    if bound_device is not None:
        rank_device = bound_device
    collector_device = resolve_backend_process_device(
        str(cfg.training.sim_backend),
        rank_device,
    )
    _select_cuda_mps_daemon_environment(
        getattr(cfg.training, "cuda_process_sharing", None),
        str(cfg.training.sim_backend),
        rank_device,
    )
    cuda_process_sharing = probe_cuda_process_sharing(
        getattr(cfg.training, "cuda_process_sharing", None),
        rank_device,
        collector_device,
        backend=str(cfg.training.sim_backend),
        rank=dp_rank,
        world_size=dp_world_size,
    )

    env_factory = registry_env_factory(str(cfg.training.task_name), str(cfg.training.sim_backend))
    from unilab.rl.runtime.offpolicy.thread_budget import (
        apply_torch_thread_runtime,
        resolve_torch_thread_runtime,
    )

    # Every rank is single-GPU; rank-local visibility routes the backend payload.
    env_cfg_override = apply_backend_env_device_override(
        build_offpolicy_env_cfg_override(algo_name, cfg),
        str(cfg.training.sim_backend),
        learner_device=rank_device,
    )
    # Device-resident backend capabilities and rank process-device binding own
    # Manager public tensor placement is owned by backend capabilities and rank device binding.
    host_cpu_count = os.cpu_count() or 1
    explicit_cpu_ids = getattr(cfg.training, "dp_collector_cpu_ids", None)
    if explicit_cpu_ids is not None:
        explicit_cpu_ids = cast(list, OmegaConf.to_container(explicit_cpu_ids, resolve=True))
    collector_cpu_ids = resolve_collector_cpu_ids(
        dp_world_size,
        dp_rank,
        None,
        explicit=explicit_cpu_ids,
    )

    # Cold-path DP process-group assembly. world_size == 1 keeps dp_sync=None
    # (bit-identical single-rank path); multi-rank learners attach the group's
    # flat-gradient collective at their optimizer boundaries.
    dp_sync = None
    if dp_world_size > 1:
        if dp_rank == 0 and log_dir is None:
            raise ValueError(
                "build_runner requires log_dir for multi-GPU data-parallel rank 0 "
                "(it anchors the DP rendezvous FileStore)"
            )
        from unilab.rl.runtime.distributed.sync import DpParameterSync

        dp_sync = DpParameterSync(
            world_size=dp_world_size,
            rank=dp_rank,
            rendezvous_path=resolve_dp_rendezvous_path(cast(str, log_dir), rank=dp_rank),
            device=rank_device,
            gradient_wire_dtype=str(
                OmegaConf.select(cfg, "training.dp_gradient_wire_dtype", default="float32")
            ),
        )

    torch_thread_runtime = resolve_torch_thread_runtime(
        getattr(cfg.training, "torch_threads", None),
        cpu_count=host_cpu_count // dp_world_size if dp_world_size > 1 else None,
    )
    apply_torch_thread_runtime(torch_thread_runtime, role="learner")

    _nan_guard_cfg = resolve_nan_guard_cfg(cfg.training)
    if _nan_guard_cfg is None:
        nan_guard_factory = None
    else:
        from unilab.training.tensor_runtime_hooks import tensor_nan_guard_factory

        nan_guard_factory = tensor_nan_guard_factory

    replay_prefetch_mode = getattr(cfg.training, "replay_prefetch_mode", "one_tick")
    if replay_prefetch_mode != "one_tick":
        raise ValueError(
            f"Unsupported training.replay_prefetch_mode={replay_prefetch_mode!r}; "
            "expected 'one_tick'"
        )
    from unilab.rl.runtime.ipc.replay_pipelines.device import (
        require_offpolicy_replay_device,
    )

    replay_device = require_offpolicy_replay_device(rank_device)
    algo_labels = {"sac": "SAC", "flashsac": "FlashSAC"}
    algo_label = algo_labels.get(algo_name)
    if algo_label is None:
        raise ValueError(f"Unsupported algo: {algo_name}")
    if algo_name == "flashsac":
        # Reject invalid algo knobs before the one-env probe so a bad config
        # fails closed without materializing a backend. This mirrors the
        # validator in build_sonic_flashsac_runner for direct callers.
        from .builder import _validate_flashsac_double_buffer_runtime

        _validate_flashsac_double_buffer_runtime(cfg, replay_prefetch_mode=replay_prefetch_mode)
    builder_kwargs: dict[str, Any] = {
        "env_factory": env_factory,
        "env_cfg_override": env_cfg_override,
        "replay_prefetch_mode": replay_prefetch_mode,
        "device": replay_device,
        "nan_guard_cfg": _nan_guard_cfg,
        "nan_guard_factory": nan_guard_factory,
        "torch_thread_runtime": torch_thread_runtime,
        "collector_cpu_ids": collector_cpu_ids,
        "dp_sync": dp_sync,
        # Backend-owned process-device resolution/binding is injected as
        # top-level, pickleable callables; the spawned collector repeats the
        # configuration in its own process.
        "backend_device_resolver": resolve_backend_process_device,
        "backend_device_configurer": configure_backend_process_device,
    }
    # Resolve the spawn-facing tensor-runtime knobs before the one-env probe so
    # invalid training knobs fail closed without materializing a backend.
    runtime_settings = resolve_runtime_settings(
        cfg,
        algo_name=algo_label,
        num_envs=int(cfg.algo.num_envs),
    )
    with _genesis_probe_para_level(str(cfg.training.sim_backend)):
        import torch

        placement = resolve_collector_tensor_placement(
            cfg,
            device=replay_device,
            algo_name=algo_label,
        )
        probe_env = env_factory(1, env_cfg_override)
        try:
            probe_state = probe_env.init_state()
            probe_observation = probe_state.obs.get("obs")
            probe_tensor_native = isinstance(probe_observation, torch.Tensor) and str(
                probe_observation.device
            ).startswith("cuda")
        finally:
            probe_env.close()
        if probe_tensor_native != placement.collector_tensor_native:
            raise ValueError(
                f"{algo_label} probe env produced "
                f"{'CUDA' if probe_tensor_native else 'CPU'} observations, but "
                f"training.collector_tensor_device resolved to "
                f"{'cuda' if placement.collector_tensor_native else 'cpu'}; "
                "the env did not honor the routed collector tensor device"
            )
        builder_kwargs["inference_placement"] = placement
        builder_kwargs["runtime_settings"] = runtime_settings
        runner = build_sonic_flashsac_runner(cfg, **builder_kwargs)

    _attach_cuda_process_sharing_manifest(runner, cuda_process_sharing)
    return runner


def main(cfg: DictConfig) -> None:
    """Train SONIC FlashSAC; UniLab 1.5.10 ``train_offpolicy.main`` plus lifecycle."""
    enable_faulthandler()
    import torch

    rank = current_dp_rank()
    world_size = current_dp_world_size()
    if world_size == 1 and rank == 0:
        world_size = _requested_dp_world_size()
    _normalize_mps_cuda_visibility(getattr(cfg.training, "cuda_process_sharing", None))
    if world_size > 1:
        if rank == 0:
            selected_visible_entries(world_size=world_size)
        _export_inferred_dp_world_size(world_size)
    _prepare_rank_zero_dp_visibility(world_size)
    # Genesis/Quadrants binds the first CUDA_VISIBLE_DEVICES entry, and even
    # torch.cuda.is_available() latches the variable in the CUDA runtime, so
    # the pin must precede registry bootstrap and device auto-detection.
    # Pure config topology resolves without touching torch.
    pinned_device = pin_genesis_device_before_cuda_init(
        str(cfg.training.sim_backend),
        learner_device=OmegaConf.select(cfg, "training.device", default=None),
    )

    ensure_registries()

    rank_device = apply_dp_rank_config(cfg, rank)
    if pinned_device is not None:
        # The process was pinned to its rank GPU; use the in-process index.
        rank_device = pinned_device

    # Bind before seed initialization and before any rank-local env/probe is
    # materialized.  ``build_runner`` repeats the binding defensively because
    # it is also a public assembly seam used by tests and custom callers.  A
    # non-zero Genesis request pins CUDA_VISIBLE_DEVICES here; the bound
    # in-process device replaces rank_device for the tracker and runner.
    bound_device = configure_backend_process_device(str(cfg.training.sim_backend), rank_device)
    if bound_device is not None:
        rank_device = bound_device

    seed_info = apply_configured_training_seed(cfg, torch_runtime=True, cuda=True)
    algo_name = cfg.algo.algo
    task_name = cfg.training.task_name
    assert_offpolicy_task_choice_matches_algo(cfg, algo_name=algo_name)

    # ``resolve_run_log_dir`` gives spawned ranks the canonical rank-0 run
    # directory (UNILAB_DP_LOG_DIR); they never create logging backends,
    # checkpoints, summaries, or traces there.
    log_dir = resolve_run_log_dir(cfg, world_size=world_size)
    resolved_collector_tensor_device = resolve_recorded_collector_tensor_device(
        str(cfg.training.sim_backend),
        build_offpolicy_env_cfg_override(algo_name, cfg),
    )

    supervisor: DpRankSupervisor | None = None
    if rank == 0 and world_size > 1:
        supervisor = _build_dp_rank_supervisor(world_size=world_size, log_dir=log_dir)

    tracker = None
    if not cfg.training.play_only and rank == 0:
        resolved_device = default_device(torch, rank_device)
        configured_device = str(OmegaConf.select(cfg, "training.device", default="auto") or "auto")
        tracker = ExperimentTracker(
            root_dir=Path.cwd(),
            log_dir=log_dir,
            algo_name=algo_name,
            task_name=task_name,
            sim_backend=cfg.training.sim_backend,
            training_cfg=cfg.training,
            full_cfg=cfg,
            device=resolved_device,
            configured_device=configured_device,
            device_resolution={
                "learner": {
                    "configured": configured_device,
                    "resolved": str(resolved_device),
                },
                **(
                    {
                        "collector_tensor": {
                            "configured": select_collector_tensor_device(cfg),
                            "resolved": resolved_collector_tensor_device,
                        }
                    }
                    if resolved_collector_tensor_device is not None
                    else {}
                ),
            },
            seed_info=seed_info,
        )
        tracker.start()

    try:
        with supervisor if supervisor is not None else nullcontext():
            if not cfg.training.play_only:
                runner = None
                try:
                    lifecycle_hook, checkpoint_iterations = resolve_offpolicy_lifecycle(
                        cfg.training
                    )
                    runner = build_runner(algo_name, cfg, log_dir=log_dir)
                    runner.learn(
                        max_iterations=cfg.algo.max_iterations,
                        save_interval=cfg.algo.save_interval,
                        log_dir=log_dir,
                        logger_type=cfg.training.logger,
                        resume_checkpoint=resolve_train_resume_checkpoint(cfg),
                        lifecycle_hook=lifecycle_hook,
                        checkpoint_iterations=checkpoint_iterations,
                    )
                    run_summary = getattr(runner, "last_run_summary", None)
                    if isinstance(run_summary, dict) and run_summary.get("status") not in (
                        None,
                        "completed",
                    ):
                        raise RuntimeError(
                            f"Off-policy training ended with status={run_summary.get('status')!r}"
                        )
                    if tracker is not None:
                        tracker.update_summary(run_summary)
                except BaseException as exc:
                    if tracker is not None:
                        tracker.update_summary(
                            build_failure_summary(exc, getattr(runner, "last_run_summary", None))
                        )
                    raise
                finally:
                    if runner is not None:
                        runner.close()

            if rank == 0 and should_run_playback(
                play_only=cfg.training.play_only,
                no_play=cfg.training.no_play,
                play_render_mode=getattr(cfg.training, "play_render_mode", "auto"),
            ):
                print("@" * 50)
                play_video_path = play_offpolicy(
                    algo_name,
                    cfg,
                    load_run=None if cfg.training.play_only else str(Path(log_dir).resolve()),
                )
                if tracker is not None:
                    tracker.log_video(play_video_path)
    finally:
        if tracker is not None:
            tracker.finish()
