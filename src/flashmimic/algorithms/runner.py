"""FlashMimic double-buffer off-policy runner: checkpoint lifecycle and runtime telemetry.

Subclasses UniLab's ``DoubleBufferOffPolicyRunner`` (Apache-2.0) and adds,
through method overrides only:

- owner-injected lifecycle hooks at iteration start and checkpoint milestones,
  with collector/replay quiescence, retention audit, and graceful stop request;
- per-rank runtime-manifest snapshots and custom-actor compile telemetry.

The overrides rely on these UniLab 1.5.10 runner seams:

- ``_restore_local_logger_statistics`` runs once at the top of each loop
  iteration;
- ``_wait_for_inference_request`` receives the iteration's queue/pipeline
  objects and its return value is the next served tick (ticks advance by 1);
- ``_save_checkpoint`` is called on every rank, in-loop and at finalize;
- ``_aggregate_log_statistics`` produces each iteration's logged return;
- ``_shutdown_collector`` runs right after the loop and in ``finally``.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, cast

import torch
import torch.distributed as dist
from unilab.rl.runtime.device import sync_device
from unilab.rl.runtime.offpolicy.double_buffer_runner import DoubleBufferOffPolicyRunner

from .lifecycle import (
    LifecycleContext,
    LifecycleHook,
    checkpoint_hook_state,
    publish_lifecycle_state,
    publish_retention_check,
    restore_hook_state,
    validate_checkpoint_iterations,
    validate_hook,
)
from .loop_trim import (
    attach_loop_trim_logger,
    loop_trim_enabled,
    loop_trim_logger_stats,
    should_skip_fixed_reward_stats,
)

_COMPILE_PROGRESS_INTERVAL = 1000


class LifecycleStop(Exception):  # noqa: N818 - control-flow signal, not an error
    """Unwinds the upstream loop after every rank agreed on an owner stop."""

    def __init__(self, reason: str, iteration: int) -> None:
        super().__init__(reason)
        self.reason = reason
        self.iteration = iteration


class SonicDoubleBufferRunner(DoubleBufferOffPolicyRunner):
    """``DoubleBufferOffPolicyRunner`` with SONIC lifecycle hooks and evidence."""

    _async_checkpoint_enabled = False

    def __init__(self, *args: Any, async_checkpoint: bool = False, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._async_checkpoint_enabled = async_checkpoint
        self._checkpoint_writer = None
        self._reset_lifecycle(None, frozenset(), save_interval=0, max_iterations=0, log_dir=".")

    def _reset_lifecycle(
        self,
        hook: LifecycleHook | None,
        milestones: frozenset[int],
        *,
        save_interval: int,
        max_iterations: int,
        log_dir: str,
    ) -> None:
        self._lifecycle_hook = hook
        self._checkpoint_iterations = milestones
        self._requested_save_interval = int(save_interval)
        self._lifecycle_max_iterations = int(max_iterations)
        self._lifecycle_log_dir = log_dir
        self._lifecycle_stop_reason: str | None = None
        self._lifecycle_pause_seconds = 0.0
        self._loop_iteration: int | None = None
        self._lifecycle_done_iteration: int | None = None
        self._wait_args: tuple[Any, dict[str, Any]] | None = None
        self._last_served_tick: int | None = None
        self._held_tick: int | None = None
        self._graph_replay_snapshot_written = False
        self._last_logged_return: float | None = None
        self._best_logged_return: float | None = None
        self._resume_prefill_audited = False
        self._resume_prefill_started_at: float | None = None
        self._loop_trim_active = loop_trim_enabled()
        self._loop_trim_will_log = True
        self._skip_fixed_reward_stats_active = should_skip_fixed_reward_stats(self.learner)
        self._skip_fixed_reward_stats_calls = 0

    # -- learn -------------------------------------------------------------------

    def learn(
        self,
        max_iterations: int = 1500,
        save_interval: int = 50,
        log_dir: str = "logs",
        logger_type: str = "tensorboard",
        resume_checkpoint: str | None = None,
        lifecycle_hook: LifecycleHook | None = None,
        checkpoint_iterations: Sequence[int] = (),
    ) -> None:
        validate_hook(lifecycle_hook)
        if type(self) is SonicDoubleBufferRunner and (
            getattr(self.learner, "residual_action_acc_ramp", None) is not None
        ):
            raise NotImplementedError(
                "residual_action_acc_ramp is only implemented for SingleProcessFlashSACRunner"
            )
        milestones = validate_checkpoint_iterations(tuple(checkpoint_iterations), max_iterations)
        self._reset_lifecycle(
            lifecycle_hook,
            milestones,
            save_interval=save_interval,
            max_iterations=max_iterations,
            log_dir=log_dir,
        )
        # Milestone/hook saves are selected in _save_checkpoint, so the loop
        # must offer a save every iteration; plain runs keep upstream behavior.
        lifecycle_active = lifecycle_hook is not None or bool(milestones)
        try:
            super().learn(
                max_iterations=max_iterations,
                save_interval=1 if lifecycle_active else save_interval,
                log_dir=log_dir,
                logger_type=logger_type,
                resume_checkpoint=resume_checkpoint,
            )
        except LifecycleStop as stop:
            self._finish_lifecycle_stop(stop)
        finally:
            if getattr(self.learner, "_skip_deferred_cycle_metric_read", False):
                self.learner._skip_deferred_cycle_metric_read = False
            if self._checkpoint_writer is not None:
                writer, self._checkpoint_writer = self._checkpoint_writer, None
                writer.close()
        if lifecycle_hook is not None and isinstance(self.last_run_summary, dict):
            summary = self.last_run_summary
            summary["requested_max_iterations"] = max_iterations
            summary["termination"] = (
                "lifecycle_stop" if self._lifecycle_stop_reason is not None else "max_iterations"
            )
            summary["stop_reason"] = self._lifecycle_stop_reason
            summary["lifecycle_pause_wall_time_sec"] = self._lifecycle_pause_seconds
            summary["training_active_wall_time_sec"] = max(
                0.0,
                cast(float, summary["training_wall_time_sec"]) - self._lifecycle_pause_seconds,
            )

    def _finish_lifecycle_stop(self, stop: LifecycleStop) -> None:
        """Complete the finalize steps the upstream loop skips on an exception.

        The upstream ``finally`` already quiesced the collector and recorded
        replay ingress; this drains metrics, closes replay and the logger, and
        rebuilds the summary as an ordinary completion at the stop iteration.
        """
        if self._wait_args is None:
            raise RuntimeError("Lifecycle stop before the first inference request")
        _, wait_kwargs = self._wait_args
        logger = wait_kwargs["logger"]
        reward_history = wait_kwargs["reward_history"]
        replay_buffer = wait_kwargs["replay_buffer"]
        trace_recorder = wait_kwargs["trace_recorder"]
        self._drain_collector_metrics_after_shutdown(
            wait_kwargs["metrics_queue"],
            reward_history,
            wait_kwargs["latest_reward_components"],
            logger,
        )
        last, best = self._last_logged_return, self._best_logged_return
        if reward_history:
            last = float(reward_history[-1])
            best = last if best is None else max(best, last)
        wait_kwargs["replay_pipeline"].close()
        if self.dp_sync is None:
            self._sync_logger_replay_counters(logger, replay_buffer)
        logger.finish()
        trace_path = None
        if trace_recorder:
            trace_path = (
                Path(self.trace_output_dir or self._lifecycle_log_dir)
                / "perfetto_offpolicy_timeline.json"
            )
            trace_recorder.write_json(trace_path)
        ckpt_path = os.path.join(self._lifecycle_log_dir, f"model_{stop.iteration}.pt")
        self.last_run_summary = self._make_summary(
            "completed",
            stop.iteration,
            logger,
            last,
            best,
            ckpt_path if self._is_primary_rank() else wait_kwargs["ckpt_path"],
            wait_kwargs["train_start_wall"],
            None if trace_path is None else str(trace_path),
        )
        self._shutdown_recorder.record_normal_completion()
        self._record_shutdown_diagnostics(logger)
        self._active_logger = None

    # -- loop seams ----------------------------------------------------------------

    def _restore_local_logger_statistics(self, logger: Any) -> None:
        super()._restore_local_logger_statistics(logger)
        previous = self._loop_iteration
        if previous is None:
            iteration = int(getattr(self, "resume_start_iteration", 1))
            if iteration > 1:
                self._resume_prefill_started_at = time.monotonic()
            if self._loop_trim_active:
                self.runtime_manifest["loop_trim"] = attach_loop_trim_logger(logger)
                logger.update_runtime_manifest({"loop_trim": self.runtime_manifest["loop_trim"]})
            if self._skip_fixed_reward_stats_active:
                skip_meta = {
                    "enabled": True,
                    "reward_denominator_fixed": float(
                        getattr(self.learner, "reward_denominator_fixed", 0.0)
                    ),
                    "skipped_calls": int(self._skip_fixed_reward_stats_calls),
                }
                self.runtime_manifest["skip_fixed_reward_stats"] = skip_meta
                logger.update_runtime_manifest({"skip_fixed_reward_stats": skip_meta})
        else:
            iteration = previous + 1
            self._persist_iteration_evidence(previous)
        self._loop_iteration = iteration
        if self._loop_trim_active:
            start_iter = int(getattr(self, "resume_start_iteration", 1))
            will_log = bool(logger._should_log_backend(iteration) or iteration == start_iter)
            self._loop_trim_will_log = will_log
            if hasattr(self.learner, "discard_deferred_cycle_metrics"):
                self.learner._skip_deferred_cycle_metric_read = not will_log
        if getattr(self.learner, "gamma_ramp", None) is not None:
            self.learner.update_gamma_for_iteration(iteration)
        if self._lifecycle_hook is not None:
            self._lifecycle_hook(
                self._lifecycle_context(
                    phase="iteration_start", iteration=iteration, log_dir=self._lifecycle_log_dir
                )
            )

    def _replay_ingress_metrics(self, replay_pipeline: Any) -> dict[str, float]:
        if getattr(self, "_loop_trim_active", False) and not getattr(
            self, "_loop_trim_will_log", True
        ):
            return {}
        return super()._replay_ingress_metrics(replay_pipeline)

    def _update_replay_ingress_manifest(self, logger: Any, replay_pipeline: Any) -> None:
        if getattr(self, "_loop_trim_active", False) and not getattr(
            self, "_loop_trim_will_log", True
        ):
            return
        super()._update_replay_ingress_manifest(logger, replay_pipeline)

    def _shutdown_collector(self) -> None:
        if getattr(self.learner, "_skip_deferred_cycle_metric_read", False):
            self.learner._skip_deferred_cycle_metric_read = False
        iteration, self._loop_iteration = self._loop_iteration, None
        if iteration is not None and self._active_logger is not None:
            if getattr(self, "_loop_trim_active", False):
                self.runtime_manifest["loop_trim"] = loop_trim_logger_stats(self._active_logger)
                self._active_logger.update_runtime_manifest(
                    {"loop_trim": self.runtime_manifest["loop_trim"]}
                )
            if getattr(self, "_skip_fixed_reward_stats_active", False):
                skip_meta = {
                    "enabled": True,
                    "reward_denominator_fixed": float(
                        getattr(self.learner, "reward_denominator_fixed", 0.0)
                    ),
                    "skipped_calls": int(getattr(self, "_skip_fixed_reward_stats_calls", 0)),
                }
                self.runtime_manifest["skip_fixed_reward_stats"] = skip_meta
                self._active_logger.update_runtime_manifest({"skip_fixed_reward_stats": skip_meta})
            self._persist_iteration_evidence(iteration)
        super()._shutdown_collector()

    def _update_reward_stats_from_replay(
        self,
        replay_buffer: Any,
        start_ptr: int,
        end_ptr: int,
        replay_source: Any | None = None,
    ) -> int:
        resume_start = int(getattr(self, "resume_start_iteration", 1))
        if (
            not self._resume_prefill_audited
            and resume_start > 1
            and self._loop_iteration == resume_start
            and os.environ.get("FLASHMIMIC_RESUME_PREFILL_AUDIT") == "1"
        ):
            self._resume_prefill_audited = True
            expected_prev = resume_start - 1
            replay_size = int(replay_buffer.size[0])
            threshold = int(self.train_start_threshold)
            update_count = int(getattr(self.learner, "update_count", -1))
            ema = getattr(self.learner, "actor_ema", None)
            ema_updates = int(ema.updates) if ema is not None and getattr(ema, "half_lives", ()) else None
            actor_sched = int(self.learner.actor_scheduler.last_epoch)
            critic_sched = int(self.learner.critic_scheduler.last_epoch)
            prefill_wall_s = (
                round(time.monotonic() - self._resume_prefill_started_at, 3)
                if self._resume_prefill_started_at is not None
                else None
            )
            diag_gamma = getattr(self.learner, "_diagnostic_gamma", None)
            gamma_val = float(diag_gamma()) if callable(diag_gamma) else float(self.learner.gamma)
            audit = {
                "iteration": int(self._loop_iteration),
                "expected_prev_step": expected_prev,
                "replay_size": replay_size,
                "train_start_threshold": threshold,
                "update_count": update_count,
                "actor_ema_updates": ema_updates,
                "actor_scheduler_last_epoch": actor_sched,
                "critic_scheduler_last_epoch": critic_sched,
                "actor_lr": float(self.learner.actor_optimizer.param_groups[0]["lr"]),
                "critic_lr": float(self.learner.critic_optimizer.param_groups[0]["lr"]),
                "gamma": gamma_val,
                "prefill_wall_s": prefill_wall_s,
            }
            print("SONIC-RESUME-PREFILL " + json.dumps(audit), flush=True)
            assert replay_size >= threshold, f"Replay prefill too small: {replay_size} < {threshold}"
            assert update_count == expected_prev, f"update_count mutated during prefill: {update_count} != {expected_prev}"
            actor_every = int(getattr(self.learner, "actor_update_every", 1))
            expected_actor_prev = expected_prev // actor_every
            if ema_updates is not None:
                assert ema_updates == expected_actor_prev, (
                    f"actor_ema mutated during prefill: {ema_updates} != {expected_actor_prev}"
                )
            assert actor_sched == expected_actor_prev, (
                f"actor_scheduler mutated during prefill: {actor_sched} != {expected_actor_prev}"
            )
            assert critic_sched == expected_prev, f"critic_scheduler mutated during prefill: {critic_sched} != {expected_prev}"
        if getattr(self, "_skip_fixed_reward_stats_active", False) or should_skip_fixed_reward_stats(
            self.learner
        ):
            self._skip_fixed_reward_stats_calls = (
                int(getattr(self, "_skip_fixed_reward_stats_calls", 0)) + 1
            )
            return int(end_ptr)
        return super()._update_reward_stats_from_replay(
            replay_buffer,
            start_ptr,
            end_ptr,
            replay_source=replay_source,
        )

    def _wait_for_inference_request(self, queue: Any, **kwargs: Any) -> int:
        self._wait_args = (queue, kwargs)
        expected = int(kwargs["expected_tick"])
        if self._held_tick is not None:
            held, self._held_tick = self._held_tick, None
            if held != expected:
                raise RuntimeError("Held milestone inference tick differs from scheduler")
            self._last_served_tick = held
            return held
        tick = int(super()._wait_for_inference_request(queue, **kwargs))
        self._last_served_tick = tick
        return tick

    def _aggregate_log_statistics(self, logger: Any, **kwargs: Any) -> Any:
        payload = super()._aggregate_log_statistics(logger, **kwargs)
        value = payload["checkpoint_return_mean_reports10"]
        if value is not None:
            self._last_logged_return = float(value)
            best = self._best_logged_return
            self._best_logged_return = float(value) if best is None else max(best, float(value))
        return payload

    # -- checkpoints -------------------------------------------------------------

    def _wants_checkpoint(self, iteration: int) -> bool:
        interval = self._requested_save_interval
        return (
            (interval > 0 and iteration % interval == 0)
            or iteration in self._checkpoint_iterations
            or (self._lifecycle_hook is not None and iteration == self._lifecycle_max_iterations)
        )

    def _save_checkpoint(self, *, log_dir: str, iteration: int, logger: Any) -> str | None:
        in_loop = self._loop_iteration == iteration
        if in_loop and not self._wants_checkpoint(iteration):
            return None
        saved = self._write_checkpoint(log_dir=log_dir, iteration=iteration, logger=logger)
        if (
            in_loop
            and self._lifecycle_hook is not None
            and self._lifecycle_done_iteration != iteration
            and self._checkpoint_hook_reads_file()
        ):
            self._lifecycle_done_iteration = iteration
            if saved is not None and self._wait_args is not None:
                self._wait_args[1]["ckpt_path"] = saved
            self._held_tick = self._checkpoint_lifecycle(iteration=iteration, log_dir=log_dir)
            if self._lifecycle_stop_reason is not None:
                raise LifecycleStop(self._lifecycle_stop_reason, iteration)
        return saved

    def _checkpoint_hook_reads_file(self) -> bool:
        return not (
            self._async_checkpoint_enabled
            and getattr(self._lifecycle_hook, "skip_async_checkpoint_callback", False)
        )

    def _write_checkpoint(self, *, log_dir: str, iteration: int, logger: Any) -> str | None:
        """Rank 0 writes the canonical checkpoint, atomically when it carries hook state."""
        if not self._is_primary_rank():
            return None
        lifecycle_state = checkpoint_hook_state(self._lifecycle_hook, iteration)
        if self._async_checkpoint_enabled:
            from .async_checkpoint import AsyncCheckpoint

            if self._checkpoint_writer is None:
                self._checkpoint_writer = AsyncCheckpoint()
            ckpt_path = os.path.join(log_dir, f"model_{iteration}.pt")
            state = dict(self.learner.get_state_dict())
            if lifecycle_state is not None:
                state["lifecycle_state"] = lifecycle_state
            self._checkpoint_writer.save(state, ckpt_path, logger)
            # Evaluation callbacks and the training summary consume the published file.
            if (iteration == self._lifecycle_max_iterations
                    or self._lifecycle_hook is not None and self._checkpoint_hook_reads_file()):
                self._checkpoint_writer.wait()
            return ckpt_path
        if lifecycle_state is None:
            return cast(
                "str | None",
                super()._save_checkpoint(log_dir=log_dir, iteration=iteration, logger=logger),
            )
        ckpt_path = os.path.join(log_dir, f"model_{iteration}.pt")
        state = dict(self.learner.get_state_dict())
        state["lifecycle_state"] = lifecycle_state
        temporary = f"{ckpt_path}.{os.getpid()}.tmp"
        try:
            torch.save(state, temporary)
            os.replace(temporary, ckpt_path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        logger.log_save(ckpt_path)
        return ckpt_path

    def _restore_resume_checkpoint(self, resume_checkpoint: str) -> int:
        next_iteration = int(super()._restore_resume_checkpoint(resume_checkpoint))
        state = torch.load(resume_checkpoint, map_location="cpu", weights_only=False)
        restore_hook_state(self._lifecycle_hook, state.get("lifecycle_state"), next_iteration - 1)
        return next_iteration

    # -- lifecycle -----------------------------------------------------------------

    def _lifecycle_context(
        self, *, phase: str, iteration: int, log_dir: str, checkpoint_path: str | None = None
    ) -> LifecycleContext:
        return LifecycleContext(
            phase=cast(Any, phase),
            learner=self.learner,
            iteration=iteration,
            rank=0 if self.dp_sync is None else self.dp_sync.rank,
            world_size=1 if self.dp_sync is None else self.dp_sync.world_size,
            log_dir=str(Path(log_dir).resolve()),
            checkpoint_path=checkpoint_path,
        )

    def _dp_barrier(self) -> None:
        if self.dp_sync is not None:
            dist.barrier()

    def _agree_stop_reason(self, reason: str | None) -> str | None:
        """Reject divergent owner stop decisions before ranks leave a milestone."""
        if self.dp_sync is None:
            return reason
        reasons: list[str | None] = [None] * self.dp_sync.world_size
        dist.all_gather_object(reasons, reason)
        if any(item != reasons[0] for item in reasons):
            raise RuntimeError(f"Lifecycle stop decision differs across ranks: {reasons!r}")
        return reasons[0]

    def _checkpoint_lifecycle(self, *, iteration: int, log_dir: str) -> int:
        """Hold the next inference request until the owner checkpoint hook returns."""
        hook = self._lifecycle_hook
        if hook is None or self._wait_args is None or self._last_served_tick is None:
            raise RuntimeError("Checkpoint lifecycle requires an injected hook and a served tick")
        queue, wait_kwargs = self._wait_args
        replay_pipeline = wait_kwargs["replay_pipeline"]
        checkpoint_path = str((Path(log_dir) / f"model_{iteration}.pt").resolve())
        context = self._lifecycle_context(
            phase="checkpoint",
            iteration=iteration,
            log_dir=log_dir,
            checkpoint_path=checkpoint_path,
        )
        publish_lifecycle_state(context, "checkpoint_wait")
        pause_started = time.monotonic()
        stop_reasons: list[str] = []

        def request_stop(reason: str) -> None:
            if stop_reasons and stop_reasons[0] != reason:
                raise ValueError("Conflicting lifecycle stop requests")
            stop_reasons.append(reason)

        try:
            # Consume, but do not answer, the next request. That proves the
            # collector completed its in-flight transition and published replay.
            # The tick is served by the ordinary next iteration; never requeued.
            held_tick = int(
                super()._wait_for_inference_request(
                    queue, **{**wait_kwargs, "expected_tick": self._last_served_tick + 1}
                )
            )
            self._learner_coordination.mark_busy()

            def retained_state() -> dict[str, Any]:
                phase, progress = self._learner_coordination.snapshot()
                return {
                    "collector_held_tick": held_tick,
                    "learner_phase": int(phase),
                    "learner_progress": progress,
                    "learner_update_count": getattr(self.learner, "update_count", None),
                    "replay": replay_pipeline.retained_state(),
                }

            with replay_pipeline.paused():
                sync_device(self.device)
                self._dp_barrier()
                # Rank 0 saved atomically before entering the shared boundary.
                checkpoint = Path(checkpoint_path).stat()
                context = replace(
                    context,
                    checkpoint_token=f"{iteration}:{checkpoint.st_mtime_ns}:{checkpoint.st_size}",
                    retained_state=retained_state(),
                )
                context = replace(
                    context,
                    progress_publisher=partial(publish_lifecycle_state, context, "checkpoint_hook"),
                    stop_request=request_stop,
                )
                context.publish_progress()
                hook(context)
                if not publish_retention_check(context, retained_state()):
                    raise RuntimeError("Checkpoint hook changed retained training/replay state")
                # Long work must be host-coordinated by the hook so all ranks
                # return together; this collective is only a short exit fence.
                reason = self._agree_stop_reason(stop_reasons[0] if stop_reasons else None)
                self._lifecycle_stop_reason = reason
            publish_lifecycle_state(
                context,
                "stopping" if reason is not None else "running",
                {"stop_reason": reason} if reason is not None else None,
            )
            return held_tick
        except BaseException as exc:
            publish_lifecycle_state(context, "failed", {"error": repr(exc)})
            raise
        finally:
            self._lifecycle_pause_seconds += time.monotonic() - pause_started

    # -- runtime evidence --------------------------------------------------------

    def _prepare_learner(self, **kwargs: Any) -> None:
        super()._prepare_learner(**kwargs)
        # The representative warmup explore() call (RNG restored upstream) must not
        # advance the colored-noise sequences; the first collection tick refills every env from index 0.
        process = getattr(self.learner, "exploration_noise", None)
        if process is not None:
            process.reset()
        # The upstream loop refreshes the manifest right after this returns;
        # persist the same post-warmup view for time-limited runs.
        transfer = getattr(self, "replay_transfer_backend", None)
        if isinstance(transfer, dict) and "storage_dtype" in transfer:
            self.runtime_manifest["replay_storage"] = {
                k: transfer[k]
                for k in (
                    "storage_dtype",
                    "storage_bytes",
                    "storage_ring_bytes",
                    "storage_scalar_bytes",
                    "storage_rows",
                    "storage_width",
                )
                if k in transfer
            }
        self.runtime_manifest["cuda_graph"] = self._cuda_graph_runtime_manifest()
        self._persist_runtime_manifest_snapshot(self._lifecycle_log_dir, phase="learner_prepared")

    def _persist_iteration_evidence(self, iteration: int) -> None:
        """Refresh graph/compile evidence after ``iteration`` completed its update."""
        qd = getattr(self.learner, "qd_stats", None)
        if qd is not None:  # Flush per-cell disagreement statistics to the collector if enabled
            qd.maybe_flush(iteration)
        sp = getattr(self.learner, "critic_sp", None)
        if sp is not None:  # Optional critic shrink-and-perturb lifecycle hook
            sp.after_iteration(iteration)
        ramp = getattr(self.learner, "gamma_ramp", None)
        if ramp is not None and os.environ.get("FLASHMIMIC_GAMMA_RAMP_PROBE") == "1":
            start, end, _ = ramp
            if iteration in (start - 1, start, (start + end) // 2, end, end + 100):
                from torch._dynamo.utils import counters

                evidence = {
                    "iteration": iteration,
                    "discount_powers": self.learner._discount_powers.tolist(),
                    "reward_denominator": float(self.learner._reward_denominator_tensor),
                    "unique_graphs": counters["stats"]["unique_graphs"],
                }
                print("SONIC-GAMMA-RAMP " + json.dumps(evidence), flush=True)
        phase = None
        if not self._graph_replay_snapshot_written and bool(
            getattr(self.learner, "_update_cycle_replay_submitted", False)
        ):
            phase = "first_whole_cycle_replay_submitted"
            self._graph_replay_snapshot_written = True
        elif bool(getattr(self.learner, "compile_actor_inference", False)) and (
            iteration == 1 or iteration % _COMPILE_PROGRESS_INTERVAL == 0
        ):
            phase = "compiled_update_progress"
        if phase is None:
            return
        self.runtime_manifest["cuda_graph"] = self._cuda_graph_runtime_manifest()
        logger = self._active_logger
        if logger is not None:
            logger.update_runtime_manifest(dict(self.runtime_manifest))
        self._persist_runtime_manifest_snapshot(
            self._lifecycle_log_dir, phase=phase, iteration=iteration
        )

    def _persist_runtime_manifest_snapshot(
        self, log_dir: str, *, phase: str, iteration: int | None = None
    ) -> None:
        """Persist each rank's observed state so a time-limited stop keeps it."""
        rank = 0 if self.dp_sync is None else self.dp_sync.rank
        directory = Path(log_dir)
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory / f"runtime_manifest.rank{rank}.json"
        temporary = directory / f".{destination.name}.{os.getpid()}.tmp"
        payload = {
            "snapshot_schema_version": 1,
            "rank": rank,
            "pid": os.getpid(),
            "phase": phase,
            "iteration": iteration,
            "unix_time": time.time(),
            "runtime_manifest": self.runtime_manifest,
        }
        try:
            temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)

    def _cuda_graph_runtime_manifest(self) -> dict[str, object]:
        manifest = super()._cuda_graph_runtime_manifest()
        learner = self.learner
        compile_enabled = bool(getattr(learner, "use_compile", False))
        if hasattr(learner, "compile_native_batch_norm"):
            count = int(learner.native_batch_norm_module_count)
            manifest["compile_native_batch_norm"] = bool(learner.compile_native_batch_norm)
            manifest["native_batch_norm_module_count"] = count
            manifest["intentional_graph_breaks"] = (
                ["actor.UnitBatchNorm: native forward/backward"] if count else []
            )
        if hasattr(learner, "compile_in_graph_batch_norm"):
            manifest["compile_in_graph_batch_norm"] = bool(learner.compile_in_graph_batch_norm)
            manifest["in_graph_batch_norm_module_count"] = int(
                learner.in_graph_batch_norm_module_count
            )
        if hasattr(learner, "single_path_actor_next_obs"):
            manifest["single_path_actor_next_obs"] = bool(learner.single_path_actor_next_obs)
        if hasattr(learner, "use_learner_cuda_graph"):
            manifest["use_learner_cuda_graph"] = bool(learner.use_learner_cuda_graph)
        if hasattr(learner, "compile_actor_inference_cudagraph"):
            manifest["compile_actor_inference_cudagraph"] = bool(
                learner.compile_actor_inference_cudagraph
            )
        if compile_enabled and hasattr(learner, "compile_options"):
            options = dict(learner.compile_options)
            manifest["compile_options"] = options
            manifest["compile_full_objectives"] = bool(learner.compile_full_objectives)
            manifest["compile_actor_inference"] = bool(learner.compile_actor_inference)
            manifest["compiled_wrappers"] = {
                "inference": hasattr(learner.actor.get_mean_and_std, "_torchdynamo_orig_callable"),
                "actor": hasattr(learner._compiled_actor_objective, "_torchdynamo_orig_callable"),
                "critic": (
                    hasattr(learner._full_critic_objective, "_torchdynamo_orig_callable")
                    or hasattr(
                        getattr(learner, "_compiled_critic_objective_per", None),
                        "_torchdynamo_orig_callable",
                    )
                ),
            }
            from torch._dynamo.utils import counters

            manifest["compile_counters"] = {
                group: {str(key): int(value) for key, value in entries.items()}
                for group, entries in counters.items()
            }
            if not bool(getattr(learner, "use_update_cycle", False)):
                if learner.compile_full_objectives:
                    manifest["scope"] = (
                        "full_objectives_with_native_batch_norm"
                        if getattr(learner, "native_batch_norm_module_count", 0)
                        else "full_objectives"
                    )
                if options.get("triton.cudagraphs") is False:
                    manifest["orchestration"] = "torch_compile"
        if hasattr(learner, "_update_cycle_graph"):
            manifest["whole_cycle_graph_present"] = (
                getattr(learner, "_update_cycle_graph", None) is not None
            )
            manifest["whole_cycle_capture_failed"] = bool(
                getattr(learner, "_update_cycle_capture_failed", False)
            )
        if hasattr(learner, "_update_cycle_replay_submitted"):
            manifest["whole_cycle_replay_submitted"] = bool(learner._update_cycle_replay_submitted)
        if hasattr(learner, "critic_batch_norm_module_count"):
            manifest["critic_bn_count"] = int(learner.critic_batch_norm_module_count)
        if hasattr(learner, "critic_obs_normalizer"):
            manifest["critic_obs_normalization"] = learner.critic_obs_normalizer is not None
        if getattr(learner, "target_entropy_anneal", None) is not None:
            manifest["target_entropy_anneal"] = dict(learner.target_entropy_anneal)
            manifest["target_entropy_tensor_backed"] = (
                getattr(learner, "_target_entropy_tensor", None) is not None
            )
        if getattr(learner, "temporal_smoothness_ramp", None) is not None:
            manifest["temporal_smoothness_ramp"] = dict(learner.temporal_smoothness_ramp)
            manifest["temporal_smoothness_tensor_backed"] = (
                getattr(learner, "_temporal_smoothness_weight_tensor", None) is not None
            )
        actor_acc_w = float(getattr(getattr(learner, "actor", None), "temporal_acc_weight", 0.0))
        if actor_acc_w > 0.0 or getattr(getattr(learner, "actor", None), "_temporal_acc_weight_tensor", None) is not None:
            manifest["temporal_acc_weight"] = actor_acc_w
        if getattr(learner, "residual_action_acc_ramp", None) is not None:
            manifest["residual_action_acc_ramp"] = dict(learner.residual_action_acc_ramp)
        if getattr(learner, "_c51_per_enabled", False):
            manifest["c51_per"] = learner.c51_per_config.manifest()
        if getattr(learner, "vector_c51", None) is not None:
            manifest["vector_c51"] = {
                **learner.vector_c51.to_dict(),
                "causal_mask_tensor_backed": (
                    getattr(learner, "_vec_c51_foot_arm_weight", None) is not None
                    and getattr(learner, "_vec_c51_root_arm_weight", None) is not None
                ),
            }
        if int(getattr(learner, "actor_update_every", 1)) > 1:
            manifest["actor_update_every"] = int(learner.actor_update_every)
            full_g = getattr(learner, "_full_cycle_graph", None) is not None
            critic_g = getattr(learner, "_critic_only_cycle_graph", None) is not None
            manifest["full_cycle_graph_present"] = full_g
            manifest["critic_only_cycle_graph_present"] = critic_g
            manifest["dual_cycle_graphs_present"] = bool(full_g and critic_g)
            manifest["dual_cycle_full_replays"] = int(getattr(learner, "_dual_cycle_full_replays", 0))
            manifest["dual_cycle_critic_only_replays"] = int(
                getattr(learner, "_dual_cycle_critic_only_replays", 0)
            )
        if getattr(learner, "crossq_joint_bn", False):
            manifest["crossq_joint_bn"] = True
            manifest["crossq_no_target"] = bool(getattr(learner, "_crossq_no_target", False))
        if getattr(learner, "_actor_lr_explicit", False):
            manifest["actor_lr_decay_steps"] = int(learner._actor_lr_decay_steps)
            manifest["actor_lr_warmup_steps"] = int(learner._actor_lr_warmup_steps)
        if getattr(learner, "_temp_lr_explicit", False):
            manifest["temperature_lr"] = {
                "init": float(learner._temp_lr_init),
                "peak": float(learner._temp_lr_peak),
                "end": float(learner._temp_lr_end),
                "warmup_steps": int(learner._temp_lr_warmup_steps),
                "decay_steps": int(learner._temp_lr_decay_steps),
            }
        return manifest
