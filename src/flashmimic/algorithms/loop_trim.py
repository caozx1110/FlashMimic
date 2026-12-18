"""Lossless outer host-loop trimming for FlashMimic off-policy runners.

Enabled by default via ``FLASHMIMIC_LOOP_TRIM=1`` (set ``0`` to disable).
Preserves exact TensorBoard scalar output on every backend-logged step, exact
checkpoint and summary state, and zero training-numeric divergence.

Root causes addressed:
1. ``OffPolicyLogger.log_step()`` unconditionally calls ``_build_backend_scalars()``
   (60+ tags + ``validate_metric_tags``) and ``_record_terminal_sample()``
   (O(N_samples * N_keys) deque scan across 4 dict-averaging passes) on EVERY
   iteration, even when ``not _should_log_backend(iteration)`` or when running
   headless (non-TTY) where no terminal display exists.
2. Headless ``OffPolicyLogger.start()`` launches a Rich ``Live`` background
   refresh thread even on non-TTY cluster/batch logs, causing GIL contention.
3. Non-log iterations still pay host-side replay-ingress dict/manifest updates
   and synchronous deferred-cycle-metric D2H transfers whose scalar values are
   never emitted to TensorBoard.
"""

from __future__ import annotations

import os
import time
from types import MethodType
from typing import Any

from unilab.rl.logging.offpolicy import OffPolicyLogger

_TRUTHY = frozenset({"1", "true", "yes", "on"})


def loop_trim_enabled() -> bool:
    """Return True iff lossless loop trimming is enabled (default ON)."""
    from flashmimic.runtime import env_flag

    return env_flag("FLASHMIMIC_LOOP_TRIM", default=True)


def skip_fixed_reward_stats_enabled() -> bool:
    """Return True iff skipping fixed-denominator reward stats is enabled (default ON)."""
    from flashmimic.runtime import env_flag

    return env_flag("FLASHMIMIC_SKIP_FIXED_REWARD_STATS", default=True)


def should_skip_fixed_reward_stats(learner: Any) -> bool:
    """Return True iff skipping ``_update_reward_stats_from_replay`` is provably lossless."""
    if not skip_fixed_reward_stats_enabled():
        return False
    if getattr(learner, "reward_denominator_fixed", None) is None:
        return False
    if getattr(learner, "reward_groups", None):
        return False
    if os.environ.get("FLASHMIMIC_RESUME_PREFILL_AUDIT", "0").strip().lower() in _TRUTHY:
        return False
    return True


def _is_interactive_terminal(logger: OffPolicyLogger) -> bool:
    console = getattr(logger, "_console", None)
    return bool(console is not None and getattr(console, "is_terminal", False))


def _update_extra_info_fields(logger: OffPolicyLogger, extra_info: dict[str, Any] | None) -> None:
    logger._has_iteration_extra_info = extra_info is not None
    if extra_info:
        logger._throughput_env_steps = int(extra_info.get("throughput_steps", 0))
        steps_per_sec = extra_info.get("env_steps_per_sec")
        logger._env_steps_per_sec_override = (
            float(steps_per_sec) if steps_per_sec is not None else None
        )
        learner_replay_rows_per_sec = extra_info.get("learner_replay_rows_per_sec")
        logger._learner_replay_rows_per_sec_override = (
            float(learner_replay_rows_per_sec)
            if learner_replay_rows_per_sec is not None
            else None
        )
        logger._batch_size_per_rank = int(extra_info.get("batch_size_per_rank", 0))
        logger._effective_batch_size = int(extra_info.get("effective_batch_size", 0))
        if logger._effective_batch_size <= 0:
            logger._effective_batch_size = logger._batch_size_per_rank
        if logger._batch_size_per_rank <= 0 and logger._effective_batch_size > 0:
            logger._batch_size_per_rank = logger._effective_batch_size
        logger._learner_replay_rows_per_iter = int(
            extra_info.get("learner_replay_rows_per_iter", 0)
        )
    else:
        logger._throughput_env_steps = 0
        logger._env_steps_per_sec_override = None
        logger._learner_replay_rows_per_sec_override = None
        logger._batch_size_per_rank = 0
        logger._effective_batch_size = 0
        logger._learner_replay_rows_per_iter = 0


def _maybe_record_terminal_sample(
    logger: OffPolicyLogger,
    *,
    metrics: dict[str, float] | None,
    reward_components: dict[str, float] | None,
) -> None:
    """Update terminal display snapshot only when an interactive Live display is due."""
    if logger._live is None or not _is_interactive_terminal(logger):
        logger._loop_trim_skipped_terminal_samples = (
            int(getattr(logger, "_loop_trim_skipped_terminal_samples", 0)) + 1
        )
        return
    refresh_rate = float(getattr(logger, "_refresh_rate", 2.0) or 2.0)
    min_interval = 1.0 / max(refresh_rate, 0.25)
    now = time.monotonic()
    last_ts = getattr(logger, "_loop_trim_last_terminal_sample_ts", None)
    if last_ts is not None and (now - last_ts) < min_interval:
        logger._loop_trim_skipped_terminal_samples = (
            int(getattr(logger, "_loop_trim_skipped_terminal_samples", 0)) + 1
        )
        return
    logger._loop_trim_last_terminal_sample_ts = now
    logger._record_terminal_sample(
        metrics=metrics,
        reward=logger._reward_history[-1] if logger._reward_history else None,
        reward_components=reward_components,
    )


def _trimmed_log_step(
    self: OffPolicyLogger,
    iteration: int,
    metrics: dict[str, float] | None = None,
    return_mean_ep100: float | None = None,
    reward_components: dict[str, float] | None = None,
    train_time: float = 0.0,
    collector_wait_time: float = 0.0,
    replay_batch_wait_time: float = 0.0,
    learner_replay_stage_time: float = 0.0,
    learner_replay_sample_time: float = 0.0,
    sync_coordination_time: float = 0.0,
    replay_ingress_h2d_submit_time: float = 0.0,
    weight_sync_time: float = 0.0,
    inference_h2d_time: float = 0.0,
    inference_forward_time: float = 0.0,
    inference_d2h_time: float = 0.0,
    inference_time: float = 0.0,
    iteration_time: float | None = None,
    extra_info: dict | None = None,
) -> None:
    """Lossless fast-path ``log_step`` skipping unemitted work on non-log steps."""
    should_log = self._should_log_backend(iteration)
    if should_log:
        # Delegate exact tag validation, normalization, and scalar emission to upstream
        # helpers, then gate only the O(N_samples * N_keys) terminal snapshot.
        from unilab.rl.logging.offpolicy import (
            LOGGER_OWNED_METRICS,
            normalize_metric_map,
            reward_term_key,
        )

        if metrics:
            metrics = normalize_metric_map(metrics)
            if "Train/iteration" in metrics:
                raise ValueError(
                    "OffPolicyLogger owns Train/iteration; do not emit it from learner metrics"
                )
            owned = sorted(set(metrics) & LOGGER_OWNED_METRICS)
            if owned:
                names = ", ".join(owned)
                raise ValueError(
                    f"logger-owned metrics must use dedicated log_step inputs: {names}"
                )
        if reward_components:
            for component in reward_components:
                reward_term_key(component)
    else:
        self._loop_trim_skipped_backend_steps = (
            int(getattr(self, "_loop_trim_skipped_backend_steps", 0)) + 1
        )

    self._iteration = iteration
    self._train_time = train_time
    self._collector_wait_time = collector_wait_time
    self._replay_batch_wait_time = replay_batch_wait_time
    self._learner_replay_stage_time = learner_replay_stage_time
    self._learner_replay_sample_time = learner_replay_sample_time
    self._sync_coordination_time = sync_coordination_time
    self._replay_ingress_h2d_submit_time = replay_ingress_h2d_submit_time
    self._weight_sync_time = weight_sync_time
    self._inference_h2d_time = inference_h2d_time
    self._inference_forward_time = inference_forward_time
    self._inference_d2h_time = inference_d2h_time
    self._inference_time = inference_time
    self._iteration_time = iteration_time
    _update_extra_info_fields(self, extra_info)

    if iteration_time is not None and iteration_time > 0.0:
        if len(self._tail_iteration_times) == self._tail_iteration_times.maxlen:
            self._tail_throughput_env_steps -= self._throughput_env_steps
        self._tail_iteration_times.append(float(iteration_time))
        self._tail_throughput_env_steps += self._throughput_env_steps
    if metrics:
        self._latest_metrics.update(metrics)
    if return_mean_ep100 is not None:
        self._reward_history.append(float(return_mean_ep100))
        self._last_reward_iter = iteration
    if reward_components:
        self._latest_reward_components = reward_components
        self._last_reward_components_iter = iteration
    self._status = "Training"

    if should_log:
        scalars = self._build_backend_scalars(
            iteration, metrics, return_mean_ep100, reward_components
        )
        self._write_backend_scalars(scalars, iteration)

    _maybe_record_terminal_sample(
        self,
        metrics=metrics,
        reward_components=reward_components,
    )


class SonicFastOffPolicyLogger(OffPolicyLogger):
    """Opt-in ``OffPolicyLogger`` subclass for ``SONIC_LOOP_TRIM=1``."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._sonic_loop_trim_attached = True
        self._loop_trim_skipped_backend_steps = 0
        self._loop_trim_skipped_terminal_samples = 0
        self._loop_trim_last_terminal_sample_ts: float | None = None
        self._loop_trim_headless_live_suppressed = False

    def start(self, *, status: str = "Warming up...") -> None:
        if not _is_interactive_terminal(self):
            self._start_time = time.time()
            self._status = status
            self._loop_trim_headless_live_suppressed = True
            return
        super().start(status=status)

    log_step = _trimmed_log_step  # type: ignore[assignment]


def attach_loop_trim_logger(logger: OffPolicyLogger) -> dict[str, Any]:
    """Attach opt-in loop-trim fast paths to an existing ``OffPolicyLogger`` instance.

    Touches only the passed instance (never the ``OffPolicyLogger`` class or
    ``sys.modules``). Safe to call repeatedly.
    """
    if getattr(logger, "_sonic_loop_trim_attached", False):
        return loop_trim_logger_stats(logger)

    headless_suppressed = False
    if not _is_interactive_terminal(logger):
        if getattr(logger, "_live", None) is not None:
            logger._stop_live()
        headless_suppressed = True

    logger._sonic_loop_trim_attached = True  # type: ignore[attr-defined]
    logger._loop_trim_skipped_backend_steps = 0  # type: ignore[attr-defined]
    logger._loop_trim_skipped_terminal_samples = 0  # type: ignore[attr-defined]
    logger._loop_trim_last_terminal_sample_ts = None  # type: ignore[attr-defined]
    logger._loop_trim_headless_live_suppressed = headless_suppressed  # type: ignore[attr-defined]
    logger.log_step = MethodType(_trimmed_log_step, logger)  # type: ignore[method-assign]
    return loop_trim_logger_stats(logger)


def loop_trim_logger_stats(logger: Any) -> dict[str, Any]:
    """Return audit stats for ``runtime_manifest['loop_trim']``."""
    return {
        "enabled": bool(getattr(logger, "_sonic_loop_trim_attached", False)),
        "headless_live_suppressed": bool(
            getattr(logger, "_loop_trim_headless_live_suppressed", False)
        ),
        "skipped_backend_steps": int(getattr(logger, "_loop_trim_skipped_backend_steps", 0)),
        "skipped_terminal_samples": int(
            getattr(logger, "_loop_trim_skipped_terminal_samples", 0)
        ),
        "log_interval": int(getattr(logger, "_log_interval", 1)),
    }
