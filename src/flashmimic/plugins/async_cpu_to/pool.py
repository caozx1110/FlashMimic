"""Non-blocking asynchronous CPU worker pool for trajectory optimization.

Spawns ``num_workers`` isolated CPU processes (``mp.get_context("spawn")``),
pins each worker strictly to a dedicated non-main CPU core via
``os.sched_setaffinity`` (on platforms supporting it), and exposes strictly
non-blocking methods so the GPU training loop NEVER stalls on CPU TO workers.

Contains ZERO robot-specific or task-specific assumptions.
"""

from __future__ import annotations

import ctypes
import multiprocessing as mp
import os
import queue
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .adapter import CpuRolloutAdapter, PolicyFn, TaskStateSnapshot, TerminalValueFn
from .config import DialMppiConfig
from .solver import DialMppiSolver, SolveResult


@dataclass(frozen=True)
class WinningTrajectory:
    """Winning CPU-discovered action sequence returned to the caller."""

    snapshot: TaskStateSnapshot
    action_seq: np.ndarray  # (H, action_dim) float32
    to_return: float
    to_survival: int
    to_terminated: bool
    baseline_return: float
    baseline_survival: int
    baseline_terminated: bool
    survival_gain: int
    return_gain: float
    solve_time_s: float
    physics_steps: int
    worker_id: int
    policy_version: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


def select_worker_cpu_ids(
    num_workers: int,
    *,
    explicit_cpu_ids: Sequence[int] | None = None,
    reserve_main_cpus: int = 4,
) -> tuple[int, ...]:
    """Choose dedicated CPU core IDs for TO workers without overlapping main-process cores.

    On Linux, inspects ``os.sched_getaffinity(0)`` (respecting cgroup/SLURM/Docker masks)
    and reserves the first ``reserve_main_cpus`` cores for the main GPU training process.
    """
    n = int(num_workers)
    if n < 1:
        raise ValueError(f"num_workers must be >= 1, got {n}")
    if explicit_cpu_ids is not None:
        ids = tuple(int(c) for c in explicit_cpu_ids)
        if not ids:
            raise ValueError("explicit_cpu_ids must be non-empty when specified")
        return tuple(ids[i % len(ids)] for i in range(n))

    avail: list[int]
    if hasattr(os, "sched_getaffinity"):
        try:
            avail = sorted(int(c) for c in os.sched_getaffinity(0))
        except OSError:
            avail = list(range(os.cpu_count() or 1))
    else:
        avail = list(range(os.cpu_count() or 1))

    reserve = max(0, int(reserve_main_cpus))
    if len(avail) > reserve:
        dedicated = avail[reserve:]
    else:
        dedicated = avail
    if not dedicated:
        return tuple(range(n))
    return tuple(dedicated[i % len(dedicated)] for i in range(n))


def _pin_current_process(cpu_id: int | None) -> bool:
    if cpu_id is None or not hasattr(os, "sched_setaffinity"):
        return False
    try:
        os.sched_setaffinity(0, {int(cpu_id)})
        return True
    except (OSError, PermissionError, ValueError):
        return False


def _configure_worker_single_thread_env() -> None:
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[var] = "1"
    # Keep CPU workers strictly off CUDA devices.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""


def _worker_main(
    worker_id: int,
    cpu_id: int | None,
    adapter_factory: Callable[..., CpuRolloutAdapter],
    adapter_kwargs: dict[str, Any],
    policy_factory: Callable[..., Any] | None,
    policy_kwargs: dict[str, Any] | None,
    solver_cfg: DialMppiConfig,
    transient_payload_keys: tuple[str, ...],
    task_queue: Any,
    result_queue: Any,
    weight_queue: Any,
    stop_event: Any,
    ready_event: Any,
    counters: dict[str, Any],
) -> None:
    _configure_worker_single_thread_env()
    _pin_current_process(cpu_id)

    try:
        import torch

        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    except ImportError:
        pass

    adapter = adapter_factory(**adapter_kwargs)
    policy_holder: Any = None
    if policy_factory is not None:
        policy_holder = policy_factory(**(policy_kwargs or {}))
    solver = DialMppiSolver(solver_cfg)
    rng = np.random.default_rng(int(solver_cfg.seed) + 10007 * (worker_id + 1))
    policy_version = 0

    ready_event.set()

    def _poll_latest_weights() -> None:
        nonlocal policy_version
        latest = None
        while True:
            try:
                latest = weight_queue.get_nowait()
            except queue.Empty:
                break
        if latest is not None and policy_holder is not None:
            version, payload = latest
            updater = getattr(policy_holder, "update_weights", None)
            if callable(updater):
                updater(payload)
                policy_version = int(version)

    def _resolve_policy_fn() -> PolicyFn | None:
        if policy_holder is None:
            return None
        if callable(policy_holder):
            return policy_holder
        fn = getattr(policy_holder, "act", None)
        return fn if callable(fn) else None

    def _resolve_value_fn() -> TerminalValueFn | None:
        if policy_holder is None:
            return None
        fn = getattr(policy_holder, "terminal_value", None)
        return fn if callable(fn) else None

    while not stop_event.is_set():
        _poll_latest_weights()
        try:
            item = task_queue.get(timeout=0.05)
        except queue.Empty:
            continue
        if item is None:
            break
        snapshot: TaskStateSnapshot = item
        _poll_latest_weights()

        try:
            res: SolveResult = solver.solve(
                adapter,
                snapshot,
                policy_fn=_resolve_policy_fn(),
                terminal_value_fn=_resolve_value_fn(),
                rng=rng,
            )
        except Exception:
            with counters["errors"].get_lock():
                counters["errors"].value += 1
            continue

        with counters["attempted"].get_lock():
            counters["attempted"].value += 1
        with counters["physics_steps"].get_lock():
            counters["physics_steps"].value += int(res.physics_steps)

        if res.accepted:
            with counters["rescued"].get_lock():
                counters["rescued"].value += 1
            with counters["survival_gain_sum"].get_lock():
                counters["survival_gain_sum"].value += float(res.survival_gain)
            with counters["return_gain_sum"].get_lock():
                counters["return_gain_sum"].value += float(res.return_gain)

            ret_snapshot = snapshot
            if transient_payload_keys and any(k in snapshot.state_payload for k in transient_payload_keys):
                trimmed = {
                    k: v
                    for k, v in snapshot.state_payload.items()
                    if k not in transient_payload_keys
                }
                ret_snapshot = TaskStateSnapshot(
                    task_id=snapshot.task_id,
                    state_payload=trimmed,
                    obs=snapshot.obs,
                    metadata=snapshot.metadata,
                )

            win = WinningTrajectory(
                snapshot=ret_snapshot,
                action_seq=res.action_seq,
                to_return=res.to_return,
                to_survival=res.to_survival,
                to_terminated=res.to_terminated,
                baseline_return=res.baseline_return,
                baseline_survival=res.baseline_survival,
                baseline_terminated=res.baseline_terminated,
                survival_gain=res.survival_gain,
                return_gain=res.return_gain,
                solve_time_s=res.solve_time_s,
                physics_steps=res.physics_steps,
                worker_id=worker_id,
                policy_version=policy_version,
                metadata=res.metadata,
            )
            try:
                result_queue.put_nowait(win)
            except queue.Full:
                # Freshness-first: evict one oldest stale rescue and keep the latest solve.
                try:
                    result_queue.get_nowait()
                except queue.Empty:
                    pass
                with counters["dropped_results"].get_lock():
                    counters["dropped_results"].value += 1
                try:
                    result_queue.put_nowait(win)
                except queue.Full:
                    pass


class AsyncCpuToPool:
    """Strictly non-blocking async CPU process pool running ``DialMppiSolver`` on pinned cores."""

    def __init__(
        self,
        *,
        adapter_factory: Callable[..., CpuRolloutAdapter],
        adapter_kwargs: Mapping[str, Any] | None = None,
        policy_factory: Callable[..., Any] | None = None,
        policy_kwargs: Mapping[str, Any] | None = None,
        solver_cfg: DialMppiConfig | None = None,
        num_workers: int = 8,
        worker_cpu_ids: Sequence[int] | None = None,
        reserve_main_cpus: int = 4,
        task_queue_capacity: int = 64,
        result_queue_capacity: int = 128,
        transient_payload_keys: Sequence[str] = (),
        start_immediately: bool = True,
    ) -> None:
        self._adapter_factory = adapter_factory
        self._adapter_kwargs = dict(adapter_kwargs or {})
        self._policy_factory = policy_factory
        self._policy_kwargs = dict(policy_kwargs or {}) if policy_kwargs is not None else None
        self._solver_cfg = solver_cfg if solver_cfg is not None else DialMppiConfig()
        self._transient_payload_keys = tuple(str(k) for k in transient_payload_keys)
        self.num_workers = int(num_workers)
        self.worker_cpu_ids = select_worker_cpu_ids(
            self.num_workers,
            explicit_cpu_ids=worker_cpu_ids,
            reserve_main_cpus=reserve_main_cpus,
        )
        self._task_queue_capacity = int(task_queue_capacity)
        self._result_queue_capacity = int(result_queue_capacity)

        self._ctx = mp.get_context("spawn")
        self._task_queue: Any = self._ctx.Queue(maxsize=self._task_queue_capacity)
        self._result_queue: Any = self._ctx.Queue(maxsize=self._result_queue_capacity)
        self._weight_queues: list[Any] = [self._ctx.Queue(maxsize=2) for _ in range(self.num_workers)]
        self._stop_event: Any = self._ctx.Event()
        self._ready_events: list[Any] = [self._ctx.Event() for _ in range(self.num_workers)]
        self._counters: dict[str, Any] = {
            "attempted": self._ctx.Value(ctypes.c_int64, 0),
            "rescued": self._ctx.Value(ctypes.c_int64, 0),
            "physics_steps": self._ctx.Value(ctypes.c_int64, 0),
            "dropped_results": self._ctx.Value(ctypes.c_int64, 0),
            "errors": self._ctx.Value(ctypes.c_int64, 0),
            "survival_gain_sum": self._ctx.Value(ctypes.c_double, 0.0),
            "return_gain_sum": self._ctx.Value(ctypes.c_double, 0.0),
        }
        self._processes: list[Any] = []
        self._started = False
        self._closed = False
        self._started_at: float | None = None
        self._submitted_tasks = 0
        self._dropped_tasks = 0
        self._polled_results = 0
        self._policy_version = 0

        if start_immediately:
            self.start()

    def start(self, *, wait_ready_timeout_s: float = 0.0) -> None:
        """Spawn pinned CPU worker processes (non-blocking unless ``wait_ready_timeout_s > 0``)."""
        if self._started or self._closed:
            return
        self._started = True
        self._started_at = time.monotonic()
        for wid in range(self.num_workers):
            cpu_id = self.worker_cpu_ids[wid] if wid < len(self.worker_cpu_ids) else None
            proc = self._ctx.Process(
                target=_worker_main,
                name=f"flashmimic-cpu-to-{wid}",
                args=(
                    wid,
                    cpu_id,
                    self._adapter_factory,
                    self._adapter_kwargs,
                    self._policy_factory,
                    self._policy_kwargs,
                    self._solver_cfg,
                    self._transient_payload_keys,
                    self._task_queue,
                    self._result_queue,
                    self._weight_queues[wid],
                    self._stop_event,
                    self._ready_events[wid],
                    self._counters,
                ),
                daemon=True,
            )
            proc.start()
            self._processes.append(proc)
        if wait_ready_timeout_s > 0.0:
            self.wait_ready(timeout_s=wait_ready_timeout_s)

    def wait_ready(self, timeout_s: float = 30.0) -> bool:
        """Wait up to ``timeout_s`` for all workers to finish initialization (for tests/benchmarks)."""
        deadline = time.monotonic() + float(timeout_s)
        for ev in self._ready_events:
            rem = max(0.0, deadline - time.monotonic())
            if not ev.wait(timeout=rem):
                return False
        return True

    def try_submit_hard_tasks(self, snapshots: Sequence[TaskStateSnapshot]) -> int:
        """Submit hard task snapshots without blocking; silently drops when queue is full.

        Returns the number of snapshots enqueued.
        """
        if self._closed or not self._started:
            return 0
        accepted = 0
        for snap in snapshots:
            try:
                self._task_queue.put_nowait(snap)
                accepted += 1
                self._submitted_tasks += 1
            except queue.Full:
                # Freshness-first: evict one oldest queued snapshot when saturated.
                try:
                    self._task_queue.get_nowait()
                except queue.Empty:
                    pass
                self._dropped_tasks += 1
                try:
                    self._task_queue.put_nowait(snap)
                    accepted += 1
                    self._submitted_tasks += 1
                except queue.Full:
                    pass
        return accepted

    def try_update_policy_weights(self, state_dict_or_onnx_bytes: Any) -> int:
        """Broadcast latest policy weights to all workers without blocking (latest-wins).

        Returns the new policy version integer.
        """
        if self._closed or not self._started:
            return self._policy_version
        self._policy_version += 1
        version = self._policy_version
        msg = (version, state_dict_or_onnx_bytes)
        for wq in self._weight_queues:
            while True:
                try:
                    wq.get_nowait()
                except queue.Empty:
                    break
            try:
                wq.put_nowait(msg)
            except queue.Full:
                pass
        return version

    def poll_winning_sequences(self, max_items: int = 32) -> list[WinningTrajectory]:
        """Drain up to ``max_items`` completed winning trajectories without blocking."""
        if self._closed or not self._started or max_items <= 0:
            return []
        out: list[WinningTrajectory] = []
        for _ in range(int(max_items)):
            try:
                item = self._result_queue.get_nowait()
            except queue.Empty:
                break
            out.append(item)
            self._polled_results += 1
        return out

    def telemetry(self) -> dict[str, Any]:
        """Return live non-blocking pool throughput & rescue telemetry."""
        elapsed = max(
            1e-6,
            (time.monotonic() - self._started_at) if self._started_at is not None else 1e-6,
        )
        attempted = int(self._counters["attempted"].value)
        rescued = int(self._counters["rescued"].value)
        phys_steps = int(self._counters["physics_steps"].value)
        surv_sum = float(self._counters["survival_gain_sum"].value)
        ret_sum = float(self._counters["return_gain_sum"].value)
        alive = sum(1 for p in self._processes if p.is_alive())
        return {
            "num_workers": self.num_workers,
            "workers_alive": alive,
            "worker_cpu_ids": list(self.worker_cpu_ids),
            "elapsed_s": round(elapsed, 3),
            "submitted_tasks": int(self._submitted_tasks),
            "dropped_tasks": int(self._dropped_tasks),
            "polled_results": int(self._polled_results),
            "dropped_results": int(self._counters["dropped_results"].value),
            "worker_errors": int(self._counters["errors"].value),
            "policy_version": int(self._policy_version),
            "solves_attempted": attempted,
            "solves_rescued": rescued,
            "rescue_rate": round(float(rescued) / float(max(attempted, 1)), 6),
            "cpu_physics_steps": phys_steps,
            "cpu_physics_steps_per_sec": round(float(phys_steps) / elapsed, 2),
            "rescues_per_min": round(float(rescued) * 60.0 / elapsed, 3),
            "mean_survival_gain": round(surv_sum / float(max(rescued, 1)), 4),
            "mean_return_gain": round(ret_sum / float(max(rescued, 1)), 4),
        }

    def close(self, timeout_s: float = 5.0) -> None:
        """Cleanly shut down all CPU workers without leaking orphan processes."""
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()

        # Drain task/result/weight queues so workers cannot block on pipe flushes.
        for q in (self._task_queue, self._result_queue, *self._weight_queues):
            while True:
                try:
                    q.get_nowait()
                except Exception:
                    break

        for _ in self._processes:
            try:
                self._task_queue.put_nowait(None)
            except Exception:
                break

        deadline = time.monotonic() + float(timeout_s)
        for proc in self._processes:
            rem = max(0.05, deadline - time.monotonic())
            proc.join(timeout=rem)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=1.0)
            if proc.is_alive():
                try:
                    proc.kill()
                except Exception:
                    pass
                proc.join(timeout=0.5)

        for q in (self._task_queue, self._result_queue, *self._weight_queues):
            try:
                q.close()
                q.cancel_join_thread()
            except Exception:
                pass
        self._processes.clear()

    def __enter__(self) -> AsyncCpuToPool:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = [
    "AsyncCpuToPool",
    "WinningTrajectory",
    "select_worker_cpu_ids",
]
