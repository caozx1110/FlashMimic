"""Opt-in, robot- and task-agnostic asynchronous CPU sampling-based TO plugin.

Implements DIAL-MPC (policy-guided sampling-based trajectory optimization) running on
dedicated pinned idle CPU cores alongside single-GPU FlashMimic training, verified
through live GPU-DR replay slots into an independent static ``PriorRing`` for
zero-recapture RLPD mixed-batch training.

Strictly opt-in: ``async_cpu_to.enabled`` defaults to ``False``.
"""

from __future__ import annotations

from .adapter import (
    BatchRolloutResult,
    CpuRolloutAdapter,
    PolicyFn,
    PolicyRolloutResult,
    TaskStateSnapshot,
    TerminalValueFn,
)
from .config import AsyncCpuToConfig, DialMppiConfig, parse_async_cpu_to_config
from .pool import AsyncCpuToPool, WinningTrajectory, select_worker_cpu_ids
from .prior_ring import PriorRing
from .solver import (
    DialMppiSolver,
    SolveResult,
    build_knot_basis,
    compute_dial_noise_schedule,
)

__all__ = [
    "AsyncCpuToConfig",
    "AsyncCpuToPool",
    "BatchRolloutResult",
    "CpuRolloutAdapter",
    "DialMppiConfig",
    "DialMppiSolver",
    "PolicyFn",
    "PolicyRolloutResult",
    "PriorRing",
    "SolveResult",
    "TaskStateSnapshot",
    "TerminalValueFn",
    "WinningTrajectory",
    "build_knot_basis",
    "compute_dial_noise_schedule",
    "parse_async_cpu_to_config",
    "select_worker_cpu_ids",
]
