"""Robot- and task-agnostic CPU rollout adapter protocol for async trajectory optimization.

Any robot morphology, simulator, or control task attaches to ``DialMppiSolver`` and
``AsyncCpuToPool`` strictly through this minimal interface without introducing any
robot-specific or task-specific assumptions into the core solver or worker pool.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

PolicyFn = Callable[[np.ndarray], np.ndarray]
TerminalValueFn = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class TaskStateSnapshot:
    """Opaque robot/task-agnostic state snapshot at the start of a TO window.

    Attributes:
        task_id: Human-readable identifier for logging/telemetry (e.g. ``clip_007:f080``).
        state_payload: Adapter-owned dictionary carrying simulator and task state
            needed to deterministically restore and roll out from time ``t=0``.
        obs: Optional current policy observation at the snapshot state (1D float32).
        metadata: Optional auxiliary metrics/tags propagated untouched into results.
    """

    task_id: str
    state_payload: dict[str, Any]
    obs: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BatchRolloutResult:
    """Batch evaluation result for ``K`` candidate action sequences of shape ``(K, H, action_dim)``."""

    returns: np.ndarray  # (K,) float64 cumulative task return over rollout
    survival_steps: np.ndarray  # (K,) int32 valid steps completed before termination (in [0, H])
    done_flags: np.ndarray  # (K,) bool True iff candidate terminated early due to failure
    final_obs: np.ndarray | None = None  # (K, obs_dim) float32 terminal/horizon obs for optional V(s_H)
    completed_flags: np.ndarray | None = None  # (K,) bool True iff task reached natural completion
    physics_steps: int = 0  # Total simulator control steps executed (for throughput telemetry)


@dataclass(frozen=True)
class PolicyRolloutResult:
    """Baseline RL policy rollout result from a snapshot over ``horizon`` control steps."""

    actions: np.ndarray  # (H, action_dim) float32 warm-start action sequence a_pi[0:H]
    total_return: float  # Baseline cumulative task return J_pi
    survival_steps: int  # Baseline valid steps survived L_pi (in [0, H])
    terminated: bool  # True iff baseline policy terminated early due to failure
    completed: bool = False  # True iff baseline policy reached natural completion
    final_obs: np.ndarray | None = None  # (obs_dim,) float32 final observation at horizon/end
    physics_steps: int = 0  # Control steps executed during policy rollout


@runtime_checkable
class CpuRolloutAdapter(Protocol):
    """Minimal robot/task-agnostic contract required by ``DialMppiSolver`` and ``AsyncCpuToPool``."""

    @property
    def action_dim(self) -> int:
        """Dimensionality of the policy/control action vector."""
        ...

    @property
    def action_low(self) -> np.ndarray:
        """Lower action bounds with shape ``(action_dim,)``."""
        ...

    @property
    def action_high(self) -> np.ndarray:
        """Upper action bounds with shape ``(action_dim,)``."""
        ...

    @property
    def control_dt(self) -> float:
        """Control step duration in seconds."""
        ...

    def rollout_batch(
        self,
        snapshot: TaskStateSnapshot,
        action_seqs: np.ndarray,
    ) -> BatchRolloutResult:
        """Roll out ``K`` candidate action sequences of shape ``(K, H, action_dim)`` from ``snapshot``."""
        ...

    def rollout_policy(
        self,
        snapshot: TaskStateSnapshot,
        policy_fn: PolicyFn,
        horizon: int,
    ) -> PolicyRolloutResult:
        """Roll out ``policy_fn(obs) -> action`` from ``snapshot`` for up to ``horizon`` steps."""
        ...


__all__ = [
    "BatchRolloutResult",
    "CpuRolloutAdapter",
    "PolicyFn",
    "PolicyRolloutResult",
    "TaskStateSnapshot",
    "TerminalValueFn",
]
