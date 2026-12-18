"""Robot- and task-agnostic Diffusion-Inspired Annealing MPPI (DIAL-MPC) solver.

Implements policy-guided sampling-based trajectory optimization (DIAL-MPC, Xue et al. 2024)
warm-started from an RL policy rollout ``a_pi[0:H]``:

- Smooth temporal spline/knot residual parameterization (cubic Catmull-Rom or linear knots,
  or direct per-step actions) so high-DoF robots search a low-dimensional smooth correction
  subspace while preserving exact zero-error warm-start fidelity at ``delta_knots == 0``.
- Dual coarse-to-fine noise annealing across diffusion iterations (``traj_beta``) and
  horizon steps (``horizon_beta``), automatically scaled to ``[action_low, action_high]``.
- Reward-scale-invariant MPPI softmax weighting with optional terminal value bootstrap ``V(s_H)``.
- Strict Monotonic Improvement Gate: accepts a trajectory ONLY when it strictly increases
  survival (rescuing an early failure) OR matches/exceeds survival with strictly higher return.

Contains ZERO robot-specific or task-specific assumptions.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .adapter import (
    CpuRolloutAdapter,
    PolicyFn,
    PolicyRolloutResult,
    TaskStateSnapshot,
    TerminalValueFn,
)
from .config import DialMppiConfig


def build_knot_basis(horizon: int, num_knots: int, mode: str = "cubic") -> np.ndarray:
    """Build an ``(H, M)`` interpolation basis matrix mapping ``M`` knots to ``H`` control steps.

    - ``mode="direct"`` or ``num_knots >= horizon``: returns ``I_H`` (direct per-step control).
    - ``mode="linear"``: piecewise-linear interpolation between ``M`` uniformly spaced knots.
    - ``mode="cubic"``: Catmull-Rom cubic spline interpolation (C1 smooth, partition of unity,
      exact knot interpolation, zero external SciPy dependency).
    """
    h = int(horizon)
    if h < 1:
        raise ValueError(f"horizon must be >= 1, got {h}")
    if mode == "direct" or num_knots >= h:
        return np.eye(h, dtype=np.float32)
    m = int(num_knots)
    if m < 1:
        raise ValueError(f"num_knots must be >= 1, got {m}")
    if m == 1:
        return np.ones((h, 1), dtype=np.float32)
    if h == 1:
        out = np.zeros((1, m), dtype=np.float32)
        out[0, 0] = 1.0
        return out

    # Normalized knot parameter s in [0, m - 1]
    s = np.linspace(0.0, float(m - 1), h, dtype=np.float64)
    basis = np.zeros((h, m), dtype=np.float64)

    if mode == "linear" or m == 2:
        for t in range(h):
            idx = min(int(math.floor(s[t])), m - 2)
            u = s[t] - idx
            basis[t, idx] += 1.0 - u
            basis[t, idx + 1] += u
        return basis.astype(np.float32)

    if mode != "cubic":
        raise ValueError(f"Unsupported knot_interp mode {mode!r}")

    # Uniform Catmull-Rom spline with clamped boundary ghost knots (p_{-1} = p_0, p_m = p_{m-1}).
    for t in range(h):
        i1 = min(int(math.floor(s[t])), m - 2)
        u = s[t] - i1
        u2 = u * u
        u3 = u2 * u
        i0 = max(i1 - 1, 0)
        i2 = min(i1 + 1, m - 1)
        i3 = min(i1 + 2, m - 1)

        w0 = -0.5 * u3 + u2 - 0.5 * u
        w1 = 1.5 * u3 - 2.5 * u2 + 1.0
        w2 = -1.5 * u3 + 2.0 * u2 + 0.5 * u
        w3 = 0.5 * u3 - 0.5 * u2

        basis[t, i0] += w0
        basis[t, i1] += w1
        basis[t, i2] += w2
        basis[t, i3] += w3

    return basis.astype(np.float32)


def compute_dial_noise_schedule(
    num_diffuse_steps: int,
    num_knots: int,
    *,
    noise_scale: float,
    traj_beta: float,
    horizon_beta: float,
) -> np.ndarray:
    """Compute ``(N_diffuse, M)`` DIAL-MPC coarse-to-fine noise std matrix.

    Iteration ``0`` is coarsest (largest exploration std); iteration ``N_diffuse - 1`` is finest.
    Later knots receive relatively larger exploration std controlled by ``horizon_beta``.
    """
    n_diff = int(num_diffuse_steps)
    m = int(num_knots)
    schedule = np.empty((n_diff, m), dtype=np.float32)
    denom_i = float(max(n_diff, 1)) * float(traj_beta)
    denom_m = float(max(m, 1)) * float(horizon_beta)
    for it in range(n_diff):
        # Reverse-diffusion index: it=0 -> coarsest (exponent 0), it=n_diff-1 -> finest.
        traj_term = -float(it) / denom_i
        for k in range(m):
            # k = m - 1 (horizon tail) -> exponent 0; k = 0 -> slightly tighter.
            horizon_term = -float(m - 1 - k) / denom_m
            schedule[it, k] = float(noise_scale) * math.exp(traj_term + horizon_term)
    return schedule


@dataclass(frozen=True)
class SolveResult:
    """Outcome of a single ``DialMppiSolver.solve`` call."""

    accepted: bool
    task_id: str
    action_seq: np.ndarray  # (H, action_dim) float32 best action sequence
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
    metadata: dict[str, Any] = field(default_factory=dict)


class DialMppiSolver:
    """Generic policy-guided DIAL-MPC solver operating on any ``CpuRolloutAdapter``."""

    def __init__(self, cfg: DialMppiConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else DialMppiConfig()
        self._basis_cache: dict[tuple[int, int, str], np.ndarray] = {}

    def _get_basis(self, horizon: int) -> np.ndarray:
        cfg = self.cfg
        eff_knots = horizon if cfg.knot_interp == "direct" else min(cfg.num_knots, horizon)
        key = (horizon, eff_knots, cfg.knot_interp)
        basis = self._basis_cache.get(key)
        if basis is None:
            basis = build_knot_basis(horizon, eff_knots, mode=cfg.knot_interp)
            self._basis_cache[key] = basis
        return basis

    def _score_candidates(
        self,
        *,
        returns: np.ndarray,
        survival_steps: np.ndarray,
        done_flags: np.ndarray,
        horizon: int,
        final_obs: np.ndarray | None,
        terminal_value_fn: TerminalValueFn | None,
    ) -> np.ndarray:
        cfg = self.cfg
        scores = np.asarray(returns, dtype=np.float64).copy()
        surv = np.asarray(survival_steps, dtype=np.float64)
        done = np.asarray(done_flags, dtype=np.bool_)

        if terminal_value_fn is not None and final_obs is not None:
            v_term = np.asarray(terminal_value_fn(final_obs), dtype=np.float64).reshape(-1)
            if v_term.shape[0] != scores.shape[0]:
                raise ValueError(
                    f"terminal_value_fn returned {v_term.shape[0]} values, expected {scores.shape[0]}"
                )
            non_term = (~done).astype(np.float64)
            scores = scores + non_term * (cfg.discount ** surv) * v_term

        if cfg.survival_bonus_per_step > 0.0:
            scores = scores + cfg.survival_bonus_per_step * surv
        if cfg.early_termination_penalty > 0.0:
            lost_steps = np.maximum(0.0, float(horizon) - surv)
            scores = scores - cfg.early_termination_penalty * done.astype(np.float64) * lost_steps
        return scores

    def _passes_monotonic_gate(
        self,
        *,
        to_survival: int,
        to_return: float,
        to_terminated: bool,
        base_survival: int,
        base_return: float,
        base_terminated: bool,
    ) -> bool:
        """Strict Monotonic Improvement Gate:

        Accept ONLY IF:
          1. ``to_survival >= base_survival + min_survival_gain`` (strictly rescues earlier failure), OR
          2. ``to_survival >= base_survival`` AND (not worse termination status)
             AND ``to_return > base_return + min_return_gain``.
        """
        if to_survival >= base_survival + self.cfg.min_survival_gain:
            return True
        if to_survival >= base_survival and (not to_terminated or base_terminated):
            if to_return > base_return + self.cfg.min_return_gain:
                return True
        return False

    def solve(
        self,
        adapter: CpuRolloutAdapter,
        snapshot: TaskStateSnapshot,
        *,
        policy_fn: PolicyFn | None = None,
        warm_start_actions: np.ndarray | None = None,
        terminal_value_fn: TerminalValueFn | None = None,
        rng: np.random.Generator | None = None,
        horizon_override: int | None = None,
    ) -> SolveResult:
        """Optimize an action sequence from ``snapshot`` with strict monotonic gating."""
        t0 = time.perf_counter()
        cfg = self.cfg
        horizon = int(cfg.horizon_steps if horizon_override is None else horizon_override)
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")

        act_dim = int(adapter.action_dim)
        low = np.asarray(adapter.action_low, dtype=np.float32).reshape(act_dim)
        high = np.asarray(adapter.action_high, dtype=np.float32).reshape(act_dim)
        half_span = np.maximum(0.5 * (high - low), np.float32(1e-6))
        midpoint = 0.5 * (low + high)

        gen = rng if rng is not None else np.random.default_rng(cfg.seed)
        total_physics_steps = 0

        # 1. Baseline rollout (warm-start a_pi[0:H] and strict monotonic gate reference)
        baseline: PolicyRolloutResult | None = None
        if policy_fn is not None:
            baseline = adapter.rollout_policy(snapshot, policy_fn, horizon)
            base_actions = np.asarray(baseline.actions, dtype=np.float32)
            if base_actions.shape != (horizon, act_dim):
                raise ValueError(
                    f"rollout_policy returned actions shape {base_actions.shape}, "
                    f"expected {(horizon, act_dim)}"
                )
            base_actions = np.clip(base_actions, low, high)
            base_return = float(baseline.total_return)
            base_survival = int(baseline.survival_steps)
            base_terminated = bool(baseline.terminated)
            total_physics_steps += int(baseline.physics_steps or base_survival)
        else:
            if warm_start_actions is not None:
                base_actions = np.clip(
                    np.asarray(warm_start_actions, dtype=np.float32).reshape(horizon, act_dim),
                    low,
                    high,
                )
            else:
                base_actions = np.broadcast_to(midpoint, (horizon, act_dim)).copy()
            eval_base = adapter.rollout_batch(snapshot, base_actions[None, :, :])
            base_return = float(eval_base.returns[0])
            base_survival = int(eval_base.survival_steps[0])
            base_terminated = bool(eval_base.done_flags[0])
            total_physics_steps += int(eval_base.physics_steps or base_survival)

        # 2. Residual spline/knot parameterization: U = clip(base_actions + B @ delta_Y, low, high)
        basis = self._get_basis(horizon)  # (H, M)
        num_knots = int(basis.shape[1])
        delta_mean = np.zeros((num_knots, act_dim), dtype=np.float32)
        noise_schedule = compute_dial_noise_schedule(
            cfg.num_diffuse_steps,
            num_knots,
            noise_scale=cfg.noise_scale,
            traj_beta=cfg.traj_beta,
            horizon_beta=cfg.horizon_beta,
        )

        # Track best evaluated candidate across all diffusion iterations.
        best_actions = base_actions.copy()
        best_return = base_return
        best_survival = base_survival
        best_terminated = base_terminated
        best_score = float(
            self._score_candidates(
                returns=np.asarray([base_return], dtype=np.float64),
                survival_steps=np.asarray([base_survival], dtype=np.int32),
                done_flags=np.asarray([base_terminated], dtype=np.bool_),
                horizon=horizon,
                final_obs=None,
                terminal_value_fn=None,
            )[0]
        )

        k_samples = int(cfg.num_samples)
        for diff_idx in range(cfg.num_diffuse_steps):
            # Noise scaled per knot & action range -> (1, M, D)
            sigma = noise_schedule[diff_idx][:, None] * half_span[None, :]
            eps = gen.standard_normal((k_samples, num_knots, act_dim), dtype=np.float32)
            if cfg.keep_mean_candidate:
                eps[0].fill(0.0)

            delta_knots = delta_mean[None, :, :] + eps * sigma[None, :, :]  # (K, M, D)
            # Interpolate knots -> (K, H, D) via fast batched einsum/matmul
            delta_u = np.einsum("hm,kmd->khd", basis, delta_knots, optimize=True)
            cand_actions = np.clip(base_actions[None, :, :] + delta_u, low, high).astype(
                np.float32, copy=False
            )

            batch_res = adapter.rollout_batch(snapshot, cand_actions)
            total_physics_steps += int(
                batch_res.physics_steps or int(np.sum(batch_res.survival_steps))
            )

            scores = self._score_candidates(
                returns=batch_res.returns,
                survival_steps=batch_res.survival_steps,
                done_flags=batch_res.done_flags,
                horizon=horizon,
                final_obs=batch_res.final_obs,
                terminal_value_fn=terminal_value_fn,
            )

            # Update all-time elite tracker using strict lexicographic/score priority.
            iter_best = int(np.argmax(scores))
            cand_surv = int(batch_res.survival_steps[iter_best])
            cand_ret = float(batch_res.returns[iter_best])
            cand_done = bool(batch_res.done_flags[iter_best])
            cand_score = float(scores[iter_best])
            if (
                cand_surv > best_survival
                or (cand_surv == best_survival and not cand_done and best_terminated)
                or (cand_surv == best_survival and cand_done == best_terminated and cand_score > best_score)
            ):
                best_actions = cand_actions[iter_best].copy()
                best_return = cand_ret
                best_survival = cand_surv
                best_terminated = cand_done
                best_score = cand_score

            # Scale-invariant MPPI softmax weights
            finite_mask = np.isfinite(scores)
            if not np.any(finite_mask):
                continue
            safe_scores = np.where(finite_mask, scores, -1e12)
            s_max = float(np.max(safe_scores))
            s_std = float(np.std(safe_scores[finite_mask]))
            denom = max(s_std, 1e-6) * float(cfg.temperature)
            logits = np.clip((safe_scores - s_max) / denom, -60.0, 0.0)
            weights = np.exp(logits) * finite_mask.astype(np.float64)
            w_sum = float(np.sum(weights))
            if w_sum <= 0.0 or not math.isfinite(w_sum):
                continue
            weights /= w_sum
            delta_mean = np.tensordot(weights.astype(np.float32), delta_knots, axes=(0, 0))

        # 3. Evaluate final annealed mean trajectory and keep whichever beats the other.
        mean_u = np.clip(base_actions + basis @ delta_mean, low, high).astype(np.float32)
        mean_res = adapter.rollout_batch(snapshot, mean_u[None, :, :])
        total_physics_steps += int(mean_res.physics_steps or int(mean_res.survival_steps[0]))
        mean_ret = float(mean_res.returns[0])
        mean_surv = int(mean_res.survival_steps[0])
        mean_done = bool(mean_res.done_flags[0])
        mean_score = float(
            self._score_candidates(
                returns=mean_res.returns,
                survival_steps=mean_res.survival_steps,
                done_flags=mean_res.done_flags,
                horizon=horizon,
                final_obs=mean_res.final_obs,
                terminal_value_fn=terminal_value_fn,
            )[0]
        )
        if (
            mean_surv > best_survival
            or (mean_surv == best_survival and not mean_done and best_terminated)
            or (mean_surv == best_survival and mean_done == best_terminated and mean_score > best_score)
        ):
            best_actions = mean_u
            best_return = mean_ret
            best_survival = mean_surv
            best_terminated = mean_done

        accepted = self._passes_monotonic_gate(
            to_survival=best_survival,
            to_return=best_return,
            to_terminated=best_terminated,
            base_survival=base_survival,
            base_return=base_return,
            base_terminated=base_terminated,
        )

        solve_time_s = time.perf_counter() - t0
        return SolveResult(
            accepted=accepted,
            task_id=snapshot.task_id,
            action_seq=best_actions,
            to_return=best_return,
            to_survival=best_survival,
            to_terminated=best_terminated,
            baseline_return=base_return,
            baseline_survival=base_survival,
            baseline_terminated=base_terminated,
            survival_gain=int(best_survival - base_survival),
            return_gain=float(best_return - base_return),
            solve_time_s=solve_time_s,
            physics_steps=total_physics_steps,
            metadata=dict(snapshot.metadata),
        )


__all__ = [
    "DialMppiSolver",
    "SolveResult",
    "build_knot_basis",
    "compute_dial_noise_schedule",
]
