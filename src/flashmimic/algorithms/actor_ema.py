"""Actor parameter and buffer exponential moving averages (EMA) and SWA utilities."""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F


class ActorEMA:
    """Maintain evaluation-only actor state at one or more half-lives.

    The actor remains the source used for optimization and collection.  EMA
    snapshots include every actor ``state_dict`` entry, so BatchNorm buffers
    follow the same update schedule as parameters.
    """

    def __init__(self, actor: nn.Module, half_lives: Sequence[float] = ()) -> None:
        values = tuple(float(value) for value in half_lives)
        if len(set(values)) != len(values) or any(
            not math.isfinite(value) or value <= 0 for value in values
        ):
            raise ValueError("Actor EMA half-lives must be unique positive finite values")
        self.half_lives = values
        self.updates = 0
        self._states = [
            {key: value.detach().clone() for key, value in actor.state_dict().items()}
            for _ in self.half_lives
        ]

    @torch.no_grad()
    def update(self, actor: nn.Module, *, increment_updates: bool = True) -> None:
        """Apply one actor-update sample to every configured EMA snapshot.

        Uses ``torch._foreach_lerp_`` with a Python float weight so CUDA Graph
        capture collapses all floating-point parameter/buffer updates into a
        single kernel with zero host synchronization.
        """
        current = actor.state_dict()
        if any(target.keys() != current.keys() for target in self._states):
            raise ValueError("Actor EMA state keys changed")
        for half_life, state in zip(self.half_lives, self._states):
            alpha = -math.expm1(-math.log(2.0) / half_life)
            fp_targets: list[torch.Tensor] = []
            fp_sources: list[torch.Tensor] = []
            for key, value in current.items():
                target = state[key]
                if target.shape != value.shape or target.dtype != value.dtype:
                    raise ValueError(f"Actor EMA tensor ABI changed: {key}")
                if value.is_floating_point():
                    fp_targets.append(target)
                    fp_sources.append(value.detach())
                else:
                    target.copy_(value)
            if fp_targets:
                try:
                    torch._foreach_lerp_(fp_targets, fp_sources, float(alpha))
                except RuntimeError:
                    for target, source in zip(fp_targets, fp_sources, strict=True):
                        target.lerp_(source, alpha)
        if increment_updates:
            self.updates += 1

    def actor_state_dict(self, half_life: float) -> dict[str, torch.Tensor]:
        """Return a detached copy of one EMA actor snapshot."""
        try:
            index = self.half_lives.index(float(half_life))
        except ValueError as error:
            raise ValueError(f"Unknown actor EMA half-life: {half_life}") from error
        return {key: value.detach().clone() for key, value in self._states[index].items()}

    def live_state_dicts(self) -> tuple[dict[str, torch.Tensor], ...]:
        """Return live EMA storage for in-place distributed synchronization."""
        return tuple(self._states)

    def state_dict(self) -> dict[str, Any]:
        return {
            "half_lives": self.half_lives,
            "updates": self.updates,
            "states": [
                {key: value.detach().clone() for key, value in state.items()}
                for state in self._states
            ],
        }

    def load_state_dict(self, saved: dict[str, Any]) -> None:
        saved_half_lives = tuple(float(value) for value in saved.get("half_lives", ()))
        if saved_half_lives != self.half_lives or len(saved.get("states", ())) != len(self._states):
            raise ValueError("Actor EMA half-life mismatch")
        for target, source in zip(self._states, saved["states"]):
            if target.keys() != source.keys():
                raise ValueError("Actor EMA state keys mismatch")
            for key, value in target.items():
                other = source[key]
                if other.shape != value.shape or other.dtype != value.dtype:
                    raise ValueError(f"Actor EMA tensor ABI mismatch: {key}")
                if other.is_floating_point() and not bool(torch.isfinite(other).all()):
                    raise ValueError(f"Nonfinite actor EMA state: {key}")
                value.copy_(other)
        updates = int(saved.get("updates", 0))
        if updates < 0:
            raise ValueError("Invalid actor EMA update count")
        self.updates = updates


def actor_state_for_ema(
    checkpoint: dict[str, Any], half_life: float | None = None
) -> dict[str, torch.Tensor]:
    """Return raw or selected EMA actor ``state_dict`` from a learner checkpoint."""
    if half_life is None:
        return checkpoint["actor"]
    saved = checkpoint.get("actor_ema")
    if not isinstance(saved, dict):
        raise ValueError("Checkpoint does not contain learner actor EMA state")
    half_lives = tuple(float(value) for value in saved.get("half_lives", ()))
    try:
        index = half_lives.index(float(half_life))
    except ValueError as error:
        raise ValueError(f"Checkpoint does not contain EMA half-life {half_life:g}") from error
    states = saved.get("states", ())
    if index >= len(states):
        raise ValueError("Checkpoint actor EMA state list is truncated")
    return states[index]


def average_actor_states_swa(
    states: Sequence[dict[str, torch.Tensor]],
    *,
    actor: nn.Module | None = None,
    reproject_hyperspherical: bool = True,
    eps: float = 1e-8,
) -> dict[str, torch.Tensor]:
    """Compute unweighted FP64 Stochastic Weight Averaging (SWA) over actor state dicts.

    When ``reproject_hyperspherical=True`` (default), re-projects hyperspherical
    ``UnitLinear`` / SimBaV2 weight rows back onto the unit sphere after arithmetic
    averaging—via ``actor.normalize_parameters()`` when an actor template is supplied,
    or directly on 2D ``*.w.weight`` tensors matching ``UnitLinear.normalize_parameters()``.
    """
    if not states:
        raise ValueError("SWA requires at least one actor state_dict")
    keys = set(states[0].keys())
    if any(set(s.keys()) != keys for s in states[1:]):
        raise ValueError("All SWA actor state_dicts must share identical keys")
    averaged: dict[str, torch.Tensor] = {}
    n = float(len(states))
    for key in states[0]:
        t0 = states[0][key]
        if t0.is_floating_point():
            acc = torch.zeros_like(t0, dtype=torch.float64, device="cpu")
            for s in states:
                val = s[key].detach().to(device="cpu", dtype=torch.float64)
                if not bool(torch.isfinite(val).all()):
                    raise ValueError(f"Non-finite tensor in SWA state_dict key {key!r}")
                acc += val
            averaged[key] = (acc / n).to(dtype=t0.dtype)
        else:
            averaged[key] = states[-1][key].detach().cpu().clone()

    if not reproject_hyperspherical:
        return averaged

    if actor is not None:
        if not hasattr(actor, "normalize_parameters"):
            raise TypeError("SWA actor template must implement normalize_parameters()")
        template = copy.deepcopy(actor).to(device="cpu")
        template.load_state_dict(averaged, strict=True)
        template.normalize_parameters()
        return {k: v.detach().cpu().clone() for k, v in template.state_dict().items()}

    for key, tensor in list(averaged.items()):
        if key.endswith(".w.weight") and tensor.ndim == 2 and tensor.is_floating_point():
            t64 = tensor.to(dtype=torch.float64)
            averaged[key] = F.normalize(t64, dim=-1, eps=float(eps)).to(dtype=tensor.dtype)
    return averaged
