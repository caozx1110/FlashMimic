"""0-D CUDA tensor linear reward weight ramp scheduler (Late-Window Delta2a).

Updates persistent 0-D device scaling tensors inside reward terms in-place via ``.fill_()``
on the training-iteration clock, avoiding RewardGraph recaptures and Dynamo recompiles.
Default OFF (spec=None -> zero allocations, zero overhead).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class _TermRampEntry:
    name: str
    base_weight: float
    initial_weight: float
    final_weight: float
    initial_scale: float
    final_scale: float
    scale_tensor: torch.Tensor
    last_scale: float | None = None


def parse_residual_action_acc_ramp(spec: Any) -> dict[str, Any] | None:
    """Validate and normalize opt-in ``algo_params.residual_action_acc_ramp``."""
    if spec is None:
        return None
    if not isinstance(spec, Mapping):
        raise ValueError(f"residual_action_acc_ramp must be a mapping or None, got {type(spec).__name__}")
    allowed = {"start", "end", "terms"}
    keys = set(spec.keys())
    if keys != allowed:
        raise ValueError(
            f"residual_action_acc_ramp requires exact keys {sorted(allowed)}, got {sorted(keys)}"
        )
    start = int(spec["start"])
    end = int(spec["end"])
    if isinstance(spec["start"], bool) or isinstance(spec["end"], bool):
        raise ValueError("residual_action_acc_ramp start/end must be integers, not bool")
    if start < 0 or end <= start:
        raise ValueError(f"residual_action_acc_ramp requires 0 <= start < end, got {start}..{end}")
    raw_terms = spec["terms"]
    if not isinstance(raw_terms, Mapping) or len(raw_terms) == 0:
        raise ValueError("residual_action_acc_ramp.terms must be a non-empty mapping")
    terms: dict[str, dict[str, float]] = {}
    for term_name, term_spec in raw_terms.items():
        if not isinstance(term_name, str) or not term_name:
            raise ValueError(f"Invalid term name in residual_action_acc_ramp.terms: {term_name!r}")
        if not isinstance(term_spec, Mapping) or set(term_spec.keys()) != {"initial", "final"}:
            raise ValueError(
                f"residual_action_acc_ramp.terms[{term_name!r}] requires exact keys ['final', 'initial']"
            )
        init_w = float(term_spec["initial"])
        final_w = float(term_spec["final"])
        if not (math.isfinite(init_w) and math.isfinite(final_w)):
            raise ValueError(
                f"residual_action_acc_ramp.terms[{term_name!r}] initial/final must be finite"
            )
        terms[term_name] = {"initial": init_w, "final": final_w}
    return {"start": start, "end": end, "terms": terms}


class RewardWeightRampController:
    """In-place 0-D device tensor weight-scale updater for RewardGraph-safe delayed ramps."""

    def __init__(self, spec: Mapping[str, Any]) -> None:
        normalized = parse_residual_action_acc_ramp(spec)
        assert normalized is not None
        self.spec: dict[str, Any] = normalized
        self.start: int = int(normalized["start"])
        self.end: int = int(normalized["end"])
        self.terms_spec: dict[str, dict[str, float]] = normalized["terms"]
        self._entries: dict[str, _TermRampEntry] = {}
        self._bound = False

    @property
    def bound(self) -> bool:
        return self._bound

    def frac_at(self, step: int) -> float:
        return min(1.0, max(0.0, float(int(step) - self.start) / float(self.end - self.start)))

    def weight_at(self, term_name: str, step: int) -> float:
        t = self.terms_spec[term_name]
        frac = self.frac_at(step)
        return float(t["initial"]) + frac * (float(t["final"]) - float(t["initial"]))

    def effective_weights_at(self, step: int) -> dict[str, float]:
        return {name: self.weight_at(name, step) for name in self.terms_spec}

    def bind(self, env: Any) -> dict[str, Any]:
        """Bind persistent 0-D device scaling tensors onto ``env.reward_manager`` terms."""
        rm = getattr(env, "reward_manager", None)
        if rm is None:
            rm = getattr(getattr(env, "unwrapped", None), "reward_manager", None)
        if rm is None:
            raise ValueError("RewardWeightRampController requires env.reward_manager")
        device = getattr(rm, "_device", getattr(env, "device", torch.device("cpu")))
        entries: dict[str, _TermRampEntry] = {}
        for name, tspec in self.terms_spec.items():
            cfg = rm.get_term_cfg(name)
            base_weight = float(cfg.weight)
            if not math.isfinite(base_weight) or base_weight == 0.0:
                raise ValueError(
                    f"RewardWeightRampController term {name!r} must have non-zero finite base weight "
                    f"(RewardManager skips weight==0.0), got {base_weight!r}"
                )
            setter = getattr(cfg.func, "set_weight_scale_tensor", None)
            if not callable(setter):
                raise TypeError(
                    f"Reward term {name!r} ({type(cfg.func).__name__}) does not implement "
                    "set_weight_scale_tensor(tensor) for CUDA-Graph-safe ramping"
                )
            init_w = float(tspec["initial"])
            final_w = float(tspec["final"])
            init_scale = init_w / base_weight
            final_scale = final_w / base_weight
            tensor = torch.tensor(init_scale, dtype=torch.float32, device=device)
            setter(tensor)
            entries[name] = _TermRampEntry(
                name=name,
                base_weight=base_weight,
                initial_weight=init_w,
                final_weight=final_w,
                initial_scale=init_scale,
                final_scale=final_scale,
                scale_tensor=tensor,
                last_scale=init_scale,
            )
        self._entries = entries
        self._bound = True
        self.update(0, log=True, force=True)
        return self.summary()

    def update(self, step: int, *, log: bool = True, force: bool = False) -> dict[str, float]:
        """Update all bound 0-D scale tensors in-place via ``.fill_()`` when value changes."""
        if not self._bound:
            raise RuntimeError("RewardWeightRampController.update called before bind(env)")
        step_i = int(step)
        frac = self.frac_at(step_i)
        eff: dict[str, float] = {}
        for name, entry in self._entries.items():
            w = entry.initial_weight + frac * (entry.final_weight - entry.initial_weight)
            scale = w / entry.base_weight
            if force or entry.last_scale is None or scale != entry.last_scale:
                entry.scale_tensor.fill_(float(scale))
                entry.last_scale = float(scale)
            eff[name] = float(w)
        if log and (
            step_i in (0, 1, self.start, self.end)
            or (self.start < step_i < self.end and step_i % 10000 == 0)
        ):
            parts = " ".join(
                f"{n}={eff[n]:.6g}(scale={self._entries[n].last_scale:.6g})"
                for n in self._entries
            )
            print(f"[RewardWeightRamp] step={step_i} {parts}", flush=True)
        return eff

    def scale_tensors(self) -> dict[str, torch.Tensor]:
        return {name: e.scale_tensor for name, e in self._entries.items()}

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "bound": self._bound,
            "start": self.start,
            "end": self.end,
            "tensor_backed": all(
                isinstance(e.scale_tensor, torch.Tensor) and e.scale_tensor.ndim == 0
                for e in self._entries.values()
            )
            and bool(self._entries),
            "terms": {
                name: {
                    "base_weight": e.base_weight,
                    "initial": e.initial_weight,
                    "final": e.final_weight,
                    "initial_scale": e.initial_scale,
                    "final_scale": e.final_scale,
                    "device": str(e.scale_tensor.device),
                }
                for name, e in self._entries.items()
            },
        }
