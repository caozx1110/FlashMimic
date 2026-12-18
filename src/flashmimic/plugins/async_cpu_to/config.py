"""Configuration schema and parser for the opt-in ``async_cpu_to`` plugin.

Robot- and task-agnostic: contains zero robot-specific or task-specific constants.
Defaults strictly to ``enabled=False`` so baseline FlashMimic training, evaluation,
and tests have zero behavioral change and zero overhead unless explicitly opted in.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

try:
    from omegaconf import DictConfig, OmegaConf
except ImportError:  # pragma: no cover
    DictConfig = ()  # type: ignore[assignment,misc]
    OmegaConf = None  # type: ignore[assignment]


@dataclass(frozen=True)
class DialMppiConfig:
    """Hyperparameters for generic DIAL-MPC (policy-guided sampling-based TO)."""

    horizon_steps: int = 24
    num_samples: int = 32
    num_diffuse_steps: int = 4
    num_knots: int = 6
    knot_interp: str = "cubic"  # "cubic" | "linear" | "direct"
    noise_scale: float = 0.35
    traj_beta: float = 1.0
    horizon_beta: float = 2.0
    temperature: float = 0.2
    discount: float = 0.96
    early_termination_penalty: float = 1.0
    survival_bonus_per_step: float = 0.0
    min_survival_gain: int = 1
    min_return_gain: float = 0.05
    keep_mean_candidate: bool = True
    seed: int = 42

    def __post_init__(self) -> None:
        if self.horizon_steps < 1:
            raise ValueError(f"horizon_steps must be >= 1, got {self.horizon_steps}")
        if self.num_samples < 2:
            raise ValueError(f"num_samples must be >= 2, got {self.num_samples}")
        if self.num_diffuse_steps < 1:
            raise ValueError(f"num_diffuse_steps must be >= 1, got {self.num_diffuse_steps}")
        if self.num_knots < 1:
            raise ValueError(f"num_knots must be >= 1, got {self.num_knots}")
        if self.knot_interp not in ("cubic", "linear", "direct"):
            raise ValueError(
                f"knot_interp must be 'cubic', 'linear', or 'direct', got {self.knot_interp!r}"
            )
        if not (math.isfinite(self.noise_scale) and self.noise_scale > 0.0):
            raise ValueError(f"noise_scale must be finite and > 0, got {self.noise_scale}")
        if not (math.isfinite(self.traj_beta) and self.traj_beta > 0.0):
            raise ValueError(f"traj_beta must be finite and > 0, got {self.traj_beta}")
        if not (math.isfinite(self.horizon_beta) and self.horizon_beta > 0.0):
            raise ValueError(f"horizon_beta must be finite and > 0, got {self.horizon_beta}")
        if not (math.isfinite(self.temperature) and self.temperature > 0.0):
            raise ValueError(f"temperature must be finite and > 0, got {self.temperature}")
        if not (math.isfinite(self.discount) and 0.0 < self.discount <= 1.0):
            raise ValueError(f"discount must be in (0, 1], got {self.discount}")
        if not (math.isfinite(self.early_termination_penalty) and self.early_termination_penalty >= 0.0):
            raise ValueError(
                f"early_termination_penalty must be >= 0, got {self.early_termination_penalty}"
            )
        if not (math.isfinite(self.survival_bonus_per_step) and self.survival_bonus_per_step >= 0.0):
            raise ValueError(
                f"survival_bonus_per_step must be >= 0, got {self.survival_bonus_per_step}"
            )
        if self.min_survival_gain < 1:
            raise ValueError(f"min_survival_gain must be >= 1, got {self.min_survival_gain}")
        if not math.isfinite(self.min_return_gain):
            raise ValueError(f"min_return_gain must be finite, got {self.min_return_gain}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "horizon_steps": int(self.horizon_steps),
            "num_samples": int(self.num_samples),
            "num_diffuse_steps": int(self.num_diffuse_steps),
            "num_knots": int(self.num_knots),
            "knot_interp": str(self.knot_interp),
            "noise_scale": float(self.noise_scale),
            "traj_beta": float(self.traj_beta),
            "horizon_beta": float(self.horizon_beta),
            "temperature": float(self.temperature),
            "discount": float(self.discount),
            "early_termination_penalty": float(self.early_termination_penalty),
            "survival_bonus_per_step": float(self.survival_bonus_per_step),
            "min_survival_gain": int(self.min_survival_gain),
            "min_return_gain": float(self.min_return_gain),
            "keep_mean_candidate": bool(self.keep_mean_candidate),
            "seed": int(self.seed),
        }


@dataclass(frozen=True)
class AsyncCpuToConfig:
    """Validated top-level configuration for the opt-in ``async_cpu_to`` plugin."""

    enabled: bool = False
    # CPU worker pool settings
    num_workers: int = 8
    worker_cpu_ids: tuple[int, ...] | None = None
    reserve_main_cpus: int = 4
    task_queue_capacity: int = 64
    result_queue_capacity: int = 128
    weight_sync_interval: int = 1000
    # Snapshot harvesting settings
    monitored_envs: int = 16
    pre_failure_lead_steps: int = 12
    snapshot_poll_interval: int = 8
    max_submit_per_poll: int = 4
    # GPU native replay verification bridge
    replay_env_slots: int = 8
    paired_gpu_baseline: bool = True
    min_verified_steps: int = 12
    gpu_min_return_gain: float = 0.0
    # Static GPU PriorRing & RLPD mixed sampling
    warmup_steps: int = 0
    prior_capacity: int = 65536
    max_transition_age_steps: int = 0
    min_prior_size: int = 512
    prior_ratio: float = 0.05
    prior_ratio_end: float | None = None
    prior_ratio_anneal_start: int = 0
    prior_ratio_anneal_steps: int = 0
    # Generic DIAL-MPC solver parameters
    solver: DialMppiConfig = DialMppiConfig()

    def __post_init__(self) -> None:
        if not self.enabled:
            return
        if self.num_workers < 1:
            raise ValueError(f"async_cpu_to.num_workers must be >= 1, got {self.num_workers}")
        if self.reserve_main_cpus < 0:
            raise ValueError(
                f"async_cpu_to.reserve_main_cpus must be >= 0, got {self.reserve_main_cpus}"
            )
        if self.task_queue_capacity < 1 or self.result_queue_capacity < 1:
            raise ValueError("async_cpu_to queue capacities must be >= 1")
        if self.weight_sync_interval < 1:
            raise ValueError(
                f"async_cpu_to.weight_sync_interval must be >= 1, got {self.weight_sync_interval}"
            )
        if self.monitored_envs < 1:
            raise ValueError(
                f"async_cpu_to.monitored_envs must be >= 1, got {self.monitored_envs}"
            )
        if self.pre_failure_lead_steps < 0:
            raise ValueError(
                f"async_cpu_to.pre_failure_lead_steps must be >= 0, got {self.pre_failure_lead_steps}"
            )
        if self.snapshot_poll_interval < 1:
            raise ValueError(
                f"async_cpu_to.snapshot_poll_interval must be >= 1, got {self.snapshot_poll_interval}"
            )
        if self.max_submit_per_poll < 1:
            raise ValueError(
                f"async_cpu_to.max_submit_per_poll must be >= 1, got {self.max_submit_per_poll}"
            )
        if self.replay_env_slots < 0:
            raise ValueError(
                f"async_cpu_to.replay_env_slots must be >= 0, got {self.replay_env_slots}"
            )
        if self.paired_gpu_baseline and self.replay_env_slots > 0 and self.replay_env_slots % 2 != 0:
            raise ValueError(
                f"async_cpu_to.replay_env_slots must be even when paired_gpu_baseline=True, "
                f"got {self.replay_env_slots}"
            )
        if self.min_verified_steps < 1:
            raise ValueError(
                f"async_cpu_to.min_verified_steps must be >= 1, got {self.min_verified_steps}"
            )
        if self.warmup_steps < 0:
            raise ValueError(
                f"async_cpu_to.warmup_steps must be >= 0, got {self.warmup_steps}"
            )
        if self.prior_capacity < 64:
            raise ValueError(
                f"async_cpu_to.prior_capacity must be >= 64, got {self.prior_capacity}"
            )
        if self.max_transition_age_steps < 0:
            raise ValueError(
                f"async_cpu_to.max_transition_age_steps must be >= 0, got {self.max_transition_age_steps}"
            )
        if self.min_prior_size < 1 or self.min_prior_size > self.prior_capacity:
            raise ValueError(
                f"async_cpu_to.min_prior_size must be in [1, prior_capacity], got {self.min_prior_size}"
            )
        if not (math.isfinite(self.prior_ratio) and 0.0 <= self.prior_ratio < 1.0):
            raise ValueError(f"async_cpu_to.prior_ratio must be in [0, 1), got {self.prior_ratio}")
        if self.prior_ratio_end is not None and not (
            math.isfinite(self.prior_ratio_end) and 0.0 <= self.prior_ratio_end < 1.0
        ):
            raise ValueError(
                f"async_cpu_to.prior_ratio_end must be in [0, 1), got {self.prior_ratio_end}"
            )
        if self.prior_ratio_anneal_start < 0:
            raise ValueError(
                f"async_cpu_to.prior_ratio_anneal_start must be >= 0, got {self.prior_ratio_anneal_start}"
            )
        if self.prior_ratio_anneal_steps < 0:
            raise ValueError(
                f"async_cpu_to.prior_ratio_anneal_steps must be >= 0, got {self.prior_ratio_anneal_steps}"
            )

    @property
    def max_prior_ratio(self) -> float:
        """Maximum possible RLPD prior ratio across the schedule (for static CUDA-Graph sizing)."""
        if self.prior_ratio_end is None or self.prior_ratio_anneal_steps <= 0:
            return float(self.prior_ratio)
        return float(max(self.prior_ratio, self.prior_ratio_end))

    def is_mixing_finished(self, iteration: int) -> bool:
        """Return True once RLPD prior mixing has permanently annealed to 0.0."""
        return bool(
            self.prior_ratio_end is not None
            and float(self.prior_ratio_end) <= 0.0
            and int(self.prior_ratio_anneal_steps) > 0
            and int(iteration) >= int(self.prior_ratio_anneal_start) + int(self.prior_ratio_anneal_steps)
        )

    def prior_ratio_for_iteration(self, iteration: int) -> float:
        """Return optionally annealed RLPD prior mixing ratio in [0, 1)."""
        if int(iteration) < int(self.warmup_steps):
            return 0.0
        if self.prior_ratio_end is None or self.prior_ratio_anneal_steps <= 0:
            return float(self.prior_ratio)
        rel = float(int(iteration) - int(self.prior_ratio_anneal_start))
        frac = min(1.0, max(0.0, rel / float(self.prior_ratio_anneal_steps)))
        return float(self.prior_ratio + frac * (self.prior_ratio_end - self.prior_ratio))

    def manifest(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "num_workers": int(self.num_workers),
            "worker_cpu_ids": list(self.worker_cpu_ids) if self.worker_cpu_ids is not None else None,
            "reserve_main_cpus": int(self.reserve_main_cpus),
            "task_queue_capacity": int(self.task_queue_capacity),
            "result_queue_capacity": int(self.result_queue_capacity),
            "weight_sync_interval": int(self.weight_sync_interval),
            "monitored_envs": int(self.monitored_envs),
            "pre_failure_lead_steps": int(self.pre_failure_lead_steps),
            "snapshot_poll_interval": int(self.snapshot_poll_interval),
            "max_submit_per_poll": int(self.max_submit_per_poll),
            "replay_env_slots": int(self.replay_env_slots),
            "paired_gpu_baseline": bool(self.paired_gpu_baseline),
            "min_verified_steps": int(self.min_verified_steps),
            "gpu_min_return_gain": float(self.gpu_min_return_gain),
            "warmup_steps": int(self.warmup_steps),
            "prior_capacity": int(self.prior_capacity),
            "max_transition_age_steps": int(self.max_transition_age_steps),
            "min_prior_size": int(self.min_prior_size),
            "prior_ratio": float(self.prior_ratio),
            "prior_ratio_end": None if self.prior_ratio_end is None else float(self.prior_ratio_end),
            "prior_ratio_anneal_start": int(self.prior_ratio_anneal_start),
            "prior_ratio_anneal_steps": int(self.prior_ratio_anneal_steps),
            "solver": self.solver.to_dict(),
        }


def _to_plain_mapping(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    if OmegaConf is not None and isinstance(raw, DictConfig):
        raw = OmegaConf.to_container(raw, resolve=True)
    if isinstance(raw, bool):
        return {"enabled": raw}
    if not isinstance(raw, Mapping):
        raise TypeError(f"async_cpu_to config must be a bool or mapping, got {type(raw).__name__}")
    return dict(raw)


def parse_async_cpu_to_config(cfg: Any) -> AsyncCpuToConfig:
    """Parse ``async_cpu_to`` from a full config tree, ``training.async_cpu_to``, or direct mapping.

    Returns ``AsyncCpuToConfig(enabled=False)`` whenever absent or explicitly disabled.
    """
    if cfg is None:
        return AsyncCpuToConfig(enabled=False)
    if isinstance(cfg, AsyncCpuToConfig):
        return cfg

    raw: Any = None
    if OmegaConf is not None and isinstance(cfg, DictConfig):
        raw = OmegaConf.select(cfg, "async_cpu_to", default=None)
        if raw is None:
            raw = OmegaConf.select(cfg, "training.async_cpu_to", default=None)
        if raw is None and "enabled" in cfg:
            raw = cfg
    elif isinstance(cfg, Mapping):
        if "async_cpu_to" in cfg:
            raw = cfg.get("async_cpu_to")
        elif isinstance(cfg.get("training"), Mapping) and "async_cpu_to" in cfg["training"]:
            raw = cfg["training"].get("async_cpu_to")
        elif "enabled" in cfg:
            raw = cfg
    elif isinstance(cfg, bool):
        raw = cfg
    else:
        raise TypeError(f"Unsupported async_cpu_to config container: {type(cfg).__name__}")

    data = _to_plain_mapping(raw)
    if data is None or not bool(data.get("enabled", False)):
        return AsyncCpuToConfig(enabled=False)

    solver_raw = _to_plain_mapping(data.get("solver")) or {}
    solver_cfg = DialMppiConfig(
        horizon_steps=int(solver_raw.get("horizon_steps", 24)),
        num_samples=int(solver_raw.get("num_samples", 32)),
        num_diffuse_steps=int(solver_raw.get("num_diffuse_steps", 4)),
        num_knots=int(solver_raw.get("num_knots", 6)),
        knot_interp=str(solver_raw.get("knot_interp", "cubic")),
        noise_scale=float(solver_raw.get("noise_scale", 0.35)),
        traj_beta=float(solver_raw.get("traj_beta", 1.0)),
        horizon_beta=float(solver_raw.get("horizon_beta", 2.0)),
        temperature=float(solver_raw.get("temperature", 0.2)),
        discount=float(solver_raw.get("discount", 0.96)),
        early_termination_penalty=float(solver_raw.get("early_termination_penalty", 1.0)),
        survival_bonus_per_step=float(solver_raw.get("survival_bonus_per_step", 0.0)),
        min_survival_gain=int(solver_raw.get("min_survival_gain", 1)),
        min_return_gain=float(solver_raw.get("min_return_gain", 0.05)),
        keep_mean_candidate=bool(solver_raw.get("keep_mean_candidate", True)),
        seed=int(solver_raw.get("seed", 42)),
    )

    cpu_ids_raw = data.get("worker_cpu_ids")
    worker_cpu_ids: tuple[int, ...] | None = None
    if cpu_ids_raw is not None:
        if isinstance(cpu_ids_raw, (str, bytes)) or not isinstance(cpu_ids_raw, Sequence):
            raise ValueError(f"async_cpu_to.worker_cpu_ids must be a sequence of ints, got {cpu_ids_raw!r}")
        worker_cpu_ids = tuple(int(c) for c in cpu_ids_raw)

    prior_ratio_end_raw = data.get("prior_ratio_end")
    return AsyncCpuToConfig(
        enabled=True,
        num_workers=int(data.get("num_workers", 8)),
        worker_cpu_ids=worker_cpu_ids,
        reserve_main_cpus=int(data.get("reserve_main_cpus", 4)),
        task_queue_capacity=int(data.get("task_queue_capacity", 64)),
        result_queue_capacity=int(data.get("result_queue_capacity", 128)),
        weight_sync_interval=int(data.get("weight_sync_interval", 1000)),
        monitored_envs=int(data.get("monitored_envs", 16)),
        pre_failure_lead_steps=int(data.get("pre_failure_lead_steps", 12)),
        snapshot_poll_interval=int(data.get("snapshot_poll_interval", 8)),
        max_submit_per_poll=int(data.get("max_submit_per_poll", 4)),
        replay_env_slots=int(data.get("replay_env_slots", 8)),
        paired_gpu_baseline=bool(data.get("paired_gpu_baseline", True)),
        min_verified_steps=int(data.get("min_verified_steps", 12)),
        gpu_min_return_gain=float(data.get("gpu_min_return_gain", 0.0)),
        warmup_steps=int(data.get("warmup_steps", 0)),
        prior_capacity=int(data.get("prior_capacity", 65536)),
        max_transition_age_steps=int(data.get("max_transition_age_steps", 0)),
        min_prior_size=int(data.get("min_prior_size", 512)),
        prior_ratio=float(data.get("prior_ratio", 0.05)),
        prior_ratio_end=None if prior_ratio_end_raw is None else float(prior_ratio_end_raw),
        prior_ratio_anneal_start=int(data.get("prior_ratio_anneal_start", 0)),
        prior_ratio_anneal_steps=int(data.get("prior_ratio_anneal_steps", 0)),
        solver=solver_cfg,
    )


__all__ = [
    "AsyncCpuToConfig",
    "DialMppiConfig",
    "parse_async_cpu_to_config",
]
