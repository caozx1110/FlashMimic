"""Explicit, serializable curriculum scheduler and 4-clock tracker for FlashMimic.

Single source of truth for progress-driven curricula on a declared clock
(``"wall_clock"`` or ``"updates"`` — never silently mixed):
- Motion sampling (``standard`` / ``fast_decay`` / ``hard_tail`` prototype + critical rewind, and
  piecewise-linear terrain mixture knots).
- Control-delay domain randomization ramp.
- Late-window second-order action smoothness ``acc_weight`` (shape ``(1,)``).
- Target entropy annealing schedule aligned with ``SonicFlashSACLearner``
  (``step = actor_updates * actor_update_every`` on ``total_updates``).
- PER ``alpha`` / ``beta`` formulas matching ``C51PrioritizedSampler`` (including
  ``beta_anneal_steps <= 0 -> beta_start``) plus live device readback checks.
- SWA snapshot windows with final endpoint capture and duplicate-step protection.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import math
from typing import Any, Literal

ProgressClock = Literal["wall_clock", "updates"]
SwaClock = Literal["wall_clock", "updates", "none"]

_VALID_PROGRESS_CLOCKS = frozenset({"wall_clock", "updates"})
_VALID_SWA_CLOCKS = frozenset({"wall_clock", "updates", "none"})
_VALID_SAMPLER_MODES = frozenset({"standard", "fast_decay", "hard_tail"})


def _is_real(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _req_finite(name: str, value: Any) -> float:
    if not _is_real(value) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def _req_pos_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an int >= 1, got {value!r}")
    return int(value)


def _req_unit(name: str, value: Any) -> float:
    out = _req_finite(name, value)
    if not (0.0 <= out <= 1.0):
        raise ValueError(f"{name} must be in [0.0, 1.0], got {value!r}")
    return out


def _req_strict_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a strict bool, got {value!r}")
    return value


def _parse_ramp(name: str, raw: Any) -> tuple[float, float] | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError(f"{name} must be a 2-element [start, end] sequence, got {raw!r}")
    a, b = _req_unit(f"{name}[0]", raw[0]), _req_unit(f"{name}[1]", raw[1])
    if a > b:
        raise ValueError(f"{name} requires start <= end, got {(a, b)!r}")
    return (a, b)


def _parse_knots(name: str, raw: Any) -> tuple[tuple[float, float], ...] | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        raise ValueError(f"{name} must be a non-empty sequence of (frac, prob) pairs, got {raw!r}")
    knots: list[tuple[float, float]] = []
    prev_f = -1.0
    for idx, item in enumerate(raw):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"{name}[{idx}] must be a (frac, prob) pair, got {item!r}")
        f, p = _req_unit(f"{name}[{idx}][0]", item[0]), _req_unit(f"{name}[{idx}][1]", item[1])
        if f <= prev_f:
            raise ValueError(f"{name} fractions must be strictly increasing, got {raw!r}")
        prev_f = f
        knots.append((f, p))
    return tuple(knots)


def eval_sampler_probs(mode: str, progress: float) -> tuple[float, float]:
    """Evaluate ``PrototypeCriticalSampling`` ``(p_core, p_crit)`` at ``progress``."""
    if mode not in _VALID_SAMPLER_MODES:
        raise ValueError(f"unsupported sampler schedule mode: {mode!r}")
    f = min(1.0, max(0.0, _req_finite("progress", progress)))
    if mode == "hard_tail":
        if f <= 0.06:
            return 1.0, 0.0
        if f <= 0.22:
            t = (f - 0.06) / 0.16
            return 1.0 - t, 0.40 * t
        if f <= 0.72:
            return 0.0, 0.40 - 0.22 * (f - 0.22) / 0.50
        return 0.0, 0.18
    if mode == "fast_decay":
        if f <= 0.06:
            return 1.0, 0.0
        if f <= 0.22:
            t = (f - 0.06) / 0.16
            return 1.0 - t, 0.40 * t
        if f <= 0.70:
            return 0.0, 0.40 - 0.32 * (f - 0.22) / 0.48
        return 0.0, 0.08
    if f <= 0.10:
        return 1.0, 0.0
    if f <= 0.30:
        return 1.0 - (f - 0.10) / 0.20, 0.50
    if f <= 0.80:
        return 0.0, 0.50 - 0.40 * (f - 0.30) / 0.50
    return 0.0, 0.10


def eval_piecewise_knots(knots: Sequence[tuple[float, float]], progress: float) -> float:
    """Evaluate a piecewise-linear ``(frac, prob)`` knot schedule at ``progress``."""
    f = min(1.0, max(0.0, _req_finite("progress", progress)))
    if not knots:
        raise ValueError("knots must be non-empty")
    if f <= knots[0][0]:
        return float(knots[0][1])
    if f >= knots[-1][0]:
        return float(knots[-1][1])
    for (f0, p0), (f1, p1) in zip(knots[:-1], knots[1:]):
        if f <= f1:
            return float(p0 + (p1 - p0) * (f - f0) / (f1 - f0))
    return float(knots[-1][1])


def terrain_ramp_to_knots(
    start: float,
    end: float | None = None,
    ramp_frac: Sequence[float] | None = None,
) -> tuple[tuple[float, float], ...]:
    """Convert single-ramp terrain schedule parameters into canonical piecewise-linear knots."""
    p0 = _req_unit("terrain_prob_start", start)
    p1 = p0 if end is None else _req_unit("terrain_prob_end", end)
    if ramp_frac is None:
        return ((0.0, p0), (1.0, p1))
    a, b = _parse_ramp("terrain_ramp_frac", ramp_frac)
    pts: list[tuple[float, float]] = [(0.0, p0)]
    if a > 0.0:
        pts.append((a, p0))
    if b > a:
        pts.append((b, p1))
    elif b == a and a > 0.0:
        pts[-1] = (a, p1)
    else:
        pts[0] = (0.0, p1)
    if pts[-1][0] < 1.0:
        pts.append((1.0, p1))
    return tuple(pts)


@dataclass(frozen=True)
class ClockSnapshot:
    """Explicit snapshot of all four training clocks (timed window + cumulative totals)."""

    progress_clock: ProgressClock
    progress: float
    env_steps: int
    critic_updates: int
    actor_updates: int
    pure_train_elapsed_s: float
    total_env_steps: int = 0
    total_critic_updates: int = 0
    total_actor_updates: int = 0
    total_collection_calls: int = 0
    prefill_steps: int = 0
    prefill_elapsed_s: float = 0.0
    graph_warmup_steps: int = 0
    graph_warmup_elapsed_s: float = 0.0
    fps: float | None = None
    ups: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CurriculumState:
    """Evaluated curriculum values at a single progress point."""

    progress: float
    acc_weight: float
    delay_prob: float
    sampler_p_core: float | None
    sampler_p_crit: float | None
    terrain_prob: float | None
    entropy_progress_planned: float | None
    entropy_progress_step: float | None
    per_alpha: float | None
    per_beta: float | None

    @property
    def entropy_progress(self) -> float | None:
        return self.entropy_progress_planned

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TrainingScheduleConfig:
    """Serializable, fail-closed curriculum and clock specification for FlashMimic."""

    progress_clock: ProgressClock = "updates"
    horizon_seconds: float | None = None
    total_updates: int | None = None
    actor_update_every: int = 1
    num_envs: int | None = None

    sampler_schedule_mode: str | None = None
    terrain_prob_knots: tuple[tuple[float, float], ...] | None = None

    control_delay_prob_start: float = 0.0
    control_delay_prob_end: float = 0.0
    control_delay_ramp: tuple[float, float] | None = None

    acc_weight_start_frac: float = 0.75
    acc_weight_end_frac: float = 1.0
    acc_weight_initial: float = 0.0
    acc_weight_target: float = 1.0

    per_alpha_start: float | None = None
    per_alpha_end: float | None = None
    per_alpha_anneal_steps: int | None = None
    per_beta_start: float | None = None
    per_beta_end: float | None = None
    per_beta_anneal_steps: int | None = None

    entropy_anneal_start_frac: float | None = None
    entropy_anneal_end_frac: float | None = None
    entropy_anneal_start_step: int | None = None
    entropy_anneal_end_step: int | None = None
    min_entropy_start_frac: float = 0.20
    allow_early_entropy_anneal: bool = False

    swa_clock: SwaClock = "none"
    swa_wall_clock_minutes: tuple[float, ...] = ()
    swa_update_steps: tuple[int, ...] = ()
    swa_include_final: bool = True

    def __post_init__(self) -> None:
        if self.progress_clock not in _VALID_PROGRESS_CLOCKS:
            raise ValueError(f"progress_clock must be in {sorted(_VALID_PROGRESS_CLOCKS)}, got {self.progress_clock!r}")
        if self.progress_clock == "wall_clock":
            hz = _req_finite("horizon_seconds", self.horizon_seconds)
            if hz <= 0.0:
                raise ValueError(f"horizon_seconds must be > 0 for wall_clock, got {hz!r}")
            object.__setattr__(self, "horizon_seconds", hz)
            if self.total_updates is not None:
                object.__setattr__(self, "total_updates", _req_pos_int("total_updates", self.total_updates))
        else:
            object.__setattr__(self, "total_updates", _req_pos_int("total_updates", self.total_updates))
            if self.horizon_seconds is not None:
                hz = _req_finite("horizon_seconds", self.horizon_seconds)
                if hz <= 0.0:
                    raise ValueError(f"horizon_seconds must be > 0 when provided, got {hz!r}")
                object.__setattr__(self, "horizon_seconds", hz)

        object.__setattr__(self, "actor_update_every", _req_pos_int("actor_update_every", self.actor_update_every))
        if self.num_envs is not None:
            object.__setattr__(self, "num_envs", _req_pos_int("num_envs", self.num_envs))

        if self.sampler_schedule_mode is not None and self.sampler_schedule_mode not in _VALID_SAMPLER_MODES:
            raise ValueError(f"sampler_schedule_mode must be None or in {sorted(_VALID_SAMPLER_MODES)}")
        if self.terrain_prob_knots is not None:
            object.__setattr__(self, "terrain_prob_knots", _parse_knots("terrain_prob_knots", self.terrain_prob_knots))

        object.__setattr__(self, "control_delay_prob_start", _req_unit("control_delay_prob_start", self.control_delay_prob_start))
        object.__setattr__(self, "control_delay_prob_end", _req_unit("control_delay_prob_end", self.control_delay_prob_end))
        if self.control_delay_ramp is not None:
            object.__setattr__(self, "control_delay_ramp", _parse_ramp("control_delay_ramp", self.control_delay_ramp))

        a0 = _req_unit("acc_weight_start_frac", self.acc_weight_start_frac)
        a1 = _req_unit("acc_weight_end_frac", self.acc_weight_end_frac)
        if a0 > a1:
            raise ValueError(f"acc_weight_start_frac ({a0}) > acc_weight_end_frac ({a1})")
        object.__setattr__(self, "acc_weight_start_frac", a0)
        object.__setattr__(self, "acc_weight_end_frac", a1)
        object.__setattr__(self, "acc_weight_initial", _req_finite("acc_weight_initial", self.acc_weight_initial))
        object.__setattr__(self, "acc_weight_target", _req_finite("acc_weight_target", self.acc_weight_target))

        for attr in ("per_alpha_start", "per_alpha_end", "per_beta_start", "per_beta_end"):
            val = getattr(self, attr)
            if val is not None:
                v = _req_finite(attr, val)
                if v < 0.0:
                    raise ValueError(f"{attr} must be >= 0, got {v!r}")
                object.__setattr__(self, attr, v)
        for attr in ("per_alpha_anneal_steps", "per_beta_anneal_steps"):
            val = getattr(self, attr)
            if val is not None:
                if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                    raise ValueError(f"{attr} must be int >= 0, got {val!r}")
                object.__setattr__(self, attr, int(val))

        min_ef = _req_unit("min_entropy_start_frac", self.min_entropy_start_frac)
        object.__setattr__(self, "min_entropy_start_frac", min_ef)
        _req_strict_bool("allow_early_entropy_anneal", self.allow_early_entropy_anneal)
        _req_strict_bool("swa_include_final", self.swa_include_final)

        ef_s, ef_e = self.entropy_anneal_start_frac, self.entropy_anneal_end_frac
        es_s, es_e = self.entropy_anneal_start_step, self.entropy_anneal_end_step
        if (ef_s is None) != (ef_e is None):
            raise ValueError("entropy_anneal_start_frac and entropy_anneal_end_frac must be set together")
        if (es_s is None) != (es_e is None):
            raise ValueError("entropy_anneal_start_step and entropy_anneal_end_step must be set together")

        # SonicFlashSACLearner._refresh_target_entropy_anneal uses
        # step = actor_updates * actor_update_every on the total_updates clock.
        if es_s is not None and es_e is not None:
            if isinstance(es_s, bool) or not isinstance(es_s, int) or es_s < 0:
                raise ValueError(f"entropy_anneal_start_step must be int >= 0, got {es_s!r}")
            if isinstance(es_e, bool) or not isinstance(es_e, int) or es_e <= es_s:
                raise ValueError(f"entropy_anneal_end_step ({es_e!r}) must be > start ({es_s!r})")
            if self.total_updates is not None:
                if es_e > self.total_updates:
                    raise ValueError(
                        f"entropy_anneal_end_step ({es_e}) exceeds total_updates ({self.total_updates}); "
                        "rescale entropy window to match total_updates."
                    )
                implied_s = es_s / float(self.total_updates)
                implied_e = es_e / float(self.total_updates)
                if ef_s is None:
                    ef_s, ef_e = implied_s, implied_e
                    object.__setattr__(self, "entropy_anneal_start_frac", ef_s)
                    object.__setattr__(self, "entropy_anneal_end_frac", ef_e)
                elif abs(implied_s - float(ef_s)) > 0.02 or abs(implied_e - float(ef_e)) > 0.02:
                    raise ValueError(
                        f"entropy_anneal step window ({es_s}, {es_e}) over total_updates={self.total_updates} "
                        f"implies ({implied_s:.3f}, {implied_e:.3f}), conflicting with ({ef_s}, {ef_e})"
                    )

        if self.entropy_anneal_start_frac is not None and self.entropy_anneal_end_frac is not None:
            fs = _req_unit("entropy_anneal_start_frac", self.entropy_anneal_start_frac)
            fe = _req_unit("entropy_anneal_end_frac", self.entropy_anneal_end_frac)
            if fs >= fe:
                raise ValueError(f"entropy_anneal_start_frac ({fs}) must be < end ({fe})")
            if fs < min_ef and not self.allow_early_entropy_anneal:
                raise ValueError(
                    f"Early target entropy annealing detected (start_frac={fs:.3f} < {min_ef:.3f}). "
                    "Use ~0.30-0.35 or pass allow_early_entropy_anneal=True explicitly."
                )
            object.__setattr__(self, "entropy_anneal_start_frac", fs)
            object.__setattr__(self, "entropy_anneal_end_frac", fe)

        if self.swa_clock not in _VALID_SWA_CLOCKS:
            raise ValueError(f"swa_clock must be in {sorted(_VALID_SWA_CLOCKS)}, got {self.swa_clock!r}")
        wm = tuple(_req_finite("swa_wall_clock_minutes", x) for x in self.swa_wall_clock_minutes)
        us = tuple(_req_pos_int("swa_update_steps", x) for x in self.swa_update_steps)
        if any(x <= 0.0 for x in wm) or any(b <= a for a, b in zip(wm, wm[1:])):
            raise ValueError(f"swa_wall_clock_minutes must be strictly increasing > 0, got {wm!r}")
        if any(b <= a for a, b in zip(us, us[1:])):
            raise ValueError(f"swa_update_steps must be strictly increasing > 0, got {us!r}")
        if self.swa_clock == "wall_clock" and not wm and not self.swa_include_final:
            raise ValueError("swa_clock='wall_clock' requires swa_wall_clock_minutes or swa_include_final=True")
        if self.swa_clock == "updates" and not us and not self.swa_include_final:
            raise ValueError("swa_clock='updates' requires swa_update_steps or swa_include_final=True")
        if self.swa_clock == "none" and (wm or us):
            raise ValueError("swa_clock='none' cannot specify swa_wall_clock_minutes or swa_update_steps")
        object.__setattr__(self, "swa_wall_clock_minutes", wm)
        object.__setattr__(self, "swa_update_steps", us)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        if out["terrain_prob_knots"] is not None:
            out["terrain_prob_knots"] = [list(p) for p in out["terrain_prob_knots"]]
        if out["control_delay_ramp"] is not None:
            out["control_delay_ramp"] = list(out["control_delay_ramp"])
        out["swa_wall_clock_minutes"] = list(out["swa_wall_clock_minutes"])
        out["swa_update_steps"] = list(out["swa_update_steps"])
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TrainingScheduleConfig":
        if not isinstance(data, Mapping):
            raise ValueError(f"schedule config must be a mapping, got {type(data).__name__}")
        allowed = set(cls.__dataclass_fields__.keys())
        unknown = sorted(set(data.keys()) - allowed)
        if unknown:
            raise ValueError(f"Unknown TrainingScheduleConfig field(s): {unknown}")
        kw = dict(data)
        if "swa_wall_clock_minutes" in kw and kw["swa_wall_clock_minutes"] is not None:
            kw["swa_wall_clock_minutes"] = tuple(kw["swa_wall_clock_minutes"])
        if "swa_update_steps" in kw and kw["swa_update_steps"] is not None:
            kw["swa_update_steps"] = tuple(kw["swa_update_steps"])
        return cls(**kw)

    @classmethod
    def from_config(
        cls,
        cfg: Mapping[str, Any],
        *,
        progress_clock: ProgressClock | None = None,
    ) -> "TrainingScheduleConfig":
        """Build a ``TrainingScheduleConfig`` synchronized with ``algo`` / ``env`` / ``schedule``."""
        fm = cfg.get("flashmimic") if isinstance(cfg.get("flashmimic"), Mapping) else {}
        sched = cfg.get("schedule") if isinstance(cfg.get("schedule"), Mapping) else {}
        algo = cfg.get("algo") if isinstance(cfg.get("algo"), Mapping) else {}
        ap = algo.get("algo_params") if isinstance(algo.get("algo_params"), Mapping) else {}
        env = cfg.get("env") if isinstance(cfg.get("env"), Mapping) else {}
        mp = (
            env.get("commands", {}).get("motion", {}).get("params", {})
            if isinstance(env.get("commands"), Mapping)
            else {}
        )

        declared_clock = progress_clock or sched.get("progress_clock") or fm.get("progress_clock")
        wall_mins = fm.get("wall_clock_minutes")
        horizon_s = sched.get("horizon_seconds")
        if horizon_s is None and wall_mins is not None:
            horizon_s = _req_finite("flashmimic.wall_clock_minutes", wall_mins) * 60.0
        total_updates = (
            sched.get("total_updates")
            or fm.get("total_updates")
            or fm.get("schedule_steps")
            or algo.get("max_iterations")
        )
        if declared_clock is None:
            declared_clock = "wall_clock" if horizon_s is not None else "updates"

        actor_update_every = _req_pos_int(
            "actor_update_every", sched.get("actor_update_every", ap.get("actor_update_every", 1))
        )
        num_envs = sched.get("num_envs", algo.get("num_envs"))

        sampler_mode = (
            sched.get("sampler_schedule_mode")
            or fm.get("source_schedule_mode")
            or mp.get("source_schedule_mode")
        )
        if fm.get("sampler") == "Sampling" and sampler_mode is not None:
            raise ValueError(
                f"sampler='Sampling' conflicts with sampler_schedule_mode={sampler_mode!r}; "
                "clear sampler_schedule_mode or use PrototypeCriticalSampling."
            )
        terrain_knots = sched.get("terrain_prob_knots", fm.get("terrain_prob_knots"))
        has_ramp_keys = any(
            fm.get(k) is not None for k in ("terrain_prob_start", "terrain_prob_end", "terrain_ramp_frac")
        )
        if terrain_knots is not None and has_ramp_keys:
            raise ValueError("Specify either terrain_prob_knots or terrain_prob_start/end/ramp_frac, not both")
        if terrain_knots is None and has_ramp_keys:
            terrain_knots = terrain_ramp_to_knots(
                fm.get("terrain_prob_start", 0.5),
                fm.get("terrain_prob_end"),
                fm.get("terrain_ramp_frac"),
            )

        delay_end = _req_unit(
            "control_delay_prob",
            sched.get("control_delay_prob_end", fm.get("control_delay_prob", env.get("control_delay_prob", 0.0))),
        )
        delay_ramp = sched.get("control_delay_ramp", fm.get("control_delay_ramp", env.get("control_delay_ramp")))
        default_d0 = 0.0 if delay_ramp is not None else delay_end
        delay_start = _req_unit(
            "control_delay_prob_start",
            sched.get("control_delay_prob_start", fm.get("control_delay_prob_start", env.get("control_delay_prob_start", default_d0))),
        )

        acc_ramp = ap.get("residual_action_acc_ramp") if isinstance(ap.get("residual_action_acc_ramp"), Mapping) else {}
        acc_start_frac = sched.get("acc_weight_start_frac", fm.get("acc_weight_start_frac"))
        acc_end_frac = sched.get("acc_weight_end_frac", fm.get("acc_weight_end_frac"))
        if acc_start_frac is None:
            acc_start_frac = float(acc_ramp["start"]) / float(total_updates) if ("start" in acc_ramp and total_updates) else 0.75
        if acc_end_frac is None:
            acc_end_frac = float(acc_ramp["end"]) / float(total_updates) if ("end" in acc_ramp and total_updates) else 1.0
        acc_initial = _req_finite("acc_weight_initial", sched.get("acc_weight_initial", fm.get("acc_weight_initial", 0.0)))
        acc_target = sched.get("acc_weight_target", fm.get("acc_weight_target"))
        if acc_target is None:
            terms = acc_ramp.get("terms") if isinstance(acc_ramp.get("terms"), Mapping) else {}
            acc_term = terms.get("residual_action_acc_l2") if isinstance(terms.get("residual_action_acc_l2"), Mapping) else {}
            acc_target = float(acc_term["final"]) / (-0.025) if "final" in acc_term else 1.0

        per_cfg = ap.get("c51_per") if isinstance(ap.get("c51_per"), Mapping) else {}
        per_alpha_end = sched.get("per_alpha_end", per_cfg.get("alpha"))
        per_alpha_start = sched.get("per_alpha_start", per_cfg.get("alpha_start", per_alpha_end))
        per_alpha_steps = sched.get("per_alpha_anneal_steps", per_cfg.get("alpha_anneal_steps"))
        per_beta_start = sched.get("per_beta_start", per_cfg.get("beta_start"))
        per_beta_end = sched.get("per_beta_end", per_cfg.get("beta_end"))
        per_beta_steps = sched.get("per_beta_anneal_steps", per_cfg.get("beta_anneal_steps"))

        ent_cfg = ap.get("temp_target_entropy_anneal") if isinstance(ap.get("temp_target_entropy_anneal"), Mapping) else {}
        ent_start_step = sched.get("entropy_anneal_start_step", ent_cfg.get("start"))
        ent_end_step = sched.get("entropy_anneal_end_step", ent_cfg.get("end"))
        ent_start_frac = sched.get("entropy_anneal_start_frac")
        ent_end_frac = sched.get("entropy_anneal_end_frac")
        min_ent_start = _req_unit(
            "min_entropy_start_frac",
            sched.get("min_entropy_start_frac", fm.get("min_entropy_start_frac", 0.20)),
        )
        allow_early = _req_strict_bool(
            "allow_early_entropy_anneal",
            sched.get("allow_early_entropy_anneal", fm.get("allow_early_entropy_anneal", False)),
        )

        swa_clock = sched.get("swa_clock", fm.get("swa_clock"))
        swa_wm = tuple(sched.get("swa_wall_clock_minutes", fm.get("swa_wall_clock_minutes", ())))
        swa_us = tuple(sched.get("swa_update_steps", fm.get("swa_update_steps", ())))
        swa_include_final = _req_strict_bool(
            "swa_include_final", sched.get("swa_include_final", fm.get("swa_include_final", True))
        )
        if swa_clock is None:
            if swa_wm:
                swa_clock = "wall_clock"
            elif swa_us:
                swa_clock = "updates"
            elif declared_clock == "wall_clock" and wall_mins is not None and float(wall_mins) >= 90.0:
                swa_clock = "wall_clock"
                swa_wm = tuple(float(wall_mins) - k for k in (8.0, 6.0, 4.0, 2.0))
            else:
                swa_clock = "none"

        return cls(
            progress_clock=declared_clock,
            horizon_seconds=horizon_s,
            total_updates=total_updates,
            actor_update_every=actor_update_every,
            num_envs=num_envs,
            sampler_schedule_mode=sampler_mode,
            terrain_prob_knots=terrain_knots,
            control_delay_prob_start=delay_start,
            control_delay_prob_end=delay_end,
            control_delay_ramp=delay_ramp,
            acc_weight_start_frac=float(acc_start_frac),
            acc_weight_end_frac=float(acc_end_frac),
            acc_weight_initial=acc_initial,
            acc_weight_target=float(acc_target),
            per_alpha_start=per_alpha_start,
            per_alpha_end=per_alpha_end,
            per_alpha_anneal_steps=per_alpha_steps,
            per_beta_start=per_beta_start,
            per_beta_end=per_beta_end,
            per_beta_anneal_steps=per_beta_steps,
            entropy_anneal_start_frac=ent_start_frac,
            entropy_anneal_end_frac=ent_end_frac,
            entropy_anneal_start_step=ent_start_step,
            entropy_anneal_end_step=ent_end_step,
            min_entropy_start_frac=min_ent_start,
            allow_early_entropy_anneal=allow_early,
            swa_clock=swa_clock,
            swa_wall_clock_minutes=swa_wm,
            swa_update_steps=swa_us,
            swa_include_final=swa_include_final,
        )


class CurriculumScheduler:
    """Unified progress-driven curriculum controller and device-state verifier."""

    def __init__(self, config: TrainingScheduleConfig) -> None:
        if not isinstance(config, TrainingScheduleConfig):
            raise TypeError(f"expected TrainingScheduleConfig, got {type(config).__name__}")
        self.config = config
        self.reset()

    def reset(self) -> None:
        self.env_steps: int = 0
        self.critic_updates: int = 0
        self.actor_updates: int = 0
        self.pure_train_elapsed_s: float = 0.0
        self.total_env_steps: int = 0
        self.total_critic_updates: int = 0
        self.total_actor_updates: int = 0
        self.total_collection_calls: int = 0
        self.prefill_steps: int = 0
        self.prefill_elapsed_s: float = 0.0
        self.graph_warmup_steps: int = 0
        self.graph_warmup_elapsed_s: float = 0.0
        self._last_swa_update_count: int | None = None
        if self.config.swa_clock == "wall_clock":
            self._pending_swa_marks: list[float | int] = list(self.config.swa_wall_clock_minutes)
        elif self.config.swa_clock == "updates":
            self._pending_swa_marks = list(self.config.swa_update_steps)
        else:
            self._pending_swa_marks = []
        self._triggered_swa_marks: list[dict[str, Any]] = []

    @property
    def triggered_swa_marks(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._triggered_swa_marks)

    def progress_from_clocks(
        self,
        *,
        pure_train_elapsed_s: float | None = None,
        critic_updates: int | None = None,
    ) -> float:
        """Compute normalized ``progress in [0.0, 1.0]`` strictly from the declared clock."""
        if self.config.progress_clock == "wall_clock":
            elapsed = self.pure_train_elapsed_s if pure_train_elapsed_s is None else _req_finite(
                "pure_train_elapsed_s", pure_train_elapsed_s
            )
            if elapsed < 0.0:
                raise ValueError(f"pure_train_elapsed_s must be >= 0, got {elapsed!r}")
            assert self.config.horizon_seconds is not None
            return min(1.0, max(0.0, elapsed / self.config.horizon_seconds))
        updates = self.critic_updates if critic_updates is None else int(critic_updates)
        if updates < 0:
            raise ValueError(f"critic_updates must be >= 0, got {updates!r}")
        assert self.config.total_updates is not None
        return min(1.0, max(0.0, float(updates) / float(self.config.total_updates)))

    def acc_weight_at(self, progress: float) -> float:
        f = min(1.0, max(0.0, _req_finite("progress", progress)))
        a, b = self.config.acc_weight_start_frac, self.config.acc_weight_end_frac
        y0, y1 = self.config.acc_weight_initial, self.config.acc_weight_target
        if f <= a:
            return y0
        if f >= b or b <= a:
            return y1
        return y0 + (y1 - y0) * (f - a) / (b - a)

    def delay_prob_at(self, progress: float) -> float:
        f = min(1.0, max(0.0, _req_finite("progress", progress)))
        ramp = self.config.control_delay_ramp
        if ramp is None:
            return self.config.control_delay_prob_end
        a, b = ramp
        d0, d1 = self.config.control_delay_prob_start, self.config.control_delay_prob_end
        if f <= a:
            return d0
        if f >= b or b <= a:
            return d1
        return d0 + (d1 - d0) * (f - a) / (b - a)

    def sampler_probs_at(self, progress: float) -> tuple[float, float] | None:
        return None if self.config.sampler_schedule_mode is None else eval_sampler_probs(self.config.sampler_schedule_mode, progress)

    def terrain_prob_at(self, progress: float) -> float | None:
        return None if self.config.terrain_prob_knots is None else eval_piecewise_knots(self.config.terrain_prob_knots, progress)

    def entropy_progress_at(self, progress: float) -> float | None:
        fs, fe = self.config.entropy_anneal_start_frac, self.config.entropy_anneal_end_frac
        if fs is None or fe is None:
            return None
        f = min(1.0, max(0.0, _req_finite("progress", progress)))
        if f <= fs:
            return 0.0
        if f >= fe:
            return 1.0
        return (f - fs) / (fe - fs)

    def entropy_progress_for_actor_updates(self, actor_updates: int) -> float | None:
        """Exact match to ``SonicFlashSACLearner._refresh_target_entropy_anneal``."""
        s0, s1 = self.config.entropy_anneal_start_step, self.config.entropy_anneal_end_step
        if s0 is None or s1 is None:
            return None
        step = int(actor_updates) * self.config.actor_update_every
        return min(1.0, max(0.0, (step - s0) / float(s1 - s0)))

    def per_alpha_at(self, step: int) -> float | None:
        """Exact match to ``C51PrioritizedSampler.alpha_for_iteration``."""
        if self.config.per_alpha_end is None:
            return None
        a0, a1 = self.config.per_alpha_start, self.config.per_alpha_end
        steps = self.config.per_alpha_anneal_steps
        if a0 is None or steps is None or steps <= 0 or a0 == a1:
            return float(a1)
        frac = min(1.0, max(0.0, float(step) / float(steps)))
        return float(a0 + frac * (a1 - a0))

    def per_beta_at(self, step: int) -> float | None:
        """Exact match to ``C51PrioritizedSampler.beta_for_iteration`` (steps<=0 -> beta_start)."""
        if self.config.per_beta_start is None:
            return None
        b0 = self.config.per_beta_start
        b1 = b0 if self.config.per_beta_end is None else self.config.per_beta_end
        steps = self.config.per_beta_anneal_steps
        if steps is None or steps <= 0 or b0 == b1:
            return float(b0)
        frac = min(1.0, max(0.0, float(step) / float(steps)))
        return float(b0 + frac * (b1 - b0))

    def evaluate(
        self,
        progress: float,
        *,
        step: int | None = None,
        actor_updates: int | None = None,
    ) -> CurriculumState:
        f = min(1.0, max(0.0, _req_finite("progress", progress)))
        sp = self.sampler_probs_at(f)
        eff_step = self.total_critic_updates if step is None else int(step)
        eff_act = self.total_actor_updates if actor_updates is None else int(actor_updates)
        return CurriculumState(
            progress=f,
            acc_weight=self.acc_weight_at(f),
            delay_prob=self.delay_prob_at(f),
            sampler_p_core=None if sp is None else sp[0],
            sampler_p_crit=None if sp is None else sp[1],
            terrain_prob=self.terrain_prob_at(f),
            entropy_progress_planned=self.entropy_progress_at(f),
            entropy_progress_step=self.entropy_progress_for_actor_updates(eff_act),
            per_alpha=self.per_alpha_at(eff_step),
            per_beta=self.per_beta_at(eff_step),
        )

    def apply(self, progress: float, *, world: Any = None, sampler: Any = None) -> CurriculumState:
        """Apply all progress-driven world/sampler curricula in-place (CUDA-graph safe)."""
        state = self.evaluate(progress)
        if world is not None:
            acc_buf = getattr(world, "acc_weight", None)
            if acc_buf is not None:
                if hasattr(acc_buf, "fill_"):
                    acc_buf.fill_(state.acc_weight)
                else:
                    world.acc_weight = state.acc_weight
            set_delay = getattr(world, "set_delay_prob", None)
            if callable(set_delay):
                set_delay(state.delay_prob)
        eff_sampler = sampler if sampler is not None else getattr(world, "sampler", None)
        if eff_sampler is not None:
            set_sched = getattr(eff_sampler, "set_schedule", None)
            if callable(set_sched):
                set_sched(state.progress)
        return state

    @staticmethod
    def before_update_sample(step: int, *, per: Any = None, learner: Any = None) -> dict[str, float | None]:
        """Explicit helper matching ``FlashSAC.update()`` pre-sample PER + gamma refresh order."""
        s = _req_pos_int("step", step)
        alpha_after, beta_after = None, None
        if per is not None:
            if hasattr(per, "update_beta_for_iteration"):
                per.update_beta_for_iteration(s)
            if hasattr(per, "update_alpha_for_iteration"):
                per.update_alpha_for_iteration(s)
            a = getattr(per, "_current_alpha", getattr(per, "current_alpha", None))
            b = getattr(per, "_current_beta", getattr(per, "current_beta", None))
            alpha_after = None if a is None else float(a)
            beta_after = None if b is None else float(b)
        if learner is not None and hasattr(learner, "update_gamma_for_iteration"):
            learner.update_gamma_for_iteration(s)
        return {"step": float(s), "per_alpha": alpha_after, "per_beta": beta_after}

    def verify_live_device_state(
        self,
        *,
        world: Any = None,
        per: Any = None,
        learner: Any = None,
        progress: float | None = None,
        entropy_phase: Literal["post_step", "pre_step"] = "post_step",
        atol: float = 1e-5,
    ) -> dict[str, float]:
        """Read back live device tensors from world/PER/learner and assert finite schedule consistency.

        ``entropy_phase="post_step"`` (default) matches the state right after ``update_cycle()`` /
        ``actor_scheduler.step()`` completes, where ``_target_entropy_tensor`` holds the value
        refreshed for the last consumed actor step ``max(0, last_epoch - 1)``.
        ``entropy_phase="pre_step"`` matches immediately after ``_refresh_target_entropy_anneal()``
        before ``actor_scheduler.step()``, where the consumed step equals ``last_epoch``.
        """
        if entropy_phase not in ("post_step", "pre_step"):
            raise ValueError(f"entropy_phase must be 'post_step' or 'pre_step', got {entropy_phase!r}")
        f = self.progress_from_clocks() if progress is None else float(progress)
        st = self.evaluate(f)
        obs: dict[str, float] = {}

        def _read_finite(label: str, tensor: Any) -> float:
            val = float(tensor.item())
            if not math.isfinite(val):
                raise RuntimeError(f"Non-finite live device tensor {label}={val!r}")
            return val

        if world is not None:
            acc = getattr(world, "acc_weight", None)
            if acc is not None and hasattr(acc, "item"):
                val = _read_finite("world.acc_weight", acc)
                obs["acc_weight"] = val
                if abs(val - st.acc_weight) > atol:
                    raise RuntimeError(f"Live world.acc_weight={val} != expected {st.acc_weight}")
            dp = getattr(world, "delay_prob_t", None)
            if dp is not None and hasattr(dp, "item"):
                val = _read_finite("world.delay_prob_t", dp)
                obs["delay_prob"] = val
                if abs(val - st.delay_prob) > atol:
                    raise RuntimeError(f"Live world.delay_prob_t={val} != expected {st.delay_prob}")
            smp = getattr(world, "sampler", None)
            if smp is not None and hasattr(smp, "p_terrain") and st.terrain_prob is not None:
                val = _read_finite("sampler.p_terrain", smp.p_terrain)
                obs["p_terrain"] = val
                if abs(val - st.terrain_prob) > atol:
                    raise RuntimeError(f"Live sampler.p_terrain={val} != expected {st.terrain_prob}")
        if per is not None and self.total_critic_updates > 0:
            a_t = getattr(per, "_alpha_tensor", None)
            b_t = getattr(per, "_beta_tensor", None)
            if a_t is not None and st.per_alpha is not None:
                val = _read_finite("per._alpha_tensor", a_t)
                obs["per_alpha"] = val
                if abs(val - st.per_alpha) > atol:
                    raise RuntimeError(f"Live per._alpha_tensor={val} != expected {st.per_alpha}")
            if b_t is not None and st.per_beta is not None:
                val = _read_finite("per._beta_tensor", b_t)
                obs["per_beta"] = val
                if abs(val - st.per_beta) > atol:
                    raise RuntimeError(f"Live per._beta_tensor={val} != expected {st.per_beta}")
        if learner is not None:
            ent_t = getattr(learner, "_target_entropy_tensor", None)
            ent_spec = getattr(learner, "target_entropy_anneal", None)
            if ent_t is not None and hasattr(ent_t, "item"):
                val = _read_finite("learner._target_entropy_tensor", ent_t)
                obs["target_entropy"] = val
                if isinstance(ent_spec, Mapping) and "initial" in ent_spec:
                    act_sched = getattr(learner, "actor_scheduler", None)
                    last_ep = int(getattr(act_sched, "last_epoch", self.total_actor_updates))
                    consumed_act = max(0, last_ep - 1) if (entropy_phase == "post_step" and last_ep > 0) else last_ep
                    ep = self.entropy_progress_for_actor_updates(consumed_act)
                    if ep is not None:
                        expected_ent = float(ent_spec["initial"]) + ep * (
                            float(ent_spec["final"]) - float(ent_spec["initial"])
                        )
                        if abs(val - expected_ent) > 1e-4:
                            raise RuntimeError(
                                f"Live _target_entropy_tensor={val} != expected {expected_ent} "
                                f"(phase={entropy_phase}, last_epoch={last_ep}, consumed={consumed_act})"
                            )
        return obs

    def record_step(
        self,
        *,
        env_steps_delta: int = 0,
        critic_updates_delta: int = 0,
        actor_updates_delta: int | None = None,
        total_env_steps: int | None = None,
        total_critic_updates: int | None = None,
        total_actor_updates: int | None = None,
        total_collection_calls: int | None = None,
        pure_train_elapsed_s: float | None = None,
    ) -> ClockSnapshot:
        """Advance window & cumulative clocks with exact PD phase accounting."""
        if env_steps_delta < 0 or critic_updates_delta < 0:
            raise ValueError("clock deltas must be non-negative")
        prev_total_u = self.total_critic_updates
        self.env_steps += int(env_steps_delta)
        self.critic_updates += int(critic_updates_delta)
        self.total_env_steps = self.env_steps if total_env_steps is None else int(total_env_steps)
        self.total_critic_updates = (
            prev_total_u + int(critic_updates_delta)
            if total_critic_updates is None
            else int(total_critic_updates)
        )
        aue = self.config.actor_update_every
        if actor_updates_delta is not None:
            if actor_updates_delta < 0:
                raise ValueError("actor_updates_delta must be non-negative")
            self.actor_updates += int(actor_updates_delta)
        else:
            self.actor_updates += (self.total_critic_updates // aue) - (prev_total_u // aue)
        self.total_actor_updates = (
            self.total_critic_updates // aue if total_actor_updates is None else int(total_actor_updates)
        )
        if total_collection_calls is not None:
            self.total_collection_calls = int(total_collection_calls)
        if pure_train_elapsed_s is not None:
            el = _req_finite("pure_train_elapsed_s", pure_train_elapsed_s)
            if el < 0.0:
                raise ValueError(f"pure_train_elapsed_s must be >= 0, got {el!r}")
            self.pure_train_elapsed_s = el
        return self.clock_snapshot()

    def clock_snapshot(self) -> ClockSnapshot:
        progress = self.progress_from_clocks()
        fps, ups = None, None
        if self.pure_train_elapsed_s > 0.0:
            ups = self.critic_updates / self.pure_train_elapsed_s
            if self.config.num_envs is not None:
                fps = (self.config.num_envs * self.env_steps) / self.pure_train_elapsed_s
        return ClockSnapshot(
            progress_clock=self.config.progress_clock,
            progress=progress,
            env_steps=self.env_steps,
            critic_updates=self.critic_updates,
            actor_updates=self.actor_updates,
            pure_train_elapsed_s=self.pure_train_elapsed_s,
            total_env_steps=self.total_env_steps,
            total_critic_updates=self.total_critic_updates,
            total_actor_updates=self.total_actor_updates,
            total_collection_calls=self.total_collection_calls,
            prefill_steps=self.prefill_steps,
            prefill_elapsed_s=self.prefill_elapsed_s,
            graph_warmup_steps=self.graph_warmup_steps,
            graph_warmup_elapsed_s=self.graph_warmup_elapsed_s,
            fps=fps,
            ups=ups,
        )

    def poll_swa_mark(
        self,
        *,
        pure_train_elapsed_s: float | None = None,
        critic_updates: int | None = None,
    ) -> dict[str, Any] | None:
        """Pop at most ONE due SWA trigger mark per distinct update count (no duplicate states)."""
        if not self._pending_swa_marks or self.config.swa_clock == "none":
            return None
        elapsed = self.pure_train_elapsed_s if pure_train_elapsed_s is None else float(pure_train_elapsed_s)
        updates = self.critic_updates if critic_updates is None else int(critic_updates)
        # Skip any intermediate marks eclipsed during a single long step so we never record
        # identical weights twice at the exact same critic_updates.
        due_marks: list[float | int] = []
        while self._pending_swa_marks:
            m = self._pending_swa_marks[0]
            due = (
                elapsed >= float(m) * 60.0
                if self.config.swa_clock == "wall_clock"
                else updates >= int(m)
            )
            if not due:
                break
            due_marks.append(self._pending_swa_marks.pop(0))
        if not due_marks:
            return None
        if self._last_swa_update_count is not None and updates == self._last_swa_update_count:
            return None
        self._last_swa_update_count = updates
        entry = {
            "clock": self.config.swa_clock,
            "mark": due_marks[-1],
            "skipped_marks": due_marks[:-1],
            "is_final": False,
            "critic_updates": updates,
            "total_critic_updates": self.total_critic_updates,
            "actor_updates": self.actor_updates,
            "env_steps": self.env_steps,
            "pure_train_elapsed_s": elapsed,
            "progress": self.progress_from_clocks(pure_train_elapsed_s=elapsed, critic_updates=updates),
        }
        self._triggered_swa_marks.append(entry)
        return entry
