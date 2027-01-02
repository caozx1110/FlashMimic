"""Opt-in hardware-deployment domain randomization hooks for FlashMimic training.

All hooks are strictly opt-in (default OFF -> bit-for-bit identical to nominal flat training):
  1. ``substep_delay_dr``: 5 ms substep ring action-delay queue (e.g., 0..20 ms @ 5 ms)
     applied inside every physics substep, CUDA-graph safe (zero dynamic shapes / host syncs).
  2. ``geom_solref_dr``: per-env contact compliance (hard floor anchor + compliant surface)
     plus optional torsional friction scaling on ``geom_friction[:, :, 1]``.
  3. ``actuator_pd_dr``: robot-agnostic joint-group kp/kd scaling on ``actuator_gainprm[:, :, 0]``,
     ``actuator_biasprm[:, :, 1]`` (exact kp parity), and ``actuator_biasprm[:, :, 2]`` (kd).
  4. ``actuator_sea_dr``: robot-agnostic series-elastic compliance DR on selected actuators
     (effective series stiffness ``kp_eff = kp * K / (kp + K)`` + motor-encoder windup
     ``q_meas = q_phys + tau / K`` injected into the latest actor observation slot).
  5. ``actuator_forcerange_dr``: robot-agnostic per-joint hardware torque wall overrides +
     optional safety-margin scaling on ``actuator_forcerange``.
  6. ``torso_load_dr``: per-env payload mass (additive or single-layer replacing base scaling)
     and optional sagittal CoM-X shift on a named body (e.g. ``torso_link``) with consistent
     mass-proportional inertia scaling.
  7. ``obs_noise_dr``: per-joint velocity and IMU gyro additive Gaussian observation noise.
  8. ``smoothness_reward_dr``: radian residual rate/acceleration, torque-rate, and optional
     auxiliary regularization.
  9. ``settle_window_dr``: optional standing-settle clip sampling window.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import torch

try:
    import warp as wp
except ImportError:  # pragma: no cover - warp available in GPU runtime envs
    wp = None  # type: ignore[assignment]

_ALLOWED_TOP_KEYS = frozenset({
    "enabled",
    "substep_delay_dr",
    "geom_solref_dr",
    "actuator_pd_dr",
    "actuator_sea_dr",
    "actuator_forcerange_dr",
    "torso_load_dr",
    "obs_noise_dr",
    "smoothness_reward_dr",
    "settle_window_dr",
})

# Optional G1 hip-pitch actuator stiffness profiles (SDK joints 0 & 6)
G1_ACTUATOR_PROFILE_LOW_HIP_STIFFNESS = "g1_low_hip_stiffness"
G1_HIP_PITCH_JOINTS = ("left_hip_pitch_joint", "right_hip_pitch_joint")
G1_LOW_HIP_KP = 40.17924
G1_LOW_HIP_KD = 2.55789
G1_LOW_HIP_EFFORT = 88.0
G1_LOW_HIP_ARMATURE = 0.010177520
G1_LOW_HIP_SCALE = 0.25 * 88.0 / (0.010177520 * (20.0 * math.pi) ** 2)

G1_ACTUATOR_PROFILE_REDUCED_HIP_STIFFNESS = "g1_reduced_hip_stiffness"
G1_REDUCED_HIP_KP = 68.0
G1_REDUCED_HIP_KD = 4.33
G1_REDUCED_HIP_EFFORT = 88.0
G1_REDUCED_HIP_ARMATURE = 0.010177520
G1_REDUCED_HIP_SCALE = 0.4234

G1_HIP_PITCH_PROFILE_PARAMS: dict[str, tuple[float, float, float, float, float]] = {
    G1_ACTUATOR_PROFILE_LOW_HIP_STIFFNESS: (
        G1_LOW_HIP_KP,
        G1_LOW_HIP_KD,
        G1_LOW_HIP_EFFORT,
        G1_LOW_HIP_ARMATURE,
        G1_LOW_HIP_SCALE,
    ),
    G1_ACTUATOR_PROFILE_REDUCED_HIP_STIFFNESS: (
        G1_REDUCED_HIP_KP,
        G1_REDUCED_HIP_KD,
        G1_REDUCED_HIP_EFFORT,
        G1_REDUCED_HIP_ARMATURE,
        G1_REDUCED_HIP_SCALE,
    ),
}


def apply_xml_overrides(tree: Any, action: Mapping[str, Any]) -> None:
    """Apply opt-in MJCF XML overrides (optional hip-pitch actuator profiles and/or foot condim).

    Strictly a no-op when neither ``actuator_profile`` nor ``foot_condim`` is requested.
    """
    profile = action.get("actuator_profile")
    if profile is not None:
        if profile not in G1_HIP_PITCH_PROFILE_PARAMS:
            raise ValueError(f"Unsupported actuator_profile: {profile!r}")
        p_kp, p_kd, p_eff, p_arm, p_scale = G1_HIP_PITCH_PROFILE_PARAMS[profile]
        scale_map = action.get("scale", {})
        for jname in G1_HIP_PITCH_JOINTS:
            if jname in scale_map:
                sc = float(scale_map[jname])
                if abs(sc - p_scale) > 1e-4:
                    raise ValueError(
                        f"{profile} actuator_profile requires scale[{jname!r}]~={p_scale:.6f}, got {sc}"
                    )
            j_el = tree.find(f".//joint[@name='{jname}']")
            if j_el is None:
                raise ValueError(f"{profile} XML override missing <joint name='{jname}'>")
            j_el.set("armature", f"{p_arm:.9f}")
            a_el = tree.find(f".//actuator/position[@joint='{jname}']")
            if a_el is None:
                a_el = tree.find(f".//actuator/position[@name='{jname}']")
            if a_el is None:
                raise ValueError(f"{profile} XML override missing <position joint='{jname}'>")
            a_el.set("kp", f"{p_kp:.5f}")
            a_el.set("kv", f"{p_kd:.5f}")
            a_el.set("forcerange", f"-{p_eff:g} {p_eff:g}")

    foot_condim = action.get("foot_condim")
    if foot_condim is not None:
        if isinstance(foot_condim, bool) or not isinstance(foot_condim, int) or foot_condim not in (3, 4, 6):
            raise ValueError(f"foot_condim must be int in (3, 4, 6), got {foot_condim!r}")
        cd_s = str(foot_condim)
        tor_f = _req_finite("foot_torsional_friction", action.get("foot_torsional_friction", 0.005))
        for cls in ("foot", "foot_capsule"):
            for def_el in tree.findall(f".//default[@class='{cls}']/geom"):
                def_el.set("condim", cd_s)
                if foot_condim >= 4:
                    cur = (def_el.get("friction") or "0.6").split()
                    def_el.set("friction", f"{cur[0]} {tor_f:g} 0.0001")
            for g_el in tree.findall(f".//geom[@class='{cls}']"):
                g_el.set("condim", cd_s)
                if foot_condim >= 4 and g_el.get("friction") is not None:
                    cur = g_el.get("friction").split()
                    g_el.set("friction", f"{cur[0]} {tor_f:g} 0.0001")
        for fl_el in tree.findall(".//geom[@name='floor']"):
            fl_el.set("condim", cd_s)
            if foot_condim >= 4:
                cur = (fl_el.get("friction") or "1.0").split()
                fl_el.set("friction", f"{cur[0]} {tor_f:g} 0.0001")


def _req_finite(name: str, val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    return float(val)


def _req_range(
    name: str, raw: Any, *, lo_min: float = -math.inf, hi_max: float = math.inf
) -> tuple[float, float]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError(f"{name} must be a 2-element [lo, hi] range, got {raw!r}")
    lo, hi = _req_finite(f"{name}[0]", raw[0]), _req_finite(f"{name}[1]", raw[1])
    if lo > hi or lo < lo_min or hi > hi_max:
        raise ValueError(f"{name} out of bounds [{lo_min}, {hi_max}] or lo > hi: {(lo, hi)!r}")
    return (lo, hi)


def _req_prob(name: str, val: Any) -> float:
    p = _req_finite(name, val)
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"{name} must be in [0.0, 1.0], got {val!r}")
    return p


def _check_unknown(section: str, data: Mapping[str, Any], allowed: frozenset[str]) -> None:
    unknown = sorted(set(data.keys()) - allowed)
    if unknown:
        raise ValueError(f"Unknown key(s) in {section}: {unknown}")


@dataclass(frozen=True)
class SubstepDelayDRConfig:
    max_substeps: int = 5
    target_cov: float = 0.75
    start_cov: float = 0.0
    ramp: tuple[float, float] | None = (0.15, 0.55)
    nonzero_weights: tuple[float, ...] | None = None


@dataclass(frozen=True)
class GeomSolrefDRConfig:
    hard_prob: float = 0.25
    hard_solref: tuple[float, float] = (0.02, 1.0)
    timeconst_range: tuple[float, float] = (0.02, 0.06)
    dampratio_range: tuple[float, float] = (0.50, 1.00)
    torsional_scale_range: tuple[float, float] | None = None


@dataclass(frozen=True)
class ActuatorPDGroupConfig:
    joints: tuple[str, ...]
    kp_range: tuple[float, float]
    kd_range: tuple[float, float]


@dataclass(frozen=True)
class ActuatorPDDRConfig:
    default_kp_range: tuple[float, float] = (0.85, 1.15)
    default_kd_range: tuple[float, float] = (0.80, 1.25)
    nominal_prob: float = 0.0
    groups: tuple[ActuatorPDGroupConfig, ...] = ()


@dataclass(frozen=True)
class ActuatorSEADRConfig:
    joints: tuple[str, ...] = ()
    prob: float = 0.60
    k_series_range: tuple[float, float] = (200.0, 450.0)


@dataclass(frozen=True)
class ActuatorForceRangeDRConfig:
    overrides: tuple[tuple[str, float], ...] = ()
    scale_range: tuple[float, float] = (0.85, 1.00)


@dataclass(frozen=True)
class TorsoLoadDRConfig:
    body: str = "torso_link"
    prob: float = 1.0
    min_kg: float = 0.0
    max_kg: float = 4.0
    replace_base_mass_scale: bool = False
    com_x_range: tuple[float, float] | None = None
    replace_base_com_x: bool = False


@dataclass(frozen=True)
class ObsNoiseDRConfig:
    dq_std_by_joint: tuple[tuple[str, float], ...] = ()
    gyro_std: float = 0.0


@dataclass(frozen=True)
class SmoothnessRewardDRConfig:
    q_rate_weight: float = 0.0
    q_acc_weight: float = 0.0
    tau_rate_weight: float = 0.0
    joint_smooth_multipliers: tuple[tuple[str, float], ...] = ()
    joint_tau_rate_multipliers: tuple[tuple[str, float], ...] = ()
    default_tau_rate_mult: float = 0.25
    hy_whip_weight: float = 0.0
    hy_whip_deadzone_rad: float = 0.34906585  # 20 deg
    hy_hr_fine_extra_weight: float = 0.0
    stance_yaw_slip_weight: float = 0.0
    stance_force_thresh_n: float = 20.0
    ref_scale_rad: float = 0.3507


@dataclass(frozen=True)
class SettleWindowDRConfig:
    prob: float = 0.05
    clip_start: int = -1
    clip_count: int = 0
    frame_max_offset: int = 10


@dataclass(frozen=True)
class HardwareDRConfig:
    substep_delay_dr: SubstepDelayDRConfig | None = None
    geom_solref_dr: GeomSolrefDRConfig | None = None
    actuator_pd_dr: ActuatorPDDRConfig | None = None
    actuator_sea_dr: ActuatorSEADRConfig | None = None
    actuator_forcerange_dr: ActuatorForceRangeDRConfig | None = None
    torso_load_dr: TorsoLoadDRConfig | None = None
    obs_noise_dr: ObsNoiseDRConfig | None = None
    smoothness_reward_dr: SmoothnessRewardDRConfig | None = None
    settle_window_dr: SettleWindowDRConfig | None = None

    def any_enabled(self) -> bool:
        return any(
            x is not None
            for x in (
                self.substep_delay_dr,
                self.geom_solref_dr,
                self.actuator_pd_dr,
                self.actuator_sea_dr,
                self.actuator_forcerange_dr,
                self.torso_load_dr,
                self.obs_noise_dr,
                self.smoothness_reward_dr,
                self.settle_window_dr,
            )
        )


def _parse_substep_delay(raw: Any) -> SubstepDelayDRConfig | None:
    if raw is None or raw is False:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"substep_delay_dr must be a mapping, got {raw!r}")
    _check_unknown(
        "substep_delay_dr",
        raw,
        frozenset({"enabled", "max_substeps", "target_cov", "start_cov", "ramp", "nonzero_weights"}),
    )
    if raw.get("enabled") is False:
        return None
    max_sub = raw.get("max_substeps", 5)
    if isinstance(max_sub, bool) or not isinstance(max_sub, int) or not (1 <= max_sub <= 16):
        raise ValueError(f"substep_delay_dr.max_substeps must be int in [1, 16], got {max_sub!r}")
    target_cov = _req_prob("substep_delay_dr.target_cov", raw.get("target_cov", 0.75))
    ramp_raw = raw.get("ramp")
    ramp = (
        _req_range("substep_delay_dr.ramp", ramp_raw, lo_min=0.0, hi_max=1.0)
        if ramp_raw is not None
        else None
    )
    default_start = 0.0 if ramp is not None else target_cov
    start_cov = _req_prob("substep_delay_dr.start_cov", raw.get("start_cov", default_start))
    weights_raw = raw.get("nonzero_weights")
    weights: tuple[float, ...] | None = None
    if weights_raw is not None:
        if (
            not isinstance(weights_raw, Sequence)
            or isinstance(weights_raw, (str, bytes))
            or len(weights_raw) != max_sub
        ):
            raise ValueError(f"substep_delay_dr.nonzero_weights must have length {max_sub}")
        ws = tuple(
            _req_finite(f"substep_delay_dr.nonzero_weights[{i}]", v) for i, v in enumerate(weights_raw)
        )
        if any(w < 0.0 for w in ws) or sum(ws) <= 0.0:
            raise ValueError(
                f"substep_delay_dr.nonzero_weights must be non-negative with positive sum, got {ws!r}"
            )
        weights = ws
    return SubstepDelayDRConfig(
        max_substeps=max_sub,
        target_cov=target_cov,
        start_cov=start_cov,
        ramp=ramp,
        nonzero_weights=weights,
    )


def _parse_geom_solref(raw: Any) -> GeomSolrefDRConfig | None:
    if raw is None or raw is False:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"geom_solref_dr must be a mapping, got {raw!r}")
    _check_unknown(
        "geom_solref_dr",
        raw,
        frozenset(
            {"enabled", "hard_prob", "hard_solref", "timeconst_range", "dampratio_range", "torsional_scale_range"}
        ),
    )
    if raw.get("enabled") is False:
        return None
    hard_prob = _req_prob("geom_solref_dr.hard_prob", raw.get("hard_prob", 0.25))
    hs_raw = raw.get("hard_solref", (0.02, 1.0))
    if not isinstance(hs_raw, (list, tuple)) or len(hs_raw) != 2:
        raise ValueError(f"geom_solref_dr.hard_solref must be [timeconst, dampratio], got {hs_raw!r}")
    hard_solref = (_req_finite("hard_solref[0]", hs_raw[0]), _req_finite("hard_solref[1]", hs_raw[1]))
    if hard_solref[0] <= 0.0 or hard_solref[1] <= 0.0:
        raise ValueError(f"geom_solref_dr.hard_solref entries must be > 0, got {hard_solref!r}")
    tc_range = _req_range(
        "geom_solref_dr.timeconst_range", raw.get("timeconst_range", (0.02, 0.06)), lo_min=0.005, hi_max=0.25
    )
    dr_range = _req_range(
        "geom_solref_dr.dampratio_range", raw.get("dampratio_range", (0.50, 1.00)), lo_min=0.10, hi_max=3.0
    )
    tor_raw = raw.get("torsional_scale_range")
    tor_range = (
        _req_range("geom_solref_dr.torsional_scale_range", tor_raw, lo_min=0.05, hi_max=20.0)
        if tor_raw is not None
        else None
    )
    return GeomSolrefDRConfig(
        hard_prob=hard_prob,
        hard_solref=hard_solref,
        timeconst_range=tc_range,
        dampratio_range=dr_range,
        torsional_scale_range=tor_range,
    )


def _parse_actuator_pd(raw: Any) -> ActuatorPDDRConfig | None:
    if raw is None or raw is False:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"actuator_pd_dr must be a mapping, got {raw!r}")
    _check_unknown(
        "actuator_pd_dr",
        raw,
        frozenset({"enabled", "default_kp_range", "default_kd_range", "nominal_prob", "groups"}),
    )
    if raw.get("enabled") is False:
        return None
    def_kp = _req_range(
        "actuator_pd_dr.default_kp_range", raw.get("default_kp_range", (0.85, 1.15)), lo_min=0.1, hi_max=5.0
    )
    def_kd = _req_range(
        "actuator_pd_dr.default_kd_range", raw.get("default_kd_range", (0.80, 1.25)), lo_min=0.1, hi_max=5.0
    )
    nom_prob = _req_prob("actuator_pd_dr.nominal_prob", raw.get("nominal_prob", 0.0))
    groups_raw = raw.get("groups", ())
    if not isinstance(groups_raw, (list, tuple)):
        raise ValueError(f"actuator_pd_dr.groups must be a list of mappings, got {groups_raw!r}")
    groups: list[ActuatorPDGroupConfig] = []
    seen_joints: set[str] = set()
    for idx, grp in enumerate(groups_raw):
        if not isinstance(grp, Mapping):
            raise ValueError(f"actuator_pd_dr.groups[{idx}] must be a mapping")
        _check_unknown(f"actuator_pd_dr.groups[{idx}]", grp, frozenset({"joints", "kp_range", "kd_range"}))
        j_raw = grp.get("joints")
        if (
            not isinstance(j_raw, (list, tuple))
            or not j_raw
            or not all(isinstance(j, str) and j for j in j_raw)
        ):
            raise ValueError(
                f"actuator_pd_dr.groups[{idx}].joints must be a non-empty list of joint names"
            )
        for jn in j_raw:
            if jn in seen_joints:
                raise ValueError(f"Duplicate joint {jn!r} in actuator_pd_dr.groups")
            seen_joints.add(jn)
        g_kp = _req_range(
            f"actuator_pd_dr.groups[{idx}].kp_range", grp.get("kp_range", def_kp), lo_min=0.1, hi_max=5.0
        )
        g_kd = _req_range(
            f"actuator_pd_dr.groups[{idx}].kd_range", grp.get("kd_range", def_kd), lo_min=0.1, hi_max=5.0
        )
        groups.append(ActuatorPDGroupConfig(joints=tuple(j_raw), kp_range=g_kp, kd_range=g_kd))
    return ActuatorPDDRConfig(
        default_kp_range=def_kp,
        default_kd_range=def_kd,
        nominal_prob=nom_prob,
        groups=tuple(groups),
    )


def _parse_actuator_sea(raw: Any) -> ActuatorSEADRConfig | None:
    if raw is None or raw is False:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"actuator_sea_dr must be a mapping, got {raw!r}")
    _check_unknown(
        "actuator_sea_dr",
        raw,
        frozenset({"enabled", "joints", "prob", "k_series_range"}),
    )
    if raw.get("enabled") is False:
        return None
    j_raw = raw.get("joints")
    if (
        not isinstance(j_raw, (list, tuple))
        or not j_raw
        or not all(isinstance(j, str) and j for j in j_raw)
    ):
        raise ValueError(f"actuator_sea_dr.joints must be a non-empty list of joint names, got {j_raw!r}")
    if len(set(j_raw)) != len(j_raw):
        raise ValueError(f"Duplicate joint in actuator_sea_dr.joints: {j_raw!r}")
    prob = _req_prob("actuator_sea_dr.prob", raw.get("prob", 0.60))
    k_range = _req_range(
        "actuator_sea_dr.k_series_range",
        raw.get("k_series_range", (200.0, 450.0)),
        lo_min=20.0,
        hi_max=50000.0,
    )
    return ActuatorSEADRConfig(joints=tuple(j_raw), prob=prob, k_series_range=k_range)


def _parse_actuator_forcerange(raw: Any) -> ActuatorForceRangeDRConfig | None:
    if raw is None or raw is False:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"actuator_forcerange_dr must be a mapping, got {raw!r}")
    _check_unknown("actuator_forcerange_dr", raw, frozenset({"enabled", "overrides", "scale_range"}))
    if raw.get("enabled") is False:
        return None
    ov_raw = raw.get("overrides", {})
    if not isinstance(ov_raw, Mapping):
        raise ValueError(f"actuator_forcerange_dr.overrides must be a mapping, got {ov_raw!r}")
    overrides: list[tuple[str, float]] = []
    for k, v in ov_raw.items():
        if not isinstance(k, str) or not k:
            raise ValueError(f"actuator_forcerange_dr.overrides key must be non-empty str, got {k!r}")
        lim = _req_finite(f"actuator_forcerange_dr.overrides[{k!r}]", v)
        if lim <= 0.0:
            raise ValueError(f"actuator_forcerange_dr.overrides[{k!r}] must be > 0, got {lim}")
        overrides.append((k, lim))
    scale_range = _req_range(
        "actuator_forcerange_dr.scale_range",
        raw.get("scale_range", (0.85, 1.00)),
        lo_min=0.20,
        hi_max=2.00,
    )
    return ActuatorForceRangeDRConfig(overrides=tuple(overrides), scale_range=scale_range)


def _parse_torso_load(raw: Any) -> TorsoLoadDRConfig | None:
    if raw is None or raw is False:
        return None
    if isinstance(raw, (list, tuple)):
        if len(raw) != 2:
            raise ValueError(f"torso_load_dr list form must be [prob, max_kg], got {raw!r}")
        prob = _req_prob("torso_load_dr[0]", raw[0])
        max_kg = _req_finite("torso_load_dr[1]", raw[1])
        if not (0.0 <= max_kg <= 15.0):
            raise ValueError(f"torso_load_dr max_kg must be in [0, 15], got {max_kg}")
        return TorsoLoadDRConfig(body="torso_link", prob=prob, min_kg=0.0, max_kg=max_kg)
    if not isinstance(raw, Mapping):
        raise ValueError(f"torso_load_dr must be a mapping or [prob, max_kg], got {raw!r}")
    _check_unknown(
        "torso_load_dr",
        raw,
        frozenset({
            "enabled",
            "body",
            "prob",
            "min_kg",
            "max_kg",
            "replace_base_mass_scale",
            "com_x_range",
            "replace_base_com_x",
        }),
    )
    if raw.get("enabled") is False:
        return None
    body = raw.get("body", "torso_link")
    if not isinstance(body, str) or not body:
        raise ValueError(f"torso_load_dr.body must be a non-empty str, got {body!r}")
    prob = _req_prob("torso_load_dr.prob", raw.get("prob", 1.0))
    replace_base = raw.get("replace_base_mass_scale", False)
    if not isinstance(replace_base, bool):
        raise ValueError(
            f"torso_load_dr.replace_base_mass_scale must be bool, got {replace_base!r}"
        )
    replace_com_x = raw.get("replace_base_com_x", False)
    if not isinstance(replace_com_x, bool):
        raise ValueError(
            f"torso_load_dr.replace_base_com_x must be bool, got {replace_com_x!r}"
        )
    com_x_raw = raw.get("com_x_range")
    com_x_range = (
        _req_range("torso_load_dr.com_x_range", com_x_raw, lo_min=-0.10, hi_max=0.10)
        if com_x_raw is not None
        else None
    )
    min_kg = _req_finite("torso_load_dr.min_kg", raw.get("min_kg", 0.0))
    max_kg = _req_finite("torso_load_dr.max_kg", raw.get("max_kg", 4.0))
    lo_bound = -3.0 if replace_base else 0.0
    if not (lo_bound <= min_kg <= max_kg <= 15.0):
        raise ValueError(
            f"torso_load_dr mass range must satisfy {lo_bound:g} <= min_kg <= max_kg <= 15, got {(min_kg, max_kg)!r}"
        )
    return TorsoLoadDRConfig(
        body=body,
        prob=prob,
        min_kg=min_kg,
        max_kg=max_kg,
        replace_base_mass_scale=replace_base,
        com_x_range=com_x_range,
        replace_base_com_x=replace_com_x,
    )


def _parse_obs_noise(raw: Any) -> ObsNoiseDRConfig | None:
    if raw is None or raw is False:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"obs_noise_dr must be a mapping, got {raw!r}")
    _check_unknown("obs_noise_dr", raw, frozenset({"enabled", "dq_std_by_joint", "gyro_std"}))
    if raw.get("enabled") is False:
        return None
    dq_map = raw.get("dq_std_by_joint", {})
    if not isinstance(dq_map, Mapping):
        raise ValueError(f"obs_noise_dr.dq_std_by_joint must be a mapping, got {dq_map!r}")
    items = []
    for k, v in dq_map.items():
        if not isinstance(k, str) or not k:
            raise ValueError(f"obs_noise_dr.dq_std_by_joint key must be str, got {k!r}")
        fv = _req_finite(f"obs_noise_dr.dq_std_by_joint[{k!r}]", v)
        if not (0.0 <= fv <= 5.0):
            raise ValueError(f"obs_noise_dr dq_std out of [0, 5]: {fv}")
        items.append((k, fv))
    gyro_std = _req_finite("obs_noise_dr.gyro_std", raw.get("gyro_std", 0.0))
    if not (0.0 <= gyro_std <= 2.0):
        raise ValueError(f"obs_noise_dr.gyro_std out of [0, 2]: {gyro_std}")
    return ObsNoiseDRConfig(dq_std_by_joint=tuple(items), gyro_std=gyro_std)


def _parse_smoothness_reward(raw: Any) -> SmoothnessRewardDRConfig | None:
    if raw is None or raw is False:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"smoothness_reward_dr must be a mapping, got {raw!r}")
    _check_unknown(
        "smoothness_reward_dr",
        raw,
        frozenset({
            "enabled", "q_rate_weight", "q_acc_weight", "tau_rate_weight",
            "joint_smooth_multipliers", "joint_tau_rate_multipliers", "default_tau_rate_mult",
            "hy_whip_weight", "hy_whip_deadzone_rad", "hy_hr_fine_extra_weight",
            "stance_yaw_slip_weight", "stance_force_thresh_n", "ref_scale_rad",
        }),
    )
    if raw.get("enabled") is False:
        return None

    def _nonneg(name: str, default: float) -> float:
        v = _req_finite(f"smoothness_reward_dr.{name}", raw.get(name, default))
        if v < 0.0:
            raise ValueError(f"smoothness_reward_dr.{name} must be >= 0, got {v}")
        return v

    def _parse_mult(name: str) -> tuple[tuple[str, float], ...]:
        m = raw.get(name, {})
        if not isinstance(m, Mapping):
            raise ValueError(f"smoothness_reward_dr.{name} must be a mapping")
        out = []
        for k, v in m.items():
            fv = _req_finite(f"smoothness_reward_dr.{name}[{k!r}]", v)
            if fv < 0.0:
                raise ValueError(f"smoothness_reward_dr.{name}[{k!r}] must be >= 0")
            out.append((str(k), fv))
        return tuple(out)

    ref_sc = _req_finite("smoothness_reward_dr.ref_scale_rad", raw.get("ref_scale_rad", 0.3507))
    if ref_sc <= 0.0:
        raise ValueError(f"smoothness_reward_dr.ref_scale_rad must be > 0, got {ref_sc}")
    return SmoothnessRewardDRConfig(
        q_rate_weight=_nonneg("q_rate_weight", 0.0),
        q_acc_weight=_nonneg("q_acc_weight", 0.0),
        tau_rate_weight=_nonneg("tau_rate_weight", 0.0),
        joint_smooth_multipliers=_parse_mult("joint_smooth_multipliers"),
        joint_tau_rate_multipliers=_parse_mult("joint_tau_rate_multipliers"),
        default_tau_rate_mult=_nonneg("default_tau_rate_mult", 0.25),
        hy_whip_weight=_nonneg("hy_whip_weight", 0.0),
        hy_whip_deadzone_rad=_nonneg("hy_whip_deadzone_rad", 0.34906585),
        hy_hr_fine_extra_weight=_nonneg("hy_hr_fine_extra_weight", 0.0),
        stance_yaw_slip_weight=_nonneg("stance_yaw_slip_weight", 0.0),
        stance_force_thresh_n=_nonneg("stance_force_thresh_n", 20.0),
        ref_scale_rad=ref_sc,
    )


def _parse_settle_window(raw: Any) -> SettleWindowDRConfig | None:
    if raw is None or raw is False:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"settle_window_dr must be a mapping, got {raw!r}")
    _check_unknown(
        "settle_window_dr",
        raw,
        frozenset({"enabled", "prob", "clip_start", "clip_count", "frame_max_offset"}),
    )
    if raw.get("enabled") is False:
        return None
    prob = _req_prob("settle_window_dr.prob", raw.get("prob", 0.05))
    cs = int(raw.get("clip_start", -1))
    cc = int(raw.get("clip_count", 0))
    fmo = int(raw.get("frame_max_offset", 10))
    if cc < 0 or fmo < 0:
        raise ValueError(f"Invalid settle_window_dr clip_count={cc} / frame_max_offset={fmo}")
    return SettleWindowDRConfig(prob=prob, clip_start=cs, clip_count=cc, frame_max_offset=fmo)


def parse_hardware_dr_config(raw: Any) -> HardwareDRConfig | None:
    """Parse optional ``hardware_dr`` mapping; return ``None`` when disabled/empty."""
    if raw is None or raw is False:
        return None
    if isinstance(raw, HardwareDRConfig):
        return raw if raw.any_enabled() else None
    if not isinstance(raw, Mapping):
        raise ValueError(f"hardware_dr must be a mapping or None, got {raw!r}")
    _check_unknown("hardware_dr", raw, _ALLOWED_TOP_KEYS)
    if raw.get("enabled") is False:
        return None
    cfg = HardwareDRConfig(
        substep_delay_dr=_parse_substep_delay(raw.get("substep_delay_dr")),
        geom_solref_dr=_parse_geom_solref(raw.get("geom_solref_dr")),
        actuator_pd_dr=_parse_actuator_pd(raw.get("actuator_pd_dr")),
        actuator_sea_dr=_parse_actuator_sea(raw.get("actuator_sea_dr")),
        actuator_forcerange_dr=_parse_actuator_forcerange(raw.get("actuator_forcerange_dr")),
        torso_load_dr=_parse_torso_load(raw.get("torso_load_dr")),
        obs_noise_dr=_parse_obs_noise(raw.get("obs_noise_dr")),
        smoothness_reward_dr=_parse_smoothness_reward(raw.get("smoothness_reward_dr")),
        settle_window_dr=_parse_settle_window(raw.get("settle_window_dr")),
    )
    return cfg if cfg.any_enabled() else None


def extra_model_batch_fields(cfg: HardwareDRConfig | None) -> tuple[str, ...]:
    """Return additional ``mujoco_warp.Model`` field names that must be per-env batched."""
    if cfg is None:
        return ()
    out: list[str] = []
    if cfg.geom_solref_dr is not None:
        out.append("geom_solref")
    if cfg.actuator_pd_dr is not None or cfg.actuator_sea_dr is not None:
        out.extend(("actuator_gainprm", "actuator_biasprm"))
    if cfg.actuator_forcerange_dr is not None:
        out.append("actuator_forcerange")
    if cfg.torso_load_dr is not None and cfg.torso_load_dr.com_x_range is not None:
        out.append("body_ipos")
    return tuple(out)


def substep_delay_cov_for_progress(cfg: SubstepDelayDRConfig, progress: float) -> float:
    """Linear ramp from ``start_cov`` to ``target_cov`` across ``ramp=[a, b]``."""
    f = min(1.0, max(0.0, float(progress)))
    if cfg.ramp is None:
        return float(cfg.target_cov)
    a, b = cfg.ramp
    if f <= a:
        return float(cfg.start_cov)
    if f >= b or b <= a:
        return float(cfg.target_cov)
    return float(cfg.start_cov + (cfg.target_cov - cfg.start_cov) * (f - a) / (b - a))


if wp is not None:
    wp.set_module_options({"max_unroll": 1, "enable_backward": False})

    @wp.kernel
    def _push_and_select_substep_delay(
        issued: wp.array2d(dtype=wp.float32),
        ring: wp.array3d(dtype=wp.float32),
        delay_sub: wp.array(dtype=wp.int32),
        ctrl_out: wp.array2d(dtype=wp.float32),
        max_substeps: int,
    ):
        i, j = wp.tid()
        for k in range(max_substeps, 0, -1):
            ring[i, k, j] = ring[i, k - 1, j]
        ring[i, 0, j] = issued[i, j]
        d = wp.clamp(delay_sub[i], 0, max_substeps)
        ctrl_out[i, j] = ring[i, d, j]

    @wp.kernel
    def _inject_sea_q_meas_kernel(
        obs: wp.array2d(dtype=wp.float32),
        actuator_force: wp.array2d(dtype=wp.float32),
        sea_inv_k_pol: wp.array2d(dtype=wp.float32),
        order: wp.array(dtype=wp.int32),
        dof: int,
    ):
        """Inject motor-encoder SEA spring windup (q_meas = q_phys + tau / K_series) into latest actor obs joint_pos."""
        i, lane = wp.tid()
        inv_k = sea_inv_k_pol[i, lane]
        if inv_k > 0.0:
            b = order[lane]
            tau = actuator_force[i, b]
            obs[i, 30 + 9 * dof + lane] = obs[i, 30 + 9 * dof + lane] + tau * inv_k

    @wp.kernel
    def _inject_sensor_obs_noise_kernel(
        obs: wp.array2d(dtype=wp.float32),
        obs_rng: wp.array(dtype=wp.int32),
        done_u8: wp.array(dtype=wp.uint8),
        dq_extra_std_pol: wp.array(dtype=wp.float32),
        gyro_extra_std: float,
        dof: int,
        initial: int,
        seed: int,
    ):
        """Add calibrated Gaussian sensor noise to actor obs gyro & joint_vel slots."""
        i, lane = wp.tid()
        if initial == 2 and done_u8[i] == wp.uint8(0):
            return
        state = wp.rand_init(seed ^ 0x5E2075, obs_rng[i] * 64 + lane)
        if lane < 3 and gyro_extra_std > 0.0:
            n_g = gyro_extra_std * wp.randn(state)
            if initial == 0:
                obs[i, 27 + lane] = obs[i, 27 + lane] + n_g
            else:
                for h in range(10):
                    obs[i, 3 * h + lane] = obs[i, 3 * h + lane] + n_g
        if lane < dof:
            sd = dq_extra_std_pol[lane]
            if sd > 0.0:
                n_dq = sd * wp.randn(state)
                base = 30 + 10 * dof
                if initial == 0:
                    obs[i, base + 9 * dof + lane] = obs[i, base + 9 * dof + lane] + n_dq
                else:
                    for h in range(10):
                        obs[i, base + h * dof + lane] = obs[i, base + h * dof + lane] + n_dq

    @wp.kernel
    def _apply_smoothness_and_nullspace_reward_kernel(
        ref: wp.array2d(dtype=wp.float32),
        old_frame: wp.array(dtype=wp.int32),
        q: wp.array2d(dtype=wp.float32),
        v: wp.array2d(dtype=wp.float32),
        q_tgt: wp.array2d(dtype=wp.float32),
        cv: wp.array3d(dtype=wp.float32),
        ids: wp.array(dtype=wp.int32),
        peak: wp.array2d(dtype=wp.float32),
        stats: wp.array2d(dtype=wp.float32),
        channels: wp.array2d(dtype=wp.float32),
        prev_q_res: wp.array2d(dtype=wp.float32),
        prev2_q_res: wp.array2d(dtype=wp.float32),
        prev_tau_norm: wp.array2d(dtype=wp.float32),
        q_smooth_w: wp.array(dtype=wp.float32),
        tau_rate_w: wp.array(dtype=wp.float32),
        kp_nom: wp.array(dtype=wp.float32),
        kd_nom: wp.array(dtype=wp.float32),
        tau_lim_nom: wp.array(dtype=wp.float32),
        hy_mask: wp.array(dtype=wp.float32),
        hy_hr_mask: wp.array(dtype=wp.float32),
        body_cols: int,
        dof: int,
        num_support: int,
        foot_l_role: int,
        foot_r_role: int,
        q_rate_w: float,
        q_acc_w: float,
        tau_rate_scale: float,
        hy_whip_w: float,
        hy_whip_dz: float,
        hy_hr_fine_w: float,
        yaw_slip_w: float,
        stance_f_thresh: float,
        inv_ref_scale_sq: float,
    ):
        """Fused hardware-smoothness post-reward kernel."""
        i = wp.tid()
        f = old_frame[i]
        step_num = stats[i, 3]
        q_rate_sum = float(0.0)
        q_acc_sum = float(0.0)
        tau_rate_sum = float(0.0)
        hy_whip_sum = float(0.0)
        hy_hr_fine_sum = float(0.0)

        for j in range(dof):
            rj = ref[f, body_cols + j]
            qj = q[i, 7 + j]
            dqj = v[i, 6 + j]
            qt = q_tgt[i, j]
            res = qt - rj
            p1 = prev_q_res[i, j]
            p2 = prev2_q_res[i, j]
            d1 = res - p1
            d2 = d1 - (p1 - p2)
            prev2_q_res[i, j] = p1
            prev_q_res[i, j] = res

            sw = q_smooth_w[j] * inv_ref_scale_sq
            if step_num >= 2.0:
                q_rate_sum += sw * d1 * d1
            if step_num >= 3.0:
                q_acc_sum += sw * d2 * d2

            tlim = wp.max(tau_lim_nom[j], 1.0)
            tau_raw = kp_nom[j] * (qt - qj) - kd_nom[j] * dqj
            tau_n = wp.clamp(tau_raw / tlim, -1.0, 1.0)
            dtau = tau_n - prev_tau_norm[i, j]
            prev_tau_norm[i, j] = tau_n
            if step_num >= 2.0:
                tau_rate_sum += tau_rate_w[j] * dtau * dtau

            if hy_mask[j] > 0.0 and hy_whip_w > 0.0:
                exc = wp.max(wp.abs(res) - hy_whip_dz, 0.0)
                hy_whip_sum += exc * exc

            if hy_hr_mask[j] > 0.0 and hy_hr_fine_w > 0.0:
                dq_err = qj - rj
                dq2 = dq_err * dq_err
                dq_c = wp.sqrt(dq2 + 2.5e-5) - 5.0e-3
                hy_hr_fine_sum += 0.35 * wp.exp(-dq2 / 0.0225) + 0.65 * wp.exp(-dq_c / 0.035)

        yaw_slip_sum = float(0.0)
        if yaw_slip_w > 0.0:
            for fk in range(2):
                f_role = wp.where(fk == 0, foot_l_role, foot_r_role)
                fb = ids[f_role]
                if peak[i, num_support + fk] > stance_f_thresh:
                    wz = cv[i, fb, 2]
                    yaw_slip_sum += wp.min(wz * wz, 25.0)

        r_reg_delta = (
            -wp.min(q_rate_w * q_rate_sum, 15.0)
            - wp.min(q_acc_w * q_acc_sum, 15.0)
            - wp.min(tau_rate_scale * tau_rate_sum, 15.0)
            - wp.min(hy_whip_w * hy_whip_sum, 10.0)
        )
        if hy_hr_fine_w > 0.0:
            channels[i, 1] = channels[i, 1] + 0.02 * (hy_hr_fine_w * (1.3 / float(dof))) * hy_hr_fine_sum
        if yaw_slip_w > 0.0 and yaw_slip_sum > 0.0:
            channels[i, 2] = channels[i, 2] - 0.02 * wp.min(yaw_slip_w * yaw_slip_sum, 10.0)
        channels[i, 3] = channels[i, 3] + 0.02 * r_reg_delta


class HardwareDRState:
    """Applies static per-env hardware DR fields and maintains the CUDA-graph-safe substep delay ring."""

    def __init__(
        self,
        cfg: HardwareDRConfig,
        m_host: Any,
        m_device: Any,
        n: int,
        dof: int,
        device: torch.device,
        ctrl_tensor: torch.Tensor,
    ) -> None:
        self.cfg = cfg
        self.n = int(n)
        self.dof = int(dof)
        self.device = device
        self.torso_load_extra: torch.Tensor | None = None
        self.torso_load_body_id: int | None = None
        self.torso_base_mass: torch.Tensor | None = None
        self.torso_base_inertia: torch.Tensor | None = None
        self.torso_loaded_mass: torch.Tensor | None = None
        self.torso_loaded_inertia: torch.Tensor | None = None
        self.torso_base_ipos_x: float | None = None
        self.torso_com_x_delta: torch.Tensor | None = None
        self.torso_loaded_ipos_x: torch.Tensor | None = None
        self.geom_solref_sampled: torch.Tensor | None = None
        self.kp_scale: torch.Tensor | None = None
        self.kd_scale: torch.Tensor | None = None
        self.has_sea = cfg.actuator_sea_dr is not None
        self.sea_active_env: torch.Tensor | None = None
        self.sea_k_series_env: torch.Tensor | None = None
        self.sea_inv_k_sdk: torch.Tensor | None = None
        self.sea_joint_names: tuple[str, ...] = ()
        self._sea_joint_idxs: tuple[int, ...] = ()
        self._sea_inv_k_pol: torch.Tensor | None = None
        self._sea_order_pol: torch.Tensor | None = None
        self._actuator_force: torch.Tensor | None = None
        self._wp_sea_inv_k_pol = None
        self._wp_sea_order_pol = None
        self._wp_actuator_force = None
        self.forcerange_limits: torch.Tensor | None = None
        self._m_host = m_host
        self._name_to_idx: dict[str, int] = {}
        self._engine: Any = None

        act_joint_names = [m_host.joint(int(j)).name for j in m_host.actuator_trnid[:, 0]]
        if len(act_joint_names) != self.dof:
            raise ValueError(f"Expected {self.dof} actuators, got {len(act_joint_names)}")
        name_to_idx = {name: idx for idx, name in enumerate(act_joint_names)}
        self._name_to_idx = name_to_idx
        self._act_joint_names = act_joint_names

        if cfg.geom_solref_dr is not None:
            self._apply_geom_solref(cfg.geom_solref_dr, m_device)
        if cfg.actuator_pd_dr is not None:
            self._apply_actuator_pd(cfg.actuator_pd_dr, name_to_idx, m_device)
        if cfg.actuator_sea_dr is not None:
            self._apply_actuator_sea(cfg.actuator_sea_dr, name_to_idx, m_device)
        if cfg.actuator_forcerange_dr is not None:
            self._apply_actuator_forcerange(cfg.actuator_forcerange_dr, name_to_idx, m_host, m_device)
        if cfg.torso_load_dr is not None:
            self._apply_torso_load(cfg.torso_load_dr, m_host, m_device)

        self.has_substep_delay = cfg.substep_delay_dr is not None
        self.delay_cov_t: torch.Tensor | None = None
        self.delay_substeps: torch.Tensor | None = None
        self.issued_ctrl: torch.Tensor | None = None
        self.ring: torch.Tensor | None = None
        self._wp_issued = None
        self._wp_ring = None
        self._wp_delay_sub = None
        self._wp_ctrl = None
        self._nonzero_cdf: torch.Tensor | None = None
        self._zeros_i32: torch.Tensor | None = None
        self._max_substeps: int = 0
        self.target_cov: float = 0.0
        self.start_cov: float = 0.0

        self.has_obs_noise = cfg.obs_noise_dr is not None
        self.has_smoothness_reward = cfg.smoothness_reward_dr is not None
        self.has_settle_window = (
            cfg.settle_window_dr is not None
            and cfg.settle_window_dr.prob > 0.0
            and cfg.settle_window_dr.clip_count > 0
            and cfg.settle_window_dr.clip_start >= 0
        )
        self._dq_extra_std_pol: torch.Tensor | None = None
        self._wp_dq_extra_std_pol = None
        self._wp_obs = None
        self._wp_obs_rng = None
        self._wp_done_u8 = None
        self._wp_old_frame = None
        self._wp_q = None
        self._wp_v = None
        self._gyro_extra_std: float = 0.0
        self._prev_q_res: torch.Tensor | None = None
        self._prev2_q_res: torch.Tensor | None = None
        self._prev_tau_norm: torch.Tensor | None = None
        self._q_smooth_w: torch.Tensor | None = None
        self._tau_rate_w: torch.Tensor | None = None
        self._kp_nom: torch.Tensor | None = None
        self._kd_nom: torch.Tensor | None = None
        self._tau_lim_nom: torch.Tensor | None = None
        self._hy_mask: torch.Tensor | None = None
        self._hy_hr_mask: torch.Tensor | None = None
        self._wp_smooth_tensors: list[Any] | None = None
        self._settle_starts: torch.Tensor | None = None
        self._settle_lens: torch.Tensor | None = None

        if cfg.substep_delay_dr is not None:
            sc = cfg.substep_delay_dr
            self._max_substeps = int(sc.max_substeps)
            self.target_cov = float(sc.target_cov)
            self.start_cov = float(sc.start_cov)
            self.delay_cov_t = torch.tensor(self.start_cov, dtype=torch.float32, device=device)
            self.delay_substeps = torch.zeros((self.n,), dtype=torch.int32, device=device)
            self.issued_ctrl = torch.zeros((self.n, self.dof), dtype=torch.float32, device=device)
            self.ring = torch.zeros(
                (self.n, self._max_substeps + 1, self.dof), dtype=torch.float32, device=device
            )
            self._zeros_i32 = torch.zeros((self.n,), dtype=torch.int32, device=device)
            weights = (
                [1.0] * self._max_substeps
                if sc.nonzero_weights is None
                else [float(w) for w in sc.nonzero_weights]
            )
            w_t = torch.tensor(weights, dtype=torch.float32, device=device)
            self._nonzero_cdf = torch.cumsum(w_t / w_t.sum(), dim=0)
            if device.type == "cuda" and wp is not None:
                self._wp_issued = wp.from_torch(self.issued_ctrl)
                self._wp_ring = wp.from_torch(self.ring)
                self._wp_delay_sub = wp.from_torch(self.delay_substeps)
                self._wp_ctrl = wp.from_torch(ctrl_tensor)

    def _to_torch(self, field: Any) -> torch.Tensor:
        if isinstance(field, torch.Tensor):
            return field
        assert wp is not None
        return wp.to_torch(field)

    def _apply_geom_solref(self, cfg: GeomSolrefDRConfig, m_device: Any) -> None:
        solref = self._to_torch(m_device.geom_solref)
        if int(solref.shape[0]) != self.n:
            raise ValueError(
                f"geom_solref must be batched with leading dim {self.n}, got {tuple(solref.shape)}"
            )
        tc = torch.empty((self.n,), dtype=torch.float32, device=self.device).uniform_(*cfg.timeconst_range)
        dr = torch.empty((self.n,), dtype=torch.float32, device=self.device).uniform_(*cfg.dampratio_range)
        is_hard = torch.rand((self.n,), device=self.device) < cfg.hard_prob
        tc = torch.where(is_hard, torch.full_like(tc, cfg.hard_solref[0]), tc)
        dr = torch.where(is_hard, torch.full_like(dr, cfg.hard_solref[1]), dr)
        sampled = torch.stack((tc, dr), dim=-1)
        solref[:, :, :] = sampled[:, None, :]
        self.geom_solref_sampled = sampled
        if cfg.torsional_scale_range is not None:
            friction = self._to_torch(m_device.geom_friction)
            tor_scale = torch.empty((self.n, 1), dtype=torch.float32, device=self.device).uniform_(
                *cfg.torsional_scale_range
            )
            friction[:, :, 1].mul_(tor_scale)

    def _apply_actuator_pd(
        self, cfg: ActuatorPDDRConfig, name_to_idx: Mapping[str, int], m_device: Any
    ) -> None:
        kp_lo = torch.full((self.dof,), cfg.default_kp_range[0], dtype=torch.float32, device=self.device)
        kp_hi = torch.full((self.dof,), cfg.default_kp_range[1], dtype=torch.float32, device=self.device)
        kd_lo = torch.full((self.dof,), cfg.default_kd_range[0], dtype=torch.float32, device=self.device)
        kd_hi = torch.full((self.dof,), cfg.default_kd_range[1], dtype=torch.float32, device=self.device)
        for grp in cfg.groups:
            for jn in grp.joints:
                if jn not in name_to_idx:
                    raise ValueError(
                        f"Unknown joint {jn!r} in actuator_pd_dr.groups (available: {sorted(name_to_idx)})"
                    )
                idx = name_to_idx[jn]
                kp_lo[idx], kp_hi[idx] = grp.kp_range
                kd_lo[idx], kd_hi[idx] = grp.kd_range
        kp_scale = kp_lo[None, :] + (kp_hi - kp_lo)[None, :] * torch.rand(
            (self.n, self.dof), device=self.device
        )
        kd_scale = kd_lo[None, :] + (kd_hi - kd_lo)[None, :] * torch.rand(
            (self.n, self.dof), device=self.device
        )
        if cfg.nominal_prob > 0.0:
            nom = torch.rand((self.n, 1), device=self.device) < cfg.nominal_prob
            kp_scale = torch.where(nom, torch.ones_like(kp_scale), kp_scale)
            kd_scale = torch.where(nom, torch.ones_like(kd_scale), kd_scale)
        gainprm = self._to_torch(m_device.actuator_gainprm)
        biasprm = self._to_torch(m_device.actuator_biasprm)
        if int(gainprm.shape[0]) != self.n or int(biasprm.shape[0]) != self.n:
            raise ValueError(
                f"actuator_gainprm/biasprm must be batched with leading dim {self.n}, "
                f"got {tuple(gainprm.shape)} / {tuple(biasprm.shape)}"
            )
        gainprm[:, :, 0].mul_(kp_scale)
        biasprm[:, :, 1].mul_(kp_scale)
        biasprm[:, :, 2].mul_(kd_scale)
        self.kp_scale = kp_scale
        self.kd_scale = kd_scale

    def _apply_actuator_sea(
        self, cfg: ActuatorSEADRConfig, name_to_idx: Mapping[str, int], m_device: Any
    ) -> None:
        joint_idxs: list[int] = []
        for jn in cfg.joints:
            if jn not in name_to_idx:
                raise ValueError(
                    f"Unknown joint {jn!r} in actuator_sea_dr.joints (available: {sorted(name_to_idx)})"
                )
            joint_idxs.append(int(name_to_idx[jn]))
        gainprm = self._to_torch(m_device.actuator_gainprm)
        biasprm = self._to_torch(m_device.actuator_biasprm)
        if int(gainprm.shape[0]) != self.n or int(biasprm.shape[0]) != self.n:
            raise ValueError(
                f"actuator_gainprm/biasprm must be batched with leading dim {self.n}, "
                f"got {tuple(gainprm.shape)} / {tuple(biasprm.shape)}"
            )
        active = torch.rand((self.n,), device=self.device) < cfg.prob
        k_val = torch.empty((self.n,), dtype=torch.float32, device=self.device).uniform_(
            *cfg.k_series_range
        )
        inv_k = torch.where(active, 1.0 / k_val, torch.zeros_like(k_val))
        inv_k_sdk = torch.zeros((self.n, self.dof), dtype=torch.float32, device=self.device)
        for idx in joint_idxs:
            kp_cur = gainprm[:, idx, 0]
            sea_fac = torch.where(active, k_val / (kp_cur + k_val), torch.ones_like(kp_cur))
            gainprm[:, idx, 0].mul_(sea_fac)
            biasprm[:, idx, 1].mul_(sea_fac)
            inv_k_sdk[:, idx].copy_(inv_k)
        self.sea_active_env = active
        self.sea_k_series_env = torch.where(active, k_val, torch.full_like(k_val, float("inf")))
        self.sea_inv_k_sdk = inv_k_sdk
        self.sea_joint_names = tuple(cfg.joints)
        self._sea_joint_idxs = tuple(joint_idxs)

    def _apply_actuator_forcerange(
        self,
        cfg: ActuatorForceRangeDRConfig,
        name_to_idx: Mapping[str, int],
        m_host: Any,
        m_device: Any,
    ) -> None:
        base_lim = (
            torch.as_tensor(m_host.actuator_forcerange[:, 1], dtype=torch.float32, device=self.device)
            .abs()
            .clone()
        )
        for jn, lim in cfg.overrides:
            if jn not in name_to_idx:
                raise ValueError(
                    f"Unknown joint {jn!r} in actuator_forcerange_dr.overrides "
                    f"(available: {sorted(name_to_idx)})"
                )
            base_lim[name_to_idx[jn]] = float(lim)
        scale = torch.empty((self.n, self.dof), dtype=torch.float32, device=self.device).uniform_(
            *cfg.scale_range
        )
        eff_lim = base_lim[None, :] * scale
        forcerange = self._to_torch(m_device.actuator_forcerange)
        if int(forcerange.shape[0]) != self.n:
            raise ValueError(
                f"actuator_forcerange must be batched with leading dim {self.n}, "
                f"got {tuple(forcerange.shape)}"
            )
        forcerange[:, :, 0].copy_(-eff_lim)
        forcerange[:, :, 1].copy_(eff_lim)
        self.forcerange_limits = eff_lim

    def _apply_torso_load(self, cfg: TorsoLoadDRConfig, m_host: Any, m_device: Any) -> None:
        try:
            body_id = int(m_host.body(cfg.body).id)
        except Exception as exc:
            raise ValueError(f"Unknown body {cfg.body!r} in torso_load_dr") from exc
        self.torso_load_body_id = body_id
        mass = self._to_torch(m_device.body_mass)
        inertia = self._to_torch(m_device.body_inertia)
        if int(mass.shape[0]) != self.n or int(inertia.shape[0]) != self.n:
            raise ValueError(
                f"body_mass/body_inertia must be batched with leading dim {self.n}, "
                f"got {tuple(mass.shape)} / {tuple(inertia.shape)}"
            )
        old_m = mass[:, body_id].clone()
        old_i = inertia[:, body_id, :].clone()
        self.torso_base_mass = old_m
        self.torso_base_inertia = old_i
        if cfg.prob <= 0.0 or (cfg.min_kg == 0.0 and cfg.max_kg == 0.0):
            self.torso_load_extra = torch.zeros((self.n,), dtype=torch.float32, device=self.device)
            self.torso_loaded_mass = old_m.clone()
            self.torso_loaded_inertia = old_i.clone()
            self._apply_torso_com_x(cfg, body_id, m_host, m_device)
            return
        min_resulting = float((old_m + cfg.min_kg).min().item())
        if min_resulting < 1.0:
            raise ValueError(
                f"torso_load_dr would produce unsafe mass {min_resulting:.3f} kg < 1.0 kg "
                f"(base_min={float(old_m.min().item()):.3f}, min_kg={cfg.min_kg})"
            )
        has_load = (torch.rand((self.n,), device=self.device) < cfg.prob).float()
        extra = has_load * torch.empty((self.n,), dtype=torch.float32, device=self.device).uniform_(
            cfg.min_kg, cfg.max_kg
        )
        ratio = (old_m + extra) / old_m
        mass[:, body_id] = old_m + extra
        inertia[:, body_id, :] *= ratio[:, None]
        self.torso_load_extra = extra
        self.torso_loaded_mass = mass[:, body_id].clone()
        self.torso_loaded_inertia = inertia[:, body_id, :].clone()
        self._apply_torso_com_x(cfg, body_id, m_host, m_device)

    def _apply_torso_com_x(
        self, cfg: TorsoLoadDRConfig, body_id: int, m_host: Any, m_device: Any
    ) -> None:
        if cfg.com_x_range is None:
            return
        ipos = self._to_torch(m_device.body_ipos)
        if int(ipos.shape[0]) != self.n:
            raise ValueError(
                f"body_ipos must be batched with leading dim {self.n}, got {tuple(ipos.shape)}"
            )
        base_x = float(m_host.body_ipos[body_id, 0])
        dx = torch.empty((self.n,), dtype=torch.float32, device=self.device).uniform_(*cfg.com_x_range)
        if cfg.replace_base_com_x:
            pre_diff = float((ipos[:, body_id, 0] - base_x).abs().max().item())
            if pre_diff > 1e-4:
                raise RuntimeError(
                    f"Single-layer torso CoM-X DR detected prior X stacking (max_diff={pre_diff:.6f} m)"
                )
            ipos[:, body_id, 0].copy_(base_x + dx)
        else:
            ipos[:, body_id, 0].add_(dx)
        self.torso_base_ipos_x = base_x
        self.torso_com_x_delta = dx
        self.torso_loaded_ipos_x = ipos[:, body_id, 0].clone()

    def sea_comx_audit(self) -> dict[str, Any]:
        sea_cfg = self.cfg.actuator_sea_dr
        if sea_cfg is not None and self.sea_active_env is not None and self.sea_k_series_env is not None:
            active = self.sea_active_env
            n_act = int(active.sum().item())
            if n_act > 0:
                k_act = self.sea_k_series_env[active]
                k_min = round(float(k_act.min().item()), 3)
                k_mean = round(float(k_act.mean().item()), 3)
                k_max = round(float(k_act.max().item()), 3)
            else:
                k_min = k_mean = k_max = None
            sea_block: dict[str, Any] = {
                "enabled": True,
                "joints": list(self.sea_joint_names),
                "prob_configured": float(sea_cfg.prob),
                "active_envs": n_act,
                "active_frac": round(float(n_act) / float(max(self.n, 1)), 4),
                "k_series_range": [float(sea_cfg.k_series_range[0]), float(sea_cfg.k_series_range[1])],
                "k_min": k_min,
                "k_mean": k_mean,
                "k_max": k_max,
            }
        else:
            sea_block = {"enabled": False}

        tl_cfg = self.cfg.torso_load_dr
        if (
            tl_cfg is not None
            and tl_cfg.com_x_range is not None
            and self.torso_com_x_delta is not None
            and self.torso_loaded_ipos_x is not None
        ):
            dx = self.torso_com_x_delta
            com_block: dict[str, Any] = {
                "enabled": True,
                "body": tl_cfg.body,
                "body_id": int(self.torso_load_body_id) if self.torso_load_body_id is not None else -1,
                "replace_base_com_x": bool(tl_cfg.replace_base_com_x),
                "com_x_range_m": [float(tl_cfg.com_x_range[0]), float(tl_cfg.com_x_range[1])],
                "base_ipos_x_m": round(float(self.torso_base_ipos_x or 0.0), 6),
                "delta_min_m": round(float(dx.min().item()), 6),
                "delta_mean_m": round(float(dx.mean().item()), 6),
                "delta_max_m": round(float(dx.max().item()), 6),
                "loaded_min_m": round(float(self.torso_loaded_ipos_x.min().item()), 6),
                "loaded_max_m": round(float(self.torso_loaded_ipos_x.max().item()), 6),
            }
        else:
            com_block = {"enabled": False}
        return {"sea": sea_block, "torso_com_x": com_block}

    def torso_mass_audit(self) -> dict[str, Any]:
        cfg = self.cfg.torso_load_dr
        if cfg is None or self.torso_loaded_mass is None or self.torso_base_mass is None:
            return {"enabled": False}
        return {
            "enabled": True,
            "body": cfg.body,
            "body_id": int(self.torso_load_body_id) if self.torso_load_body_id is not None else -1,
            "replace_base_mass_scale": bool(cfg.replace_base_mass_scale),
            "prob": float(cfg.prob),
            "delta_range_kg": [float(cfg.min_kg), float(cfg.max_kg)],
            "base_min_kg": round(float(self.torso_base_mass.min().item()), 4),
            "base_max_kg": round(float(self.torso_base_mass.max().item()), 4),
            "min_kg": round(float(self.torso_loaded_mass.min().item()), 4),
            "mean_kg": round(float(self.torso_loaded_mass.mean().item()), 4),
            "max_kg": round(float(self.torso_loaded_mass.max().item()), 4),
        }

    def summary_audit(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "torso_mass": self.torso_mass_audit(),
            "sea_comx": self.sea_comx_audit(),
        }
        if self.kd_scale is not None and self.cfg.actuator_pd_dr is not None:
            groups_out = []
            for grp in self.cfg.actuator_pd_dr.groups:
                idxs = [self._name_to_idx[jn] for jn in grp.joints]
                kd_g = self.kd_scale[:, idxs]
                kp_g = self.kp_scale[:, idxs] if self.kp_scale is not None else None
                groups_out.append({
                    "joints": list(grp.joints),
                    "kp_range_configured": [float(grp.kp_range[0]), float(grp.kp_range[1])],
                    "kd_range_configured": [float(grp.kd_range[0]), float(grp.kd_range[1])],
                    "kp_min": round(float(kp_g.min().item()), 4) if kp_g is not None else None,
                    "kp_max": round(float(kp_g.max().item()), 4) if kp_g is not None else None,
                    "kd_min": round(float(kd_g.min().item()), 4),
                    "kd_max": round(float(kd_g.max().item()), 4),
                })
            out["actuator_pd"] = {
                "enabled": True,
                "default_kp_range": list(self.cfg.actuator_pd_dr.default_kp_range),
                "default_kd_range": list(self.cfg.actuator_pd_dr.default_kd_range),
                "groups": groups_out,
            }
        if self.forcerange_limits is not None and self.cfg.actuator_forcerange_dr is not None:
            ov_live = {}
            for jn, lim in self.cfg.actuator_forcerange_dr.overrides:
                col = self.forcerange_limits[:, self._name_to_idx[jn]]
                ov_live[jn] = {
                    "override_nm": float(lim),
                    "min_nm": round(float(col.min().item()), 3),
                    "max_nm": round(float(col.max().item()), 3),
                }
            out["actuator_forcerange"] = {
                "enabled": True,
                "scale_range": list(self.cfg.actuator_forcerange_dr.scale_range),
                "overrides": ov_live,
            }
        if self.has_substep_delay and self.cfg.substep_delay_dr is not None:
            sc = self.cfg.substep_delay_dr
            out["substep_delay"] = {
                "enabled": True,
                "max_substeps": int(sc.max_substeps),
                "start_cov": float(sc.start_cov),
                "target_cov": float(sc.target_cov),
                "ramp": list(sc.ramp) if sc.ramp is not None else None,
            }
        if self.cfg.settle_window_dr is not None:
            sw = self.cfg.settle_window_dr
            out["settle_window"] = {
                "enabled": bool(self.has_settle_window),
                "prob": float(sw.prob),
                "clip_start": int(sw.clip_start),
                "clip_count": int(sw.clip_count),
                "frame_max_offset": int(sw.frame_max_offset),
            }
        return out

    def set_delay_prob(self, p: float) -> None:
        if self.delay_cov_t is not None:
            self.delay_cov_t.fill_(min(1.0, max(0.0, float(p))))

    def reset_delay(self, q_init: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        if not self.has_substep_delay:
            return
        assert self.delay_cov_t is not None
        assert self.delay_substeps is not None
        assert self.issued_ctrl is not None
        assert self.ring is not None
        assert self._nonzero_cdf is not None
        assert self._zeros_i32 is not None

        u = torch.rand((self.n,), device=self.device)
        is_delayed = u < self.delay_cov_t
        v = torch.rand((self.n,), device=self.device)
        if self._max_substeps == 1:
            bucket = torch.ones((self.n,), dtype=torch.int32, device=self.device)
        else:
            bucket = (v[:, None] >= self._nonzero_cdf[None, :-1]).sum(dim=1, dtype=torch.int32) + 1
        sampled = torch.where(is_delayed, bucket, self._zeros_i32)

        if mask is None:
            self.delay_substeps.copy_(sampled)
            self.issued_ctrl.copy_(q_init)
            self.ring.copy_(q_init[:, None, :].expand_as(self.ring))
        else:
            m1 = mask.bool()
            m2 = m1[:, None]
            m3 = m1[:, None, None]
            self.delay_substeps.copy_(torch.where(m1, sampled, self.delay_substeps))
            self.issued_ctrl.copy_(torch.where(m2, q_init, self.issued_ctrl))
            self.ring.copy_(torch.where(m3, q_init[:, None, :], self.ring))

    def capture_issued(self, ctrl: torch.Tensor) -> None:
        if self.issued_ctrl is not None:
            self.issued_ctrl.copy_(ctrl)

    def before_substep(self, ctrl: torch.Tensor) -> None:
        if not self.has_substep_delay:
            return
        if self._wp_ctrl is not None and wp is not None:
            wp.launch(
                _push_and_select_substep_delay,
                (self.n, self.dof),
                inputs=[
                    self._wp_issued,
                    self._wp_ring,
                    self._wp_delay_sub,
                    self._wp_ctrl,
                    self._max_substeps,
                ],
            )
            return
        assert self.ring is not None and self.issued_ctrl is not None and self.delay_substeps is not None
        for k in range(self._max_substeps, 0, -1):
            self.ring[:, k, :].copy_(self.ring[:, k - 1, :])
        self.ring[:, 0, :].copy_(self.issued_ctrl)
        idx = (
            self.delay_substeps.clamp(0, self._max_substeps)
            .long()[:, None, None]
            .expand(-1, 1, self.dof)
        )
        ctrl.copy_(self.ring.gather(1, idx).squeeze(1))

    def bind_training(self, engine: Any) -> None:
        """Attach TrainingEngine buffers for sensor noise, smoothness rewards, and settle windows."""
        self._engine = engine
        if self.cfg.obs_noise_dr is not None:
            onc = self.cfg.obs_noise_dr
            base_dq_var = (0.5**2) / 3.0
            base_gyro_var = (0.2**2) / 3.0
            self._gyro_extra_std = math.sqrt(max(0.0, onc.gyro_std**2 - base_gyro_var))
            dq_sdk = [0.0] * self.dof
            for jn, target_sd in onc.dq_std_by_joint:
                if jn not in self._name_to_idx:
                    raise ValueError(f"Unknown joint {jn!r} in obs_noise_dr.dq_std_by_joint")
                dq_sdk[self._name_to_idx[jn]] = math.sqrt(max(0.0, target_sd**2 - base_dq_var))
            p2j = engine.spec.policy_to_joint
            dq_pol = [dq_sdk[p2j[i]] for i in range(self.dof)]
            self._dq_extra_std_pol = torch.tensor(dq_pol, dtype=torch.float32, device=self.device)
            if self.device.type == "cuda" and wp is not None:
                self._wp_dq_extra_std_pol = wp.from_torch(self._dq_extra_std_pol)
                self._wp_obs = wp.from_torch(engine.obs)
                self._wp_obs_rng = wp.from_torch(engine.obs_rng)
                self._wp_done_u8 = wp.from_torch(engine.done.view(torch.uint8))

        if self.has_sea and self.sea_inv_k_sdk is not None:
            p2j = list(engine.spec.policy_to_joint)
            self._sea_inv_k_pol = self.sea_inv_k_sdk[:, p2j].contiguous()
            self._sea_order_pol = torch.tensor(p2j, dtype=torch.int32, device=self.device)
            d_obj = getattr(engine, "d", None)
            if d_obj is not None and hasattr(d_obj, "actuator_force"):
                af = d_obj.actuator_force
                self._actuator_force = af if isinstance(af, torch.Tensor) else self._to_torch(af)
            elif hasattr(engine, "actuator_force") and isinstance(engine.actuator_force, torch.Tensor):
                self._actuator_force = engine.actuator_force
            else:
                self._actuator_force = None
            if self.device.type == "cuda" and wp is not None:
                if self._wp_obs is None:
                    self._wp_obs = wp.from_torch(engine.obs)
                self._wp_sea_inv_k_pol = wp.from_torch(self._sea_inv_k_pol)
                self._wp_sea_order_pol = wp.from_torch(self._sea_order_pol)
                if self._actuator_force is None:
                    raise RuntimeError("actuator_sea_dr on CUDA requires engine.d.actuator_force")
                self._wp_actuator_force = wp.from_torch(self._actuator_force)

        if self.cfg.smoothness_reward_dr is not None:
            sc = self.cfg.smoothness_reward_dr
            self._prev_q_res = torch.zeros((self.n, self.dof), dtype=torch.float32, device=self.device)
            self._prev2_q_res = torch.zeros((self.n, self.dof), dtype=torch.float32, device=self.device)
            self._prev_tau_norm = torch.zeros((self.n, self.dof), dtype=torch.float32, device=self.device)
            q_sw = [1.0] * self.dof
            for jn, mult in sc.joint_smooth_multipliers:
                if jn not in self._name_to_idx:
                    raise ValueError(
                        f"Unknown joint {jn!r} in smoothness_reward_dr.joint_smooth_multipliers"
                    )
                q_sw[self._name_to_idx[jn]] = float(mult)
            tau_sw = [float(sc.default_tau_rate_mult)] * self.dof
            for jn, mult in sc.joint_tau_rate_multipliers:
                if jn not in self._name_to_idx:
                    raise ValueError(
                        f"Unknown joint {jn!r} in smoothness_reward_dr.joint_tau_rate_multipliers"
                    )
                tau_sw[self._name_to_idx[jn]] = float(mult)
            hy_m = [
                1.0 if jn in ("left_hip_yaw_joint", "right_hip_yaw_joint") else 0.0
                for jn in self._act_joint_names
            ]
            hy_hr_m = [
                1.0
                if jn
                in (
                    "left_hip_yaw_joint",
                    "right_hip_yaw_joint",
                    "left_hip_roll_joint",
                    "right_hip_roll_joint",
                )
                else 0.0
                for jn in self._act_joint_names
            ]
            self._q_smooth_w = torch.tensor(q_sw, dtype=torch.float32, device=self.device)
            self._tau_rate_w = torch.tensor(tau_sw, dtype=torch.float32, device=self.device)
            self._kp_nom = torch.as_tensor(
                self._m_host.actuator_gainprm[:, 0], dtype=torch.float32, device=self.device
            ).clone()
            self._kd_nom = torch.as_tensor(
                -self._m_host.actuator_biasprm[:, 2], dtype=torch.float32, device=self.device
            ).clone()
            base_lim = (
                torch.as_tensor(
                    self._m_host.actuator_forcerange[:, 1], dtype=torch.float32, device=self.device
                )
                .abs()
                .clone()
            )
            if self.cfg.actuator_forcerange_dr is not None:
                for jn, lim in self.cfg.actuator_forcerange_dr.overrides:
                    base_lim[self._name_to_idx[jn]] = float(lim)
            self._tau_lim_nom = base_lim
            self._hy_mask = torch.tensor(hy_m, dtype=torch.float32, device=self.device)
            self._hy_hr_mask = torch.tensor(hy_hr_m, dtype=torch.float32, device=self.device)
            if self.device.type == "cuda" and wp is not None:
                self._wp_old_frame = wp.from_torch(engine.old_frame)
                self._wp_q = wp.from_torch(engine.q)
                self._wp_v = wp.from_torch(engine.v)
                q_tgt_t = self.issued_ctrl if self.issued_ctrl is not None else engine.ctrl
                self._wp_smooth_tensors = [
                    wp.from_torch(q_tgt_t),
                    wp.from_torch(engine.cv),
                    wp.from_torch(engine.ids),
                    wp.from_torch(engine.contacts.peak),
                    wp.from_torch(engine.stats),
                    wp.from_torch(engine.channels),
                    wp.from_torch(self._prev_q_res),
                    wp.from_torch(self._prev2_q_res),
                    wp.from_torch(self._prev_tau_norm),
                    wp.from_torch(self._q_smooth_w),
                    wp.from_torch(self._tau_rate_w),
                    wp.from_torch(self._kp_nom),
                    wp.from_torch(self._kd_nom),
                    wp.from_torch(self._tau_lim_nom),
                    wp.from_torch(self._hy_mask),
                    wp.from_torch(self._hy_hr_mask),
                ]

        if self.has_settle_window:
            sw = self.cfg.settle_window_dr
            assert sw is not None
            n_clips = int(engine.ends.shape[0])
            if sw.clip_start + sw.clip_count > n_clips:
                raise ValueError(
                    f"settle_window_dr range [{sw.clip_start}, {sw.clip_start + sw.clip_count}) "
                    f"exceeds total clips {n_clips}"
                )
            starts = torch.cat((engine.ends.new_zeros(1), engine.ends[:-1]))
            self._settle_starts = starts[sw.clip_start : sw.clip_start + sw.clip_count].clone()
            self._settle_lens = (
                engine.ends[sw.clip_start : sw.clip_start + sw.clip_count] - self._settle_starts
            ).clamp_min(2)

    @property
    def settle_clip_start(self) -> int | None:
        if not self.has_settle_window or self.cfg.settle_window_dr is None:
            return None
        return int(self.cfg.settle_window_dr.clip_start)

    def maybe_sample_settle(
        self, clip: torch.Tensor, frame: torch.Tensor, mask: torch.Tensor | None = None
    ) -> None:
        if not self.has_settle_window or self._settle_starts is None or self._settle_lens is None:
            return
        sw = self.cfg.settle_window_dr
        assert sw is not None
        pick = torch.rand((self.n,), device=self.device) < sw.prob
        if mask is not None:
            pick = pick & mask.bool()
        k = torch.randint(0, sw.clip_count, (self.n,), device=self.device, dtype=torch.int64)
        c_new = (sw.clip_start + k).to(torch.int32)
        max_off = torch.clamp(self._settle_lens[k] - 2, min=0, max=sw.frame_max_offset)
        off = (torch.rand((self.n,), device=self.device) * (max_off.float() + 1.0)).to(torch.int32)
        f_new = self._settle_starts[k] + off
        clip.copy_(torch.where(pick, c_new, clip))
        frame.copy_(torch.where(pick, f_new, frame))

    def on_after_obs(self, initial: int, done: torch.Tensor | None = None) -> None:
        if initial != 0:
            self.reset_reward_state(None if initial == 1 else done)
        if self._engine is None:
            return
        eng = self._engine

        if self.has_sea and initial == 0 and self._sea_inv_k_pol is not None and self._sea_order_pol is not None:
            if (
                self.device.type == "cuda"
                and wp is not None
                and self._wp_sea_inv_k_pol is not None
                and self._wp_actuator_force is not None
            ):
                wp.launch(
                    _inject_sea_q_meas_kernel,
                    (self.n, self.dof),
                    inputs=[
                        self._wp_obs if self._wp_obs is not None else wp.from_torch(eng.obs),
                        self._wp_actuator_force,
                        self._wp_sea_inv_k_pol,
                        self._wp_sea_order_pol,
                        self.dof,
                    ],
                )
            else:
                if self._actuator_force is None:
                    raise RuntimeError("actuator_sea_dr requires actuator_force tensor bound to engine")
                tau_pol = self._actuator_force.index_select(1, self._sea_order_pol.long())
                base_q = 30 + 9 * self.dof
                eng.obs[:, base_q : base_q + self.dof].add_(tau_pol * self._sea_inv_k_pol)

        if not self.has_obs_noise:
            return
        assert self._dq_extra_std_pol is not None
        if self.device.type == "cuda" and self._wp_dq_extra_std_pol is not None and wp is not None:
            wp_done = (
                self._wp_done_u8
                if (done is None or done is eng.done) and self._wp_done_u8 is not None
                else wp.from_torch((done if done is not None else eng.done).view(torch.uint8))
            )
            wp.launch(
                _inject_sensor_obs_noise_kernel,
                (self.n, max(self.dof, 3)),
                inputs=[
                    self._wp_obs if self._wp_obs is not None else wp.from_torch(eng.obs),
                    self._wp_obs_rng if self._wp_obs_rng is not None else wp.from_torch(eng.obs_rng),
                    wp_done,
                    self._wp_dq_extra_std_pol,
                    float(self._gyro_extra_std),
                    self.dof,
                    int(initial),
                    int(eng.seed),
                ],
            )
            return
        active = (
            torch.ones((self.n,), dtype=torch.bool, device=self.device)
            if initial != 2
            else (done if done is not None else eng.done).bool()
        )
        if not active.any():
            return
        if self._gyro_extra_std > 0.0:
            ng = torch.randn((self.n, 3), device=self.device) * self._gyro_extra_std
            ng = ng * active[:, None].float()
            if initial == 0:
                eng.obs[:, 27:30].add_(ng)
            else:
                for h in range(10):
                    eng.obs[:, 3 * h : 3 * h + 3].add_(ng)
        if float(self._dq_extra_std_pol.max()) > 0.0:
            ndq = torch.randn((self.n, self.dof), device=self.device) * self._dq_extra_std_pol[None, :]
            ndq = ndq * active[:, None].float()
            base = 30 + 10 * self.dof
            if initial == 0:
                eng.obs[:, base + 9 * self.dof : base + 10 * self.dof].add_(ndq)
            else:
                for h in range(10):
                    eng.obs[:, base + h * self.dof : base + (h + 1) * self.dof].add_(ndq)

    def reset_reward_state(self, mask: torch.Tensor | None = None) -> None:
        if not self.has_smoothness_reward or self._prev_q_res is None:
            return
        assert self._prev2_q_res is not None and self._prev_tau_norm is not None
        if mask is None:
            self._prev_q_res.zero_()
            self._prev2_q_res.zero_()
            self._prev_tau_norm.zero_()
        else:
            m2 = mask.bool()[:, None]
            self._prev_q_res.masked_fill_(m2, 0.0)
            self._prev2_q_res.masked_fill_(m2, 0.0)
            self._prev_tau_norm.masked_fill_(m2, 0.0)

    def apply_post_reward(self, old_frame: torch.Tensor) -> None:
        if not self.has_smoothness_reward or self._engine is None:
            return
        eng = self._engine
        sc = self.cfg.smoothness_reward_dr
        assert sc is not None
        inv_ref_sq = 1.0 / (sc.ref_scale_rad * sc.ref_scale_rad)
        foot_l_role, foot_r_role = eng._foot_idxs
        body_cols = 13 * len(eng.spec.bodies)
        if self.device.type == "cuda" and self._wp_smooth_tensors is not None and wp is not None:
            wp_of = (
                self._wp_old_frame
                if old_frame is eng.old_frame and self._wp_old_frame is not None
                else wp.from_torch(old_frame)
            )
            wp.launch(
                _apply_smoothness_and_nullspace_reward_kernel,
                self.n,
                inputs=[
                    eng._wp_ref,
                    wp_of,
                    self._wp_q if self._wp_q is not None else wp.from_torch(eng.q),
                    self._wp_v if self._wp_v is not None else wp.from_torch(eng.v),
                    *self._wp_smooth_tensors,
                    body_cols,
                    self.dof,
                    int(eng.contacts.num_support),
                    int(foot_l_role),
                    int(foot_r_role),
                    float(sc.q_rate_weight),
                    float(sc.q_acc_weight),
                    float(sc.tau_rate_weight),
                    float(sc.hy_whip_weight),
                    float(sc.hy_whip_deadzone_rad),
                    float(sc.hy_hr_fine_extra_weight),
                    float(sc.stance_yaw_slip_weight),
                    float(sc.stance_force_thresh_n),
                    float(inv_ref_sq),
                ],
            )
            return
        assert (
            self._prev_q_res is not None
            and self._prev2_q_res is not None
            and self._prev_tau_norm is not None
            and self._q_smooth_w is not None
            and self._tau_rate_w is not None
            and self._kp_nom is not None
            and self._kd_nom is not None
            and self._tau_lim_nom is not None
            and self._hy_mask is not None
            and self._hy_hr_mask is not None
        )
        ref_rows = eng._gather_ref(old_frame)
        ref_q = ref_rows[:, body_cols : body_cols + self.dof]
        q_cur = eng.q[:, 7 : 7 + self.dof]
        dq_cur = eng.v[:, 6 : 6 + self.dof]
        q_tgt = self.issued_ctrl if self.issued_ctrl is not None else eng.ctrl
        step_num = eng.stats[:, 3]

        res = q_tgt - ref_q
        d1 = res - self._prev_q_res
        d2 = d1 - (self._prev_q_res - self._prev2_q_res)
        self._prev2_q_res.copy_(self._prev_q_res)
        self._prev_q_res.copy_(res)

        sw = self._q_smooth_w[None, :] * inv_ref_sq
        q_rate = (sw * d1.square()).sum(dim=1) * (step_num >= 2.0).float()
        q_acc = (sw * d2.square()).sum(dim=1) * (step_num >= 3.0).float()

        tau_n = (
            (self._kp_nom[None, :] * (q_tgt - q_cur) - self._kd_nom[None, :] * dq_cur)
            / self._tau_lim_nom[None, :].clamp_min(1.0)
        ).clamp(-1.0, 1.0)
        dtau = tau_n - self._prev_tau_norm
        self._prev_tau_norm.copy_(tau_n)
        tau_rate = (self._tau_rate_w[None, :] * dtau.square()).sum(dim=1) * (step_num >= 2.0).float()

        hy_exc = (res.abs() - sc.hy_whip_deadzone_rad).clamp_min(0.0)
        hy_whip = (self._hy_mask[None, :] * hy_exc.square()).sum(dim=1)

        dq_err = q_cur - ref_q
        dq2 = dq_err.square()
        dq_c = torch.sqrt(dq2 + 2.5e-5) - 5.0e-3
        fine_j = 0.35 * torch.exp(-dq2 / 0.0225) + 0.65 * torch.exp(-dq_c / 0.035)
        hy_hr_fine = (self._hy_hr_mask[None, :] * fine_j).sum(dim=1)

        yaw_slip = torch.zeros((self.n,), dtype=torch.float32, device=self.device)
        if sc.stance_yaw_slip_weight > 0.0:
            ns = int(eng.contacts.num_support)
            for fk, role in enumerate((foot_l_role, foot_r_role)):
                fb = int(eng.ids[role].item())
                stance = (eng.contacts.peak[:, ns + fk] > sc.stance_force_thresh_n).float()
                wz2 = eng.cv[:, fb, 2].square().clamp_max(25.0)
                yaw_slip = yaw_slip + stance * wz2

        r_reg_delta = (
            -(sc.q_rate_weight * q_rate).clamp_max(15.0)
            - (sc.q_acc_weight * q_acc).clamp_max(15.0)
            - (sc.tau_rate_weight * tau_rate).clamp_max(15.0)
            - (sc.hy_whip_weight * hy_whip).clamp_max(10.0)
        )
        if sc.hy_hr_fine_extra_weight > 0.0:
            eng.channels[:, 1].add_(
                0.02 * (sc.hy_hr_fine_extra_weight * (1.3 / float(self.dof))) * hy_hr_fine
            )
        if sc.stance_yaw_slip_weight > 0.0:
            eng.channels[:, 2].sub_(0.02 * (sc.stance_yaw_slip_weight * yaw_slip).clamp_max(10.0))
        eng.channels[:, 3].add_(0.02 * r_reg_delta)


def build_static_settle_clips(
    m_host: Any, spec: Any, *, num_frames: int = 200
) -> tuple[Any, list[int]]:
    """Build 8 exact 14-body MuJoCo FK static upright standing clips (zero velocity)."""
    import mujoco as mj
    import numpy as np

    q_settle = np.asarray(
        [
            -0.10, 0.0, 0.0, 0.30, -0.20, 0.0,
            -0.10, 0.0, 0.0, 0.30, -0.20, 0.0,
            0.0, 0.0, 0.0,
            0.0, 0.25, 0.0, 0.97, 0.15, 0.0, 0.0,
            0.0, -0.25, 0.0, 0.97, -0.15, 0.0, 0.0,
        ],
        dtype=np.float64,
    )
    try:
        q_default = np.asarray(m_host.key("stand").qpos[7 : 7 + spec.dof], dtype=np.float64)
    except KeyError:
        q_default = np.asarray(
            [
                -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
                -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
                0.0, 0.0, 0.0,
                0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
                0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
            ],
            dtype=np.float64,
        )[: spec.dof]
    variants: list[tuple[np.ndarray, float]] = [
        (q_settle, 0.0),
        (q_settle, 0.7),
        (q_settle, -1.2),
        (q_settle, 2.3),
        (q_default, 0.0),
        (q_default, 1.5),
        (q_settle + np.array([-0.05, 0, 0, 0.10, -0.05, 0] * 2 + [0.0] * 17), 0.0),
        (q_settle + np.array([0.04, 0, 0, -0.08, 0.04, 0] * 2 + [0.0] * 17), -0.8),
    ]
    body_ids = [int(m_host.body(b).id) for b in spec.bodies]
    body_cols = 13 * len(spec.bodies)
    d = mj.MjData(m_host)
    clips: list[np.ndarray] = []
    lengths: list[int] = []
    for q_j, yaw_rad in variants:
        mj.mj_resetData(m_host, d)
        d.qpos[0:3] = [0.0, 0.0, 0.793]
        d.qpos[3:7] = [math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)]
        d.qpos[7 : 7 + spec.dof] = q_j[: spec.dof]
        d.qvel[:] = 0.0
        mj.mj_forward(m_host, d)
        foot_z = min(float(d.xpos[m_host.body(fb).id, 2]) for fb in spec.contact_foot_bodies)
        d.qpos[2] += 0.040 - foot_z
        mj.mj_forward(m_host, d)
        row = np.zeros((spec.ref_width,), dtype=np.float32)
        for bi, bid in enumerate(body_ids):
            off = 13 * bi
            row[off : off + 3] = d.xpos[bid].astype(np.float32)
            row[off + 3 : off + 7] = d.xquat[bid].astype(np.float32)
        row[body_cols : body_cols + spec.dof] = q_j[: spec.dof].astype(np.float32)
        clips.append(np.repeat(row[None, :], num_frames, axis=0))
        lengths.append(num_frames)
    return np.concatenate(clips, axis=0), lengths
