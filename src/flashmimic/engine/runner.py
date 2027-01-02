"""Public config loader, overlay merger, asset/world factories, and training runner for FlashMimic.

Provides:
- Concrete default factories for native ``TrainingEngine`` and ``FlashMimicDirectEnv``
  (retaining Direct lifecycle & passing ``(env.world, env.as_step_graph_proxy())``), plus
  immediate fail-closed error if ``world`` is provided without ``graph``.
- Clean separation of overlay YAML vs runnable resolved config, base-overlay merger
  (including CSH ``body_support`` & mirror metadata derivation), and full pre-construction
  completeness check so real ``make_learner(...)`` & ``TrainingEngine`` never hit ``KeyError``.
- Strict ``isinstance(v, bool)`` checks, separation of schema vs runnable authorization,
  two-way sampler consistency, core-index JSON semantic validation (non-empty/unique/subset/length).
- Reachability guard ``learning_starts <= replay_buffer_n``, independent collection-call
  counter + zero-progress abort, fail-closed on unsupported inner UTD / overlap combinations.
- Real 5-node FP64 SWA (with conditional UnitLinear reprojection) & EMA checkpoint export,
  3-phase prefill (zero-grad) / graph-warmup / timed-train split, single-source schedule/learner/PER
  sync, physical terrain & delay wiring verification, per-lane ``world.done`` collapse check,
  strict override namespace restriction, unified RNG seeding, and non-swallowed CUDA sync errors.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Literal
import warnings

import numpy as np

from flashmimic.config import (
    _set_dotted,
    apply_overlay_sections,
    load_yaml_or_json as _load_structured,
    validate_config_structure,
)
from flashmimic.config_schema import (
    ALLOWED_TOP_LEVEL_KEYS,
    CANONICAL_ACTOR_BUILDERS,
    CANONICAL_MIRROR_BUILDER,
    VALID_TRITON_N_STEPS,
    check_explicit_motion_param_conflicts,
    validate_dotted_targets,
    validate_gpu_ref_cache_frames,
)
from flashmimic.robots import RobotSpec, from_cfg

from .schedule import (
    ClockSnapshot,
    CurriculumScheduler,
    CurriculumState,
    ProgressClock,
    TrainingScheduleConfig,
    terrain_ramp_to_knots,
)

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")

_OVERRIDE_PREFIX = {
    "action_overrides": "env.actions.",
    "env_overrides": "env.",
    "reward_overrides": "reward.",
}

_VALID_CHECKPOINT_SELECTIONS = frozenset({"ema", "swa"})
_FINE_REWARD_MODES = frozenset({"off", "dual", "dual_ee"})
_MOTION_TABLE_STORAGES = frozenset({"cuda", "cpu_pinned"})
_ALLOWED_SAMPLERS = frozenset({
    "Sampling",
    "PrototypeCriticalSampling",
    "SourceBalancedCriticalSampling",
    "FlatTerrainMixedSampling",
})


def _req_strict_bool(name: str, val: Any) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a strict bool, got {val!r} ({type(val).__name__})")
    return val


def _req_pos_int(name: str, val: Any) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {val!r}")
    return int(val)


def _req_nonneg_int(name: str, val: Any) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"{name} must be an integer >= 0, got {val!r}")
    return int(val)


def _check_unknown(section: str, mapping: Mapping[str, Any], allowed: frozenset[str]) -> None:
    unknown = sorted(set(mapping.keys()) - allowed)
    if unknown:
        warnings.warn(
            f"Unknown configuration field(s) in {section}: {unknown}",
            UserWarning,
            stacklevel=2,
        )


def validate_core_index_file(
    path: Path | str,
    *,
    expected_sha256: str | None = None,
    expected_num_clips: int | None = None,
    expected_clip_ids: Sequence[int] | None = None,
    expected_clip_names: Sequence[str] | None = None,
    expected_manifest_sha256: str | None = None,
    require_order_binding: bool = False,
) -> dict[str, Any]:
    """Verify core index existence, optional SHA-256, eligible/core semantics, and optional order proofs."""
    del require_order_binding  # Minimal {"eligible": [...], "core": [...]} JSON is accepted cleanly.
    idx_path = Path(path).expanduser().resolve()
    if not idx_path.is_file():
        raise FileNotFoundError(f"source_core_index not found: {idx_path}")
    raw = idx_path.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None:
        exp = expected_sha256.strip().lower()
        if not _SHA256_RE.match(exp):
            raise ValueError(f"Invalid source_core_sha256 format: {expected_sha256!r}")
        if actual_sha != exp:
            raise ValueError(f"source_core_index SHA256 mismatch for {idx_path}: expected {exp}, got {actual_sha}")
    doc = json.loads(raw.decode("utf-8"))
    if not isinstance(doc, Mapping):
        raise ValueError(f"source_core_index must be a JSON object: {idx_path}")
    eligible = doc.get("eligible")
    core = doc.get("core")
    if not isinstance(eligible, list) or len(eligible) == 0 or any(isinstance(x, bool) or not isinstance(x, int) for x in eligible):
        raise ValueError(f"source_core_index 'eligible' must be a non-empty list of ints: {idx_path}")
    if not isinstance(core, list) or len(core) == 0 or any(isinstance(x, bool) or not isinstance(x, int) for x in core):
        raise ValueError(f"source_core_index 'core' must be a non-empty list of ints: {idx_path}")
    elig_set = set(eligible)
    core_set = set(core)
    if len(elig_set) != len(eligible):
        raise ValueError(f"source_core_index 'eligible' contains duplicate clip IDs: {idx_path}")
    if len(core_set) != len(core):
        raise ValueError(f"source_core_index 'core' contains duplicate clip IDs: {idx_path}")
    if not core_set.issubset(elig_set):
        raise ValueError(f"source_core_index 'core' contains clip IDs outside 'eligible': {idx_path}")
    if expected_num_clips is not None and len(eligible) != int(expected_num_clips):
        raise ValueError(
            f"source_core_index eligible count ({len(eligible)}) != corpus clip count ({expected_num_clips})"
        )

    doc_clip_names = doc.get("clip_ids")
    if doc_clip_names is not None:
        if (
            not isinstance(doc_clip_names, list)
            or any(not isinstance(x, str) or not x for x in doc_clip_names)
            or len(doc_clip_names) != len(eligible)
            or len(set(doc_clip_names)) != len(doc_clip_names)
        ):
            raise ValueError(
                f"source_core_index 'clip_ids' must be a list of {len(eligible)} unique non-empty strings: {idx_path}"
            )

    raw_manifest_sha256 = doc.get("manifest_sha256")
    raw_manifest_legacy = doc.get("manifest")
    if raw_manifest_sha256 is not None and (not isinstance(raw_manifest_sha256, str) or not _SHA256_RE.match(raw_manifest_sha256.strip().lower())):
        raise ValueError(f"source_core_index 'manifest_sha256' has invalid SHA-256 format: {idx_path}")
    if raw_manifest_legacy is not None and (not isinstance(raw_manifest_legacy, str) or not _SHA256_RE.match(raw_manifest_legacy.strip().lower())):
        raise ValueError(f"source_core_index 'manifest' has invalid SHA-256 format: {idx_path}")
    if raw_manifest_sha256 is not None and raw_manifest_legacy is not None:
        if raw_manifest_sha256.strip().lower() != raw_manifest_legacy.strip().lower():
            raise ValueError(
                f"source_core_index conflicting 'manifest_sha256' ({raw_manifest_sha256.strip().lower()}) "
                f"vs 'manifest' ({raw_manifest_legacy.strip().lower()}): {idx_path}"
            )
    doc_manifest_sha = raw_manifest_sha256 if raw_manifest_sha256 is not None else raw_manifest_legacy

    # Verify optional order proofs whenever present in core_index.json / corpus.
    if expected_clip_ids is not None:
        exp_ids = [int(x) for x in expected_clip_ids]
        if eligible != exp_ids:
            raise ValueError(
                f"source_core_index 'eligible' clip-ID order does not match training corpus manifest order "
                f"(length {len(eligible)} vs {len(exp_ids)}): {idx_path}"
            )
    if expected_clip_names is not None and doc_clip_names is not None:
        exp_names = [str(x) for x in expected_clip_names]
        if doc_clip_names != exp_names:
            raise ValueError(
                f"source_core_index 'clip_ids' string order does not match training corpus manifest order "
                f"(length {len(doc_clip_names)} vs {len(exp_names)}): {idx_path}"
            )
    if expected_manifest_sha256 is not None and doc_manifest_sha is not None:
        exp_msha = expected_manifest_sha256.strip().lower()
        if not _SHA256_RE.match(exp_msha):
            raise ValueError(f"Invalid expected_manifest_sha256 format: {expected_manifest_sha256!r}")
        if doc_manifest_sha.strip().lower() != exp_msha:
            raise ValueError(
                f"source_core_index 'manifest_sha256'/'manifest' ({doc_manifest_sha.strip().lower()}) "
                f"does not match training manifest SHA-256 ({exp_msha}): {idx_path}"
            )

    raw_bl_sha = doc.get("blacklist_sha256")
    doc_bl_sha: str | None = None
    if raw_bl_sha is not None:
        if not isinstance(raw_bl_sha, str) or not _SHA256_RE.match(raw_bl_sha.strip().lower()):
            raise ValueError(f"source_core_index 'blacklist_sha256' has invalid SHA-256 format: {idx_path}")
        doc_bl_sha = raw_bl_sha.strip().lower()

    pos = {int(src_id): idx for idx, src_id in enumerate(eligible)}
    core_positions = [pos[int(c)] for c in core]
    out_meta: dict[str, Any] = {
        "path": str(idx_path),
        "sha256": actual_sha,
        "eligible_count": len(eligible),
        "core_count": len(core),
        "core_positions": core_positions,
    }
    if doc_bl_sha is not None:
        out_meta["blacklist_sha256"] = doc_bl_sha
    return out_meta


def merge_overlay(
    base_raw: Mapping[str, Any],
    overlay_raw: Mapping[str, Any],
) -> dict[str, Any]:
    """Merge a recipe overlay YAML onto a full base config (single shared implementation)."""
    base = deepcopy(dict(base_raw["config"] if isinstance(base_raw.get("config"), Mapping) else base_raw))
    overlay = deepcopy(dict(overlay_raw["config"] if isinstance(overlay_raw.get("config"), Mapping) else overlay_raw))
    _check_unknown("overlay top-level", overlay, ALLOWED_TOP_LEVEL_KEYS)
    check_explicit_motion_param_conflicts(overlay_raw)
    validate_dotted_targets(overlay_raw)
    merged = apply_overlay_sections(base, overlay, validate=False, sync_save_interval=False)
    for k in ("flashmimic", "schedule"):
        if k in overlay_raw and k not in merged:
            merged[k] = deepcopy(overlay_raw[k])
    return merged


def _is_pos_finite_num(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v)) and float(v) > 0.0


def check_runnable_completeness(cfg: Mapping[str, Any], spec: RobotSpec) -> list[str]:
    """Return every missing/invalid field required by real ``make_learner`` and ``TrainingEngine``."""
    missing: list[str] = []
    training = cfg.get("training")
    if not isinstance(training, Mapping) or not isinstance(training.get("use_amp"), bool):
        missing.append("training.use_amp (strict bool)")
    if not isinstance(training, Mapping) or not isinstance(training.get("log_dir"), str) or not training["log_dir"].strip():
        missing.append("training.log_dir (explicit non-empty output directory required)")

    algo = cfg.get("algo") if isinstance(cfg.get("algo"), Mapping) else {}
    for k in ("num_envs", "batch_size", "replay_buffer_n", "learning_starts", "gamma", "tau", "actor_lr", "critic_lr", "critic_hidden_dim", "num_atoms", "obs_normalization"):
        if k not in algo or algo[k] is None:
            missing.append(f"algo.{k}")

    ap = algo.get("algo_params") if isinstance(algo.get("algo_params"), Mapping) else {}
    for k in (
        "n_step", "reward_denominator_fixed", "gamma_ramp", "temp_target_entropy_anneal",
        "c51_per", "vector_c51", "actor_config",
    ):
        if k not in ap or ap[k] is None:
            missing.append(f"algo.algo_params.{k}")

    # Deep checks matching real make_learner / SonicFlashSACLearner / InProcessDeviceReplayBuffer requirements.
    n_step_val = ap.get("n_step")
    if n_step_val is not None:
        if isinstance(n_step_val, bool) or not isinstance(n_step_val, int) or n_step_val not in VALID_TRITON_N_STEPS:
            missing.append(
                f"algo.algo_params.n_step (Triton replay requires n_step in {sorted(VALID_TRITON_N_STEPS)}, got {n_step_val!r})"
            )

    vc51_cfg = ap.get("vector_c51")
    if isinstance(vc51_cfg, Mapping):
        vc51_enabled = vc51_cfg.get("enabled")
        if vc51_enabled is not None and not isinstance(vc51_enabled, bool):
            missing.append("algo.algo_params.vector_c51.enabled (must be strict bool)")
        elif vc51_enabled is False and isinstance(n_step_val, int) and not isinstance(n_step_val, bool) and n_step_val > 1:
            missing.append(
                "algo.algo_params.vector_c51.enabled (n_step > 1 critic updates require vector_c51.enabled: true)"
            )
    elif vc51_cfg is not None:
        missing.append("algo.algo_params.vector_c51 (must be mapping)")

    gr = ap.get("gamma_ramp")
    if isinstance(gr, Mapping):
        fg = gr.get("final_gamma")
        if isinstance(fg, bool) or not isinstance(fg, (int, float)) or not (0.0 < float(fg) < 1.0):
            missing.append("algo.algo_params.gamma_ramp.final_gamma (finite in (0, 1))")
    elif gr is not None:
        missing.append("algo.algo_params.gamma_ramp (must be mapping)")

    ac = ap.get("actor_config")
    if isinstance(ac, Mapping):
        builder = ac.get("builder")
        if not isinstance(builder, str) or builder.strip() not in CANONICAL_ACTOR_BUILDERS:
            missing.append(
                f"algo.algo_params.actor_config.builder (must be one of {sorted(CANONICAL_ACTOR_BUILDERS)}, got {builder!r})"
            )
        ac_kw = ac.get("kwargs")
        if not isinstance(ac_kw, Mapping):
            missing.append("algo.algo_params.actor_config.kwargs (must be mapping)")
        elif isinstance(builder, str) and builder.strip() in CANONICAL_ACTOR_BUILDERS:
            gd = ac_kw.get("goal_dim")
            if isinstance(gd, bool) or not isinstance(gd, int) or gd != spec.goal_dim:
                missing.append(f"algo.algo_params.actor_config.kwargs.goal_dim (expected {spec.goal_dim})")
    elif ac is not None:
        missing.append("algo.algo_params.actor_config (must be mapping)")

    rbt = ap.get("replay_batch_transform")
    if not isinstance(rbt, Mapping) or not isinstance(rbt.get("builder"), str) or rbt["builder"].strip() != CANONICAL_MIRROR_BUILDER:
        missing.append(
            f"algo.algo_params.replay_batch_transform.builder (must be {CANONICAL_MIRROR_BUILDER!r})"
        )
    else:
        rkw_all = rbt.get("kwargs")
        if not isinstance(rkw_all, Mapping):
            missing.append("algo.algo_params.replay_batch_transform.kwargs (must be mapping)")
        else:
            for rk in ("probability", "actor_terms", "critic_terms", "joint_names", "body_names", "future_frames"):
                rv = rkw_all.get(rk)
                if rv is None or (isinstance(rv, (list, tuple)) and len(rv) == 0):
                    missing.append(f"algo.algo_params.replay_batch_transform.kwargs.{rk}")

    env = cfg.get("env") if isinstance(cfg.get("env"), Mapping) else {}
    if env.get("mjwarp_njmax") is None:
        missing.append("env.mjwarp_njmax")
    act = env.get("actions", {}).get("joint_pos") if isinstance(env.get("actions"), Mapping) else None
    if not isinstance(act, Mapping):
        missing.append("env.actions.joint_pos")
    else:
        for k in (
            "actuator_names", "scale", "normalized_action_mode", "normalized_action_gain",
            "normalized_action_gain_max", "action_clip_value", "reference_velocity_feedforward",
        ):
            if k not in act or act[k] is None:
                missing.append(f"env.actions.joint_pos.{k}")
        if isinstance(act.get("actuator_names"), list) and tuple(act["actuator_names"]) != spec.joints:
            missing.append(f"env.actions.joint_pos.actuator_names (must match RobotSpec {spec.name!r})")
        scale_v = act.get("scale")
        if scale_v is not None:
            if _is_pos_finite_num(scale_v):
                pass
            elif isinstance(scale_v, list):
                if len(scale_v) != spec.dof or not all(_is_pos_finite_num(x) for x in scale_v):
                    missing.append(f"env.actions.joint_pos.scale (list must have {spec.dof} positive finite values)")
            elif isinstance(scale_v, Mapping):
                if not scale_v or not all(_is_pos_finite_num(v) for v in scale_v.values()):
                    missing.append("env.actions.joint_pos.scale (dict values must be positive finite numbers)")
            else:
                missing.append("env.actions.joint_pos.scale (must be positive number, list, or dict)")
    bs = (
        env.get("observations", {}).get("critic", {}).get("terms", {}).get("body_support", {}).get("params", {})
        if isinstance(env.get("observations"), Mapping)
        else {}
    )
    if not isinstance(bs, Mapping) or not isinstance(bs.get("body_names"), list) or len(bs["body_names"]) == 0:
        missing.append("env.observations.critic.terms.body_support.params.body_names")

    # Deep terrain Actor / Critic / ReplayMirrorTransform layout validation.
    fm = cfg.get("flashmimic") if isinstance(cfg.get("flashmimic"), Mapping) else {}
    terr_on = fm.get("terrain_enabled") is True
    actor_blind = bool(fm.get("actor_blind_terrain", env.get("actor_blind_terrain", False)))
    raw_slots = fm.get("terrain_box_slots", 12)
    slots = int(raw_slots) if (not isinstance(raw_slots, bool) and isinstance(raw_slots, int) and raw_slots > 0) else 12
    if terr_on:
        if isinstance(ac, Mapping) and isinstance(ac.get("kwargs"), Mapping):
            ac_kw = ac["kwargs"]
            hsd = ac_kw.get("height_scan_dim", 0)
            if not actor_blind:
                if isinstance(hsd, bool) or not isinstance(hsd, int) or hsd != 121:
                    missing.append(f"algo.algo_params.actor_config.kwargs.height_scan_dim (must be 121 for non-blind terrain, got {hsd!r})")
                hhd = ac_kw.get("height_hidden_dim")
                if hhd is not None and (isinstance(hhd, bool) or not isinstance(hhd, int) or hhd <= 0):
                    missing.append("algo.algo_params.actor_config.kwargs.height_hidden_dim (must be int > 0)")
                hgi = ac_kw.get("height_gate_init")
                if hgi is not None and (isinstance(hgi, bool) or not isinstance(hgi, (int, float)) or not math.isfinite(float(hgi))):
                    missing.append("algo.algo_params.actor_config.kwargs.height_gate_init (must be finite float)")
            elif isinstance(hsd, bool) or not isinstance(hsd, int) or hsd != 0:
                missing.append(f"algo.algo_params.actor_config.kwargs.height_scan_dim (must be 0 for actor_blind_terrain=True, got {hsd!r})")

        obs_blk = env.get("observations") if isinstance(env.get("observations"), Mapping) else {}
        c_terms_obs = obs_blk.get("critic", {}).get("terms", {}) if isinstance(obs_blk.get("critic"), Mapping) else {}
        if not isinstance(c_terms_obs, Mapping) or "terrain_height_scan" not in c_terms_obs or "terrain_boxes" not in c_terms_obs:
            missing.append("env.observations.critic.terms.{terrain_height_scan,terrain_boxes} (required for terrain_enabled=True)")
        elif isinstance(c_terms_obs.get("terrain_boxes"), Mapping):
            tb_p = c_terms_obs["terrain_boxes"].get("params", {})
            tb_slots = tb_p.get("num_slots") if isinstance(tb_p, Mapping) else None
            if tb_slots is not None and (isinstance(tb_slots, bool) or int(tb_slots) != slots):
                missing.append(f"env.observations.critic.terms.terrain_boxes.params.num_slots (expected {slots}, got {tb_slots!r})")
        a_terms_obs = obs_blk.get("actor", {}).get("terms") if isinstance(obs_blk.get("actor"), Mapping) else None
        if not actor_blind and (not isinstance(a_terms_obs, Mapping) or "terrain_height_scan" not in a_terms_obs):
            missing.append("env.observations.actor.terms.terrain_height_scan (required for non-blind terrain)")
        elif actor_blind and isinstance(a_terms_obs, Mapping) and "terrain_height_scan" in a_terms_obs:
            missing.append("env.observations.actor.terms.terrain_height_scan (forbidden for actor_blind_terrain=True)")

    if isinstance(rbt, Mapping) and isinstance(rbt.get("kwargs"), Mapping):
        rkw = rbt["kwargs"]
        def _short_terms(seq: Any, label: str = "terms") -> list[tuple[str, int]]:
            if not isinstance(seq, (list, tuple)):
                return []
            out_terms: list[tuple[str, int]] = []
            for item in seq:
                if (
                    isinstance(item, (list, tuple))
                    and len(item) == 2
                    and isinstance(item[0], str)
                    and not isinstance(item[1], bool)
                    and isinstance(item[1], int)
                ):
                    if "." in item[0] or ":" in item[0]:
                        missing.append(
                            f"algo.algo_params.replay_batch_transform.kwargs.{label} "
                            f"(canonical short term ID required, got {item[0]!r})"
                        )
                        continue
                    out_terms.append((item[0], int(item[1])))
            return out_terms

        raw_hgrid = rkw.get("height_scan_grid", (11, 11))
        hgrid_valid = (
            isinstance(raw_hgrid, (list, tuple)) and len(raw_hgrid) == 2
            and all(not isinstance(v, bool) and isinstance(v, int) and v > 0 for v in raw_hgrid)
        )
        hgrid: tuple[int, int] = (int(raw_hgrid[0]), int(raw_hgrid[1])) if hgrid_valid else (11, 11)
        at_all = _short_terms(rkw.get("actor_terms"), "actor_terms")
        ct_all = _short_terms(rkw.get("critic_terms"), "critic_terms")
        if terr_on:
            if not hgrid_valid or hgrid != (11, 11):
                missing.append(f"algo.algo_params.replay_batch_transform.kwargs.height_scan_grid (must be [11, 11] for 121-D terrain scan, got {raw_hgrid!r})")
            if len(ct_all) < 2 or ct_all[-2:] != [("terrain_height_scan", 1), ("terrain_boxes", 1)]:
                missing.append("algo.algo_params.replay_batch_transform.kwargs.critic_terms (must end with [('terrain_height_scan', 1), ('terrain_boxes', 1)])")
            if not actor_blind:
                if not at_all or at_all[-1] != ("terrain_height_scan", 1):
                    missing.append("algo.algo_params.replay_batch_transform.kwargs.actor_terms (must end with ('terrain_height_scan', 1))")
            elif any(n == "terrain_height_scan" for n, _ in at_all):
                missing.append("algo.algo_params.replay_batch_transform.kwargs.actor_terms (terrain_height_scan forbidden when actor_blind_terrain=True)")

        if (
            isinstance(rkw.get("actor_terms"), (list, tuple))
            and isinstance(rkw.get("critic_terms"), (list, tuple))
            and isinstance(rkw.get("joint_names"), (list, tuple))
            and isinstance(rkw.get("body_names"), (list, tuple))
            and isinstance(bs, Mapping)
            and isinstance(bs.get("body_names"), list)
            and bs["body_names"]
        ):
            uses_body_support = any(n == "robot_body_support" for n, _ in ct_all)
            if uses_body_support and "ReplayMirrorTransform" in str(rbt.get("builder", "")):
                sup_names = rkw.get("support_body_names")
                if not isinstance(sup_names, (list, tuple)) or len(sup_names) == 0:
                    missing.append(
                        "algo.algo_params.replay_batch_transform.kwargs.support_body_names "
                        "(explicit non-empty list required; ReplayMirrorTransform defaults to body_names)"
                    )
                elif list(sup_names) != list(bs["body_names"]):
                    missing.append(
                        "algo.algo_params.replay_batch_transform.kwargs.support_body_names "
                        "(must match env.observations.critic.terms.body_support.params.body_names)"
                    )
                sup_log = rkw.get("support_include_log_force")
                if not isinstance(sup_log, bool):
                    missing.append(
                        "algo.algo_params.replay_batch_transform.kwargs.support_include_log_force "
                        "(explicit strict bool required; ReplayMirrorTransform defaults to False)"
                    )
                elif isinstance(bs.get("include_log_force"), bool) and sup_log != bs["include_log_force"]:
                    missing.append(
                        "algo.algo_params.replay_batch_transform.kwargs.support_include_log_force "
                        f"({sup_log!r} != env body_support.include_log_force {bs['include_log_force']!r})"
                    )

            extra_c_dim = (
                1 if env.get("critic_time_left_scale", fm.get("critic_time_left_scale")) is not None else 0
            )
            exp_a = spec.actor_dim + (121 if (terr_on and not actor_blind) else 0)
            exp_c = spec.critic_dim(len(bs["body_names"])) + ((121 + 13 * slots) if terr_on else 0) + extra_c_dim
            try:
                from flashmimic.algorithms.mirror import ReplayMirrorTransform

                # Validate the EXACT kwargs consumed by build_replay_batch_transform at runtime
                # (never inject defaults that runtime ReplayMirrorTransform would not receive).
                ctor_kw = dict(rkw)
                ctor_kw["fused_cuda"] = False
                ctor_kw.setdefault("probability", 0.5)
                ctor_kw.setdefault("future_frames", 10)
                ctor_kw.setdefault("seed", 147009)
                ctor_kw["height_scan_grid"] = hgrid
                ctor_kw["spec"] = spec
                tx = ReplayMirrorTransform(**ctor_kw)
                if len(tx._maps["actor"][0]) != exp_a:
                    missing.append(f"replay_batch_transform actor mirror width ({len(tx._maps['actor'][0])} != expected {exp_a})")
                if len(tx._maps["critic"][0]) != exp_c:
                    missing.append(f"replay_batch_transform critic mirror width ({len(tx._maps['critic'][0])} != expected {exp_c})")
            except ImportError:
                # Fallback exact width calculation matching ReplayMirrorTransform.__init__ defaults
                # (supermimic_goal fixes GOAL_FRAMES=10; only sonic_future_command uses future_frames;
                # support_include_log_force defaults to False; support_body_names defaults to body_names).
                eff_sup_log = bool(rkw["support_include_log_force"]) if isinstance(rkw.get("support_include_log_force"), bool) else False
                eff_sup_bodies = rkw["support_body_names"] if isinstance(rkw.get("support_body_names"), (list, tuple)) and rkw["support_body_names"] else rkw["body_names"]
                _wmap = {
                    "sonic_base_ang_vel": 3, "sonic_base_lin_vel": 3, "sonic_projected_gravity": 3,
                    "motion_anchor_pos_b": 3, "motion_anchor_ori_b": 6, "supermimic_root_relative_rotation": 6,
                    "motion_anchor_displacement_error": 2, "sonic_joint_pos_rel": spec.dof,
                    "sonic_joint_vel_rel": spec.dof, "sonic_last_action": spec.dof,
                    "supermimic_reference_joint_pos": spec.dof, "supermimic_goal": 10 * (15 + 2 * spec.dof),
                    "sonic_future_command": int(rkw.get("future_frames", 10)) * 2 * spec.dof,
                    "robot_body_pos_b": 3 * len(rkw["body_names"]), "robot_body_ori_b": 6 * len(rkw["body_names"]),
                    "robot_body_support": (3 if eff_sup_log else 2) * len(eff_sup_bodies),
                    "reward_group_sum": 1, "supermimic_root_height": 1, "critic_time_left": 1,
                    "terrain_height_scan": hgrid[0] * hgrid[1], "terrain_boxes": 12 * 13,
                }
                for lbl, seq_t, exp_w in (("actor", _short_terms(rkw["actor_terms"]), exp_a), ("critic", _short_terms(rkw["critic_terms"]), exp_c)):
                    if seq_t and all(n in _wmap for n, _ in seq_t):
                        got_w = sum(_wmap[n] * h for n, h in seq_t)
                        if got_w != exp_w:
                            missing.append(f"replay_batch_transform {lbl} mirror width ({got_w} != expected {exp_w})")
            except (TypeError, ValueError) as exc:
                missing.append(f"replay_batch_transform invalid kwargs: {exc}")
    return missing


def _sync_schedule_into_doc(doc: dict[str, Any], sched: Mapping[str, Any]) -> None:
    """Keep single source of truth: reject conflicting overrides, propagate unambiguous schedule keys."""
    fm = doc["flashmimic"]
    algo = doc["algo"]
    ap = algo["algo_params"]
    env = doc.setdefault("env", {})

    def _sync_val(sched_key: str, target_map: dict[str, Any], target_key: str, label: str) -> None:
        if sched_key not in sched or sched[sched_key] is None:
            return
        sv = sched[sched_key]
        if target_key in target_map and target_map[target_key] is not None and target_map[target_key] != sv:
            raise ValueError(
                f"Conflicting schedule.{sched_key}={sv!r} vs {label}={target_map[target_key]!r}; "
                "update a single source of truth."
            )
        target_map[target_key] = deepcopy(sv)

    per = ap.get("c51_per")
    if isinstance(per, dict):
        _sync_val("per_alpha_end", per, "alpha", "algo.algo_params.c51_per.alpha")
        _sync_val("per_alpha_start", per, "alpha_start", "algo.algo_params.c51_per.alpha_start")
        _sync_val("per_alpha_anneal_steps", per, "alpha_anneal_steps", "algo.algo_params.c51_per.alpha_anneal_steps")
        _sync_val("per_beta_start", per, "beta_start", "algo.algo_params.c51_per.beta_start")
        _sync_val("per_beta_end", per, "beta_end", "algo.algo_params.c51_per.beta_end")
        _sync_val("per_beta_anneal_steps", per, "beta_anneal_steps", "algo.algo_params.c51_per.beta_anneal_steps")

    ent = ap.get("temp_target_entropy_anneal")
    if isinstance(ent, dict):
        _sync_val("entropy_anneal_start_step", ent, "start", "algo.algo_params.temp_target_entropy_anneal.start")
        _sync_val("entropy_anneal_end_step", ent, "end", "algo.algo_params.temp_target_entropy_anneal.end")

    _sync_val("control_delay_prob_end", fm, "control_delay_prob", "flashmimic.control_delay_prob")
    _sync_val("control_delay_prob_start", fm, "control_delay_prob_start", "flashmimic.control_delay_prob_start")
    _sync_val("control_delay_ramp", fm, "control_delay_ramp", "flashmimic.control_delay_ramp")
    _sync_val("control_delay_prob_end", env, "control_delay_prob", "env.control_delay_prob")
    _sync_val("control_delay_prob_start", env, "control_delay_prob_start", "env.control_delay_prob_start")
    _sync_val("control_delay_ramp", env, "control_delay_ramp", "env.control_delay_ramp")
    _sync_val("terrain_prob_knots", fm, "terrain_prob_knots", "flashmimic.terrain_prob_knots")
    _sync_val("actor_update_every", ap, "actor_update_every", "algo.algo_params.actor_update_every")
    _sync_val("sampler_schedule_mode", fm, "source_schedule_mode", "flashmimic.source_schedule_mode")
    mp = env.get("commands", {}).get("motion", {}).get("params") if isinstance(env.get("commands"), Mapping) else None
    if isinstance(mp, dict):
        _sync_val("sampler_schedule_mode", mp, "source_schedule_mode", "env.commands.motion.params.source_schedule_mode")


@dataclass(frozen=True)
class ResolvedConfig:
    """Validated FlashMimic configuration distinguishing schema-only vs runnable states."""

    raw_config: dict[str, Any]
    robot_spec: RobotSpec
    schedule_config: TrainingScheduleConfig
    config_kind: Literal["resolved", "overlay"]
    runnable_missing_fields: tuple[str, ...]
    seed: int
    seed_source: str
    mirror_seed: int | None
    num_envs: int
    batch_size: int
    replay_buffer_n: int | None
    learning_starts: int | None
    updates_per_env_step: int
    learner_updates_per_step: int
    env_steps_per_update: int
    fast_env: bool
    direct_mirror: bool
    fused_add_step: bool
    fast_pipeline: bool
    overlap: bool
    motion_table_storage: Literal["cuda", "cpu_pinned"]
    gpu_ref_cache_frames: int
    terrain_enabled: bool
    terrain_box_slots: int
    actor_blind_terrain: bool
    actor_dim: int
    critic_dim: int | None
    requested_sampler: str
    effective_sampler: str
    effective_sampling_distribution: str
    sampler_fallback: bool
    fallback_reason: str | None
    core_index_status: Literal[
        "not_required", "verified", "unverified_path", "auto_fallback", "explicit_uniform_fallback", "missing_unverified"
    ]
    require_core_sha256: bool
    source_core_index: str | None
    source_core_sha256: str | None
    core_index_meta: dict[str, Any] | None
    checkpoint_selection: Literal["ema", "swa"] | None
    output_dir: str | None
    warnings: tuple[str, ...]

    @property
    def updates_per_step(self) -> int:
        return self.updates_per_env_step

    @property
    def is_runnable(self) -> bool:
        return len(self.runnable_missing_fields) == 0 and self.core_index_status != "missing_unverified"

    @property
    def core_index_verified_on_disk(self) -> bool:
        return self.core_index_status == "verified"

    def to_manifest(self) -> dict[str, Any]:
        compact_core_meta = (
            {k: v for k, v in self.core_index_meta.items() if k != "core_positions"}
            if isinstance(self.core_index_meta, Mapping)
            else None
        )
        return {
            "robot": self.robot_spec.name,
            "dof": self.robot_spec.dof,
            "actor_dim": self.actor_dim,
            "critic_dim": self.critic_dim,
            "goal_dim": self.robot_spec.goal_dim,
            "actor_blind_terrain": self.actor_blind_terrain,
            "config_kind": self.config_kind,
            "is_runnable": self.is_runnable,
            "runnable_missing_fields": list(self.runnable_missing_fields),
            "seed": self.seed,
            "seed_source": self.seed_source,
            "mirror_seed": self.mirror_seed,
            "num_envs": self.num_envs,
            "batch_size": self.batch_size,
            "replay_buffer_n": self.replay_buffer_n,
            "learning_starts": self.learning_starts,
            "updates_per_env_step": self.updates_per_env_step,
            "updates_per_step": self.updates_per_env_step,
            "learner_updates_per_step": self.learner_updates_per_step,
            "env_steps_per_update": self.env_steps_per_update,
            "fast_env": self.fast_env,
            "direct_mirror": self.direct_mirror,
            "fused_add_step": self.fused_add_step,
            "fast_pipeline": self.fast_pipeline,
            "overlap": self.overlap,
            "motion_table_storage": self.motion_table_storage,
            "gpu_ref_cache_frames": self.gpu_ref_cache_frames,
            "terrain_enabled": self.terrain_enabled,
            "terrain_box_slots": self.terrain_box_slots,
            "requested_sampler": self.requested_sampler,
            "effective_sampler": self.effective_sampler,
            "effective_sampling_distribution": self.effective_sampling_distribution,
            "sampler_fallback": self.sampler_fallback,
            "fallback_reason": self.fallback_reason,
            "core_index_status": self.core_index_status,
            "source_core_index": self.source_core_index,
            "source_core_sha256": self.source_core_sha256,
            "core_index_meta": compact_core_meta,
            "checkpoint_selection": self.checkpoint_selection,
            "output_dir": self.output_dir,
            "schedule": self.schedule_config.to_dict(),
            "warnings": list(self.warnings),
        }


def validate_training_config(
    raw: Mapping[str, Any],
    *,
    base_config: Path | str | Mapping[str, Any] | None = None,
    core_index: Path | str | None = None,
    seed: int | None = None,
    progress_clock: ProgressClock | None = None,
    require_core_index: bool = False,
    allow_uniform_fallback: bool = False,
    verify_paths: bool = True,
    require_core_sha256: bool = False,
    require_runnable: bool = False,
    allow_env_overrides: bool = False,
) -> ResolvedConfig:
    """Validate and normalize a FlashMimic YAML/JSON config with fail-closed checks."""
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected config mapping, got {type(raw).__name__}")
    wrapper_allowed = (
        ALLOWED_TOP_LEVEL_KEYS | frozenset({"schema", "robot"})
        if isinstance(raw.get("config"), Mapping)
        else ALLOWED_TOP_LEVEL_KEYS
    )
    _check_unknown("top-level", raw, wrapper_allowed)
    _req_strict_bool("require_core_index", require_core_index)
    _req_strict_bool("allow_uniform_fallback", allow_uniform_fallback)
    _req_strict_bool("verify_paths", verify_paths)
    _req_strict_bool("require_core_sha256", require_core_sha256)
    _req_strict_bool("require_runnable", require_runnable)

    # Validate raw explicit declarations & dotted targets BEFORE any merge or override expansion.
    check_explicit_motion_param_conflicts(raw)
    validate_dotted_targets(raw)

    # Optional explicit overlay merge onto base_config (and any chained base_config overlay) BEFORE validation.
    # Preserve wrapper robot BEFORE branching so base_config merges reconcile it identically.
    outer_robot: Any = raw.get("robot") if isinstance(raw.get("config"), Mapping) else None
    declared_base = raw.get("base_config") if isinstance(raw.get("base_config"), str) else None
    if base_config is not None:
        base_doc = dict(base_config) if isinstance(base_config, Mapping) else _load_structured(base_config)
        if declared_base and Path(declared_base).name != "base.yaml":
            from flashmimic.config import load_yaml_or_json, resolve_config_path

            parent_raw = load_yaml_or_json(resolve_config_path(declared_base))
            base_doc = merge_overlay(base_doc, parent_raw)
        doc = merge_overlay(base_doc, raw)
        doc.pop("base_config", None)
    elif isinstance(raw.get("config"), Mapping):
        doc = deepcopy(dict(raw["config"]))
        _check_unknown("config", doc, ALLOWED_TOP_LEVEL_KEYS)
        for k in ("flashmimic", "schedule", "seeds"):
            if k in raw and k not in doc:
                doc[k] = deepcopy(raw[k])
    else:
        if declared_base and Path(declared_base).name != "base.yaml":
            from flashmimic.config import load_yaml_or_json, resolve_config_path

            parent_raw = load_yaml_or_json(resolve_config_path(declared_base))
            parent_expanded = merge_overlay({}, parent_raw)
            doc = merge_overlay(parent_expanded, raw)
            doc.pop("base_config", None)
        else:
            doc = deepcopy(dict(raw))
            doc.pop("base_config", None)
            # Expand strictly namespaced override blocks FIRST, then re-validate everything below.
            for block_name, prefix in _OVERRIDE_PREFIX.items():
                block = doc.get(block_name)
                if block is None:
                    continue
                if not isinstance(block, Mapping):
                    raise ValueError(f"{block_name} must be a mapping, got {type(block).__name__}")
                for dotted_k, val in block.items():
                    if not isinstance(dotted_k, str) or not dotted_k.startswith(prefix):
                        raise ValueError(f"Key {dotted_k!r} in {block_name} must start with {prefix!r}")
                    _set_dotted(doc, dotted_k, val)

    # Re-validate ALL top-level, nested sections, canonical identifiers, and robot/task declarations
    # through the single shared validator in flashmimic.config.
    _check_unknown("resolved top-level", doc, ALLOWED_TOP_LEVEL_KEYS)
    reconciled_robot = validate_config_structure(doc, outer_robot=outer_robot)

    fm_raw = doc.get("flashmimic")
    fm: dict[str, Any] = dict(fm_raw) if isinstance(fm_raw, Mapping) else {}
    doc["flashmimic"] = fm

    sched_raw = doc.get("schedule")
    sched: dict[str, Any] = dict(sched_raw) if isinstance(sched_raw, Mapping) else {}

    algo_raw = doc.get("algo")
    if not isinstance(algo_raw, Mapping):
        raise ValueError("Missing or non-mapping 'algo' section")
    algo = dict(algo_raw)
    doc["algo"] = algo

    ap_raw = algo.get("algo_params")
    if ap_raw is None:
        ap: dict[str, Any] = {}
    elif not isinstance(ap_raw, Mapping):
        raise ValueError("algo.algo_params must be a mapping")
    else:
        ap = dict(ap_raw)
    algo["algo_params"] = ap

    # Validate temp_target_entropy_anneal exact schema matching SonicFlashSACLearner.
    ent_cfg = ap.get("temp_target_entropy_anneal")
    if isinstance(ent_cfg, Mapping):
        if set(ent_cfg.keys()) not in ({"start", "end", "final"}, {"start", "end", "final_sigma"}):
            raise ValueError(
                "algo.algo_params.temp_target_entropy_anneal requires 'start', 'end', and "
                "exactly one of 'final' or 'final_sigma'"
            )

    # Synchronize schedule overrides into algo/env/flashmimic (single source of truth).
    if sched:
        _sync_schedule_into_doc(doc, sched)

    # Reject unsupported resume / load_run in runner until explicitly wired.
    if algo.get("resume") is True or algo.get("load_run") is not None:
        raise ValueError("algo.resume / algo.load_run are not supported in TrainingRunner yet; pass resume=False, load_run=None.")

    if outer_robot is not None:
        fm["robot"] = reconciled_robot
    spec = from_cfg(reconciled_robot)
    actor_cfg = ap.get("actor_config")
    if isinstance(actor_cfg, Mapping) and isinstance(actor_cfg.get("kwargs"), Mapping):
        goal_dim = actor_cfg["kwargs"].get("goal_dim")
        if goal_dim is not None and int(goal_dim) != spec.goal_dim:
            raise ValueError(
                f"actor_config.kwargs.goal_dim={goal_dim} does not match RobotSpec "
                f"{spec.name!r} expected goal_dim={spec.goal_dim}"
            )

    num_envs = _req_pos_int("algo.num_envs", algo.get("num_envs"))
    batch_size = _req_pos_int("algo.batch_size", algo.get("batch_size"))
    replay_buffer_n = _req_pos_int("algo.replay_buffer_n", algo["replay_buffer_n"]) if algo.get("replay_buffer_n") is not None else None
    learning_starts = _req_nonneg_int("algo.learning_starts", algo["learning_starts"]) if algo.get("learning_starts") is not None else None
    if replay_buffer_n is not None and learning_starts is not None and learning_starts > replay_buffer_n:
        raise ValueError(
            f"Unreachable learning_starts={learning_starts} > replay_buffer_n={replay_buffer_n}: "
            "replay ring capacity cannot ever reach learning_starts."
        )

    # Unified seed resolution across algo, env, and mirror transform.
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"seed must be an int, got {seed!r}")
        resolved_seed = int(seed)
        seed_source = "explicit_arg"
    elif algo.get("seed") is not None:
        if isinstance(algo["seed"], bool) or not isinstance(algo["seed"], int):
            raise ValueError(f"algo.seed must be an int, got {algo['seed']!r}")
        resolved_seed = int(algo["seed"])
        seed_source = "algo.seed"
    elif isinstance(doc.get("seeds"), Mapping) and doc["seeds"]:
        key = "s9" if "s9" in doc["seeds"] else sorted(doc["seeds"].keys())[0]
        val = doc["seeds"][key]
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"seeds.{key} must be an int, got {val!r}")
        resolved_seed = int(val)
        seed_source = f"seeds.{key}"
    else:
        resolved_seed = 42
        seed_source = "default_42"

    algo["seed"] = resolved_seed
    env_cfg = doc.setdefault("env", {})
    env_cfg["seed"] = resolved_seed
    mirror_seed: int | None = None
    rbt = ap.get("replay_batch_transform")
    if isinstance(rbt, dict):
        kw = rbt.setdefault("kwargs", {})
        derived_mirror_seed = 147009 + resolved_seed - 42
        if seed is not None or "seed" not in kw or kw["seed"] is None or (resolved_seed != 42 and kw["seed"] == 147009):
            kw["seed"] = derived_mirror_seed
        mirror_seed = int(kw["seed"])

    # Strict inner vs outer UTD resolution: always reject algo.updates_per_step > 1.
    fm_upes = _req_pos_int("flashmimic.updates_per_env_step", fm["updates_per_env_step"]) if fm.get("updates_per_env_step") is not None else None
    fm_ups = _req_pos_int("flashmimic.updates_per_step", fm["updates_per_step"]) if fm.get("updates_per_step") is not None else None
    algo_upes = _req_pos_int("algo.updates_per_env_step", algo["updates_per_env_step"]) if algo.get("updates_per_env_step") is not None else None
    algo_ups = _req_pos_int("algo.updates_per_step", algo["updates_per_step"]) if algo.get("updates_per_step") is not None else None

    if algo_ups is not None and algo_ups != 1:
        raise ValueError(
            f"Unsupported inner algo.updates_per_step={algo_ups}: "
            "FlashSAC.update() fixes inner update_cycle updates_per_step=1; configure outer updates_per_env_step instead."
        )
    if fm_upes is not None and fm_ups is not None and fm_upes != fm_ups:
        raise ValueError(f"Conflicting flashmimic.updates_per_env_step ({fm_upes}) vs updates_per_step ({fm_ups})")
    fm_eff = fm_upes if fm_upes is not None else fm_ups
    if fm_eff is not None and algo_upes is not None and fm_eff != algo_upes:
        raise ValueError(f"Conflicting flashmimic ({fm_eff}) vs algo.updates_per_env_step ({algo_upes})")

    if fm_eff is not None or algo_upes is not None:
        updates_per_env_step = fm_eff if fm_eff is not None else algo_upes  # type: ignore[assignment]
        learner_updates_per_step = 1
    elif algo_ups == 1:
        updates_per_env_step = 1
        learner_updates_per_step = 1
    else:
        raise ValueError("Explicit updates_per_env_step is required; refusing silent fallback to 1.")

    fm["updates_per_env_step"] = updates_per_env_step
    algo["updates_per_env_step"] = updates_per_env_step
    algo["updates_per_step"] = learner_updates_per_step

    raw_ckpt_sel = fm.get("checkpoint_selection")
    checkpoint_selection: Literal["ema", "swa"] | None = None
    if raw_ckpt_sel is not None:
        cs = str(raw_ckpt_sel).strip().lower()
        if cs not in _VALID_CHECKPOINT_SELECTIONS:
            raise ValueError(
                f"flashmimic.checkpoint_selection must be one of {sorted(_VALID_CHECKPOINT_SELECTIONS)}, got {raw_ckpt_sel!r}"
            )
        checkpoint_selection = cs  # type: ignore[assignment]

    env_steps_per_update = _req_pos_int("flashmimic.env_steps_per_update", fm.get("env_steps_per_update", 1))

    # Strict booleans for runtime flags & overlap compatibility check.
    fast_env = _req_strict_bool("flashmimic.fast_env", fm.get("fast_env", True))
    direct_mirror = _req_strict_bool("flashmimic.direct_mirror", fm.get("direct_mirror", True))
    fused_add_step = _req_strict_bool("flashmimic.fused_add_step", fm.get("fused_add_step", True))
    fast_pipeline = _req_strict_bool("flashmimic.fast_pipeline", fm.get("fast_pipeline", True))
    training_cfg = doc.get("training") if isinstance(doc.get("training"), Mapping) else {}
    sp1g = training_cfg.get("single_process_1g") if isinstance(training_cfg.get("single_process_1g"), Mapping) else {}
    sp1g_ov = sp1g.get("overlap_streams")
    fm_ov = fm.get("overlap_streams")
    if sp1g_ov is not None:
        _req_strict_bool("training.single_process_1g.overlap_streams", sp1g_ov)
    if fm_ov is not None:
        _req_strict_bool("flashmimic.overlap_streams", fm_ov)
    if sp1g_ov is not None and fm_ov is not None and sp1g_ov != fm_ov:
        raise ValueError(f"Conflicting overlap_streams: training={sp1g_ov!r} vs flashmimic={fm_ov!r}")
    overlap = bool(fm_ov if fm_ov is not None else (sp1g_ov if sp1g_ov is not None else True))
    if overlap and env_steps_per_update > 1:
        raise ValueError(
            f"Unsupported combination: overlap_streams=True with env_steps_per_update={env_steps_per_update} "
            "(FlashSAC.advance forces k=1 when overlap=True)."
        )

    # Validate physics/reward/DR fields
    offsets = fm.get("future_frame_offsets")
    if offsets is not None:
        if (
            not isinstance(offsets, (list, tuple))
            or len(offsets) != 10
            or any(isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in offsets)
            or offsets[0] != 1
            or any(b <= a for a, b in zip(offsets, offsets[1:]))
        ):
            raise ValueError(f"flashmimic.future_frame_offsets must be 10 strictly increasing ints starting at 1, got {offsets!r}")
    fine_mode = fm.get("fine_local_reward", "off")
    if fine_mode is False or fine_mode is None:
        fine_mode = "off"
    if fine_mode not in _FINE_REWARD_MODES:
        raise ValueError(f"flashmimic.fine_local_reward must be in {sorted(_FINE_REWARD_MODES)}, got {fine_mode!r}")
    if fm.get("friction_stratified") is not None:
        fric = fm["friction_stratified"]
        if not isinstance(fric, (list, tuple)) or len(fric) != 5:
            raise ValueError(f"flashmimic.friction_stratified must have length 5, got {fric!r}")
    if fm.get("wrist_load_dr") is not None:
        wdr = fm["wrist_load_dr"]
        if not isinstance(wdr, (list, tuple)) or len(wdr) != 2:
            raise ValueError(f"flashmimic.wrist_load_dr must have length 2, got {wdr!r}")

    from .acceleration_gate import parse_acceleration_gate_config
    from .dynamic_physics import (
        parse_excitation_sampling_config,
        parse_physics_feasible_dr_config,
        parse_upper_body_lead_config,
    )
    from .hardware_dr import parse_hardware_dr_config
    from .mjcf_opt import resolve_engine_optin_flags

    resolve_engine_optin_flags(fm, ap)
    vc51_raw = ap.get("vector_c51")
    n_step_raw = ap.get("n_step")
    if isinstance(vc51_raw, Mapping):
        vc51_en = vc51_raw.get("enabled")
        if vc51_en is not None and not isinstance(vc51_en, bool):
            raise ValueError(
                f"algo.algo_params.vector_c51.enabled must be a strict bool, got {vc51_en!r}"
            )
        if vc51_en is False:
            if isinstance(n_step_raw, int) and not isinstance(n_step_raw, bool) and n_step_raw > 1:
                raise ValueError(
                    "Unsupported configuration: algo.algo_params.vector_c51.enabled=false cannot be combined "
                    f"with algo.algo_params.n_step={n_step_raw} (n_step > 1 critic updates require vector_c51.enabled=true)."
                )
            per_raw = ap.get("c51_per")
            if isinstance(per_raw, Mapping) and per_raw.get("enabled") is True:
                raise ValueError(
                    "Unsupported configuration: algo.algo_params.c51_per.enabled=true requires "
                    "algo.algo_params.vector_c51.enabled=true."
                )
    for pkey, parser_fn in (
        ("acceleration_gate", parse_acceleration_gate_config),
        ("physics_feasible_dr", parse_physics_feasible_dr_config),
        ("excitation_sampling", parse_excitation_sampling_config),
        ("upper_body_lead", parse_upper_body_lead_config),
        ("hardware_dr", parse_hardware_dr_config),
    ):
        fm_v = fm.get(pkey)
        env_v = env_cfg.get(pkey)
        if fm_v is not None and env_v is not None and fm_v != env_v:
            raise ValueError(f"Conflicting env.{pkey} vs flashmimic.{pkey}; update a single source of truth.")
        eff_v = fm_v if fm_v is not None else env_v
        if eff_v is not None:
            parser_fn(eff_v)
            env_cfg[pkey] = deepcopy(eff_v)

    # Terrain physical wiring & conflict detection
    terrain_knots = fm.get("terrain_prob_knots")
    has_terr_ramp = any(fm.get(k) is not None for k in ("terrain_prob_start", "terrain_prob_end", "terrain_ramp_frac"))
    if terrain_knots is not None and has_terr_ramp:
        raise ValueError("Specify either terrain_prob_knots or terrain_prob_start/end/ramp_frac, not both")
    if terrain_knots is None and has_terr_ramp:
        terrain_knots = [
            list(pt)
            for pt in terrain_ramp_to_knots(
                fm.get("terrain_prob_start", 0.5),
                fm.get("terrain_prob_end"),
                fm.get("terrain_ramp_frac"),
            )
        ]
        fm["terrain_prob_knots"] = terrain_knots
        for rk in ("terrain_prob_start", "terrain_prob_end", "terrain_ramp_frac"):
            fm.pop(rk, None)
    terrain_slots = fm.get("terrain_box_slots", 0)
    if isinstance(terrain_slots, bool) or not isinstance(terrain_slots, int) or not (0 <= terrain_slots <= 12):
        raise ValueError(f"flashmimic.terrain_box_slots must be int in [0, 12], got {terrain_slots!r}")
    explicit_terr = fm.get("terrain_enabled")
    if explicit_terr is not None:
        terrain_enabled = _req_strict_bool("flashmimic.terrain_enabled", explicit_terr)
        if not terrain_enabled and (terrain_knots is not None or terrain_slots > 0):
            raise ValueError("terrain_enabled=False conflicts with terrain_prob_knots/ramp or terrain_box_slots > 0")
    else:
        terrain_enabled = terrain_knots is not None or terrain_slots > 0
    if terrain_enabled and terrain_slots == 0:
        terrain_slots = 12
    fm["terrain_enabled"] = terrain_enabled
    fm["terrain_box_slots"] = terrain_slots

    for tb_key in ("actor_blind_terrain", "use_terrain_ground_z", "terrain_termination"):
        if tb_key in fm and fm[tb_key] is not None:
            env_cfg[tb_key] = _req_strict_bool(f"flashmimic.{tb_key}", fm[tb_key])
    if "height_noise_max" in fm and fm["height_noise_max"] is not None:
        env_cfg["height_noise_max"] = float(fm["height_noise_max"])

    # Two-way sampler, motion_table_storage, and core-index validation
    motion_params = env_cfg.setdefault("commands", {}).setdefault("motion", {}).setdefault("params", {})
    effective_offsets = offsets or motion_params.get("future_frame_offsets")
    gpu_ref_cache_frames = validate_gpu_ref_cache_frames(
        fm.get("gpu_ref_cache_frames", 0), max(effective_offsets) if effective_offsets else 10
    )
    fm["gpu_ref_cache_frames"] = gpu_ref_cache_frames
    fm_storage = fm.get("motion_table_storage")
    mp_storage = motion_params.get("motion_table_storage")
    if fm_storage is not None and mp_storage is not None and str(fm_storage).strip().lower() != str(mp_storage).strip().lower():
        raise ValueError(
            f"Conflicting motion_table_storage: flashmimic={fm_storage!r} vs env.commands.motion.params={mp_storage!r}"
        )
    raw_storage = fm_storage if fm_storage is not None else mp_storage
    motion_table_storage_str = "cuda" if raw_storage is None else str(raw_storage).strip().lower()
    if motion_table_storage_str not in _MOTION_TABLE_STORAGES:
        raise ValueError(
            f"motion_table_storage must be one of {sorted(_MOTION_TABLE_STORAGES)}, got {raw_storage!r}"
        )
    if terrain_enabled and motion_table_storage_str == "cpu_pinned":
        raise ValueError(
            "motion_table_storage='cpu_pinned' is not supported when terrain_enabled=True; "
            "use motion_table_storage='cuda' for terrain training."
        )
    motion_table_storage: Literal["cuda", "cpu_pinned"] = motion_table_storage_str  # type: ignore[assignment]
    fm["motion_table_storage"] = motion_table_storage
    motion_params["motion_table_storage"] = motion_table_storage

    raw_sampler = fm.get("sampler")
    if raw_sampler is not None:
        requested_sampler = str(raw_sampler)
        if requested_sampler not in _ALLOWED_SAMPLERS:
            raise ValueError(f"Unsupported flashmimic.sampler: {requested_sampler!r}")
    elif terrain_enabled:
        requested_sampler = "FlatTerrainMixedSampling"
    else:
        has_proto_hints = any(
            x is not None
            for x in (
                fm.get("source_schedule_mode"),
                motion_params.get("source_schedule_mode"),
                sched.get("sampler_schedule_mode"),
                fm.get("source_core_index"),
                motion_params.get("source_core_index"),
                fm.get("source_core_sha256"),
                motion_params.get("source_core_sha256"),
            )
        )
        requested_sampler = "PrototypeCriticalSampling" if has_proto_hints else "Sampling"

    if terrain_enabled and requested_sampler != "FlatTerrainMixedSampling":
        raise ValueError(
            f"terrain_enabled=True requires sampler='FlatTerrainMixedSampling', got {requested_sampler!r}; "
            "refusing to mix terrain schedule with a non-mixed flat sampler."
        )
    if not terrain_enabled and requested_sampler in ("FlatTerrainMixedSampling", "SourceBalancedCriticalSampling"):
        raise ValueError(f"sampler={requested_sampler!r} requires terrain_enabled=True")

    override_core = core_index
    if override_core is None and allow_env_overrides:
        override_core = os.environ.get("FLASHMIMIC_CORE_INDEX")
    raw_core = (
        str(override_core)
        if override_core is not None
        else (fm.get("source_core_index") or motion_params.get("source_core_index"))
    )
    if isinstance(raw_core, str) and not raw_core.strip():
        raw_core = None
    env_core_sha = os.environ.get("FLASHMIMIC_SOURCE_CORE_SHA256") if allow_env_overrides else None
    core_sha = (
        env_core_sha
        if (isinstance(env_core_sha, str) and env_core_sha.strip())
        else (fm.get("source_core_sha256") or motion_params.get("source_core_sha256"))
    )
    if isinstance(core_sha, str):
        core_sha = core_sha.strip().lower() or None

    if requested_sampler == "Sampling":
        if raw_core is not None:
            raise ValueError(
                "sampler='Sampling' conflicts with non-null source_core_index (engine would instantiate PrototypeCriticalSampling)."
            )
        if any(
            x is not None
            for x in (fm.get("source_schedule_mode"), motion_params.get("source_schedule_mode"), sched.get("sampler_schedule_mode"))
        ):
            raise ValueError(
                "sampler='Sampling' conflicts with non-null source_schedule_mode / schedule.sampler_schedule_mode."
            )

    proto_requested = (
        requested_sampler == "PrototypeCriticalSampling"
        or (
            requested_sampler == "FlatTerrainMixedSampling"
            and (
                fm.get("source_schedule_mode") is not None
                or motion_params.get("source_schedule_mode") is not None
                or sched.get("sampler_schedule_mode") is not None
                or raw_core is not None
            )
        )
        or fm.get("source_schedule_mode") is not None
        or motion_params.get("source_schedule_mode") is not None
        or sched.get("sampler_schedule_mode") is not None
    )

    cfg_allow_fb = _req_strict_bool("flashmimic.allow_uniform_fallback", fm.get("allow_uniform_fallback", False))
    eff_allow_fb = bool(allow_uniform_fallback or cfg_allow_fb)

    warn_list: list[str] = []
    sampler_fallback = False
    fallback_reason: str | None = None
    effective_sampler = requested_sampler
    core_index_status: Literal[
        "not_required", "verified", "unverified_path", "auto_fallback", "explicit_uniform_fallback", "missing_unverified"
    ] = "not_required"
    core_meta: dict[str, Any] | None = None
    resolved_core_path: str | None = None

    if proto_requested:
        if raw_core is None:
            if eff_allow_fb or require_runnable:
                sampler_fallback = True
                effective_sampler = "FlatTerrainMixedSampling" if terrain_enabled else "Sampling"
                core_index_status = "explicit_uniform_fallback" if eff_allow_fb else "auto_fallback"
                fallback_reason = (
                    "source_core_index is null/unset; falling back to failure-bin + "
                    "inverse-sqrt coverage Sampling (pass --core-index for prototype warmup)."
                )
                warn_list.append(fallback_reason)
                warnings.warn(fallback_reason, UserWarning, stacklevel=2)
                fm["source_core_index"] = None
                fm["source_core_sha256"] = None
                fm["source_schedule_mode"] = None
                fm["sampler"] = effective_sampler
                for k in ("source_core_index", "source_core_sha256", "source_schedule_mode"):
                    motion_params.pop(k, None)
                sched.pop("sampler_schedule_mode", None)
                if isinstance(doc.get("schedule"), dict):
                    doc["schedule"].pop("sampler_schedule_mode", None)
            elif require_core_index:
                raise ValueError(
                    "flashmimic.source_core_index is missing/null while require_core_index=True."
                )
            else:
                core_index_status = "missing_unverified"
                warn_list.append("source_core_index is null (training will fall back to Sampling unless --core-index is set)")
        else:
            if not isinstance(raw_core, str):
                raise ValueError(f"source_core_index must be a path string, got {raw_core!r}")
            if core_sha is not None and not _SHA256_RE.match(core_sha):
                raise ValueError(f"Invalid source_core_sha256 format: {core_sha!r}")
            if verify_paths:
                if require_core_sha256 and core_sha is None:
                    raise ValueError(f"source_core_sha256 is required when verifying source_core_index ({raw_core})")
                core_meta = validate_core_index_file(raw_core, expected_sha256=core_sha)
                resolved_core_path = core_meta["path"]
                core_index_status = "verified"
            else:
                resolved_core_path = raw_core
                core_index_status = "unverified_path"
            fm["source_core_index"] = resolved_core_path
            motion_params["source_core_index"] = resolved_core_path
            if core_sha is not None:
                fm["source_core_sha256"] = core_sha
                motion_params["source_core_sha256"] = core_sha

    # Preflight clip_blacklist_path resolution, existence, and optional SHA-256 check.
    from flashmimic.config import resolve_config_path as _resolve_cfg_path
    from .motion import resolve_clip_blacklist as _resolve_clip_bl

    bl_path_fm = fm.get("clip_blacklist_path")
    bl_path_mp = motion_params.get("clip_blacklist_path")
    if bl_path_fm and bl_path_mp:
        if _resolve_cfg_path(bl_path_fm).expanduser().resolve() != _resolve_cfg_path(bl_path_mp).expanduser().resolve():
            raise ValueError(
                f"Conflicting clip_blacklist_path: flashmimic={bl_path_fm!r} vs motion_params={bl_path_mp!r}"
            )
    raw_bl_path = bl_path_mp or bl_path_fm
    bl_sha_expected = motion_params.get("clip_blacklist_sha256") or fm.get("clip_blacklist_sha256")
    verified_bl_sha: str | None = None
    bl_excluded_preview: set[int] = set()
    if raw_bl_path is not None and str(raw_bl_path).strip():
        resolved_bl_p = _resolve_cfg_path(raw_bl_path).expanduser().resolve()
        if bl_path_fm is not None:
            fm["clip_blacklist_path"] = str(resolved_bl_p)
        if bl_path_mp is not None:
            motion_params["clip_blacklist_path"] = str(resolved_bl_p)
        if verify_paths:
            if not resolved_bl_p.is_file():
                raise FileNotFoundError(f"clip_blacklist_path not found: {resolved_bl_p}")
            m_file = motion_params.get("motion_file")
            m_names_opt, m_src_opt, elig_subset_opt = _resolve_manifest_blacklist_context(
                m_file if isinstance(m_file, (str, Path)) else None,
                core_index_path=resolved_core_path,
                core_sha256=core_sha,
                terrain_enabled=terrain_enabled,
                sampler_fallback=sampler_fallback,
            )
            bl_excluded_preview, verified_bl_sha = _resolve_clip_bl(
                resolved_bl_p,
                expected_sha256=bl_sha_expected,
                manifest_clip_names=m_names_opt,
                manifest_source_ids=m_src_opt,
                eligible_source_ids=elig_subset_opt,
                num_clips=len(m_names_opt) if m_names_opt is not None else None,
            )

    if core_meta is not None and verify_paths:
        extra_excl = motion_params.get("exclude_clip_ids")
        if extra_excl is None:
            extra_excl = fm.get("exclude_clip_ids")
        n_excl_preview = len(
            bl_excluded_preview
            | {int(c) for c in (extra_excl or ()) if isinstance(c, int) and not isinstance(c, bool)}
        )
        core_meta["excluded_clips"] = n_excl_preview
        core_meta["active_clips"] = max(0, int(core_meta["eligible_count"]) - n_excl_preview)
        core_bl_sha = core_meta.get("blacklist_sha256")
        if core_bl_sha is not None and verified_bl_sha is not None and verified_bl_sha != core_bl_sha:
            msg = (
                f"Bound clip_blacklist_path SHA-256 ({verified_bl_sha[:12]}...) differs from "
                f"source_core_index blacklist_sha256 ({core_bl_sha[:12]}...); "
                "excluded clips will still be filtered out of the prototype core at sampling time."
            )
            warn_list.append(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)
        exp_active_cfg = fm.get("expected_active_clips")
        if (
            exp_active_cfg is not None
            and not isinstance(exp_active_cfg, bool)
            and isinstance(exp_active_cfg, int)
            and int(core_meta["eligible_count"]) < int(exp_active_cfg)
        ):
            raise ValueError(
                f"source_core_index eligible_count ({core_meta['eligible_count']}) is smaller than "
                f"flashmimic.expected_active_clips ({exp_active_cfg})."
            )

    if fm.get("crit_rewind_range") is not None:
        from .motion import critical_rewind_range

        critical_rewind_range(fm["crit_rewind_range"])

    # Explicitly freeze unified default source_schedule_mode="standard" whenever prototype sampling is active.
    mode_candidates = {
        str(m)
        for m in (sched.get("sampler_schedule_mode"), fm.get("source_schedule_mode"), motion_params.get("source_schedule_mode"))
        if m is not None
    }
    if len(mode_candidates) > 1:
        raise ValueError(
            f"Conflicting sampler schedule modes across schedule/flashmimic/motion params: {sorted(mode_candidates)}"
        )
    if proto_requested and not sampler_fallback:
        frozen_mode = next(iter(mode_candidates)) if mode_candidates else "standard"
        fm["source_schedule_mode"] = frozen_mode
        motion_params["source_schedule_mode"] = frozen_mode

    # Detect ANY conflict between env.control_delay_* and flashmimic.control_delay_* (incl. explicit 0.0 vs 0.15).
    for dkey in ("control_delay_prob", "control_delay_prob_start", "control_delay_ramp"):
        if dkey in env_cfg and env_cfg[dkey] is not None and dkey in fm and fm[dkey] is not None:
            ev, vv = env_cfg[dkey], fm[dkey]
            conflict = (ev != vv) if isinstance(vv, (list, tuple)) else (abs(float(ev) - float(vv)) > 1e-9)
            if conflict:
                raise ValueError(
                    f"Conflicting env.{dkey}={ev!r} vs flashmimic.{dkey}={vv!r}; "
                    "update a single source of truth."
                )

    # Propagate all normalized flashmimic env fields into doc["env"] so TrainingEngine consumes them directly.
    for key in (
        "fine_local_reward", "reward_reg_scale", "friction_stratified",
        "control_delay_prob", "control_delay_prob_start", "control_delay_ramp",
        "wrist_load_dr", "mjwarp_nconmax", "mjwarp_njmax",
        "acceleration_gate", "physics_feasible_dr", "excitation_sampling",
        "upper_body_lead", "hardware_dr", "critic_time_left_scale",
    ):
        if key in fm and fm[key] is not None:
            env_cfg[key] = deepcopy(fm[key])
    raw_tl = env_cfg.get("critic_time_left_scale")
    if raw_tl is not None:
        if isinstance(raw_tl, bool) or not isinstance(raw_tl, (int, float)) or float(raw_tl) <= 0.0:
            raise ValueError(f"critic_time_left_scale must be > 0 or null, got {raw_tl!r}")
    # Ensure asymmetric critic time_left mirror term is synced when passed directly without merge_overlay.
    rbt_sync = ap.get("replay_batch_transform")
    if isinstance(rbt_sync, dict) and isinstance(rbt_sync.get("kwargs"), dict):
        ct_sync = rbt_sync["kwargs"].get("critic_terms")
        if isinstance(ct_sync, list):
            c_names_s = {t[0] for t in ct_sync if isinstance(t, (list, tuple)) and len(t) == 2}
            if raw_tl is not None and "critic_time_left" not in c_names_s:
                ct_sync.append(["critic_time_left", 1])
    if offsets is not None:
        motion_params["future_frame_offsets"] = list(offsets)

    schedule_cfg = TrainingScheduleConfig.from_config(doc, progress_clock=progress_clock)

    runnable_missing = tuple(check_runnable_completeness(doc, spec))
    config_kind: Literal["resolved", "overlay"] = "resolved" if not runnable_missing else "overlay"
    if require_runnable and runnable_missing:
        raise ValueError(
            f"Config is an incomplete overlay (missing required runnable fields): {list(runnable_missing)}. "
            "Merge onto a full base config via base_config=... or pass a complete run_config.json."
        )
    if require_runnable and core_index_status == "missing_unverified":
        raise ValueError("Config with null source_core_index is not authorized to run; provide core_index or allow_uniform_fallback=True.")

    actor_blind_terrain = bool(fm.get("actor_blind_terrain", env_cfg.get("actor_blind_terrain", False)))
    eff_actor_dim = spec.actor_dim + (121 if (terrain_enabled and not actor_blind_terrain) else 0)
    bs_names = (
        env_cfg.get("observations", {}).get("critic", {}).get("terms", {}).get("body_support", {}).get("params", {}).get("body_names")
        if isinstance(env_cfg.get("observations"), Mapping)
        else None
    )
    eff_critic_dim: int | None = None
    if isinstance(bs_names, list) and bs_names:
        extra_c = 1 if env_cfg.get("critic_time_left_scale") is not None else 0
        eff_critic_dim = (
            spec.critic_dim(len(bs_names)) + (121 + 13 * terrain_slots if terrain_enabled else 0) + extra_c
        )

    dist_map = {
        "Sampling": "failure_bins_plus_inv_sqrt_coverage",
        "PrototypeCriticalSampling": f"prototype_critical_{schedule_cfg.sampler_schedule_mode or 'standard'}",
        "SourceBalancedCriticalSampling": "family_balanced_critical_rewind",
        "FlatTerrainMixedSampling": "flat_plus_terrain_piecewise_knots",
    }
    raw_log_dir = training_cfg.get("log_dir") if isinstance(training_cfg, Mapping) else None
    if raw_log_dir is not None and (not isinstance(raw_log_dir, str) or not raw_log_dir.strip()):
        raise ValueError(f"training.log_dir must be a non-empty path string or null, got {raw_log_dir!r}")
    resolved_output_dir = str(raw_log_dir).strip() if isinstance(raw_log_dir, str) else None

    return ResolvedConfig(
        raw_config=doc,
        robot_spec=spec,
        schedule_config=schedule_cfg,
        config_kind=config_kind,
        runnable_missing_fields=runnable_missing,
        seed=resolved_seed,
        seed_source=seed_source,
        mirror_seed=mirror_seed,
        num_envs=num_envs,
        batch_size=batch_size,
        replay_buffer_n=replay_buffer_n,
        learning_starts=learning_starts,
        updates_per_env_step=updates_per_env_step,
        learner_updates_per_step=learner_updates_per_step,
        env_steps_per_update=env_steps_per_update,
        fast_env=fast_env,
        direct_mirror=direct_mirror,
        fused_add_step=fused_add_step,
        fast_pipeline=fast_pipeline,
        overlap=overlap,
        motion_table_storage=motion_table_storage,
        gpu_ref_cache_frames=gpu_ref_cache_frames,
        terrain_enabled=terrain_enabled,
        terrain_box_slots=terrain_slots,
        actor_blind_terrain=actor_blind_terrain,
        actor_dim=eff_actor_dim,
        critic_dim=eff_critic_dim,
        requested_sampler=requested_sampler,
        effective_sampler=effective_sampler,
        effective_sampling_distribution=dist_map[effective_sampler],
        sampler_fallback=sampler_fallback,
        fallback_reason=fallback_reason,
        core_index_status=core_index_status,
        require_core_sha256=require_core_sha256,
        source_core_index=resolved_core_path,
        source_core_sha256=core_sha,
        core_index_meta=core_meta,
        checkpoint_selection=checkpoint_selection,
        output_dir=resolved_output_dir,
        warnings=tuple(warn_list),
    )


def load_training_config(
    config: Path | str | Mapping[str, Any],
    *,
    base_config: Path | str | Mapping[str, Any] | None = None,
    core_index: Path | str | None = None,
    seed: int | None = None,
    progress_clock: ProgressClock | None = None,
    require_core_index: bool = False,
    allow_uniform_fallback: bool = False,
    verify_paths: bool = True,
    require_core_sha256: bool = False,
    require_runnable: bool = False,
    allow_env_overrides: bool = False,
) -> ResolvedConfig:
    """Load a FlashMimic config from YAML/JSON file or mapping and validate it."""
    raw = dict(config) if isinstance(config, Mapping) else _load_structured(config)
    return validate_training_config(
        raw,
        base_config=base_config,
        core_index=core_index,
        seed=seed,
        progress_clock=progress_clock,
        require_core_index=require_core_index,
        allow_uniform_fallback=allow_uniform_fallback,
        verify_paths=verify_paths,
        require_core_sha256=require_core_sha256,
        require_runnable=require_runnable,
        allow_env_overrides=allow_env_overrides,
    )


def build_swa_actor_state(
    actor_states: list[dict[str, Any]],
    *,
    actor_template: Any = None,
    reproject_unit_linear: bool = False,
) -> tuple[dict[str, Any], float]:
    """Compute exact FP64 SWA average with non-float equality check and optional UnitLinear reprojection."""
    import torch

    if not actor_states:
        raise ValueError("actor_states must be non-empty")
    acc: dict[str, Any] = {}
    dtypes: dict[str, Any] = {}
    for sd in actor_states:
        if not acc:
            for k, v in sd.items():
                dtypes[k] = v.dtype
                acc[k] = v.detach().cpu().to(torch.float64) if v.is_floating_point() else v.detach().cpu().clone()
        else:
            for k, v in sd.items():
                if v.is_floating_point():
                    acc[k].add_(v.detach().cpu().to(torch.float64))
                elif not torch.equal(acc[k], v.detach().cpu()):
                    raise ValueError(f"Non-floating SWA buffer mismatch on {k!r}")
    avg = {
        k: (v / float(len(actor_states))).to(dtypes[k]) if v.is_floating_point() else v
        for k, v in acc.items()
    }
    if not reproject_unit_linear:
        return avg, 0.0
    if actor_template is None or not hasattr(actor_template, "normalize_parameters"):
        raise ValueError("reproject_unit_linear=True requires an actor_template with normalize_parameters()")
    actor_copy = deepcopy(actor_template).cpu()
    actor_copy.load_state_dict(avg, strict=True)
    before = {k: v.detach().cpu().clone() for k, v in actor_copy.state_dict().items()}
    actor_copy.normalize_parameters()
    projected = {k: v.detach().cpu().clone() for k, v in actor_copy.state_dict().items()}
    for name, module in actor_copy.named_modules():
        if type(module).__name__ == "UnitLinear":
            w_param = module.w.weight if hasattr(module, "w") else module.weight
            norms = w_param.norm(dim=-1)
            if not torch.allclose(norms, torch.ones_like(norms), rtol=1e-5, atol=1e-6):
                raise RuntimeError(f"UnitLinear norm assertion failed after SWA reprojection: {name}")
    max_abs = max(
        (float((projected[k] - before[k]).abs().max()) for k in projected if projected[k].is_floating_point() and projected[k].numel()),
        default=0.0,
    )
    return projected, max_abs


@dataclass(frozen=True)
class AssetSpec:
    """Explicit asset bundle passed to default native or Direct world factories."""

    backend: Literal["native", "direct"] = "native"
    xml_path: Path | str | None = None
    motion_ref: Any = None
    motion_ends: Any = None
    motion_store_dir: Path | str | None = None
    motion_manifest_path: Path | str | None = None
    corpus_clip_ids: Sequence[int] | None = None
    terrain_pack: Any = None
    terrain_sampler: Any = None
    flat_clip_count: int | None = None
    flat_total_frames: int | None = None
    trim: bool = False
    noslip: bool = False
    use_cuda_graph: bool = True


class _EagerStepProxy:
    def __init__(self, world: Any) -> None:
        self._world = world

    def replay(self) -> None:
        self._world.step()


_SWA_RECEIPT_KEYS = frozenset({
    "path", "checkpoint_path", "weights_path", "artifact_path",
    "saved_path", "weight_id", "checkpoint_id", "sha256", "receipt", "state_dict",
})


def _parse_swa_receipt(extra: Any) -> dict[str, Any] | None:
    """Validate an SWA callback receipt; reject None, False, or empty dicts without artifact metadata."""
    if extra is None or extra is False:
        return None
    if isinstance(extra, Path):
        return {"path": str(extra)}
    if isinstance(extra, str):
        return {"receipt": extra.strip()} if extra.strip() else None
    if isinstance(extra, Mapping):
        if len(extra) == 0 or extra.get("captured_weights") is False or extra.get("saved") is False:
            return None
        for rk in _SWA_RECEIPT_KEYS:
            if rk not in extra or extra[rk] is None:
                continue
            rv = extra[rk]
            if isinstance(rv, Path):
                return dict(extra)
            if isinstance(rv, str) and rv.strip():
                return dict(extra)
            if isinstance(rv, (Mapping, bytes, bytearray)) and len(rv) > 0:
                return dict(extra)
        return None
    return None


def _record_episode_step(done_tensor: Any, ep_counter: Any, ep_done_acc: Any, ep_len_acc: Any) -> None:
    """Update device-side per-lane episode length accumulators for one environment sub-step."""
    done_b = done_tensor.bool()
    done_f = done_b.float()
    ep_counter.add_(1.0)
    ep_done_acc.add_(done_f.sum())
    ep_len_acc.add_((ep_counter * done_f).sum())
    ep_counter.masked_fill_(done_b, 0.0)


def _compute_step_update_cap(budget_updates: int | None, win_updates: int, default_upes: int) -> int:
    """Clamp the final step's updates_per_env_step so odd update budgets never overshoot."""
    if budget_updates is not None and default_upes > 1:
        remaining = budget_updates - win_updates
        if 0 < remaining < default_upes:
            return remaining
    return default_upes


def _check_zero_progress(
    *,
    du: int,
    de: int,
    stall_on_updates: bool,
    stall_on_env: bool,
    streak: int,
    max_calls: int,
) -> int:
    """Advance or reset the zero-progress streak; raise RuntimeError on stall threshold."""
    made_progress = (du > 0) if stall_on_updates else ((de > 0) if stall_on_env else (du > 0 or de > 0))
    if not made_progress:
        streak += 1
        if streak >= max_calls:
            raise RuntimeError(
                f"Zero-progress guard triggered after {streak} consecutive calls "
                "without active budget clock advancing (check learning_starts vs replay_buffer_n and clock)."
            )
        return streak
    return 0


class _EpisodeAccumulatingGraphProxy:
    """Zero-sync device-side episode accumulator invoked on every env sub-step (handles k > 1)."""

    def __init__(self, inner: Any, world: Any, ep_counter: Any, ep_done_acc: Any, ep_len_acc: Any) -> None:
        self._inner = inner
        self._world = world
        self._ep_counter = ep_counter
        self._ep_done_acc = ep_done_acc
        self._ep_len_acc = ep_len_acc
        self.tracking_enabled: bool = False
        self.replay_calls: int = 0

    def replay(self) -> None:
        self._inner.replay()
        self.replay_calls += 1
        if self.tracking_enabled and self._ep_counter is not None:
            _record_episode_step(self._world.done, self._ep_counter, self._ep_done_acc, self._ep_len_acc)


def _extract_manifest_clip_names(manifest_path: Path | str | None) -> list[str] | None:
    if manifest_path is None:
        return None
    p = Path(manifest_path)
    if not p.is_file():
        return None
    doc = json.loads(p.read_text(encoding="utf-8"))
    clips = doc.get("clips") if isinstance(doc, Mapping) else None
    if not isinstance(clips, list) or not clips:
        return None
    if not any(isinstance(c, Mapping) and "id" in c for c in clips):
        return None
    out: list[str] = []
    seen: set[str] = set()
    for row_idx, c in enumerate(clips):
        val = c.get("id") if isinstance(c, Mapping) else None
        if not isinstance(val, str) or not val:
            raise ValueError(
                f"Manifest {p} clip[{row_idx}] is missing a valid non-empty string 'id' (got {val!r})"
            )
        if val in seen:
            raise ValueError(f"Manifest {p} contains duplicate clip 'id': {val!r}")
        seen.add(val)
        out.append(val)
    return out


def _extract_manifest_clip_ids(manifest_path: Path | str | None) -> list[int] | None:
    """Extract explicit integer source clip IDs using the shared manifest source-ID parser."""
    from .motion import extract_manifest_source_ids

    if manifest_path is None:
        return None
    p = Path(manifest_path)
    if not p.is_file():
        return None
    doc = json.loads(p.read_text(encoding="utf-8"))
    clips = doc.get("clips") if isinstance(doc, Mapping) else None
    if not isinstance(clips, list) or not clips:
        return None
    return extract_manifest_source_ids(clips, path_label=str(p))


def _validate_assets_before_world(resolved: ResolvedConfig, assets: AssetSpec) -> None:
    """Fail-closed physical & terrain asset checks BEFORE allocating simulator backend."""
    if resolved.terrain_enabled:
        if resolved.effective_sampler != "FlatTerrainMixedSampling":
            raise ValueError(
                f"terrain_enabled=True requires FlatTerrainMixedSampling, got {resolved.effective_sampler!r}"
            )
        if assets.terrain_pack is None:
            raise ValueError("terrain_enabled=True requires assets.terrain_pack before constructing world")
        if resolved.terrain_box_slots <= 0:
            raise ValueError("terrain_enabled=True requires terrain_box_slots > 0")
        if isinstance(assets.terrain_pack, (str, Path)):
            tp = Path(assets.terrain_pack).expanduser()
            if not tp.is_file():
                raise FileNotFoundError(f"assets.terrain_pack file not found: {tp}")
        elif assets.terrain_sampler is None or assets.flat_clip_count is None or assets.flat_total_frames is None:
            raise ValueError(
                "terrain_enabled=True requires assets.terrain_sampler, assets.flat_clip_count, and assets.flat_total_frames"
            )
    if assets.motion_ref is None and assets.motion_ends is None:
        if assets.motion_manifest_path is None:
            raise ValueError(
                "AssetSpec requires (motion_ref, motion_ends) or motion_manifest_path (with optional motion_store_dir)"
            )


def _resolve_core_eligible_drop_ids_from_paths(
    manifest_path: Path | str,
    core_index_path: Path | str | None,
    *,
    core_sha256: str | None = None,
    terrain_enabled: bool = False,
    sampler_fallback: bool = False,
) -> tuple[list[int] | None, list[int] | None]:
    """Return ``(drop_ids, eligible)`` when a manifest-bound core_index selects a strict sorted subset of manifest clips."""
    if terrain_enabled or sampler_fallback or core_index_path is None:
        return None, None
    mpath = Path(manifest_path).expanduser().resolve()
    if not mpath.is_file():
        return None, None
    manifest_raw = mpath.read_bytes()
    manifest_sha = hashlib.sha256(manifest_raw).hexdigest()
    manifest_doc = json.loads(manifest_raw.decode("utf-8"))
    clips = manifest_doc.get("clips") if isinstance(manifest_doc, Mapping) else None
    if not isinstance(clips, list) or not clips:
        return None, None
    num_manifest_clips = len(clips)

    idx_path = Path(core_index_path).expanduser().resolve()
    if not idx_path.is_file():
        return None, None
    raw_idx = idx_path.read_bytes()
    if core_sha256 is not None:
        exp_sha = core_sha256.strip().lower()
        actual_sha = hashlib.sha256(raw_idx).hexdigest()
        if actual_sha != exp_sha:
            raise ValueError(
                f"source_core_index SHA256 mismatch for {idx_path}: expected {exp_sha}, got {actual_sha}"
            )
    doc = json.loads(raw_idx.decode("utf-8"))
    if not isinstance(doc, Mapping):
        return None, None
    raw_msha256 = doc.get("manifest_sha256")
    raw_mlegacy = doc.get("manifest")
    if raw_msha256 is not None and (not isinstance(raw_msha256, str) or not _SHA256_RE.match(raw_msha256.strip().lower())):
        raise ValueError(f"source_core_index 'manifest_sha256' has invalid SHA-256 format: {idx_path}")
    if raw_mlegacy is not None and (not isinstance(raw_mlegacy, str) or not _SHA256_RE.match(raw_mlegacy.strip().lower())):
        raise ValueError(f"source_core_index 'manifest' has invalid SHA-256 format: {idx_path}")
    if raw_msha256 is not None and raw_mlegacy is not None:
        if raw_msha256.strip().lower() != raw_mlegacy.strip().lower():
            raise ValueError(
                f"source_core_index conflicting 'manifest_sha256' ({raw_msha256.strip().lower()}) "
                f"vs 'manifest' ({raw_mlegacy.strip().lower()}): {idx_path}"
            )
    doc_msha = raw_msha256 if raw_msha256 is not None else raw_mlegacy
    if doc_msha is None or doc_msha.strip().lower() != manifest_sha:
        return None, None

    eligible = doc.get("eligible")
    if not isinstance(eligible, list) or len(eligible) == 0 or len(eligible) == num_manifest_clips:
        return None, None
    if any(isinstance(x, bool) or not isinstance(x, int) for x in eligible):
        raise ValueError(f"source_core_index 'eligible' must be a non-empty list of ints: {idx_path}")
    if len(eligible) > num_manifest_clips:
        raise ValueError(
            f"source_core_index eligible count ({len(eligible)}) exceeds manifest clip count ({num_manifest_clips}): {idx_path}"
        )
    if any(x < 0 or x >= num_manifest_clips for x in eligible):
        raise ValueError(
            f"source_core_index 'eligible' contains indices outside [0, {num_manifest_clips}): {idx_path}"
        )
    if any(b <= a for a, b in zip(eligible, eligible[1:])):
        raise ValueError(
            f"source_core_index 'eligible' subset must be strictly increasing without duplicates: {idx_path}"
        )
    elig_set = set(eligible)
    drop_ids = [i for i in range(num_manifest_clips) if i not in elig_set]
    return drop_ids, list(eligible)


def _resolve_core_eligible_drop_ids(
    resolved: ResolvedConfig,
    manifest_path: Path | str,
) -> tuple[list[int] | None, list[int] | None]:
    return _resolve_core_eligible_drop_ids_from_paths(
        manifest_path,
        resolved.source_core_index,
        core_sha256=resolved.source_core_sha256,
        terrain_enabled=resolved.terrain_enabled,
        sampler_fallback=resolved.sampler_fallback,
    )


def _resolve_manifest_blacklist_context(
    manifest_path: Path | str | None,
    *,
    core_index_path: Path | str | None,
    core_sha256: str | None = None,
    terrain_enabled: bool = False,
    sampler_fallback: bool = False,
) -> tuple[list[str] | None, list[int] | None, list[int] | None]:
    """Return ``(effective_names, effective_source_ids, eligible_subset)`` aligned to active packed rows."""
    names = _extract_manifest_clip_names(manifest_path)
    src_ids = _extract_manifest_clip_ids(manifest_path)
    if manifest_path is None:
        return names, src_ids, None
    _, eligible_subset = _resolve_core_eligible_drop_ids_from_paths(
        manifest_path,
        core_index_path,
        core_sha256=core_sha256,
        terrain_enabled=terrain_enabled,
        sampler_fallback=sampler_fallback,
    )
    if eligible_subset is not None:
        if names is not None:
            names = [names[i] for i in eligible_subset]
        if src_ids is not None:
            src_ids = [src_ids[i] for i in eligible_subset]
    return names, src_ids, eligible_subset


def _prepare_auto_settle_clips(
    resolved: ResolvedConfig,
    assets: AssetSpec,
) -> tuple[np.ndarray, list[int]] | None:
    """Build exact-FK static standing settle clips when ``settle_window_dr`` requests auto-append (``clip_start < 0``)."""
    if resolved.terrain_enabled:
        return None
    hdr_raw = resolved.raw_config.get("env", {}).get("hardware_dr")
    if not isinstance(hdr_raw, Mapping) or hdr_raw.get("enabled") is False:
        return None
    sw_raw = hdr_raw.get("settle_window_dr")
    if not isinstance(sw_raw, Mapping) or sw_raw.get("enabled") is False:
        return None
    if float(sw_raw.get("prob", 0.0)) <= 0.0:
        return None
    if int(sw_raw.get("clip_start", -1)) >= 0 or int(sw_raw.get("clip_count", 0)) <= 0:
        return None

    from flashmimic.data.kinematics import load_kinematics_model
    from .hardware_dr import build_static_settle_clips

    m_host = load_kinematics_model(resolved.robot_spec)
    return build_static_settle_clips(m_host, resolved.robot_spec, num_frames=200)


def _resolve_assets_motion(
    resolved: ResolvedConfig,
    assets: AssetSpec,
    device: str,
    *,
    tail_ref: np.ndarray | None = None,
    tail_lengths: Sequence[int] | None = None,
) -> tuple[Any, np.ndarray, Sequence[int] | None]:
    import torch

    from .motion import load_npz_manifest_tensor, load_store_tensor

    target_dev = torch.device(device)
    use_cpu_pinned = resolved.motion_table_storage == "cpu_pinned" and target_dev.type == "cuda"
    load_device = torch.device("cpu") if use_cpu_pinned else target_dev
    eligible_subset: list[int] | None = None
    if assets.motion_ref is not None and assets.motion_ends is not None:
        raw_ref = assets.motion_ref
        if raw_ref.device == load_device and raw_ref.dtype == torch.float32 and raw_ref.is_contiguous():
            ref = raw_ref
        else:
            ref = raw_ref.to(device=load_device, dtype=torch.float32).contiguous()
        ends = np.asarray(assets.motion_ends, dtype=np.int64)
        if tail_ref is not None and tail_lengths is not None:
            tail_t = torch.from_numpy(np.ascontiguousarray(tail_ref, dtype=np.float32)).to(device=load_device)
            ref = torch.cat((ref, tail_t), dim=0).contiguous()
            ends = np.concatenate((ends, int(ends[-1]) + np.cumsum([int(x) for x in tail_lengths], dtype=np.int64)))
    elif assets.motion_manifest_path is not None:
        drop_ids, eligible_subset = _resolve_core_eligible_drop_ids(resolved, assets.motion_manifest_path)
        has_mmap_sidecar = (
            assets.motion_store_dir is not None
            and (Path(assets.motion_store_dir).expanduser() / "metadata.json").is_file()
        )
        if has_mmap_sidecar:
            # Leave host tables unpinned here; Engine owns in-place cudaHostRegister(Mapped)
            # so a single 42.49 GiB host buffer is allocated and registered once.
            ref, ends = load_store_tensor(
                assets.motion_store_dir,
                assets.motion_manifest_path,
                spec=resolved.robot_spec,
                device=load_device,
                exclude_clip_ids=drop_ids,
                tail_ref=tail_ref,
                tail_lengths=tail_lengths,
            )
        else:
            ref, ends = load_npz_manifest_tensor(
                assets.motion_manifest_path,
                spec=resolved.robot_spec,
                device=load_device,
                exclude_clip_ids=drop_ids,
                tail_ref=tail_ref,
                tail_lengths=tail_lengths,
            )
    else:
        raise ValueError(
            "World factory requires (motion_ref, motion_ends) or motion_manifest_path"
        )
    # Extract & cross-check clip-ID order on BOTH tensor and store asset entry paths.
    manifest_ids = _extract_manifest_clip_ids(assets.motion_manifest_path) if assets.motion_manifest_path is not None else None
    if manifest_ids is not None and eligible_subset is not None:
        manifest_ids = [manifest_ids[i] for i in eligible_subset]
    explicit_ids = [int(x) for x in assets.corpus_clip_ids] if assets.corpus_clip_ids is not None else None
    if explicit_ids is not None and manifest_ids is not None and explicit_ids != manifest_ids:
        raise ValueError(
            "Conflicting clip-ID order between assets.corpus_clip_ids and assets.motion_manifest_path"
        )
    clip_ids = explicit_ids if explicit_ids is not None else manifest_ids
    return ref, ends, clip_ids


def _validate_terrain_assets(resolved: ResolvedConfig, assets: AssetSpec, ref: Any, ends: np.ndarray) -> None:
    """Validate motion ends, terrain split, TerrainPack slots/device & real terrain_sampler BEFORE backend/capture."""
    from .motion import FlatTerrainMixedSampling, Sampling

    if ends.ndim != 1 or len(ends) == 0 or int(ends[0]) <= 0 or any(int(b) <= int(a) for a, b in zip(ends, ends[1:])):
        raise ValueError(f"motion_ends must be a non-empty 1D strictly increasing array, got {ends!r}")
    if int(ends[-1]) != int(ref.shape[0]):
        raise ValueError(f"motion_ends[-1]={int(ends[-1])} != motion_ref rows {int(ref.shape[0])}")
    if not resolved.terrain_enabled:
        return
    fc, ff = assets.flat_clip_count, assets.flat_total_frames
    if isinstance(fc, bool) or not isinstance(fc, int) or not (0 < fc < len(ends)):
        raise ValueError(f"flat_clip_count must satisfy 0 < flat_clip_count < total_clips ({len(ends)}), got {fc!r}")
    expected_ff = int(ends[fc - 1])
    if isinstance(ff, bool) or not isinstance(ff, int) or ff != expected_ff or not (0 < ff < int(ends[-1])):
        raise ValueError(
            f"flat_total_frames ({ff!r}) must equal ends[flat_clip_count - 1] ({expected_ff}) and < total_frames ({int(ends[-1])})"
        )
    ts = assets.terrain_sampler
    if not isinstance(ts, Sampling) or isinstance(ts, FlatTerrainMixedSampling):
        raise ValueError(f"assets.terrain_sampler must be a real Sampling/SourceBalancedCriticalSampling instance, got {type(ts).__name__!r}")
    for req_t in ("base", "ids", "begin", "sizes"):
        if not hasattr(ts, req_t):
            raise ValueError(f"terrain_sampler missing required Sampling tensor {req_t!r}")
    exp_terr_ends = ends[fc:] - ff
    exp_terr_base = np.r_[0, exp_terr_ends[:-1]]
    exp_terr_lens = np.diff(np.r_[0, exp_terr_ends])
    ts_base = ts.base.detach().cpu().numpy().astype(np.int64)
    if ts_base.shape != exp_terr_base.shape or not np.array_equal(ts_base, exp_terr_base):
        raise ValueError(f"terrain_sampler clip start frames {ts_base.tolist()} != expected {exp_terr_base.tolist()} (ends={exp_terr_ends.tolist()})")
    ts_ids = ts.ids.detach().cpu().numpy().astype(np.int64)
    ts_begin = ts.begin.detach().cpu().numpy().astype(np.int64)
    ts_sizes = ts.sizes.detach().cpu().numpy().astype(np.int64)
    if len(ts_ids) != len(ts_begin) or len(ts_ids) != len(ts_sizes) or np.any((ts_ids < 0) | (ts_ids >= len(exp_terr_ends))):
        raise ValueError("terrain_sampler bin metadata (ids/begin/sizes) shape or clip range mismatch")
    for ci, exp_len in enumerate(exp_terr_lens):
        m = ts_ids == ci
        if not np.any(m) or int(ts_sizes[m].sum()) != int(exp_len) or int((ts_begin[m] + ts_sizes[m]).max()) != int(exp_len):
            raise ValueError(f"terrain_sampler clip {ci} frame span != expected length {int(exp_len)} (expected terrain ends={exp_terr_ends.tolist()})")
    if hasattr(ts, "device") and ts.device != ref.device:
        raise ValueError(f"terrain_sampler device ({ts.device}) != motion_ref device ({ref.device})")

    pack = assets.terrain_pack
    req_attrs = ("num_slots", "clip_to_row", "table_pos", "table_quat", "table_rot", "table_half", "table_rbound", "table_active")
    missing_attrs = [a for a in req_attrs if not hasattr(pack, a)]
    if missing_attrs:
        raise ValueError(f"assets.terrain_pack missing required TerrainPack attributes: {missing_attrs}")
    if isinstance(pack.num_slots, bool) or int(pack.num_slots) != resolved.terrain_box_slots:
        raise ValueError(
            f"assets.terrain_pack.num_slots ({pack.num_slots!r}) != resolved.terrain_box_slots ({resolved.terrain_box_slots})"
        )
    c2r, tpos, tact = pack.clip_to_row, pack.table_pos, pack.table_active
    if not hasattr(c2r, "shape") or not hasattr(tpos, "shape") or tpos.ndim != 3 or int(tpos.shape[1]) != resolved.terrain_box_slots:
        raise ValueError(f"assets.terrain_pack.table_pos shape {getattr(tpos, 'shape', None)!r} incompatible with slots={resolved.terrain_box_slots}")
    if not hasattr(tact, "shape") or tuple(tact.shape) != (int(tpos.shape[0]), resolved.terrain_box_slots):
        raise ValueError(f"assets.terrain_pack.table_active shape {getattr(tact, 'shape', None)!r} incompatible with table_pos")
    if int(c2r.numel()) != len(ends):
        raise ValueError(f"assets.terrain_pack.clip_to_row length ({int(c2r.numel())}) != total_clips ({len(ends)})")
    if int(c2r.min().item()) < 0 or int(c2r.max().item()) >= int(tpos.shape[0]):
        raise ValueError(f"assets.terrain_pack.clip_to_row indices out of range [0, {int(tpos.shape[0])})")
    if c2r.device != ref.device or tpos.device != ref.device or tact.device != ref.device:
        raise ValueError(f"assets.terrain_pack device ({c2r.device}/{tpos.device}/{tact.device}) != motion_ref device ({ref.device})")


def _resolve_configured_exclusions(
    resolved: ResolvedConfig,
    *,
    corpus_clip_ids: Sequence[int] | None = None,
    manifest_clip_names: Sequence[str] | None = None,
    eligible_source_ids: Sequence[int] | None = None,
    num_clips: int | None = None,
) -> tuple[set[int], str | None]:
    from flashmimic.config import resolve_config_path as _resolve_cfg_path
    from .motion import resolve_clip_blacklist

    cfg = resolved.raw_config
    fm, mp = cfg.get("flashmimic") or {}, cfg.get("env", {}).get("commands", {}).get("motion", {}).get("params", {})
    raw_packed = mp["exclude_clip_ids"] if mp.get("exclude_clip_ids") is not None else fm.get("exclude_clip_ids")
    excl: set[int] = set()
    for item in (raw_packed or ()):
        if isinstance(item, bool) or not isinstance(item, int):
            raise TypeError(f"exclude_clip_ids entries must be strict ints, got {item!r}")
        excl.add(item)
    raw_src = mp["exclude_source_clip_ids"] if mp.get("exclude_source_clip_ids") is not None else fm.get("exclude_source_clip_ids")
    if raw_src:
        if corpus_clip_ids is None:
            raise ValueError("exclude_source_clip_ids requires corpus_clip_ids binding")
        src_map = {int(s): i for i, s in enumerate(corpus_clip_ids)}
        if len(src_map) != len(corpus_clip_ids):
            raise ValueError("Duplicate source_clip_id in corpus_clip_ids")
        for sid in raw_src:
            if isinstance(sid, bool) or not isinstance(sid, int):
                raise TypeError(f"exclude_source_clip_ids entries must be strict ints, got {sid!r}")
            if sid in src_map:
                excl.add(src_map[sid])
    bl_path = mp.get("clip_blacklist_path") or fm.get("clip_blacklist_path")
    bl_sha: str | None = None
    if bl_path:
        resolved_bl = _resolve_cfg_path(bl_path).expanduser().resolve()
        bl_excl, bl_sha = resolve_clip_blacklist(
            resolved_bl,
            expected_sha256=mp.get("clip_blacklist_sha256") or fm.get("clip_blacklist_sha256"),
            manifest_clip_names=manifest_clip_names,
            manifest_source_ids=corpus_clip_ids,
            eligible_source_ids=eligible_source_ids,
            num_clips=num_clips,
            require_manifest_names=num_clips is not None,
        )
        excl |= bl_excl
    if num_clips is not None and any(c < 0 or c >= int(num_clips) for c in excl):
        raise ValueError(f"Excluded clip indices out of range [0, {int(num_clips)})")
    return excl, bl_sha


def _configured_exclusions(
    resolved: ResolvedConfig,
    *,
    corpus_clip_ids: Sequence[int] | None = None,
    manifest_clip_names: Sequence[str] | None = None,
    num_clips: int | None = None,
) -> set[int]:
    excl, _ = _resolve_configured_exclusions(
        resolved,
        corpus_clip_ids=corpus_clip_ids,
        manifest_clip_names=manifest_clip_names,
        num_clips=num_clips,
    )
    return excl


def _verify_sampler_instance(resolved: ResolvedConfig, sampler: Any, *, core_meta: Mapping[str, Any] | None = None, verified_exclusions: frozenset[int] | set[int] | None = None) -> None:
    """Verify instantiated sampler class, mode, exact verified core mapping, terrain sub-sampler & knots."""
    from .motion import FlatTerrainMixedSampling, Sampling

    sc = resolved.schedule_config
    if sampler is None:
        raise RuntimeError(f"world.sampler is None; expected {resolved.effective_sampler!r}")
    if type(sampler).__name__ != resolved.effective_sampler:
        raise RuntimeError(f"Sampler mismatch: expected {resolved.effective_sampler!r}, got {type(sampler).__name__!r}")

    meta_src = core_meta if core_meta is not None else resolved.core_index_meta

    def _check_proto(proto_s: Any, label: str) -> None:
        act_mode = getattr(proto_s, "schedule_mode", None)
        if sc.sampler_schedule_mode is not None and act_mode != sc.sampler_schedule_mode:
            raise RuntimeError(f"{label} schedule_mode={act_mode!r} != schedule {sc.sampler_schedule_mode!r}")
        if not isinstance(meta_src, Mapping) or "core_positions" not in meta_src:
            raise RuntimeError(f"{label} lacks verified core_index_meta; refusing unverified core sampler")
        v_excl = verified_exclusions if verified_exclusions is not None else (meta_src.get("verified_exclusions") if isinstance(meta_src, Mapping) else None)
        excl = {int(c) for c in v_excl} if v_excl is not None else ({int(c) for c in getattr(proto_s, "_verified_exclusions")} if hasattr(proto_s, "_verified_exclusions") else _configured_exclusions(resolved))
        expected_core = [int(p) for p in meta_src["core_positions"] if int(p) not in excl]
        actual_core = getattr(proto_s, "_core_list", None)
        if not isinstance(actual_core, list) or [int(x) for x in actual_core] != expected_core:
            raise RuntimeError(f"{label} _core_list={actual_core!r} != verified core positions {expected_core!r}")
        core_t = getattr(proto_s, "core_clips", None)
        if core_t is not None and hasattr(core_t, "detach"):
            if [int(x) for x in core_t.detach().cpu().tolist()] != expected_core:
                raise RuntimeError(f"{label} core_clips tensor disagrees with verified core positions {expected_core!r}")
        lengths_arr = getattr(proto_s, "_lengths_arr", None)
        if lengths_arr is not None:
            elig_n = int(meta_src["eligible_count"])
            tail_ok = len(lengths_arr) >= elig_n and all(c in excl for c in range(elig_n, len(lengths_arr)))
            if not tail_ok:
                raise RuntimeError(
                    f"{label} corpus clip count ({len(lengths_arr)}) != verified eligible count ({elig_n})"
                )

    if resolved.effective_sampler == "PrototypeCriticalSampling":
        _check_proto(sampler, "PrototypeCriticalSampling")
    elif resolved.effective_sampler == "FlatTerrainMixedSampling":
        flat_s = getattr(sampler, "flat_sampler", None)
        expected_flat = (
            "PrototypeCriticalSampling"
            if (resolved.source_core_index is not None and not resolved.sampler_fallback)
            else "Sampling"
        )
        if flat_s is None or type(flat_s).__name__ != expected_flat:
            raise RuntimeError(f"FlatTerrainMixedSampling flat_sampler mismatch: expected {expected_flat!r}, got {None if flat_s is None else type(flat_s).__name__!r}")
        if expected_flat == "PrototypeCriticalSampling":
            _check_proto(flat_s, "FlatTerrainMixedSampling inner flat_sampler")
        terr_s = getattr(sampler, "terrain_sampler", None)
        if not isinstance(terr_s, Sampling) or isinstance(terr_s, FlatTerrainMixedSampling):
            raise RuntimeError(f"FlatTerrainMixedSampling terrain_sampler must be a real Sampling instance, got {type(terr_s).__name__!r}")
        if sc.terrain_prob_knots is not None and getattr(sampler, "prob_knots", None) != sc.terrain_prob_knots:
            raise RuntimeError(f"FlatTerrainMixedSampling prob_knots={getattr(sampler, 'prob_knots', None)!r} != schedule {sc.terrain_prob_knots!r}")


def _build_verified_sampler(
    resolved: ResolvedConfig,
    ref: Any,
    ends: np.ndarray,
    assets: AssetSpec,
    *,
    corpus_clip_ids: Sequence[int] | None = None,
    device: str | None = None,
    tail_excluded_clips: Sequence[int] | set[int] | None = None,
) -> tuple[Any, dict[str, Any] | None]:
    from .motion import FlatTerrainMixedSampling, PrototypeCriticalSampling, Sampling

    tail_excl = {int(c) for c in (tail_excluded_clips or ())}
    base_num_clips = len(ends) - len(tail_excl)
    if tail_excl and tail_excl != set(range(base_num_clips, len(ends))):
        raise ValueError(
            f"tail_excluded_clips must be contiguous tail [{base_num_clips}, {len(ends)}), got {sorted(tail_excl)}"
        )

    expected_active = (resolved.raw_config.get("flashmimic") or {}).get("expected_active_clips")
    if expected_active is not None and (isinstance(expected_active, bool) or not isinstance(expected_active, int) or expected_active <= 0):
        raise ValueError(f"flashmimic.expected_active_clips must be positive int, got {expected_active!r}")
    frozen_mode = resolved.schedule_config.sampler_schedule_mode or "standard"
    rewind = (resolved.raw_config.get("flashmimic") or {}).get("crit_rewind_range")
    # Use the exact same manifest+eligible projection helper as validate_training_config so preflight & launch never diverge.
    manifest_names, _, eligible_subset = _resolve_manifest_blacklist_context(
        assets.motion_manifest_path,
        core_index_path=resolved.source_core_index,
        core_sha256=resolved.source_core_sha256,
        terrain_enabled=resolved.terrain_enabled,
        sampler_fallback=resolved.sampler_fallback,
    )
    if eligible_subset is not None and len(eligible_subset) != base_num_clips:
        manifest_names = _extract_manifest_clip_names(assets.motion_manifest_path)
        eligible_subset = None
    manifest_sha256: str | None = None
    if assets.motion_manifest_path is not None:
        mpath = Path(assets.motion_manifest_path).expanduser()
        if mpath.is_file():
            manifest_sha256 = hashlib.sha256(mpath.read_bytes()).hexdigest()

    def _warn_core_blacklist_mismatch(core_meta: Mapping[str, Any] | None, bound_bl_sha: str | None) -> None:
        if not isinstance(core_meta, Mapping):
            return
        req_bl_sha = core_meta.get("blacklist_sha256")
        if req_bl_sha is not None and bound_bl_sha is not None and bound_bl_sha != req_bl_sha:
            warnings.warn(
                f"Runtime clip_blacklist_path SHA-256 ({bound_bl_sha[:12]}...) differs from "
                f"source_core_index blacklist_sha256 ({req_bl_sha[:12]}...); "
                "excluded clips will be filtered from the prototype core.",
                UserWarning,
                stacklevel=2,
            )

    fm_meta = resolved.raw_config.get("flashmimic") or {}
    sampler_kw: dict[str, Any] = {}
    for fm_k, kw_k in (
        ("sampler_fail_prior", "fail_prior"),
        ("sampler_visit_prior", "visit_prior"),
        ("sampler_fail_mix", "fail_mix"),
        ("sampler_base_rewind", "base_rewind"),
        ("sampler_fail_decay", "fail_decay"),
    ):
        if fm_meta.get(fm_k) is not None:
            sampler_kw[kw_k] = fm_meta[fm_k]
    if resolved.effective_sampler == "FlatTerrainMixedSampling":
        assert assets.flat_clip_count is not None and assets.flat_total_frames is not None
        flat_ends, flat_ref = ends[: assets.flat_clip_count], ref[: assets.flat_total_frames]
        flat_clip_ids = (
            None
            if corpus_clip_ids is None
            else (list(corpus_clip_ids) if len(corpus_clip_ids) == assets.flat_clip_count else list(corpus_clip_ids)[: assets.flat_clip_count])
        )
        flat_clip_names = (
            None
            if manifest_names is None
            else (list(manifest_names) if len(manifest_names) == assets.flat_clip_count else list(manifest_names)[: assets.flat_clip_count])
        )
        excl_set, bl_sha = _resolve_configured_exclusions(
            resolved,
            corpus_clip_ids=flat_clip_ids,
            manifest_clip_names=flat_clip_names,
            eligible_source_ids=eligible_subset,
            num_clips=len(flat_ends),
        )
        excl_arg = excl_set or None
        meta: dict[str, Any] | None = None
        if resolved.source_core_index is not None and not resolved.sampler_fallback:
            meta = validate_core_index_file(
                resolved.source_core_index,
                expected_sha256=resolved.source_core_sha256,
                expected_num_clips=len(flat_ends),
                expected_clip_ids=flat_clip_ids,
                expected_clip_names=flat_clip_names,
                expected_manifest_sha256=manifest_sha256 if len(flat_ends) == len(ends) else None,
            )
            _warn_core_blacklist_mismatch(meta, bl_sha)
            flat_sampler = PrototypeCriticalSampling(
                flat_ref, flat_ends, resolved.source_core_index, resolved.num_envs,
                core_sha256=resolved.source_core_sha256, schedule_mode=frozen_mode, rewind=rewind, excluded_clips=excl_arg,
                device=device, **sampler_kw,
            )
        else:
            flat_sampler = Sampling(flat_ref, flat_ends, excluded_clips=excl_arg, device=device, **sampler_kw)
        if expected_active is not None and flat_sampler.num_active_clips != expected_active:
            raise ValueError(
                f"Active flat clip count {flat_sampler.num_active_clips} != expected_active_clips={expected_active}"
            )
        built = FlatTerrainMixedSampling(
            flat_sampler, assets.terrain_sampler,
            flat_clip_count=assets.flat_clip_count, flat_total_frames=assets.flat_total_frames,
            terrain_prob_knots=resolved.schedule_config.terrain_prob_knots,
        )
        if isinstance(meta, dict):
            meta["verified_exclusions"] = sorted(excl_set)
        if hasattr(flat_sampler, "excluded_clip_set"):
            flat_sampler._verified_exclusions = frozenset(excl_set)
        _verify_sampler_instance(resolved, built, core_meta=meta, verified_exclusions=excl_set)
        return built, meta
    excl_set, bl_sha = _resolve_configured_exclusions(
        resolved,
        corpus_clip_ids=corpus_clip_ids,
        manifest_clip_names=manifest_names,
        eligible_source_ids=eligible_subset,
        num_clips=base_num_clips,
    )
    excl_set = excl_set | tail_excl
    excl_arg = excl_set or None
    if resolved.effective_sampler == "PrototypeCriticalSampling":
        assert resolved.source_core_index is not None
        meta = validate_core_index_file(
            resolved.source_core_index,
            expected_sha256=resolved.source_core_sha256,
            expected_num_clips=base_num_clips,
            expected_clip_ids=corpus_clip_ids,
            expected_clip_names=manifest_names,
            expected_manifest_sha256=manifest_sha256,
        )
        _warn_core_blacklist_mismatch(meta, bl_sha)
        built = PrototypeCriticalSampling(
            ref, ends, resolved.source_core_index, resolved.num_envs,
            core_sha256=resolved.source_core_sha256, schedule_mode=frozen_mode, rewind=rewind, excluded_clips=excl_arg,
            device=device, **sampler_kw,
        )
        if expected_active is not None and built.num_active_clips != expected_active:
            raise ValueError(f"Active clip count {built.num_active_clips} != expected_active_clips={expected_active}")
        if isinstance(meta, dict):
            meta["verified_exclusions"] = sorted(excl_set)
        built._verified_exclusions = frozenset(excl_set)
        _verify_sampler_instance(resolved, built, core_meta=meta, verified_exclusions=excl_set)
        return built, meta
    if resolved.effective_sampler != "Sampling":
        raise ValueError(f"Unsupported effective_sampler for world construction: {resolved.effective_sampler!r}")
    built_s = Sampling(ref, ends, excluded_clips=excl_arg, device=device, **sampler_kw)
    if expected_active is not None and built_s.num_active_clips != expected_active:
        raise ValueError(f"Active clip count {built_s.num_active_clips} != expected_active_clips={expected_active}")
    return built_s, None


def _verify_world_delay_before_capture(resolved: ResolvedConfig, world: Any) -> None:
    sc = resolved.schedule_config
    if (sc.control_delay_prob_end > 0.0 or sc.control_delay_ramp is not None) and getattr(world, "delay_prob_t", None) is None:
        raise RuntimeError("Control-delay schedule is active, but world.delay_prob_t is None (delay buffers were not allocated before capture).")


def _resolve_terrain_pack_asset(
    resolved: ResolvedConfig,
    assets: AssetSpec,
    ref: Any,
    ends: np.ndarray,
    device: str,
) -> AssetSpec:
    """Hydrate a file-backed ``--terrain-pack <path.npz>`` into ``TerrainPack`` + ``SourceBalancedCriticalSampling``."""
    if not resolved.terrain_enabled or not isinstance(assets.terrain_pack, (str, Path)):
        return assets

    from flashmimic.tasks.analytical_terrain import AnalyticalTerrainTable, TerrainPack
    from .motion import SourceBalancedCriticalSampling

    pack_path = Path(assets.terrain_pack).expanduser().resolve()
    table = AnalyticalTerrainTable.load(pack_path)
    with np.load(pack_path, allow_pickle=False) as arc:
        raw_fc = int(np.asarray(arc["flat_clip_count"]).item()) if "flat_clip_count" in arc else None
        raw_c2r = np.asarray(arc["clip_to_row"], dtype=np.int32) if "clip_to_row" in arc else None
        raw_fams = np.asarray(arc["source_families"], dtype=np.int64) if "source_families" in arc else None
        floor_z = float(np.asarray(arc["floor_z"]).item()) if "floor_z" in arc else 0.0

    if assets.flat_clip_count is not None:
        flat_clip_count = int(assets.flat_clip_count)
    elif raw_fc is not None:
        flat_clip_count = raw_fc
    elif 0 < table.num_clips < len(ends):
        flat_clip_count = int(len(ends) - table.num_clips)
    else:
        raise ValueError(
            f"Cannot infer flat_clip_count from terrain pack {pack_path} "
            f"(table clips={table.num_clips}, corpus clips={len(ends)}); "
            "include 'flat_clip_count' in the terrain pack .npz or pass AssetSpec(flat_clip_count=...)."
        )
    if not (0 < flat_clip_count < len(ends)):
        raise ValueError(
            f"Resolved flat_clip_count={flat_clip_count} out of range (0, {len(ends)}) for terrain pack {pack_path}"
        )
    flat_total_frames = (
        int(assets.flat_total_frames)
        if assets.flat_total_frames is not None
        else int(ends[flat_clip_count - 1])
    )
    if raw_c2r is not None:
        pack = TerrainPack.from_table(table, clip_to_row=raw_c2r, device=device, floor_z=floor_z)
    else:
        pack = TerrainPack.for_mixed_corpus(flat_clip_count, table, device=device, floor_z=floor_z)

    terr_sampler = assets.terrain_sampler
    if terr_sampler is None:
        terr_ref = ref[flat_total_frames:]
        terr_ends = ends[flat_clip_count:] - flat_total_frames
        terr_sampler = SourceBalancedCriticalSampling(
            terr_ref,
            terr_ends,
            resolved.num_envs,
            family_ids=raw_fams,
            device=device,
        )

    return replace(
        assets,
        terrain_pack=pack,
        terrain_sampler=terr_sampler,
        flat_clip_count=flat_clip_count,
        flat_total_frames=flat_total_frames,
    )


def _verify_hardware_dr_invariants(world: Any) -> None:
    """Fail-closed live device verification of active hardware_dr invariants."""
    hdr = getattr(world, "hardware_dr", None)
    if hdr is None:
        return
    import torch

    if hdr.kp_scale is not None or hdr.has_sea:
        gp = hdr._to_torch(world.m.actuator_gainprm)[:, :, 0]
        bp = -hdr._to_torch(world.m.actuator_biasprm)[:, :, 1]
        if not bool(torch.allclose(gp, bp, atol=1e-4)):
            raise RuntimeError("hardware_dr invariant violated: actuator_gainprm[:, :, 0] != -actuator_biasprm[:, :, 1]")
    tl_cfg = hdr.cfg.torso_load_dr
    if tl_cfg is not None and tl_cfg.replace_base_mass_scale and hdr.torso_load_body_id is not None:
        bm_live = hdr._to_torch(world.m.body_mass)[:, hdr.torso_load_body_id]
        nom_m = float(hdr._m_host.body_mass[hdr.torso_load_body_id])
        live_lo, live_hi = float(bm_live.min().item()), float(bm_live.max().item())
        if live_lo < nom_m + float(tl_cfg.min_kg) - 0.05 or live_hi > nom_m + float(tl_cfg.max_kg) + 0.05:
            raise RuntimeError(
                f"Single-layer torso mass invariant violated: live=[{live_lo:.3f}, {live_hi:.3f}] kg vs "
                f"expected [{nom_m + tl_cfg.min_kg:.3f}, {nom_m + tl_cfg.max_kg:.3f}] kg"
            )
    if (
        tl_cfg is not None
        and tl_cfg.replace_base_com_x
        and tl_cfg.com_x_range is not None
        and hdr.torso_load_body_id is not None
    ):
        ip_live = hdr._to_torch(world.m.body_ipos)[:, hdr.torso_load_body_id, 0]
        nom_x = float(hdr._m_host.body_ipos[hdr.torso_load_body_id, 0])
        dx_lo = float(ip_live.min().item()) - nom_x
        dx_hi = float(ip_live.max().item()) - nom_x
        if dx_lo < float(tl_cfg.com_x_range[0]) - 5e-4 or dx_hi > float(tl_cfg.com_x_range[1]) + 5e-4:
            raise RuntimeError(
                f"Single-layer torso CoM-X invariant violated: dx=[{dx_lo:.5f}, {dx_hi:.5f}] m vs "
                f"expected [{tl_cfg.com_x_range[0]:.5f}, {tl_cfg.com_x_range[1]:.5f}] m"
            )


def _apply_runtime_settle_window(
    run_cfg: dict[str, Any], orig_n_clips: int, settle_count: int
) -> dict[str, Any]:
    out = deepcopy(run_cfg)
    sw = out.get("env", {}).get("hardware_dr", {}).get("settle_window_dr")
    if isinstance(sw, dict):
        sw["clip_start"] = int(orig_n_clips)
        sw["clip_count"] = int(settle_count)
    return out


def build_native_world_factory(assets: AssetSpec) -> Callable[[ResolvedConfig], tuple[Any, Any, Callable[[], None] | None]]:
    """Default factory assembling native ``motion`` + ``sim.model`` + ``TrainingEngine`` + ``capture()``."""

    def _factory(resolved: ResolvedConfig) -> tuple[Any, Any, Callable[[], None] | None]:
        import torch

        _validate_assets_before_world(resolved, assets)
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        settle_bundle = _prepare_auto_settle_clips(resolved, assets)
        tail_ref = settle_bundle[0] if settle_bundle is not None else None
        tail_lens = settle_bundle[1] if settle_bundle is not None else None
        t_load0 = time.perf_counter()
        ref, ends, clip_ids = _resolve_assets_motion(
            resolved, assets, device, tail_ref=tail_ref, tail_lengths=tail_lens
        )
        motion_load_s = time.perf_counter() - t_load0
        integrity_mode = "in_memory" if (assets.motion_ref is not None and assets.motion_ends is not None) else "header_only"
        eff_assets = _resolve_terrain_pack_asset(resolved, assets, ref, ends, device)
        _validate_terrain_assets(resolved, eff_assets, ref, ends)
        tail_excl: set[int] = set()
        runtime_cfg = resolved.raw_config
        if tail_lens is not None:
            orig_n = len(ends) - len(tail_lens)
            tail_excl = set(range(orig_n, len(ends)))
            runtime_cfg = _apply_runtime_settle_window(runtime_cfg, orig_n, len(tail_lens))
        sampler, core_meta = _build_verified_sampler(
            resolved, ref, ends, eff_assets, corpus_clip_ids=clip_ids, device=device, tail_excluded_clips=tail_excl
        )

        from .sim import TrainingEngine, model

        xml = eff_assets.xml_path
        if xml is None:
            from flashmimic.assets.scene import materialize_scene

            xml = materialize_scene(robot=resolved.robot_spec.name, terrain_box_slots=0)
        act_cfg = runtime_cfg["env"]["actions"]["joint_pos"]
        fm_cfg = runtime_cfg.get("flashmimic") or {}
        m, drive = model(
            xml, act_cfg, trim=eff_assets.trim, noslip=eff_assets.noslip,
            terrain_box_slots=resolved.terrain_box_slots, spec=resolved.robot_spec,
            disable_sensors=bool(fm_cfg.get("disable_sensors", False)),
            prune_self_collision=bool(fm_cfg.get("prune_self_collision", False)),
        )
        world = TrainingEngine(
            m, drive, ref, ends, runtime_cfg,
            fast_env=resolved.fast_env, terrain_pack=eff_assets.terrain_pack, sampler=sampler,
            spec=resolved.robot_spec, device=device,
        )
        world._flashmimic_motion_load_s = motion_load_s
        world._flashmimic_integrity_mode = integrity_mode
        try:
            _verify_world_delay_before_capture(resolved, world)
            _verify_hardware_dr_invariants(world)
            _verify_sampler_instance(resolved, getattr(world, "sampler", None), core_meta=core_meta)
            graph = world.capture() if eff_assets.use_cuda_graph else _EagerStepProxy(world)
        except Exception:
            world.close()
            raise
        return world, graph, world.close

    return _factory


def build_direct_world_factory(assets: AssetSpec) -> Callable[[ResolvedConfig], tuple[Any, Any, Callable[[], None] | None]]:
    """Default factory assembling ``FlashMimicDirectEnv`` with pre-capture verification & safe cleanup."""

    def _factory(resolved: ResolvedConfig) -> tuple[Any, Any, Callable[[], None] | None]:
        import torch

        _validate_assets_before_world(resolved, assets)
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        settle_bundle = _prepare_auto_settle_clips(resolved, assets)
        tail_ref = settle_bundle[0] if settle_bundle is not None else None
        tail_lens = settle_bundle[1] if settle_bundle is not None else None
        t_load0 = time.perf_counter()
        ref, ends, clip_ids = _resolve_assets_motion(
            resolved, assets, device, tail_ref=tail_ref, tail_lengths=tail_lens
        )
        motion_load_s = time.perf_counter() - t_load0
        integrity_mode = "in_memory" if (assets.motion_ref is not None and assets.motion_ends is not None) else "header_only"
        eff_assets = _resolve_terrain_pack_asset(resolved, assets, ref, ends, device)
        _validate_terrain_assets(resolved, eff_assets, ref, ends)
        tail_excl: set[int] = set()
        runtime_cfg = resolved.raw_config
        if tail_lens is not None:
            orig_n = len(ends) - len(tail_lens)
            tail_excl = set(range(orig_n, len(ends)))
            runtime_cfg = _apply_runtime_settle_window(runtime_cfg, orig_n, len(tail_lens))
        sampler, core_meta = _build_verified_sampler(
            resolved, ref, ends, eff_assets, corpus_clip_ids=clip_ids, device=device, tail_excluded_clips=tail_excl
        )

        from . import unilab_direct as ud

        scene_obj: Any = None
        if eff_assets.xml_path is not None:
            scene_obj = ud.SceneCfg(model_file=str(eff_assets.xml_path))

        def _pre_capture(world: Any) -> None:
            _verify_world_delay_before_capture(resolved, world)
            _verify_hardware_dr_invariants(world)
            _verify_sampler_instance(resolved, getattr(world, "sampler", None), core_meta=core_meta)

        # Split create vs capture: make_direct_env runs with use_cuda_graph=False so world buffers &
        # sampler are ALWAYS verified before CUDA graph capture runs.
        fm_cfg = runtime_cfg.get("flashmimic") or {}
        cfg_kwargs: dict[str, Any] = dict(
            scene=scene_obj, robot=resolved.robot_spec.name, run_config=runtime_cfg,
            motion_ref=ref, motion_ends=ends,
            motion_store_dir=None if eff_assets.motion_store_dir is None else str(eff_assets.motion_store_dir),
            motion_manifest_path=None if eff_assets.motion_manifest_path is None else str(eff_assets.motion_manifest_path),
            fast_env=resolved.fast_env, terrain_pack=eff_assets.terrain_pack, terrain_box_slots=resolved.terrain_box_slots,
            trim=eff_assets.trim, noslip=eff_assets.noslip,
            disable_sensors=bool(fm_cfg.get("disable_sensors", False)),
            prune_self_collision=bool(fm_cfg.get("prune_self_collision", False)),
            seed=resolved.seed, use_cuda_graph=False, sampler=sampler,
        )
        cfg_fields = getattr(ud.FlashMimicDirectEnvCfg, "__dataclass_fields__", None)
        if cfg_fields is None or "pre_capture_check" in cfg_fields:
            cfg_kwargs["pre_capture_check"] = _pre_capture
        direct_env = ud.make_direct_env(ud.FlashMimicDirectEnvCfg(**cfg_kwargs), num_envs=resolved.num_envs, backend_type="mjwarp")
        direct_env.world._flashmimic_motion_load_s = motion_load_s
        direct_env.world._flashmimic_integrity_mode = integrity_mode
        try:
            _pre_capture(direct_env.world)
            if eff_assets.use_cuda_graph and hasattr(direct_env, "capture_step_graphs"):
                direct_env.capture_step_graphs()
            proxy = direct_env.as_step_graph_proxy()
        except Exception:
            direct_env.close()
            raise
        return direct_env.world, proxy, direct_env.close

    return _factory


def _seed_all_rngs(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


@dataclass
class RunResult:
    """Structured output returned by ``TrainingRunner.run`` (including live agent & artifact paths)."""

    manifest: dict[str, Any]
    clock: ClockSnapshot
    final_curriculum: CurriculumState
    curriculum_history: list[dict[str, Any]]
    swa_triggers: list[dict[str, Any]]
    swa_snapshots: list[dict[str, Any]]
    saved_artifacts: dict[str, str]
    log_rows: list[dict[str, Any]]
    warnings: tuple[str, ...]
    agent: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest": self.manifest,
            "clock": self.clock.to_dict(),
            "final_curriculum": self.final_curriculum.to_dict(),
            "curriculum_history": self.curriculum_history,
            "swa_triggers": self.swa_triggers,
            "swa_snapshots": self.swa_snapshots,
            "saved_artifacts": self.saved_artifacts,
            "log_rows": self.log_rows,
            "warnings": list(self.warnings),
        }


class TrainingRunner:
    """Public training loop wiring world/graph, ``FlashSAC``, and ``CurriculumScheduler``."""

    def __init__(
        self,
        resolved: ResolvedConfig,
        *,
        assets: AssetSpec | None = None,
        world: Any = None,
        graph: Any = None,
        agent: Any = None,
        scheduler: CurriculumScheduler | None = None,
        world_factory: Callable[[ResolvedConfig], Any] | None = None,
        agent_factory: Callable[[ResolvedConfig, Any, CurriculumScheduler], Any] | None = None,
        clock_fn: Callable[[], float] = time.perf_counter,
        sync_fn: Callable[[], None] | None = None,
        prefill_to_learning_starts: bool = True,
        graph_warmup_steps: int = 0,
        log_interval_env_steps: int = 50,
        collapse_min_env_steps: int = 200,
        collapse_min_mean_length: float = 2.0, max_zero_progress_calls: int = 1024, max_actor_skip_streak: int | None = 200,
        on_log: Callable[[dict[str, Any]], None] | None = None,
        on_start: Callable[[dict[str, Any]], None] | None = None,
        on_swa_snapshot: Callable[[dict[str, Any], Any], Any] | None = None,
    ) -> None:
        if resolved.core_index_status == "missing_unverified":
            raise ValueError(
                "TrainingRunner refuses to start with unverified null source_core_index; "
                "bind core_index or pass allow_uniform_fallback=True."
            )
        if resolved.core_index_status == "unverified_path":
            if resolved.source_core_index is None:
                raise ValueError("TrainingRunner refuses to start with unverified source_core_index.")
            meta = validate_core_index_file(
                resolved.source_core_index,
                expected_sha256=resolved.source_core_sha256,
            )
            resolved = replace(
                resolved,
                core_index_status="verified",
                source_core_index=meta["path"],
                core_index_meta=meta,
            )
        if world is not None and graph is None:
            raise ValueError("world was provided without graph; pass graph=... (e.g. world.capture() or env.as_step_graph_proxy()).")
        if world is None and world_factory is None and assets is None:
            raise ValueError(
                "TrainingRunner requires one of: (world, graph), world_factory=..., or assets=AssetSpec(...)."
            )
        non_output_missing = [
            m for m in resolved.runnable_missing_fields if not m.startswith("training.log_dir")
        ]
        if world is None and world_factory is None and assets is not None:
            if non_output_missing:
                raise ValueError(
                    f"Cannot build default engine from incomplete overlay config; missing: {non_output_missing}"
                )
            world_factory = (
                build_direct_world_factory(assets)
                if assets.backend == "direct"
                else build_native_world_factory(assets)
            )
        if agent is None and agent_factory is None and non_output_missing:
            raise ValueError(
                f"Cannot construct default FlashSAC from incomplete overlay config; missing: {non_output_missing}"
            )

        self.resolved = resolved
        self.scheduler = scheduler if scheduler is not None else CurriculumScheduler(resolved.schedule_config)
        self._world = world
        self._graph = graph
        self._agent = agent
        self._world_factory = world_factory
        self._agent_factory = agent_factory
        self._closer: Callable[[], None] | None = None
        self._clock_fn = clock_fn
        self._sync_fn = sync_fn
        self.prefill_to_learning_starts = _req_strict_bool("prefill_to_learning_starts", prefill_to_learning_starts)
        self.graph_warmup_steps = _req_nonneg_int("graph_warmup_steps", graph_warmup_steps)
        self.log_interval_env_steps = _req_pos_int("log_interval_env_steps", log_interval_env_steps)
        self.collapse_min_env_steps = _req_nonneg_int("collapse_min_env_steps", collapse_min_env_steps)
        self.collapse_min_mean_length = float(collapse_min_mean_length)
        self.max_zero_progress_calls = _req_pos_int("max_zero_progress_calls", max_zero_progress_calls)
        self.max_actor_skip_streak = None if max_actor_skip_streak is None else _req_nonneg_int("max_actor_skip_streak", max_actor_skip_streak)
        self._on_log = on_log
        self._on_start = on_start
        self._on_swa_snapshot = on_swa_snapshot

    def close(self) -> None:
        if self._closer is not None:
            closer, self._closer = self._closer, None
            closer()

    def _build_default_agent(self, world: Any) -> Any:
        from .algo import FlashSAC

        return FlashSAC(
            self.resolved.raw_config,
            critic_dim=getattr(world, "critic_dim", None),
            obs_dim=getattr(world, "obs_dim", None),
            spec=self.resolved.robot_spec,
            direct_mirror=self.resolved.direct_mirror,
            fused_add_step=self.resolved.fused_add_step,
            fast_pipeline=self.resolved.fast_pipeline,
            env_steps_per_update=self.resolved.env_steps_per_update,
            updates_per_env_step=self.resolved.updates_per_env_step,
        )

    def _ensure_components(self) -> tuple[Any, Any, Any]:
        if self._world is None:
            assert self._world_factory is not None
            built = self._world_factory(self.resolved)
            if isinstance(built, tuple) and len(built) == 3:
                w, g, closer = built
                self._closer = closer
                self._world, self._graph = w, g
            elif isinstance(built, tuple) and len(built) == 2:
                self._world, self._graph = built
            else:
                raise TypeError("world_factory must return (world, graph) or (world, graph, closer)")
            if self._graph is None:
                raise ValueError("world_factory returned graph=None")

        if self._agent is None:
            self._agent = (
                self._agent_factory(self.resolved, self._world, self.scheduler)
                if self._agent_factory is not None
                else self._build_default_agent(self._world)
            )

        # Verify constructed agent & world match resolved contract (no silent drops!).
        agent_upes = getattr(self._agent, "updates_per_env_step", None)
        if agent_upes is not None and int(agent_upes) != self.resolved.updates_per_env_step:
            raise RuntimeError(
                f"Agent updates_per_env_step={agent_upes} != resolved {self.resolved.updates_per_env_step}"
            )

        # Verify delay buffers & instantiated sampler/core mapping.
        _verify_world_delay_before_capture(self.resolved, self._world)
        _verify_sampler_instance(self.resolved, getattr(self._world, "sampler", None))
        return self._world, self._graph, self._agent

    def _sync(self) -> None:
        if self._sync_fn is not None:
            self._sync_fn()
            return
        try:
            import torch
        except ImportError:
            return
        # Never swallow CUDA RuntimeError!
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def _capture_actor_state(self, agent: Any) -> dict[str, Any] | None:
        learner = getattr(agent, "learner", None)
        actor = getattr(learner, "actor", None) if learner is not None else None
        if actor is None or not hasattr(actor, "state_dict"):
            return None
        return {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}

    def run(
        self,
        *,
        max_env_steps: int | None = None,
        max_updates: int | None = None,
        output_dir: Path | str | None = None,
    ) -> RunResult:
        """Execute 3-phase training inside try/finally so every acquired resource closes cleanly."""
        effective_output_dir = output_dir if output_dir is not None else self.resolved.output_dir
        if effective_output_dir is None or not str(effective_output_dir).strip():
            raise ValueError(
                "TrainingRunner.run() requires an explicit output destination: set training.log_dir "
                "in the config or pass output_dir=... to run() so training artifacts cannot be discarded."
            )
        _seed_all_rngs(self.resolved.seed)
        self.scheduler.reset()
        try:
            world, graph, agent = self._ensure_components()
            return self._run_impl(
                world, graph, agent,
                max_env_steps=max_env_steps,
                max_updates=max_updates,
                output_dir=effective_output_dir,
            )
        finally:
            self.close()

    def _run_impl(
        self,
        world: Any,
        graph: Any,
        agent: Any,
        *,
        max_env_steps: int | None,
        max_updates: int | None,
        output_dir: Path | str | None,
    ) -> RunResult:
        cur_state = self.scheduler.apply(0.0, world=world)
        use_wc_sched = bool(self.resolved.schedule_config.wall_clock_schedules) and hasattr(
            agent, "set_wall_clock_progress"
        )
        wc_total_u = self.resolved.schedule_config.total_updates
        if use_wc_sched:
            agent.set_wall_clock_progress(0.0, total_updates=wc_total_u, refresh_tensors=True)
        total_calls = 0

        sampler_obj = getattr(world, "sampler", None)
        active_clips = getattr(sampler_obj, "num_active_clips", None)
        excluded_clips = getattr(sampler_obj, "num_excluded_clips", None)
        total_clips = getattr(sampler_obj, "num_total_clips", None)
        if active_clips is None and hasattr(sampler_obj, "flat_sampler"):
            fs = sampler_obj.flat_sampler
            active_clips = getattr(fs, "num_active_clips", None)
            excluded_clips = getattr(fs, "num_excluded_clips", None)
            total_clips = getattr(fs, "num_total_clips", None)
        if self._on_start is not None:
            hdr_obj = getattr(world, "hardware_dr", None)
            hdr_audit = hdr_obj.summary_audit() if (hdr_obj is not None and hasattr(hdr_obj, "summary_audit")) else None
            act_cfg_live = self.resolved.raw_config.get("env", {}).get("actions", {}).get("joint_pos", {})
            decoder_contract = {
                "normalized_action_gain": act_cfg_live.get("normalized_action_gain"),
                "normalized_action_gain_max": act_cfg_live.get("normalized_action_gain_max"),
                "reference_velocity_feedforward": act_cfg_live.get("reference_velocity_feedforward"),
                "foot_condim": act_cfg_live.get("foot_condim"),
            }
            self._on_start(
                {
                    "sampler": None if sampler_obj is None else type(sampler_obj).__name__,
                    "active_clips": active_clips,
                    "excluded_clips": excluded_clips,
                    "total_clips": total_clips,
                    "num_envs": self.resolved.num_envs,
                    "batch_size": self.resolved.batch_size,
                    "schedule_steps": self.resolved.schedule_config.total_updates,
                    "progress_clock": self.resolved.schedule_config.progress_clock,
                    "horizon_seconds": self.resolved.schedule_config.horizon_seconds,
                    "motion_table_storage": self.resolved.motion_table_storage,
                    "gpu_ref_cache_frames": self.resolved.gpu_ref_cache_frames,
                    "motion_load_s": getattr(world, "_flashmimic_motion_load_s", None),
                    "integrity_mode": getattr(world, "_flashmimic_integrity_mode", "header_only"),
                    "decoder_contract": decoder_contract,
                    "hardware_dr_audit": hdr_audit,
                }
            )

        # Device-side zero-sync per-lane episode accumulators (supports k > 1 via sub-step proxy).
        ep_counter = None
        ep_done_acc = None
        ep_len_acc = None
        done_tensor = getattr(world, "done", None)
        if done_tensor is not None and hasattr(done_tensor, "new_zeros"):
            import torch

            ep_counter = torch.zeros(done_tensor.shape, dtype=torch.float32, device=done_tensor.device)
            ep_done_acc = torch.zeros((), dtype=torch.float32, device=done_tensor.device)
            ep_len_acc = torch.zeros((), dtype=torch.float32, device=done_tensor.device)
        tracked_graph = (
            _EpisodeAccumulatingGraphProxy(graph, world, ep_counter, ep_done_acc, ep_len_acc)
            if ep_counter is not None
            else graph
        )

        # Phase 1: Pure-collection prefill (strictly ZERO gradient updates, isolated before t0!).
        prefill_count = 0
        t_prefill0 = float(self._clock_fn())
        if self.prefill_to_learning_starts:
            target_prefill = int(getattr(agent, "learning_starts", self.resolved.learning_starts or 0))
            u_before = int(getattr(agent, "updates", 0))
            ring = getattr(agent, "ring", None)
            n_env = int(getattr(agent, "n", self.resolved.num_envs or 1))
            for _ in range(target_prefill):
                if ring is not None and hasattr(ring, "_size_int"):
                    if int(ring._size_int) >= target_prefill * n_env:
                        break
                agent.advance(world, tracked_graph, False)
                prefill_count += 1
                total_calls += 1
            if int(getattr(agent, "updates", 0)) != u_before:
                raise RuntimeError(
                    f"Pure-collection prefill triggered {int(getattr(agent, 'updates', 0)) - u_before} gradient updates; "
                    "prefill/Warm-Fill must execute with zero gradient updates."
                )
        self.scheduler.prefill_steps = prefill_count
        self.scheduler.prefill_elapsed_s = max(0.0, float(self._clock_fn()) - t_prefill0)

        # Phase 2: Optional CUDA graph / Inductor warmup (outside timed pure_train window).
        t_warm0 = float(self._clock_fn())
        for _ in range(self.graph_warmup_steps):
            agent.advance(world, tracked_graph, self.resolved.overlap)
            total_calls += 1
        self.scheduler.graph_warmup_steps = self.graph_warmup_steps
        self.scheduler.graph_warmup_elapsed_s = max(0.0, float(self._clock_fn()) - t_warm0)
        self._sync()
        if hasattr(world, "check"):
            world.check()

        # Phase 3: Timed training window.
        if isinstance(tracked_graph, _EpisodeAccumulatingGraphProxy):
            tracked_graph.tracking_enabled = True
        t0 = float(self._clock_fn())
        u0 = int(getattr(agent, "updates", 0))
        e0 = int(getattr(agent, "env_steps", 0))
        prev_u, prev_e = u0, e0
        aue = self.resolved.schedule_config.actor_update_every
        self.scheduler.total_critic_updates = u0
        self.scheduler.total_actor_updates = u0 // aue
        self.scheduler.total_env_steps = e0
        self.scheduler.total_collection_calls = total_calls

        curriculum_history: list[dict[str, Any]] = [cur_state.to_dict()]
        swa_triggers: list[dict[str, Any]] = []
        swa_snapshots: list[dict[str, Any]] = []
        swa_actor_states: list[dict[str, Any]] = []
        last_swa_triggered_update: int | None = None
        last_swa_saved_update: int | None = None
        log_rows: list[dict[str, Any]] = []

        next_log_env_step = self.log_interval_env_steps
        zero_progress_streak = 0

        budget_u: int | None = max_updates
        if (
            self.resolved.schedule_config.progress_clock == "updates"
            and self.resolved.schedule_config.total_updates is not None
        ):
            tot_u = int(self.resolved.schedule_config.total_updates)
            budget_u = tot_u if budget_u is None else min(budget_u, tot_u)

        # Determine active progress axis for zero-progress stall guard.
        stall_on_updates = (
            self.resolved.schedule_config.progress_clock == "updates" or max_updates is not None
        ) and max_env_steps is None
        stall_on_env = max_env_steps is not None and not stall_on_updates

        while True:
            elapsed = max(0.0, float(self._clock_fn()) - t0)
            win_updates = int(getattr(agent, "updates", 0)) - u0
            win_env = int(getattr(agent, "env_steps", 0)) - e0
            progress = self.scheduler.progress_from_clocks(
                pure_train_elapsed_s=elapsed, critic_updates=win_updates
            )
            if progress >= 1.0:
                break
            if max_env_steps is not None and win_env >= max_env_steps:
                break
            if budget_u is not None and win_updates >= budget_u:
                break

            cur_state = self.scheduler.apply(progress, world=world)
            if use_wc_sched:
                agent.set_wall_clock_progress(progress, total_updates=wc_total_u)
            # Clamp final step updates_per_env_step and env_steps_per_update on odd budgets.
            orig_upes = getattr(agent, "updates_per_env_step", None)
            orig_k = getattr(agent, "env_steps_per_update", None)
            clamped_u = False
            clamped_k = False
            if budget_u is not None and isinstance(orig_upes, int) and orig_upes > 1:
                capped_u = _compute_step_update_cap(budget_u, win_updates, orig_upes)
                if capped_u != orig_upes:
                    agent.updates_per_env_step = capped_u
                    clamped_u = True
            if (
                max_env_steps is not None
                and not self.resolved.overlap
                and isinstance(orig_k, int)
                and orig_k > 1
            ):
                remaining_e = max_env_steps - win_env
                if 0 < remaining_e < orig_k:
                    agent.env_steps_per_update = remaining_e
                    clamped_k = True
            replays_before = tracked_graph.replay_calls if isinstance(tracked_graph, _EpisodeAccumulatingGraphProxy) else 0
            try:
                agent.advance(world, tracked_graph, self.resolved.overlap)
            finally:
                if clamped_u:
                    agent.updates_per_env_step = orig_upes
                if clamped_k:
                    agent.env_steps_per_update = orig_k
            total_calls += 1

            now_u = int(getattr(agent, "updates", prev_u))
            now_e = int(getattr(agent, "env_steps", prev_e))
            du, de = max(0, now_u - prev_u), max(0, now_e - prev_e)
            prev_u, prev_e = now_u, now_e

            if isinstance(tracked_graph, _EpisodeAccumulatingGraphProxy) and tracked_graph.replay_calls == replays_before and de > 0:
                raise RuntimeError(
                    f"Agent advanced env_steps by {de} without invoking env_graph.replay(); "
                    "step execution must drive the bound environment graph."
                )

            zero_progress_streak = _check_zero_progress(
                du=du,
                de=de,
                stall_on_updates=stall_on_updates,
                stall_on_env=stall_on_env,
                streak=zero_progress_streak,
                max_calls=self.max_zero_progress_calls,
            )

            elapsed = max(0.0, float(self._clock_fn()) - t0)
            snap = self.scheduler.record_step(
                env_steps_delta=de,
                critic_updates_delta=du,
                total_env_steps=now_e,
                total_critic_updates=now_u,
                total_collection_calls=total_calls,
                pure_train_elapsed_s=elapsed,
            )

            # Poll SWA trigger mark (track triggered vs saved separately; reject empty {} receipt).
            swa_mark = self.scheduler.poll_swa_mark(
                pure_train_elapsed_s=elapsed, critic_updates=snap.critic_updates
            )
            if swa_mark is not None:
                swa_triggers.append(swa_mark)
                last_swa_triggered_update = snap.critic_updates
                saved_entry: dict[str, Any] | None = None
                actor_sd = self._capture_actor_state(agent)
                if actor_sd is not None:
                    swa_actor_states.append(actor_sd)
                    saved_entry = {**swa_mark, "captured_weights": True}
                if self._on_swa_snapshot is not None:
                    receipt = _parse_swa_receipt(self._on_swa_snapshot(swa_mark, agent))
                    if receipt is not None:
                        saved_entry = {**(saved_entry or swa_mark), **receipt, "captured_weights": True}
                if saved_entry is not None:
                    swa_snapshots.append(saved_entry)
                    last_swa_saved_update = snap.critic_updates

            # Threshold-crossing check: only sync and read back device scalars at log boundaries.
            if snap.env_steps >= next_log_env_step:
                while next_log_env_step <= snap.env_steps:
                    next_log_env_step += self.log_interval_env_steps
                self._sync()
                if hasattr(world, "check"):
                    world.check()
                learner = getattr(agent, "learner", None)
                ring = getattr(agent, "ring", None)
                if ring is not None and hasattr(ring, "check_nonfinite"):
                    ring.check_nonfinite(context=f"runner_log_step_{snap.env_steps}")
                per = getattr(ring, "c51_per", None) if ring is not None else None
                live_obs = self.scheduler.verify_live_device_state(
                    world=world,
                    per=per,
                    learner=learner,
                    progress=cur_state.progress,
                    entropy_phase="post_step",
                )
                curriculum_history.append(cur_state.to_dict())
                row: dict[str, Any] = {
                    **snap.to_dict(),
                    "acc_weight": cur_state.acc_weight,
                    "delay_prob": cur_state.delay_prob,
                    "terrain_prob": cur_state.terrain_prob,
                    "active_clips": active_clips,
                    "excluded_clips": excluded_clips,
                    "live_verified": live_obs,
                }
                if learner is not None and hasattr(learner, "actor_skip_stats"):
                    s_streak, s_total = learner.actor_skip_stats()
                    row["actor_skip_streak"], row["actor_skipped_total"] = int(s_streak), int(s_total)
                    if self.max_actor_skip_streak and int(s_streak) >= self.max_actor_skip_streak:
                        raise RuntimeError(f"Silent actor-freeze watchdog: actor_skip_streak={int(s_streak)} >= {self.max_actor_skip_streak}")
                if ep_done_acc is not None and ep_len_acc is not None:
                    n_done = float(ep_done_acc.item())
                    if n_done > 0.0:
                        mean_len = float(ep_len_acc.item()) / n_done
                        row["episodes"] = n_done
                        row["mean_episode_length"] = mean_len
                        if snap.env_steps >= self.collapse_min_env_steps and mean_len <= self.collapse_min_mean_length:
                            raise RuntimeError(
                                f"Collapsed episodes at env_step={snap.env_steps}: "
                                f"mean_episode_length={mean_len:.2f} <= {self.collapse_min_mean_length:.2f}"
                            )
                        ep_done_acc.zero_()
                        ep_len_acc.zero_()
                log_rows.append(row)
                if self._on_log is not None:
                    self._on_log(row)

        self._sync()
        if hasattr(world, "check"):
            world.check()
        if hasattr(agent, "sync_ring_meta"):
            agent.sync_ring_meta()

        final_elapsed = max(0.0, float(self._clock_fn()) - t0)
        final_snap = self.scheduler.record_step(
            total_env_steps=prev_e,
            total_critic_updates=prev_u,
            total_collection_calls=total_calls,
            pure_train_elapsed_s=final_elapsed,
        )
        final_state = self.scheduler.apply(final_snap.progress, world=world)
        if use_wc_sched:
            agent.set_wall_clock_progress(
                final_state.progress, total_updates=wc_total_u, refresh_tensors=True
            )
        curriculum_history.append(final_state.to_dict())

        # Final end-of-run live device readback (catches NaN/drift even on short runs < log_interval).
        end_learner = getattr(agent, "learner", None)
        end_ring = getattr(agent, "ring", None)
        if end_ring is not None and hasattr(end_ring, "check_nonfinite"):
            end_ring.check_nonfinite(context="runner_end_of_run")
        end_per = getattr(end_ring, "c51_per", None) if end_ring is not None else None
        self.scheduler.verify_live_device_state(
            world=world,
            per=end_per,
            learner=end_learner,
            progress=final_state.progress,
            entropy_phase="post_step",
        )

        # Capture SWA final endpoint deduplicated by triggered update count.
        if (
            self.resolved.schedule_config.swa_clock != "none"
            and self.resolved.schedule_config.swa_include_final
            and last_swa_triggered_update != final_snap.critic_updates
            and last_swa_saved_update != final_snap.critic_updates
        ):
            final_mark = {
                "clock": self.resolved.schedule_config.swa_clock,
                "mark": "final",
                "skipped_marks": [],
                "is_final": True,
                "critic_updates": final_snap.critic_updates,
                "total_critic_updates": final_snap.total_critic_updates,
                "actor_updates": final_snap.actor_updates,
                "env_steps": final_snap.env_steps,
                "pure_train_elapsed_s": final_elapsed,
                "progress": final_snap.progress,
            }
            swa_triggers.append(final_mark)
            last_swa_triggered_update = final_snap.critic_updates
            saved_entry = None
            actor_sd = self._capture_actor_state(agent)
            if actor_sd is not None:
                swa_actor_states.append(actor_sd)
                saved_entry = {**final_mark, "captured_weights": True}
            if self._on_swa_snapshot is not None:
                receipt = _parse_swa_receipt(self._on_swa_snapshot(final_mark, agent))
                if receipt is not None:
                    saved_entry = {**(saved_entry or final_mark), **receipt, "captured_weights": True}
            if saved_entry is not None:
                swa_snapshots.append(saved_entry)
                last_swa_saved_update = final_snap.critic_updates

        saved_artifacts: dict[str, str] = {}
        manifest = self.resolved.to_manifest()
        effective_output_dir = output_dir if output_dir is not None else self.resolved.output_dir
        if effective_output_dir is not None:
            saved_artifacts = save_run_artifacts(
                Path(effective_output_dir),
                self.resolved,
                final_snap,
                manifest=manifest,
                learner=getattr(agent, "learner", None),
                swa_actor_states=swa_actor_states,
            )

        return RunResult(
            manifest=manifest,
            clock=final_snap,
            final_curriculum=final_state,
            curriculum_history=curriculum_history,
            swa_triggers=swa_triggers,
            swa_snapshots=swa_snapshots,
            saved_artifacts=saved_artifacts,
            log_rows=log_rows,
            warnings=self.resolved.warnings,
            agent=agent,
        )


def save_run_artifacts(
    out: Path,
    resolved: ResolvedConfig,
    final_snap: ClockSnapshot,
    *,
    manifest: Mapping[str, Any] | None = None,
    learner: Any = None,
    swa_actor_states: Sequence[Mapping[str, Any]] = (),
) -> dict[str, str]:
    """Persist sanitized run config, manifest, clock, final learner checkpoint, and portable EMA/SWA packs."""
    saved_artifacts: dict[str, str] = {}
    out.mkdir(parents=True, exist_ok=True)
    manifest_doc = dict(manifest) if manifest is not None else resolved.to_manifest()
    sanitized_cfg = _sanitize_run_config_for_artifacts(resolved.raw_config)
    portable_run_doc = {
        "schema": "flashmimic.run-config",
        "robot": resolved.robot_spec.name,
        "config": sanitized_cfg,
    }
    config_path = out / "config.json"
    manifest_path = out / "resolved_manifest.json"
    clock_path = out / "clock.json"
    config_path.write_text(json.dumps(portable_run_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    clock_path.write_text(json.dumps(final_snap.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    saved_artifacts["run_config"] = str(config_path)
    saved_artifacts["resolved_manifest"] = str(manifest_path)
    saved_artifacts["clock"] = str(clock_path)

    if learner is not None and hasattr(learner, "get_state_dict"):
        import torch

        state = learner.get_state_dict()
        final_pt = out / "final.pt"
        torch.save(state, final_pt)
        saved_artifacts["final_checkpoint"] = str(final_pt)

        variant_name = resolved.raw_config.get("flashmimic", {}).get("variant")
        common_pack_meta = {
            "schema": "flashmimic.actor-pack.v1",
            "robot": resolved.robot_spec.name,
            "variant": variant_name,
            "seed": resolved.seed,
            "update_count": int(state.get("update_count", final_snap.total_critic_updates)),
            "obs_normalizer": state.get("obs_normalizer"),
            "actor_semantics": state.get("actor_semantics"),
            "config": sanitized_cfg,
            "portable_run_config": portable_run_doc,
        }

        if isinstance(state.get("actor_ema"), Mapping) and state["actor_ema"].get("states"):
            ema_pt = out / "actor_ema.pt"
            torch.save(
                {
                    **common_pack_meta,
                    "method": "ema",
                    "weight_type": "ema",
                    "actor": {k: v.detach().cpu().clone() for k, v in state["actor_ema"]["states"][0].items()},
                },
                ema_pt,
            )
            saved_artifacts["ema_checkpoint"] = str(ema_pt)

        if swa_actor_states:
            ap = resolved.raw_config.get("algo", {}).get("algo_params", {})
            actor_kw = ap.get("actor_config", {}).get("kwargs", {})
            reproject = bool(
                ap.get("actor_normalize_parameters", actor_kw.get("hyperspherical_norm", False))
            )
            swa_sd, proj_diff = build_swa_actor_state(
                swa_actor_states,
                actor_template=getattr(learner, "actor", None),
                reproject_unit_linear=reproject,
            )
            swa_pt = out / "actor_swa.pt"
            torch.save(
                {
                    **common_pack_meta,
                    "method": "swa",
                    "weight_type": "swa",
                    "num_swa_nodes": len(swa_actor_states),
                    "reprojected": reproject,
                    "reprojection_max_abs": proj_diff,
                    "actor": swa_sd,
                },
                swa_pt,
            )
            saved_artifacts["swa_checkpoint"] = str(swa_pt)

        sel = resolved.checkpoint_selection
        if sel == "ema" and "ema_checkpoint" in saved_artifacts:
            saved_artifacts["selected_weight_type"] = "ema"
            saved_artifacts["selected_checkpoint"] = saved_artifacts["ema_checkpoint"]
        elif sel == "swa" and "swa_checkpoint" in saved_artifacts:
            saved_artifacts["selected_weight_type"] = "swa"
            saved_artifacts["selected_checkpoint"] = saved_artifacts["swa_checkpoint"]
    return saved_artifacts


def _sanitize_run_config_for_artifacts(raw_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Strip machine-local paths before writing config.json or embedding inside portable actor packs."""
    clean = deepcopy(dict(raw_cfg))
    algo = clean.get("algo")
    if isinstance(algo, dict) and "load_run" in algo:
        algo["load_run"] = None
    training = clean.get("training")
    if isinstance(training, dict):
        if "log_dir" in training:
            training["log_dir"] = None
        if "log_root" in training:
            training["log_root"] = None
    fm = clean.get("flashmimic")
    if isinstance(fm, dict):
        for path_key in ("source_core_index", "clip_blacklist_path", "data_root"):
            if path_key in fm:
                fm[path_key] = None
    motion_params = (
        clean.get("env", {}).get("commands", {}).get("motion", {}).get("params")
        if isinstance(clean.get("env"), Mapping)
        else None
    )
    if isinstance(motion_params, dict):
        for path_key in (
            "motion_file",
            "global_mmap_sidecar",
            "global_mmap_trusted_receipt",
            "source_core_index",
            "clip_blacklist_path",
        ):
            if path_key in motion_params:
                motion_params[path_key] = None
    return clean


def run_training(
    config: Path | str | Mapping[str, Any] | ResolvedConfig,
    *,
    base_config: Path | str | Mapping[str, Any] | None = None,
    core_index: Path | str | None = None,
    seed: int | None = None,
    progress_clock: ProgressClock | None = None,
    require_core_index: bool = True,
    allow_uniform_fallback: bool = False,
    verify_paths: bool = True,
    assets: AssetSpec | None = None,
    world: Any = None,
    graph: Any = None,
    agent: Any = None,
    world_factory: Callable[[ResolvedConfig], Any] | None = None,
    agent_factory: Callable[[ResolvedConfig, Any, CurriculumScheduler], Any] | None = None,
    clock_fn: Callable[[], float] = time.perf_counter,
    sync_fn: Callable[[], None] | None = None,
    prefill_to_learning_starts: bool = True,
    graph_warmup_steps: int = 0,
    max_env_steps: int | None = None,
    max_updates: int | None = None,
    output_dir: Path | str | None = None,
    log_interval_env_steps: int = 50,
    on_log: Callable[[dict[str, Any]], None] | None = None,
    on_start: Callable[[dict[str, Any]], None] | None = None,
    on_swa_snapshot: Callable[[dict[str, Any], Any], Any] | None = None,
) -> RunResult:
    """Public top-level entry point to parse, validate, assemble, and run FlashMimic training."""
    resolved = (
        config
        if isinstance(config, ResolvedConfig)
        else load_training_config(
            config,
            base_config=base_config,
            core_index=core_index,
            seed=seed,
            progress_clock=progress_clock,
            require_core_index=require_core_index,
            allow_uniform_fallback=allow_uniform_fallback,
            verify_paths=verify_paths,
        )
    )
    runner = TrainingRunner(
        resolved,
        assets=assets,
        world=world,
        graph=graph,
        agent=agent,
        world_factory=world_factory,
        agent_factory=agent_factory,
        clock_fn=clock_fn,
        sync_fn=sync_fn,
        prefill_to_learning_starts=prefill_to_learning_starts,
        graph_warmup_steps=graph_warmup_steps,
        log_interval_env_steps=log_interval_env_steps,
        on_log=on_log,
        on_start=on_start,
        on_swa_snapshot=on_swa_snapshot,
    )
    return runner.run(max_env_steps=max_env_steps, max_updates=max_updates, output_dir=output_dir)
