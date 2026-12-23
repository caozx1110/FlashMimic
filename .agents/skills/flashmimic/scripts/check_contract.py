#!/usr/bin/env python3
"""0-GPU deterministic pre-flight contract verifier for FlashMimic.

Modes:
  - config: Validate YAML/JSON training configs (strict bools, fail-closed unknown
            keys, explicit updates_per_env_step, learning_starts <= replay_buffer_n,
            progress_clock, early entropy anneal guard, source_core_index semantic
            JSON check vs explicit fallback, optional overlay base merge).
  - mjcf:   Parse MJCF XML (recursive <include> everywhere with cycle detection,
            <default>/childclass inheritance, <contact> <pair>/<exclude>, real
            MuJoCo contype/conaffinity bitmask collision check against floor).
  - motion: Scan .npz motion files for NaN/Inf and joint velocity spikes.
  - mirror: Verify joint mirror involution, paired signs, finite limits, and exact
            unique-index coverage of asymmetric joint symmetric sub-range masks.

Standalone zero-heavy-dependency CLI: Python stdlib only, with optional PyYAML for
YAML configs and NumPy for .npz motion scanning.
"""

from __future__ import annotations

import argparse
import ast
from collections.abc import Mapping
from copy import deepcopy
import hashlib
import importlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys
from typing import Any
from xml.etree import ElementTree as ET

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_KNOWN_ROBOTS = frozenset({"g1_29dof", "engineai_t800_25dof"})
# Canonical (dof, num_tracked_bodies) matching flashmimic.robots.RobotSpec
_ROBOT_SPEC_DIMS: dict[str, tuple[int, int]] = {
    "g1_29dof": (29, 14),
    "engineai_t800_25dof": (25, 14),
}
_GOAL_FRAMES = 10
_ALLOWED_SAMPLERS = frozenset({
    "Sampling",
    "PrototypeCriticalSampling",
    "SourceBalancedCriticalSampling",
    "FlatTerrainMixedSampling",
})
_ALLOWED_TOP_KEYS = frozenset({
    "flashmimic", "algo", "env", "training", "reward",
    "action_overrides", "env_overrides", "critic_observations", "reward_overrides",
    "seeds", "schedule", "run", "config", "runtime", "contract_snapshot",
    "interactive", "viser",
})
_ALLOWED_ENV_KEYS = frozenset({
    "actions", "autoreset_cuda_graph", "commands", "control_delay_prob",
    "control_delay_prob_start", "control_delay_ramp", "critic_observation_group",
    "ctrl_dt", "events", "fine_local_reward", "finite_validation_interval",
    "finite_validation_mode", "friction_stratified", "masked_autoreset",
    "max_episode_seconds", "mjwarp_defer_tensor_validation", "mjwarp_nconmax",
    "mjwarp_njmax", "mjwarp_overflow_check_interval", "mjwarp_skip_intermediate_sensors",
    "mjwarp_validate_tensor_finite", "name", "observations", "persistent_step_buffers",
    "policy_observation_group", "reward_reg_scale", "robot", "scene", "seed",
    "sim_dt", "terminations", "wrist_load_dr", "actor_blind_terrain",
    "height_noise_max", "use_terrain_ground_z", "terrain_termination",
    "terrain_slip_force_n", "terrain_slip_vel_mps", "terrain_slip_streak_steps",
    "terrain_dz_limit", "terrain_min_pelvis_height",
})
_ALLOWED_ACTION_JOINT_POS_KEYS = frozenset({
    "_target_", "action_clip_value", "actuator_names", "command_name", "entity_name",
    "normalized_action_gain", "normalized_action_gain_max", "normalized_action_mode",
    "reference_velocity_feedforward", "robot", "scale", "simulate_action_latency",
    "use_default_offset",
})
_ALLOWED_TRAINING_KEYS = frozenset({
    "task_name", "sim_backend", "use_amp", "log_dir", "log_root",
    "log_interval", "replay_storage_dtype", "single_process_1g",
})
_ALLOWED_SINGLE_PROCESS_KEYS = frozenset({"overlap_streams"})
_ALLOWED_RUNTIME_KEYS = frozenset({
    "fast_param_ops",
    "fast_learner",
    "freeze_critic_in_actor",
    "critic_half_predictor",
    "fused_vector_c51",
    "fused_learner_steps",
})
_ALLOWED_ENGINE_NAMES = frozenset({"flashmimic.engine"})
_CANONICAL_ACTOR_BUILDERS = frozenset({
    "flashmimic.algorithms.actors:build_resrms_actor",
    "flashmimic.algorithms.actors:build_actor",
})
_CANONICAL_MIRROR_BUILDER = "flashmimic.algorithms.mirror:ReplayMirrorTransform"
_CANONICAL_TASK_ROBOTS: dict[str, str] = {
    "FlashMimicDirectG1Tracking": "g1_29dof",
    "FlashMimicDirectT800Tracking": "engineai_t800_25dof",
}
_CANONICAL_TASK_NAMES = frozenset(_CANONICAL_TASK_ROBOTS.keys())
_CANONICAL_SCENE_URI = "flashmimic://scene_flashmimic.xml"
_VALID_TRITON_N_STEPS = frozenset({3})
_CANONICAL_TARGET_ROOTS = frozenset({"flashmimic", "unilab", "unisim", "torch"})
_RETIRED_TARGET_PREFIXES: tuple[str, ...] = (
    "unilab.managers.",
    "unilab.tasks.motion_tracking.common.manager_terms.",
)
_DOTTED_TARGET_RE = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)+(:[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*)?$"
)
_TARGET_KEY_NAMES = frozenset({"_target_", "func", "target"})


def _ast_body_find_symbol(body: list[ast.stmt], symbol: str) -> ast.AST | None:
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == symbol:
            return node
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == symbol:
                    return node
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == symbol:
            return node
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if (alias.asname or alias.name) == symbol:
                    return node
    return None


def _ast_module_defines_symbol_path(source_path: Path, attrs: list[str]) -> bool:
    if not attrs:
        return False
    try:
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return False
    node = _ast_body_find_symbol(tree.body, attrs[0])
    if node is None:
        return False
    for attr in attrs[1:]:
        if not isinstance(node, ast.ClassDef):
            return False
        node = _ast_body_find_symbol(node.body, attr)
        if node is None:
            return False
    return True


def _validate_dotted_target_value(value: str, path: str, errors: list[str]) -> None:
    spec_str = value.strip()
    if not _DOTTED_TARGET_RE.match(spec_str):
        errors.append(f"Invalid dotted target syntax at {path}: {value!r}")
        return
    root_pkg = spec_str.split(".", 1)[0]
    if root_pkg not in _CANONICAL_TARGET_ROOTS:
        errors.append(
            f"Non-canonical dotted target at {path}: {value!r} "
            f"(root package must be one of {sorted(_CANONICAL_TARGET_ROOTS)})"
        )
        return
    normalized = spec_str.replace(":", ".")
    for retired_prefix in _RETIRED_TARGET_PREFIXES:
        if normalized.startswith(retired_prefix):
            errors.append(
                f"Retired UniLab manager/noise target at {path}: {value!r} "
                "(FlashMimic TorchEnv Direct uses canonical short term IDs only)"
            )
            return
    if ":" in spec_str:
        mod_name, attr_path = spec_str.split(":", 1)
    else:
        mod_name, attr_path = spec_str.rsplit(".", 1)
    attrs = attr_path.split(".")
    if not attrs or any(not part for part in attrs):
        errors.append(f"Invalid empty segment in dotted target at {path}: {value!r}")
        return

    # Support source-checkout invocation without PYTHONPATH while preferring installed wheel.
    added_src: str | None = None
    if root_pkg == "flashmimic":
        try:
            has_pkg = importlib.util.find_spec("flashmimic") is not None
        except (ModuleNotFoundError, ValueError):
            has_pkg = False
        if not has_pkg:
            candidate_src = Path(__file__).resolve().parents[4] / "src"
            if (candidate_src / "flashmimic" / "__init__.py").is_file():
                added_src = str(candidate_src)
                sys.path.insert(0, added_src)
    try:
        try:
            mod_spec = importlib.util.find_spec(mod_name)
        except (ModuleNotFoundError, ValueError):
            mod_spec = None
        if mod_spec is None:
            errors.append(f"Nonexistent dotted target module at {path}: {value!r}")
            return
        try:
            mod = importlib.import_module(mod_name)
        except ImportError as exc:
            origin = getattr(mod_spec, "origin", None)
            if origin and origin.endswith(".py") and Path(origin).is_file():
                if _ast_module_defines_symbol_path(Path(origin), attrs):
                    return
            errors.append(f"Unimportable or unverifiable dotted target at {path}: {value!r} ({exc})")
            return
        obj: Any = mod
        for part in attrs:
            if not hasattr(obj, part):
                errors.append(f"Nonexistent dotted target symbol at {path}: {value!r}")
                return
            obj = getattr(obj, part)
    finally:
        if added_src is not None and added_src in sys.path:
            sys.path.remove(added_src)


def _validate_dotted_targets(cfg: Mapping[str, Any], errors: list[str]) -> None:
    def _is_target_key(key: Any) -> bool:
        if not isinstance(key, str):
            return False
        if key in _TARGET_KEY_NAMES:
            return True
        return key.rsplit(".", 1)[-1] in _TARGET_KEY_NAMES

    def _walk(obj: Any, path: str = "") -> None:
        if isinstance(obj, Mapping):
            for k, v in obj.items():
                child = f"{path}.{k}" if path else str(k)
                if _is_target_key(k) and isinstance(v, str) and ("." in v or ":" in v):
                    _validate_dotted_target_value(v, child, errors)
                _walk(v, child)
        elif isinstance(obj, (list, tuple)):
            for idx, item in enumerate(obj):
                _walk(item, f"{path}[{idx}]")

    _walk(cfg)


def _check_explicit_motion_param_conflicts(raw: Mapping[str, Any], errors: list[str]) -> None:
    """Detect conflicts across ALL explicit declarations BEFORE merging/override expansion."""
    docs: list[tuple[str, Mapping[str, Any]]] = [("", raw)]
    if isinstance(raw.get("config"), Mapping):
        docs.append(("config.", raw["config"]))

    def _collect(key: str) -> list[tuple[str, Any]]:
        sources: list[tuple[str, Any]] = []
        dotted = f"env.commands.motion.params.{key}"
        for prefix, doc in docs:
            fm = doc.get("flashmimic")
            if isinstance(fm, Mapping) and fm.get(key) is not None:
                sources.append((f"{prefix}flashmimic.{key}", fm[key]))
            ov = doc.get("env_overrides")
            if isinstance(ov, Mapping) and dotted in ov and ov[dotted] is not None:
                sources.append((f"{prefix}env_overrides.{dotted}", ov[dotted]))
            env_blk = doc.get("env")
            if isinstance(env_blk, Mapping):
                cmds = env_blk.get("commands")
                mot = cmds.get("motion") if isinstance(cmds, Mapping) else None
                mp = mot.get("params") if isinstance(mot, Mapping) else None
                if isinstance(mp, Mapping) and key in mp and mp[key] is not None:
                    sources.append((f"{prefix}env.commands.motion.params.{key}", mp[key]))
            if key == "source_schedule_mode":
                sched = doc.get("schedule")
                if isinstance(sched, Mapping) and sched.get("sampler_schedule_mode") is not None:
                    sources.append((f"{prefix}schedule.sampler_schedule_mode", sched["sampler_schedule_mode"]))
        return sources

    storage_sources = _collect("motion_table_storage")
    if len(storage_sources) > 1:
        norm = {str(v).strip().lower() for _, v in storage_sources}
        if len(norm) > 1:
            detail = ", ".join(f"{src}={val!r}" for src, val in storage_sources)
            errors.append(f"Conflicting motion_table_storage declarations: {detail}")

    offset_sources = _collect("future_frame_offsets")
    if len(offset_sources) > 1:
        norm_off = {tuple(v) if isinstance(v, (list, tuple)) else (v,) for _, v in offset_sources}
        if len(norm_off) > 1:
            detail = ", ".join(f"{src}={val!r}" for src, val in offset_sources)
            errors.append(f"Conflicting future_frame_offsets declarations: {detail}")

    mode_sources = _collect("source_schedule_mode")
    if len(mode_sources) > 1:
        norm_mode = {str(v) for _, v in mode_sources}
        if len(norm_mode) > 1:
            detail = ", ".join(f"{src}={val!r}" for src, val in mode_sources)
            errors.append(f"Conflicting source_schedule_mode declarations: {detail}")

    for dk in ("control_delay_prob", "control_delay_prob_start", "control_delay_ramp"):
        delay_sources: list[tuple[str, Any]] = []
        for prefix, doc in docs:
            fm = doc.get("flashmimic")
            if isinstance(fm, Mapping) and fm.get(dk) is not None:
                delay_sources.append((f"{prefix}flashmimic.{dk}", fm[dk]))
            ov = doc.get("env_overrides")
            if isinstance(ov, Mapping) and f"env.{dk}" in ov and ov[f"env.{dk}"] is not None:
                delay_sources.append((f"{prefix}env_overrides.env.{dk}", ov[f"env.{dk}"]))
            env_blk = doc.get("env")
            if isinstance(env_blk, Mapping) and dk in env_blk and env_blk[dk] is not None:
                delay_sources.append((f"{prefix}env.{dk}", env_blk[dk]))
        if len(delay_sources) > 1:
            first = delay_sources[0][1]
            conflict = False
            for _, val in delay_sources[1:]:
                if isinstance(first, (list, tuple)) or isinstance(val, (list, tuple)):
                    if list(first) != list(val):
                        conflict = True
                        break
                elif _is_real(first) and _is_real(val) and abs(float(first) - float(val)) > 1e-9:
                    conflict = True
                    break
            if conflict:
                detail = ", ".join(f"{src}={val!r}" for src, val in delay_sources)
                errors.append(f"Conflicting {dk} declarations: {detail}")
_ALLOWED_ENGINE_KEYS = frozenset({
    "robot", "arm", "variant", "checkpoint_selection", "engine", "progress_clock",
    "wall_clock_minutes", "updates_per_minute", "schedule_steps", "total_updates",
    "lr_scale", "fast_env", "direct_mirror", "fused_add_step", "fast_pipeline",
    "updates_per_env_step", "updates_per_step", "env_steps_per_update", "overlap_streams",
    "motion_table_storage", "future_frame_offsets", "fine_local_reward", "reward_reg_scale",
    "friction_stratified", "control_delay_prob", "control_delay_prob_start",
    "control_delay_ramp", "wrist_load_dr", "sampler", "source_core_index",
    "source_core_sha256", "source_schedule_mode", "allow_uniform_fallback",
    "clip_blacklist_path", "clip_blacklist_sha256", "exclude_clip_ids", "data_root",
    "mjwarp_nconmax", "mjwarp_njmax", "terrain_enabled", "terrain_prob_knots",
    "terrain_prob_start", "terrain_prob_end", "terrain_ramp_frac", "terrain_box_slots",
    "actor_blind_terrain", "height_noise_max", "use_terrain_ground_z",
    "terrain_termination", "acc_weight_start_frac", "acc_weight_end_frac",
    "acc_weight_initial", "acc_weight_target", "min_entropy_start_frac",
    "allow_early_entropy_anneal", "swa_clock", "swa_wall_clock_minutes",
    "swa_update_steps", "swa_include_final",
})
_ALLOWED_SCHEDULE_KEYS = frozenset({
    "progress_clock", "horizon_seconds", "total_updates", "actor_update_every",
    "num_envs", "sampler_schedule_mode", "terrain_prob_knots",
    "control_delay_prob_start", "control_delay_prob_end", "control_delay_ramp",
    "acc_weight_start_frac", "acc_weight_end_frac", "acc_weight_initial",
    "acc_weight_target", "per_alpha_start", "per_alpha_end", "per_alpha_anneal_steps",
    "per_beta_start", "per_beta_end", "per_beta_anneal_steps",
    "entropy_anneal_start_frac", "entropy_anneal_end_frac",
    "entropy_anneal_start_step", "entropy_anneal_end_step",
    "min_entropy_start_frac", "allow_early_entropy_anneal",
    "swa_clock", "swa_wall_clock_minutes", "swa_update_steps", "swa_include_final",
})
_ALLOWED_ALGO_KEYS = frozenset({
    "algo", "algo_log_name", "load_run", "resume", "seed", "num_envs", "batch_size",
    "replay_buffer_n", "updates_per_step", "updates_per_env_step", "learning_starts",
    "policy_frequency", "policy_before_critic", "max_iterations", "save_interval",
    "gamma", "tau", "actor_lr", "critic_lr", "actor_hidden_dim", "critic_hidden_dim",
    "critic_expansion", "num_atoms", "obs_normalization", "use_layer_norm", "algo_params",
})
_ALLOWED_ALGO_PARAMS_KEYS = frozenset({
    "normalize_reward", "normalized_g_max", "reward_denominator_fixed",
    "actor_num_blocks", "critic_num_blocks", "actor_bc_alpha", "actor_noise_zeta_mu",
    "actor_noise_zeta_max", "actor_config", "actor_update_every", "actor_ema_half_lives",
    "actor_normalize_parameters", "critic_normalize_parameters", "actor_log_std_bounds",
    "critic_min_v", "critic_max_v", "critic_target_reduction", "q_aggregation", "q_audit",
    "temp_initial_value", "temp_target_sigma", "temp_target_entropy",
    "temp_target_entropy_anneal", "temperature_lr", "temperature_lr_end",
    "temperature_weight_decay", "learning_rate_init", "learning_rate_peak",
    "learning_rate_end", "learning_rate_warmup_steps", "learning_rate_decay_steps",
    "optimizer_betas", "optimizer_weight_decay", "gamma_ramp", "n_step",
    "n_step_replay_triton", "c51_audit_iteration", "vector_c51", "c51_per",
    "replay_batch_transform", "decay_step", "replay_min_weight", "replay_num_buckets",
    "residual_action_acc_ramp", "temporal_smoothness_ramp", "tanh_gradient", "amp_dtype",
    "use_compile", "compile_full_objectives", "compile_actor_inference",
    "compile_actor_inference_cudagraph", "compile_native_batch_norm",
    "compile_in_graph_batch_norm", "compile_options", "single_path_actor_next_obs",
    "use_learner_cuda_graph", "dp_whole_cycle_cuda_graph", "use_whole_cycle_cuda_graph",
    "crossq_joint_bn", "crossq_use_target_net",
})
_ALLOWED_SUB_KEYS = {
    "c51_per": frozenset({
        "enabled", "k_cand", "alpha", "alpha_start", "alpha_anneal_steps",
        "beta_start", "beta_end", "beta_anneal_steps", "eps", "init_priority",
        "max_priority_clip", "max_priority_decay", "dedup_candidates",
        "is_log_weight_clip", "audit_interval",
    }),
    "vector_c51": frozenset({
        "enabled", "vector_reward_channels", "num_channels", "causal_mask",
        "foot_arm_start", "root_arm_start", "mask_start_step", "mask_end_step",
        "entropy_channel_weights", "channel_v_bounds", "loss_reduction",
    }),
    "temp_target_entropy_anneal": frozenset({"start", "end", "final", "final_sigma"}),
    "gamma_ramp": frozenset({"start_iteration", "end_iteration", "final_gamma", "initial_gamma"}),
    "residual_action_acc_ramp": frozenset({"start", "end", "terms"}),
}
_OVERRIDE_PREFIX = {
    "action_overrides": "env.actions.",
    "env_overrides": "env.",
    "reward_overrides": "reward.",
}


def _is_real(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _is_pos_int(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, int) and val >= 1


def _is_nonneg_int(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, int) and val >= 0


def _load_structured(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("PyYAML is required to parse YAML files; install pyyaml or pass JSON") from exc
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML syntax in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level mapping in {path}, got {type(data).__name__}")
    return data


def _check_unknown(section: str, mapping: Mapping[str, Any], allowed: frozenset[str], errors: list[str]) -> None:
    unknown = sorted(set(mapping.keys()) - allowed)
    if unknown:
        errors.append(f"Unknown configuration field(s) in {section}: {unknown}")


def _check_strict_bool(name: str, val: Any, errors: list[str]) -> bool | None:
    if not isinstance(val, bool):
        errors.append(f"{name} must be a strict bool, got {val!r} ({type(val).__name__})")
        return None
    return val


def _deep_merge(base: dict[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
    for key, val in patch.items():
        if isinstance(val, Mapping) and isinstance(base.get(key), dict):
            _deep_merge(base[key], val)
        else:
            base[key] = deepcopy(val)
    return base


def _set_dotted(root: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    cur: dict[str, Any] = root
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    cur[parts[-1]] = deepcopy(value)


def _validate_core_json(idx_p: Path, core_sha: str | None, errors: list[str]) -> bool:
    if not idx_p.is_file():
        errors.append(f"source_core_index file not found: {idx_p}")
        return False
    raw = idx_p.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if not core_sha:
        errors.append("source_core_sha256 is required when verifying source_core_index")
        return False
    if actual_sha != core_sha.strip().lower():
        errors.append(f"source_core_index SHA256 mismatch: expected {core_sha}, got {actual_sha}")
        return False
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        errors.append(f"source_core_index is not valid JSON: {exc}")
        return False
    if not isinstance(doc, Mapping):
        errors.append("source_core_index JSON root must be an object with 'eligible' and 'core'")
        return False
    eligible, core = doc.get("eligible"), doc.get("core")
    if not isinstance(eligible, list) or not eligible or any(isinstance(x, bool) or not isinstance(x, int) for x in eligible):
        errors.append("source_core_index 'eligible' must be a non-empty list of ints")
        return False
    if not isinstance(core, list) or not core or any(isinstance(x, bool) or not isinstance(x, int) for x in core):
        errors.append("source_core_index 'core' must be a non-empty list of ints")
        return False
    if len(set(eligible)) != len(eligible):
        errors.append("source_core_index 'eligible' contains duplicate IDs")
        return False
    if len(set(core)) != len(core):
        errors.append("source_core_index 'core' contains duplicate IDs")
        return False
    if not set(core).issubset(set(eligible)):
        errors.append("source_core_index 'core' contains IDs outside 'eligible'")
        return False
    return True


def _is_pos_finite(v: Any) -> bool:
    return _is_real(v) and float(v) > 0.0


def _mirror_terms_width(
    terms: list[tuple[str, int]],
    *,
    dof: int,
    num_bodies: int,
    future_frames: int,
    num_support: int,
    include_log_force: bool,
    height_scan_grid: tuple[int, int],
) -> int | None:
    """Compute exact ReplayMirrorTransform table width in pure stdlib."""
    total = 0
    for name, hist in terms:
        if name in ("sonic_base_ang_vel", "sonic_base_lin_vel", "sonic_projected_gravity", "motion_anchor_pos_b"):
            total += 3 * hist
        elif name in ("motion_anchor_ori_b", "supermimic_root_relative_rotation"):
            total += 6 * hist
        elif name == "motion_anchor_displacement_error":
            total += 2 * hist
        elif name in ("sonic_joint_pos_rel", "sonic_joint_vel_rel", "sonic_last_action", "supermimic_reference_joint_pos"):
            total += dof * hist
        elif name == "supermimic_goal":
            total += _GOAL_FRAMES * (15 + 2 * dof) * hist
        elif name == "sonic_future_command":
            total += future_frames * 2 * dof * hist
        elif name == "robot_body_pos_b":
            total += 3 * num_bodies * hist
        elif name == "robot_body_ori_b":
            total += 6 * num_bodies * hist
        elif name == "robot_body_support":
            total += (3 if include_log_force else 2) * num_support * hist
        elif name in ("reward_group_sum", "supermimic_root_height"):
            total += hist
        elif name == "terrain_height_scan":
            total += height_scan_grid[0] * height_scan_grid[1] * hist
        elif name == "terrain_boxes":
            total += 12 * 13 * hist
        else:
            return None
    return total


def _runnable_missing_fields(
    doc: Mapping[str, Any],
    *,
    terrain_enabled: bool | None = None,
    terrain_box_slots: int | None = None,
) -> list[str]:
    missing: list[str] = []
    training = doc.get("training")
    if not isinstance(training, Mapping) or not isinstance(training.get("use_amp"), bool):
        missing.append("training.use_amp (strict bool)")
    if not isinstance(training, Mapping) or not isinstance(training.get("log_dir"), str) or not training["log_dir"].strip():
        missing.append("training.log_dir (explicit non-empty output directory required)")
    algo = doc.get("algo") if isinstance(doc.get("algo"), Mapping) else {}
    for k in ("num_envs", "batch_size", "replay_buffer_n", "learning_starts", "gamma", "tau", "actor_lr", "critic_lr", "critic_hidden_dim", "num_atoms", "obs_normalization"):
        if algo.get(k) is None:
            missing.append(f"algo.{k}")
    ap = algo.get("algo_params") if isinstance(algo.get("algo_params"), Mapping) else {}
    for k in ("n_step", "reward_denominator_fixed", "gamma_ramp", "temp_target_entropy_anneal", "c51_per", "vector_c51", "actor_config"):
        if ap.get(k) is None:
            missing.append(f"algo.algo_params.{k}")
    ns_v = ap.get("n_step")
    if ns_v is not None and (isinstance(ns_v, bool) or not isinstance(ns_v, int) or ns_v not in _VALID_TRITON_N_STEPS):
        missing.append(f"algo.algo_params.n_step (Triton replay requires n_step in {sorted(_VALID_TRITON_N_STEPS)})")
    gr = ap.get("gamma_ramp")
    if isinstance(gr, Mapping):
        fg = gr.get("final_gamma")
        if not _is_real(fg) or not (0.0 < float(fg) < 1.0):
            missing.append("algo.algo_params.gamma_ramp.final_gamma")
    elif gr is not None:
        missing.append("algo.algo_params.gamma_ramp")
    ac = ap.get("actor_config")
    if isinstance(ac, Mapping):
        b = ac.get("builder")
        if not isinstance(b, str) or b.strip() not in _CANONICAL_ACTOR_BUILDERS:
            missing.append(f"algo.algo_params.actor_config.builder (must be one of {sorted(_CANONICAL_ACTOR_BUILDERS)})")
        kw = ac.get("kwargs")
        if not isinstance(kw, Mapping):
            missing.append("algo.algo_params.actor_config.kwargs")
        elif isinstance(b, str) and b.strip() in _CANONICAL_ACTOR_BUILDERS:
            if not _is_pos_int(kw.get("goal_dim")):
                missing.append("algo.algo_params.actor_config.kwargs.goal_dim")
    elif ac is not None:
        missing.append("algo.algo_params.actor_config")
    rbt = ap.get("replay_batch_transform")
    if not isinstance(rbt, Mapping) or not isinstance(rbt.get("builder"), str) or rbt["builder"].strip() != _CANONICAL_MIRROR_BUILDER:
        missing.append(f"algo.algo_params.replay_batch_transform.builder (must be {_CANONICAL_MIRROR_BUILDER!r})")
    else:
        rkw_chk = rbt.get("kwargs")
        if not isinstance(rkw_chk, Mapping):
            missing.append("algo.algo_params.replay_batch_transform.kwargs")
        else:
            for rk in ("probability", "actor_terms", "critic_terms", "joint_names", "body_names", "future_frames"):
                rv = rkw_chk.get(rk)
                if rv is None or (isinstance(rv, (list, tuple)) and len(rv) == 0):
                    missing.append(f"algo.algo_params.replay_batch_transform.kwargs.{rk}")
    env = doc.get("env") if isinstance(doc.get("env"), Mapping) else {}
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
            if act.get(k) is None:
                missing.append(f"env.actions.joint_pos.{k}")
        sc = act.get("scale")
        if sc is not None:
            if _is_pos_finite(sc):
                pass
            elif isinstance(sc, list):
                if not sc or not all(_is_pos_finite(x) for x in sc):
                    missing.append("env.actions.joint_pos.scale")
            elif isinstance(sc, Mapping):
                if not sc or not all(_is_pos_finite(v) for v in sc.values()):
                    missing.append("env.actions.joint_pos.scale")
            else:
                missing.append("env.actions.joint_pos.scale")
    bs = (
        env.get("observations", {}).get("critic", {}).get("terms", {}).get("body_support", {}).get("params", {})
        if isinstance(env.get("observations"), Mapping)
        else {}
    )
    if not isinstance(bs, Mapping) or not isinstance(bs.get("body_names"), list) or not bs["body_names"]:
        missing.append("env.observations.critic.terms.body_support.params.body_names")
    eng = doc.get("flashmimic") if isinstance(doc.get("flashmimic"), Mapping) else {}
    terr_on = bool(terrain_enabled) if terrain_enabled is not None else (eng.get("terrain_enabled") is True)
    actor_blind = bool(eng.get("actor_blind_terrain", env.get("actor_blind_terrain", False)))
    raw_slots = terrain_box_slots if terrain_box_slots is not None else eng.get("terrain_box_slots", 12)
    slots = int(raw_slots) if (not isinstance(raw_slots, bool) and isinstance(raw_slots, int) and raw_slots > 0) else 12
    if terr_on:
        if isinstance(ac, Mapping) and isinstance(ac.get("kwargs"), Mapping):
            hsd = ac["kwargs"].get("height_scan_dim", 0)
            if not actor_blind:
                if isinstance(hsd, bool) or not isinstance(hsd, int) or hsd != 121:
                    missing.append("algo.algo_params.actor_config.kwargs.height_scan_dim (must be 121 for non-blind terrain)")
            else:
                if isinstance(hsd, bool) or not isinstance(hsd, int) or hsd != 0:
                    missing.append("algo.algo_params.actor_config.kwargs.height_scan_dim (must be 0 for actor_blind_terrain=true)")
        obs_blk = env.get("observations") if isinstance(env.get("observations"), Mapping) else {}
        c_terms = obs_blk.get("critic", {}).get("terms", {}) if isinstance(obs_blk.get("critic"), Mapping) else {}
        if not isinstance(c_terms, Mapping) or "terrain_height_scan" not in c_terms or "terrain_boxes" not in c_terms:
            missing.append("env.observations.critic.terms.{terrain_height_scan,terrain_boxes}")
        elif isinstance(c_terms.get("terrain_boxes"), Mapping):
            tb_slots = c_terms["terrain_boxes"].get("params", {}).get("num_slots") if isinstance(c_terms["terrain_boxes"].get("params"), Mapping) else None
            if tb_slots is not None and (isinstance(tb_slots, bool) or int(tb_slots) != slots):
                missing.append(f"env.observations.critic.terms.terrain_boxes.params.num_slots (expected {slots})")
        a_terms_obs = obs_blk.get("actor", {}).get("terms") if isinstance(obs_blk.get("actor"), Mapping) else None
        if not actor_blind and (not isinstance(a_terms_obs, Mapping) or "terrain_height_scan" not in a_terms_obs):
            missing.append("env.observations.actor.terms.terrain_height_scan")
        elif actor_blind and isinstance(a_terms_obs, Mapping) and "terrain_height_scan" in a_terms_obs:
            missing.append("env.observations.actor.terms.terrain_height_scan (forbidden for actor_blind_terrain=true)")
    if isinstance(rbt, Mapping) and isinstance(rbt.get("kwargs"), Mapping):
        rkw = rbt["kwargs"]
        def _short(seq: Any, label: str = "terms") -> list[tuple[str, int]]:
            if not isinstance(seq, list):
                return []
            out: list[tuple[str, int]] = []
            for it in seq:
                if isinstance(it, (list, tuple)) and len(it) == 2 and isinstance(it[0], str) and _is_pos_int(it[1]):
                    if "." in it[0] or ":" in it[0]:
                        missing.append(
                            f"algo.algo_params.replay_batch_transform.kwargs.{label} "
                            f"(canonical short term ID required, got {it[0]!r})"
                        )
                        continue
                    out.append((it[0], int(it[1])))
            return out
        raw_hg = rkw.get("height_scan_grid", [11, 11])
        hg_ok = isinstance(raw_hg, (list, tuple)) and len(raw_hg) == 2 and all(_is_pos_int(x) for x in raw_hg)
        hgrid = (int(raw_hg[0]), int(raw_hg[1])) if hg_ok else (11, 11)
        ct_m = _short(rkw.get("critic_terms"), "critic_terms")
        at_m = _short(rkw.get("actor_terms"), "actor_terms")
        if terr_on:
            if not hg_ok or hgrid != (11, 11):
                missing.append(f"algo.algo_params.replay_batch_transform.kwargs.height_scan_grid (must be [11, 11], got {raw_hg!r})")
            if len(ct_m) < 2 or ct_m[-2:] != [("terrain_height_scan", 1), ("terrain_boxes", 1)]:
                missing.append("algo.algo_params.replay_batch_transform.kwargs.critic_terms (must end with terrain_height_scan + terrain_boxes)")
            if not actor_blind:
                if not at_m or at_m[-1] != ("terrain_height_scan", 1):
                    missing.append("algo.algo_params.replay_batch_transform.kwargs.actor_terms (must end with terrain_height_scan)")
            elif any(n == "terrain_height_scan" for n, _ in at_m):
                missing.append("algo.algo_params.replay_batch_transform.kwargs.actor_terms (terrain_height_scan forbidden when actor_blind_terrain=true)")
        if (
            isinstance(rkw.get("joint_names"), list) and rkw["joint_names"]
            and isinstance(rkw.get("body_names"), list) and rkw["body_names"]
            and at_m and ct_m
            and isinstance(bs, Mapping) and isinstance(bs.get("body_names"), list) and bs["body_names"]
        ):
            uses_body_support = any(n == "robot_body_support" for n, _ in ct_m)
            if uses_body_support and "ReplayMirrorTransform" in str(rbt.get("builder", "")):
                sup_names_raw = rkw.get("support_body_names")
                if not isinstance(sup_names_raw, list) or len(sup_names_raw) == 0:
                    missing.append(
                        "algo.algo_params.replay_batch_transform.kwargs.support_body_names "
                        "(explicit non-empty list required; ReplayMirrorTransform defaults to body_names)"
                    )
                elif sup_names_raw != bs["body_names"]:
                    missing.append(
                        "algo.algo_params.replay_batch_transform.kwargs.support_body_names "
                        "(must match env.observations.critic.terms.body_support.params.body_names)"
                    )
                sup_log_raw = rkw.get("support_include_log_force")
                if not isinstance(sup_log_raw, bool):
                    missing.append(
                        "algo.algo_params.replay_batch_transform.kwargs.support_include_log_force "
                        "(explicit strict bool required; ReplayMirrorTransform defaults to false)"
                    )
                elif isinstance(bs.get("include_log_force"), bool) and sup_log_raw != bs["include_log_force"]:
                    missing.append(
                        "algo.algo_params.replay_batch_transform.kwargs.support_include_log_force "
                        f"({sup_log_raw!r} != env body_support.include_log_force {bs['include_log_force']!r})"
                    )

            # Derive expected Actor/Critic widths independently from RobotSpec + env body_support
            # (never from the mirror kwargs under inspection).
            robot_name = eng.get("robot") or env.get("robot") or "g1_29dof"
            if isinstance(robot_name, str) and robot_name in _ROBOT_SPEC_DIMS:
                spec_dof, spec_nb = _ROBOT_SPEC_DIMS[robot_name]
            else:
                act_names = act.get("actuator_names") if isinstance(act, Mapping) else None
                spec_dof = len(act_names) if isinstance(act_names, list) and act_names else len(rkw["joint_names"])
                mp_bodies = (
                    env.get("commands", {}).get("motion", {}).get("params", {}).get("body_names")
                    if isinstance(env.get("commands"), Mapping)
                    else None
                )
                spec_nb = len(mp_bodies) if isinstance(mp_bodies, list) and mp_bodies else 14
            env_ns = len(bs["body_names"])
            base_a = 270 + 51 * spec_dof
            base_c = 251 + 9 * spec_nb + 50 * spec_dof + 12 * env_ns
            exp_a = base_a + (121 if (terr_on and not actor_blind) else 0)
            exp_c = base_c + ((121 + 13 * slots) if terr_on else 0)

            # Match ReplayMirrorTransform.__init__ runtime defaults (support_body_names -> body_names,
            # support_include_log_force -> False) so omitted fields are never masked.
            dof_n = len(rkw["joint_names"])
            nb_n = len(rkw["body_names"])
            ff_n = int(rkw.get("future_frames", 10)) if _is_pos_int(rkw.get("future_frames", 10)) else 10
            sup_names = rkw.get("support_body_names")
            ns_n = len(sup_names) if isinstance(sup_names, list) and sup_names else nb_n
            inc_log = bool(rkw["support_include_log_force"]) if isinstance(rkw.get("support_include_log_force"), bool) else False
            got_a = _mirror_terms_width(at_m, dof=dof_n, num_bodies=nb_n, future_frames=ff_n, num_support=ns_n, include_log_force=inc_log, height_scan_grid=hgrid)
            got_c = _mirror_terms_width(ct_m, dof=dof_n, num_bodies=nb_n, future_frames=ff_n, num_support=ns_n, include_log_force=inc_log, height_scan_grid=hgrid)
            if got_a is not None and got_a != exp_a:
                missing.append(f"replay_batch_transform actor mirror width ({got_a} != expected {exp_a})")
            if got_c is not None and got_c != exp_c:
                missing.append(f"replay_batch_transform critic mirror width ({got_c} != expected {exp_c})")
    return missing


def check_config(
    path: Path,
    *,
    base_config: Path | None = None,
    allow_uniform_fallback: bool = False,
    verify_paths: bool = False,
    require_runnable: bool = False,
    allow_custom_robot: bool = False,
    core_index_override: str | None = None,
    progress_clock_override: str | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    raw = _load_structured(path)
    top_allowed = (
        _ALLOWED_TOP_KEYS | frozenset({"schema", "robot"})
        if isinstance(raw.get("config"), Mapping)
        else _ALLOWED_TOP_KEYS
    )
    _check_unknown("top-level", raw, top_allowed, errors)
    _check_explicit_motion_param_conflicts(raw, errors)
    _validate_dotted_targets(raw, errors)

    if base_config is not None:
        base_raw = _load_structured(base_config)
        doc = deepcopy(dict(base_raw["config"] if isinstance(base_raw.get("config"), Mapping) else base_raw))
        overlay = deepcopy(dict(raw["config"] if isinstance(raw.get("config"), Mapping) else raw))
        explicit_env_delay: set[str] = set()
        if isinstance(overlay.get("env"), Mapping):
            for dk in ("control_delay_prob", "control_delay_prob_start", "control_delay_ramp"):
                if dk in overlay["env"] and overlay["env"][dk] is not None:
                    explicit_env_delay.add(dk)
        if isinstance(overlay.get("env_overrides"), Mapping):
            for dk in ("control_delay_prob", "control_delay_prob_start", "control_delay_ramp"):
                if f"env.{dk}" in overlay["env_overrides"] and overlay["env_overrides"][f"env.{dk}"] is not None:
                    explicit_env_delay.add(dk)
        for sec in ("algo", "training", "env", "reward", "runtime", "flashmimic", "schedule", "seeds"):
            if sec in overlay and isinstance(overlay[sec], Mapping):
                doc.setdefault(sec, {})
                if isinstance(doc[sec], dict):
                    _deep_merge(doc[sec], overlay[sec])
        ov_ent = (
            overlay.get("algo", {}).get("algo_params", {}).get("temp_target_entropy_anneal")
            if isinstance(overlay.get("algo"), Mapping)
            and isinstance(overlay.get("algo", {}).get("algo_params"), Mapping)
            else None
        )
        if isinstance(ov_ent, Mapping):
            base_ent = doc.get("algo", {}).get("algo_params", {}).get("temp_target_entropy_anneal")
            if isinstance(base_ent, dict):
                if "final_sigma" in ov_ent and "final" not in ov_ent:
                    base_ent.pop("final", None)
                elif "final" in ov_ent and "final_sigma" not in ov_ent:
                    base_ent.pop("final_sigma", None)
        for bname, prefix in _OVERRIDE_PREFIX.items():
            blk = overlay.get(bname)
            if isinstance(blk, Mapping):
                for dk, dv in blk.items():
                    if not isinstance(dk, str) or not dk.startswith(prefix):
                        errors.append(f"Key {dk!r} in {bname} must start with {prefix!r}")
                    else:
                        _set_dotted(doc, dk, dv)
        critic_obs = overlay.get("critic_observations")
        if isinstance(critic_obs, Mapping) and "robot_body_support" in critic_obs:
            spec_entry = critic_obs["robot_body_support"]
            terms = doc.setdefault("env", {}).setdefault("observations", {}).setdefault("critic", {}).setdefault("terms", {})
            if spec_entry is None:
                terms.pop("body_support", None)
            elif isinstance(spec_entry, Mapping):
                existing_bs = terms.get("body_support") if isinstance(terms.get("body_support"), Mapping) else {}
                existing_params = deepcopy(dict(existing_bs.get("params") or {})) if isinstance(existing_bs.get("params"), Mapping) else {}
                override_params = dict(spec_entry.get("params") or {}) if isinstance(spec_entry.get("params"), Mapping) else {}
                params = _deep_merge(existing_params, override_params)
                base_func = existing_bs.get("func")
                terms["body_support"] = {
                    "func": base_func if isinstance(base_func, str) and base_func.strip() else "robot_body_support",
                    "params": params,
                    "history_length": int(spec_entry.get("history_length", existing_bs.get("history_length", 4))),
                }
        ov_fm = overlay.get("flashmimic") if isinstance(overlay.get("flashmimic"), Mapping) else {}
        for dk in ("control_delay_prob", "control_delay_prob_start", "control_delay_ramp"):
            if dk in ov_fm and ov_fm[dk] is not None and dk not in explicit_env_delay:
                doc.setdefault("env", {})[dk] = deepcopy(ov_fm[dk])
        if "motion_table_storage" in ov_fm and ov_fm["motion_table_storage"] is not None:
            ov_mp = (
                overlay.get("env", {}).get("commands", {}).get("motion", {}).get("params", {})
                if isinstance(overlay.get("env"), Mapping)
                and isinstance(overlay.get("env", {}).get("commands"), Mapping)
                and isinstance(overlay.get("env", {}).get("commands", {}).get("motion"), Mapping)
                else {}
            )
            ov_env_ov = overlay.get("env_overrides") if isinstance(overlay.get("env_overrides"), Mapping) else {}
            explicit_mp_storage = (
                "env.commands.motion.params.motion_table_storage" in ov_env_ov
                or (isinstance(ov_mp, Mapping) and "motion_table_storage" in ov_mp)
            )
            if not explicit_mp_storage:
                doc.setdefault("env", {}).setdefault("commands", {}).setdefault("motion", {}).setdefault("params", {})[
                    "motion_table_storage"
                ] = str(ov_fm["motion_table_storage"]).strip().lower()
        mirror_cfg = doc.get("algo", {}).get("algo_params", {}).get("replay_batch_transform")
        if isinstance(mirror_cfg, dict):
            mkw = mirror_cfg.setdefault("kwargs", {})
            bs_merged = doc.get("env", {}).get("observations", {}).get("critic", {}).get("terms", {}).get("body_support")
            if isinstance(bs_merged, Mapping) and isinstance(bs_merged.get("params"), Mapping):
                bp = bs_merged["params"]
                if "body_names" in bp:
                    mkw.setdefault("support_body_names", list(bp["body_names"]))
                mkw.setdefault("support_include_log_force", bool(bp.get("include_log_force", True)))
    elif isinstance(raw.get("config"), Mapping):
        doc = deepcopy(dict(raw["config"]))
        _check_unknown("config", doc, _ALLOWED_TOP_KEYS, errors)
        for k in ("flashmimic", "schedule", "seeds"):
            if k in raw and k not in doc:
                doc[k] = deepcopy(raw[k])
    else:
        doc = deepcopy(dict(raw))
        for bname, prefix in _OVERRIDE_PREFIX.items():
            blk = doc.get(bname)
            if blk is not None:
                if not isinstance(blk, Mapping):
                    errors.append(f"{bname} must be a mapping")
                else:
                    for dk, dv in blk.items():
                        if not isinstance(dk, str) or not dk.startswith(prefix):
                            errors.append(f"Key {dk!r} in {bname} must start with {prefix!r}")
                        else:
                            _set_dotted(doc, dk, dv)

    _validate_dotted_targets(doc, errors)

    runtime_doc = doc.get("runtime")
    if runtime_doc is not None:
        if not isinstance(runtime_doc, Mapping):
            errors.append(f"runtime must be a mapping, got {type(runtime_doc).__name__}")
        else:
            _check_unknown("runtime", runtime_doc, _ALLOWED_RUNTIME_KEYS, errors)
            for rk, rv in runtime_doc.items():
                if rv is not None and not isinstance(rv, bool):
                    errors.append(f"runtime.{rk} must be a strict bool, got {rv!r}")

    if isinstance(doc.get("env"), Mapping):
        _check_unknown("env", doc["env"], _ALLOWED_ENV_KEYS, errors)
        acts_blk = doc["env"].get("actions")
        if isinstance(acts_blk, Mapping) and isinstance(acts_blk.get("joint_pos"), Mapping):
            _check_unknown("env.actions.joint_pos", acts_blk["joint_pos"], _ALLOWED_ACTION_JOINT_POS_KEYS, errors)

    engine_key = "flashmimic"
    eng = doc.get(engine_key)
    if eng is None:
        eng = {}
    elif not isinstance(eng, Mapping):
        errors.append(f"{engine_key} must be a mapping, got {type(eng).__name__}")
        eng = {}
    else:
        _check_unknown(engine_key, eng, _ALLOWED_ENGINE_KEYS, errors)

    sched = doc.get("schedule")
    if sched is not None:
        if not isinstance(sched, Mapping):
            errors.append(f"schedule must be a mapping, got {type(sched).__name__}")
            sched = {}
        else:
            _check_unknown("schedule", sched, _ALLOWED_SCHEDULE_KEYS, errors)
    else:
        sched = {}

    algo = doc.get("algo")
    if not isinstance(algo, Mapping):
        errors.append("Missing or non-mapping 'algo' section")
        algo = {}
    else:
        _check_unknown("algo", algo, _ALLOWED_ALGO_KEYS, errors)

    ap = algo.get("algo_params") if isinstance(algo.get("algo_params"), Mapping) else {}
    if "algo_params" in algo and not isinstance(algo["algo_params"], Mapping):
        errors.append("algo.algo_params must be a mapping")
    else:
        _check_unknown("algo.algo_params", ap, _ALLOWED_ALGO_PARAMS_KEYS, errors)
        for sub_key, allowed in _ALLOWED_SUB_KEYS.items():
            sub_val = ap.get(sub_key)
            if sub_val is not None:
                if not isinstance(sub_val, Mapping):
                    errors.append(f"algo.algo_params.{sub_key} must be a mapping")
                else:
                    _check_unknown(f"algo.algo_params.{sub_key}", sub_val, allowed, errors)

    # Training section, engine identifier, canonical builders/URIs, and Triton n_step runtime constraints
    training_doc = doc.get("training")
    if training_doc is not None:
        if not isinstance(training_doc, Mapping):
            errors.append(f"training must be a mapping, got {type(training_doc).__name__}")
        else:
            _check_unknown("training", training_doc, _ALLOWED_TRAINING_KEYS, errors)
            sp1g_doc = training_doc.get("single_process_1g")
            if sp1g_doc is not None:
                if not isinstance(sp1g_doc, Mapping):
                    errors.append(f"training.single_process_1g must be a mapping, got {type(sp1g_doc).__name__}")
                else:
                    _check_unknown("training.single_process_1g", sp1g_doc, _ALLOWED_SINGLE_PROCESS_KEYS, errors)
            tname = training_doc.get("task_name")
            if tname is not None and str(tname) not in _CANONICAL_TASK_NAMES:
                errors.append(f"Unsupported training.task_name={tname!r}; expected one of {sorted(_CANONICAL_TASK_NAMES)}")

    raw_engine = eng.get("engine")
    if raw_engine is not None and (not isinstance(raw_engine, str) or raw_engine.strip() not in _ALLOWED_ENGINE_NAMES):
        errors.append(f"Unsupported {engine_key}.engine={raw_engine!r}; expected one of {sorted(_ALLOWED_ENGINE_NAMES)}")

    env_scene = doc.get("env", {}).get("scene") if isinstance(doc.get("env"), Mapping) else None
    if isinstance(env_scene, Mapping):
        mf = env_scene.get("model_file")
        if isinstance(mf, str) and "://" in mf and mf != _CANONICAL_SCENE_URI:
            errors.append(f"Unsupported env.scene.model_file URI {mf!r}; expected {_CANONICAL_SCENE_URI!r}")

    if ap.get("n_step") is not None:
        ns_val = ap["n_step"]
        if isinstance(ns_val, bool) or not isinstance(ns_val, int) or ns_val not in _VALID_TRITON_N_STEPS:
            errors.append(
                f"Unsupported algo.algo_params.n_step={ns_val!r}: Triton replay requires n_step in {sorted(_VALID_TRITON_N_STEPS)}"
            )
    if isinstance(ap.get("actor_config"), Mapping) and ap["actor_config"].get("builder") is not None:
        ac_b = ap["actor_config"]["builder"]
        if not isinstance(ac_b, str) or ac_b.strip() not in _CANONICAL_ACTOR_BUILDERS:
            errors.append(
                f"Unsupported algo.algo_params.actor_config.builder={ac_b!r}; expected one of {sorted(_CANONICAL_ACTOR_BUILDERS)}"
            )
    if isinstance(ap.get("replay_batch_transform"), Mapping) and ap["replay_batch_transform"].get("builder") is not None:
        rbt_b = ap["replay_batch_transform"]["builder"]
        if not isinstance(rbt_b, str) or rbt_b.strip() != _CANONICAL_MIRROR_BUILDER:
            errors.append(
                f"Unsupported algo.algo_params.replay_batch_transform.builder={rbt_b!r}; expected {_CANONICAL_MIRROR_BUILDER!r}"
            )

    # Robot & task_name reconciliation (including wrapper robot and actuator count)
    outer_robot = raw.get("robot") if isinstance(raw.get("config"), Mapping) else None
    robot_sources: list[tuple[str, str]] = []
    if outer_robot is not None:
        if not isinstance(outer_robot, str) or not outer_robot.strip():
            errors.append(f"Invalid wrapper robot identifier: {outer_robot!r}")
        else:
            robot_sources.append(("wrapper.robot", outer_robot.strip()))
    if eng.get("robot") is not None:
        if not isinstance(eng["robot"], str) or not eng["robot"].strip():
            errors.append(f"Invalid {engine_key}.robot identifier: {eng['robot']!r}")
        else:
            robot_sources.append((f"{engine_key}.robot", eng["robot"].strip()))
    env_for_rob = doc.get("env") if isinstance(doc.get("env"), Mapping) else {}
    if env_for_rob.get("robot") is not None:
        if not isinstance(env_for_rob["robot"], str) or not env_for_rob["robot"].strip():
            errors.append(f"Invalid env.robot identifier: {env_for_rob['robot']!r}")
        else:
            robot_sources.append(("env.robot", env_for_rob["robot"].strip()))
    jp_for_rob = env_for_rob.get("actions", {}).get("joint_pos") if isinstance(env_for_rob.get("actions"), Mapping) else None
    if isinstance(jp_for_rob, Mapping) and jp_for_rob.get("robot") is not None:
        robot_sources.append(("env.actions.joint_pos.robot", str(jp_for_rob["robot"]).strip()))
    mp_for_rob = (
        env_for_rob.get("commands", {}).get("motion", {}).get("params")
        if isinstance(env_for_rob.get("commands"), Mapping) and isinstance(env_for_rob.get("commands", {}).get("motion"), Mapping)
        else None
    )
    if isinstance(mp_for_rob, Mapping) and mp_for_rob.get("robot") is not None:
        robot_sources.append(("env.commands.motion.params.robot", str(mp_for_rob["robot"]).strip()))
    if isinstance(training_doc, Mapping) and isinstance(training_doc.get("task_name"), str):
        tname_s = training_doc["task_name"]
        if tname_s in _CANONICAL_TASK_ROBOTS and not allow_custom_robot:
            robot_sources.append((f"training.task_name({tname_s})", _CANONICAL_TASK_ROBOTS[tname_s]))
    if not allow_custom_robot and isinstance(jp_for_rob, Mapping) and jp_for_rob.get("actuator_names") is not None:
        raw_act_names = jp_for_rob["actuator_names"]
        if (
            not isinstance(raw_act_names, (list, tuple))
            or not raw_act_names
            or not all(isinstance(n, str) and n for n in raw_act_names)
        ):
            errors.append(
                f"env.actions.joint_pos.actuator_names must be a non-empty list of joint names, got {raw_act_names!r}"
            )
        else:
            matched_robot: str | None = None
            try:
                from flashmimic.robots import REGISTERED_ROBOT_SPECS

                matched = [spec.name for spec in REGISTERED_ROBOT_SPECS if tuple(raw_act_names) == spec.joints]
                if len(matched) == 1:
                    matched_robot = matched[0]
            except ImportError:
                _g1_joints = (
                    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
                    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
                    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
                    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
                    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
                    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
                    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
                    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
                    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
                )
                _t800_joints = (
                    "J00_HIP_PITCH_L", "J01_HIP_ROLL_L", "J02_HIP_YAW_L", "J03_KNEE_PITCH_L",
                    "J04_ANKLE_PITCH_L", "J05_ANKLE_ROLL_L", "J06_HIP_PITCH_R", "J07_HIP_ROLL_R",
                    "J08_HIP_YAW_R", "J09_KNEE_PITCH_R", "J10_ANKLE_PITCH_R", "J11_ANKLE_ROLL_R",
                    "J12_TORSO_YAW", "J13_SHOULDER_PITCH_L", "J14_SHOULDER_ROLL_L", "J15_SHOULDER_YAW_L",
                    "J16_ELBOW_PITCH_L", "J17_ELBOW_YAW_L", "J18_SHOULDER_PITCH_R", "J19_SHOULDER_ROLL_R",
                    "J20_SHOULDER_YAW_R", "J21_ELBOW_PITCH_R", "J22_ELBOW_YAW_R", "J23_HEAD_PITCH", "J24_HEAD_YAW",
                )
                if tuple(raw_act_names) == _g1_joints:
                    matched_robot = "g1_29dof"
                elif tuple(raw_act_names) == _t800_joints:
                    matched_robot = "engineai_t800_25dof"
            if matched_robot is not None:
                robot_sources.append(("env.actions.joint_pos.actuator_names", matched_robot))
            else:
                errors.append(
                    "env.actions.joint_pos.actuator_names does not match any registered robot's "
                    f"canonical joint order ({len(raw_act_names)} entries)"
                )

    distinct_robots = {rob for _, rob in robot_sources}
    if len(distinct_robots) > 1:
        detail = ", ".join(f"{lbl}={rob!r}" for lbl, rob in robot_sources)
        errors.append(f"Conflicting robot/task declarations: {detail}")

    robot = robot_sources[0][1] if robot_sources else "g1_29dof"
    if not allow_custom_robot and robot not in _KNOWN_ROBOTS:
        errors.append(f"Unknown built-in robot {robot!r}; expected one of {sorted(_KNOWN_ROBOTS)} or pass --allow-custom-robot")

    # Core numeric & seed requirements (parity with runner.py!)
    if algo.get("seed") is not None and (isinstance(algo["seed"], bool) or not isinstance(algo["seed"], int)):
        errors.append(f"algo.seed must be an int, got {algo['seed']!r}")
    if isinstance(doc.get("seeds"), Mapping):
        for sk, sv in doc["seeds"].items():
            if isinstance(sv, bool) or not isinstance(sv, int):
                errors.append(f"seeds.{sk} must be an int, got {sv!r}")
    if not _is_pos_int(algo.get("num_envs")):
        errors.append(f"algo.num_envs must be an integer >= 1, got {algo.get('num_envs')!r}")
    if not _is_pos_int(algo.get("batch_size")):
        errors.append(f"algo.batch_size must be an integer >= 1, got {algo.get('batch_size')!r}")

    # Single-source schedule conflict checks (matching runner._sync_schedule_into_doc!)
    env_doc = doc.get("env") if isinstance(doc.get("env"), Mapping) else {}
    per_doc = ap.get("c51_per") if isinstance(ap.get("c51_per"), Mapping) else {}
    ent_doc = ap.get("temp_target_entropy_anneal") if isinstance(ap.get("temp_target_entropy_anneal"), Mapping) else {}
    for skey, tmap, tkey, label in (
        ("per_alpha_end", per_doc, "alpha", "algo.algo_params.c51_per.alpha"),
        ("per_alpha_start", per_doc, "alpha_start", "algo.algo_params.c51_per.alpha_start"),
        ("per_alpha_anneal_steps", per_doc, "alpha_anneal_steps", "algo.algo_params.c51_per.alpha_anneal_steps"),
        ("per_beta_start", per_doc, "beta_start", "algo.algo_params.c51_per.beta_start"),
        ("per_beta_end", per_doc, "beta_end", "algo.algo_params.c51_per.beta_end"),
        ("per_beta_anneal_steps", per_doc, "beta_anneal_steps", "algo.algo_params.c51_per.beta_anneal_steps"),
        ("entropy_anneal_start_step", ent_doc, "start", "algo.algo_params.temp_target_entropy_anneal.start"),
        ("entropy_anneal_end_step", ent_doc, "end", "algo.algo_params.temp_target_entropy_anneal.end"),
        ("control_delay_prob_end", eng, "control_delay_prob", f"{engine_key}.control_delay_prob"),
        ("control_delay_prob_start", eng, "control_delay_prob_start", f"{engine_key}.control_delay_prob_start"),
        ("control_delay_ramp", eng, "control_delay_ramp", f"{engine_key}.control_delay_ramp"),
        ("control_delay_prob_end", env_doc, "control_delay_prob", "env.control_delay_prob"),
        ("control_delay_prob_start", env_doc, "control_delay_prob_start", "env.control_delay_prob_start"),
        ("control_delay_ramp", env_doc, "control_delay_ramp", "env.control_delay_ramp"),
        ("terrain_prob_knots", eng, "terrain_prob_knots", f"{engine_key}.terrain_prob_knots"),
        ("actor_update_every", ap, "actor_update_every", "algo.algo_params.actor_update_every"),
    ):
        if skey in sched and sched[skey] is not None and tkey in tmap and tmap[tkey] is not None:
            if tmap[tkey] != sched[skey]:
                errors.append(f"Conflicting schedule.{skey}={sched[skey]!r} vs {label}={tmap[tkey]!r}")
    for dkey in ("control_delay_prob", "control_delay_prob_start", "control_delay_ramp"):
        if dkey in env_doc and env_doc[dkey] is not None and dkey in eng and eng[dkey] is not None:
            if env_doc[dkey] != eng[dkey]:
                errors.append(f"Conflicting env.{dkey}={env_doc[dkey]!r} vs {engine_key}.{dkey}={eng[dkey]!r}")
    if algo.get("resume") is True or algo.get("load_run") is not None:
        errors.append("algo.resume / algo.load_run are not supported in public runner yet")
    raw_ckpt_sel = eng.get("checkpoint_selection")
    if raw_ckpt_sel is not None:
        if not isinstance(raw_ckpt_sel, str) or raw_ckpt_sel.strip().lower() not in ("ema", "swa"):
            errors.append(f"{engine_key}.checkpoint_selection must be 'ema' or 'swa', got {raw_ckpt_sel!r}")

    rb_n = algo.get("replay_buffer_n")
    lstarts = algo.get("learning_starts")
    if rb_n is not None and not _is_pos_int(rb_n):
        errors.append(f"algo.replay_buffer_n must be int >= 1, got {rb_n!r}")
    if lstarts is not None and not _is_nonneg_int(lstarts):
        errors.append(f"algo.learning_starts must be int >= 0, got {lstarts!r}")
    if _is_pos_int(rb_n) and _is_nonneg_int(lstarts) and int(lstarts) > int(rb_n):
        errors.append(f"Unreachable learning_starts={lstarts} > replay_buffer_n={rb_n}")

    # Strict booleans
    for bkey in (
        "fast_env", "direct_mirror", "fused_add_step", "fast_pipeline", "allow_uniform_fallback",
        "allow_early_entropy_anneal", "terrain_enabled", "actor_blind_terrain",
        "use_terrain_ground_z", "terrain_termination",
    ):
        if bkey in eng and eng[bkey] is not None:
            _check_strict_bool(f"{engine_key}.{bkey}", eng[bkey], errors)
    for bkey in ("allow_early_entropy_anneal", "swa_include_final"):
        if bkey in sched and sched[bkey] is not None:
            _check_strict_bool(f"schedule.{bkey}", sched[bkey], errors)

    # Explicit updates_per_env_step / inner updates_per_step validation
    fm_upes, fm_ups = eng.get("updates_per_env_step"), eng.get("updates_per_step")
    algo_upes, algo_ups = algo.get("updates_per_env_step"), algo.get("updates_per_step")
    for name, val in (
        (f"{engine_key}.updates_per_env_step", fm_upes),
        (f"{engine_key}.updates_per_step", fm_ups),
        ("algo.updates_per_env_step", algo_upes),
        ("algo.updates_per_step", algo_ups),
    ):
        if val is not None and not _is_pos_int(val):
            errors.append(f"{name} must be int >= 1, got {val!r}")
    if algo_ups is not None and algo_ups != 1:
        errors.append(f"Unsupported inner algo.updates_per_step={algo_ups} (inner update cycle requires 1; set updates_per_env_step)")
    if fm_upes is not None and fm_ups is not None and fm_upes != fm_ups:
        errors.append(f"Conflicting {engine_key} updates_per_env_step ({fm_upes}) vs updates_per_step ({fm_ups})")
    fm_eff = fm_upes if fm_upes is not None else fm_ups
    if fm_eff is not None and algo_upes is not None and fm_eff != algo_upes:
        errors.append(f"Conflicting {engine_key} ({fm_eff}) vs algo.updates_per_env_step ({algo_upes})")
    if fm_eff is not None or algo_upes is not None:
        resolved_upes = fm_eff if fm_eff is not None else algo_upes
    elif algo_ups == 1:
        resolved_upes = 1
    else:
        resolved_upes = None
    if resolved_upes is None:
        errors.append("Explicit updates_per_env_step is required; refusing silent default 1")

    env_steps_per_update = eng.get("env_steps_per_update", 1)
    if not _is_pos_int(env_steps_per_update):
        errors.append(f"{engine_key}.env_steps_per_update must be int >= 1")
    sp1g = doc.get("training", {}).get("single_process_1g", {}) if isinstance(doc.get("training"), Mapping) else {}
    overlap = sp1g.get("overlap_streams", True) if isinstance(sp1g, Mapping) else True
    if not isinstance(overlap, bool):
        errors.append(f"training.single_process_1g.overlap_streams must be strict bool, got {overlap!r}")
    elif overlap and _is_pos_int(env_steps_per_update) and env_steps_per_update > 1:
        errors.append(f"Unsupported overlap_streams=True with env_steps_per_update={env_steps_per_update}")

    # Progress clock
    pclock = progress_clock_override or sched.get("progress_clock") or eng.get("progress_clock")
    wall_mins = eng.get("wall_clock_minutes")
    horizon_s = sched.get("horizon_seconds", float(wall_mins) * 60.0 if _is_real(wall_mins) else None)
    total_updates = sched.get("total_updates") or eng.get("total_updates") or eng.get("schedule_steps") or algo.get("max_iterations")
    if pclock is None:
        pclock = "wall_clock" if horizon_s is not None else ("updates" if total_updates is not None else None)
    if pclock not in ("wall_clock", "updates"):
        errors.append(f"progress_clock must resolve to 'wall_clock' or 'updates', got {pclock!r}")
    elif pclock == "wall_clock" and (not _is_real(horizon_s) or float(horizon_s) <= 0.0):
        errors.append("progress_clock='wall_clock' requires positive wall_clock_minutes or horizon_seconds")
    elif pclock == "updates" and not _is_pos_int(total_updates):
        errors.append("progress_clock='updates' requires positive total_updates / schedule_steps / max_iterations")

    # Delay, offsets, reward mode, friction, wrist DR, terrain knots
    for dname, dval in (
        ("control_delay_prob", sched.get("control_delay_prob_end", eng.get("control_delay_prob", 0.0))),
        ("control_delay_prob_start", sched.get("control_delay_prob_start", eng.get("control_delay_prob_start", 0.0))),
    ):
        if dval is not None and (not _is_real(dval) or not (0.0 <= float(dval) <= 1.0)):
            errors.append(f"{dname} must be finite in [0, 1], got {dval!r}")
    dramp = sched.get("control_delay_ramp", eng.get("control_delay_ramp"))
    if dramp is not None:
        if not isinstance(dramp, list) or len(dramp) != 2 or not all(_is_real(x) for x in dramp) or not (0.0 <= float(dramp[0]) <= float(dramp[1]) <= 1.0):
            errors.append(f"Invalid control_delay_ramp: {dramp!r}")

    offsets = eng.get("future_frame_offsets")
    if offsets is not None:
        if (
            not isinstance(offsets, list)
            or len(offsets) != 10
            or any(not _is_pos_int(x) for x in offsets)
            or offsets[0] != 1
            or any(b <= a for a, b in zip(offsets, offsets[1:]))
        ):
            errors.append(f"Invalid future_frame_offsets: {offsets!r}")

    fine_mode = eng.get("fine_local_reward")
    if fine_mode is not None and fine_mode is not False and fine_mode not in ("off", "dual", "dual_ee"):
        errors.append(f"Invalid fine_local_reward: {fine_mode!r}")

    fric = eng.get("friction_stratified")
    if fric is not None and (not isinstance(fric, list) or len(fric) != 5):
        errors.append(f"Invalid friction_stratified (need len 5): {fric!r}")
    wdr = eng.get("wrist_load_dr")
    if wdr is not None and (not isinstance(wdr, list) or len(wdr) != 2):
        errors.append(f"Invalid wrist_load_dr (need len 2): {wdr!r}")

    knots = sched.get("terrain_prob_knots", eng.get("terrain_prob_knots"))
    has_terr_ramp = any(eng.get(k) is not None for k in ("terrain_prob_start", "terrain_prob_end", "terrain_ramp_frac"))
    if knots is not None and has_terr_ramp:
        errors.append("Specify either terrain_prob_knots or terrain_prob_start/end/ramp_frac, not both")
    if has_terr_ramp:
        for rk in ("terrain_prob_start", "terrain_prob_end"):
            rv = eng.get(rk)
            if rv is not None and (not _is_real(rv) or not (0.0 <= float(rv) <= 1.0)):
                errors.append(f"{engine_key}.{rk} must be finite in [0, 1], got {rv!r}")
        rf = eng.get("terrain_ramp_frac")
        if rf is not None:
            if not isinstance(rf, list) or len(rf) != 2 or not all(_is_real(x) for x in rf) or not (0.0 <= float(rf[0]) <= float(rf[1]) <= 1.0):
                errors.append(f"Invalid {engine_key}.terrain_ramp_frac: {rf!r}")
    if knots is not None:
        if not isinstance(knots, list) or not knots:
            errors.append("terrain_prob_knots must be a non-empty list of [frac, prob] pairs")
        else:
            prev_f = -1.0
            for idx, item in enumerate(knots):
                if not isinstance(item, list) or len(item) != 2 or not all(_is_real(x) for x in item):
                    errors.append(f"terrain_prob_knots[{idx}] must be finite [frac, prob]")
                    break
                f_val, p_val = float(item[0]), float(item[1])
                if not (0.0 <= f_val <= 1.0 and 0.0 <= p_val <= 1.0) or f_val <= prev_f:
                    errors.append(f"Invalid or non-increasing terrain_prob_knots[{idx}]: {item!r}")
                    break
                prev_f = f_val

    terr_slots = eng.get("terrain_box_slots", 0)
    if isinstance(terr_slots, bool) or not isinstance(terr_slots, int) or not (0 <= terr_slots <= 12):
        errors.append(f"terrain_box_slots must be int in [0, 12], got {terr_slots!r}")
    terr_enabled = eng.get("terrain_enabled") if isinstance(eng.get("terrain_enabled"), bool) else (knots is not None or has_terr_ramp or (isinstance(terr_slots, int) and terr_slots > 0))
    if eng.get("terrain_enabled") is False and (knots is not None or has_terr_ramp or (isinstance(terr_slots, int) and terr_slots > 0)):
        errors.append("terrain_enabled=false conflicts with terrain_prob_knots/ramp or terrain_box_slots > 0")

    # Target entropy exact schema + early-anneal check (including schedule-level!)
    min_ent = sched.get("min_entropy_start_frac", eng.get("min_entropy_start_frac", 0.20))
    if not _is_real(min_ent) or not (0.0 <= float(min_ent) <= 1.0):
        errors.append(f"min_entropy_start_frac must be in [0, 1], got {min_ent!r}")
        min_ent_f = 0.20
    else:
        min_ent_f = float(min_ent)
    allow_early = (sched.get("allow_early_entropy_anneal") is True) or (eng.get("allow_early_entropy_anneal") is True)

    ent = ap.get("temp_target_entropy_anneal") if isinstance(ap.get("temp_target_entropy_anneal"), Mapping) else {}
    if ent:
        if set(ent.keys()) not in ({"start", "end", "final"}, {"start", "end", "final_sigma"}):
            errors.append("temp_target_entropy_anneal requires 'start', 'end', and exactly one of 'final' or 'final_sigma'")
        elif _is_nonneg_int(ent.get("start")) and _is_pos_int(ent.get("end")):
            if int(ent["start"]) >= int(ent["end"]):
                errors.append(f"temp_target_entropy_anneal start ({ent['start']}) >= end ({ent['end']})")
            elif _is_pos_int(total_updates):
                if int(ent["end"]) > int(total_updates):
                    errors.append(f"temp_target_entropy_anneal end ({ent['end']}) > total_updates ({total_updates})")
                else:
                    s_frac = float(ent["start"]) / float(total_updates)
                    if s_frac < min_ent_f and not allow_early:
                        errors.append(f"Early target entropy annealing ({s_frac:.3f} < {min_ent_f:.3f})")
    if "entropy_anneal_start_frac" in sched or "entropy_anneal_end_frac" in sched:
        sf = sched.get("entropy_anneal_start_frac")
        ef = sched.get("entropy_anneal_end_frac")
        if sf is not None:
            if not _is_real(sf) or not (0.0 <= float(sf) <= 1.0):
                errors.append(f"Invalid schedule.entropy_anneal_start_frac: {sf!r}")
            elif float(sf) < min_ent_f and not allow_early:
                errors.append(f"Early target entropy annealing in schedule ({float(sf):.3f} < {min_ent_f:.3f})")
        if ef is not None:
            if not _is_real(ef) or not (0.0 <= float(ef) <= 1.0):
                errors.append(f"Invalid schedule.entropy_anneal_end_frac: {ef!r}")
        if sf is not None and ef is not None and _is_real(sf) and _is_real(ef) and not (float(sf) < float(ef)):
            errors.append(f"Invalid schedule entropy_anneal fraction window: ({sf!r}, {ef!r})")

    # Sampler, motion_table_storage, and source_core_index checks (matching runner.py both ways!)
    env_cfg = doc.get("env") if isinstance(doc.get("env"), Mapping) else {}
    mp = env_cfg.get("commands", {}).get("motion", {}).get("params", {}) if isinstance(env_cfg.get("commands"), Mapping) else {}
    fm_storage = eng.get("motion_table_storage")
    mp_storage = mp.get("motion_table_storage")
    if fm_storage is not None and mp_storage is not None and str(fm_storage).strip().lower() != str(mp_storage).strip().lower():
        errors.append(f"Conflicting motion_table_storage: {engine_key}={fm_storage!r} vs env.commands.motion.params={mp_storage!r}")
    raw_storage = fm_storage if fm_storage is not None else mp_storage
    motion_table_storage = "cuda" if raw_storage is None else str(raw_storage).strip().lower()
    if motion_table_storage not in ("cuda", "cpu_pinned"):
        errors.append(f"motion_table_storage must be 'cuda' or 'cpu_pinned', got {raw_storage!r}")
    elif terr_enabled and motion_table_storage == "cpu_pinned":
        errors.append("motion_table_storage='cpu_pinned' is incompatible with terrain_enabled=true")
    raw_sampler = eng.get("sampler")
    if raw_sampler is not None:
        requested_sampler = str(raw_sampler)
        if requested_sampler not in _ALLOWED_SAMPLERS:
            errors.append(f"Unsupported sampler: {requested_sampler!r}")
    elif terr_enabled:
        requested_sampler = "FlatTerrainMixedSampling"
    else:
        has_proto_hints = any(
            x is not None for x in (
                eng.get("source_schedule_mode"), mp.get("source_schedule_mode"), sched.get("sampler_schedule_mode"),
                eng.get("source_core_index"), mp.get("source_core_index"),
                eng.get("source_core_sha256"), mp.get("source_core_sha256"),
            )
        )
        requested_sampler = "PrototypeCriticalSampling" if has_proto_hints else "Sampling"

    if terr_enabled and requested_sampler != "FlatTerrainMixedSampling":
        errors.append(f"terrain_enabled=true requires sampler='FlatTerrainMixedSampling', got {requested_sampler!r}")
    if not terr_enabled and requested_sampler in ("FlatTerrainMixedSampling", "SourceBalancedCriticalSampling"):
        errors.append(f"sampler={requested_sampler!r} requires terrain_enabled=true")

    raw_core = core_index_override if core_index_override is not None else (eng.get("source_core_index") or mp.get("source_core_index"))
    if isinstance(raw_core, str) and not raw_core.strip():
        raw_core = None
    core_sha = eng.get("source_core_sha256") or mp.get("source_core_sha256")

    if requested_sampler == "Sampling":
        if raw_core is not None:
            errors.append("sampler='Sampling' conflicts with non-null source_core_index")
        if any(x is not None for x in (eng.get("source_schedule_mode"), mp.get("source_schedule_mode"), sched.get("sampler_schedule_mode"))):
            errors.append("sampler='Sampling' conflicts with non-null source_schedule_mode / schedule.sampler_schedule_mode")

    mode_vals = {
        str(x)
        for x in (sched.get("sampler_schedule_mode"), eng.get("source_schedule_mode"), mp.get("source_schedule_mode"))
        if x is not None
    }
    if len(mode_vals) > 1:
        errors.append(f"Conflicting sampler schedule modes across schedule/engine/motion params: {sorted(mode_vals)}")
    for mv in mode_vals:
        if mv not in ("standard", "fast_decay", "hard_tail"):
            errors.append(f"Unsupported sampler schedule mode: {mv!r}")

    proto_needed = (
        requested_sampler == "PrototypeCriticalSampling"
        or (
            requested_sampler == "FlatTerrainMixedSampling"
            and (
                eng.get("source_schedule_mode") is not None
                or mp.get("source_schedule_mode") is not None
                or sched.get("sampler_schedule_mode") is not None
                or raw_core is not None
            )
        )
        or eng.get("source_schedule_mode") is not None
        or mp.get("source_schedule_mode") is not None
        or sched.get("sampler_schedule_mode") is not None
    )
    eff_fallback = bool(allow_uniform_fallback or (eng.get("allow_uniform_fallback") is True))
    sampler_fallback = False
    effective_sampler = requested_sampler
    core_verified = False

    if proto_needed:
        if raw_core is None:
            if eff_fallback:
                sampler_fallback = True
                effective_sampler = "FlatTerrainMixedSampling" if terr_enabled else "Sampling"
                warnings.append("source_core_index missing; explicitly downgraded to failure-bin + coverage Sampling")
            else:
                errors.append(
                    "source_core_index is null/missing while PrototypeCriticalSampling is configured; "
                    "pass --core-index with a training-set prototype index JSON + SHA-256, or pass --allow-uniform-fallback"
                )
        else:
            if core_sha is not None and not _SHA256_RE.match(str(core_sha).strip()):
                errors.append(f"Invalid source_core_sha256 format: {core_sha!r}")
            if verify_paths:
                core_verified = _validate_core_json(Path(str(raw_core)).expanduser().resolve(), core_sha, errors)

    norm_terr_slots = 12 if (terr_enabled and (not isinstance(terr_slots, int) or terr_slots == 0)) else (terr_slots if isinstance(terr_slots, int) else 0)
    runnable_missing = _runnable_missing_fields(doc, terrain_enabled=terr_enabled, terrain_box_slots=norm_terr_slots)
    if require_runnable and runnable_missing:
        errors.append(f"Overlay config is not directly runnable; missing: {runnable_missing}")

    return {
        "ok": len(errors) == 0,
        "mode": "config",
        "path": str(path),
        "check_level": "runnable_verified" if (len(errors) == 0 and not runnable_missing and (not proto_needed or core_verified or sampler_fallback)) else "schema_only",
        "errors": errors,
        "warnings": warnings,
        "details": {
            "robot": robot,
            "progress_clock": pclock,
            "updates_per_env_step": resolved_upes,
            "motion_table_storage": motion_table_storage,
            "requested_sampler": requested_sampler,
            "effective_sampler": effective_sampler,
            "sampler_fallback": sampler_fallback,
            "core_index_verified": core_verified,
            "num_envs": algo.get("num_envs"),
            "batch_size": algo.get("batch_size"),
            "runnable_missing_fields": runnable_missing,
        },
    }


def _inline_includes_recursive(elem: ET.Element, base_dir: Path, stack: set[Path]) -> None:
    """Recursively inline <include> anywhere in MJCF (root, worldbody, body, etc.) with cycle detection."""
    i = 0
    while i < len(elem):
        child = elem[i]
        if child.tag == "include":
            rel = child.get("file")
            if not rel:
                raise ValueError("MJCF <include> missing 'file' attribute")
            inc_path = (base_dir / rel).resolve()
            if inc_path in stack:
                raise ValueError(f"Cyclic MJCF <include> detected involving: {inc_path}")
            if not inc_path.is_file():
                raise FileNotFoundError(f"MJCF <include> target not found: {inc_path}")
            inc_root = ET.parse(inc_path).getroot()
            next_stack = set(stack) | {inc_path}
            _inline_includes_recursive(inc_root, inc_path.parent, next_stack)
            elem.remove(child)
            children = list(inc_root)
            for offset, sub in enumerate(children):
                elem.insert(i + offset, sub)
            i += len(children)
        else:
            _inline_includes_recursive(child, base_dir, stack)
            i += 1


def _collect_geom_defaults(root: ET.Element) -> dict[str, dict[str, str]]:
    class_geom: dict[str, dict[str, str]] = {"": {}}

    def walk(elem: ET.Element, inherited: dict[str, str]) -> None:
        cur = dict(inherited)
        for child in elem:
            if child.tag == "geom":
                cur.update(child.attrib)
        cls_name = elem.get("class")
        if cls_name is not None:
            class_geom[cls_name] = dict(cur)
        else:
            class_geom[""] = dict(cur)
        for child in elem:
            if child.tag == "default":
                walk(child, cur)

    for top_def in root.findall("default"):
        walk(top_def, class_geom[""])
    return class_geom


def _resolve_geom_attrs(geom: ET.Element, inherited_class: str, class_geom: dict[str, dict[str, str]]) -> dict[str, str]:
    cls = geom.get("class") or inherited_class
    attrs = dict(class_geom.get("", {}))
    if cls and cls in class_geom:
        attrs.update(class_geom[cls])
    attrs.update(geom.attrib)
    return attrs


def _bitmasks_collide(g1: Mapping[str, str], g2: Mapping[str, str]) -> bool:
    """Exact MuJoCo dynamic collision eligibility: (contype1 & conaffinity2) | (contype2 & conaffinity1) != 0."""
    ct1, ca1 = int(g1.get("contype", "1")), int(g1.get("conaffinity", "1"))
    ct2, ca2 = int(g2.get("contype", "1")), int(g2.get("conaffinity", "1"))
    return ((ct1 & ca2) != 0) or ((ct2 & ca1) != 0)


def _is_active_collision_geom(attrs: Mapping[str, str]) -> bool:
    return int(attrs.get("contype", "1")) != 0 or int(attrs.get("conaffinity", "1")) != 0


def check_mjcf(
    xml_path: Path,
    *,
    foot_bodies: list[str],
    support_bodies: list[str],
    floor_geom: str = "floor",
    min_sole_priority: int = 1,
    allow_missing_floor: bool = False,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []

    resolved_xml = xml_path.resolve()
    tree = ET.parse(resolved_xml)
    root = tree.getroot()
    _inline_includes_recursive(root, resolved_xml.parent, {resolved_xml})
    class_geom = _collect_geom_defaults(root)

    worldbodies = root.findall("worldbody")
    if not worldbodies:
        return {"ok": False, "mode": "mjcf", "path": str(xml_path), "errors": ["MJCF missing <worldbody>"], "warnings": [], "details": {}}

    # Collect explicit <contact> pairs and excludes.
    explicit_pairs: dict[frozenset[str], dict[str, str]] = {}
    excluded_body_pairs: set[frozenset[str]] = set()
    for contact_blk in root.findall("contact"):
        for child in contact_blk:
            if child.tag == "pair" and child.get("geom1") and child.get("geom2"):
                explicit_pairs[frozenset({child.attrib["geom1"], child.attrib["geom2"]})] = dict(child.attrib)
            elif child.tag == "exclude" and child.get("body1") and child.get("body2"):
                excluded_body_pairs.add(frozenset({child.attrib["body1"], child.attrib["body2"]}))

    body_geoms: dict[str, list[dict[str, str]]] = {}
    world_geoms: list[dict[str, str]] = []

    def walk_body(elem: ET.Element, inherited_cls: str) -> None:
        cur_cls = elem.get("childclass") or inherited_cls
        if elem.tag == "body":
            bname = elem.get("name", "")
            glist: list[dict[str, str]] = []
            for child in elem:
                if child.tag == "geom":
                    glist.append(_resolve_geom_attrs(child, cur_cls, class_geom))
                elif child.tag == "body":
                    walk_body(child, cur_cls)
            if bname:
                body_geoms.setdefault(bname, []).extend(glist)
        else:
            for child in elem:
                if child.tag == "geom":
                    world_geoms.append(_resolve_geom_attrs(child, cur_cls, class_geom))
                elif child.tag == "body":
                    walk_body(child, cur_cls)

    for wb in worldbodies:
        walk_body(wb, "")

    floor_attrs: dict[str, str] | None = None
    for g in world_geoms:
        if g.get("name") == floor_geom:
            floor_attrs = g
            break
    if floor_attrs is None:
        for g in world_geoms:
            if g.get("type") == "plane":
                floor_attrs = g
                break

    floor_found = floor_attrs is not None
    floor_priority = int(floor_attrs.get("priority", "0")) if floor_attrs is not None else None
    if not floor_found:
        msg = f"Floor geom {floor_geom!r} not found in MJCF; cannot verify sole-vs-floor collision bitmasks or priority"
        if allow_missing_floor:
            warnings.append(msg)
        else:
            errors.append(msg)

    sole_summary: dict[str, Any] = {}
    all_sole_priorities: set[int] = set()
    for fb in foot_bodies:
        if fb not in body_geoms:
            errors.append(f"Foot body {fb!r} not found in MJCF")
            continue
        all_body_geoms = body_geoms[fb]
        floor_name = floor_attrs.get("name", "") if floor_attrs is not None else ""
        # Include geoms active via contype/conaffinity OR explicitly referenced in <contact><pair>.
        col_geoms = [
            g for g in all_body_geoms
            if _is_active_collision_geom(g)
            or (floor_name and g.get("name") and frozenset({g["name"], floor_name}) in explicit_pairs)
        ]
        if not col_geoms:
            errors.append(f"Foot body {fb!r} has 0 active collision geoms")
            continue

        # Check real collision eligibility against floor (contype/conaffinity, <exclude>, <pair>)!
        floor_colliding: list[dict[str, str]] = []
        non_colliding_names: list[str] = []
        if floor_attrs is not None:
            body_excl_world = frozenset({fb, "world"}) in excluded_body_pairs
            for idx, g in enumerate(col_geoms):
                gname = g.get("name", f"{fb}:geom_{idx}")
                pair_override = explicit_pairs.get(frozenset({gname, floor_name})) if (gname and floor_name) else None
                if pair_override is not None:
                    floor_colliding.append(g)
                    if "friction" in pair_override:
                        warnings.append(f"Explicit <pair> overrides friction between {gname!r} and {floor_name!r}; verify DR overrides this pair")
                elif not body_excl_world and _bitmasks_collide(g, floor_attrs):
                    floor_colliding.append(g)
                else:
                    non_colliding_names.append(gname)
            if non_colliding_names:
                errors.append(
                    f"Foot body {fb!r} has collision geom(s) that CANNOT collide with floor "
                    f"(contype/conaffinity mismatch or <exclude>): {non_colliding_names}"
                )
        else:
            floor_colliding = col_geoms

        prios = [int(g.get("priority", "0")) for g in floor_colliding] if floor_colliding else []
        types: dict[str, int] = {}
        for g in floor_colliding:
            t = g.get("type", "sphere")
            types[t] = types.get(t, 0) + 1
        sole_summary[fb] = {
            "collision_geom_count": len(col_geoms),
            "floor_colliding_count": len(floor_colliding) if floor_attrs is not None else None,
            "geom_types": types,
            "priorities": sorted(set(prios)),
        }
        all_sole_priorities.update(prios)
        if not prios:
            errors.append(f"Foot body {fb!r} has 0 geoms capable of colliding with floor")
        else:
            if len(set(prios)) > 1:
                errors.append(f"Foot body {fb!r} has inconsistent sole collision geom priorities: {sorted(set(prios))}")
            if min(prios) < min_sole_priority:
                errors.append(f"Foot body {fb!r} sole priority {min(prios)} < required {min_sole_priority}")
            if floor_priority is not None and min(prios) <= floor_priority:
                errors.append(f"Foot body {fb!r} sole priority ({min(prios)}) must be > floor priority ({floor_priority})")

    if len(all_sole_priorities) > 1:
        errors.append(f"Sole collision priorities differ across foot bodies: {sorted(all_sole_priorities)}")

    support_summary: dict[str, int] = {}
    for sb in support_bodies:
        if sb not in body_geoms:
            errors.append(f"Critic support body {sb!r} not found in MJCF")
            continue
        all_sb_geoms = body_geoms[sb]
        floor_name = floor_attrs.get("name", "") if floor_attrs is not None else ""
        col_geoms = [
            g for g in all_sb_geoms
            if _is_active_collision_geom(g)
            or (floor_name and g.get("name") and frozenset({g["name"], floor_name}) in explicit_pairs)
        ]
        if floor_attrs is not None:
            body_excl_world = frozenset({sb, "world"}) in excluded_body_pairs
            valid_floor = [
                g for g in col_geoms
                if (g.get("name") and floor_name and frozenset({g["name"], floor_name}) in explicit_pairs)
                or (not body_excl_world and _bitmasks_collide(g, floor_attrs))
            ]
            support_summary[sb] = len(valid_floor)
            if len(valid_floor) == 0:
                reason = "visual-only body" if len(col_geoms) == 0 else "collision geoms cannot collide with floor (contype/conaffinity mismatch or <exclude>)"
                errors.append(f"Critic support body {sb!r} mounts 0 floor-colliding geoms ({reason})")
        else:
            support_summary[sb] = len(col_geoms)
            if len(col_geoms) == 0:
                errors.append(f"Critic support body {sb!r} mounts 0 active collision geoms (visual-only body)")

    return {
        "ok": len(errors) == 0,
        "mode": "mjcf",
        "path": str(xml_path),
        "errors": errors,
        "warnings": warnings,
        "details": {
            "floor_found": floor_found,
            "floor_verified": floor_found,
            "floor_priority": floor_priority,
            "explicit_pairs_count": len(explicit_pairs),
            "excluded_body_pairs_count": len(excluded_body_pairs),
            "total_bodies": len(body_geoms),
            "sole_summary": sole_summary,
            "support_body_collision_counts": support_summary,
            "runtime_broadcast_note": "Static XML check only; verify per-env geom_friction[:, :, 0] broadcast at runtime.",
        },
    }


def check_motion(
    npz_path: Path,
    *,
    max_vel: float = 120.0,
    vel_key: str = "auto",
    allow_missing_vel: bool = False,
) -> dict[str, Any]:
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("NumPy is required for motion .npz checking") from exc

    errors: list[str] = []
    warnings: list[str] = []
    nonfinite_arrays: dict[str, int] = {}

    with np.load(npz_path, allow_pickle=False) as archive:
        keys = list(archive.files)
        for k in keys:
            arr = archive[k]
            if np.issubdtype(arr.dtype, np.number):
                bad = int(np.size(arr) - np.isfinite(arr).sum())
                if bad > 0:
                    nonfinite_arrays[k] = bad
                    errors.append(f"Array {k!r} contains {bad} non-finite (NaN/Inf) entries")

        resolved_vel_keys: list[str] = []
        if vel_key != "auto":
            if vel_key in keys:
                resolved_vel_keys = [vel_key]
            else:
                errors.append(f"Requested velocity key {vel_key!r} not found in {keys}")
        else:
            resolved_vel_keys = [cand for cand in ("dof_vels", "joint_vel", "joint_vels", "qvel") if cand in keys]

        vel_stats: dict[str, Any] = {}
        all_vel_stats: dict[str, Any] = {}
        if not resolved_vel_keys:
            msg = f"No joint velocity array found among keys {keys}"
            if allow_missing_vel:
                warnings.append(msg)
            else:
                errors.append(msg)
        else:
            for vk in resolved_vel_keys:
                raw_vel = np.asarray(archive[vk], dtype=np.float64)
                base_stats: dict[str, Any] | None = None
                if vk == "qvel" and raw_vel.ndim >= 2 and raw_vel.shape[-1] > 6:
                    warnings.append(
                        "Split 'qvel' into 6-DoF floating-base velocities (lin m/s, ang rad/s) and joint velocities (rad/s)"
                    )
                    b_lin = raw_vel[..., :3]
                    b_ang = raw_vel[..., 3:6]
                    base_stats = {
                        "base_lin_vel_max_abs_mps": float(np.abs(b_lin[np.isfinite(b_lin)]).max()) if np.isfinite(b_lin).any() else 0.0,
                        "base_ang_vel_max_abs_rps": float(np.abs(b_ang[np.isfinite(b_ang)]).max()) if np.isfinite(b_ang).any() else 0.0,
                    }
                    vel = raw_vel[..., 6:]
                else:
                    if vk == "qvel":
                        warnings.append("Checking 'qvel' with <= 6 columns; unable to separate floating base from joints")
                    vel = raw_vel
                finite_mask = np.isfinite(vel)
                abs_vel = np.abs(vel[finite_mask]) if finite_mask.any() else np.array([0.0])
                max_abs = float(abs_vel.max()) if abs_vel.size else 0.0
                p99 = float(np.percentile(abs_vel, 99.0)) if abs_vel.size else 0.0
                p999 = float(np.percentile(abs_vel, 99.9)) if abs_vel.size else 0.0
                if vel.ndim >= 2:
                    frame_max = np.where(finite_mask, np.abs(vel), np.inf).max(axis=tuple(range(1, vel.ndim)))
                    spike_frames = int((frame_max > max_vel).sum())
                else:
                    spike_frames = int((abs_vel > max_vel).sum())
                spike_elements = int((abs_vel > max_vel).sum())
                entry: dict[str, Any] = {
                    "key": vk,
                    "shape": list(vel.shape),
                    "raw_shape": list(raw_vel.shape),
                    "max_abs": max_abs,
                    "p99": p99,
                    "p999": p999,
                    "threshold": max_vel,
                    "spike_frames": spike_frames,
                    "spike_elements": spike_elements,
                }
                if base_stats is not None:
                    entry["floating_base_stats"] = base_stats
                all_vel_stats[vk] = entry
                if not vel_stats:
                    vel_stats = entry
                if max_abs > max_vel:
                    errors.append(
                        f"Joint velocity spike in {vk!r}: max |v|={max_abs:.2f} > {max_vel:.2f} rad/s "
                        f"({spike_frames} frame(s), {spike_elements} element(s))"
                    )

    return {
        "ok": len(errors) == 0,
        "mode": "motion",
        "path": str(npz_path),
        "errors": errors,
        "warnings": warnings,
        "details": {
            "keys": keys,
            "nonfinite_arrays": nonfinite_arrays,
            "velocity_stats": vel_stats,
            "all_velocity_stats": all_vel_stats,
            "scope_note": "Checks .npz finiteness and velocity spikes only; verify packed store body/joint order separately.",
        },
    }


def check_mirror(spec_path: Path, *, atol: float = 1e-5) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    data = _load_structured(spec_path)

    perm = data.get("mirror_joint_perm")
    sign = data.get("mirror_joint_sign")
    names = data.get("joint_names")
    limits = data.get("joint_limits")
    declared_sym = data.get("symmetric_joint_bounds")

    if not isinstance(perm, list) or not isinstance(sign, list) or len(perm) == 0:
        return {
            "ok": False, "mode": "mirror", "path": str(spec_path),
            "errors": ["mirror spec requires non-empty lists 'mirror_joint_perm' and 'mirror_joint_sign'"],
            "warnings": [], "details": {},
        }

    dof = len(perm)
    if len(sign) != dof:
        errors.append(f"Length mismatch: mirror_joint_perm ({dof}) != mirror_joint_sign ({len(sign)})")
    if names is not None and (not isinstance(names, list) or len(names) != dof):
        errors.append(f"joint_names length must equal {dof}")

    if any(isinstance(p, bool) or not isinstance(p, int) for p in perm) or sorted(perm) != list(range(dof)):
        errors.append("mirror_joint_perm must be a bijection of integers 0..dof-1")
    else:
        for i, p in enumerate(perm):
            if perm[p] != i:
                errors.append(f"mirror_joint_perm is not an involution: perm[{i}]={p}, perm[{p}]={perm[p]}")
        if len(sign) == dof:
            for i, s in enumerate(sign):
                if isinstance(s, bool) or s not in (-1, 1):
                    errors.append(f"mirror_joint_sign[{i}]={s!r} must be -1 or +1")
                elif sign[perm[i]] != s:
                    errors.append(f"Paired mirror signs disagree at ({i}, {perm[i]}): {s} vs {sign[perm[i]]}")

    computed_asym: dict[int, tuple[float, float]] = {}
    asym_verified = False

    if limits is None:
        warnings.append("joint_limits omitted; asymmetric joint limit masking was NOT verified")
    elif len(errors) == 0:
        if not isinstance(limits, list) or len(limits) != dof:
            errors.append(f"joint_limits must be a list of length {dof}")
        else:
            # First validate ALL joint_limits completely (finite, lo <= hi, no NaN/unbounded).
            parsed_limits: list[tuple[float, float]] = []
            for j, pair in enumerate(limits):
                if not isinstance(pair, (list, tuple)) or len(pair) != 2 or not all(_is_real(x) for x in pair):
                    errors.append(f"joint_limits[{j}] must be finite [lo, hi], got {pair!r}")
                    continue
                lo, hi = float(pair[0]), float(pair[1])
                if lo > hi:
                    errors.append(f"Invalid joint_limits[{j}]: lo ({lo}) > hi ({hi})")
                    continue
                parsed_limits.append((lo, hi))

            if len(parsed_limits) == dof and len(errors) == 0:
                for j, (lo, hi) in enumerate(parsed_limits):
                    pj = int(perm[j])
                    plo, phi = parsed_limits[pj]
                    sym_lo, sym_hi = (max(lo, -phi), min(hi, -plo)) if sign[j] < 0 else (max(lo, plo), min(hi, phi))
                    if sym_lo > sym_hi + atol:
                        errors.append(f"Joint {j} has empty symmetric mirror sub-range: [{sym_lo}, {sym_hi}]")
                    elif abs(sym_lo - lo) > atol or abs(sym_hi - hi) > atol:
                        computed_asym[j] = (sym_lo, sym_hi)

                if declared_sym is not None and not isinstance(declared_sym, list):
                    errors.append("symmetric_joint_bounds must be a list of [joint_idx, sym_lo, sym_hi]")
                elif isinstance(declared_sym, list):
                    seen_indices: set[int] = set()
                    for row_i, row in enumerate(declared_sym):
                        if not isinstance(row, (list, tuple)) or len(row) != 3:
                            errors.append(f"symmetric_joint_bounds[{row_i}] must be [joint_idx, sym_lo, sym_hi]")
                            continue
                        idx, dlo, dhi = row[0], row[1], row[2]
                        if isinstance(idx, bool) or not isinstance(idx, int) or not (0 <= idx < dof):
                            errors.append(f"symmetric_joint_bounds[{row_i}] invalid joint_idx: {idx!r}")
                            continue
                        if idx in seen_indices:
                            errors.append(f"Duplicate joint index {idx} in symmetric_joint_bounds")
                            continue
                        seen_indices.add(idx)
                        if not (_is_real(dlo) and _is_real(dhi)):
                            errors.append(f"Non-finite bound in symmetric_joint_bounds[{row_i}]: {row!r}")
                            continue
                        if float(dlo) > float(dhi):
                            errors.append(f"Inverted symmetric_joint_bounds[{row_i}]: [{dlo}, {dhi}]")
                            continue
                        if idx in computed_asym:
                            elo, ehi = computed_asym[idx]
                            if abs(float(dlo) - elo) > atol or abs(float(dhi) - ehi) > atol:
                                errors.append(f"Joint {idx} symmetric_joint_bounds [{dlo}, {dhi}] != expected [{elo}, {ehi}]")
                        else:
                            errors.append(f"Unexpected non-asymmetric joint index {idx} in symmetric_joint_bounds")
                    missing_indices = sorted(set(computed_asym.keys()) - seen_indices)
                    if missing_indices:
                        errors.append(f"Missing asymmetric joint index(es) in symmetric_joint_bounds: {missing_indices}")
                elif computed_asym:
                    errors.append(
                        f"Asymmetric joint limits detected ({sorted(computed_asym.items())}) "
                        "but 'symmetric_joint_bounds' list is missing"
                    )
                asym_verified = len(errors) == 0

    return {
        "ok": len(errors) == 0,
        "mode": "mirror",
        "path": str(spec_path),
        "errors": errors,
        "warnings": warnings,
        "details": {
            "dof": dof,
            "asymmetric_bounds_verified": asym_verified,
            "asymmetric_joint_bounds": [[j, lo, hi] for j, (lo, hi) in sorted(computed_asym.items())],
        },
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="FlashMimic 0-GPU pre-flight contract verifier.")
    sub = p.add_subparsers(dest="mode", required=True)

    p_cfg = sub.add_parser("config", help="Validate a FlashMimic YAML/JSON config.")
    p_cfg.add_argument("path", type=Path)
    p_cfg.add_argument("--base-config", type=Path, default=None, help="Optional base YAML/JSON to merge overlay onto.")
    p_cfg.add_argument("--allow-uniform-fallback", action="store_true")
    p_cfg.add_argument("--verify-paths", action="store_true")
    p_cfg.add_argument("--require-runnable", action="store_true")
    p_cfg.add_argument("--allow-custom-robot", action="store_true")
    p_cfg.add_argument("--core-index", type=str, default=None)
    p_cfg.add_argument("--progress-clock", choices=("wall_clock", "updates"), default=None)

    p_mj = sub.add_parser("mjcf", help="Validate MJCF sole collision bitmasks/priority & Critic support geoms.")
    p_mj.add_argument("path", type=Path)
    p_mj.add_argument("--foot-bodies", type=str, default="", help="Comma-separated foot body names.")
    p_mj.add_argument("--support-bodies", type=str, default="", help="Comma-separated Critic support body names.")
    p_mj.add_argument("--floor-geom", type=str, default="floor")
    p_mj.add_argument("--min-sole-priority", type=int, default=1)
    p_mj.add_argument("--allow-missing-floor", action="store_true")

    p_mot = sub.add_parser("motion", help="Scan a motion .npz file for NaN/Inf and velocity spikes.")
    p_mot.add_argument("path", type=Path)
    p_mot.add_argument("--max-vel", type=float, default=120.0)
    p_mot.add_argument("--vel-key", type=str, default="auto")
    p_mot.add_argument("--allow-missing-vel", action="store_true")

    p_mir = sub.add_parser("mirror", help="Validate mirror permutation involution, signs, and asymmetric limits.")
    p_mir.add_argument("path", type=Path)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.mode == "config":
            result = check_config(
                args.path,
                base_config=args.base_config,
                allow_uniform_fallback=args.allow_uniform_fallback,
                verify_paths=args.verify_paths,
                require_runnable=args.require_runnable,
                allow_custom_robot=args.allow_custom_robot,
                core_index_override=args.core_index,
                progress_clock_override=args.progress_clock,
            )
        elif args.mode == "mjcf":
            foot_list = [x.strip() for x in args.foot_bodies.split(",") if x.strip()]
            sup_list = [x.strip() for x in args.support_bodies.split(",") if x.strip()]
            result = check_mjcf(
                args.path,
                foot_bodies=foot_list,
                support_bodies=sup_list,
                floor_geom=args.floor_geom,
                min_sole_priority=args.min_sole_priority,
                allow_missing_floor=args.allow_missing_floor,
            )
        elif args.mode == "motion":
            result = check_motion(
                args.path, max_vel=args.max_vel, vel_key=args.vel_key, allow_missing_vel=args.allow_missing_vel
            )
        elif args.mode == "mirror":
            result = check_mirror(args.path)
        else:
            raise ValueError(f"Unknown mode: {args.mode}")
        encoded = json.dumps(result, indent=2, sort_keys=True, default=str)
    except Exception as exc:
        print(json.dumps({"ok": False, "mode": args.mode, "errors": [f"{type(exc).__name__}: {exc}"], "warnings": []}, indent=2, default=str))
        return 2

    print(encoded)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
