"""Shared configuration schema allowlists and canonical preflight validators."""

from __future__ import annotations

import ast
from collections.abc import Mapping
import importlib
import importlib.util
from pathlib import Path
import re
from typing import Any

ALLOWED_TOP_LEVEL_KEYS = frozenset({
    "flashmimic", "algo", "env", "training", "reward", "action_overrides",
    "env_overrides", "critic_observations", "reward_overrides", "seeds",
    "schedule", "run", "config", "runtime", "contract_snapshot", "interactive", "viser",
})

ALLOWED_FLASHMIMIC_KEYS = frozenset({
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

ALLOWED_ALGO_KEYS = frozenset({
    "algo", "algo_log_name", "load_run", "resume", "seed", "num_envs", "batch_size",
    "replay_buffer_n", "updates_per_step", "updates_per_env_step", "learning_starts",
    "policy_frequency", "policy_before_critic", "max_iterations", "save_interval",
    "gamma", "tau", "actor_lr", "critic_lr", "actor_hidden_dim", "critic_hidden_dim",
    "critic_expansion", "num_atoms", "obs_normalization", "use_layer_norm", "algo_params",
})

ALLOWED_ALGO_PARAMS_KEYS = frozenset({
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

ALLOWED_SUB_KEYS: dict[str, frozenset[str]] = {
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

ALLOWED_ENV_KEYS = frozenset({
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

ALLOWED_ACTION_JOINT_POS_KEYS = frozenset({
    "_target_", "action_clip_value", "actuator_names", "command_name", "entity_name",
    "normalized_action_gain", "normalized_action_gain_max", "normalized_action_mode",
    "reference_velocity_feedforward", "robot", "scale", "simulate_action_latency",
    "use_default_offset",
})

ALLOWED_TRAINING_KEYS = frozenset({
    "task_name", "sim_backend", "use_amp", "log_dir", "log_root",
    "log_interval", "replay_storage_dtype", "single_process_1g",
})
ALLOWED_SINGLE_PROCESS_KEYS = frozenset({"overlap_streams"})
ALLOWED_RUNTIME_KEYS = frozenset({
    "fast_param_ops",
    "fast_learner",
    "freeze_critic_in_actor",
    "critic_half_predictor",
    "fused_vector_c51",
    "fused_learner_steps",
})
ALLOWED_ENGINE_NAMES = frozenset({"flashmimic.engine"})
CANONICAL_ACTOR_BUILDERS = frozenset({
    "flashmimic.algorithms.actors:build_resrms_actor",
    "flashmimic.algorithms.actors:build_actor",
})
CANONICAL_MIRROR_BUILDER = "flashmimic.algorithms.mirror:ReplayMirrorTransform"
CANONICAL_TASK_NAMES = frozenset({
    "FlashMimicDirectG1Tracking",
    "FlashMimicDirectT800Tracking",
})
CANONICAL_SCENE_URI = "flashmimic://scene_flashmimic.xml"
VALID_TRITON_N_STEPS = frozenset({3})

_CANONICAL_TARGET_ROOTS = frozenset({"flashmimic", "unilab", "unisim", "torch"})
_DOTTED_TARGET_RE = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)+(:[A-Za-z_][A-Za-z0-9_.]*)?$"
)
_TARGET_KEY_NAMES = frozenset({"_target_", "func", "target"})


def _ast_module_defines_symbol(source_path: Path, symbol: str) -> bool:
    try:
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return False
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == symbol:
            return True
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == symbol:
                    return True
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == symbol:
            return True
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if (alias.asname or alias.name) == symbol:
                    return True
    return False


def validate_dotted_target_value(value: str, path: str) -> None:
    """Verify a dotted/colon target string references a real canonical symbol."""
    spec_str = value.strip()
    if not _DOTTED_TARGET_RE.match(spec_str):
        raise ValueError(f"Invalid dotted target syntax at {path}: {value!r}")
    root_pkg = spec_str.split(".", 1)[0]
    if root_pkg not in _CANONICAL_TARGET_ROOTS:
        raise ValueError(
            f"Non-canonical dotted target at {path}: {value!r} "
            f"(root package must be one of {sorted(_CANONICAL_TARGET_ROOTS)})"
        )
    if ":" in spec_str:
        mod_name, attr_path = spec_str.split(":", 1)
    else:
        mod_name, attr_path = spec_str.rsplit(".", 1)
    try:
        mod_spec = importlib.util.find_spec(mod_name)
    except (ModuleNotFoundError, ValueError) as exc:
        raise ValueError(f"Unresolvable dotted target module at {path}: {value!r}") from exc
    if mod_spec is None:
        raise ValueError(f"Nonexistent dotted target module at {path}: {value!r}")
    attrs = [part for part in attr_path.split(".") if part]
    if not attrs:
        raise ValueError(f"Missing target symbol name at {path}: {value!r}")
    try:
        mod = importlib.import_module(mod_name)
    except ImportError as exc:
        origin = getattr(mod_spec, "origin", None)
        if origin and origin.endswith(".py") and Path(origin).is_file():
            if _ast_module_defines_symbol(Path(origin), attrs[0]):
                return
        raise ValueError(f"Unimportable dotted target at {path}: {value!r} ({exc})") from exc
    obj: Any = mod
    for part in attrs:
        if not hasattr(obj, part):
            raise ValueError(f"Nonexistent dotted target symbol at {path}: {value!r}")
        obj = getattr(obj, part)


def validate_dotted_targets(cfg: Mapping[str, Any]) -> None:
    """Recursively validate all dotted `_target_` / `func` / `target` entries including override blocks."""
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
                    validate_dotted_target_value(v, child)
                _walk(v, child)
        elif isinstance(obj, (list, tuple)):
            for idx, item in enumerate(obj):
                _walk(item, f"{path}[{idx}]")

    _walk(cfg)


def check_explicit_motion_param_conflicts(raw: Mapping[str, Any]) -> None:
    """Inspect ALL explicit motion-param & delay declarations BEFORE merging/override expansion."""
    docs: list[tuple[str, Mapping[str, Any]]] = [("", raw)]
    if isinstance(raw.get("config"), Mapping):
        docs.append(("config.", raw["config"]))

    def _collect_motion_sources(key: str) -> list[tuple[str, Any]]:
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

    storage_sources = _collect_motion_sources("motion_table_storage")
    if len(storage_sources) > 1:
        norm = {str(v).strip().lower() for _, v in storage_sources}
        if len(norm) > 1:
            detail = ", ".join(f"{src}={val!r}" for src, val in storage_sources)
            raise ValueError(f"Conflicting motion_table_storage declarations: {detail}")

    offset_sources = _collect_motion_sources("future_frame_offsets")
    if len(offset_sources) > 1:
        norm_off = {tuple(v) if isinstance(v, (list, tuple)) else (v,) for _, v in offset_sources}
        if len(norm_off) > 1:
            detail = ", ".join(f"{src}={val!r}" for src, val in offset_sources)
            raise ValueError(f"Conflicting future_frame_offsets declarations: {detail}")

    mode_sources = _collect_motion_sources("source_schedule_mode")
    if len(mode_sources) > 1:
        norm_mode = {str(v) for _, v in mode_sources}
        if len(norm_mode) > 1:
            detail = ", ".join(f"{src}={val!r}" for src, val in mode_sources)
            raise ValueError(f"Conflicting source_schedule_mode declarations: {detail}")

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
                elif abs(float(first) - float(val)) > 1e-9:
                    conflict = True
                    break
            if conflict:
                detail = ", ".join(f"{src}={val!r}" for src, val in delay_sources)
                raise ValueError(f"Conflicting {dk} declarations: {detail}")
