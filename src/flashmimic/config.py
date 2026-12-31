"""Configuration loading, overlay merging, and canonical identifier validation."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import warnings
from collections.abc import Mapping, MutableMapping
from pathlib import Path
from typing import Any

import yaml

from flashmimic.config_schema import (
    ALLOWED_ACTION_JOINT_POS_KEYS,
    ALLOWED_ALGO_KEYS,
    ALLOWED_ALGO_PARAMS_KEYS,
    ALLOWED_ENGINE_NAMES,
    ALLOWED_ENV_KEYS,
    ALLOWED_FLASHMIMIC_KEYS,
    ALLOWED_RUNTIME_KEYS,
    ALLOWED_SINGLE_PROCESS_KEYS,
    ALLOWED_SUB_KEYS,
    ALLOWED_TOP_LEVEL_KEYS,
    ALLOWED_TRAINING_KEYS,
    CANONICAL_ACTOR_BUILDERS,
    CANONICAL_MIRROR_BUILDER,
    CANONICAL_SCENE_URI,
    CANONICAL_TASK_NAMES,
    VALID_TRITON_N_STEPS,
    check_explicit_motion_param_conflicts,
    normalize_joint_pos_scale,
    reconcile_robot_and_task_declarations,
    validate_dotted_targets,
    validate_gpu_ref_cache_frames,
)
from flashmimic.engine.schedule import TrainingScheduleConfig
from flashmimic.tasks.constants import GROUND_GEOM_NAMES, GROUND_SUPPORT_BODY_NAMES

DEFAULT_RECIPE_NAME = "g1_default.yaml"

_ALLOWED_CONFIG_TOP_KEYS = ALLOWED_TOP_LEVEL_KEYS | frozenset({"base_config", "schema"})
_ALLOWED_SCHEDULE_KEYS = frozenset(TrainingScheduleConfig.__dataclass_fields__.keys())
_OVERRIDE_PREFIXES: dict[str, str] = {
    "action_overrides": "env.actions.",
    "env_overrides": "env.",
    "reward_overrides": "reward.",
}


def default_configs_dir() -> Path:
    """Locate FlashMimic's ``configs/`` directory (source checkout, CWD, or wheel bundle)."""
    env_dir = os.environ.get("FLASHMIMIC_CONFIGS_DIR")
    if env_dir:
        env_path = Path(env_dir).expanduser().resolve()
        if env_path.is_dir():
            return env_path
    # Editable / source checkout layout: <repo>/src/flashmimic/config.py -> <repo>/configs
    candidate = Path(__file__).resolve().parents[2] / "configs"
    if candidate.is_dir():
        return candidate
    cwd_candidate = Path.cwd() / "configs"
    if cwd_candidate.is_dir():
        return cwd_candidate
    # Installed wheel bundle: <site-packages>/flashmimic/_bundled_configs
    bundled = Path(__file__).resolve().parent / "_bundled_configs"
    if bundled.is_dir():
        return bundled
    raise FileNotFoundError("Could not locate FlashMimic configs/ directory")


def resolve_config_path(config_path: Path | str | None) -> Path:
    """Resolve a recipe path cleanly across repo root, arbitrary paths, and empty CWD."""
    if config_path is None:
        return default_configs_dir() / DEFAULT_RECIPE_NAME
    p = Path(config_path).expanduser()
    if p.exists():
        return p
    try:
        cfg_dir = default_configs_dir()
    except FileNotFoundError:
        return p
    if (cfg_dir / p).exists():
        return cfg_dir / p
    if len(p.parts) >= 2 and p.parts[0] == "configs":
        stripped = cfg_dir / Path(*p.parts[1:])
        if stripped.exists():
            return stripped
    return p


def _resolve_base_config_path(
    resolved_config_path: Path, base_config_path: Path | str | None
) -> Path:
    if base_config_path is not None:
        return resolve_config_path(base_config_path)
    sibling = resolved_config_path.resolve().parent / "base.yaml"
    if sibling.is_file():
        return sibling
    return default_configs_dir() / "base.yaml"


def validate_canonical_identifiers(cfg: Mapping[str, Any]) -> None:
    """Reject retired scene URIs, task names, builder aliases, or non-canonical dotted targets."""
    training = cfg.get("training")
    if isinstance(training, Mapping):
        task_name = training.get("task_name")
        if task_name is not None and str(task_name) not in CANONICAL_TASK_NAMES:
            raise ValueError(
                f"Unsupported training.task_name={task_name!r}; expected one of {sorted(CANONICAL_TASK_NAMES)}"
            )

    fm = cfg.get("flashmimic")
    if isinstance(fm, Mapping):
        engine = fm.get("engine")
        if engine is not None and (not isinstance(engine, str) or engine.strip() not in ALLOWED_ENGINE_NAMES):
            raise ValueError(
                f"Unsupported flashmimic.engine={engine!r}; expected one of {sorted(ALLOWED_ENGINE_NAMES)}"
            )

    env_cfg = cfg.get("env")
    if isinstance(env_cfg, Mapping):
        scene = env_cfg.get("scene")
        if isinstance(scene, Mapping):
            mf = scene.get("model_file")
            if isinstance(mf, str) and "://" in mf and mf != CANONICAL_SCENE_URI:
                raise ValueError(
                    f"Unsupported env.scene.model_file URI {mf!r}; expected {CANONICAL_SCENE_URI!r}"
                )

    algo = cfg.get("algo")
    ap = algo.get("algo_params") if isinstance(algo, Mapping) else None
    if isinstance(ap, Mapping):
        ac = ap.get("actor_config")
        if isinstance(ac, Mapping) and ac.get("builder") is not None:
            b = ac["builder"]
            if not isinstance(b, str) or b.strip() not in CANONICAL_ACTOR_BUILDERS:
                raise ValueError(
                    f"Unsupported algo.algo_params.actor_config.builder={b!r}; "
                    f"expected one of {sorted(CANONICAL_ACTOR_BUILDERS)}"
                )
        rbt = ap.get("replay_batch_transform")
        if isinstance(rbt, Mapping) and rbt.get("builder") is not None:
            rb = rbt["builder"]
            if not isinstance(rb, str) or rb.strip() != CANONICAL_MIRROR_BUILDER:
                raise ValueError(
                    f"Unsupported algo.algo_params.replay_batch_transform.builder={rb!r}; "
                    f"expected {CANONICAL_MIRROR_BUILDER!r}"
                )
        n_step = ap.get("n_step")
        if n_step is not None and (
            isinstance(n_step, bool) or not isinstance(n_step, int) or n_step not in VALID_TRITON_N_STEPS
        ):
            raise ValueError(
                f"Unsupported algo.algo_params.n_step={n_step!r}; "
                f"Triton replay requires n_step in {sorted(VALID_TRITON_N_STEPS)}"
            )

    validate_dotted_targets(cfg)


def _deep_merge(base: MutableMapping[str, Any], patch: Mapping[str, Any]) -> MutableMapping[str, Any]:
    for key, val in patch.items():
        if isinstance(val, Mapping) and isinstance(base.get(key), MutableMapping):
            _deep_merge(base[key], val)
        else:
            base[key] = copy.deepcopy(val)
    return base


def _set_dotted(root: MutableMapping[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    cur: Any = root
    for part in parts[:-1]:
        if part not in cur or not isinstance(cur[part], MutableMapping):
            cur[part] = {}
        cur = cur[part]
    cur[parts[-1]] = copy.deepcopy(value)


def _check_unknown_keys(section: str, mapping: Mapping[str, Any], allowed: frozenset[str]) -> None:
    unknown = sorted(set(mapping.keys()) - allowed)
    if unknown:
        warnings.warn(
            f"Unknown configuration field(s) in {section}: {unknown}",
            UserWarning,
            stacklevel=2,
        )


def validate_config_structure(
    cfg: Mapping[str, Any],
    *,
    outer_robot: Any = None,
    extra_robot_sources: Mapping[str, Any] | None = None,
    require_checkpoint_schema: bool = False,
) -> str:
    """Enforce unknown-field, conflict, canonical-identifier, and robot/task checks uniformly."""
    _check_unknown_keys("top-level", cfg, _ALLOWED_CONFIG_TOP_KEYS)
    check_explicit_motion_param_conflicts(cfg)
    if isinstance(cfg.get("flashmimic"), Mapping):
        _check_unknown_keys("flashmimic", cfg["flashmimic"], ALLOWED_FLASHMIMIC_KEYS)
    elif cfg.get("flashmimic") is not None:
        raise ValueError(f"flashmimic must be a mapping, got {type(cfg['flashmimic']).__name__}")
    if isinstance(cfg.get("schedule"), Mapping):
        _check_unknown_keys("schedule", cfg["schedule"], _ALLOWED_SCHEDULE_KEYS)
    elif cfg.get("schedule") is not None:
        raise ValueError(f"schedule must be a mapping, got {type(cfg['schedule']).__name__}")
    if isinstance(cfg.get("runtime"), Mapping):
        _check_unknown_keys("runtime", cfg["runtime"], ALLOWED_RUNTIME_KEYS)
        for rk, rv in cfg["runtime"].items():
            if rv is not None and not isinstance(rv, bool):
                raise ValueError(f"runtime.{rk} must be a strict bool, got {rv!r}")
    elif cfg.get("runtime") is not None:
        raise ValueError(f"runtime must be a mapping, got {type(cfg['runtime']).__name__}")
    if isinstance(cfg.get("training"), Mapping):
        _check_unknown_keys("training", cfg["training"], ALLOWED_TRAINING_KEYS)
        sp1g = cfg["training"].get("single_process_1g")
        if sp1g is not None:
            if not isinstance(sp1g, Mapping):
                raise ValueError(f"training.single_process_1g must be a mapping, got {type(sp1g).__name__}")
            _check_unknown_keys("training.single_process_1g", sp1g, ALLOWED_SINGLE_PROCESS_KEYS)
    elif cfg.get("training") is not None:
        raise ValueError(f"training must be a mapping, got {type(cfg['training']).__name__}")
    if isinstance(cfg.get("algo"), Mapping):
        _check_unknown_keys("algo", cfg["algo"], ALLOWED_ALGO_KEYS)
        ap = cfg["algo"].get("algo_params")
        if isinstance(ap, Mapping):
            _check_unknown_keys("algo.algo_params", ap, ALLOWED_ALGO_PARAMS_KEYS)
            for sub_key, allowed_set in ALLOWED_SUB_KEYS.items():
                sub_val = ap.get(sub_key)
                if sub_val is not None:
                    if not isinstance(sub_val, Mapping):
                        raise ValueError(
                            f"algo.algo_params.{sub_key} must be a mapping, got {type(sub_val).__name__}"
                        )
                    _check_unknown_keys(f"algo.algo_params.{sub_key}", sub_val, allowed_set)
    elif cfg.get("algo") is not None:
        raise ValueError(f"algo must be a mapping, got {type(cfg['algo']).__name__}")
    if isinstance(cfg.get("env"), Mapping):
        _check_unknown_keys("env", cfg["env"], ALLOWED_ENV_KEYS)
        acts = cfg["env"].get("actions")
        if isinstance(acts, Mapping) and isinstance(acts.get("joint_pos"), Mapping):
            _check_unknown_keys("env.actions.joint_pos", acts["joint_pos"], ALLOWED_ACTION_JOINT_POS_KEYS)
    elif cfg.get("env") is not None:
        raise ValueError(f"env must be a mapping, got {type(cfg['env']).__name__}")

    validate_canonical_identifiers(cfg)
    robot_name = reconcile_robot_and_task_declarations(
        cfg,
        outer_robot=outer_robot,
        extra_robot_sources=extra_robot_sources,
        require_identifiable=require_checkpoint_schema,
    )
    normalize_joint_pos_scale(cfg, robot_name)
    if require_checkpoint_schema:
        env_blk = cfg.get("env")
        if not isinstance(env_blk, Mapping):
            raise ValueError("Checkpoint config missing required 'env' mapping")
        cmds = env_blk.get("commands")
        mot = cmds.get("motion") if isinstance(cmds, Mapping) else None
        mp = mot.get("params") if isinstance(mot, Mapping) else None
        if not isinstance(mp, Mapping):
            raise ValueError("Checkpoint config missing required 'env.commands.motion.params' mapping")
        acts = env_blk.get("actions")
        jp = acts.get("joint_pos") if isinstance(acts, Mapping) else None
        if not isinstance(jp, Mapping) or "normalized_action_mode" not in jp:
            raise ValueError(
                "Checkpoint config missing required 'env.actions.joint_pos.normalized_action_mode'"
            )
        if not isinstance(cfg.get("algo"), Mapping):
            raise ValueError("Checkpoint config missing required 'algo' mapping")
    return robot_name


def _validate_known_structure(
    cfg: Mapping[str, Any],
    *,
    outer_robot: Any = None,
    extra_robot_sources: Mapping[str, Any] | None = None,
    require_checkpoint_schema: bool = False,
) -> str:
    return validate_config_structure(
        cfg,
        outer_robot=outer_robot,
        extra_robot_sources=extra_robot_sources,
        require_checkpoint_schema=require_checkpoint_schema,
    )


def _check_raw_flashmimic_nested_conflicts(raw: Mapping[str, Any]) -> None:
    """Detect contradictions across all explicit motion/delay declarations before normalization."""
    check_explicit_motion_param_conflicts(raw)


def apply_overlay_sections(
    cfg: dict[str, Any],
    recipe: Mapping[str, Any],
    *,
    validate: bool = True,
    sync_save_interval: bool = True,
) -> dict[str, Any]:
    """Apply overlay YAML sections cleanly onto a resolved base config without dropping fields."""
    _check_unknown_keys("overlay top-level", recipe, _ALLOWED_CONFIG_TOP_KEYS)
    _check_raw_flashmimic_nested_conflicts(recipe)
    validate_dotted_targets(recipe)

    # Track explicit delay fields in overlay vs inherited base defaults.
    _delay_keys = ("control_delay_prob", "control_delay_prob_start", "control_delay_ramp")
    explicit_overlay_env_delay: set[str] = set()
    if isinstance(recipe.get("env"), Mapping):
        for dk in _delay_keys:
            if dk in recipe["env"] and recipe["env"][dk] is not None:
                explicit_overlay_env_delay.add(dk)
    if isinstance(recipe.get("env_overrides"), Mapping):
        for dk in _delay_keys:
            if f"env.{dk}" in recipe["env_overrides"] and recipe["env_overrides"][f"env.{dk}"] is not None:
                explicit_overlay_env_delay.add(dk)

    for section in ("algo", "training", "env", "reward", "runtime", "flashmimic", "schedule"):
        if section in recipe:
            if not isinstance(recipe[section], Mapping):
                raise ValueError(f"overlay.{section} must be a mapping")
            if section not in cfg or not isinstance(cfg[section], dict):
                cfg[section] = {}
            _deep_merge(cfg[section], recipe[section])
    if "seeds" in recipe:
        if not isinstance(recipe["seeds"], Mapping):
            raise ValueError("overlay.seeds must be a mapping")
        cfg["seeds"] = copy.deepcopy(dict(recipe["seeds"]))
    for meta_key in ("notes", "metadata"):
        if meta_key in recipe:
            cfg[meta_key] = copy.deepcopy(recipe[meta_key])

    # Keep temp_target_entropy_anneal mutually exclusive ('final' vs 'final_sigma') across merge.
    ov_ent = (
        recipe.get("algo", {}).get("algo_params", {}).get("temp_target_entropy_anneal")
        if isinstance(recipe.get("algo"), Mapping)
        and isinstance(recipe.get("algo", {}).get("algo_params"), Mapping)
        else None
    )
    if isinstance(ov_ent, Mapping):
        base_ent = cfg.get("algo", {}).get("algo_params", {}).get("temp_target_entropy_anneal")
        if isinstance(base_ent, dict):
            if "final_sigma" in ov_ent and "final" not in ov_ent:
                base_ent.pop("final", None)
            elif "final" in ov_ent and "final_sigma" not in ov_ent:
                base_ent.pop("final_sigma", None)

    # Strictly namespaced override blocks.
    for override_block, prefix in _OVERRIDE_PREFIXES.items():
        block = recipe.get(override_block)
        if block is None:
            continue
        if not isinstance(block, Mapping):
            raise ValueError(f"overlay.{override_block} must be a mapping")
        for key, value in block.items():
            if not isinstance(key, str) or not key.startswith(prefix):
                raise ValueError(f"Key {key!r} in {override_block} must start with {prefix!r}")
            if value is None and override_block == "reward_overrides":
                parts = key.split(".")
                if len(parts) == 2 and parts[0] == "reward":
                    cfg.get("reward", {}).pop(parts[1], None)
                    continue
            _set_dotted(cfg, key, value)

    # Propagate overlay flashmimic delay, storage & physics/DR keys over inherited base defaults.
    ov_fm = recipe.get("flashmimic") if isinstance(recipe.get("flashmimic"), Mapping) else {}
    if ov_fm.get("progress_clock") == "updates" and isinstance(cfg.get("flashmimic"), dict):
        for wk in ("wall_clock_minutes", "updates_per_minute"):
            if wk not in ov_fm:
                cfg["flashmimic"].pop(wk, None)
    env_cfg = cfg.setdefault("env", {})
    for dk in _delay_keys:
        if dk in ov_fm and ov_fm[dk] is not None:
            vv = ov_fm[dk]
            if dk in explicit_overlay_env_delay:
                ev = env_cfg.get(dk)
                conflict = (ev != vv) if isinstance(vv, (list, tuple)) else (abs(float(ev) - float(vv)) > 1e-9)
                if conflict:
                    raise ValueError(
                        f"Conflicting explicit env.{dk}={ev!r} vs flashmimic.{dk}={vv!r}; "
                        "update a single source of truth."
                    )
            else:
                env_cfg[dk] = copy.deepcopy(vv)
                if isinstance(cfg.get("env_overrides"), dict):
                    cfg["env_overrides"].pop(f"env.{dk}", None)
    if "motion_table_storage" in ov_fm and ov_fm["motion_table_storage"] is not None:
        ov_mp = (
            recipe.get("env", {}).get("commands", {}).get("motion", {}).get("params", {})
            if isinstance(recipe.get("env"), Mapping)
            and isinstance(recipe.get("env", {}).get("commands"), Mapping)
            and isinstance(recipe.get("env", {}).get("commands", {}).get("motion"), Mapping)
            else {}
        )
        ov_env_ov = recipe.get("env_overrides") if isinstance(recipe.get("env_overrides"), Mapping) else {}
        explicit_mp_storage = (
            "env.commands.motion.params.motion_table_storage" in ov_env_ov
            or (isinstance(ov_mp, Mapping) and "motion_table_storage" in ov_mp)
        )
        if not explicit_mp_storage:
            env_cfg.setdefault("commands", {}).setdefault("motion", {}).setdefault("params", {})[
                "motion_table_storage"
            ] = str(ov_fm["motion_table_storage"]).strip().lower()
            if isinstance(cfg.get("env_overrides"), dict):
                cfg["env_overrides"].pop("env.commands.motion.params.motion_table_storage", None)
    for pk in (
        "acceleration_gate", "physics_feasible_dr", "excitation_sampling",
        "upper_body_lead", "hardware_dr", "critic_time_left_scale",
    ):
        if pk in ov_fm:
            env_cfg[pk] = copy.deepcopy(ov_fm[pk])
    # Synchronize opt-in exact_reflection_equivariance flag into actor_config.kwargs
    if "exact_reflection_equivariance" in ov_fm and ov_fm["exact_reflection_equivariance"] is not None:
        ap_blk = cfg.setdefault("algo", {}).setdefault("algo_params", {})
        ac_blk = ap_blk.get("actor_config")
        if isinstance(ac_blk, dict):
            ac_blk.setdefault("kwargs", {})["exact_reflection_equivariance"] = bool(
                ov_fm["exact_reflection_equivariance"]
            )

    # Optional critic_observations block (preserving base func & ground_geom_names=['floor']).
    critic_obs = recipe.get("critic_observations")
    if isinstance(critic_obs, Mapping) and "robot_body_support" in critic_obs:
        spec = critic_obs["robot_body_support"]
        terms = cfg.setdefault("env", {}).setdefault("observations", {}).setdefault("critic", {}).setdefault("terms", {})
        if spec is None:
            terms.pop("body_support", None)
        else:
            existing_bs = terms.get("body_support") if isinstance(terms.get("body_support"), Mapping) else {}
            existing_params = (
                copy.deepcopy(dict(existing_bs.get("params") or {}))
                if isinstance(existing_bs.get("params"), Mapping)
                else {}
            )
            override_params = dict(spec.get("params") or {}) if isinstance(spec.get("params"), Mapping) else {}
            params = _deep_merge(existing_params, override_params)
            params.setdefault("body_names", list(GROUND_SUPPORT_BODY_NAMES))
            params.setdefault("command_name", "motion")
            params.setdefault("threshold", 1.0)
            params.setdefault("force_history", 4)
            params.setdefault("ground_geom_names", list(GROUND_GEOM_NAMES))
            params.setdefault("include_log_force", True)
            params.setdefault("sensor_cfg", {"name": "contact_forces"})
            base_func = existing_bs.get("func")
            terms["body_support"] = {
                "func": (
                    base_func
                    if isinstance(base_func, str) and base_func.strip()
                    else "robot_body_support"
                ),
                "params": params,
                "history_length": int(spec.get("history_length", existing_bs.get("history_length", 4))),
            }

    # Sync mirror support metadata if replay_batch_transform is configured.
    mirror_cfg = cfg.get("algo", {}).get("algo_params", {}).get("replay_batch_transform")
    if isinstance(mirror_cfg, dict):
        kwargs = mirror_cfg.setdefault("kwargs", {})
        body_support = (
            cfg.get("env", {}).get("observations", {}).get("critic", {}).get("terms", {}).get("body_support")
        )
        if isinstance(body_support, Mapping):
            bs_params = body_support.get("params", {})
            kwargs.setdefault("support_body_names", list(bs_params.get("body_names", GROUND_SUPPORT_BODY_NAMES)))
            kwargs.setdefault("support_include_log_force", bool(bs_params.get("include_log_force", True)))
        # Auto-append asymmetric critic-only time_left mirror term when enabled.
        c_terms = kwargs.get("critic_terms")
        if isinstance(c_terms, list):
            c_names = {t[0] for t in c_terms if isinstance(t, (list, tuple)) and len(t) == 2}
            tl_scale = env_cfg.get("critic_time_left_scale", ov_fm.get("critic_time_left_scale"))
            if tl_scale is not None and "critic_time_left" not in c_names:
                c_terms.append(["critic_time_left", 1])

    if sync_save_interval and "max_iterations" in cfg.get("algo", {}):
        max_it = int(cfg["algo"]["max_iterations"])
        cfg["algo"]["save_interval"] = min(int(cfg["algo"].get("save_interval", max_it)), max_it)

    if validate:
        _validate_known_structure(cfg)
    return cfg


def _apply_recipe_overlays(cfg: dict[str, Any], recipe: Mapping[str, Any]) -> dict[str, Any]:
    return apply_overlay_sections(cfg, recipe, validate=True, sync_save_interval=True)


def load_yaml_or_json(path: Path | str) -> dict[str, Any]:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    try:
        if p.suffix.lower() == ".json":
            data = json.loads(text)
        else:
            data = yaml.safe_load(text)
    except (yaml.YAMLError, json.JSONDecodeError) as exc:
        loc = ""
        mark = getattr(exc, "problem_mark", None)
        if mark is not None:
            loc = f" (line {mark.line + 1}, column {mark.column + 1})"
        elif hasattr(exc, "lineno") and hasattr(exc, "colno"):
            loc = f" (line {exc.lineno}, column {exc.colno})"
        raise ValueError(f"Failed to parse config file {p}{loc}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in config file {p}, got {type(data).__name__}")
    return data


def validate_flashmimic_config(
    cfg: Mapping[str, Any],
    *,
    require_core_index: bool = False,
) -> dict[str, Any]:
    """Validate ``flashmimic`` section (schema + optional ``source_core_index`` existence & SHA256)."""
    fm = cfg.get("flashmimic")
    if not isinstance(fm, Mapping):
        raise ValueError("Missing or non-mapping 'flashmimic' section")
    _check_unknown_keys("flashmimic", fm, ALLOWED_FLASHMIMIC_KEYS)

    engine = fm.get("engine")
    if engine is not None and (not isinstance(engine, str) or engine.strip() not in ALLOWED_ENGINE_NAMES):
        raise ValueError(
            f"Unsupported flashmimic.engine={engine!r}; expected one of {sorted(ALLOWED_ENGINE_NAMES)}"
        )

    offsets = fm.get("future_frame_offsets")
    if not isinstance(offsets, (list, tuple)) or len(offsets) != 10:
        raise ValueError(
            f"flashmimic.future_frame_offsets must be a 10-element list of ints, got {offsets!r}"
        )
    if any(isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in offsets) or any(
        b <= a for a, b in zip(offsets, offsets[1:])
    ):
        raise ValueError(
            f"flashmimic.future_frame_offsets must be strictly increasing ints >= 1, got {offsets!r}"
        )

    cache_frames = validate_gpu_ref_cache_frames(fm.get("gpu_ref_cache_frames", 0), max(offsets))
    fine_mode = fm.get("fine_local_reward")
    if fine_mode not in ("off", "dual", "dual_ee"):
        raise ValueError(
            f"flashmimic.fine_local_reward must be one of ('off', 'dual', 'dual_ee'), got {fine_mode!r}"
        )

    storage = fm.get("motion_table_storage")
    if storage is not None and str(storage).strip().lower() not in ("cuda", "cpu_pinned"):
        raise ValueError(
            f"flashmimic.motion_table_storage must be 'cuda' or 'cpu_pinned', got {storage!r}"
        )

    fric = fm.get("friction_stratified")
    if fric is not None and (not isinstance(fric, (list, tuple)) or len(fric) != 5):
        raise ValueError(
            f"flashmimic.friction_stratified must be null or length-5 list, got {fric!r}"
        )

    delay_prob = float(fm.get("control_delay_prob", 0.0))
    if not (0.0 <= delay_prob <= 1.0):
        raise ValueError(
            f"flashmimic.control_delay_prob must be in [0, 1], got {delay_prob!r}"
        )

    wrist_dr = fm.get("wrist_load_dr")
    if wrist_dr is not None and (not isinstance(wrist_dr, (list, tuple)) or len(wrist_dr) != 2):
        raise ValueError(
            f"flashmimic.wrist_load_dr must be null or length-2 list, got {wrist_dr!r}"
        )

    from flashmimic.engine.acceleration_gate import parse_acceleration_gate_config
    from flashmimic.engine.dynamic_physics import (
        parse_excitation_sampling_config,
        parse_physics_feasible_dr_config,
        parse_upper_body_lead_config,
    )
    from flashmimic.engine.hardware_dr import parse_hardware_dr_config
    from flashmimic.engine.mjcf_opt import resolve_engine_optin_flags

    ap_blk = cfg.get("algo", {}).get("algo_params", {}) if isinstance(cfg.get("algo"), Mapping) else {}
    resolve_engine_optin_flags(dict(fm), dict(ap_blk) if isinstance(ap_blk, Mapping) else {})
    parse_acceleration_gate_config(fm.get("acceleration_gate"))
    parse_physics_feasible_dr_config(fm.get("physics_feasible_dr"))
    parse_excitation_sampling_config(fm.get("excitation_sampling"))
    parse_upper_body_lead_config(fm.get("upper_body_lead"))
    parse_hardware_dr_config(fm.get("hardware_dr"))

    # Validate optional analytical terrain settings (default OFF).
    terrain_enabled = fm.get("terrain_enabled")
    if terrain_enabled is not None and not isinstance(terrain_enabled, bool):
        raise ValueError(
            f"flashmimic.terrain_enabled must be a strict bool, got {terrain_enabled!r}"
        )
    terrain_slots = fm.get("terrain_box_slots", 0)
    if (
        isinstance(terrain_slots, bool)
        or not isinstance(terrain_slots, int)
        or not (0 <= terrain_slots <= 12)
    ):
        raise ValueError(
            f"flashmimic.terrain_box_slots must be an integer in [0, 12], got {terrain_slots!r}"
        )
    terrain_knots = fm.get("terrain_prob_knots")
    if terrain_knots is not None:
        if not isinstance(terrain_knots, (list, tuple)) or len(terrain_knots) < 1:
            raise ValueError(
                f"flashmimic.terrain_prob_knots must be null or non-empty list of [frac, prob], got {terrain_knots!r}"
            )
        prev_frac = -1.0
        for knot in terrain_knots:
            if not isinstance(knot, (list, tuple)) or len(knot) != 2:
                raise ValueError(f"Invalid terrain_prob_knots entry: {knot!r}")
            frac, prob = float(knot[0]), float(knot[1])
            if not (0.0 <= frac <= 1.0) or frac < prev_frac or not (0.0 <= prob <= 1.0):
                raise ValueError(f"Invalid terrain_prob_knots schedule point: {knot!r}")
            prev_frac = frac

    core_index = fm.get("source_core_index")
    core_sha = fm.get("source_core_sha256")
    if core_index is not None:
        if not isinstance(core_index, str) or not core_index.strip():
            raise ValueError(
                f"flashmimic.source_core_index must be a non-empty path or null, got {core_index!r}"
            )
        idx_path = Path(core_index).expanduser().resolve()
        if not idx_path.is_file():
            raise FileNotFoundError(
                f"flashmimic.source_core_index file not found: {idx_path}"
            )
        if isinstance(core_sha, str) and core_sha.strip():
            actual_sha = hashlib.sha256(idx_path.read_bytes()).hexdigest()
            if actual_sha != core_sha.strip().lower():
                raise ValueError(
                    f"flashmimic.source_core_index SHA256 mismatch for {idx_path}: "
                    f"expected {core_sha}, got {actual_sha}"
                )
    elif require_core_index:
        warnings.warn(
            "flashmimic.source_core_index is null; training will fall back to Sampling.",
            UserWarning,
            stacklevel=2,
        )
    return dict(fm, gpu_ref_cache_frames=cache_frames)


DEFAULT_TERRAIN_PROB_KNOTS: list[list[float]] = [
    [0.0, 0.15],
    [0.06, 0.15],
    [0.20, 0.30],
    [0.60, 0.30],
    [0.85, 0.08],
    [1.0, 0.08],
]


def enable_terrain_config(
    cfg: dict[str, Any],
    *,
    slots: int = 12,
    actor_blind: bool | None = None,
) -> dict[str, Any]:
    """Activate 12-box analytical terrain co-training wiring on a loaded G1 config."""
    fm = cfg.setdefault("flashmimic", {})
    env_cfg = cfg.setdefault("env", {})
    eff_blind = bool(
        actor_blind
        if actor_blind is not None
        else fm.get("actor_blind_terrain", env_cfg.get("actor_blind_terrain", False))
    )
    eff_slots = int(slots) if int(slots) > 0 else 12
    fm["terrain_enabled"] = True
    fm["terrain_box_slots"] = eff_slots
    fm["sampler"] = "FlatTerrainMixedSampling"
    if fm.get("terrain_prob_knots") is None and not any(
        fm.get(k) is not None for k in ("terrain_prob_start", "terrain_prob_end", "terrain_ramp_frac")
    ):
        fm["terrain_prob_knots"] = copy.deepcopy(DEFAULT_TERRAIN_PROB_KNOTS)
    if fm.get("variant") == "g1_terrain_default_off":
        fm["variant"] = "g1_terrain"

    ap = cfg.setdefault("algo", {}).setdefault("algo_params", {})
    ac = ap.get("actor_config")
    if isinstance(ac, dict):
        ac_kw = ac.setdefault("kwargs", {})
        ac_kw["height_scan_dim"] = 0 if eff_blind else 121
        if not eff_blind:
            ac_kw.setdefault("height_hidden_dim", 256)

    obs = env_cfg.setdefault("observations", {})
    c_terms = obs.setdefault("critic", {}).setdefault("terms", {})
    c_terms.setdefault(
        "terrain_height_scan",
        {"func": "terrain_height_scan", "params": {"nx": 11, "ny": 11}, "history_length": 1},
    )
    c_terms["terrain_boxes"] = {
        "func": "terrain_boxes",
        "params": {"num_slots": eff_slots},
        "history_length": 1,
    }
    a_terms = obs.setdefault("actor", {}).setdefault("terms", {})
    if eff_blind:
        a_terms.pop("terrain_height_scan", None)
    else:
        a_terms.setdefault(
            "terrain_height_scan",
            {"func": "terrain_height_scan", "params": {"nx": 11, "ny": 11}, "history_length": 1},
        )

    rbt = ap.get("replay_batch_transform")
    if isinstance(rbt, dict):
        rkw = rbt.setdefault("kwargs", {})
        rkw["height_scan_grid"] = [11, 11]
        ct = list(rkw.get("critic_terms") or [])
        if ["terrain_height_scan", 1] not in ct and ("terrain_height_scan", 1) not in ct:
            ct.append(["terrain_height_scan", 1])
        if ["terrain_boxes", 1] not in ct and ("terrain_boxes", 1) not in ct:
            ct.append(["terrain_boxes", 1])
        rkw["critic_terms"] = ct
        at = [t for t in (rkw.get("actor_terms") or []) if t not in (["terrain_height_scan", 1], ("terrain_height_scan", 1))]
        if not eff_blind:
            at.append(["terrain_height_scan", 1])
        rkw["actor_terms"] = at
    return cfg


def _apply_max_iterations_override(cfg: dict[str, Any], max_iterations: int) -> None:
    """Apply an explicit ``max_iterations`` budget consistently across algo, engine, and schedules."""
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 1:
        raise ValueError(f"max_iterations must be an integer >= 1, got {max_iterations!r}")
    max_it = int(max_iterations)

    fm = cfg.get("flashmimic") if isinstance(cfg.get("flashmimic"), dict) else None
    sched = cfg.get("schedule") if isinstance(cfg.get("schedule"), dict) else None
    algo = cfg.setdefault("algo", {})
    ap = algo.get("algo_params") if isinstance(algo.get("algo_params"), dict) else {}

    orig_total_raw = (
        (sched.get("total_updates") if sched else None)
        or (fm.get("total_updates") if fm else None)
        or (fm.get("schedule_steps") if fm else None)
        or algo.get("max_iterations")
        or max_it
    )
    orig_total = max(1, int(orig_total_raw))

    algo["max_iterations"] = max_it
    algo["save_interval"] = min(int(algo.get("save_interval", max_it)), max_it)

    if fm is not None:
        fm["progress_clock"] = "updates"
        fm["total_updates"] = max_it
        fm["schedule_steps"] = max_it
        fm.pop("wall_clock_minutes", None)
        fm.pop("updates_per_minute", None)
        if fm.get("swa_clock") == "wall_clock":
            fm["swa_clock"] = "updates"
            fm.pop("swa_wall_clock_minutes", None)
        if isinstance(fm.get("swa_update_steps"), list):
            fm["swa_update_steps"] = [int(x) for x in fm["swa_update_steps"] if int(x) < max_it]

    if sched is not None:
        sched["progress_clock"] = "updates"
        sched["total_updates"] = max_it
        sched.pop("horizon_seconds", None)
        if sched.get("swa_clock") == "wall_clock":
            sched["swa_clock"] = "updates"
            sched.pop("swa_wall_clock_minutes", None)
        if isinstance(sched.get("swa_update_steps"), list):
            sched["swa_update_steps"] = [int(x) for x in sched["swa_update_steps"] if int(x) < max_it]

    if max_it < orig_total:
        scale = float(max_it) / float(orig_total)
        if fm is not None:
            fm.pop("ema_half_life_ratio", None)

        ent = ap.get("temp_target_entropy_anneal")
        if isinstance(ent, dict) and "start" in ent and "end" in ent and int(ent["end"]) > max_it:
            if max_it == 1:
                ent["start"] = 0
                ent["end"] = 1
                if fm is not None:
                    fm["allow_early_entropy_anneal"] = True
                if sched is not None:
                    sched["allow_early_entropy_anneal"] = True
            else:
                new_start = min(max_it - 1, max(1, int(round(int(ent["start"]) * scale))))
                new_end = max(new_start + 1, min(max_it, int(round(int(ent["end"]) * scale))))
                ent["start"] = new_start
                ent["end"] = new_end
            if sched is not None:
                if "entropy_anneal_start_step" in sched:
                    sched["entropy_anneal_start_step"] = ent["start"]
                if "entropy_anneal_end_step" in sched:
                    sched["entropy_anneal_end_step"] = ent["end"]

        gr = ap.get("gamma_ramp")
        if isinstance(gr, dict) and "end_iteration" in gr and int(gr["end_iteration"]) > max_it:
            if max_it == 1:
                gr["start_iteration"] = 0
                gr["end_iteration"] = 1
            else:
                new_s = min(max_it - 1, max(0, int(round(int(gr.get("start_iteration", 0)) * scale))))
                new_e = max(new_s + 1, min(max_it, int(round(int(gr["end_iteration"]) * scale))))
                gr["start_iteration"] = new_s
                gr["end_iteration"] = new_e

        per_cfg = ap.get("c51_per")
        if isinstance(per_cfg, dict):
            for pk in ("alpha_anneal_steps", "beta_anneal_steps"):
                if pk in per_cfg and per_cfg[pk] is not None and int(per_cfg[pk]) > max_it:
                    per_cfg[pk] = max(1, int(round(int(per_cfg[pk]) * scale)))
                    if sched is not None:
                        sk = f"per_{pk}"
                        if sk in sched:
                            sched[sk] = per_cfg[pk]

        acc = ap.get("residual_action_acc_ramp")
        if isinstance(acc, dict) and "end" in acc and int(acc["end"]) > max_it:
            new_s = min(max_it, max(0, int(round(int(acc.get("start", 0)) * scale))))
            new_e = max(new_s, min(max_it, int(round(int(acc["end"]) * scale))))
            acc["start"] = new_s
            acc["end"] = new_e


def _resolve_yaml_chain(
    resolved_path: Path,
    *,
    explicit_base_path: Path | str | None = None,
    _seen: frozenset[Path] = frozenset(),
) -> dict[str, Any]:
    """Recursively resolve a standalone YAML/JSON or chained ``base_config`` overlay tree."""
    canon = resolved_path.resolve()
    if canon in _seen:
        raise ValueError(f"Circular base_config reference detected at {canon}")
    next_seen = _seen | {canon}
    raw = load_yaml_or_json(resolved_path)

    if "config" in raw and isinstance(raw["config"], dict) and "env" in raw["config"]:
        _check_raw_flashmimic_nested_conflicts(raw)
        validate_dotted_targets(raw)
        cfg = copy.deepcopy(raw["config"])
        for k in ("flashmimic", "schedule", "seeds"):
            if k in raw and k not in cfg:
                cfg[k] = copy.deepcopy(raw[k])
        outer_robot = raw.get("robot")
        reconciled_robot = _validate_known_structure(cfg, outer_robot=outer_robot)
        if outer_robot is not None:
            cfg.setdefault("flashmimic", {})["robot"] = reconciled_robot
        return cfg

    if "env" in raw and "reward" in raw and "algo" in raw and "base_config" not in raw:
        _check_raw_flashmimic_nested_conflicts(raw)
        validate_dotted_targets(raw)
        cfg = copy.deepcopy(raw)
        _validate_known_structure(cfg)
        return cfg

    declared_base = raw.get("base_config")
    if declared_base is not None:
        base_path = _resolve_base_config_path(resolved_path, declared_base)
        if explicit_base_path is not None and base_path.name == "base.yaml":
            base_path = _resolve_base_config_path(resolved_path, explicit_base_path)
            parent_cfg = _resolve_yaml_chain(base_path, _seen=next_seen)
        else:
            parent_cfg = _resolve_yaml_chain(
                base_path, explicit_base_path=explicit_base_path, _seen=next_seen
            )
    else:
        base_path = _resolve_base_config_path(resolved_path, explicit_base_path)
        parent_cfg = _resolve_yaml_chain(base_path, _seen=next_seen)
    out = _apply_recipe_overlays(parent_cfg, raw)
    out.pop("base_config", None)
    return out


def load_config(
    config_path: Path | str | None = None,
    *,
    base_config_path: Path | str | None = None,
    motion_manifest: Path | str | None = None,
    mmap_sidecar: Path | str | None = None,
    core_index: Path | str | None = None,
    source_core_sha256: str | None = None,
    clip_blacklist: Path | str | None = None,
    clip_blacklist_sha256: str | None = None,
    seed: int | None = None,
    max_iterations: int | None = None,
    num_envs: int | None = None,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Load and resolve a complete FlashMimic training/evaluation config.

    Accepts:
      - A preset overlay YAML (merged onto ``configs/base.yaml`` or chained ``base_config``)
      - A full resolved config YAML or ``run_config.json`` (including ``{"config": ...}``)
      - ``None`` (defaults to ``configs/g1_default.yaml``)
    """
    resolved_path = resolve_config_path(config_path)
    cfg = _resolve_yaml_chain(resolved_path, explicit_base_path=base_config_path)

    # Apply runtime CLI/env data path bindings (never hardcoded in repo).
    manifest_val = motion_manifest or os.environ.get("FLASHMIMIC_MOTION_MANIFEST")
    if manifest_val is not None:
        cfg["env"]["commands"]["motion"]["params"]["motion_file"] = str(
            Path(manifest_val).expanduser().resolve()
        )

    mmap_val = (
        mmap_sidecar
        or os.environ.get("FLASHMIMIC_MOTION_STORE_DIR")
        or os.environ.get("FLASHMIMIC_GLOBAL_MMAP_SIDECAR")
    )
    if mmap_val is not None:
        cfg["env"]["commands"]["motion"]["params"]["global_mmap_sidecar"] = str(
            Path(mmap_val).expanduser().resolve()
        )

    if seed is not None:
        cfg["algo"]["seed"] = int(seed)
        cfg["env"]["seed"] = int(seed)
        mirror_cfg = cfg.get("algo", {}).get("algo_params", {}).get("replay_batch_transform")
        if isinstance(mirror_cfg, dict) and isinstance(mirror_cfg.get("kwargs"), dict):
            mirror_cfg["kwargs"]["seed"] = 147009 + int(seed) - 42

    if num_envs is not None:
        cfg["algo"]["num_envs"] = int(num_envs)

    if max_iterations is not None:
        _apply_max_iterations_override(cfg, max_iterations)

    if output_dir is not None:
        cfg.setdefault("training", {})["log_dir"] = str(Path(output_dir).expanduser().resolve())

    if "flashmimic" in cfg:
        if clip_blacklist_sha256 is not None and str(clip_blacklist_sha256).strip():
            cfg["flashmimic"]["clip_blacklist_sha256"] = str(clip_blacklist_sha256).strip().lower()
        if clip_blacklist is not None:
            resolved_bl = resolve_config_path(clip_blacklist)
            cfg["flashmimic"]["clip_blacklist_path"] = str(resolved_bl.expanduser().resolve())
        elif isinstance(cfg["flashmimic"].get("clip_blacklist_path"), str) and cfg["flashmimic"]["clip_blacklist_path"].strip():
            resolved_bl = resolve_config_path(cfg["flashmimic"]["clip_blacklist_path"])
            cfg["flashmimic"]["clip_blacklist_path"] = str(resolved_bl.expanduser().resolve())

        sha_val = source_core_sha256 or os.environ.get("FLASHMIMIC_SOURCE_CORE_SHA256")
        if isinstance(sha_val, str) and sha_val.strip():
            prev_sha = cfg["flashmimic"].get("source_core_sha256")
            new_sha = sha_val.strip().lower()
            cfg["flashmimic"]["source_core_sha256"] = new_sha
            # When overriding a preset's built-in corpus core SHA with a custom corpus core SHA
            # (and NO blacklist is bound), relax the built-in canonical active clip count pin.
            if (
                isinstance(prev_sha, str)
                and prev_sha.strip().lower() != new_sha
                and cfg["flashmimic"].get("expected_active_clips") in (129430, 129300)
                and cfg["flashmimic"].get("clip_blacklist_path") is None
            ):
                cfg["flashmimic"]["expected_active_clips"] = None
        core_val = core_index or os.environ.get("FLASHMIMIC_CORE_INDEX")
        if isinstance(core_val, (str, Path)) and str(core_val).strip():
            cfg["flashmimic"]["source_core_index"] = str(Path(core_val).expanduser().resolve())
        fm = validate_flashmimic_config(cfg, require_core_index=False)
        cfg["flashmimic"]["gpu_ref_cache_frames"] = fm["gpu_ref_cache_frames"]
        motion_params = (
            cfg.setdefault("env", {})
            .setdefault("commands", {})
            .setdefault("motion", {})
            .setdefault("params", {})
        )
        motion_params["future_frame_offsets"] = list(fm["future_frame_offsets"])
        if fm.get("motion_table_storage") is not None:
            motion_params["motion_table_storage"] = str(fm["motion_table_storage"]).strip().lower()
        if fm.get("source_core_index") is not None:
            resolved_idx = str(Path(fm["source_core_index"]).expanduser().resolve())
            cfg["flashmimic"]["source_core_index"] = resolved_idx
            motion_params["source_core_index"] = resolved_idx
            if fm.get("source_core_sha256") is not None:
                motion_params["source_core_sha256"] = str(fm["source_core_sha256"]).strip().lower()
            else:
                motion_params.pop("source_core_sha256", None)
        else:
            if motion_params.get("source_core_index") is not None:
                raise ValueError(
                    "Unverified nested env.commands.motion.params.source_core_index is not allowed "
                    "when flashmimic.source_core_index is null; pass --core-index or set "
                    "flashmimic.source_core_index."
                )
            motion_params.pop("source_core_index", None)
            if fm.get("source_core_sha256") is not None:
                motion_params["source_core_sha256"] = str(fm["source_core_sha256"]).strip().lower()
            else:
                motion_params.pop("source_core_sha256", None)
        if fm.get("source_schedule_mode") is not None:
            motion_params["source_schedule_mode"] = str(fm["source_schedule_mode"])

    return cfg
