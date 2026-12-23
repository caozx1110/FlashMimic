"""Configuration loading, deep merging, and backward-compatible target normalization."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from collections.abc import Mapping, MutableMapping
from pathlib import Path
from typing import Any

import yaml

from flashmimic.tasks.constants import GROUND_GEOM_NAMES, GROUND_SUPPORT_BODY_NAMES
from flashmimic.engine.runner import (
    ALLOWED_ACTION_JOINT_POS_KEYS,
    ALLOWED_ALGO_KEYS,
    ALLOWED_ALGO_PARAMS_KEYS,
    ALLOWED_ENV_KEYS,
    ALLOWED_FLASHMIMIC_KEYS,
    ALLOWED_SUB_KEYS,
    ALLOWED_TOP_LEVEL_KEYS,
)
from flashmimic.engine.schedule import TrainingScheduleConfig

DEFAULT_RECIPE_NAME = "g1_default.yaml"

_ALLOWED_CONFIG_TOP_KEYS = ALLOWED_TOP_LEVEL_KEYS | frozenset({"base_config", "schema"})
_ALLOWED_SCHEDULE_KEYS = frozenset(TrainingScheduleConfig.__dataclass_fields__.keys())
_OVERRIDE_PREFIXES: dict[str, str] = {
    "action_overrides": "env.actions.",
    "env_overrides": "env.",
    "reward_overrides": "reward.",
}

# Canonical module remapping for backward-compatible loading of legacy configs/checkpoints
# by trailing module/symbol suffix (no hardcoded private package names required).
_MODULE_REMAP: dict[str, str] = {
    "tasks.tensor_observations": "flashmimic.tasks.tensor_observations",
    "tasks.tensor_terms": "flashmimic.tasks.tensor_terms",
    "tasks.tensor_actions": "flashmimic.tasks.tensor_actions",
    "tasks.critic_support": "flashmimic.tasks.critic_support",
    "tasks.official_events": "flashmimic.tasks.domain_randomization",
    "tasks.official_physics": "flashmimic.tasks.domain_randomization",
    "tasks.parity_friction": "flashmimic.tasks.domain_randomization",
    "tasks.domain_randomization": "flashmimic.tasks.domain_randomization",
    "supermimic_evaluation": "flashmimic.evaluation.protocols",
    "evaluation.protocols": "flashmimic.evaluation.protocols",
}

_SYMBOL_ALIASES: dict[str, str] = {
    "SonicTensorJointPositionActionCfg": "FlashMimicJointPositionActionCfg",
}

_BUILDER_REMAP: dict[str, str] = {
    "build_resrms_actor": "flashmimic.algorithms.actors:build_resrms_actor",
    "build_actor": "flashmimic.algorithms.actors:build_actor",
    "ReplayMirrorTransform": "flashmimic.algorithms.mirror:ReplayMirrorTransform",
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


def normalize_target_string(value: str) -> str:
    """Rewrite legacy dotted target / callable / builder strings into ``flashmimic.*``."""
    if not isinstance(value, str):
        return value
    if value == "sonic://scene_sonic.xml":
        return "flashmimic://scene_flashmimic.xml"
    if value == "SonicTorchFlashSACG1Tracking":
        return "FlashMimicDirectG1Tracking"

    # Builder syntax: ``pkg.mod:fn``
    if ":" in value:
        _mod, fn_name = value.rsplit(":", 1)
        if fn_name in _BUILDER_REMAP:
            return _BUILDER_REMAP[fn_name]
        return value

    # Never touch external framework targets (e.g., unilab.*).
    if value.startswith(("unilab.", "unisim.", "torch.", "flashmimic.")):
        return value

    parts = value.split(".")
    if len(parts) >= 3:
        symbol = _SYMBOL_ALIASES.get(parts[-1], parts[-1])
        # Match 2-segment suffix (e.g. tasks.tensor_observations) or 1-segment suffix
        for suffix_len in (2, 1):
            if len(parts) > suffix_len + 1:
                mod_suffix = ".".join(parts[-(suffix_len + 1) : -1])
                if mod_suffix in _MODULE_REMAP:
                    return f"{_MODULE_REMAP[mod_suffix]}.{symbol}"
    return value


def normalize_config_targets(obj: Any) -> Any:
    """Recursively normalize legacy target strings in a config tree (non-destructive copy)."""
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k in ("func", "_target_", "builder", "target", "model_file", "task_name") and isinstance(
                v, str
            ):
                out[k] = normalize_target_string(v)
            else:
                out[k] = normalize_config_targets(v)
        if "training" in out and "env" in out:
            training = out.get("training")
            env_cfg = out.get("env")
            if isinstance(training, dict) and isinstance(env_cfg, dict):
                nan_guard = training.get("nan_guard")
                if isinstance(nan_guard, dict) and "defer_validation" in nan_guard:
                    defer = nan_guard.pop("defer_validation")
                    if defer is not None and "finite_validation_mode" not in env_cfg:
                        env_cfg["finite_validation_mode"] = "deferred" if bool(defer) else "strict"
                if "finite_validation_interval" in training:
                    interval = training.pop("finite_validation_interval")
                    if interval is not None and "finite_validation_interval" not in env_cfg:
                        env_cfg["finite_validation_interval"] = interval
        return out
    if isinstance(obj, list):
        return [normalize_config_targets(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(normalize_config_targets(v) for v in obj)
    if isinstance(obj, str):
        return normalize_target_string(obj)
    return obj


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
        raise ValueError(f"Unknown configuration field(s) in {section}: {unknown}")


def _validate_known_structure(cfg: Mapping[str, Any]) -> None:
    """Enforce unknown-field rejection aligned with ``flashmimic.engine.runner.validate_training_config``."""
    _check_unknown_keys("top-level", cfg, _ALLOWED_CONFIG_TOP_KEYS)
    if isinstance(cfg.get("flashmimic"), Mapping):
        _check_unknown_keys("flashmimic", cfg["flashmimic"], ALLOWED_FLASHMIMIC_KEYS)
    if isinstance(cfg.get("schedule"), Mapping):
        _check_unknown_keys("schedule", cfg["schedule"], _ALLOWED_SCHEDULE_KEYS)
    if isinstance(cfg.get("algo"), Mapping):
        _check_unknown_keys("algo", cfg["algo"], ALLOWED_ALGO_KEYS)
        ap = cfg["algo"].get("algo_params")
        if isinstance(ap, Mapping):
            _check_unknown_keys("algo.algo_params", ap, ALLOWED_ALGO_PARAMS_KEYS)
            for sub_key, allowed_set in ALLOWED_SUB_KEYS.items():
                if isinstance(ap.get(sub_key), Mapping):
                    _check_unknown_keys(f"algo.algo_params.{sub_key}", ap[sub_key], allowed_set)
    if isinstance(cfg.get("env"), Mapping):
        _check_unknown_keys("env", cfg["env"], ALLOWED_ENV_KEYS)
        acts = cfg["env"].get("actions")
        if isinstance(acts, Mapping) and isinstance(acts.get("joint_pos"), Mapping):
            _check_unknown_keys("env.actions.joint_pos", acts["joint_pos"], ALLOWED_ACTION_JOINT_POS_KEYS)


def _apply_recipe_overlays(cfg: dict[str, Any], recipe: Mapping[str, Any]) -> dict[str, Any]:
    """Apply overlay YAML sections cleanly onto a resolved base config without dropping fields."""
    _check_unknown_keys("overlay top-level", recipe, _ALLOWED_CONFIG_TOP_KEYS)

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

    for section in ("algo", "training", "env", "reward", "runtime", "flashmimic", "schedule", "seeds"):
        if section in recipe:
            if not isinstance(recipe[section], Mapping):
                raise ValueError(f"overlay.{section} must be a mapping")
            if section not in cfg or not isinstance(cfg[section], dict):
                cfg[section] = {}
            _deep_merge(cfg[section], recipe[section])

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

    # Propagate overlay flashmimic delay keys over inherited base defaults; reject explicit conflicts.
    ov_fm = recipe.get("flashmimic") if isinstance(recipe.get("flashmimic"), Mapping) else {}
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

    # Optional critic_observations block (preserving base func namespace & ground_geom_names=['floor']).
    critic_obs = recipe.get("critic_observations")
    if isinstance(critic_obs, Mapping) and "robot_body_support" in critic_obs:
        spec = critic_obs["robot_body_support"]
        terms = cfg["env"]["observations"]["critic"]["terms"]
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
        body_support = cfg["env"]["observations"]["critic"]["terms"].get("body_support")
        if body_support is not None:
            bs_params = body_support.get("params", {})
            kwargs.setdefault("support_body_names", list(bs_params.get("body_names", GROUND_SUPPORT_BODY_NAMES)))
            kwargs.setdefault("support_include_log_force", bool(bs_params.get("include_log_force", True)))

    # Keep lifecycle checkpoint_iterations within algo.max_iterations when present.
    if "max_iterations" in cfg.get("algo", {}):
        max_it = int(cfg["algo"]["max_iterations"])
        cfg["algo"]["save_interval"] = min(int(cfg["algo"].get("save_interval", max_it)), max_it)
        lifecycle = cfg.get("training", {}).get("lifecycle")
        if isinstance(lifecycle, dict):
            lifecycle.pop("max_iterations", None)
            ckpts = lifecycle.get("checkpoint_iterations")
            if isinstance(ckpts, list):
                lifecycle["checkpoint_iterations"] = [int(x) for x in ckpts if int(x) <= max_it]

    normalized = normalize_config_targets(cfg)
    _validate_known_structure(normalized)
    return normalized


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
    if core_index is None:
        if require_core_index:
            raise ValueError(
                "flashmimic.source_core_index is required for prototype-warmup training; "
                "pass --core-index /path/to/core_index.json, set FLASHMIMIC_CORE_INDEX, "
                "or explicitly pass --allow-uniform-fallback."
            )
    else:
        if not isinstance(core_index, str) or not core_index.strip():
            raise ValueError(
                f"flashmimic.source_core_index must be a non-empty path or null, got {core_index!r}"
            )
        idx_path = Path(core_index).expanduser().resolve()
        if not idx_path.is_file():
            raise FileNotFoundError(
                f"flashmimic.source_core_index file not found: {idx_path}"
            )
        if not isinstance(core_sha, str) or not core_sha.strip():
            raise ValueError(
                "flashmimic.source_core_sha256 is required when source_core_index is set."
            )
        actual_sha = hashlib.sha256(idx_path.read_bytes()).hexdigest()
        if actual_sha != core_sha.strip().lower():
            raise ValueError(
                f"flashmimic.source_core_index SHA256 mismatch for {idx_path}: "
                f"expected {core_sha}, got {actual_sha}"
            )
    return dict(fm)


def load_config(
    config_path: Path | str | None = None,
    *,
    base_config_path: Path | str | None = None,
    motion_manifest: Path | str | None = None,
    mmap_sidecar: Path | str | None = None,
    core_index: Path | str | None = None,
    source_core_sha256: str | None = None,
    seed: int | None = None,
    max_iterations: int | None = None,
    num_envs: int | None = None,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Load and resolve a complete FlashMimic training/evaluation config.

    Accepts:
      - A preset overlay YAML (merged onto ``configs/base.yaml``)
      - A full resolved config YAML or ``run_config.json`` (including ``{"config": ...}``)
      - ``None`` (defaults to ``configs/g1_default.yaml``)
    """
    resolved_path = resolve_config_path(config_path)
    raw = load_yaml_or_json(resolved_path)

    if "config" in raw and isinstance(raw["config"], dict) and "env" in raw["config"]:
        # Full run_config.json document
        cfg = normalize_config_targets(copy.deepcopy(raw["config"]))
        for k in ("flashmimic", "schedule", "seeds"):
            if k in raw and k not in cfg:
                cfg[k] = copy.deepcopy(raw[k])
        _validate_known_structure(cfg)
    elif "env" in raw and "reward" in raw and "algo" in raw and "base_config" not in raw:
        # Standalone full YAML/JSON config
        cfg = normalize_config_targets(copy.deepcopy(raw))
        _validate_known_structure(cfg)
    else:
        # Overlay recipe merged onto base.yaml
        base_path = _resolve_base_config_path(
            resolved_path,
            base_config_path if base_config_path is not None else raw.get("base_config"),
        )
        base = load_yaml_or_json(base_path)
        cfg = _apply_recipe_overlays(base, raw)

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
        max_it = int(max_iterations)
        cfg["algo"]["max_iterations"] = max_it
        cfg["algo"]["save_interval"] = min(int(cfg["algo"].get("save_interval", max_it)), max_it)
        lifecycle = cfg.get("training", {}).get("lifecycle")
        if isinstance(lifecycle, dict):
            lifecycle.pop("max_iterations", None)
            lifecycle["checkpoint_iterations"] = [max_it]

    if output_dir is not None:
        cfg["training"]["log_dir"] = str(Path(output_dir).expanduser().resolve())

    if "flashmimic" in cfg:
        sha_val = source_core_sha256 or os.environ.get("FLASHMIMIC_SOURCE_CORE_SHA256")
        if isinstance(sha_val, str) and sha_val.strip():
            cfg["flashmimic"]["source_core_sha256"] = sha_val.strip().lower()
        core_val = core_index or os.environ.get("FLASHMIMIC_CORE_INDEX")
        if isinstance(core_val, (str, Path)) and str(core_val).strip():
            cfg["flashmimic"]["source_core_index"] = str(Path(core_val).expanduser().resolve())
        fm = validate_flashmimic_config(cfg, require_core_index=False)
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
            motion_params["source_core_sha256"] = str(fm["source_core_sha256"]).strip().lower()
        else:
            if motion_params.get("source_core_index") is not None:
                raise ValueError(
                    "Unverified nested env.commands.motion.params.source_core_index is not allowed "
                    "when flashmimic.source_core_index is null; pass --core-index or set "
                    "flashmimic.source_core_index with source_core_sha256."
                )
            motion_params.pop("source_core_index", None)
            if fm.get("source_core_sha256") is not None:
                motion_params["source_core_sha256"] = str(fm["source_core_sha256"]).strip().lower()
            else:
                motion_params.pop("source_core_sha256", None)
        if fm.get("source_schedule_mode") is not None:
            motion_params["source_schedule_mode"] = str(fm["source_schedule_mode"])

    return cfg
