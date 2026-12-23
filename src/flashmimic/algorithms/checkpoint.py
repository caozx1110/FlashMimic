"""Strict checkpoint and portable actor-pack loading for evaluation and ONNX export.

Supports:
  1. Compact portable actor packs (``flashmimic.actor-pack.v1`` containing
     ``actor``, ``obs_normalizer``, ``actor_semantics``, and ``config``).
  2. Full FlashSAC learner checkpoints (``model_*.pt`` with raw actor, optional
     ``actor_ema`` snapshots, and explicit/embedded/sibling run config).

All builder specifiers, config references, dimensions, and weight shapes are
validated strictly without silent fallbacks or legacy alias rewriting.
"""

from __future__ import annotations

import copy
import inspect
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from flashmimic.algorithms.actor_ema import actor_state_for_ema
from flashmimic.algorithms.actors import resolve_actor_builder
from flashmimic.config import (
    load_config,
    load_yaml_or_json,
    validate_canonical_identifiers,
    validate_config_structure,
)
from flashmimic.config_schema import normalize_joint_pos_scale
from flashmimic.robots import from_cfg, robot_spec
from flashmimic.utils import sha256_file

ACTOR_PACK_SCHEMA = "flashmimic.actor-pack.v1"

_STRUCTURAL_ACTOR_KEYS: tuple[str, ...] = (
    "goal_dim",
    "hidden_dim",
    "num_blocks",
    "hyperspherical_norm",
    "height_scan_dim",
)


class FrozenObsNormalizer(nn.Module):
    """Frozen eval-mode Welford observation normalizer matching ``EmpiricalNormalization``."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor, eps: float = 1e-2) -> None:
        super().__init__()
        self.register_buffer(
            "_mean", mean.detach().to(dtype=torch.float32).reshape(1, -1).clone()
        )
        self.register_buffer(
            "_std", std.detach().to(dtype=torch.float32).reshape(1, -1).clone()
        )
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self._mean) / (self._std + self.eps)


@dataclass
class RestoredActor:
    """Loaded FlashMimic deterministic policy + frozen observation normalizer + config."""

    actor: nn.Module
    obs_normalizer: nn.Module
    config: dict[str, Any]
    metadata: dict[str, Any]
    device: torch.device

    @torch.inference_mode()
    def deterministic_action(self, obs: torch.Tensor) -> torch.Tensor:
        """Compute deterministic normalized action ``tanh(mu_theta(norm(obs)))`` in [-1, 1]."""
        x = obs.to(device=self.device, dtype=torch.float32)
        norm_obs = self.obs_normalizer(x)
        mean, _std = self.actor.get_mean_and_std(norm_obs, training=False)
        return torch.tanh(mean)


def _check_finite_state(state: Mapping[str, Any], label: str) -> None:
    for key, val in state.items():
        if isinstance(val, torch.Tensor) and val.is_floating_point():
            if not bool(torch.isfinite(val).all()):
                raise ValueError(f"Non-finite tensor in {label}.{key}")


def _expected_actor_dims(cfg: Mapping[str, Any]) -> tuple[int, int]:
    spec = from_cfg(cfg)
    fm = cfg.get("flashmimic") if isinstance(cfg.get("flashmimic"), Mapping) else {}
    env_cfg = cfg.get("env") if isinstance(cfg.get("env"), Mapping) else {}
    terrain_enabled = bool(fm.get("terrain_enabled", False))
    blind = bool(fm.get("actor_blind_terrain", env_cfg.get("actor_blind_terrain", False)))
    obs_dim = spec.actor_dim + (121 if (terrain_enabled and not blind) else 0)
    return int(obs_dim), int(spec.dof)


def _build_actor_from_semantics(
    semantics: Mapping[str, Any],
    actor_state: Mapping[str, torch.Tensor],
    *,
    device: torch.device,
) -> nn.Module:
    if "obs_dim" not in semantics or "action_dim" not in semantics:
        raise ValueError(
            f"Checkpoint actor_semantics must explicitly declare 'obs_dim' and 'action_dim': {dict(semantics)}"
        )
    raw_obs_dim = semantics["obs_dim"]
    raw_act_dim = semantics["action_dim"]
    if isinstance(raw_obs_dim, bool) or not isinstance(raw_obs_dim, int) or raw_obs_dim <= 0:
        raise ValueError(f"Invalid actor_semantics.obs_dim: {raw_obs_dim!r}")
    if isinstance(raw_act_dim, bool) or not isinstance(raw_act_dim, int) or raw_act_dim <= 0:
        raise ValueError(f"Invalid actor_semantics.action_dim: {raw_act_dim!r}")

    builder_spec = semantics.get("builder")
    if not isinstance(builder_spec, str) or not builder_spec.strip():
        raise ValueError(f"Checkpoint actor_semantics is missing canonical 'builder': {dict(semantics)}")

    kwargs = dict(semantics.get("kwargs") or {})
    builder = resolve_actor_builder(builder_spec)
    sig = inspect.signature(builder)
    unknown_kwargs = sorted(k for k in kwargs if k not in sig.parameters)
    if unknown_kwargs:
        raise ValueError(
            f"Unsupported kwargs for actor builder {builder_spec!r}: {unknown_kwargs}"
        )
    actor = builder(obs_dim=raw_obs_dim, action_dim=raw_act_dim, device="cpu", **kwargs)
    actor.load_state_dict(dict(actor_state), strict=True)
    actor.to(device=device)
    actor.eval()
    return actor


def _collect_checkpoint_robot_sources(raw: Mapping[str, Any]) -> dict[str, Any]:
    sources: dict[str, Any] = {}
    if raw.get("robot") is not None:
        sources["checkpoint.robot"] = raw["robot"]
    portable = raw.get("portable_run_config")
    if isinstance(portable, Mapping) and portable.get("robot") is not None:
        sources["portable_run_config.robot"] = portable["robot"]
    return sources


def _load_checkpoint_config_file(
    path: Path | str,
    *,
    extra_robot_sources: Mapping[str, Any],
) -> dict[str, Any]:
    resolved_path = Path(path).expanduser()
    if resolved_path.is_file():
        raw_doc = load_yaml_or_json(resolved_path)
        if isinstance(raw_doc.get("config"), Mapping):
            cfg = copy.deepcopy(dict(raw_doc["config"]))
            for k in ("flashmimic", "schedule", "seeds"):
                if k in raw_doc and k not in cfg:
                    cfg[k] = copy.deepcopy(raw_doc[k])
            reconciled = validate_config_structure(
                cfg,
                outer_robot=raw_doc.get("robot"),
                extra_robot_sources=extra_robot_sources,
                require_checkpoint_schema=True,
            )
            cfg.setdefault("flashmimic", {})["robot"] = reconciled
            return cfg
        is_minimal_non_overlay = (
            resolved_path.suffix.lower() == ".json"
            or (
                "env" in raw_doc
                and "flashmimic" not in raw_doc
                and "algo" not in raw_doc
                and "base_config" not in raw_doc
            )
        )
        if is_minimal_non_overlay:
            cfg = copy.deepcopy(dict(raw_doc))
            reconciled = validate_config_structure(
                cfg,
                extra_robot_sources=extra_robot_sources,
                require_checkpoint_schema=True,
            )
            cfg.setdefault("flashmimic", {})["robot"] = reconciled
            return cfg
    cfg = load_config(path)
    reconciled = validate_config_structure(
        cfg, extra_robot_sources=extra_robot_sources, require_checkpoint_schema=True
    )
    cfg.setdefault("flashmimic", {})["robot"] = reconciled
    return cfg


def _assert_action_scales_agree(
    lhs: Mapping[str, Any],
    lhs_robot: str,
    rhs: Mapping[str, Any],
    rhs_robot: str,
    *,
    lhs_label: str,
    rhs_label: str,
) -> None:
    if lhs_robot != rhs_robot:
        raise ValueError(
            f"Conflicting checkpoint configs: {lhs_label} robot={lhs_robot!r} vs "
            f"{rhs_label} robot={rhs_robot!r}"
        )
    s1 = normalize_joint_pos_scale(lhs, lhs_robot)
    s2 = normalize_joint_pos_scale(rhs, rhs_robot)
    if (s1 is None) != (s2 is None):
        raise ValueError(
            f"Conflicting checkpoint configs at env.actions.joint_pos.scale: "
            f"{lhs_label}={'present' if s1 is not None else 'absent'} vs "
            f"{rhs_label}={'present' if s2 is not None else 'absent'}"
        )
    if s1 is not None and s2 is not None:
        joints = robot_spec(lhs_robot).joints
        for jname, v1, v2 in zip(joints, s1, s2, strict=True):
            if not math.isclose(v1, v2, rel_tol=1e-6, abs_tol=1e-7):
                raise ValueError(
                    f"Conflicting checkpoint configs at env.actions.joint_pos.scale[{jname!r}]: "
                    f"{lhs_label}={v1:.8g} vs {rhs_label}={v2:.8g}"
                )


def _assert_embedded_configs_agree(
    primary: Mapping[str, Any],
    primary_robot: str,
    portable: Mapping[str, Any],
    portable_robot: str,
) -> None:
    if primary_robot != portable_robot:
        raise ValueError(
            f"Conflicting embedded checkpoint configs: primary robot={primary_robot!r} vs "
            f"portable_run_config robot={portable_robot!r}"
        )

    def _get_nested(doc: Mapping[str, Any], *keys: str) -> Any:
        cur: Any = doc
        for k in keys:
            if not isinstance(cur, Mapping):
                return None
            cur = cur.get(k)
        return cur

    compared_paths: tuple[tuple[str, ...], ...] = (
        ("training", "task_name"),
        ("env", "scene", "model_file"),
        ("algo", "obs_normalization"),
        ("algo", "algo_params", "actor_config", "builder"),
        ("algo", "algo_params", "actor_config", "kwargs"),
        ("env", "actions", "joint_pos", "actuator_names"),
        ("env", "actions", "joint_pos", "normalized_action_mode"),
        ("env", "actions", "joint_pos", "normalized_action_gain"),
        ("env", "actions", "joint_pos", "normalized_action_gain_max"),
        ("env", "actions", "joint_pos", "reference_velocity_feedforward"),
        ("env", "actions", "joint_pos", "action_clip_value"),
        ("env", "commands", "motion", "params", "future_frame_offsets"),
        ("env", "commands", "motion", "params", "motion_table_storage"),
        ("flashmimic", "motion_table_storage"),
        ("flashmimic", "terrain_enabled"),
        ("flashmimic", "actor_blind_terrain"),
    )
    for path in compared_paths:
        v1 = _get_nested(primary, *path)
        v2 = _get_nested(portable, *path)
        if v1 != v2:
            dotted = ".".join(path)
            raise ValueError(
                f"Conflicting embedded checkpoint configs at {dotted}: "
                f"primary={v1!r} vs portable_run_config={v2!r}"
            )
    _assert_action_scales_agree(
        primary,
        primary_robot,
        portable,
        portable_robot,
        lhs_label="primary",
        rhs_label="portable_run_config",
    )


def _extract_config_from_checkpoint(
    raw: Mapping[str, Any],
    checkpoint_path: Path,
    config_path: Path | str | None,
) -> dict[str, Any]:
    extra_robot_sources = _collect_checkpoint_robot_sources(raw)

    # Always validate every present embedded config copy and cross-copy agreement
    # before selecting an explicit config_path or falling back to sibling files.
    has_primary = "config" in raw
    has_portable = "portable_run_config" in raw

    primary_cfg: dict[str, Any] | None = None
    primary_robot: str | None = None
    if has_primary:
        raw_primary = raw["config"]
        if not isinstance(raw_primary, Mapping) or "env" not in raw_primary:
            raise ValueError(
                f"Checkpoint {checkpoint_path} has malformed embedded 'config' (must be a mapping containing 'env')"
            )
        primary_cfg = copy.deepcopy(dict(raw_primary))
        primary_robot = validate_config_structure(
            primary_cfg, extra_robot_sources=extra_robot_sources, require_checkpoint_schema=True
        )
        primary_cfg.setdefault("flashmimic", {})["robot"] = primary_robot

    portable_cfg: dict[str, Any] | None = None
    portable_robot: str | None = None
    if has_portable:
        raw_portable = raw["portable_run_config"]
        if not isinstance(raw_portable, Mapping):
            raise ValueError(
                f"Checkpoint {checkpoint_path} has malformed embedded 'portable_run_config' (must be a mapping)"
            )
        inner = raw_portable.get("config", raw_portable)
        if not isinstance(inner, Mapping) or "env" not in inner:
            raise ValueError(
                f"Checkpoint {checkpoint_path} has malformed 'portable_run_config.config' (must contain 'env')"
            )
        portable_cfg = copy.deepcopy(dict(inner))
        portable_robot = validate_config_structure(
            portable_cfg,
            outer_robot=raw_portable.get("robot"),
            extra_robot_sources=extra_robot_sources,
            require_checkpoint_schema=True,
        )
        portable_cfg.setdefault("flashmimic", {})["robot"] = portable_robot

    if primary_cfg is not None and portable_cfg is not None:
        assert primary_robot is not None and portable_robot is not None
        _assert_embedded_configs_agree(primary_cfg, primary_robot, portable_cfg, portable_robot)

    if config_path is not None:
        explicit_robot_sources = dict(extra_robot_sources)
        if primary_robot is not None:
            explicit_robot_sources["checkpoint.config.robot"] = primary_robot
        if portable_robot is not None:
            explicit_robot_sources["checkpoint.portable_run_config.config.robot"] = portable_robot
        explicit_cfg = _load_checkpoint_config_file(
            config_path, extra_robot_sources=explicit_robot_sources
        )
        explicit_robot = str(explicit_cfg["flashmimic"]["robot"])
        ref_cfg = primary_cfg if primary_cfg is not None else portable_cfg
        ref_robot = primary_robot if primary_robot is not None else portable_robot
        if ref_cfg is not None and ref_robot is not None:
            _assert_action_scales_agree(
                ref_cfg,
                ref_robot,
                explicit_cfg,
                explicit_robot,
                lhs_label="embedded",
                rhs_label="explicit config_path",
            )
        return explicit_cfg

    if primary_cfg is not None:
        return primary_cfg
    if portable_cfg is not None:
        return portable_cfg

    # Look for sibling run_config.json / config.json / config.yaml beside a full training checkpoint.
    for candidate_name in ("run_config.json", "config.json", "config.yaml"):
        candidate = checkpoint_path.parent / candidate_name
        if candidate.is_file():
            return _load_checkpoint_config_file(candidate, extra_robot_sources=extra_robot_sources)

    raise ValueError(
        f"Checkpoint {checkpoint_path} has no embedded or sibling config; pass config_path explicitly."
    )


def _build_obs_normalizer(
    raw: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    obs_dim: int,
    device: torch.device,
) -> tuple[nn.Module, bool, int | None]:
    use_obs_norm = bool(cfg.get("algo", {}).get("obs_normalization", True))
    if not use_obs_norm:
        return nn.Identity(), False, 0
    norm_sd = raw.get("obs_normalizer")
    if not isinstance(norm_sd, Mapping) or "_mean" not in norm_sd:
        raise ValueError(
            "obs_normalization is enabled in config, but checkpoint is missing obs_normalizer statistics ('_mean')"
        )

    _check_finite_state(norm_sd, "obs_normalizer")
    mean = norm_sd["_mean"]
    if (
        not isinstance(mean, torch.Tensor)
        or not mean.is_floating_point()
        or tuple(mean.shape) not in ((int(obs_dim),), (1, int(obs_dim)))
    ):
        raise ValueError(
            f"obs_normalizer._mean must have shape ({obs_dim},) or (1, {obs_dim}), "
            f"got {tuple(mean.shape) if isinstance(mean, torch.Tensor) else type(mean).__name__}"
        )
    std = norm_sd.get("_std")
    if std is None:
        var = norm_sd.get("_var")
        if var is None:
            raise ValueError("obs_normalizer state is missing both '_std' and '_var'")
        if (
            not isinstance(var, torch.Tensor)
            or not var.is_floating_point()
            or tuple(var.shape) not in ((int(obs_dim),), (1, int(obs_dim)))
        ):
            raise ValueError(
                f"obs_normalizer._var must have shape ({obs_dim},) or (1, {obs_dim}), "
                f"got {tuple(var.shape) if isinstance(var, torch.Tensor) else type(var).__name__}"
            )
        std = torch.sqrt(var.clamp_min(0.0))
    if (
        not isinstance(std, torch.Tensor)
        or not std.is_floating_point()
        or tuple(std.shape) not in ((int(obs_dim),), (1, int(obs_dim)))
    ):
        raise ValueError(
            f"obs_normalizer._std must have shape ({obs_dim},) or (1, {obs_dim}), "
            f"got {tuple(std.shape) if isinstance(std, torch.Tensor) else type(std).__name__}"
        )
    if bool((std < 0.0).any()):
        raise ValueError("obs_normalizer._std contains negative values")
    eps = float(cfg.get("algo", {}).get("obs_norm_eps", 1e-2))
    obs_norm = FrozenObsNormalizer(mean=mean, std=std, eps=eps).to(device=device)
    obs_norm.eval()
    count_val = norm_sd.get("count")
    obs_count = int(count_val.item()) if isinstance(count_val, torch.Tensor) else None
    return obs_norm, True, obs_count


def _validate_semantics_against_config(
    semantics: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> None:
    validate_canonical_identifiers(cfg)
    sem_builder_raw = semantics.get("builder")
    if not isinstance(sem_builder_raw, str) or not sem_builder_raw.strip():
        raise ValueError(f"Checkpoint actor_semantics is missing canonical 'builder': {dict(semantics)}")
    builder = resolve_actor_builder(sem_builder_raw)
    sig = inspect.signature(builder)

    exp_obs_dim, exp_act_dim = _expected_actor_dims(cfg)
    if "obs_dim" in semantics:
        raw_obs = semantics["obs_dim"]
        if isinstance(raw_obs, bool) or not isinstance(raw_obs, int) or int(raw_obs) != exp_obs_dim:
            raise ValueError(
                f"Checkpoint actor_semantics.obs_dim={raw_obs!r} does not match "
                f"config robot {from_cfg(cfg).name!r} expected obs_dim={exp_obs_dim}"
            )
    if "action_dim" in semantics:
        raw_act = semantics["action_dim"]
        if isinstance(raw_act, bool) or not isinstance(raw_act, int) or int(raw_act) != exp_act_dim:
            raise ValueError(
                f"Checkpoint actor_semantics.action_dim={raw_act!r} does not match "
                f"config robot {from_cfg(cfg).name!r} expected action_dim={exp_act_dim}"
            )

    def _effective_structural_kwargs(kw: Mapping[str, Any] | None) -> dict[str, Any]:
        eff: dict[str, Any] = {}
        mapping = kw if isinstance(kw, Mapping) else {}
        for key in _STRUCTURAL_ACTOR_KEYS:
            if key in mapping and mapping[key] is not None:
                eff[key] = mapping[key]
            elif key in sig.parameters and sig.parameters[key].default is not inspect.Parameter.empty:
                eff[key] = sig.parameters[key].default
        return eff

    actor_cfg = cfg.get("algo", {}).get("algo_params", {}).get("actor_config")
    if isinstance(actor_cfg, Mapping):
        cfg_builder = actor_cfg.get("builder")
        if cfg_builder is not None:
            resolve_actor_builder(str(cfg_builder))
            if str(cfg_builder).strip() != str(sem_builder_raw).strip():
                raise ValueError(
                    f"Checkpoint actor builder ({sem_builder_raw!r}) disagrees with "
                    f"config actor_config.builder ({cfg_builder!r})"
                )
        cfg_kw = actor_cfg.get("kwargs")
        sem_kw = semantics.get("kwargs")
        if isinstance(cfg_kw, Mapping):
            eff_cfg = _effective_structural_kwargs(cfg_kw)
            eff_sem = _effective_structural_kwargs(sem_kw if isinstance(sem_kw, Mapping) else {})
            for key in _STRUCTURAL_ACTOR_KEYS:
                if key in eff_cfg and key in eff_sem and eff_cfg[key] != eff_sem[key]:
                    raise ValueError(
                        f"Checkpoint effective actor_semantics.kwargs.{key}={eff_sem[key]!r} disagrees with "
                        f"config effective actor_config.kwargs.{key}={eff_cfg[key]!r}"
                    )


def _infer_actor_semantics(
    raw: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    semantics = raw.get("actor_semantics")
    if isinstance(semantics, Mapping) and semantics.get("builder"):
        out = dict(semantics)
        builder_str = str(out["builder"]).strip()
        resolve_actor_builder(builder_str)
        out["builder"] = builder_str
        _validate_semantics_against_config(out, cfg)
        return out

    actor_cfg = cfg.get("algo", {}).get("algo_params", {}).get("actor_config")
    if isinstance(actor_cfg, Mapping) and actor_cfg.get("builder"):
        builder_str = str(actor_cfg["builder"]).strip()
        resolve_actor_builder(builder_str)
        obs_dim, action_dim = _expected_actor_dims(cfg)
        return {
            "schema_version": 1,
            "kind": "custom",
            "builder": builder_str,
            "kwargs": dict(actor_cfg.get("kwargs") or {}),
            "obs_dim": obs_dim,
            "action_dim": action_dim,
            "action_transform": "tanh",
        }
    raise ValueError("Unable to determine actor_semantics from checkpoint or config")


def load_actor_checkpoint(
    checkpoint_path: Path | str,
    *,
    config_path: Path | str | None = None,
    device: str | torch.device = "cpu",
    ema_half_life: float | None = None,
) -> RestoredActor:
    """Load a FlashMimic actor pack or full FlashSAC learner checkpoint for evaluation/export."""
    ckpt_path = Path(checkpoint_path).expanduser().resolve(strict=True)
    dev = torch.device(device)
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(raw, Mapping) or "actor" not in raw:
        raise ValueError(f"Unsupported checkpoint format at {ckpt_path}")

    cfg = _extract_config_from_checkpoint(raw, ckpt_path, config_path)
    semantics = _infer_actor_semantics(raw, cfg)

    is_full_learner = "critic" in raw or "actor_ema" in raw
    if ema_half_life is not None:
        if "actor_ema" not in raw:
            raise ValueError(
                f"Requested ema_half_life={ema_half_life}, but {ckpt_path.name} has no 'actor_ema'"
            )
        actor_state = actor_state_for_ema(dict(raw), half_life=ema_half_life)
    else:
        actor_state = raw["actor"]

    _check_finite_state(actor_state, "actor")
    actor = _build_actor_from_semantics(semantics, actor_state, device=dev)
    obs_norm, use_obs_norm, obs_count = _build_obs_normalizer(
        raw, cfg, obs_dim=int(semantics["obs_dim"]), device=dev
    )

    if ema_half_life is not None:
        resolved_method = f"ema_{ema_half_life:g}"
    elif raw.get("method") is not None:
        resolved_method = raw["method"]
    else:
        resolved_method = "raw"

    metadata = {
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "source_kind": "full_learner_checkpoint" if is_full_learner else "portable_actor_pack",
        "schema": raw.get("schema"),
        "run_id": raw.get("run_id"),
        "variant": raw.get("variant"),
        "seed": raw.get("seed"),
        "window": raw.get("window"),
        "method": resolved_method,
        "update_count": raw.get("update_count"),
        "actor_semantics": semantics,
        "obs_normalizer_enabled": use_obs_norm,
        "obs_normalizer_count": obs_count,
    }
    return RestoredActor(
        actor=actor,
        obs_normalizer=obs_norm,
        config=cfg,
        metadata=metadata,
        device=dev,
    )


__all__ = [
    "ACTOR_PACK_SCHEMA",
    "FrozenObsNormalizer",
    "RestoredActor",
    "load_actor_checkpoint",
]
