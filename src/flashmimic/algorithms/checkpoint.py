"""Checkpoint and portable actor-pack I/O with full backward compatibility.

Supports loading:
  1. Compact portable actor packs (``flashmimic.actor-pack.v1`` as well as legacy
     actor packs containing ``actor``, ``obs_normalizer``, ``actor_semantics``).
  2. Full FlashSAC learner checkpoints (``model_*.pt`` with raw actor and optional
     ``actor_ema`` snapshots).

All legacy builder strings and config targets are normalized transparently to
``flashmimic.*`` with zero numerical drift (<1e-6 parity).
"""

from __future__ import annotations

import copy
import inspect
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from flashmimic.algorithms.actor_ema import actor_state_for_ema
from flashmimic.algorithms.actors import resolve_actor_builder
from flashmimic.config import load_config, normalize_config_targets, normalize_target_string
from flashmimic.utils import sha256_file

ACTOR_PACK_SCHEMA = "flashmimic.actor-pack.v1"
DEFAULT_OBS_DIM = 1749
DEFAULT_ACTION_DIM = 29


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


def _build_actor_from_semantics(
    semantics: Mapping[str, Any],
    actor_state: Mapping[str, torch.Tensor],
    *,
    device: torch.device,
) -> nn.Module:
    obs_dim = int(semantics.get("obs_dim", DEFAULT_OBS_DIM))
    action_dim = int(semantics.get("action_dim", DEFAULT_ACTION_DIM))
    builder_spec = semantics.get("builder")
    kwargs = dict(semantics.get("kwargs") or {})

    if not builder_spec:
        raise ValueError(f"Checkpoint actor_semantics is missing 'builder': {dict(semantics)}")

    builder = resolve_actor_builder(str(builder_spec))
    sig = inspect.signature(builder)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    actor = builder(obs_dim=obs_dim, action_dim=action_dim, device="cpu", **filtered)
    actor.load_state_dict(dict(actor_state), strict=True)
    actor.to(device=device)
    actor.eval()
    return actor


def _extract_config_from_checkpoint(
    raw: Mapping[str, Any],
    checkpoint_path: Path,
    config_path: Path | str | None,
) -> dict[str, Any]:
    if config_path is not None:
        return load_config(config_path)

    if isinstance(raw.get("config"), Mapping) and "env" in raw["config"]:
        return normalize_config_targets(copy.deepcopy(dict(raw["config"])))

    portable = raw.get("portable_run_config")
    if isinstance(portable, Mapping):
        inner = portable.get("config", portable)
        if isinstance(inner, Mapping) and "env" in inner:
            return normalize_config_targets(copy.deepcopy(dict(inner)))

    # Look for sibling run_config.json / config.json beside a full training checkpoint.
    for candidate_name in ("run_config.json", "config.json", "config.yaml"):
        candidate = checkpoint_path.parent / candidate_name
        if candidate.is_file():
            return load_config(candidate)

    # Fall back to canonical default W120 config (same MDP / action decoder contract).
    return load_config(None)


def _build_obs_normalizer(
    raw: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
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
    std = norm_sd.get("_std")
    if std is None:
        var = norm_sd.get("_var")
        if var is None:
            raise ValueError("obs_normalizer state is missing both '_std' and '_var'")
        std = torch.sqrt(var.clamp_min(0.0))
    eps = float(cfg.get("algo", {}).get("obs_norm_eps", 1e-2))
    obs_norm = FrozenObsNormalizer(mean=norm_sd["_mean"], std=std, eps=eps).to(device=device)
    obs_norm.eval()
    count_val = norm_sd.get("count")
    obs_count = int(count_val.item()) if isinstance(count_val, torch.Tensor) else None
    return obs_norm, True, obs_count


def _infer_actor_semantics(
    raw: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    semantics = raw.get("actor_semantics")
    if isinstance(semantics, Mapping) and semantics.get("builder"):
        out = dict(semantics)
        out["builder"] = normalize_target_string(str(out["builder"]))
        return out

    actor_cfg = cfg.get("algo", {}).get("algo_params", {}).get("actor_config")
    if isinstance(actor_cfg, Mapping) and actor_cfg.get("builder"):
        return {
            "schema_version": 1,
            "kind": "custom",
            "builder": normalize_target_string(str(actor_cfg["builder"])),
            "kwargs": dict(actor_cfg.get("kwargs") or {}),
            "obs_dim": DEFAULT_OBS_DIM,
            "action_dim": DEFAULT_ACTION_DIM,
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
    obs_norm, use_obs_norm, obs_count = _build_obs_normalizer(raw, cfg, device=dev)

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
        "variant": raw.get("variant"),
        "seed": raw.get("seed"),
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


def _sanitize_config_for_pack(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Strip machine-local paths before embedding config inside a portable release actor pack."""
    clean = normalize_config_targets(copy.deepcopy(dict(cfg)))
    algo = clean.get("algo")
    if isinstance(algo, dict):
        algo["load_run"] = None
    training = clean.get("training")
    if isinstance(training, dict):
        training["log_dir"] = None
        training["log_root"] = None
        training["trace_output_dir"] = None
        nan_guard = training.get("nan_guard")
        if isinstance(nan_guard, dict):
            nan_guard["output_dir"] = None
    motion_params = (
        clean.get("env", {}).get("commands", {}).get("motion", {}).get("params")
    )
    if isinstance(motion_params, dict):
        motion_params["motion_file"] = None
        motion_params["global_mmap_sidecar"] = None
        motion_params["global_mmap_trusted_receipt"] = None
    return clean


def export_actor_pack(
    checkpoint_path: Path | str,
    output_path: Path | str,
    *,
    config_path: Path | str | None = None,
    ema_half_life: float | None = None,
    variant: str | None = None,
    method: str | None = None,
) -> dict[str, Any]:
    """Convert any learner checkpoint or legacy pack into a clean sanitized FlashMimic actor pack."""
    ckpt_path = Path(checkpoint_path).expanduser().resolve(strict=True)
    out_path = Path(output_path).expanduser().resolve()
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(raw, Mapping) or "actor" not in raw:
        raise ValueError(f"Unsupported checkpoint format at {ckpt_path}")

    cfg = _extract_config_from_checkpoint(raw, ckpt_path, config_path)
    semantics = _infer_actor_semantics(raw, cfg)
    actor_state = (
        actor_state_for_ema(dict(raw), half_life=ema_half_life)
        if ema_half_life is not None
        else raw["actor"]
    )
    _check_finite_state(actor_state, "actor")

    use_obs_norm = bool(cfg.get("algo", {}).get("obs_normalization", True))
    obs_norm_sd: dict[str, torch.Tensor] | None = None
    raw_norm = raw.get("obs_normalizer")
    if isinstance(raw_norm, Mapping):
        obs_norm_sd = {
            k: v.detach().cpu().clone()
            for k, v in raw_norm.items()
            if isinstance(v, torch.Tensor)
        }
        _check_finite_state(obs_norm_sd, "obs_normalizer")
    if use_obs_norm:
        if (
            obs_norm_sd is None
            or "_mean" not in obs_norm_sd
            or ("_std" not in obs_norm_sd and "_var" not in obs_norm_sd)
        ):
            raise ValueError(
                "obs_normalization is enabled in config, but checkpoint is missing obs_normalizer statistics ('_mean' and '_std'/'_var')"
            )

    if method is not None:
        resolved_method = method
    elif ema_half_life is not None:
        resolved_method = f"ema_{ema_half_life:g}"
    elif raw.get("method") is not None:
        resolved_method = raw["method"]
    else:
        resolved_method = "raw"

    payload: dict[str, Any] = {
        "schema": ACTOR_PACK_SCHEMA,
        "variant": variant or raw.get("variant"),
        "seed": raw.get("seed"),
        "method": resolved_method,
        "update_count": raw.get("update_count"),
        "actor_semantics": semantics,
        "actor": {k: v.detach().cpu().clone() for k, v in actor_state.items()},
        "obs_normalizer": obs_norm_sd,
        "config": _sanitize_config_for_pack(cfg),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    return {
        "output_path": str(out_path),
        "sha256": sha256_file(out_path),
        "size_bytes": out_path.stat().st_size,
        "schema": ACTOR_PACK_SCHEMA,
        "variant": payload["variant"],
        "method": payload["method"],
        "update_count": payload["update_count"],
    }


__all__ = [
    "ACTOR_PACK_SCHEMA",
    "FrozenObsNormalizer",
    "RestoredActor",
    "export_actor_pack",
    "load_actor_checkpoint",
]
