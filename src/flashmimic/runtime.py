"""Centralized runtime flags and zero-MPS single-GPU launcher initialization.

All proven lossless single-GPU throughput optimizations default to ON for training so
users never need to manually export environment variables. Individual toggles remain
overridable via YAML ``runtime:`` sections, CLI opt-out flags, or ``FLASHMIMIC_*``
environment variables for debugging and ablations.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})

# Canonical runtime toggle key -> (env_var_name, train_default)
RUNTIME_FLAG_SPECS: dict[str, tuple[str, bool]] = {
    "obs_graph": ("FLASHMIMIC_OBS_GRAPH", True),
    "step_graph": ("FLASHMIMIC_STEP_GRAPH", True),
    "skip_unused_tokenizer": ("FLASHMIMIC_SKIP_UNUSED_TOKENIZER", True),
    "loop_trim": ("FLASHMIMIC_LOOP_TRIM", True),
    "skip_fixed_reward_stats": ("FLASHMIMIC_SKIP_FIXED_REWARD_STATS", True),
    "fast_param_ops": ("FLASHMIMIC_FAST_PARAM_OPS", True),
    "single_process_1g": ("FLASHMIMIC_SINGLE_PROCESS_1G", True),
    "single_process_1g_overlap": ("FLASHMIMIC_SINGLE_PROCESS_1G_OVERLAP", True),
    "single_process_1g_infer_amp": ("FLASHMIMIC_SINGLE_PROCESS_1G_INFER_AMP", True),
    "fuse_replay_mirror": ("FLASHMIMIC_FUSE_REPLAY_MIRROR", True),
    "mjwarp_overflow_audit": ("FLASHMIMIC_MJWARP_OVERFLOW_AUDIT", True),
    "fast_learner": ("FLASHMIMIC_FAST_LEARNER", True),
    # Fine-grained FastLearner sub-flags (inherit from fast_learner when unset):
    "freeze_critic_in_actor": ("FLASHMIMIC_FREEZE_CRITIC_IN_ACTOR", True),
    "critic_half_predictor": ("FLASHMIMIC_CRITIC_HALF_PREDICTOR", True),
    "fused_vector_c51": ("FLASHMIMIC_FUSED_VECTOR_C51", True),
    "fused_learner_steps": ("FLASHMIMIC_FUSED_LEARNER_STEPS", True),
}

_EVAL_DISABLED_ENVS: tuple[str, ...] = (
    "FLASHMIMIC_OBS_GRAPH",
    "FLASHMIMIC_STEP_GRAPH",
)

_CUDA_MPS_ENV_VARS: tuple[str, ...] = (
    "CUDA_MPS_PIPE_DIRECTORY",
    "CUDA_MPS_LOG_DIRECTORY",
)


def parse_bool(value: Any, *, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if not text:
        return default
    if text in _TRUTHY:
        return True
    if text in _FALSY:
        return False
    return default


def env_flag(name: str, default: bool = False) -> bool:
    """Read a boolean ``FLASHMIMIC_*`` environment flag with explicit default."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return parse_bool(raw, default=default)


def ensure_cuda_home_for_torch(*, warn: bool = False) -> str | None:
    """Point ``CUDA_HOME`` at pip-installed ``nvidia/cu13`` when PyTorch uses CUDA 13.x.

    Under ``torch==2.14.1+cu130``, Triton/Inductor/NVRTC may fail to locate CUDA 13
    headers/libraries when the host only has a CUDA 12 toolkit (or no system toolkit).
    Respects an already matching ``CUDA_HOME`` or ``FLASHMIMIC_PRESERVE_CUDA_HOME=1``.
    """
    if env_flag("FLASHMIMIC_PRESERVE_CUDA_HOME", default=False):
        return os.environ.get("CUDA_HOME")
    try:
        import torch
    except ImportError:
        return os.environ.get("CUDA_HOME")
    cuda_ver = getattr(torch.version, "cuda", None)
    if not cuda_ver or not str(cuda_ver).startswith("13."):
        return os.environ.get("CUDA_HOME")

    spec = importlib.util.find_spec("nvidia.cu13")
    if spec is None or not spec.submodule_search_locations:
        return os.environ.get("CUDA_HOME")
    cu13_dir = Path(next(iter(spec.submodule_search_locations))).resolve()
    if not ((cu13_dir / "include").is_dir() and (cu13_dir / "lib").is_dir()):
        return os.environ.get("CUDA_HOME")

    existing = os.environ.get("CUDA_HOME", "").strip()
    if existing:
        existing_path = Path(existing)
        resolved_str = str(existing_path.resolve()) if existing_path.exists() else existing
        # Keep existing CUDA_HOME if it already points to a CUDA 13 installation.
        if "cuda-13" in resolved_str or "cu13" in resolved_str:
            return existing
        version_json = existing_path / "version.json"
        if version_json.is_file():
            try:
                if '"13.' in version_json.read_text(encoding="utf-8", errors="ignore"):
                    return existing
            except OSError:
                pass
    os.environ["CUDA_HOME"] = str(cu13_dir)
    if warn:
        print(
            f"[flashmimic.runtime] Set CUDA_HOME={cu13_dir} for PyTorch CUDA {cuda_ver}.",
            file=sys.stderr,
            flush=True,
        )
    return str(cu13_dir)


def sanitize_cuda_mps_env(*, warn: bool = True) -> list[str]:
    """Remove ``CUDA_MPS_*`` variables that conflict with zero-MPS 1-GPU dual-stream mode."""
    removed: list[str] = []
    for key in _CUDA_MPS_ENV_VARS:
        if key in os.environ:
            os.environ.pop(key, None)
            removed.append(key)
    if removed and warn:
        print(
            f"[flashmimic.runtime] Unset {', '.join(removed)} for zero-MPS single-process 1-GPU execution.",
            file=sys.stderr,
            flush=True,
        )
    return removed


def _normalize_runtime_key(key: str) -> str:
    k = key.strip()
    upper = k.upper()
    if upper.startswith("FLASHMIMIC_"):
        return upper[len("FLASHMIMIC_") :].lower()
    return k.lower()


def apply_runtime_config(
    runtime_cfg: Mapping[str, Any] | None = None,
    *,
    overrides: Mapping[str, Any] | None = None,
    mode: str = "train",
    warn_mps: bool = True,
) -> dict[str, str]:
    """Configure runtime optimization environment flags from YAML/CLI and sanitize MPS.

    Precedence (highest to lowest):
      1. Explicit CLI ``overrides``
      2. Explicit YAML ``runtime_cfg``
      3. Pre-existing ``FLASHMIMIC_*`` environment variables
      4. Mode defaults (all proven lossless optimizations ON in ``train`` mode)
    """
    if mode not in ("train", "eval"):
        raise ValueError(f"Unsupported runtime mode {mode!r}; expected 'train' or 'eval'")

    applied: dict[str, str] = {}

    # 1. Seed defaults only where user did not already set the env var.
    if mode == "train":
        for key, (env_name, default_val) in RUNTIME_FLAG_SPECS.items():
            # Fine-grained FastLearner sub-flags inherit from umbrella if unset.
            if key in (
                "freeze_critic_in_actor",
                "critic_half_predictor",
                "fused_vector_c51",
                "fused_learner_steps",
            ):
                continue
            if env_name not in os.environ:
                os.environ[env_name] = "1" if default_val else "0"
    else:
        for env_name in _EVAL_DISABLED_ENVS:
            os.environ.setdefault(env_name, "0")

    # 2. Apply YAML runtime section, then CLI overrides.
    for source in (runtime_cfg or {}, overrides or {}):
        for raw_key, raw_val in source.items():
            if raw_val is None:
                continue
            norm_key = _normalize_runtime_key(str(raw_key))
            if norm_key in RUNTIME_FLAG_SPECS:
                env_name, default_val = RUNTIME_FLAG_SPECS[norm_key]
                flag = parse_bool(raw_val, default=default_val)
                os.environ[env_name] = "1" if flag else "0"
                # If umbrella fast_learner is explicitly set to False, clear/set sub-flags too
                # unless explicitly set in the same mapping.
                if norm_key == "fast_learner" and not flag:
                    for sub_key in (
                        "freeze_critic_in_actor",
                        "critic_half_predictor",
                        "fused_vector_c51",
                        "fused_learner_steps",
                    ):
                        sub_env = RUNTIME_FLAG_SPECS[sub_key][0]
                        if sub_key not in source and sub_env not in source:
                            os.environ[sub_env] = "0"
            elif str(raw_key).upper().startswith("FLASHMIMIC_"):
                os.environ[str(raw_key).upper()] = str(raw_val)

    # 3. Ensure CUDA_HOME matches PyTorch CUDA 13 wheel headers when host lacks CUDA 13.
    ensure_cuda_home_for_torch(warn=False)

    # 4. Ensure zero-MPS safety when single-process 1-GPU mode is active.
    if mode == "train" and env_flag("FLASHMIMIC_SINGLE_PROCESS_1G", default=True):
        sanitize_cuda_mps_env(warn=warn_mps)

    for _key, (env_name, default_val) in RUNTIME_FLAG_SPECS.items():
        if env_name in os.environ:
            applied[env_name] = os.environ[env_name]
        else:
            applied[env_name] = "1" if env_flag(env_name, default=default_val) else "0"
    return applied


def current_runtime_summary() -> dict[str, bool]:
    """Return effective boolean state of all lossless runtime optimization flags."""
    umbrella = env_flag("FLASHMIMIC_FAST_LEARNER", default=True)
    summary: dict[str, bool] = {}
    for key, (env_name, default_val) in RUNTIME_FLAG_SPECS.items():
        if key in (
            "freeze_critic_in_actor",
            "critic_half_predictor",
            "fused_vector_c51",
            "fused_learner_steps",
        ):
            summary[key] = env_flag(env_name, default=umbrella)
        else:
            summary[key] = env_flag(env_name, default=default_val)
    return summary
