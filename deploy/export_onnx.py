#!/usr/bin/env python3
"""Export a flashmimic FlashSAC actor (+ frozen Welford obs normalizer) to unitree_rl_lab ONNX.

Supports:
  1. Compact portable actor packs (``flashmimic.actor-pack.v1`` and legacy actor packs).
  2. Full FlashSAC learner checkpoints loaded via ``flashmimic.algorithms.checkpoint``.
  3. SimBaV2 hyperspherical ResRMS, standard ResRMS, and SuperMimicStyleActor variants.

Exports:
  - ``exported/policy.onnx``: static ``obs: float32[1, 1749] -> actions: float32[1, 29]``
    (required by ``unitree_rl_lab`` ``isaaclab::OrtRunner`` which multiplies shape dimensions).
  - ``exported/policy_with_decoder.onnx`` (optional, default on): embeds the exact
    ``reference_residual + soft-knee + VFF + ±20 clip + scale + default_offset`` decoder.
  - ``params/deploy.yaml`` (drop-in ``unitree_rl_lab`` G1 29-DoF schema + FlashMimic decoder params).
  - ``params/deploy_meta.yaml`` (full audit metadata, joint table, formulas, SHA-256).
  - ``export_report.json`` (Gate 1 PyTorch <-> ONNX numerical verification receipt).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from flashmimic_contract import (  # noqa: E402
    ACTOR_OBS_DIM,
    ACTOR_OBS_LAYOUT,
    ActionDecoderConfig,
    G1_HW_TORQUE_LIMIT_SDK,
    JOINT_TO_POLICY_ARR,
    SLICE_JOINT_POS_NEWEST,
    SLICE_REFERENCE_JOINT_POS,
    SLICE_VFF_DQ_SCALED,
    SONIC_ACTION_DIM,
    SONIC_ACTION_SCALE_POLICY,
    SONIC_ACTION_SCALE_SDK,
    SONIC_DEFAULT_JOINT_POS_POLICY,
    SONIC_DEFAULT_JOINT_POS_SDK,
    SONIC_JOINT_IDS_MAP,
    SONIC_JOINT_LIMIT_HIGH_SDK,
    SONIC_JOINT_LIMIT_LOW_SDK,
    SONIC_JOINT_ORDER,
    SONIC_JOINT_TO_POLICY,
    SONIC_KD_SDK,
    SONIC_KP_SDK,
    SONIC_POLICY_JOINT_ORDER,
    SONIC_TORQUE_LIMIT_SDK,
    extract_future_frame_offsets,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_builder(builder_spec: str):
    from flashmimic.algorithms.actors import resolve_actor_builder

    return resolve_actor_builder(builder_spec)


def _build_actor_from_semantics(
    semantics: Mapping[str, Any],
    actor_state: Mapping[str, torch.Tensor],
) -> nn.Module:
    if "obs_dim" not in semantics or "action_dim" not in semantics:
        raise ValueError(
            f"actor_semantics must explicitly declare 'obs_dim' and 'action_dim': {dict(semantics)}"
        )
    obs_dim = semantics["obs_dim"]
    action_dim = semantics["action_dim"]
    if isinstance(obs_dim, bool) or not isinstance(obs_dim, int) or obs_dim <= 0:
        raise ValueError(f"Invalid actor_semantics.obs_dim: {obs_dim!r}")
    if isinstance(action_dim, bool) or not isinstance(action_dim, int) or action_dim <= 0:
        raise ValueError(f"Invalid actor_semantics.action_dim: {action_dim!r}")

    builder_spec = semantics.get("builder")
    if not isinstance(builder_spec, str) or not builder_spec.strip():
        raise ValueError(f"actor_semantics is missing canonical 'builder': {dict(semantics)}")

    kwargs = dict(semantics.get("kwargs") or {})
    builder = _resolve_builder(builder_spec)
    sig = inspect.signature(builder)
    unknown_kwargs = sorted(k for k in kwargs if k not in sig.parameters)
    if unknown_kwargs:
        raise ValueError(f"Unsupported kwargs for actor builder {builder_spec!r}: {unknown_kwargs}")

    actor = builder(obs_dim=obs_dim, action_dim=action_dim, device="cpu", **kwargs)
    actor.load_state_dict(actor_state, strict=True)
    return actor.eval()


class FrozenEmpiricalNorm(nn.Module):
    """Frozen eval-mode Welford normalizer: ``(x - mean) / (std + eps)``."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor, eps: float = 1e-2) -> None:
        super().__init__()
        self.register_buffer("_mean", mean.detach().to(dtype=torch.float32, device="cpu").reshape(1, -1).clone())
        self.register_buffer("_std", std.detach().to(dtype=torch.float32, device="cpu").reshape(1, -1).clone())
        self.register_buffer("_inv_denom", (1.0 / (self._std + float(eps))).to(dtype=torch.float32))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self._mean) / (self._std + self.eps)


class DeterministicPolicyExportModule(nn.Module):
    """Self-contained ONNX module: raw 1749D obs -> frozen Welford norm -> tanh(mu_theta) in [-1, 1]."""

    def __init__(self, actor: nn.Module, obs_norm: nn.Module) -> None:
        super().__init__()
        self.obs_norm = obs_norm
        self.actor = actor

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        norm_obs = self.obs_norm(obs)
        mean, _std = self.actor.get_mean_and_std(norm_obs, training=False)
        return torch.tanh(mean)


def _fold_post_norm_for_export(actor: nn.Module) -> tuple[nn.Module, bool]:
    """Algebraically fold `post_norm.weight` into `predictor.mean_w.w.weight` in FP64 -> FP32.

    Eliminates an extra 1024-wide elementwise scale right before the final GEMM on deterministic
    ONNX export without altering the source checkpoint or PyTorch reference semantics.
    """
    post_norm = getattr(actor, "post_norm", None)
    predictor = getattr(actor, "predictor", None)
    mean_w = getattr(predictor, "mean_w", None) if predictor is not None else None
    linear = getattr(mean_w, "w", None) if mean_w is not None else None
    if (
        post_norm is None
        or not hasattr(post_norm, "weight")
        or not isinstance(linear, nn.Linear)
        or post_norm.weight.ndim != 1
        or linear.weight.ndim != 2
        or int(linear.weight.shape[1]) != int(post_norm.weight.shape[0])
    ):
        return actor, False
    folded = copy.deepcopy(actor).eval()
    with torch.no_grad():
        pw = folded.post_norm.weight.detach().to(torch.float64)
        mw = folded.predictor.mean_w.w.weight.detach().to(torch.float64)
        folded.predictor.mean_w.w.weight.copy_(
            (mw * pw.unsqueeze(0)).to(folded.predictor.mean_w.w.weight.dtype)
        )
        folded.post_norm.weight.fill_(1.0)
    return folded, True


class DeterministicPolicyWithDecoderExportModule(nn.Module):
    """Optional ONNX module embedding reference_residual + soft-knee + VFF + clip(±20) + SDK target."""

    def __init__(
        self,
        actor: nn.Module,
        obs_norm: nn.Module,
        decoder_cfg: ActionDecoderConfig,
    ) -> None:
        super().__init__()
        self.policy = DeterministicPolicyExportModule(actor, obs_norm)
        self.decoder_cfg = decoder_cfg
        self.register_buffer(
            "default_pol", torch.tensor(SONIC_DEFAULT_JOINT_POS_POLICY, dtype=torch.float32).unsqueeze(0)
        )
        self.register_buffer(
            "scale_pol", torch.tensor(SONIC_ACTION_SCALE_POLICY, dtype=torch.float32).unsqueeze(0)
        )
        self.register_buffer(
            "joint_to_policy", torch.tensor(JOINT_TO_POLICY_ARR, dtype=torch.long)
        )

    def forward(
        self, obs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        actions = self.policy(obs)
        cfg = self.decoder_cfg
        if cfg.normalized_action_mode == "direct":
            u_phys = actions * float(cfg.normalized_action_gain)
        else:
            q_ref = obs[:, SLICE_REFERENCE_JOINT_POS.start : SLICE_REFERENCE_JOINT_POS.stop]
            base = (q_ref - self.default_pol) / self.scale_pol
            if cfg.reference_velocity_feedforward > 0.0:
                dq_ref_next = obs[:, SLICE_VFF_DQ_SCALED.start : SLICE_VFF_DQ_SCALED.stop] * 10.0
                base_with_vff = base + (float(cfg.reference_velocity_feedforward) * dq_ref_next / self.scale_pol)
            else:
                base_with_vff = base
            g0 = float(cfg.normalized_action_gain)
            if cfg.normalized_action_atanh_bound is None:
                u_phys = base_with_vff + g0 * actions
            else:
                bound = float(cfg.normalized_action_atanh_bound)
                eps = 1e-6
                a_safe = torch.clamp(actions, -1.0 + eps, 1.0 - eps)
                residual = g0 * 0.5 * torch.log((1.0 + a_safe) / (1.0 - a_safe))
                u_phys = base_with_vff + torch.clamp(residual, -bound, bound)
            if cfg.normalized_action_gain_max is not None:
                g1 = float(cfg.normalized_action_gain_max)
                outer = (g1 - g0) * actions * (actions * actions)
                if cfg.normalized_action_gain_max_gate == "tracking_error":
                    q_rel = obs[:, SLICE_JOINT_POS_NEWEST.start : SLICE_JOINT_POS_NEWEST.stop]
                    err = torch.abs(q_rel / self.scale_pol - base)
                    outer = outer * torch.clamp(err / g0, 0.0, 1.0)
                u_phys = u_phys + outer

        clip_val = float(cfg.action_clip_value)
        u_clipped = torch.clamp(u_phys, -clip_val, clip_val)
        q_target_pol = self.default_pol + self.scale_pol * u_clipped
        q_target_sdk = torch.index_select(q_target_pol, 1, self.joint_to_policy)
        return actions, u_clipped, q_target_pol, q_target_sdk


def load_actor_and_config(
    checkpoint_path: Path,
    run_config_path: Path | None,
    *,
    ema_half_life: float | None = None,
) -> tuple[nn.Module, nn.Module, dict[str, Any], dict[str, Any]]:
    """Load either a portable actor-pack OR a full FlashSAC learner checkpoint."""
    raw = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(raw, dict):
        raise ValueError(f"Unsupported checkpoint payload type: {type(raw).__name__}")

    # Branch 1: Compact portable actor pack (contains 'actor', 'obs_normalizer', 'actor_semantics', no full critic)
    if "actor" in raw and "actor_semantics" in raw and "critic" not in raw:
        if run_config_path is not None:
            text = run_config_path.read_text(encoding="utf-8")
            run_doc = (
                json.loads(text)
                if run_config_path.suffix.lower() == ".json"
                else yaml.safe_load(text)
            )
        else:
            run_doc = raw.get("config") or raw.get("portable_run_config")
        if run_doc is None:
            raise ValueError("Actor pack lacks embedded config; pass --run-config explicitly")
        semantics = dict(raw["actor_semantics"])
        cfg = run_doc["config"] if "config" in run_doc else run_doc
        from flashmimic.algorithms.checkpoint import _validate_semantics_against_config

        _validate_semantics_against_config(semantics, cfg)
        actor = _build_actor_from_semantics(semantics, raw["actor"])
        if int(semantics["obs_dim"]) != ACTOR_OBS_DIM or int(semantics["action_dim"]) != SONIC_ACTION_DIM:
            raise ValueError(
                f"G1 ONNX export requires obs_dim={ACTOR_OBS_DIM}, action_dim={SONIC_ACTION_DIM}; "
                f"got ({semantics['obs_dim']}, {semantics['action_dim']})"
            )
        use_obs_norm = bool(cfg["algo"].get("obs_normalization", True))
        if use_obs_norm:
            norm_sd = raw.get("obs_normalizer")
            if not isinstance(norm_sd, Mapping) or "_mean" not in norm_sd or (
                "_std" not in norm_sd and "_var" not in norm_sd
            ):
                raise ValueError(
                    "obs_normalization is enabled in config, but actor pack is missing obs_normalizer statistics"
                )
            std = norm_sd["_std"] if "_std" in norm_sd else torch.sqrt(norm_sd["_var"].clamp_min(0.0))
            obs_norm: nn.Module = FrozenEmpiricalNorm(
                mean=norm_sd["_mean"], std=std, eps=1e-2
            )
            obs_norm_count = int(norm_sd["count"].item()) if "count" in norm_sd else None
        else:
            obs_norm = nn.Identity()
            obs_norm_count = 0
        meta = {
            "source_kind": "portable_actor_pack",
            "schema": raw.get("schema"),
            "run_id": raw.get("run_id"),
            "variant": raw.get("variant"),
            "seed": raw.get("seed"),
            "window": raw.get("window"),
            "method": raw.get("method"),
            "update_count": raw.get("update_count"),
            "actor_semantics": semantics,
            "obs_normalizer_enabled": use_obs_norm,
            "obs_normalizer_count": obs_norm_count,
            "obs_normalizer_eps": 1e-2 if use_obs_norm else None,
        }
        return actor.eval(), obs_norm.eval(), run_doc, meta

    # Branch 2: Full learner checkpoint via flashmimic.algorithms.checkpoint.load_actor_checkpoint
    from flashmimic.algorithms.checkpoint import load_actor_checkpoint

    restored = load_actor_checkpoint(
        checkpoint_path,
        config_path=run_config_path,
        device="cpu",
        ema_half_life=ema_half_life,
    )
    run_doc = {"config": restored.config}
    norm = restored.obs_normalizer
    if hasattr(norm, "_mean") and hasattr(norm, "_std"):
        eps = float(getattr(norm, "eps", 1e-2))
        obs_norm = FrozenEmpiricalNorm(mean=norm._mean, std=norm._std, eps=eps)
        obs_norm_count = restored.metadata.get("obs_normalizer_count")
        use_obs_norm = True
    else:
        obs_norm = nn.Identity()
        obs_norm_count = 0
        use_obs_norm = False
        eps = None
    meta = {
        "source_kind": restored.metadata.get("source_kind", "full_learner_checkpoint"),
        "update_count": restored.metadata.get("update_count"),
        "actor_semantics": restored.metadata.get("actor_semantics"),
        "obs_normalizer_enabled": use_obs_norm,
        "obs_normalizer_count": obs_norm_count,
        "obs_normalizer_eps": eps,
    }
    return restored.actor.eval(), obs_norm.eval(), run_doc, meta


def _export_onnx_static(
    module: nn.Module,
    dummy_input: torch.Tensor,
    output_path: Path,
    *,
    input_names: list[str],
    output_names: list[str],
    opset: int,
    metadata_props: Mapping[str, str] | None = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs: dict[str, Any] = {
        "input_names": input_names,
        "output_names": output_names,
        "opset_version": int(opset),
        "do_constant_folding": True,
    }
    sig = inspect.signature(torch.onnx.export)
    if "dynamo" in sig.parameters:
        export_kwargs["dynamo"] = False
    with torch.inference_mode():
        torch.onnx.export(module, (dummy_input,), str(output_path), **export_kwargs)

    import onnx

    model = onnx.load(str(output_path))
    if metadata_props:
        for key, value in metadata_props.items():
            entry = model.metadata_props.add()
            entry.key = str(key)
            entry.value = str(value)
        onnx.save(model, str(output_path))
        model = onnx.load(str(output_path))
    onnx.checker.check_model(model)
    # Verify static [1, 1749] input shape (mandatory for unitree_rl_lab OrtRunner).
    in_dims = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]
    if in_dims != [1, ACTOR_OBS_DIM]:
        raise RuntimeError(
            f"Exported ONNX input shape must be static [1, {ACTOR_OBS_DIM}] for unitree_rl_lab OrtRunner, got {in_dims}"
        )


def _verify_onnx_parity(
    policy_module: nn.Module,
    onnx_path: Path,
    *,
    num_samples: int,
    seed: int = 20261216,
    multi_output: bool = False,
    atol: float = 1e-5,
    atol_by_output: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    import onnxruntime as ort

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(seed)
    # Mix standard normal and realistic bounded observation scales.
    samples = rng.standard_normal((num_samples, ACTOR_OBS_DIM), dtype=np.float32) * np.float32(0.5)
    samples[:, SLICE_REFERENCE_JOINT_POS] = rng.uniform(-1.5, 1.5, size=(num_samples, 29)).astype(np.float32)
    samples[:, SLICE_VFF_DQ_SCALED] = rng.uniform(-1.0, 1.0, size=(num_samples, 29)).astype(np.float32)

    max_abs_by_out: dict[str, float] = {}
    max_rel_by_out: dict[str, float] = {}
    out_names = [o.name for o in sess.get_outputs()]
    for name in out_names:
        max_abs_by_out[name] = 0.0
        max_rel_by_out[name] = 0.0

    with torch.inference_mode():
        for i in range(num_samples):
            x_np = samples[i : i + 1]
            x_t = torch.from_numpy(x_np)
            pt_out = policy_module(x_t)
            pt_list = list(pt_out) if multi_output else [pt_out]
            ort_list = sess.run(None, {"obs": x_np})
            if len(pt_list) != len(ort_list) or len(out_names) != len(ort_list):
                raise RuntimeError(
                    f"ONNX output count mismatch: names={len(out_names)}, pt={len(pt_list)}, ort={len(ort_list)}"
                )
            for name, pt_v, ort_v in zip(out_names, pt_list, ort_list, strict=True):
                pt_arr = pt_v.detach().cpu().numpy()
                if not np.isfinite(pt_arr).all():
                    raise RuntimeError(f"PyTorch output {name!r} is non-finite during Gate 1 parity check")
                if not np.isfinite(ort_v).all():
                    raise RuntimeError(f"ONNX output {name!r} is non-finite during Gate 1 parity check")
                if name == "actions" and float(np.abs(ort_v).max()) > 1.0 + 1e-6:
                    raise RuntimeError("ONNX actions violated [-1, 1] finite contract")
                diff = np.abs(pt_arr - ort_v)
                max_abs = float(diff.max())
                denom = np.maximum(np.abs(pt_arr), 1e-6)
                max_rel = float((diff / denom).max())
                if not (math.isfinite(max_abs) and math.isfinite(max_rel)):
                    raise RuntimeError(f"Non-finite parity diff on ONNX output {name!r}")
                max_abs_by_out[name] = max(max_abs_by_out[name], max_abs)
                max_rel_by_out[name] = max(max_rel_by_out[name], max_rel)

    tol_map = {
        name: float(atol_by_output[name]) if (atol_by_output and name in atol_by_output) else float(atol)
        for name in out_names
    }
    all_within_tol = bool(max_abs_by_out) and all(
        math.isfinite(err) and err < tol_map[name] for name, err in max_abs_by_out.items()
    )
    return {
        "num_samples": num_samples,
        "atol": float(atol),
        "atol_by_output": tol_map,
        "onnx_inputs": [{"name": i.name, "shape": list(i.shape), "type": i.type} for i in sess.get_inputs()],
        "onnx_outputs": [{"name": o.name, "shape": list(o.shape), "type": o.type} for o in sess.get_outputs()],
        "max_abs_err": max_abs_by_out,
        "max_rel_err": max_rel_by_out,
        "gate1_random_pass": all_within_tol,
    }


def _build_deploy_yaml(
    decoder_cfg: ActionDecoderConfig,
    run_doc: Mapping[str, Any],
    *,
    hip_pitch_139nm: bool = False,
) -> dict[str, Any]:
    """Build unitree_rl_lab-compatible deploy.yaml with canonical G1 actuator parameters."""
    env_cfg = run_doc["config"]["env"] if "config" in run_doc else run_doc["env"]
    step_dt = float(env_cfg.get("ctrl_dt", 0.02))
    sim_dt = float(env_cfg.get("sim_dt", 0.005))
    future_offsets = extract_future_frame_offsets(run_doc, fps=1.0 / step_dt)

    return {
        # Exact unitree_rl_lab deploy/robots/g1_29dof/config/policy/*/params/deploy.yaml top-level fields:
        "joint_ids_map": [int(i) for i in SONIC_JOINT_IDS_MAP],
        "step_dt": step_dt,
        # SDK order (0..28): matches unitree_rl_lab lowcmd->motor_cmd()[i].kp/kd
        "stiffness": [round(float(x), 6) for x in SONIC_KP_SDK],
        "damping": [round(float(x), 6) for x in SONIC_KD_SDK],
        # Policy order (BFS interleaved): matches unitree_rl_lab data.default_joint_pos
        "default_joint_pos": [round(float(x), 6) for x in SONIC_DEFAULT_JOINT_POS_POLICY],
        "commands": {},
        "actions": {
            "JointPositionAction": {
                "clip": None,
                "joint_names": [".*"],
                "scale": [float(x) for x in SONIC_ACTION_SCALE_POLICY],
                "offset": [round(float(x), 6) for x in SONIC_DEFAULT_JOINT_POS_POLICY],
                "joint_ids": None,
            }
        },
        # 8-term 1749D pure-proprioceptive observation contract (term-major, chronological oldest->newest)
        "observations": {
            "use_gym_history": False,
            "base_ang_vel": {
                "params": {},
                "clip": None,
                "scale": [1.0] * 3,
                "history_length": 10,
            },
            "joint_pos_rel": {
                "params": {},
                "clip": None,
                "scale": [1.0] * 29,
                "history_length": 10,
            },
            "joint_vel_rel": {
                "params": {},
                "clip": None,
                "scale": [1.0] * 29,
                "history_length": 10,
            },
            "flashmimic_last_physical_action": {
                "params": {"action_clip_value": float(decoder_cfg.action_clip_value)},
                "clip": None,
                "scale": [1.0] * 29,
                "history_length": 10,
            },
            "projected_gravity": {
                "params": {},
                "clip": None,
                "scale": [1.0] * 3,
                "history_length": 10,
            },
            "flashmimic_root_relative_rotation": {
                "params": {"anchor_body": "pelvis", "yaw_align_at_reset": True},
                "clip": None,
                "scale": [1.0] * 6,
                "history_length": 10,
            },
            "flashmimic_reference_joint_pos": {
                "params": {},
                "clip": None,
                "scale": [1.0] * 29,
                "history_length": 1,
            },
            "flashmimic_supermimic_goal": {
                "params": {
                    "num_future_frames": len(future_offsets),
                    "dt_future_frames": step_dt,
                    "control_dt": step_dt,
                    "future_frame_offsets": [int(x) for x in future_offsets],
                },
                "clip": None,
                "scale": [1.0] * 730,
                "history_length": 1,
            },
        },
        # FlashMimic extension consumed by State_FlashMimic / FlashMimicControllerCore
        "flashmimic_decoder": {
            "normalized_action_mode": decoder_cfg.normalized_action_mode,
            "normalized_action_gain": float(decoder_cfg.normalized_action_gain),
            "normalized_action_gain_max": (
                None
                if decoder_cfg.normalized_action_gain_max is None
                else float(decoder_cfg.normalized_action_gain_max)
            ),
            "normalized_action_atanh_bound": (
                None
                if decoder_cfg.normalized_action_atanh_bound is None
                else float(decoder_cfg.normalized_action_atanh_bound)
            ),
            "normalized_action_gain_max_gate": decoder_cfg.normalized_action_gain_max_gate,
            "reference_velocity_feedforward": float(decoder_cfg.reference_velocity_feedforward),
            "action_clip_value": float(decoder_cfg.action_clip_value),
            "sim_dt": sim_dt,
            "sim_substeps": int(round(step_dt / sim_dt)),
            "sonic_action_scale_by_joint": {
                name: float(val) for name, val in zip(SONIC_JOINT_ORDER, SONIC_ACTION_SCALE_SDK, strict=True)
            },
            "safety": {
                "enable_joint_limit_clamp": True,
                "joint_limit_margin_rad": 0.02,
                "joint_limit_low_sdk": [float(x) for x in SONIC_JOINT_LIMIT_LOW_SDK],
                "joint_limit_high_sdk": [float(x) for x in SONIC_JOINT_LIMIT_HIGH_SDK],
                "enable_torque_guard": True,
                "torque_guard_ratio": 0.90,
                "use_hw_88nm_hip_pitch_limit": not bool(hip_pitch_139nm),
                "torque_limit_sonic_model12_sdk": [float(x) for x in SONIC_TORQUE_LIMIT_SDK],
                "torque_limit_g1_hw_88nm_hip_pitch_sdk": [float(x) for x in G1_HW_TORQUE_LIMIT_SDK],
                "joint_pos_fault_tolerance_rad": float(decoder_cfg.joint_pos_fault_tolerance_rad),
                "max_consecutive_empty_intersection_steps": int(
                    decoder_cfg.max_consecutive_empty_intersection_steps
                ),
                "bad_orientation_limit_rad": 1.0,
            },
        },
    }


def _build_deploy_meta_yaml(
    *,
    checkpoint_path: Path,
    run_config_path: Path | None,
    policy_onnx_path: Path,
    decoder_onnx_path: Path | None,
    decoder_cfg: ActionDecoderConfig,
    load_meta: Mapping[str, Any],
    gate1_policy: Mapping[str, Any],
    gate1_decoder: Mapping[str, Any] | None,
    control_dt: float = 0.02,
    future_frame_offsets: list[int] | None = None,
) -> dict[str, Any]:
    offset = 0
    obs_slices = []
    for name, frame_dim, hist_len, total_dim in ACTOR_OBS_LAYOUT:
        obs_slices.append(
            {
                "name": name,
                "frame_dim": frame_dim,
                "history_length": hist_len,
                "total_dim": total_dim,
                "slice": [offset, offset + total_dim],
                "history_order": "chronological_oldest_to_newest" if hist_len > 1 else "current_frame",
                "reset_fill": "backfill_frame_0" if hist_len > 1 else "current_frame",
            }
        )
        offset += total_dim

    joint_table = []
    for sdk_id, name in enumerate(SONIC_JOINT_ORDER):
        pol_id = SONIC_JOINT_TO_POLICY[sdk_id]
        joint_table.append(
            {
                "sdk_id": sdk_id,
                "policy_id": pol_id,
                "name": name,
                "default_pos_rad": float(SONIC_DEFAULT_JOINT_POS_SDK[sdk_id]),
                "kp": float(SONIC_KP_SDK[sdk_id]),
                "kd": float(SONIC_KD_SDK[sdk_id]),
                "action_scale": float(SONIC_ACTION_SCALE_SDK[sdk_id]),
                "torque_limit_sonic_model12_nm": float(SONIC_TORQUE_LIMIT_SDK[sdk_id]),
                "torque_limit_g1_hw_nm": float(G1_HW_TORQUE_LIMIT_SDK[sdk_id]),
                "joint_limit_rad": [
                    float(SONIC_JOINT_LIMIT_LOW_SDK[sdk_id]),
                    float(SONIC_JOINT_LIMIT_HIGH_SDK[sdk_id]),
                ],
            }
        )

    return {
        "schema": "flashmimic.deploy_meta.v1",
        "source_checkpoint": {
            "path": str(checkpoint_path.resolve()),
            "sha256": sha256_file(checkpoint_path),
            **{k: v for k, v in load_meta.items() if k != "validation"},
        },
        "source_run_config": (
            {"path": str(run_config_path.resolve()), "sha256": sha256_file(run_config_path)}
            if run_config_path is not None
            else None
        ),
        "exported_artifacts": {
            "policy_onnx": {
                "relative_path": "exported/policy.onnx",
                "sha256": sha256_file(policy_onnx_path),
                "size_bytes": policy_onnx_path.stat().st_size,
                "input_contract": "obs: float32[1, 1749] (raw unnormalized; Welford eval norm fused inside ONNX)",
                "output_contract": "actions: float32[1, 29] (deterministic tanh(mu_theta) in [-1, 1], policy order)",
                "gate1_random_verification": dict(gate1_policy),
            },
            "policy_with_decoder_onnx": (
                {
                    "relative_path": "exported/policy_with_decoder.onnx",
                    "sha256": sha256_file(decoder_onnx_path),
                    "size_bytes": decoder_onnx_path.stat().st_size,
                    "outputs": [
                        "actions[1,29]",
                        "physical_actions[1,29]",
                        "joint_pos_target_policy[1,29]",
                        "joint_pos_target_sdk[1,29]",
                    ],
                    "gate1_random_verification": dict(gate1_decoder),
                }
                if decoder_onnx_path is not None and gate1_decoder is not None
                else None
            ),
        },
        "control_contract": {
            "control_dt_s": float(control_dt),
            "control_hz": round(1.0 / float(control_dt), 4),
            "sim_dt_s": 0.005,
            "sim_substeps": int(round(float(control_dt) / 0.005)),
            "future_frame_offsets": (
                list(range(1, 11)) if future_frame_offsets is None else [int(x) for x in future_frame_offsets]
            ),
            "anchor_body": "pelvis",
            "pure_proprioception_no_mocap": True,
            "imu_yaw_alignment_formula": "q_align = yaw_only(q_pelvis_imu_t0) * conj(yaw_only(q_ref_t0)); root_rot6 = rot6(conj(q_pelvis_imu_t) * q_align * q_ref_t)",
            "quaternion_convention": "wxyz",
            "rot6_convention": "first_two_columns_row_major [R00, R01, R10, R11, R20, R21]",
        },
        "decoder_formula": {
            "normalized_action_mode": decoder_cfg.normalized_action_mode,
            "normalized_action_gain_g0": float(decoder_cfg.normalized_action_gain),
            "normalized_action_gain_max_g1": (
                None
                if decoder_cfg.normalized_action_gain_max is None
                else float(decoder_cfg.normalized_action_gain_max)
            ),
            "reference_velocity_feedforward_tau_s": float(decoder_cfg.reference_velocity_feedforward),
            "action_clip_value": float(decoder_cfg.action_clip_value),
            "equation_u_phys": (
                "u_base = (q_ref(t) - q_default_pol) / s_pol; "
                "u_vff = u_base + tau * dq_ref(t+1) / s_pol; "
                "u_phys = u_vff + g0 * a + (g1 - g0) * a * a^2  [when g1 is set]; "
                "u_clip = clip(u_phys, -20.0, 20.0); "
                "last_action_obs_next = u_clip; "
                "q_target_sdk = q_default_sdk + s_sdk * u_clip[SONIC_JOINT_TO_POLICY]"
            ),
            "critical_unitree_rl_lab_note": (
                "sonic_last_action in obs[610:900] MUST store clipped physical action u_clip in [-20, 20], "
                "NOT the raw normalized ONNX output a in [-1, 1]."
            ),
        },
        "observation_1749d_layout": obs_slices,
        "joint_mapping_29dof": joint_table,
        "joint_ids_map_policy_to_sdk": [int(i) for i in SONIC_JOINT_IDS_MAP],
        "joint_order_sdk": list(SONIC_JOINT_ORDER),
        "joint_order_policy": list(SONIC_POLICY_JOINT_ORDER),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Actor pack or full FlashSAC checkpoint (.pt)")
    parser.add_argument(
        "--run-config",
        type=Path,
        default=None,
        help="Path to run_config.json or YAML config; optional if embedded in actor pack",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Output policy bundle directory")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17)")
    parser.add_argument(
        "--no-decoder-onnx",
        action="store_true",
        help="Skip exporting optional exported/policy_with_decoder.onnx",
    )
    parser.add_argument(
        "--ema-half-life",
        type=float,
        default=None,
        help="Optional EMA half-life when exporting from a full learner checkpoint",
    )
    parser.add_argument(
        "--verify-samples",
        type=int,
        default=128,
        help="Number of random 1749D inputs for immediate Gate 1 ONNX verification",
    )
    parser.add_argument(
        "--hip-pitch-139nm",
        action="store_true",
        help="Opt-in to 139 Nm extended G1 hip-pitch torque limit instead of standard 88 Nm G1 hardware limit",
    )
    parser.add_argument(
        "--fold-post-norm",
        action="store_true",
        help="Opt-in: algebraically fold post_norm.weight into predictor.mean_w.w.weight in FP64->FP32 during ONNX export (default OFF)",
    )
    args = parser.parse_args(argv)

    torch.set_num_threads(2)
    actor, obs_norm, run_doc, load_meta = load_actor_and_config(
        args.checkpoint,
        args.run_config,
        ema_half_life=args.ema_half_life,
    )
    decoder_cfg = ActionDecoderConfig.from_run_config(run_doc)
    env_cfg = run_doc["config"]["env"] if "config" in run_doc else run_doc["env"]
    control_dt = float(env_cfg.get("ctrl_dt", 0.02))
    future_frame_offsets = extract_future_frame_offsets(run_doc, fps=1.0 / control_dt)

    out_dir = args.output_dir.resolve()
    exported_dir = out_dir / "exported"
    params_dir = out_dir / "params"
    exported_dir.mkdir(parents=True, exist_ok=True)
    params_dir.mkdir(parents=True, exist_ok=True)

    dummy_obs = torch.zeros((1, ACTOR_OBS_DIM), dtype=torch.float32)

    export_actor, post_norm_folded = (
        _fold_post_norm_for_export(actor) if args.fold_post_norm else (actor, False)
    )
    onnx_meta_props = {
        "control_dt": str(control_dt),
        "future_frame_offsets": json.dumps(future_frame_offsets),
        "post_norm_folded": str(post_norm_folded).lower(),
    }

    # Reference PyTorch module ALWAYS stays unmodified for honest Gate 1 parity verification.
    policy_module = DeterministicPolicyExportModule(actor, obs_norm).eval()
    policy_export_module = DeterministicPolicyExportModule(export_actor, obs_norm).eval()
    policy_onnx_path = exported_dir / "policy.onnx"
    _export_onnx_static(
        policy_export_module,
        dummy_obs,
        policy_onnx_path,
        input_names=["obs"],
        output_names=["actions"],
        opset=args.opset,
        metadata_props=onnx_meta_props,
    )
    gate1_policy = _verify_onnx_parity(
        policy_module,
        policy_onnx_path,
        num_samples=args.verify_samples,
        multi_output=False,
    )
    if not gate1_policy["gate1_random_pass"]:
        raise RuntimeError(f"Gate 1 random parity failed for policy.onnx: {gate1_policy}")

    decoder_onnx_path: Path | None = None
    gate1_decoder: dict[str, Any] | None = None
    if not args.no_decoder_onnx:
        decoder_module = DeterministicPolicyWithDecoderExportModule(actor, obs_norm, decoder_cfg).eval()
        decoder_export_module = DeterministicPolicyWithDecoderExportModule(
            export_actor, obs_norm, decoder_cfg
        ).eval()
        decoder_onnx_path = exported_dir / "policy_with_decoder.onnx"
        _export_onnx_static(
            decoder_export_module,
            dummy_obs,
            decoder_onnx_path,
            input_names=["obs"],
            output_names=[
                "actions",
                "physical_actions",
                "joint_pos_target_policy",
                "joint_pos_target_sdk",
            ],
            opset=args.opset,
            metadata_props=onnx_meta_props,
        )
        # physical_actions spans [-20, 20] with soft-knee Jacobian up to g0 + 3*(g1 - g0) = 9.0,
        # so pure FP32 ATen<->ORT actions diffs (~1.5e-6) amplify to ~1.4e-5 in u_phys while
        # actions and joint_pos_target_{policy,sdk} stay strictly within 1e-5.
        gate1_decoder = _verify_onnx_parity(
            decoder_module,
            decoder_onnx_path,
            num_samples=args.verify_samples,
            multi_output=True,
            atol_by_output={"physical_actions": 2.5e-5},
        )
        if not gate1_decoder["gate1_random_pass"]:
            raise RuntimeError(f"Gate 1 random parity failed for policy_with_decoder.onnx: {gate1_decoder}")

    deploy_yaml_path = params_dir / "deploy.yaml"
    deploy_doc = _build_deploy_yaml(
        decoder_cfg,
        run_doc,
        hip_pitch_139nm=bool(args.hip_pitch_139nm),
    )
    deploy_yaml_path.write_text(
        yaml.safe_dump(deploy_doc, sort_keys=False, default_flow_style=None, width=120),
        encoding="utf-8",
    )

    deploy_meta_path = params_dir / "deploy_meta.yaml"
    meta_doc = _build_deploy_meta_yaml(
        checkpoint_path=args.checkpoint,
        run_config_path=args.run_config,
        policy_onnx_path=policy_onnx_path,
        decoder_onnx_path=decoder_onnx_path,
        decoder_cfg=decoder_cfg,
        load_meta=load_meta,
        gate1_policy=gate1_policy,
        gate1_decoder=gate1_decoder,
        control_dt=control_dt,
        future_frame_offsets=future_frame_offsets,
    )
    deploy_meta_path.write_text(
        yaml.safe_dump(meta_doc, sort_keys=False, default_flow_style=None, width=120),
        encoding="utf-8",
    )

    report = {
        "schema": "flashmimic.onnx_export_report.v1",
        "output_dir": str(out_dir),
        "control_dt": control_dt,
        "future_frame_offsets": [int(x) for x in future_frame_offsets],
        "policy_onnx": {
            "path": str(policy_onnx_path),
            "sha256": sha256_file(policy_onnx_path),
            "size_bytes": policy_onnx_path.stat().st_size,
        },
        "policy_with_decoder_onnx": (
            {
                "path": str(decoder_onnx_path),
                "sha256": sha256_file(decoder_onnx_path),
                "size_bytes": decoder_onnx_path.stat().st_size,
            }
            if decoder_onnx_path is not None
            else None
        ),
        "deploy_yaml": {"path": str(deploy_yaml_path), "sha256": sha256_file(deploy_yaml_path)},
        "deploy_meta_yaml": {"path": str(deploy_meta_path), "sha256": sha256_file(deploy_meta_path)},
        "decoder_config": {
            "normalized_action_mode": decoder_cfg.normalized_action_mode,
            "normalized_action_gain": decoder_cfg.normalized_action_gain,
            "normalized_action_gain_max": decoder_cfg.normalized_action_gain_max,
            "normalized_action_atanh_bound": decoder_cfg.normalized_action_atanh_bound,
            "normalized_action_gain_max_gate": decoder_cfg.normalized_action_gain_max_gate,
            "reference_velocity_feedforward": decoder_cfg.reference_velocity_feedforward,
            "action_clip_value": decoder_cfg.action_clip_value,
            "use_hw_88nm_hip_pitch_limit": not bool(args.hip_pitch_139nm),
            "post_norm_folded": bool(post_norm_folded),
        },
        "source_meta": {k: v for k, v in load_meta.items() if k != "validation"},
        "gate1_policy_random": gate1_policy,
        "gate1_decoder_random": gate1_decoder,
    }
    report_path = out_dir / "export_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
