#!/usr/bin/env python3
"""Zero-trust independent native CPU MuJoCo Sim2Sim & CPU latency verifier (Gates 3 & 4).

HARD ZERO-TRUST INVARIANT:
  This script MUST NOT import ``torch``, ``unilab``, ``unisim``, ``mjwarp``,
  ``mujoco_warp``, or ``warp``. It uses ONLY native CPU ``mujoco``,
  ``onnxruntime``, ``numpy``, ``yaml``, and Python stdlib—mirroring the real
  C++/ONNXRuntime Unitree G1 deployment stack 1:1.

Executes:
  - Gate 3a: Full closed-loop native CPU MuJoCo rollout across all curated
    50 Hz FBM1 motion packs (dt=0.005 x 4 substeps = 50 Hz, canonical G1 training
    kp/kd/forcerange, onboard pelvis IMU t=0 yaw alignment, zero mocap).
  - Gate 3b: Arbitrary initial heading yaw invariance check (+73 deg world yaw).
  - Gate 3c: 3-direction instantaneous impulse push recovery (+X, -X, +Y).
  - Gate 4a: Single-threaded CPU ONNXRuntime inference latency benchmark (mean/P95/P99).
  - Gate 4b: End-to-end 50 Hz telemetry CSV export + ``analyze_real_g1_log.py`` verification.
"""

from __future__ import annotations

from collections.abc import Mapping
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from typing import Any

import mujoco
import numpy as np
import onnxruntime as ort
import yaml

# Enforce zero-trust import boundary BEFORE any simulation runs.
_FORBIDDEN_MODULES = ("torch", "unilab", "unisim", "mjwarp", "mujoco_warp", "warp")


def assert_zero_trust_imports() -> None:
    leaked = [m for m in _FORBIDDEN_MODULES if m in sys.modules]
    if leaked:
        raise RuntimeError(f"Zero-trust Sim2Sim violation: forbidden modules loaded: {leaked}")


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analyze_real_g1_log import analyze_telemetry, load_telemetry_csv  # noqa: E402
from flashmimic_contract import (  # noqa: E402
    ACTOR_OBS_DIM,
    ActionDecoderConfig,
    DEFAULT_JOINT_POS_FAULT_TOLERANCE_RAD,
    DEFAULT_MAX_CONSECUTIVE_EMPTY_INTERSECTION_STEPS,
    FlashMimicActionDecoder,
    FlashMimicObsBuilder,
    JOINT_TO_POLICY_ARR,
    SONIC_JOINT_LIMIT_HIGH_SDK,
    SONIC_JOINT_LIMIT_LOW_SDK,
    SONIC_JOINT_ORDER,
    estimate_pd_torque_sdk,
    quat_apply,
    quat_apply_inverse,
    quat_mul,
    quat_normalize,
    quat_to_rpy_xyz,
    read_motion_pack_bin,
)

assert_zero_trust_imports()

ROOT_Z_FAIL_M = 0.25
GRAVITY_Z_FAIL = 0.80


def _default_scene_xml() -> Path:
    """Locate bundled scene_flashmimic.xml in both source checkouts and installed wheels."""
    candidates = (
        REPO_ROOT / "src/flashmimic/assets/g1/scene_flashmimic.xml",
        SCRIPT_DIR.parent / "assets/g1/scene_flashmimic.xml",
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    try:
        from importlib import resources

        res = resources.files("flashmimic.assets.g1").joinpath("scene_flashmimic.xml")
        res_path = Path(str(res))
        if res_path.is_file():
            return res_path
    except Exception:
        pass
    return candidates[0]


def _parse_offsets_10(raw: Any, label: str) -> list[int]:
    if (
        not isinstance(raw, list)
        or len(raw) != 10
        or any(isinstance(x, bool) or not isinstance(x, int) for x in raw)
    ):
        raise ValueError(f"{label} must be a 10-element integer list, got {raw!r}")
    return [int(x) for x in raw]


def _is_sha256_hex(val: Any) -> bool:
    return (
        isinstance(val, str)
        and len(val.strip()) == 64
        and all(c in "0123456789abcdef" for c in val.strip().lower())
    )


def verify_motion_pack_lookahead(
    policy_dir: Path,
    motion_manifest: Mapping[str, Any],
    *,
    ort_session: Any = None,
    motion_dir: Path | None = None,
    policy_onnx: Path | None = None,
) -> list[int]:
    """Fail closed before any simulation step unless ONNX, policy configs, and every motion-pack file agree 1:1."""
    policy_sources: dict[str, list[int]] = {}

    if ort_session is not None:
        custom_meta = getattr(ort_session.get_modelmeta(), "custom_metadata_map", {}) or {}
        raw_onnx = custom_meta.get("future_frame_offsets")
        if not raw_onnx:
            raise ValueError(
                "Exported policy ONNX is missing embedded 'future_frame_offsets' metadata; "
                "re-export with `flashmimic-export` so Sim2Sim can verify lookahead alignment."
            )
        policy_sources["onnx_metadata"] = _parse_offsets_10(
            json.loads(raw_onnx), "ONNX metadata future_frame_offsets"
        )

    meta_path = policy_dir / "params" / "deploy_meta.yaml"
    if meta_path.is_file():
        meta_doc = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta_doc, Mapping):
            raise ValueError(f"Invalid deploy_meta.yaml (expected mapping): {meta_path}")
        raw_meta = meta_doc.get("control_contract", {}).get("future_frame_offsets")
        if raw_meta is None:
            raise ValueError(
                f"Policy deploy_meta.yaml missing control_contract.future_frame_offsets: {meta_path}"
            )
        policy_sources["deploy_meta.yaml"] = _parse_offsets_10(
            raw_meta, f"{meta_path} control_contract.future_frame_offsets"
        )
        if policy_onnx is not None and policy_onnx.is_file():
            exp_onnx_sha = (
                meta_doc.get("exported_artifacts", {})
                .get("policy_onnx", {})
                .get("sha256")
            )
            if exp_onnx_sha is not None:
                if not _is_sha256_hex(exp_onnx_sha):
                    raise ValueError(f"Invalid policy_onnx.sha256 in {meta_path}: {exp_onnx_sha!r}")
                actual_onnx_sha = sha256_file(policy_onnx)
                if actual_onnx_sha != str(exp_onnx_sha).strip().lower():
                    raise ValueError(
                        f"Policy ONNX SHA-256 mismatch against {meta_path}: "
                        f"deploy_meta expects {str(exp_onnx_sha).strip().lower()}, got {actual_onnx_sha}"
                    )

    report_path = policy_dir / "export_report.json"
    if report_path.is_file():
        rep_doc = json.loads(report_path.read_text(encoding="utf-8"))
        if isinstance(rep_doc, Mapping):
            if "future_frame_offsets" in rep_doc and rep_doc["future_frame_offsets"] is not None:
                policy_sources["export_report.json"] = _parse_offsets_10(
                    rep_doc["future_frame_offsets"], f"{report_path} future_frame_offsets"
                )
            if policy_onnx is not None and policy_onnx.is_file():
                rep_sha = (rep_doc.get("policy_onnx") or {}).get("sha256")
                if rep_sha is not None and (
                    not _is_sha256_hex(rep_sha)
                    or sha256_file(policy_onnx) != str(rep_sha).strip().lower()
                ):
                    raise ValueError(f"Policy ONNX SHA-256 disagrees with {report_path}")
            deploy_yaml_p = policy_dir / "params" / "deploy.yaml"
            if deploy_yaml_p.is_file():
                dy_sha = (rep_doc.get("deploy_yaml") or {}).get("sha256")
                if dy_sha is not None and (
                    not _is_sha256_hex(dy_sha)
                    or sha256_file(deploy_yaml_p) != str(dy_sha).strip().lower()
                ):
                    raise ValueError(f"deploy.yaml SHA-256 disagrees with {report_path}")
            if meta_path.is_file():
                dm_sha = (rep_doc.get("deploy_meta_yaml") or {}).get("sha256")
                if dm_sha is not None and (
                    not _is_sha256_hex(dm_sha)
                    or sha256_file(meta_path) != str(dm_sha).strip().lower()
                ):
                    raise ValueError(f"deploy_meta.yaml SHA-256 disagrees with {report_path}")

    cfg_json_path = policy_dir / "config.json"
    if cfg_json_path.is_file():
        cfg_doc = json.loads(cfg_json_path.read_text(encoding="utf-8"))
        if isinstance(cfg_doc, Mapping):
            inner = cfg_doc.get("config") if isinstance(cfg_doc.get("config"), Mapping) else cfg_doc
            cfg_off = (
                inner.get("flashmimic", {}).get("future_frame_offsets")
                or inner.get("env", {}).get("commands", {}).get("motion", {}).get("params", {}).get("future_frame_offsets")
            )
            if cfg_off is not None:
                policy_sources["config.json"] = _parse_offsets_10(
                    cfg_off, f"{cfg_json_path} future_frame_offsets"
                )

    if not policy_sources:
        raise ValueError(
            f"Policy bundle {policy_dir} is missing valid control_contract.future_frame_offsets "
            f"in {meta_path} (and ONNX custom metadata); refusing unverified Sim2Sim rollout."
        )

    unique_policy_offsets = {tuple(v) for v in policy_sources.values()}
    if len(unique_policy_offsets) > 1:
        raise ValueError(
            f"Conflicting future_frame_offsets across policy bundle artifacts {policy_sources}; "
            "refusing Sim2Sim rollout with inconsistent ONNX/YAML metadata."
        )
    policy_offsets = next(iter(policy_sources.values()))

    raw_pack = motion_manifest.get("future_frame_offsets")
    if (
        not isinstance(raw_pack, list)
        or len(raw_pack) != 10
        or any(isinstance(x, bool) or not isinstance(x, int) for x in raw_pack)
    ):
        raise ValueError(
            "Motion pack manifest.json is missing valid 10-element integer 'future_frame_offsets'; "
            "refusing unverified Sim2Sim rollout."
        )
    pack_offsets = [int(x) for x in raw_pack]
    if pack_offsets != policy_offsets:
        raise ValueError(
            f"Lookahead future_frame_offsets mismatch between policy ({policy_offsets}) and "
            f"motion pack ({pack_offsets}). Re-export the motion pack with "
            "`python deploy/export_motion_pack.py --source-manifest <manifest.json> "
            "--run-config <config.json> --output-dir <dir>`."
        )

    if motion_dir is not None:
        clips = motion_manifest.get("clips")
        if not isinstance(clips, list) or not clips:
            raise ValueError(f"Motion pack manifest contains no clips: {motion_dir / 'manifest.json'}")
        for idx, entry in enumerate(clips):
            if not isinstance(entry, Mapping):
                raise ValueError(f"Motion pack manifest clips[{idx}] must be a mapping")
            cname = str(entry.get("name", f"clip_{idx}"))
            bin_rel = entry.get("bin_file")
            npz_rel = entry.get("npz_file")
            if not isinstance(bin_rel, str) or not bin_rel or not isinstance(npz_rel, str) or not npz_rel:
                raise ValueError(f"Motion pack clip {cname!r} missing bin_file or npz_file")
            for rel_label, rel_val in (("bin_file", bin_rel), ("npz_file", npz_rel)):
                rp = Path(rel_val)
                if rp.is_absolute() or ".." in rp.parts:
                    raise ValueError(f"Motion pack clip {cname!r} {rel_label} escapes motion_dir: {rel_val!r}")
            bin_path = motion_dir / bin_rel
            npz_path = motion_dir / npz_rel
            if not bin_path.is_file():
                raise FileNotFoundError(f"Motion pack clip {cname!r} missing binary file: {bin_path}")
            if not npz_path.is_file():
                raise FileNotFoundError(f"Motion pack clip {cname!r} missing npz file: {npz_path}")

            exp_bin_sha = entry.get("bin_sha256")
            if not _is_sha256_hex(exp_bin_sha):
                raise ValueError(
                    f"Motion pack clip {cname!r} missing valid 64-hex 'bin_sha256' in manifest.json; "
                    "re-export motion pack so per-file integrity can be verified."
                )
            act_bin_sha = sha256_file(bin_path)
            if act_bin_sha != str(exp_bin_sha).strip().lower():
                raise ValueError(
                    f"Motion pack clip {cname!r} bin_sha256 mismatch for {bin_path}: "
                    f"manifest expects {str(exp_bin_sha).strip().lower()}, got {act_bin_sha}"
                )

            exp_npz_sha = entry.get("npz_sha256")
            if not _is_sha256_hex(exp_npz_sha):
                raise ValueError(
                    f"Motion pack clip {cname!r} missing valid 64-hex 'npz_sha256' in manifest.json; "
                    "re-export motion pack so per-file integrity can be verified."
                )
            act_npz_sha = sha256_file(npz_path)
            if act_npz_sha != str(exp_npz_sha).strip().lower():
                raise ValueError(
                    f"Motion pack clip {cname!r} npz_sha256 mismatch for {npz_path}: "
                    f"manifest expects {str(exp_npz_sha).strip().lower()}, got {act_npz_sha}"
                )

            pack = read_motion_pack_bin(bin_path)
            with np.load(npz_path, allow_pickle=False) as arc:
                if "future_frame_offsets" in arc.files:
                    npz_off = [int(x) for x in np.asarray(arc["future_frame_offsets"]).reshape(-1).tolist()]
                    if npz_off != policy_offsets:
                        raise ValueError(
                            f"Motion pack clip {cname!r} NPZ future_frame_offsets ({npz_off}) != "
                            f"policy ({policy_offsets})"
                        )
                npz_frames = int(np.asarray(arc["q_ref_sdk"]).shape[0])
                if pack.num_frames != npz_frames:
                    raise ValueError(
                        f"Motion pack clip {cname!r} .bin frames ({pack.num_frames}) != .npz frames ({npz_frames})"
                    )
                if "num_frames" in entry and not isinstance(entry["num_frames"], bool) and isinstance(entry["num_frames"], int):
                    if pack.num_frames != int(entry["num_frames"]):
                        raise ValueError(
                            f"Motion pack clip {cname!r} frames ({pack.num_frames}) != manifest num_frames ({entry['num_frames']})"
                        )
                if "goal_vec" in arc.files:
                    npz_goal = np.asarray(arc["goal_vec"], dtype=np.float32)
                    if pack.goal_vec.shape != npz_goal.shape or not np.array_equal(pack.goal_vec, npz_goal):
                        raise ValueError(
                            f"Motion pack clip {cname!r} .bin goal_vec disagrees with .npz goal_vec "
                            "(possible stale/swapped binary pack)"
                        )

    return policy_offsets


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_native_scene_xml(
    scene_xml: Path,
    mesh_dir: Path,
    output_xml: Path,
    *,
    sliding_friction: float = 1.0,
) -> Path:
    """Expand scene_flashmimic.xml includes with explicit frozen meshdir and sliding friction."""

    def _expand(path: Path, ancestors: tuple[Path, ...] = ()) -> ET.Element:
        resolved = path.resolve(strict=True)
        if resolved in ancestors:
            raise ValueError(f"Cyclic MJCF include: {resolved}")
        root = ET.parse(resolved).getroot()
        for parent in list(root.iter()):
            for node in list(parent):
                if node.tag != "include":
                    continue
                child = _expand(resolved.parent / node.attrib["file"], (*ancestors, resolved))
                idx = list(parent).index(node)
                parent.remove(node)
                for offset, elem in enumerate(child):
                    parent.insert(idx + offset, elem)
        return root

    tree = _expand(scene_xml)
    compilers = list(tree.iter("compiler"))
    if not compilers:
        compilers = [ET.SubElement(tree, "compiler")]
    for comp in compilers:
        comp.set("meshdir", str(mesh_dir.resolve()))
        comp.set("texturedir", str(mesh_dir.resolve()))

    if sliding_friction is not None:
        fric_str = f"{sliding_friction:g}"
        for tag, comps in (("geom", 1), ("pair", 2)):
            for elem in tree.iter(tag):
                fric = elem.get("friction")
                if fric is not None:
                    vals = fric.split()
                    vals[: min(comps, len(vals))] = [fric_str] * min(comps, len(vals))
                    elem.set("friction", " ".join(vals))

    output_xml.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(tree).write(output_xml, encoding="utf-8", xml_declaration=True)
    return output_xml


def _parse_strict_yaml_bool(
    mapping: Mapping[str, Any],
    key: str,
    default: bool,
    *,
    context: str,
) -> bool:
    """Require a real YAML boolean (true/false), rejecting quoted strings such as 'false'."""
    if key not in mapping or mapping[key] is None:
        return default
    val = mapping[key]
    if not isinstance(val, bool):
        raise ValueError(
            f"{context}.{key} must be a strict YAML boolean (true/false), "
            f"got {val!r} ({type(val).__name__})"
        )
    return val


def _load_decoder_from_deploy_yaml(
    deploy_yaml: Path,
    *,
    enable_safety_guards: bool | None = None,
) -> tuple[ActionDecoderConfig, np.ndarray, np.ndarray, np.ndarray]:
    """Load ``ActionDecoderConfig`` faithfully from ``deploy.yaml``.

    When ``enable_safety_guards`` is ``None`` (default) or ``True``, safety flags
    honor the explicit YAML settings and match ``FlashMimicControllerCore.h``
    defaults when omitted (clamp=False, torque_guard=False, 88 Nm hip=True).
    Passing ``enable_safety_guards=False`` disables clamp and torque guard for an
    unguarded raw-policy baseline while preserving the YAML's torque-limit selector.
    """
    doc = yaml.safe_load(deploy_yaml.read_text(encoding="utf-8"))
    dec = doc["flashmimic_decoder"]
    raw_safe = dec.get("safety")
    if raw_safe is not None and not isinstance(raw_safe, Mapping):
        raise ValueError(
            f"flashmimic_decoder.safety must be a mapping, got {type(raw_safe).__name__}"
        )
    safe = raw_safe or {}
    yaml_clamp = _parse_strict_yaml_bool(
        safe, "enable_joint_limit_clamp", False, context="flashmimic_decoder.safety"
    )
    yaml_torque = _parse_strict_yaml_bool(
        safe, "enable_torque_guard", False, context="flashmimic_decoder.safety"
    )
    yaml_88nm = _parse_strict_yaml_bool(
        safe, "use_hw_88nm_hip_pitch_limit", True, context="flashmimic_decoder.safety"
    )
    cfg = ActionDecoderConfig(
        normalized_action_mode=str(dec["normalized_action_mode"]),
        normalized_action_gain=float(dec["normalized_action_gain"]),
        normalized_action_gain_max=(
            None if dec.get("normalized_action_gain_max") is None else float(dec["normalized_action_gain_max"])
        ),
        normalized_action_atanh_bound=(
            None
            if dec.get("normalized_action_atanh_bound") is None
            else float(dec["normalized_action_atanh_bound"])
        ),
        normalized_action_gain_max_gate=dec.get("normalized_action_gain_max_gate"),
        reference_velocity_feedforward=float(dec.get("reference_velocity_feedforward", 0.0)),
        action_clip_value=float(dec.get("action_clip_value", 20.0)),
        enable_joint_limit_clamp=False if enable_safety_guards is False else yaml_clamp,
        joint_limit_margin_rad=float(safe.get("joint_limit_margin_rad", 0.02)),
        enable_torque_guard=False if enable_safety_guards is False else yaml_torque,
        torque_guard_ratio=float(safe.get("torque_guard_ratio", 0.90)),
        use_hw_88nm_hip_pitch_limit=yaml_88nm,
        joint_pos_fault_tolerance_rad=float(
            safe.get("joint_pos_fault_tolerance_rad", DEFAULT_JOINT_POS_FAULT_TOLERANCE_RAD)
        ),
        max_consecutive_empty_intersection_steps=int(
            safe.get(
                "max_consecutive_empty_intersection_steps",
                DEFAULT_MAX_CONSECUTIVE_EMPTY_INTERSECTION_STEPS,
            )
        ),
    )
    kp_sdk = np.asarray(doc["stiffness"], dtype=np.float32)
    kd_sdk = np.asarray(doc["damping"], dtype=np.float32)
    def_pol = np.asarray(doc["default_joint_pos"], dtype=np.float32)
    def_sdk = def_pol[JOINT_TO_POLICY_ARR].copy()
    return cfg, def_sdk, kp_sdk, kd_sdk


def make_guarded_decoder_config(
    raw_cfg: ActionDecoderConfig,
    *,
    deploy_yaml: Path | None = None,
    force_regression_guards: bool = False,
) -> ActionDecoderConfig:
    """Resolve the safety-configured ActionDecoderConfig from ``deploy.yaml``.

    By default (``force_regression_guards=False``), faithfully honors the loaded
    YAML values (matching ``State_FlashMimic.cpp`` and ``FlashMimicControllerCore.h``
    omitted-key defaults) without overriding explicit ``false`` entries. Set
    ``force_regression_guards=True`` only for an explicit forced safety regression profile.
    """
    enable_clamp = raw_cfg.enable_joint_limit_clamp
    enable_torque = raw_cfg.enable_torque_guard
    use_88nm = raw_cfg.use_hw_88nm_hip_pitch_limit
    margin = raw_cfg.joint_limit_margin_rad
    ratio = raw_cfg.torque_guard_ratio
    if deploy_yaml is not None:
        doc = yaml.safe_load(deploy_yaml.read_text(encoding="utf-8"))
        raw_safe = (doc.get("flashmimic_decoder") or {}).get("safety")
        if raw_safe is not None and not isinstance(raw_safe, Mapping):
            raise ValueError(
                f"flashmimic_decoder.safety must be a mapping, got {type(raw_safe).__name__}"
            )
        safe = raw_safe or {}
        enable_clamp = _parse_strict_yaml_bool(
            safe, "enable_joint_limit_clamp", False, context="flashmimic_decoder.safety"
        )
        enable_torque = _parse_strict_yaml_bool(
            safe, "enable_torque_guard", False, context="flashmimic_decoder.safety"
        )
        use_88nm = _parse_strict_yaml_bool(
            safe, "use_hw_88nm_hip_pitch_limit", True, context="flashmimic_decoder.safety"
        )
        margin = float(safe.get("joint_limit_margin_rad", margin))
        ratio = float(safe.get("torque_guard_ratio", ratio))
    if force_regression_guards:
        enable_clamp = True
        enable_torque = True
        use_88nm = True
    return ActionDecoderConfig(
        normalized_action_mode=raw_cfg.normalized_action_mode,
        normalized_action_gain=raw_cfg.normalized_action_gain,
        normalized_action_gain_max=raw_cfg.normalized_action_gain_max,
        normalized_action_atanh_bound=raw_cfg.normalized_action_atanh_bound,
        normalized_action_gain_max_gate=raw_cfg.normalized_action_gain_max_gate,
        reference_velocity_feedforward=raw_cfg.reference_velocity_feedforward,
        action_clip_value=raw_cfg.action_clip_value,
        enable_joint_limit_clamp=enable_clamp,
        joint_limit_margin_rad=margin,
        enable_torque_guard=enable_torque,
        torque_guard_ratio=ratio,
        use_hw_88nm_hip_pitch_limit=use_88nm,
        joint_pos_fault_tolerance_rad=raw_cfg.joint_pos_fault_tolerance_rad,
        max_consecutive_empty_intersection_steps=raw_cfg.max_consecutive_empty_intersection_steps,
    )


def _verify_mujoco_model_contract(model: mujoco.MjModel, kp_sdk: np.ndarray, kd_sdk: np.ndarray) -> dict[str, Any]:
    """Verify native CPU MuJoCo XML matches SONIC 29-DoF actuator order, dt, kp/kd, and limits."""
    if abs(float(model.opt.timestep) - 0.005) > 1e-9:
        raise RuntimeError(f"Expected MuJoCo timestep=0.005, got {model.opt.timestep}")
    if model.nu != 29:
        raise RuntimeError(f"Expected 29 actuators, got {model.nu}")
    act_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(model.nu)]
    if tuple(act_names) != SONIC_JOINT_ORDER:
        raise RuntimeError(f"MuJoCo actuator order mismatch: {act_names}")

    xml_kp = np.asarray(model.actuator_gainprm[:, 0], dtype=np.float32)
    xml_kd = np.asarray(-model.actuator_biasprm[:, 2], dtype=np.float32)
    kp_err = float(np.max(np.abs(xml_kp - kp_sdk)))
    kd_err = float(np.max(np.abs(xml_kd - kd_sdk)))
    if kp_err > 1e-3 or kd_err > 1e-3:
        raise RuntimeError(f"deploy.yaml vs XML kp/kd mismatch: kp_err={kp_err}, kd_err={kd_err}")

    return {
        "mujoco_version": mujoco.__version__,
        "timestep_s": float(model.opt.timestep),
        "integrator": int(model.opt.integrator),
        "num_actuators": int(model.nu),
        "kp_max_diff_vs_yaml": kp_err,
        "kd_max_diff_vs_yaml": kd_err,
    }


def _create_ort_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def _write_telemetry_csv(csv_path: Path, rows: list[list[float]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    header = ["t"]
    for prefix, count in (
        ("q", 29),
        ("dq", 29),
        ("q_ref", 29),
        ("dq_ref", 29),
        ("tau_est", 29),
        ("imu_rpy", 3),
        ("imu_gyro", 3),
        ("action", 29),
    ):
        header.extend(f"{prefix}_{i}" for i in range(count))
    header.append("infer_ms")
    header.extend(f"ref_rpy_{i}" for i in range(3))

    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def run_single_clip_sim2sim(
    model: mujoco.MjModel,
    ort_session: ort.InferenceSession,
    decoder_cfg: ActionDecoderConfig,
    def_sdk: np.ndarray,
    kp_sdk: np.ndarray,
    kd_sdk: np.ndarray,
    *,
    bin_path: Path,
    npz_path: Path,
    telemetry_csv_path: Path,
    label: str,
    init_yaw_offset_deg: float = 0.0,
    push_step: int | None = None,
    push_delta_vel_world: tuple[float, float, float] | None = None,
    substeps: int = 4,
) -> dict[str, Any]:
    """Run one complete closed-loop rollout in native CPU MuJoCo using ONNXRuntime + FBM1 .bin."""
    assert_zero_trust_imports()
    pack = read_motion_pack_bin(bin_path)
    with np.load(npz_path, allow_pickle=False) as arc:
        root_pos_ref = np.asarray(arc["root_pos_ref"], dtype=np.float32)
        root_quat_ref = np.asarray(arc["root_quat_ref"], dtype=np.float32)
        root_lin_vel_ref = np.asarray(arc["root_lin_vel_ref"], dtype=np.float32)
        root_ang_vel_ref = np.asarray(arc["root_ang_vel_ref"], dtype=np.float32)
        q_ref_sdk_all = np.asarray(arc["q_ref_sdk"], dtype=np.float32)
        dq_ref_sdk_all = np.asarray(arc["dq_ref_sdk"], dtype=np.float32)

    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)

    pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    if pelvis_id < 0:
        raise RuntimeError("Pelvis body not found in MuJoCo model")

    # Apply optional arbitrary initial world yaw rotation to prove pure onboard IMU yaw alignment.
    yaw_rad = math.radians(init_yaw_offset_deg)
    q_yaw_rot = np.asarray([math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)], dtype=np.float32)

    q0_root_quat = quat_normalize(quat_mul(q_yaw_rot, root_quat_ref[0]))
    v0_lin_w = quat_apply(q_yaw_rot, root_lin_vel_ref[0])
    w0_ang_w = quat_apply(q_yaw_rot, root_ang_vel_ref[0])
    # MuJoCo freejoint qvel[3:6] is angular velocity in BODY (pelvis local) frame!
    w0_ang_b = quat_apply_inverse(q0_root_quat, w0_ang_w)

    # Match MotionCommand reset joint soft-limit clamp (within physical jnt_range).
    q0_joints = np.clip(q_ref_sdk_all[0], SONIC_JOINT_LIMIT_LOW_SDK, SONIC_JOINT_LIMIT_HIGH_SDK)
    data.qpos[0:3] = root_pos_ref[0]
    data.qpos[3:7] = q0_root_quat
    data.qpos[7:36] = q0_joints
    data.qvel[0:3] = v0_lin_w
    data.qvel[3:6] = w0_ang_b
    data.qvel[6:35] = dq_ref_sdk_all[0]
    data.ctrl[:] = q0_joints
    mujoco.mj_forward(model, data)

    obs_builder = FlashMimicObsBuilder(
        default_joint_pos_sdk=def_sdk,
        action_clip_value=decoder_cfg.action_clip_value,
        enable_yaw_alignment=True,
    )
    decoder = FlashMimicActionDecoder(
        decoder_cfg,
        default_joint_pos_sdk=def_sdk,
        kp_sdk=kp_sdk,
        kd_sdk=kd_sdk,
    )

    input_name = ort_session.get_inputs()[0].name
    output_name = ort_session.get_outputs()[0].name
    ctrl_dt = float(model.opt.timestep) * substeps

    num_frames = pack.num_frames
    last_u_clipped = np.zeros(29, dtype=np.float32)

    # Build initial frame-0 observation (backfills 10 history slots, locks IMU t=0 yaw alignment).
    pelvis_quat = np.asarray(data.qpos[3:7], dtype=np.float32)
    pelvis_ang_vel_b = np.asarray(data.qvel[3:6], dtype=np.float32)
    q_sdk = np.asarray(data.qpos[7:36], dtype=np.float32)
    dq_sdk = np.asarray(data.qvel[6:35], dtype=np.float32)

    obs = obs_builder.reset(
        pelvis_quat_wxyz=pelvis_quat,
        pelvis_ang_vel_b=pelvis_ang_vel_b,
        joint_pos_sdk=q_sdk,
        joint_vel_sdk=dq_sdk,
        ref_root_quat_wxyz=pack.root_quat_ref_wxyz[0],
        ref_joint_pos_policy=pack.q_ref_policy[0],
        goal_vec=pack.goal_vec[0],
        last_physical_action_policy=last_u_clipped,
    )

    csv_rows: list[list[float]] = []
    max_root_z_err = 0.0
    max_grav_z_err = 0.0
    terminated = False
    safety_fault = False
    safety_clamped_steps = 0
    empty_intersection_clamped_steps = 0
    empty_intersection_joints_seen: set[int] = set()
    termination_reason = "completed"
    completed_steps = 0
    push_impulse_ns: float | None = None
    total_mass = float(np.sum(model.body_mass))

    for step in range(num_frames):
        # 1. ONNX inference (single-threaded CPU)
        t0 = time.perf_counter()
        ort_out = ort_session.run([output_name], {input_name: obs.reshape(1, ACTOR_OBS_DIM)})[0]
        infer_ms = (time.perf_counter() - t0) * 1000.0
        norm_action = np.asarray(ort_out[0], dtype=np.float32)

        # 2. Action decode (reference_residual + soft-knee + VFF + clip +-20 + optional safety guard)
        try:
            decoded = decoder.decode(
                norm_action,
                obs_1749=obs,
                current_joint_pos_sdk=q_sdk,
                current_joint_vel_sdk=dq_sdk,
            )
        except ValueError as exc:
            terminated = True
            safety_fault = True
            termination_reason = f"safety_guard_fault ({exc})"
            break
        if decoded.safety_clamped:
            safety_clamped_steps += 1
        if decoded.empty_intersection_clamped:
            empty_intersection_clamped_steps += 1
            empty_intersection_joints_seen.update(decoded.empty_intersection_joints)
        last_u_clipped = decoded.clipped_physical_action_policy

        # 3. Record 50 Hz telemetry BEFORE physics step (matches State_FlashMimic RT loop).
        tau_est = estimate_pd_torque_sdk(
            decoded.joint_pos_target_sdk, q_sdk, dq_sdk, kp_sdk=kp_sdk, kd_sdk=kd_sdk
        )
        # Yaw-aligned reference orientation in robot world frame for true roll/pitch RPY comparison
        ref_quat_aligned = quat_mul(obs_builder.q_align, pack.root_quat_ref_wxyz[step])
        imu_rpy = quat_to_rpy_xyz(pelvis_quat)
        ref_rpy = quat_to_rpy_xyz(ref_quat_aligned)

        row: list[float] = [round(step * ctrl_dt, 6)]
        row.extend(float(v) for v in q_sdk)
        row.extend(float(v) for v in dq_sdk)
        row.extend(float(v) for v in q_ref_sdk_all[step])
        row.extend(float(v) for v in dq_ref_sdk_all[step])
        row.extend(float(v) for v in tau_est)
        row.extend(float(v) for v in imu_rpy)
        row.extend(float(v) for v in pelvis_ang_vel_b)
        row.extend(float(v) for v in norm_action)
        row.append(round(infer_ms, 5))
        row.extend(float(v) for v in ref_rpy)
        csv_rows.append(row)

        # 4. Optional instantaneous external push perturbation
        if push_step is not None and push_delta_vel_world is not None and step == push_step:
            dv = np.asarray(push_delta_vel_world, dtype=np.float64)
            data.qvel[0:3] += dv
            push_impulse_ns = round(float(total_mass * np.linalg.norm(dv)), 2)

        # 5. Native CPU MuJoCo physics step (4 substeps @ dt=0.005 -> 50 Hz)
        data.ctrl[:] = decoded.joint_pos_target_sdk
        for _ in range(substeps):
            mujoco.mj_step(model, data)

        completed_steps = step + 1

        # 6. Check SuperMimic termination criteria on post-step state against current frame (matches env step order)
        pelvis_pos = np.asarray(data.qpos[0:3], dtype=np.float32)
        pelvis_quat = quat_normalize(np.asarray(data.qpos[3:7], dtype=np.float32))
        pelvis_ang_vel_b = np.asarray(data.qvel[3:6], dtype=np.float32)
        q_sdk = np.asarray(data.qpos[7:36], dtype=np.float32)
        dq_sdk = np.asarray(data.qvel[6:35], dtype=np.float32)

        # Check finite state
        if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
            terminated = True
            termination_reason = "non_finite_state"
            break

        z_err = abs(float(root_pos_ref[step, 2] - pelvis_pos[2]))
        down = np.asarray([0.0, 0.0, -1.0], dtype=np.float32)
        g_ref_z = float(quat_apply_inverse(root_quat_ref[step], down)[2])
        g_rob_z = float(quat_apply_inverse(pelvis_quat, down)[2])
        grav_err = abs(g_ref_z - g_rob_z)
        max_root_z_err = max(max_root_z_err, z_err)
        max_grav_z_err = max(max_grav_z_err, grav_err)

        if z_err > ROOT_Z_FAIL_M:
            terminated = True
            termination_reason = f"supermimic_root_z ({z_err:.3f}m > {ROOT_Z_FAIL_M}m)"
            break
        if grav_err > GRAVITY_Z_FAIL:
            terminated = True
            termination_reason = f"supermimic_gravity_z ({grav_err:.3f} > {GRAVITY_Z_FAIL})"
            break

        # 7. Advance reference frame and update 1749D observation for next step
        next_frame = min(step + 1, num_frames - 1)
        obs = obs_builder.update(
            pelvis_quat_wxyz=pelvis_quat,
            pelvis_ang_vel_b=pelvis_ang_vel_b,
            joint_pos_sdk=q_sdk,
            joint_vel_sdk=dq_sdk,
            last_physical_action_policy=last_u_clipped,
            ref_root_quat_wxyz=pack.root_quat_ref_wxyz[next_frame],
            ref_joint_pos_policy=pack.q_ref_policy[next_frame],
            goal_vec=pack.goal_vec[next_frame],
        )

    if csv_rows:
        _write_telemetry_csv(telemetry_csv_path, csv_rows)
        log_data = load_telemetry_csv(telemetry_csv_path)
        push_t = (push_step * ctrl_dt) if push_step is not None else None
        analysis = analyze_telemetry(log_data, push_time_s=push_t, label=label)
        telem_sha = sha256_file(telemetry_csv_path)
    else:
        analysis = {}
        telem_sha = None

    return {
        "label": label,
        "bin_file": bin_path.name,
        "init_yaw_offset_deg": init_yaw_offset_deg,
        "safety_guards_enabled": bool(decoder_cfg.enable_joint_limit_clamp or decoder_cfg.enable_torque_guard),
        "use_hw_88nm_hip_pitch_limit": bool(decoder_cfg.use_hw_88nm_hip_pitch_limit),
        "safety_clamped_steps": safety_clamped_steps,
        "empty_intersection_clamped_steps": empty_intersection_clamped_steps,
        "max_consecutive_empty_intersection_steps": int(
            decoder.max_consecutive_empty_intersection_steps_seen
        ),
        "empty_intersection_joints": sorted(empty_intersection_joints_seen),
        "safety_fault": safety_fault,
        "completed_steps": completed_steps,
        "total_steps": num_frames,
        "completed_full_clip": (not terminated) and (completed_steps == num_frames),
        "terminated": terminated,
        "termination_reason": termination_reason,
        "max_root_z_err_m": round(max_root_z_err, 4),
        "max_gravity_z_err": round(max_grav_z_err, 4),
        "push_impulse_ns": push_impulse_ns,
        "push_delta_vel_world": list(push_delta_vel_world) if push_delta_vel_world is not None else None,
        "telemetry_csv": str(telemetry_csv_path) if telem_sha is not None else None,
        "telemetry_csv_sha256": telem_sha,
        "analysis": analysis,
    }


def benchmark_single_thread_onnx_latency(
    onnx_path: Path,
    *,
    warmup: int = 100,
    iters: int = 2000,
) -> dict[str, Any]:
    """Gate 4a: Single-threaded CPU ONNXRuntime latency benchmark (mean/P50/P95/P99/max ms)."""
    assert_zero_trust_imports()
    sess = _create_ort_session(onnx_path)
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    rng = np.random.default_rng(514)
    sample = rng.standard_normal((1, ACTOR_OBS_DIM), dtype=np.float32)
    for _ in range(warmup):
        sess.run([out_name], {in_name: sample})

    times_ms = np.empty(iters, dtype=np.float64)
    for i in range(iters):
        t0 = time.perf_counter()
        sess.run([out_name], {in_name: sample})
        times_ms[i] = (time.perf_counter() - t0) * 1000.0

    p99 = float(np.percentile(times_ms, 99))
    return {
        "onnx_path": str(onnx_path),
        "onnx_sha256": sha256_file(onnx_path),
        "onnxruntime_version": ort.__version__,
        "providers": sess.get_providers(),
        "intra_op_num_threads": 1,
        "inter_op_num_threads": 1,
        "cpu_platform": platform.processor() or platform.machine(),
        "warmup_iters": warmup,
        "bench_iters": iters,
        "mean_ms": round(float(np.mean(times_ms)), 4),
        "std_ms": round(float(np.std(times_ms)), 4),
        "p50_ms": round(float(np.percentile(times_ms, 50)), 4),
        "p95_ms": round(float(np.percentile(times_ms, 95)), 4),
        "p99_ms": round(p99, 4),
        "max_ms": round(float(np.max(times_ms)), 4),
        "control_budget_ms": 20.0,
        "budget_headroom_x": round(20.0 / max(p99, 1e-6), 2),
        "gate4_latency_pass": p99 < 20.0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-dir", type=Path, required=True, help="Exported policy bundle dir (exported/policy.onnx + params/deploy.yaml)")
    parser.add_argument("--motion-dir", type=Path, required=True, help="Exported motion pack dir (manifest.json + *.bin + *.npz)")
    parser.add_argument(
        "--scene-xml",
        type=Path,
        default=_default_scene_xml(),
        help="Path to scene_flashmimic.xml (defaults to the bundled package asset)",
    )
    parser.add_argument(
        "--mesh-dir",
        type=Path,
        default=None,
        help="Path to Unitree G1 29-DoF STL mesh directory (or set FLASHMIMIC_G1_MESH_DIR)",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for Sim2Sim telemetry & summary")
    parser.add_argument("--sliding-friction", type=float, default=1.0, help="Sliding friction coefficient (default: 1.0)")
    parser.add_argument("--push-dv", type=float, default=0.50, help="Instantaneous pelvis push delta-v in m/s (default: 0.50)")
    parser.add_argument("--push-clip", type=str, default="01_walk_turn_steady", help="Clip name for yaw-offset & 3-dir push tests")
    parser.add_argument("--latency-iters", type=int, default=2000, help="Single-thread ONNX benchmark iterations")
    parser.add_argument(
        "--safety-guard-mode",
        choices=("both", "configured-only", "guarded-only", "raw-only"),
        default="both",
        help=(
            "Verify raw policy + exact configured deploy.yaml chain ('both', default), "
            "only the faithful deploy.yaml chain ('configured-only'), "
            "forced all-on safety regression profile ('guarded-only'), or unguarded raw policy ('raw-only')"
        ),
    )
    parser.add_argument(
        "--force-safety-regression",
        action="store_true",
        help=(
            "Force enable_joint_limit_clamp=True, enable_torque_guard=True, and "
            "use_hw_88nm_hip_pitch_limit=True in the regression check pass (reported separately from deploy.yaml)"
        ),
    )
    args = parser.parse_args(argv)

    if args.force_safety_regression and args.safety_guard_mode in ("configured-only", "raw-only"):
        parser.error(
            f"--force-safety-regression cannot be combined with "
            f"--safety-guard-mode {args.safety_guard_mode}; use 'both' or 'guarded-only'."
        )

    if args.mesh_dir is None:
        env_mesh = os.environ.get("FLASHMIMIC_G1_MESH_DIR")
        if env_mesh:
            args.mesh_dir = Path(env_mesh)
        else:
            parser.error("Provide --mesh-dir or set FLASHMIMIC_G1_MESH_DIR to the G1 STL mesh directory.")

    assert_zero_trust_imports()
    policy_dir = args.policy_dir.resolve()
    motion_dir = args.motion_dir.resolve()
    out_dir = args.output_dir.resolve()
    telem_dir = out_dir / "telemetry"

    policy_onnx = policy_dir / "exported" / "policy.onnx"
    deploy_yaml = policy_dir / "params" / "deploy.yaml"

    try:
        manifest = json.loads((motion_dir / "manifest.json").read_text(encoding="utf-8"))
        configured_decoder_cfg, def_sdk, kp_sdk, kd_sdk = _load_decoder_from_deploy_yaml(deploy_yaml)
        raw_decoder_cfg, _, _, _ = _load_decoder_from_deploy_yaml(
            deploy_yaml, enable_safety_guards=False
        )
        force_regression = bool(args.force_safety_regression or args.safety_guard_mode == "guarded-only")
        if args.safety_guard_mode == "configured-only":
            decoder_cfg = configured_decoder_cfg
            executed_safety_cfg: ActionDecoderConfig | None = configured_decoder_cfg
        elif args.safety_guard_mode == "guarded-only":
            safety_check_cfg = make_guarded_decoder_config(
                configured_decoder_cfg,
                deploy_yaml=deploy_yaml,
                force_regression_guards=True,
            )
            decoder_cfg = safety_check_cfg
            executed_safety_cfg = safety_check_cfg
        elif args.safety_guard_mode == "both":
            safety_check_cfg = make_guarded_decoder_config(
                configured_decoder_cfg,
                deploy_yaml=deploy_yaml,
                force_regression_guards=force_regression,
            )
            decoder_cfg = raw_decoder_cfg
            executed_safety_cfg = safety_check_cfg
        else:  # raw-only
            decoder_cfg = raw_decoder_cfg
            executed_safety_cfg = None

        ort_session = _create_ort_session(policy_onnx)
        verified_future_offsets = verify_motion_pack_lookahead(
            policy_dir,
            manifest,
            ort_session=ort_session,
            motion_dir=motion_dir,
            policy_onnx=policy_onnx,
        )

        with tempfile.TemporaryDirectory(prefix="flashmimic_mj_") as tmp:
            expanded_xml = build_native_scene_xml(
                args.scene_xml,
                args.mesh_dir,
                Path(tmp) / "scene_native.xml",
                sliding_friction=args.sliding_friction,
            )
            model = mujoco.MjModel.from_xml_path(str(expanded_xml))

        mj_contract = _verify_mujoco_model_contract(model, kp_sdk, kd_sdk)
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: Sim2Sim pre-rollout contract check failed: {exc}", file=sys.stderr)
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)
    telem_dir.mkdir(parents=True, exist_ok=True)

    # Gate 3a: Run all curated clips in native CPU MuJoCo
    clip_results: list[dict[str, Any]] = []
    push_target_entry: dict[str, Any] | None = None
    for entry in manifest["clips"]:
        name = entry["name"]
        if name == args.push_clip:
            push_target_entry = entry
        res = run_single_clip_sim2sim(
            model,
            ort_session,
            decoder_cfg,
            def_sdk,
            kp_sdk,
            kd_sdk,
            bin_path=motion_dir / entry["bin_file"],
            npz_path=motion_dir / entry["npz_file"],
            telemetry_csv_path=telem_dir / f"{name}.csv",
            label=name,
        )
        clip_results.append(res)
        tr = res["analysis"]["tracking"]
        se = res["analysis"]["safety_envelope"]
        sp = res["analysis"]["spectral_psd"]
        print(
            f"[Gate3] {name:28s} pass={res['completed_full_clip']} "
            f"steps={res['completed_steps']:4d}/{res['total_steps']:4d} "
            f"qRMSE={tr['joint_pos_rmse_rad']:.4f}rad rpRMSE={tr['imu_rp_rmse_deg']:.2f}deg "
            f"tauM12={se['peak_torque_pct_model12']:5.1f}% tauHW={se['peak_torque_pct_g1_hw_88nm']:5.1f}% "
            f"dqMax={se['peak_joint_vel_rad_s']:5.2f} actAcc>10Hz={sp['action_acc']['gt_10hz_pct']:5.2f}% "
            f"reason={res['termination_reason']}",
            flush=True,
        )

    if push_target_entry is None:
        push_target_entry = manifest["clips"][0]

    # Gate 3b: Arbitrary initial heading yaw invariance (+73 deg) without mocap
    yaw_res = run_single_clip_sim2sim(
        model,
        ort_session,
        decoder_cfg,
        def_sdk,
        kp_sdk,
        kd_sdk,
        bin_path=motion_dir / push_target_entry["bin_file"],
        npz_path=motion_dir / push_target_entry["npz_file"],
        telemetry_csv_path=telem_dir / f"{push_target_entry['name']}_yaw73.csv",
        label=f"{push_target_entry['name']}_yaw73",
        init_yaw_offset_deg=73.0,
    )
    print(
        f"[Gate3-YawAlign+73deg] pass={yaw_res['completed_full_clip']} "
        f"steps={yaw_res['completed_steps']}/{yaw_res['total_steps']} "
        f"qRMSE={yaw_res['analysis']['tracking']['joint_pos_rmse_rad']:.4f}rad",
        flush=True,
    )

    # Gate 3c: 3-direction external impulse push recovery (+X forward, -X backward, +Y lateral)
    dv = float(args.push_dv)
    push_specs = [
        ("push_forward_posX", (dv, 0.0, 0.0)),
        ("push_backward_negX", (-dv, 0.0, 0.0)),
        ("push_lateral_posY", (0.0, dv, 0.0)),
    ]
    push_results: list[dict[str, Any]] = []
    for pname, dvec in push_specs:
        pres = run_single_clip_sim2sim(
            model,
            ort_session,
            decoder_cfg,
            def_sdk,
            kp_sdk,
            kd_sdk,
            bin_path=motion_dir / push_target_entry["bin_file"],
            npz_path=motion_dir / push_target_entry["npz_file"],
            telemetry_csv_path=telem_dir / f"{push_target_entry['name']}_{pname}.csv",
            label=f"{push_target_entry['name']}_{pname}",
            push_step=100,  # t = 2.0 s
            push_delta_vel_world=dvec,
        )
        push_results.append(pres)
        pr = pres["analysis"].get("push_recovery", {})
        print(
            f"[Gate3-Push] {pname:20s} pass={pres['completed_full_clip']} "
            f"impulse={pres['push_impulse_ns']}N*s t_recover={pr.get('t_recover_s')}s "
            f"peakTiltErr={pr.get('peak_rp_err_deg')}deg "
            f"tauM12={pres['analysis']['safety_envelope']['peak_torque_pct_model12']:.1f}%",
            flush=True,
        )

    # Gate 3d: Faithful deploy.yaml safety-chain verification (or opt-in forced regression profile)
    safety_guard_results: list[dict[str, Any]] = []
    if args.safety_guard_mode == "both":
        assert executed_safety_cfg is not None
        for entry in manifest["clips"]:
            name = entry["name"]
            sres = run_single_clip_sim2sim(
                model,
                ort_session,
                executed_safety_cfg,
                def_sdk,
                kp_sdk,
                kd_sdk,
                bin_path=motion_dir / entry["bin_file"],
                npz_path=motion_dir / entry["npz_file"],
                telemetry_csv_path=telem_dir / f"{name}_safety_guard.csv",
                label=f"{name}_safety_guard",
            )
            safety_guard_results.append(sres)
            print(
                f"[Gate3-SafetyGuard] {name:28s} pass={sres['completed_full_clip']} "
                f"steps={sres['completed_steps']:4d}/{sres['total_steps']:4d} "
                f"clamped={sres['safety_clamped_steps']} "
                f"empty_clamped={sres['empty_intersection_clamped_steps']} "
                f"fault={sres['safety_fault']} "
                f"reason={sres['termination_reason']}",
                flush=True,
            )
    elif args.safety_guard_mode in ("configured-only", "guarded-only"):
        safety_guard_results = list(clip_results)

    # Gate 4a: Single-thread CPU ONNX latency benchmark
    latency = benchmark_single_thread_onnx_latency(policy_onnx, iters=args.latency_iters)
    print(
        f"[Gate4-Latency] mean={latency['mean_ms']:.3f}ms p95={latency['p95_ms']:.3f}ms "
        f"p99={latency['p99_ms']:.3f}ms max={latency['max_ms']:.3f}ms (budget 20ms, "
        f"headroom {latency['budget_headroom_x']}x)",
        flush=True,
    )

    assert_zero_trust_imports()

    all_clips_passed = all(r["completed_full_clip"] for r in clip_results)
    all_pushes_passed = all(r["completed_full_clip"] for r in push_results)
    safety_pass_executed = executed_safety_cfg is not None and len(safety_guard_results) > 0
    gate3_safety_guard_status = "executed" if safety_pass_executed else "skipped"
    all_safety_guard_passed: bool | None = (
        all(r["completed_full_clip"] and not r["safety_fault"] for r in safety_guard_results)
        if safety_pass_executed
        else None
    )
    configured_safety_flags = {
        "enable_joint_limit_clamp": configured_decoder_cfg.enable_joint_limit_clamp,
        "enable_torque_guard": configured_decoder_cfg.enable_torque_guard,
        "use_hw_88nm_hip_pitch_limit": configured_decoder_cfg.use_hw_88nm_hip_pitch_limit,
    }
    primary_pass_flags = {
        "enable_joint_limit_clamp": decoder_cfg.enable_joint_limit_clamp,
        "enable_torque_guard": decoder_cfg.enable_torque_guard,
        "use_hw_88nm_hip_pitch_limit": decoder_cfg.use_hw_88nm_hip_pitch_limit,
    }
    verified_safety_pass_profile: dict[str, Any] | None = (
        {
            "enable_joint_limit_clamp": executed_safety_cfg.enable_joint_limit_clamp,
            "enable_torque_guard": executed_safety_cfg.enable_torque_guard,
            "use_hw_88nm_hip_pitch_limit": executed_safety_cfg.use_hw_88nm_hip_pitch_limit,
            "forced_regression_override": force_regression,
            "mode": args.safety_guard_mode,
        }
        if safety_pass_executed and executed_safety_cfg is not None
        else None
    )
    summary = {
        "schema": "flashmimic.sim2sim_verify.v1",
        "zero_trust_verified_no_forbidden_imports": True,
        "forbidden_modules_checked": list(_FORBIDDEN_MODULES),
        "mujoco_contract": mj_contract,
        "future_frame_offsets": verified_future_offsets,
        "sliding_friction": args.sliding_friction,
        "safety_guard_mode": args.safety_guard_mode,
        "configured_deploy_yaml_safety": configured_safety_flags,
        "primary_pass_safety_profile": primary_pass_flags,
        "verified_safety_pass_profile": verified_safety_pass_profile,
        "policy_onnx_sha256": sha256_file(policy_onnx),
        "deploy_yaml_sha256": sha256_file(deploy_yaml),
        "motion_manifest_sha256": sha256_file(motion_dir / "manifest.json"),
        "gate3_clips_all_pass": all_clips_passed,
        "gate3_yaw73_pass": yaw_res["completed_full_clip"],
        "gate3_push3dir_all_pass": all_pushes_passed,
        "gate3_safety_guard_status": gate3_safety_guard_status,
        "gate3_safety_guard_all_pass": all_safety_guard_passed,
        "gate4_latency_pass": latency["gate4_latency_pass"],
        "clips": clip_results,
        "safety_guard_clips": safety_guard_results,
        "yaw_invariance_test": yaw_res,
        "push_recovery_tests": push_results,
        "latency_benchmark": latency,
    }
    summary_path = out_dir / "sim2sim_results.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {summary_path}")
    safety_gate_ok = True if not safety_pass_executed else bool(all_safety_guard_passed)
    return (
        0
        if (
            all_clips_passed
            and yaw_res["completed_full_clip"]
            and all_pushes_passed
            and safety_gate_ok
            and latency["gate4_latency_pass"]
        )
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
