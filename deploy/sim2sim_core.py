"""Shared zero-trust native CPU MuJoCo Sim2Sim stepping core for FlashMimic.

HARD ZERO-TRUST INVARIANT:
  This module MUST NOT import ``torch``, ``unilab``, ``unisim``, ``mjwarp``,
  ``mujoco_warp``, or ``warp``. Both ``deploy/sim2sim_mujoco.py`` (offline
  verification) and ``deploy/sim2sim_viser.py`` (interactive browser viewer)
  execute through ``Sim2SimRolloutSession`` in this module so physics stepping,
  observation assembly, ONNX inference, action decoding, and safety guards can
  never drift.
"""

from __future__ import annotations

from collections.abc import Mapping
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import warnings
import xml.etree.ElementTree as ET
from typing import Any

import mujoco
import numpy as np
import onnxruntime as ort
import yaml

FORBIDDEN_MODULES: tuple[str, ...] = (
    "torch",
    "unilab",
    "unisim",
    "mjwarp",
    "mujoco_warp",
    "warp",
)

ROOT_Z_FAIL_M = 0.25
GRAVITY_Z_FAIL = 0.80


def assert_zero_trust_imports(extra_forbidden: tuple[str, ...] = ()) -> None:
    """Fail immediately if any training/GPU framework module is loaded."""
    checked = FORBIDDEN_MODULES + tuple(extra_forbidden)
    leaked = [m for m in checked if m in sys.modules]
    if leaked:
        raise RuntimeError(f"Zero-trust Sim2Sim violation: forbidden modules loaded: {leaked}")


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from flashmimic_contract import (  # noqa: E402
    ACTOR_OBS_DIM,
    ActionDecoderConfig,
    DEFAULT_JOINT_POS_FAULT_TOLERANCE_RAD,
    DEFAULT_MAX_CONSECUTIVE_EMPTY_INTERSECTION_STEPS,
    DecodedAction,
    FlashMimicActionDecoder,
    FlashMimicObsBuilder,
    G1_HW_TORQUE_REVISION,
    JOINT_TO_POLICY_ARR,
    BinaryMotionPack,
    POLICY_TO_JOINT_ARR,
    SONIC_JOINT_LIMIT_HIGH_SDK,
    SONIC_JOINT_LIMIT_LOW_SDK,
    SONIC_JOINT_ORDER,
    _assert_all_numbers_finite,
    _validate_future_frame_offsets,
    compute_supermimic_goal_sequence,
    estimate_pd_torque_sdk,
    quat_apply,
    quat_apply_inverse,
    quat_mul,
    quat_normalize,
    quat_to_rpy_xyz,
    read_motion_pack_bin,
    validate_imu_and_orientation,
)


def default_scene_xml(
    *,
    repo_root: Path | None = None,
    script_dir: Path | None = None,
) -> Path:
    """Locate bundled scene_flashmimic.xml in source checkouts and installed wheels."""
    rr = REPO_ROOT if repo_root is None else repo_root
    sd = SCRIPT_DIR if script_dir is None else script_dir
    candidates = (
        rr / "src/flashmimic/assets/g1/scene_flashmimic.xml",
        sd.parent / "assets/g1/scene_flashmimic.xml",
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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


MESH_FREE_NOTICE = (
    "[sim2sim] Running mesh-free using MJCF primitive geometry (identical physics); "
    "pass --mesh-dir /path/to/g1_meshes for STL visuals."
)


def resolve_mesh_dir(
    mesh_dir: Path | str | None = None,
    *,
    env_var: str = "FLASHMIMIC_G1_MESH_DIR",
    marker: str = "pelvis.STL",
) -> Path | None:
    """Resolve an optional G1 STL mesh directory without importing training frameworks.

    Normalizes empty/whitespace ``mesh_dir`` and environment variables to ``None``, then
    checks standard local cache paths for ``marker`` via pure filesystem calls.
    """
    if isinstance(mesh_dir, str):
        raw = mesh_dir.strip()
        if raw:
            return Path(raw).expanduser()
    elif isinstance(mesh_dir, Path):
        if str(mesh_dir).strip():
            return mesh_dir.expanduser()

    env_val = os.environ.get(env_var, "").strip()
    if env_val:
        return Path(env_val).expanduser()

    xdg_cache = Path(os.environ.get("XDG_CACHE_HOME", "").strip() or (Path.home() / ".cache"))
    candidates = (
        xdg_cache / "flashmimic" / "g1_meshes",
        Path.home() / ".cache" / "flashmimic" / "g1_meshes",
        xdg_cache / "unilab" / "assets" / "robots" / "g1" / "assets",
        Path.home() / ".cache" / "unilab" / "assets" / "robots" / "g1" / "assets",
    )
    for cand in candidates:
        if (cand / marker).is_file():
            return cand
    return None


def _strip_missing_meshes(tree: ET.Element) -> bool:
    """Strip ``<mesh>`` assets and visual mesh geoms so MuJoCo compiles mesh-free with identical physics."""
    stripped = False
    for asset in list(tree.findall("asset")):
        for child in list(asset):
            if child.tag == "mesh":
                asset.remove(child)
                stripped = True
    if not stripped:
        return False

    for parent in tree.iter():
        for child in list(parent):
            if child.tag == "geom" and (child.get("mesh") is not None or child.get("type") == "mesh"):
                if parent.tag == "default":
                    child.set("type", "sphere")
                    child.set("size", "0.001")
                    child.attrib.pop("mesh", None)
                else:
                    parent.remove(child)
    return True


def build_native_scene_xml(
    scene_xml: Path,
    mesh_dir: Path | str | None,
    output_xml: Path,
    *,
    sliding_friction: float = 1.0,
) -> Path:
    """Expand MJCF includes with explicit meshdir (or mesh-free primitive fallback) and sliding friction."""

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

    norm_mesh_dir: Path | None = None
    if isinstance(mesh_dir, str):
        if mesh_dir.strip():
            norm_mesh_dir = Path(mesh_dir.strip()).expanduser()
    elif isinstance(mesh_dir, Path):
        if str(mesh_dir).strip():
            norm_mesh_dir = mesh_dir.expanduser()

    tree = _expand(scene_xml)
    if norm_mesh_dir is not None:
        compilers = list(tree.iter("compiler"))
        if not compilers:
            compilers = [ET.SubElement(tree, "compiler")]
        resolved_mesh = str(norm_mesh_dir.resolve())
        for comp in compilers:
            comp.set("meshdir", resolved_mesh)
            comp.set("texturedir", resolved_mesh)
    else:
        meshes = [m for m in tree.iter("mesh") if m.get("file")]
        if meshes:
            comp = next(iter(tree.iter("compiler")), None)
            rel_dir = Path(comp.get("meshdir", "")) if comp is not None else Path()
            first_mesh = scene_xml.resolve().parent / rel_dir / str(meshes[0].get("file"))
            if not first_mesh.is_file() and _strip_missing_meshes(tree):
                print(MESH_FREE_NOTICE, file=sys.stderr, flush=True)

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


def parse_strict_yaml_bool(
    mapping: Mapping[str, Any],
    key: str,
    default: bool,
    *,
    context: str,
) -> bool:
    """Require a real YAML boolean (true/false); default ONLY when absent, rejecting explicit null."""
    if key not in mapping:
        return default
    val = mapping[key]
    if not isinstance(val, bool):
        raise ValueError(
            f"{context}.{key} must be a strict YAML boolean (true/false), "
            f"got {val!r} ({type(val).__name__})"
        )
    return val


def extract_safety_mapping(dec: Mapping[str, Any]) -> tuple[Mapping[str, Any], bool]:
    """Return ``(safety_mapping, safety_section_missing)`` matching ``State_FlashMimic.cpp``."""
    if "safety" not in dec or dec["safety"] is None:
        return {}, True
    raw_safe = dec["safety"]
    if not isinstance(raw_safe, Mapping):
        raise ValueError(
            f"flashmimic_decoder.safety must be a mapping or null, got {raw_safe!r} ({type(raw_safe).__name__})"
        )
    return raw_safe, False


def _parse_action_scale_policy(
    doc: Mapping[str, Any],
    dec: Mapping[str, Any],
) -> tuple[float, ...] | None:
    """Parse 29-DoF policy-order action scales matching C++ ``State_FlashMimic.cpp``.

    Precedence:
      1. ``actions.JointPositionAction.scale`` (29-element sequence in policy order, matching C++)
      2. ``flashmimic_decoder.sonic_action_scale_by_joint`` (29-entry SDK joint-name mapping)
    """
    actions = doc.get("actions")
    if isinstance(actions, Mapping) and isinstance(actions.get("JointPositionAction"), Mapping):
        raw_scale = actions["JointPositionAction"].get("scale")
        if raw_scale is not None:
            if not isinstance(raw_scale, (list, tuple)) or len(raw_scale) != 29:
                raise ValueError("actions.JointPositionAction.scale must be a 29-element float sequence")
            return tuple(
                _parse_positive_float(val, context=f"actions.JointPositionAction.scale[{idx}]")
                for idx, val in enumerate(raw_scale)
            )
    by_joint = dec.get("sonic_action_scale_by_joint")
    if by_joint is not None:
        if not isinstance(by_joint, Mapping):
            raise ValueError("flashmimic_decoder.sonic_action_scale_by_joint must be a mapping")
        missing = [name for name in SONIC_JOINT_ORDER if name not in by_joint]
        if missing:
            raise ValueError(
                f"flashmimic_decoder.sonic_action_scale_by_joint missing joint(s): {missing[:5]}"
            )
        sdk_scales = np.asarray(
            [
                _parse_positive_float(by_joint[name], context=f"sonic_action_scale_by_joint.{name}")
                for name in SONIC_JOINT_ORDER
            ],
            dtype=np.float32,
        )
        pol_scales = sdk_scales[POLICY_TO_JOINT_ARR]
        return tuple(float(v) for v in pol_scales)
    return None


def _parse_bad_orientation_limit(safe: Mapping[str, Any], default: float | None = 1.0) -> float:
    if "bad_orientation_limit_rad" not in safe:
        return 0.0 if (default is None or float(default) <= 0.0) else float(default)
    val = safe["bad_orientation_limit_rad"]
    if val is None:
        return 0.0
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f"flashmimic_decoder.safety.bad_orientation_limit_rad must be finite or null, got {val!r}")
    fv = float(val)
    return 0.0 if fv <= 0.0 else fv


def _parse_positive_float(val: Any, *, context: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) <= 0.0:
        raise ValueError(f"{context} must be finite and > 0, got {val!r}")
    return float(val)


def load_decoder_from_deploy_yaml(
    deploy_yaml: Path,
    *,
    enable_safety_guards: bool | None = None,
) -> tuple[ActionDecoderConfig, np.ndarray, np.ndarray, np.ndarray]:
    """Load ``ActionDecoderConfig`` faithfully from ``deploy.yaml`` using standard ``yaml.safe_load``."""
    doc = yaml.safe_load(deploy_yaml.read_text(encoding="utf-8"))
    if not isinstance(doc, Mapping):
        raise ValueError(f"deploy.yaml must be a YAML mapping: {deploy_yaml}")
    dec = doc["flashmimic_decoder"]
    _assert_all_numbers_finite(dec, context="flashmimic_decoder")
    safe, safety_missing = extract_safety_mapping(dec)
    if safety_missing:
        # Match State_FlashMimic.cpp & --verify-deploy-yaml: omitted safety: section falls back
        # to safe Unitree G1 Rev 1.0 Mode 5 defaults (clamp=ON, torque_guard=ON@0.90, ori=1.0 rad).
        yaml_clamp = True
        yaml_torque = True
        yaml_88nm = True
        yaml_sim_m12 = False
    else:
        yaml_clamp = parse_strict_yaml_bool(
            safe, "enable_joint_limit_clamp", False, context="flashmimic_decoder.safety"
        )
        yaml_torque = parse_strict_yaml_bool(
            safe, "enable_torque_guard", False, context="flashmimic_decoder.safety"
        )
        yaml_88nm = parse_strict_yaml_bool(
            safe, "use_hw_88nm_hip_pitch_limit", True, context="flashmimic_decoder.safety"
        )
        yaml_sim_m12 = parse_strict_yaml_bool(
            safe, "use_sim_mode12_torque_profile", False, context="flashmimic_decoder.safety"
        )

    def _opt_array_29(key: str, *, require_positive: bool = False) -> tuple[float, ...] | None:
        if key not in safe or safe[key] is None:
            return None
        raw_vals = safe[key]
        if not isinstance(raw_vals, (list, tuple)) or len(raw_vals) != 29:
            raise ValueError(f"flashmimic_decoder.safety.{key} must be a 29-element float sequence")
        parsed: list[float] = []
        for idx, val in enumerate(raw_vals):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"flashmimic_decoder.safety.{key}[{idx}] must be a finite number, got {val!r}")
            fval = float(val)
            if require_positive and fval <= 0.0:
                raise ValueError(f"flashmimic_decoder.safety.{key}[{idx}] must be > 0, got {fval!r}")
            parsed.append(fval)
        return tuple(parsed)

    yaml_jlo = _opt_array_29("joint_limit_low_sdk")
    yaml_jhi = _opt_array_29("joint_limit_high_sdk")
    yaml_m12 = _opt_array_29("torque_limit_sonic_model12_sdk", require_positive=True)
    yaml_hw = _opt_array_29("torque_limit_g1_hw_88nm_hip_pitch_sdk", require_positive=True)
    raw_rev = safe.get("hardware_torque_revision")
    yaml_rev = str(raw_rev).strip() if raw_rev is not None else G1_HW_TORQUE_REVISION
    yaml_ratio = _parse_positive_float(
        safe["torque_guard_ratio"] if "torque_guard_ratio" in safe else 0.90,
        context="flashmimic_decoder.safety.torque_guard_ratio",
    )
    yaml_bad_ori = _parse_bad_orientation_limit(safe, default=1.0)
    yaml_scale_pol = _parse_action_scale_policy(doc, dec)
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
        torque_guard_ratio=yaml_ratio,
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
        bad_orientation_limit_rad=0.0 if enable_safety_guards is False else yaml_bad_ori,
        use_sim_mode12_torque_profile=yaml_sim_m12,
        hardware_torque_revision=yaml_rev,
        joint_limit_low_sdk=yaml_jlo,
        joint_limit_high_sdk=yaml_jhi,
        torque_limit_model12_sdk=yaml_m12,
        torque_limit_g1_hw_sdk=yaml_hw,
        action_scale_policy=yaml_scale_pol,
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
    """Resolve the safety-configured ActionDecoderConfig from ``deploy.yaml``."""
    enable_clamp = raw_cfg.enable_joint_limit_clamp
    enable_torque = raw_cfg.enable_torque_guard
    use_88nm = raw_cfg.use_hw_88nm_hip_pitch_limit
    margin = raw_cfg.joint_limit_margin_rad
    ratio = raw_cfg.torque_guard_ratio
    bad_ori = raw_cfg.bad_orientation_limit_rad
    if deploy_yaml is not None:
        doc = yaml.safe_load(deploy_yaml.read_text(encoding="utf-8"))
        if not isinstance(doc, Mapping):
            raise ValueError(f"deploy.yaml must be a YAML mapping: {deploy_yaml}")
        dec = doc.get("flashmimic_decoder") or {}
        _assert_all_numbers_finite(dec, context="flashmimic_decoder")
        safe, safety_missing = extract_safety_mapping(dec)
        if safety_missing:
            enable_clamp = True
            enable_torque = True
            use_88nm = True
            margin = 0.02
            ratio = 0.90
            bad_ori = 1.0
        else:
            enable_clamp = parse_strict_yaml_bool(
                safe, "enable_joint_limit_clamp", False, context="flashmimic_decoder.safety"
            )
            enable_torque = parse_strict_yaml_bool(
                safe, "enable_torque_guard", False, context="flashmimic_decoder.safety"
            )
            use_88nm = parse_strict_yaml_bool(
                safe, "use_hw_88nm_hip_pitch_limit", True, context="flashmimic_decoder.safety"
            )
            margin = float(safe.get("joint_limit_margin_rad", margin))
            ratio = _parse_positive_float(
                safe["torque_guard_ratio"] if "torque_guard_ratio" in safe else ratio,
                context="flashmimic_decoder.safety.torque_guard_ratio",
            )
            bad_ori = _parse_bad_orientation_limit(safe, default=1.0)
        scale_pol = _parse_action_scale_policy(doc, dec)
    else:
        scale_pol = raw_cfg.action_scale_policy
    use_sim_m12 = raw_cfg.use_sim_mode12_torque_profile
    hw_rev = raw_cfg.hardware_torque_revision
    if force_regression_guards:
        enable_clamp = True
        enable_torque = True
        use_88nm = True
        use_sim_m12 = False
        hw_rev = G1_HW_TORQUE_REVISION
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
        bad_orientation_limit_rad=bad_ori,
        use_sim_mode12_torque_profile=use_sim_m12,
        hardware_torque_revision=hw_rev,
        joint_limit_low_sdk=raw_cfg.joint_limit_low_sdk,
        joint_limit_high_sdk=raw_cfg.joint_limit_high_sdk,
        torque_limit_model12_sdk=raw_cfg.torque_limit_model12_sdk,
        torque_limit_g1_hw_sdk=raw_cfg.torque_limit_g1_hw_sdk,
        action_scale_policy=scale_pol if scale_pol is not None else raw_cfg.action_scale_policy,
    )


def verify_mujoco_model_contract(
    model: mujoco.MjModel,
    kp_sdk: np.ndarray,
    kd_sdk: np.ndarray,
) -> dict[str, Any]:
    """Verify native CPU MuJoCo XML matches 29-DoF actuator order, dt, kp/kd, and limits."""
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
        warnings.warn(
            f"deploy.yaml kp/kd differs from MuJoCo XML (kp_err={kp_err:.4g}, kd_err={kd_err:.4g}); "
            "using MuJoCo XML actuator gains as loaded.",
            UserWarning,
            stacklevel=2,
        )

    return {
        "mujoco_version": mujoco.__version__,
        "timestep_s": float(model.opt.timestep),
        "integrator": int(model.opt.integrator),
        "num_actuators": int(model.nu),
        "kp_max_diff_vs_yaml": kp_err,
        "kd_max_diff_vs_yaml": kd_err,
    }


def _parse_offsets_10(raw: Any, label: str) -> list[int]:
    if (
        not isinstance(raw, list)
        or len(raw) != 10
        or any(isinstance(x, bool) or not isinstance(x, int) for x in raw)
    ):
        raise ValueError(f"{label} must be a 10-element integer list, got {raw!r}")
    return _validate_future_frame_offsets(raw)


def verify_motion_pack_lookahead(
    policy_dir: Path | None,
    motion_manifest: Mapping[str, Any],
    *,
    ort_session: Any = None,
    motion_dir: Path | None = None,
    policy_onnx: Path | None = None,
    deploy_yaml: Path | None = None,
) -> list[int]:
    """Verify functional lookahead ``future_frame_offsets`` agreement across ONNX, deploy.yaml, and .bin packs."""
    del policy_onnx
    policy_sources: dict[str, list[int]] = {}

    if ort_session is not None:
        custom_meta = getattr(ort_session.get_modelmeta(), "custom_metadata_map", {}) or {}
        raw_onnx = custom_meta.get("future_frame_offsets")
        if raw_onnx:
            policy_sources["onnx_metadata"] = _parse_offsets_10(
                json.loads(raw_onnx), "ONNX metadata future_frame_offsets"
            )

    eff_deploy_yaml = deploy_yaml or (policy_dir / "params" / "deploy.yaml" if policy_dir is not None else None)
    if eff_deploy_yaml is not None and eff_deploy_yaml.is_file():
        dy_doc = yaml.safe_load(eff_deploy_yaml.read_text(encoding="utf-8"))
        if isinstance(dy_doc, Mapping):
            raw_dy_off = (
                dy_doc.get("observations", {})
                .get("flashmimic_supermimic_goal", {})
                .get("params", {})
                .get("future_frame_offsets")
            )
            if raw_dy_off is not None:
                policy_sources["deploy.yaml"] = _parse_offsets_10(
                    raw_dy_off, f"{eff_deploy_yaml} observations.flashmimic_supermimic_goal.params.future_frame_offsets"
                )

    meta_path = (policy_dir / "params" / "deploy_meta.yaml") if policy_dir is not None else None
    if meta_path is not None and meta_path.is_file():
        meta_doc = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
        if isinstance(meta_doc, Mapping):
            raw_meta = meta_doc.get("control_contract", {}).get("future_frame_offsets")
            if raw_meta is not None:
                policy_sources["deploy_meta.yaml"] = _parse_offsets_10(
                    raw_meta, f"{meta_path} control_contract.future_frame_offsets"
                )

    if not policy_sources:
        raise ValueError(
            f"Policy bundle {policy_dir} is missing valid future_frame_offsets "
            "(in ONNX metadata, deploy.yaml, or deploy_meta.yaml); refusing Sim2Sim rollout."
        )

    unique_policy_offsets = {tuple(v) for v in policy_sources.values()}
    if len(unique_policy_offsets) > 1:
        raise ValueError(
            f"Conflicting future_frame_offsets across policy bundle artifacts {policy_sources}; "
            "refusing Sim2Sim rollout with inconsistent ONNX/YAML metadata."
        )
    policy_offsets = next(iter(policy_sources.values()))

    if "fps" in motion_manifest and motion_manifest["fps"] is not None:
        mfps = motion_manifest["fps"]
        if isinstance(mfps, bool) or not isinstance(mfps, (int, float)) or not math.isfinite(float(mfps)) or abs(float(mfps) - 50.0) > 1e-3:
            raise ValueError(
                f"Motion pack manifest.json fps must satisfy |fps - 50.0| <= 1e-3, got {mfps!r}"
            )

    raw_pack = motion_manifest.get("future_frame_offsets")
    if (
        not isinstance(raw_pack, list)
        or len(raw_pack) != 10
        or any(isinstance(x, bool) or not isinstance(x, int) for x in raw_pack)
    ):
        raise ValueError(
            "Motion pack manifest.json is missing valid 10-element integer 'future_frame_offsets'."
        )
    pack_offsets = _validate_future_frame_offsets(raw_pack)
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
            if not isinstance(bin_rel, str) or not bin_rel:
                raise ValueError(f"Motion pack clip {cname!r} missing bin_file")
            rp = Path(bin_rel)
            if rp.is_absolute() or ".." in rp.parts:
                raise ValueError(f"Motion pack clip {cname!r} bin_file escapes motion_dir: {bin_rel!r}")
            bin_path = motion_dir / bin_rel
            if not bin_path.is_file():
                raise FileNotFoundError(f"Motion pack clip {cname!r} missing binary file: {bin_path}")
            pack = read_motion_pack_bin(bin_path)
            if pack.future_frame_offsets is not None and list(pack.future_frame_offsets) != policy_offsets:
                raise ValueError(
                    f"Motion pack clip {cname!r} FBM1 header future_frame_offsets ({list(pack.future_frame_offsets)}) "
                    f"!= policy ({policy_offsets})"
                )

    return policy_offsets


def verify_standalone_motion_agreement(
    *,
    ort_session: Any = None,
    deploy_yaml: Path | None = None,
    bin_path: Path | None = None,
    npz_path: Path | None = None,
) -> list[int] | None:
    """Warn (never block) on lookahead metadata differences for standalone .bin/.npz files without a manifest."""
    policy_offsets: list[int] | None = None
    if ort_session is not None:
        custom_meta = getattr(ort_session.get_modelmeta(), "custom_metadata_map", {}) or {}
        raw_onnx = custom_meta.get("future_frame_offsets")
        if raw_onnx:
            policy_offsets = _parse_offsets_10(json.loads(raw_onnx), "ONNX metadata future_frame_offsets")
    if deploy_yaml is not None and deploy_yaml.is_file():
        dy_doc = yaml.safe_load(deploy_yaml.read_text(encoding="utf-8"))
        raw_dy_off = (
            dy_doc.get("observations", {})
            .get("flashmimic_supermimic_goal", {})
            .get("params", {})
            .get("future_frame_offsets")
            if isinstance(dy_doc, Mapping)
            else None
        )
        if raw_dy_off is not None:
            dy_off = _parse_offsets_10(raw_dy_off, "deploy.yaml future_frame_offsets")
            if policy_offsets is not None and dy_off != policy_offsets:
                print(
                    f"WARNING: deploy.yaml future_frame_offsets ({dy_off}) differs from ONNX ({policy_offsets}).",
                    file=sys.stderr,
                )
            policy_offsets = dy_off

    if bin_path is not None and bin_path.is_file():
        pack = read_motion_pack_bin(bin_path)
        if policy_offsets is not None and pack.future_frame_offsets is not None:
            if list(pack.future_frame_offsets) != policy_offsets:
                print(
                    f"WARNING: Standalone motion {bin_path.name} FBM1 future_frame_offsets "
                    f"({list(pack.future_frame_offsets)}) != policy ({policy_offsets}).",
                    file=sys.stderr,
                )

    eff_npz = npz_path
    if eff_npz is None and bin_path is not None and bin_path.with_suffix(".npz").is_file():
        eff_npz = bin_path.with_suffix(".npz")
    if eff_npz is not None and eff_npz.is_file():
        with np.load(eff_npz, allow_pickle=False) as arc:
            if "fps" in arc.files:
                fps_val = float(np.asarray(arc["fps"]).reshape(-1)[0])
                if not math.isfinite(fps_val) or abs(fps_val - 50.0) > 1e-3:
                    raise ValueError(
                        f"Standalone motion {eff_npz.name} fps={fps_val!r} violates 50 Hz contract"
                    )
            if policy_offsets is not None and "future_frame_offsets" in arc.files:
                npz_off = [int(x) for x in np.asarray(arc["future_frame_offsets"]).reshape(-1).tolist()]
                if npz_off != policy_offsets:
                    print(
                        f"WARNING: Standalone motion {eff_npz.name} NPZ future_frame_offsets ({npz_off}) != "
                        f"policy ({policy_offsets}).",
                        file=sys.stderr,
                    )
    return policy_offsets


def create_ort_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def write_telemetry_csv(csv_path: Path, rows: list[list[float]]) -> None:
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


@dataclass(frozen=True)
class LoadedMotionClip:
    """Reference trajectory bundle consumed by ``Sim2SimRolloutSession``."""

    name: str
    pack: BinaryMotionPack
    root_pos_ref: np.ndarray
    root_quat_ref: np.ndarray
    root_lin_vel_ref: np.ndarray
    root_ang_vel_ref: np.ndarray
    q_ref_sdk: np.ndarray
    dq_ref_sdk: np.ndarray

    @property
    def num_frames(self) -> int:
        return int(self.pack.num_frames)


def load_motion_clip(
    *,
    bin_path: Path | None = None,
    npz_path: Path | None = None,
    name: str | None = None,
    future_frame_offsets: list[int] | None = None,
) -> LoadedMotionClip:
    """Load a 50 Hz clip from paired ``(.bin, .npz)`` or a standalone ``.npz`` file."""
    if bin_path is None and npz_path is None:
        raise ValueError("Provide at least one of bin_path or npz_path")
    if bin_path is not None and npz_path is None:
        candidate_npz = bin_path.with_suffix(".npz")
        if not candidate_npz.is_file():
            raise FileNotFoundError(
                f"Expected sibling reference NPZ next to {bin_path}: {candidate_npz}"
            )
        npz_path = candidate_npz
    assert npz_path is not None

    with np.load(npz_path, allow_pickle=False) as arc:
        root_pos_ref = np.asarray(arc["root_pos_ref"], dtype=np.float32)
        root_quat_ref = np.asarray(arc["root_quat_ref"], dtype=np.float32)
        root_lin_vel_ref = np.asarray(arc["root_lin_vel_ref"], dtype=np.float32)
        root_ang_vel_ref = np.asarray(arc["root_ang_vel_ref"], dtype=np.float32)
        q_ref_sdk = np.asarray(arc["q_ref_sdk"], dtype=np.float32)
        dq_ref_sdk = np.asarray(arc["dq_ref_sdk"], dtype=np.float32)
        npz_goal = np.asarray(arc["goal_vec"], dtype=np.float32) if "goal_vec" in arc.files else None
        npz_offsets = (
            [int(x) for x in np.asarray(arc["future_frame_offsets"]).reshape(-1).tolist()]
            if "future_frame_offsets" in arc.files
            else None
        )

    if bin_path is not None:
        pack = read_motion_pack_bin(bin_path)
    else:
        q_ref_pol = q_ref_sdk[:, POLICY_TO_JOINT_ARR].astype(np.float32, copy=False)
        dq_ref_pol = dq_ref_sdk[:, POLICY_TO_JOINT_ARR].astype(np.float32, copy=False)
        offsets = future_frame_offsets if future_frame_offsets is not None else npz_offsets
        if npz_goal is not None and (offsets is None or npz_offsets == offsets):
            goal_vec = npz_goal
        else:
            goal_vec = compute_supermimic_goal_sequence(
                root_pos_ref,
                root_quat_ref,
                root_lin_vel_ref,
                root_ang_vel_ref,
                q_ref_pol,
                dq_ref_pol,
                future_frame_offsets=offsets,
            )
        pack = BinaryMotionPack(
            fps=50.0,
            safe_lead_in_frames=50,
            q_ref_policy=q_ref_pol,
            dq_ref_policy=dq_ref_pol,
            root_quat_ref_wxyz=root_quat_ref,
            goal_vec=goal_vec,
        )

    if any(
        int(arr.shape[0]) != pack.num_frames
        for arr in (root_pos_ref, root_quat_ref, root_lin_vel_ref, root_ang_vel_ref, q_ref_sdk, dq_ref_sdk)
    ):
        raise ValueError(
            f"Motion pack frame count ({pack.num_frames}) mismatches reference NPZ arrays ({npz_path})"
        )

    clip_name = name or (bin_path.stem if bin_path is not None else npz_path.stem)
    return LoadedMotionClip(
        name=clip_name,
        pack=pack,
        root_pos_ref=root_pos_ref,
        root_quat_ref=root_quat_ref,
        root_lin_vel_ref=root_lin_vel_ref,
        root_ang_vel_ref=root_ang_vel_ref,
        q_ref_sdk=q_ref_sdk,
        dq_ref_sdk=dq_ref_sdk,
    )


@dataclass(frozen=True)
class Sim2SimStepResult:
    """Outputs and telemetry produced by one 50 Hz ``Sim2SimRolloutSession.step()``."""

    step_index: int
    frame_after: int
    completed: bool
    terminated: bool
    safety_fault: bool
    termination_reason: str | None
    infer_ms: float
    norm_action: np.ndarray | None
    decoded: DecodedAction | None
    tau_est: np.ndarray | None
    telemetry_row: list[float] | None
    root_z_err_m: float
    gravity_z_err: float
    joint_pos_rmse_rad: float
    tilt_deg: float
    push_impulse_ns: float | None


class Sim2SimRolloutSession:
    """Canonical 50 Hz native CPU MuJoCo + ONNXRuntime stepping loop.

    Shared verbatim by ``deploy/sim2sim_mujoco.py`` and ``deploy/sim2sim_viser.py``
    so offline evaluation and interactive browser playback execute bit-identically.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        ort_session: ort.InferenceSession,
        decoder_cfg: ActionDecoderConfig,
        default_joint_pos_sdk: np.ndarray,
        kp_sdk: np.ndarray,
        kd_sdk: np.ndarray,
        *,
        substeps: int = 4,
    ) -> None:
        assert_zero_trust_imports()
        self.model = model
        self.ort_session = ort_session
        self.decoder_cfg = decoder_cfg
        self.default_joint_pos_sdk = np.asarray(default_joint_pos_sdk, dtype=np.float32).reshape(29).copy()
        self.kp_sdk = np.asarray(kp_sdk, dtype=np.float32).reshape(29).copy()
        self.kd_sdk = np.asarray(kd_sdk, dtype=np.float32).reshape(29).copy()
        self.substeps = int(substeps)
        self.ctrl_dt = float(model.opt.timestep) * self.substeps
        self.total_mass = float(np.sum(model.body_mass))

        pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        if pelvis_id < 0:
            raise RuntimeError("Pelvis body not found in MuJoCo model")
        self.pelvis_id = int(pelvis_id)

        self.input_name = ort_session.get_inputs()[0].name
        self.output_name = ort_session.get_outputs()[0].name

        self.data = mujoco.MjData(model)
        self.obs_builder = FlashMimicObsBuilder(
            default_joint_pos_sdk=self.default_joint_pos_sdk,
            action_clip_value=decoder_cfg.action_clip_value,
            enable_yaw_alignment=True,
        )
        self.decoder = FlashMimicActionDecoder(
            decoder_cfg,
            default_joint_pos_sdk=self.default_joint_pos_sdk,
            action_scale_policy=(
                None
                if decoder_cfg.action_scale_policy is None
                else np.asarray(decoder_cfg.action_scale_policy, dtype=np.float32)
            ),
            kp_sdk=self.kp_sdk,
            kd_sdk=self.kd_sdk,
            joint_limit_low_sdk=(
                None
                if decoder_cfg.joint_limit_low_sdk is None
                else np.asarray(decoder_cfg.joint_limit_low_sdk, dtype=np.float32)
            ),
            joint_limit_high_sdk=(
                None
                if decoder_cfg.joint_limit_high_sdk is None
                else np.asarray(decoder_cfg.joint_limit_high_sdk, dtype=np.float32)
            ),
            torque_limit_model12_sdk=(
                None
                if decoder_cfg.torque_limit_model12_sdk is None
                else np.asarray(decoder_cfg.torque_limit_model12_sdk, dtype=np.float32)
            ),
            torque_limit_g1_hw_sdk=(
                None
                if decoder_cfg.torque_limit_g1_hw_sdk is None
                else np.asarray(decoder_cfg.torque_limit_g1_hw_sdk, dtype=np.float32)
            ),
        )

        self.clip: LoadedMotionClip | None = None
        self.frame: int = 0
        self.init_yaw_offset_deg: float = 0.0
        self.anchor_pos: np.ndarray = np.zeros(3, dtype=np.float64)
        self.last_u_clipped: np.ndarray = np.zeros(29, dtype=np.float32)
        self.pelvis_quat: np.ndarray = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.pelvis_ang_vel_b: np.ndarray = np.zeros(3, dtype=np.float32)
        self.q_sdk: np.ndarray = self.default_joint_pos_sdk.copy()
        self.dq_sdk: np.ndarray = np.zeros(29, dtype=np.float32)
        self.obs: np.ndarray = np.zeros(ACTOR_OBS_DIM, dtype=np.float32)

    def reset(
        self,
        clip: LoadedMotionClip,
        *,
        init_yaw_offset_deg: float = 0.0,
    ) -> np.ndarray:
        """Reset MuJoCo state, lock onboard IMU t=0 yaw alignment, and backfill 10-frame history."""
        assert_zero_trust_imports()
        self.clip = clip
        self.frame = 0
        self.init_yaw_offset_deg = float(init_yaw_offset_deg)
        self.decoder.reset_safety_guard_state()

        mujoco.mj_resetData(self.model, self.data)
        yaw_rad = math.radians(self.init_yaw_offset_deg)
        q_yaw_rot = np.asarray([math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)], dtype=np.float32)

        q0_root_quat = quat_normalize(quat_mul(q_yaw_rot, clip.root_quat_ref[0]))
        v0_lin_w = quat_apply(q_yaw_rot, clip.root_lin_vel_ref[0])
        w0_ang_w = quat_apply(q_yaw_rot, clip.root_ang_vel_ref[0])
        # MuJoCo freejoint qvel[3:6] is angular velocity in BODY (pelvis local) frame.
        w0_ang_b = quat_apply_inverse(q0_root_quat, w0_ang_w)

        q0_joints = np.clip(clip.q_ref_sdk[0], SONIC_JOINT_LIMIT_LOW_SDK, SONIC_JOINT_LIMIT_HIGH_SDK)
        self.data.qpos[0:3] = clip.root_pos_ref[0]
        self.data.qpos[3:7] = q0_root_quat
        self.data.qpos[7:36] = q0_joints
        self.data.qvel[0:3] = v0_lin_w
        self.data.qvel[3:6] = w0_ang_b
        self.data.qvel[6:35] = clip.dq_ref_sdk[0]
        self.data.ctrl[:] = q0_joints
        mujoco.mj_forward(self.model, self.data)

        self.anchor_pos = self.data.qpos[0:3].copy()
        self.last_u_clipped = np.zeros(29, dtype=np.float32)
        self.pelvis_quat = np.asarray(self.data.qpos[3:7], dtype=np.float32)
        self.pelvis_ang_vel_b = np.asarray(self.data.qvel[3:6], dtype=np.float32)
        self.q_sdk = np.asarray(self.data.qpos[7:36], dtype=np.float32)
        self.dq_sdk = np.asarray(self.data.qvel[6:35], dtype=np.float32)

        self.obs = self.obs_builder.reset(
            pelvis_quat_wxyz=self.pelvis_quat,
            pelvis_ang_vel_b=self.pelvis_ang_vel_b,
            joint_pos_sdk=self.q_sdk,
            joint_vel_sdk=self.dq_sdk,
            ref_root_quat_wxyz=clip.pack.root_quat_ref_wxyz[0],
            ref_joint_pos_policy=clip.pack.q_ref_policy[0],
            goal_vec=clip.pack.goal_vec[0],
            last_physical_action_policy=self.last_u_clipped,
        )
        return self.obs

    def step(
        self,
        *,
        push_delta_vel_world: tuple[float, float, float] | np.ndarray | None = None,
        record_telemetry: bool = True,
    ) -> Sim2SimStepResult:
        """Advance exactly one 50 Hz control step (ONNX -> decode -> telemetry -> push -> 4x mj_step)."""
        assert_zero_trust_imports()
        if self.clip is None:
            raise RuntimeError("Call reset(clip) before step()")
        clip = self.clip
        step_idx = self.frame
        if step_idx >= clip.num_frames:
            return Sim2SimStepResult(
                step_index=step_idx,
                frame_after=step_idx,
                completed=True,
                terminated=False,
                safety_fault=False,
                termination_reason="completed",
                infer_ms=0.0,
                norm_action=None,
                decoded=None,
                tau_est=None,
                telemetry_row=None,
                root_z_err_m=0.0,
                gravity_z_err=0.0,
                joint_pos_rmse_rad=0.0,
                tilt_deg=0.0,
                push_impulse_ns=None,
            )

        # 0. Pre-inference IMU & orientation guard (unconditional, matching State_FlashMimic.cpp):
        #    - Broken/NaN/bad-norm IMU ALWAYS faults closed.
        #    - Tilt termination triggers whenever bad_orientation_limit_rad > 0 (independent of clamp/torque).
        #    - Setting bad_orientation_limit_rad <= 0 or null (or enable_safety_guards=False) skips tilt stop.
        ok_imu, tilt_rad, imu_err = validate_imu_and_orientation(
            self.pelvis_quat,
            self.pelvis_ang_vel_b,
            self.decoder_cfg.bad_orientation_limit_rad,
        )
        if not ok_imu:
            return Sim2SimStepResult(
                step_index=step_idx,
                frame_after=step_idx,
                completed=False,
                terminated=True,
                safety_fault=True,
                termination_reason=f"bad_orientation_fault ({imu_err})",
                infer_ms=0.0,
                norm_action=None,
                decoded=None,
                tau_est=None,
                telemetry_row=None,
                root_z_err_m=0.0,
                gravity_z_err=0.0,
                joint_pos_rmse_rad=0.0,
                tilt_deg=math.degrees(tilt_rad) if math.isfinite(tilt_rad) else float("inf"),
                push_impulse_ns=None,
            )

        # 1. Single-threaded CPU ONNX inference
        t0 = time.perf_counter()
        ort_out = self.ort_session.run(
            [self.output_name],
            {self.input_name: self.obs.reshape(1, ACTOR_OBS_DIM)},
        )[0]
        infer_ms = (time.perf_counter() - t0) * 1000.0
        norm_action = np.asarray(ort_out[0], dtype=np.float32)

        # 2. Action decode (reference_residual + soft-knee + VFF + clip +-20 + optional safety guard)
        try:
            decoded = self.decoder.decode(
                norm_action,
                obs_1749=self.obs,
                current_joint_pos_sdk=self.q_sdk,
                current_joint_vel_sdk=self.dq_sdk,
            )
        except ValueError as exc:
            return Sim2SimStepResult(
                step_index=step_idx,
                frame_after=step_idx,
                completed=False,
                terminated=True,
                safety_fault=True,
                termination_reason=f"safety_guard_fault ({exc})",
                infer_ms=infer_ms,
                norm_action=norm_action,
                decoded=None,
                tau_est=None,
                telemetry_row=None,
                root_z_err_m=0.0,
                gravity_z_err=0.0,
                joint_pos_rmse_rad=0.0,
                tilt_deg=0.0,
                push_impulse_ns=None,
            )
        self.last_u_clipped = decoded.clipped_physical_action_policy

        # 3. Sample 50 Hz telemetry BEFORE physics step (matches State_FlashMimic RT loop)
        tau_est = estimate_pd_torque_sdk(
            decoded.joint_pos_target_sdk,
            self.q_sdk,
            self.dq_sdk,
            kp_sdk=self.kp_sdk,
            kd_sdk=self.kd_sdk,
        )
        joint_rmse = float(np.sqrt(np.mean((self.q_sdk - clip.q_ref_sdk[step_idx]) ** 2)))
        down = np.asarray([0.0, 0.0, -1.0], dtype=np.float32)
        tilt_deg = math.degrees(
            math.acos(float(np.clip(-quat_apply_inverse(self.pelvis_quat, down)[2], -1.0, 1.0)))
        )

        telemetry_row: list[float] | None = None
        if record_telemetry:
            ref_quat_aligned = quat_mul(self.obs_builder.q_align, clip.pack.root_quat_ref_wxyz[step_idx])
            imu_rpy = quat_to_rpy_xyz(self.pelvis_quat)
            ref_rpy = quat_to_rpy_xyz(ref_quat_aligned)
            row: list[float] = [round(step_idx * self.ctrl_dt, 6)]
            row.extend(float(v) for v in self.q_sdk)
            row.extend(float(v) for v in self.dq_sdk)
            row.extend(float(v) for v in clip.q_ref_sdk[step_idx])
            row.extend(float(v) for v in clip.dq_ref_sdk[step_idx])
            row.extend(float(v) for v in tau_est)
            row.extend(float(v) for v in imu_rpy)
            row.extend(float(v) for v in self.pelvis_ang_vel_b)
            row.extend(float(v) for v in norm_action)
            row.append(round(infer_ms, 5))
            row.extend(float(v) for v in ref_rpy)
            telemetry_row = row

        # 4. Optional instantaneous external push perturbation
        push_impulse_ns: float | None = None
        if push_delta_vel_world is not None:
            dv = np.asarray(push_delta_vel_world, dtype=np.float64).reshape(3)
            self.data.qvel[0:3] += dv
            push_impulse_ns = round(float(self.total_mass * np.linalg.norm(dv)), 2)

        # 5. Native CPU MuJoCo physics step (4 substeps @ dt=0.005 -> 50 Hz)
        self.data.ctrl[:] = decoded.joint_pos_target_sdk
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)

        self.frame = step_idx + 1

        # 6. Check post-step finiteness & termination criteria
        pelvis_pos = np.asarray(self.data.qpos[0:3], dtype=np.float32)
        self.pelvis_quat = quat_normalize(np.asarray(self.data.qpos[3:7], dtype=np.float32))
        self.pelvis_ang_vel_b = np.asarray(self.data.qvel[3:6], dtype=np.float32)
        self.q_sdk = np.asarray(self.data.qpos[7:36], dtype=np.float32)
        self.dq_sdk = np.asarray(self.data.qvel[6:35], dtype=np.float32)

        if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()):
            return Sim2SimStepResult(
                step_index=step_idx,
                frame_after=self.frame,
                completed=False,
                terminated=True,
                safety_fault=False,
                termination_reason="non_finite_state",
                infer_ms=infer_ms,
                norm_action=norm_action,
                decoded=decoded,
                tau_est=tau_est,
                telemetry_row=telemetry_row,
                root_z_err_m=float("inf"),
                gravity_z_err=float("inf"),
                joint_pos_rmse_rad=joint_rmse,
                tilt_deg=tilt_deg,
                push_impulse_ns=push_impulse_ns,
            )

        z_err = abs(float(clip.root_pos_ref[step_idx, 2] - pelvis_pos[2]))
        g_ref_z = float(quat_apply_inverse(clip.root_quat_ref[step_idx], down)[2])
        g_rob_z = float(quat_apply_inverse(self.pelvis_quat, down)[2])
        grav_err = abs(g_ref_z - g_rob_z)

        if z_err > ROOT_Z_FAIL_M:
            return Sim2SimStepResult(
                step_index=step_idx,
                frame_after=self.frame,
                completed=False,
                terminated=True,
                safety_fault=False,
                termination_reason=f"supermimic_root_z ({z_err:.4f} m > {ROOT_Z_FAIL_M:.3f} m)",
                infer_ms=infer_ms,
                norm_action=norm_action,
                decoded=decoded,
                tau_est=tau_est,
                telemetry_row=telemetry_row,
                root_z_err_m=z_err,
                gravity_z_err=grav_err,
                joint_pos_rmse_rad=joint_rmse,
                tilt_deg=tilt_deg,
                push_impulse_ns=push_impulse_ns,
            )
        if grav_err > GRAVITY_Z_FAIL:
            return Sim2SimStepResult(
                step_index=step_idx,
                frame_after=self.frame,
                completed=False,
                terminated=True,
                safety_fault=False,
                termination_reason=f"supermimic_gravity_z ({grav_err:.4f} > {GRAVITY_Z_FAIL:.3f})",
                infer_ms=infer_ms,
                norm_action=norm_action,
                decoded=decoded,
                tau_est=tau_est,
                telemetry_row=telemetry_row,
                root_z_err_m=z_err,
                gravity_z_err=grav_err,
                joint_pos_rmse_rad=joint_rmse,
                tilt_deg=tilt_deg,
                push_impulse_ns=push_impulse_ns,
            )

        # 7. Advance reference frame and update 1749D observation for next step
        completed = self.frame >= clip.num_frames
        next_frame = min(self.frame, clip.num_frames - 1)
        self.obs = self.obs_builder.update(
            pelvis_quat_wxyz=self.pelvis_quat,
            pelvis_ang_vel_b=self.pelvis_ang_vel_b,
            joint_pos_sdk=self.q_sdk,
            joint_vel_sdk=self.dq_sdk,
            last_physical_action_policy=self.last_u_clipped,
            ref_root_quat_wxyz=clip.pack.root_quat_ref_wxyz[next_frame],
            ref_joint_pos_policy=clip.pack.q_ref_policy[next_frame],
            goal_vec=clip.pack.goal_vec[next_frame],
        )
        return Sim2SimStepResult(
            step_index=step_idx,
            frame_after=self.frame,
            completed=completed,
            terminated=False,
            safety_fault=False,
            termination_reason="completed" if completed else None,
            infer_ms=infer_ms,
            norm_action=norm_action,
            decoded=decoded,
            tau_est=tau_est,
            telemetry_row=telemetry_row,
            root_z_err_m=z_err,
            gravity_z_err=grav_err,
            joint_pos_rmse_rad=joint_rmse,
            tilt_deg=tilt_deg,
            push_impulse_ns=push_impulse_ns,
        )
