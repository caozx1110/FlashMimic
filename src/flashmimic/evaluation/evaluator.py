"""Unified FlashMimic motion-tracking evaluation harness (Strict & SuperMimic + GMT metrics).

Runs on either:
  - Native CPU MuJoCo (``device="cpu"``, zero GPU / zero Warp required), or
  - Batched GPU MJWarp via ``flashmimic.engine.sim.Engine(..., train=False)`` (``device="cuda:0"``),
aligned 1:1 with the ``FlashMimicDirectG1Tracking`` / ``FlashMimicDirectT800Tracking`` contract
and emitting both ``summary.json`` and ``eval_summary.json`` (directly verifiable by
``.agents/skills/flashmimic/scripts/check_eval.py``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch
from omegaconf import OmegaConf, open_dict

from flashmimic.algorithms.checkpoint import load_actor_checkpoint
from flashmimic.assets.scene import SCENE_URI, materialize_scene
from flashmimic.evaluation.cohorts import prepare_evaluation_cohorts
from flashmimic.evaluation.gmt_metrics import (
    BODY_NAMES,
    GMTAccumulator,
    quat_wxyz_to_mat,
    write_csv,
)
from flashmimic.evaluation.protocols import (
    STRICT_TERMINATION_NAMES,
    TERMINATION_NAMES,
    configure_strict,
    configure_supermimic,
    disable_training_terms,
    materialize_friction_scene,
    quat_apply_inverse,
    strict_failure_terms,
)
from flashmimic.robots import G1, T800, RobotSpec, from_cfg
from flashmimic.runtime import apply_runtime_config
from flashmimic.utils import atomic_json, sha256_file
from flashmimic.engine.motion import _validate_store_manifest_binding, pack

GEOMETRY_METRICS = (
    "root_pos_m",
    "root_ori_rad",
    "body_global_m",
    "body_local_m",
    "joint_mae_rad",
    "feet_global_m",
    "wrists_global_m",
)

_REQUIRED_CLIP_KEYS = (
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
    "joint_pos",
    "joint_vel",
)


def _geometry_errors(
    ref_pos: torch.Tensor,
    ref_quat: torch.Tensor,
    ref_joint: torch.Tensor,
    command: Any,
    *,
    spec: RobotSpec = G1,
) -> torch.Tensor:
    actual_pos, actual_quat = command.robot_body_pos_w, command.robot_body_quat_w
    anchor = command.anchor_body_idx
    local_ref = quat_apply_inverse(ref_quat[:, anchor, None], ref_pos - ref_pos[:, anchor, None])
    local_actual = quat_apply_inverse(
        actual_quat[:, anchor, None], actual_pos - actual_pos[:, anchor, None]
    )
    dot = (ref_quat[:, anchor] * actual_quat[:, anchor]).sum(-1).abs()
    dot = dot / (ref_quat[:, anchor].norm(dim=-1) * actual_quat[:, anchor].norm(dim=-1)).clamp_min(
        1e-8
    )
    distance = (ref_pos - actual_pos).norm(dim=-1)
    names = list(command.cfg.body_names)
    if all(n in names for n in spec.foot_bodies) and all(n in names for n in spec.wrist_bodies):
        feet = [names.index(n) for n in spec.foot_bodies]
        wrists = [names.index(n) for n in spec.wrist_bodies]
    else:
        feet = [names.index(n) for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
        wrists = [names.index(n) for n in ("left_wrist_yaw_link", "right_wrist_yaw_link")]
    return torch.stack(
        (
            distance[:, anchor],
            2 * dot.clamp(0.0, 1.0).acos(),
            distance.mean(1),
            (local_ref - local_actual).norm(dim=-1).mean(1),
            (ref_joint - command.robot_joint_pos).abs().mean(1),
            distance[:, feet].mean(1),
            distance[:, wrists].mean(1),
        ),
        dim=1,
    )


def _validate_max_steps(max_steps: int | None) -> int | None:
    if max_steps is None:
        return None
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps <= 0:
        raise ValueError(f"max_steps must be a positive integer when provided, got {max_steps!r}")
    return int(max_steps)


def _normalize_weight_type(checkpoint_metadata: Mapping[str, Any] | None) -> str:
    if not isinstance(checkpoint_metadata, Mapping):
        return "raw"
    raw = checkpoint_metadata.get("weight_type") or checkpoint_metadata.get("method")
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low == "swa" or low.startswith("swa"):
            return "swa"
        if low == "ema" or low.startswith("ema"):
            return "ema"
    return "raw"


def _static_zero_vel_qfrc_probe(
    m: mujoco.MjModel, dof: int, ctrl_levels: Sequence[float] = (0.1, 5.0, -5.0)
) -> dict[float, np.ndarray]:
    """Evaluate zero-velocity actuator generalized torques via mj_forward across linear & saturated ctrl."""
    d = mujoco.MjData(m)
    out: dict[float, np.ndarray] = {}
    for cval in ctrl_levels:
        mujoco.mj_resetData(m, d)
        d.qpos[:3] = (0.0, 0.0, 2.0)
        d.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
        d.qpos[7 : 7 + dof] = 0.0
        d.qvel[:] = 0.0
        d.ctrl[:dof] = float(cval)
        mujoco.mj_forward(m, d)
        out[float(cval)] = np.asarray(d.qfrc_actuator[6 : 6 + dof], dtype=np.float64).copy()
    return out


@lru_cache(maxsize=4)
def _canonical_training_actuator_contract(robot_name: str) -> dict[str, Any] | None:
    """Compile the in-repo canonical training XML headlessly to extract exact PD/torque/gear/limit/armature/order."""
    assets_root = Path(__file__).resolve().parents[1] / "assets"
    if robot_name == G1.name:
        xml_src = assets_root / "g1" / "g1_flashmimic.xml"
        if not xml_src.is_file():
            return None
        root = ET.parse(xml_src).getroot()
        for asset in list(root.findall("asset")):
            for mesh in list(asset.findall("mesh")):
                asset.remove(mesh)
        for parent in root.iter():
            for child in list(parent):
                if child.tag == "geom" and child.get("class") == "visual":
                    parent.remove(child)
        ref_m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        spec = G1
    elif robot_name == T800.name:
        xml_src = assets_root / "t800" / "t800_sonic.xml"
        if not xml_src.is_file():
            return None
        root = ET.parse(xml_src).getroot()
        asset = root.find("asset")
        if asset is not None:
            for inc in list(asset.findall("include")):
                asset.remove(inc)
            for mesh in list(asset.findall("mesh")):
                asset.remove(mesh)
        for parent in root.iter():
            for child in list(parent):
                if child.tag == "geom" and child.get("class") == "visual":
                    parent.remove(child)
        actuators = ET.SubElement(root, "actuator")
        for name, kp, kd, limit in zip(T800.joints, T800.kp, T800.kd, T800.efforts, strict=True):
            ET.SubElement(
                actuators,
                "position",
                name=name,
                joint=name,
                kp=str(kp),
                kv=str(kd),
                forcerange=f"{-limit} {limit}",
            )
        ref_m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        spec = T800
    else:
        return None

    dof = spec.dof
    joint_order = tuple(ref_m.joint(int(j)).name for j in ref_m.actuator_trnid[:dof, 0])
    scale_by_joint = dict(zip(spec.policy, spec.scales, strict=True))
    return {
        "joint_order": joint_order,
        "kp": np.asarray(ref_m.actuator_gainprm[:dof, 0], dtype=np.float64).copy(),
        "kd": np.asarray(-ref_m.actuator_biasprm[:dof, 2], dtype=np.float64).copy(),
        "gainprm": np.asarray(ref_m.actuator_gainprm[:dof], dtype=np.float64).copy(),
        "biasprm": np.asarray(ref_m.actuator_biasprm[:dof], dtype=np.float64).copy(),
        "forcerange": np.asarray(ref_m.actuator_forcerange[:dof], dtype=np.float64).copy(),
        "forcelimited": np.asarray(ref_m.actuator_forcelimited[:dof], dtype=np.int64).copy(),
        "gear": np.asarray(ref_m.actuator_gear[:dof], dtype=np.float64).copy(),
        "gaintype": np.asarray(ref_m.actuator_gaintype[:dof], dtype=np.int64).copy(),
        "biastype": np.asarray(ref_m.actuator_biastype[:dof], dtype=np.int64).copy(),
        "dyntype": np.asarray(ref_m.actuator_dyntype[:dof], dtype=np.int64).copy(),
        "trntype": np.asarray(ref_m.actuator_trntype[:dof], dtype=np.int64).copy(),
        "ctrllimited": np.asarray(ref_m.actuator_ctrllimited[:dof], dtype=np.int64).copy(),
        "ctrlrange": np.asarray(ref_m.actuator_ctrlrange[:dof], dtype=np.float64).copy(),
        "armature": np.asarray(ref_m.dof_armature[6 : 6 + dof], dtype=np.float64).copy(),
        "action_scale": np.asarray([float(scale_by_joint[j]) for j in spec.joints], dtype=np.float64),
        "static_qfrc": _static_zero_vel_qfrc_probe(ref_m, dof),
        "timestep": 0.005,
    }


def _audit_actuator_pd_alignment(
    m: mujoco.MjModel,
    cfg: Mapping[str, Any],
    *,
    spec: RobotSpec,
) -> dict[str, Any]:
    """Measure loaded MuJoCo actuator types, limits, gear, PD params, static torques, armature, scale & order."""
    ref = _canonical_training_actuator_contract(spec.name)
    if ref is None:
        return {
            "profile": f"{spec.name}_unverified",
            "pd_aligned": False,
            "verified": False,
            "checked_fields": [],
            "mismatches": [f"No canonical training actuator reference available for {spec.name!r}"],
        }

    dof = spec.dof
    mismatches: list[str] = []
    if (m.nq, m.nv, m.nu) != (7 + dof, 6 + dof, dof):
        mismatches.append(
            f"model dims (nq={m.nq}, nv={m.nv}, nu={m.nu}) != expected ({7 + dof}, {6 + dof}, {dof})"
        )
    else:
        trnid = np.asarray(m.actuator_trnid[:dof, 0], dtype=np.int64)
        actual_order = tuple(m.joint(int(j)).name for j in trnid)
        if actual_order != ref["joint_order"] or not np.array_equal(trnid, np.arange(1, dof + 1)):
            mismatches.append(f"joint/actuator order mismatch: got {actual_order[:4]}...")

        actual_kp = np.asarray(m.actuator_gainprm[:dof, 0], dtype=np.float64)
        actual_kd = np.asarray(-m.actuator_biasprm[:dof, 2], dtype=np.float64)
        actual_gainprm = np.asarray(m.actuator_gainprm[:dof], dtype=np.float64)
        actual_biasprm = np.asarray(m.actuator_biasprm[:dof], dtype=np.float64)
        actual_fr = np.asarray(m.actuator_forcerange[:dof], dtype=np.float64)
        actual_flim = np.asarray(m.actuator_forcelimited[:dof], dtype=np.int64)
        actual_gear = np.asarray(m.actuator_gear[:dof], dtype=np.float64)
        actual_gaintype = np.asarray(m.actuator_gaintype[:dof], dtype=np.int64)
        actual_biastype = np.asarray(m.actuator_biastype[:dof], dtype=np.int64)
        actual_dyntype = np.asarray(m.actuator_dyntype[:dof], dtype=np.int64)
        actual_trntype = np.asarray(m.actuator_trntype[:dof], dtype=np.int64)
        actual_clim = np.asarray(m.actuator_ctrllimited[:dof], dtype=np.int64)
        actual_crng = np.asarray(m.actuator_ctrlrange[:dof], dtype=np.float64)
        actual_arm = np.asarray(m.dof_armature[6 : 6 + dof], dtype=np.float64)

        for idx, jname in enumerate(spec.joints):
            if actual_flim[idx] != 1 or actual_flim[idx] != ref["forcelimited"][idx]:
                mismatches.append(
                    f"{jname}: actuator_forcelimited={int(actual_flim[idx])} != expected {int(ref['forcelimited'][idx])}"
                )
            if not np.allclose(actual_gear[idx], ref["gear"][idx], rtol=1e-5, atol=1e-6):
                mismatches.append(
                    f"{jname}: actuator_gear={actual_gear[idx].tolist()} != expected {ref['gear'][idx].tolist()}"
                )
            if (
                actual_gaintype[idx] != ref["gaintype"][idx]
                or actual_biastype[idx] != ref["biastype"][idx]
                or actual_dyntype[idx] != ref["dyntype"][idx]
                or actual_trntype[idx] != ref["trntype"][idx]
            ):
                mismatches.append(
                    f"{jname}: actuator types (gain={int(actual_gaintype[idx])}, bias={int(actual_biastype[idx])}, "
                    f"dyn={int(actual_dyntype[idx])}, trn={int(actual_trntype[idx])}) != expected "
                    f"({int(ref['gaintype'][idx])}, {int(ref['biastype'][idx])}, "
                    f"{int(ref['dyntype'][idx])}, {int(ref['trntype'][idx])})"
                )
            if not math.isclose(actual_kp[idx], ref["kp"][idx], rel_tol=1e-4, abs_tol=1e-3):
                mismatches.append(f"{jname}: kp={actual_kp[idx]:.6g} != expected {ref['kp'][idx]:.6g}")
            if not math.isclose(actual_kd[idx], ref["kd"][idx], rel_tol=1e-4, abs_tol=1e-3):
                mismatches.append(f"{jname}: kd={actual_kd[idx]:.6g} != expected {ref['kd'][idx]:.6g}")
            if not np.allclose(actual_gainprm[idx], ref["gainprm"][idx], rtol=1e-4, atol=1e-3):
                mismatches.append(f"{jname}: actuator_gainprm deviates from canonical PD contract")
            if not np.allclose(actual_biasprm[idx], ref["biasprm"][idx], rtol=1e-4, atol=1e-3):
                mismatches.append(f"{jname}: actuator_biasprm deviates from canonical PD contract")
            if not (
                math.isclose(actual_fr[idx, 0], ref["forcerange"][idx, 0], rel_tol=1e-4, abs_tol=1e-3)
                and math.isclose(actual_fr[idx, 1], ref["forcerange"][idx, 1], rel_tol=1e-4, abs_tol=1e-3)
            ):
                mismatches.append(
                    f"{jname}: forcerange={actual_fr[idx].tolist()} != expected {ref['forcerange'][idx].tolist()}"
                )
            if actual_clim[idx] != ref["ctrllimited"][idx] or (
                actual_clim[idx] == 1
                and not np.allclose(actual_crng[idx], ref["ctrlrange"][idx], rtol=1e-4, atol=1e-4)
            ):
                mismatches.append(
                    f"{jname}: ctrllimited={int(actual_clim[idx])}/ctrlrange={actual_crng[idx].tolist()} "
                    f"!= expected {int(ref['ctrllimited'][idx])}/{ref['ctrlrange'][idx].tolist()}"
                )
            if not math.isclose(actual_arm[idx], ref["armature"][idx], rel_tol=1e-4, abs_tol=1e-5):
                mismatches.append(
                    f"{jname}: armature={actual_arm[idx]:.6g} != expected {ref['armature'][idx]:.6g}"
                )

        # Controlled static zero-velocity torque equivalence across linear & saturated regimes.
        actual_qfrc = _static_zero_vel_qfrc_probe(m, dof)
        for cval, ref_tau in ref["static_qfrc"].items():
            act_tau = actual_qfrc[cval]
            for idx, jname in enumerate(spec.joints):
                if not math.isclose(act_tau[idx], ref_tau[idx], rel_tol=1e-4, abs_tol=1e-3):
                    mismatches.append(
                        f"{jname}: static qfrc_actuator(ctrl={cval:g})={act_tau[idx]:.6g} Nm "
                        f"!= expected {ref_tau[idx]:.6g} Nm"
                    )

    if not math.isclose(float(m.opt.timestep), float(ref["timestep"]), rel_tol=0.0, abs_tol=1e-6):
        mismatches.append(f"sim timestep={float(m.opt.timestep):.6g} != expected {ref['timestep']:.6g}")

    action_cfg = cfg.get("env", {}).get("actions", {}).get("joint_pos", {})
    raw_scale = action_cfg.get("scale")
    act_names = list(action_cfg.get("actuator_names") or [])
    if tuple(act_names) != spec.joints:
        mismatches.append("config actuator_names do not match RobotSpec joint order")
    elif isinstance(raw_scale, Mapping):
        for idx, jname in enumerate(spec.joints):
            if jname not in raw_scale:
                mismatches.append(f"{jname}: missing action scale in config")
                continue
            sc = float(raw_scale[jname])
            if not math.isclose(sc, float(ref["action_scale"][idx]), rel_tol=1e-4, abs_tol=1e-4):
                mismatches.append(
                    f"{jname}: action_scale={sc:.6g} != expected {ref['action_scale'][idx]:.6g}"
                )
    elif isinstance(raw_scale, (list, tuple)) and len(raw_scale) == dof:
        for idx, jname in enumerate(spec.joints):
            sc = float(raw_scale[idx])
            if not math.isclose(sc, float(ref["action_scale"][idx]), rel_tol=1e-4, abs_tol=1e-4):
                mismatches.append(
                    f"{jname}: action_scale={sc:.6g} != expected {ref['action_scale'][idx]:.6g}"
                )
    else:
        mismatches.append(f"invalid config action scale structure: {type(raw_scale).__name__}")

    try:
        spec.resolve_vff(action_cfg.get("reference_velocity_feedforward"))
    except Exception as exc:
        mismatches.append(f"invalid reference_velocity_feedforward: {exc}")

    aligned = len(mismatches) == 0
    return {
        "profile": f"{spec.name}_native_pd" if aligned else f"{spec.name}_unaligned_pd",
        "pd_aligned": aligned,
        "verified": True,
        "checked_fields": [
            "joint_order",
            "actuator_types",
            "actuator_forcelimited",
            "actuator_gear",
            "kp",
            "kd",
            "gainprm",
            "biasprm",
            "forcerange",
            "ctrllimited",
            "static_qfrc_equivalence",
            "armature",
            "action_scale",
            "vff",
            "timestep",
        ],
        "mismatches": mismatches,
    }


def _build_check_eval_summary(
    *,
    protocol: str,
    seed: int,
    robot_name: str,
    checkpoint_metadata: Mapping[str, Any] | None,
    total_clips: int,
    passed_count: int,
    failed_count: int,
    unresolved_count: int,
    gmt_macro: Mapping[str, float],
    root_drift_m: float,
    manifest_sha256: str | None,
    actuator_alignment: Mapping[str, Any] | None = None,
    manifest_total_clips: int | None = None,
    formal_complete: bool = False,
    clip_integrity_verified: bool | None = None,
) -> dict[str, Any]:
    """Build honest single-policy ``eval_summary.json`` verifiable by ``check_eval.py``."""
    variant = (
        str(checkpoint_metadata.get("variant"))
        if isinstance(checkpoint_metadata, Mapping) and checkpoint_metadata.get("variant")
        else robot_name
    )
    weight_type = _normalize_weight_type(checkpoint_metadata)
    pass_rate = round(100.0 * float(passed_count) / float(total_clips), 4)
    mpjpe_l_mm = round(float(gmt_macro["mpjpe_l_mm"]), 4)
    drift_mm = round(float(root_drift_m) * 1000.0, 4)

    if isinstance(actuator_alignment, Mapping) and actuator_alignment:
        act_align = dict(actuator_alignment)
        pd_aligned = bool(act_align.get("pd_aligned", False))
        act_align["pd_aligned"] = pd_aligned
        act_align.setdefault(
            "profile",
            f"{robot_name}_native_pd" if pd_aligned else f"{robot_name}_unaligned_pd",
        )
    else:
        pd_aligned = False
        act_align = {
            "profile": f"{robot_name}_unverified",
            "pd_aligned": False,
            "verified": False,
            "mismatches": ["No compiled MuJoCo model was audited for actuator PD alignment"],
        }

    is_full_corpus = bool(
        formal_complete
        and unresolved_count == 0
        and manifest_total_clips is not None
        and int(total_clips) == int(manifest_total_clips)
    )
    cohort_scope = {
        "full_corpus_survival": is_full_corpus,
        "common_paired_error": False,
        "evaluated_clips": int(total_clips),
        "manifest_total_clips": (
            int(manifest_total_clips) if manifest_total_clips is not None else None
        ),
        "completed_clips": int(passed_count),
    }
    row = {
        "variant": variant,
        "protocol": protocol,
        "seed": int(seed),
        "weight_type": weight_type,
        "same_frame_aligned": True,
        "total_clips": int(total_clips),
        "passed": int(passed_count),
        "failed": int(failed_count),
        "unresolved": int(unresolved_count),
        "pass_rate": pass_rate,
        "mpjpe_l_mm": mpjpe_l_mm,
        "drift_mm": drift_mm,
        "pd_aligned": pd_aligned,
        "actuator_alignment": act_align,
        "cohort_scope": cohort_scope,
    }
    if clip_integrity_verified is not None:
        row["clip_integrity_verified"] = bool(clip_integrity_verified)
    out_doc: dict[str, Any] = {
        "schema": "flashmimic.eval-summary.v1",
        "manifest_sha256": manifest_sha256,
        "same_frame_aligned": True,
        "rate_unit": "percent",
        "comparison_mode": "single_policy",
        "pd_aligned": pd_aligned,
        "actuator_alignment": act_align,
        "cohort_scope": cohort_scope,
        "rows": [row],
        "summary": [
            {
                "variant": variant,
                "protocol": protocol,
                "weight_type": weight_type,
                "n_seeds": 1,
                "seeds": [int(seed)],
                "rate_unit": "percent",
                "pass_rate": pass_rate,
                "mpjpe_l_mm": mpjpe_l_mm,
                "drift_mm": drift_mm,
            }
        ],
    }
    if clip_integrity_verified is not None:
        out_doc["clip_integrity_verified"] = bool(clip_integrity_verified)
    return out_doc


def _quat_mul_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=np.float64,
    )


def _quat_inv_np(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def _quat_rot_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w = q[0]
    u = q[1:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _quat_rot_inv_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    return _quat_rot_np(_quat_inv_np(q), v)


def _quat_to_mat6_np(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - z * w)
    r10 = 2.0 * (x * y + z * w)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r20 = 2.0 * (x * z - y * w)
    r21 = 2.0 * (y * z + x * w)
    return np.array([r00, r01, r10, r11, r20, r21], dtype=np.float32)


def _quat_yaw_np(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    half = 0.5 * yaw
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)


def _extract_drive_cpu(
    m: mujoco.MjModel, action_cfg: Mapping[str, Any], *, spec: RobotSpec
) -> tuple[np.ndarray, np.ndarray]:
    """Extract joint-order action scale and stand default joint positions matching ``sim.extract_drive``."""
    act_names = list(action_cfg["actuator_names"])
    if tuple(act_names) != spec.joints:
        raise ValueError(f"Action actuator_names do not match RobotSpec {spec.name!r}")
    joint_order = [m.joint(i + 1).name for i in range(spec.dof)]
    if set(joint_order) != set(spec.joints):
        raise ValueError(f"MJCF joint names do not match RobotSpec {spec.name!r}")
    raw_scale = action_cfg["scale"]
    if isinstance(raw_scale, Mapping):
        scale = np.array([float(raw_scale[j]) for j in joint_order], dtype=np.float32)
    elif isinstance(raw_scale, (list, tuple)):
        by_name = dict(zip(act_names, raw_scale, strict=True))
        scale = np.array([float(by_name[j]) for j in joint_order], dtype=np.float32)
    else:
        scale = np.full(spec.dof, float(raw_scale), dtype=np.float32)
    stand_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "stand")
    if stand_id >= 0:
        default_q = np.asarray(m.key_qpos[stand_id, 7 : 7 + spec.dof], dtype=np.float32).copy()
    else:
        default_q = np.asarray(m.qpos0[7 : 7 + spec.dof], dtype=np.float32).copy()
    return scale, default_q


def _extract_declared_clip_sha(clip: Mapping[str, Any], idx: int) -> str | None:
    found: dict[str, str] = {}
    for key in ("sha256", "npz_sha256", "file_sha256"):
        if key in clip and clip[key] is not None:
            raw = clip[key]
            if not isinstance(raw, str):
                raise ValueError(f"Evaluation manifest clip[{idx}].{key} must be a 64-hex string, got {raw!r}")
            norm = raw.strip().lower()
            if len(norm) != 64 or any(c not in "0123456789abcdef" for c in norm):
                raise ValueError(f"Evaluation manifest clip[{idx}].{key} has invalid SHA-256 format: {raw!r}")
            found[key] = norm
    if len(set(found.values())) > 1:
        raise ValueError(f"Evaluation manifest clip[{idx}] has conflicting SHA-256 fields: {found}")
    return next(iter(found.values()), None)


def _extract_declared_clip_frames(clip: Mapping[str, Any], idx: int) -> int | None:
    found: dict[str, int] = {}
    for key in ("num_frames", "frame_count", "frames", "length"):
        if key in clip and clip[key] is not None:
            raw = clip[key]
            if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
                raise ValueError(f"Evaluation manifest clip[{idx}].{key} must be a positive int, got {raw!r}")
            found[key] = int(raw)
    if len(set(found.values())) > 1:
        raise ValueError(f"Evaluation manifest clip[{idx}] has conflicting frame-count fields: {found}")
    return next(iter(found.values()), None)


def _load_selected_clips_packed(
    manifest_file: Path,
    selected_indices: Sequence[int],
    *,
    spec: RobotSpec,
    motion_store_dir: Path | str | None = None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Load selected clips into packed ``(sum_frames, spec.ref_width)`` float32 after verifying clip identity & ABI."""
    manifest_doc = json.loads(manifest_file.read_text(encoding="utf-8"))
    clips = manifest_doc.get("clips") or []
    manifest_bodies = list(manifest_doc.get("body_order") or spec.bodies)
    manifest_joints = list(manifest_doc.get("joint_order") or spec.joints)
    if tuple(manifest_bodies) != spec.bodies or tuple(manifest_joints) != spec.joints:
        raise ValueError(
            f"Manifest body/joint order does not match RobotSpec {spec.name!r}"
        )

    if motion_store_dir is not None:
        all_ends, arrays = _validate_store_manifest_binding(
            Path(motion_store_dir).expanduser().resolve(), manifest_file, spec
        )
        starts = np.concatenate(([0], all_ends[:-1]))
        chunks: list[np.ndarray] = []
        lengths: list[int] = []
        for idx in selected_indices:
            s, e = int(starts[idx]), int(all_ends[idx])
            chunks.append(pack({k: arrays[k][s:e] for k in _REQUIRED_CLIP_KEYS}, spec=spec))
            lengths.append(e - s)
        return (
            np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32),
            np.asarray(lengths, dtype=np.int64),
            True,
        )

    nb, dof = len(spec.bodies), spec.dof
    expected_tails = {
        "body_pos_w": (nb, 3),
        "body_quat_w": (nb, 4),
        "body_lin_vel_w": (nb, 3),
        "body_ang_vel_w": (nb, 3),
        "joint_pos": (dof,),
        "joint_vel": (dof,),
    }
    manifest_fps = manifest_doc.get("fps")
    if manifest_fps is not None and (isinstance(manifest_fps, bool) or not isinstance(manifest_fps, (int, float)) or float(manifest_fps) <= 0):
        raise ValueError(f"Evaluation manifest has invalid top-level fps: {manifest_fps!r}")

    all_verified = True
    chunks = []
    lengths = []
    for idx in selected_indices:
        clip = clips[idx]
        if not isinstance(clip, Mapping) or not isinstance(clip.get("path"), str) or not clip["path"]:
            raise ValueError(f"Evaluation manifest clip[{idx}] missing valid 'path'")
        rel_path = Path(clip["path"])
        if rel_path.is_absolute() or ".." in rel_path.parts:
            raise ValueError(f"Evaluation manifest clip[{idx}] path escapes manifest directory: {clip['path']!r}")
        clip_path = manifest_file.parent / rel_path
        if not clip_path.is_file():
            raise FileNotFoundError(
                f"Evaluation clip archive missing: {clip_path} "
                "(pass --motion-store-dir / --mmap-sidecar if clips are stored only in an mmap sidecar)"
            )

        declared_sha = _extract_declared_clip_sha(clip, idx)
        if declared_sha is not None:
            actual_sha = sha256_file(clip_path)
            if actual_sha != declared_sha:
                raise ValueError(
                    f"Evaluation clip[{idx}] ({clip_path}) SHA-256 mismatch: "
                    f"manifest expects {declared_sha}, got {actual_sha}"
                )
        else:
            all_verified = False

        declared_frames = _extract_declared_clip_frames(clip, idx)
        if declared_frames is None:
            all_verified = False

        clip_fps = clip.get("fps")
        if clip_fps is not None:
            if isinstance(clip_fps, bool) or not isinstance(clip_fps, (int, float)) or float(clip_fps) <= 0:
                raise ValueError(f"Evaluation manifest clip[{idx}] has invalid fps: {clip_fps!r}")
            if manifest_fps is not None and not math.isclose(float(clip_fps), float(manifest_fps), rel_tol=0.0, abs_tol=1e-4):
                raise ValueError(
                    f"Evaluation manifest clip[{idx}] fps ({clip_fps}) != manifest fps ({manifest_fps})"
                )
        expected_fps = clip_fps if clip_fps is not None else manifest_fps

        with np.load(clip_path, allow_pickle=False) as raw:
            missing_keys = [k for k in _REQUIRED_CLIP_KEYS if k not in raw.files]
            if missing_keys:
                raise ValueError(f"Evaluation clip[{idx}] ({clip_path}) missing required fields: {missing_keys}")
            if expected_fps is not None and "fps" in raw.files:
                raw_fps = np.asarray(raw["fps"])
                if raw_fps.size != 1 or not math.isclose(float(raw_fps.reshape(-1)[0]), float(expected_fps), rel_tol=0.0, abs_tol=1e-4):
                    raise ValueError(
                        f"Evaluation clip[{idx}] ({clip_path}) NPZ fps ({raw_fps!r}) != declared fps ({expected_fps})"
                    )

            fields: dict[str, np.ndarray] = {}
            frame_count: int | None = None
            for k in _REQUIRED_CLIP_KEYS:
                arr = np.asarray(raw[k], dtype=np.float32)
                if arr.ndim != 1 + len(expected_tails[k]) or tuple(arr.shape[1:]) != expected_tails[k]:
                    raise ValueError(
                        f"Evaluation clip[{idx}] ({clip_path}) field {k!r} shape {tuple(arr.shape)} "
                        f"does not match RobotSpec {spec.name!r} tail {expected_tails[k]}"
                    )
                if frame_count is None:
                    frame_count = int(arr.shape[0])
                elif int(arr.shape[0]) != frame_count:
                    raise ValueError(
                        f"Evaluation clip[{idx}] ({clip_path}) field {k!r} length {arr.shape[0]} != {frame_count}"
                    )
                if not np.isfinite(arr).all():
                    raise ValueError(f"Evaluation clip[{idx}] ({clip_path}) field {k!r} contains non-finite values")
                fields[k] = arr

        assert frame_count is not None
        if frame_count < 2:
            raise ValueError(f"Evaluation clip[{idx}] ({clip_path}) has < 2 frames ({frame_count})")
        if declared_frames is not None and frame_count != declared_frames:
            raise ValueError(
                f"Evaluation clip[{idx}] ({clip_path}) frame count ({frame_count}) != "
                f"manifest declared ({declared_frames})"
            )

        packed = pack(fields, spec=spec)
        chunks.append(packed)
        lengths.append(frame_count)
    return (
        np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32),
        np.asarray(lengths, dtype=np.int64),
        all_verified,
    )


class _CpuMujocoEvalEnv:
    """Deterministic native CPU MuJoCo evaluation adapter matching ``flashmimic.engine.mdp`` 1:1."""

    def __init__(
        self,
        xml_path: Path | str,
        ref_np: np.ndarray,
        clip_lengths: np.ndarray,
        cfg: Mapping[str, Any],
        *,
        spec: RobotSpec,
    ) -> None:
        self.spec = spec
        self.device = torch.device("cpu")
        self.num_envs = int(len(clip_lengths))
        self._m = mujoco.MjModel.from_xml_path(str(xml_path))
        self.mj_model = self._m
        self._datas = [mujoco.MjData(self._m) for _ in range(self.num_envs)]
        self._body_ids = np.array([self._m.body(b).id for b in spec.bodies], dtype=np.int64)
        self._substeps = max(
            1, int(round(float(cfg["env"].get("ctrl_dt", 0.02)) / float(cfg["env"].get("sim_dt", 0.005))))
        )

        action_cfg = cfg["env"]["actions"]["joint_pos"]
        self._scale, self._default_q = _extract_drive_cpu(self._m, action_cfg, spec=spec)
        self._vff = np.asarray(
            spec.resolve_vff(action_cfg.get("reference_velocity_feedforward")), dtype=np.float32
        )
        self._order = np.asarray(spec.policy_to_joint, dtype=np.int64)
        self._gain = float(action_cfg.get("normalized_action_gain", 2.25))
        raw_gmax = action_cfg.get("normalized_action_gain_max", self._gain)
        self._gain_max = float(self._gain if raw_gmax is None else raw_gmax)
        self._clip_val = float(action_cfg.get("action_clip_value", 20.0))
        self._yaw_limit = spec.yaw_limit

        motion_params = cfg["env"]["commands"]["motion"]["params"]
        raw_offsets = motion_params.get("future_frame_offsets") or cfg.get("flashmimic", {}).get(
            "future_frame_offsets"
        )
        if raw_offsets is not None:
            self._future_offsets = np.asarray([int(x) for x in raw_offsets], dtype=np.int64)
        else:
            step = max(1, int(round(float(motion_params.get("dt_future_ref_frames", 0.1)) / 0.02)))
            self._future_offsets = np.arange(1, 11, dtype=np.int64) * step

        self._ref = ref_np
        self._clip_lengths = np.asarray(clip_lengths, dtype=np.int64)
        self._clip_ends = np.cumsum(self._clip_lengths, dtype=np.int64)
        self._clip_offsets = np.concatenate(([0], self._clip_ends[:-1]))
        self._frames = self._clip_offsets.copy()
        self._last_action = np.zeros((self.num_envs, spec.dof), dtype=np.float32)
        self._obs = np.zeros((self.num_envs, spec.actor_dim), dtype=np.float32)
        self._autoreset = False

        self.command = SimpleNamespace(
            cfg=SimpleNamespace(body_names=spec.bodies),
            anchor_body_idx=0,
            motion=SimpleNamespace(clip_lengths=self._clip_lengths),
            time_steps=torch.as_tensor(self._frames, dtype=torch.int64),
            body_pos_w=torch.zeros((self.num_envs, len(spec.bodies), 3), dtype=torch.float32),
            body_quat_w=torch.zeros((self.num_envs, len(spec.bodies), 4), dtype=torch.float32),
            robot_body_pos_w=torch.zeros((self.num_envs, len(spec.bodies), 3), dtype=torch.float32),
            robot_body_quat_w=torch.zeros((self.num_envs, len(spec.bodies), 4), dtype=torch.float32),
            joint_pos=torch.zeros((self.num_envs, spec.dof), dtype=torch.float32),
            robot_joint_pos=torch.zeros((self.num_envs, spec.dof), dtype=torch.float32),
        )
        self.state: Any = None

    def set_autoreset(self, enabled: bool) -> None:
        self._autoreset = bool(enabled)

    def seed(self, seed: int) -> None:
        del seed

    def _reset_lane(self, i: int) -> None:
        f = int(self._clip_offsets[i])
        self._frames[i] = f
        self._last_action[i].fill(0.0)
        d = self._datas[i]
        mujoco.mj_resetData(self._m, d)
        row = self._ref[f]
        d.qpos[:7] = row[:7]
        d.qpos[7 : 7 + self.spec.dof] = row[182 : 182 + self.spec.dof]
        root_q = row[3:7].astype(np.float64)
        d.qvel[:3] = row[7:10]
        d.qvel[3:6] = _quat_rot_inv_np(root_q, row[10:13].astype(np.float64))
        d.qvel[6 : 6 + self.spec.dof] = row[182 + self.spec.dof : 182 + 2 * self.spec.dof]
        d.ctrl[: self.spec.dof] = d.qpos[7 : 7 + self.spec.dof]
        mujoco.mj_forward(self._m, d)
        self._update_obs_lane(i, reset=True)

    def _push_hist(self, i: int, start: int, width: int, val: np.ndarray, *, reset: bool) -> None:
        obs = self._obs[i]
        if reset:
            for h in range(10):
                obs[start + h * width : start + (h + 1) * width] = val
        else:
            obs[start : start + 9 * width] = obs[start + width : start + 10 * width]
            obs[start + 9 * width : start + 10 * width] = val

    def _update_obs_lane(self, i: int, *, reset: bool) -> None:
        dof = self.spec.dof
        d = self._datas[i]
        f = int(self._frames[i])
        last = int(self._clip_ends[i] - 1)
        row = self._ref[f]
        robot_q = d.qpos[3:7].astype(np.float64)
        goal_q = row[3:7].astype(np.float64)

        ang_vel = d.qvel[3:6].astype(np.float32)
        jpos_rel = (d.qpos[7 : 7 + dof][self._order] - self._default_q[self._order]).astype(np.float32)
        jvel_rel = d.qvel[6 : 6 + dof][self._order].astype(np.float32)
        act_pol = self._last_action[i]
        grav = _quat_rot_inv_np(robot_q, np.array([0.0, 0.0, -1.0], dtype=np.float64)).astype(np.float32)
        rel_rot = _quat_to_mat6_np(_quat_mul_np(_quat_inv_np(robot_q), goal_q))

        self._push_hist(i, 0, 3, ang_vel, reset=reset)
        self._push_hist(i, 30, dof, jpos_rel, reset=reset)
        self._push_hist(i, 30 + 10 * dof, dof, jvel_rel, reset=reset)
        self._push_hist(i, 30 + 20 * dof, dof, act_pol, reset=reset)
        self._push_hist(i, 30 + 30 * dof, 3, grav, reset=reset)
        self._push_hist(i, 60 + 30 * dof, 6, rel_rot, reset=reset)

        ref_q_off = 120 + 30 * dof
        self._obs[i, ref_q_off : ref_q_off + dof] = row[182 : 182 + dof][self._order]

        goal_off = 120 + 31 * dof
        stride = 15 + 2 * dof
        inv_yaw = _quat_inv_np(_quat_yaw_np(goal_q))
        rf_pos = row[:3].astype(np.float64)
        for t in range(10):
            g = min(last, f + int(self._future_offsets[t]))
            grow = self._ref[g]
            fq = grow[3:7].astype(np.float64)
            k0 = goal_off + t * stride
            self._obs[i, k0 : k0 + 3] = _quat_rot_np(inv_yaw, grow[:3].astype(np.float64) - rf_pos)
            self._obs[i, k0 + 3 : k0 + 9] = _quat_to_mat6_np(_quat_mul_np(inv_yaw, fq))
            self._obs[i, k0 + 9 : k0 + 12] = _quat_rot_inv_np(fq, grow[7:10].astype(np.float64))
            self._obs[i, k0 + 12 : k0 + 15] = _quat_rot_inv_np(fq, grow[10:13].astype(np.float64))
            self._obs[i, k0 + 15 : k0 + 15 + dof] = grow[182 : 182 + dof][self._order]
            self._obs[i, k0 + 15 + dof : k0 + 15 + 2 * dof] = (
                0.1 * grow[182 + dof : 182 + 2 * dof][self._order]
            )

    def _sync_command(self) -> None:
        nb = len(self.spec.bodies)
        dof = self.spec.dof
        ref_rows = self._ref[self._frames]
        bodies = ref_rows[:, : 13 * nb].reshape(self.num_envs, nb, 13)
        self.command.time_steps = torch.as_tensor(self._frames.copy(), dtype=torch.int64)
        self.command.body_pos_w = torch.from_numpy(bodies[:, :, :3].copy())
        self.command.body_quat_w = torch.from_numpy(bodies[:, :, 3:7].copy())
        self.command.joint_pos = torch.from_numpy(ref_rows[:, 182 : 182 + dof].copy())
        sim_pos = np.stack([d.xpos[self._body_ids] for d in self._datas], axis=0).astype(np.float32)
        sim_quat = np.stack([d.xquat[self._body_ids] for d in self._datas], axis=0).astype(np.float32)
        sim_q = np.stack([d.qpos[7 : 7 + dof] for d in self._datas], axis=0).astype(np.float32)
        self.command.robot_body_pos_w = torch.from_numpy(sim_pos)
        self.command.robot_body_quat_w = torch.from_numpy(sim_quat)
        self.command.robot_joint_pos = torch.from_numpy(sim_q)

    def init_state(self) -> None:
        self.reset()

    def reset(self, *, seed: int | None = None, env_ids: torch.Tensor | None = None) -> None:
        del seed
        lanes = range(self.num_envs) if env_ids is None else [int(x) for x in env_ids.tolist()]
        for i in lanes:
            self._reset_lane(i)
        self._sync_command()
        self.state = SimpleNamespace(
            obs={"obs": torch.from_numpy(self._obs.copy())},
            reward=torch.zeros(self.num_envs, dtype=torch.float32),
            terminated=torch.zeros(self.num_envs, dtype=torch.bool),
            truncated=torch.zeros(self.num_envs, dtype=torch.bool),
        )

    def step(self, action: torch.Tensor) -> Any:
        dof = self.spec.dof
        u_np = action.detach().cpu().numpy().astype(np.float32)
        ref_q_off = 120 + 30 * dof
        vff_dq_off = 135 + 32 * dof
        truncated = np.zeros(self.num_envs, dtype=bool)
        for i in range(self.num_envs):
            obs_i = self._obs[i]
            u = u_np[i]
            ref_q_pol = obs_i[ref_q_off : ref_q_off + dof]
            dq_ref_pol = 10.0 * obs_i[vff_dq_off : vff_dq_off + dof]
            def_pol = self._default_q[self._order]
            sc_pol = self._scale[self._order]
            vff_pol = self._vff[self._order]
            base = (ref_q_pol - def_pol) / sc_pol + vff_pol * dq_ref_pol / sc_pol
            phys = np.clip(
                base + self._gain * u + (self._gain_max - self._gain) * (u * u * u),
                -self._clip_val,
                self._clip_val,
            ).astype(np.float32)
            self._last_action[i] = phys
            target = np.empty(dof, dtype=np.float32)
            target[self._order] = def_pol + sc_pol * phys
            if self._yaw_limit is not None:
                yi, ylo, yhi = self._yaw_limit
                target[yi] = float(np.clip(target[yi], ylo, yhi))
            d = self._datas[i]
            d.ctrl[:dof] = target
            for _ in range(self._substeps):
                mujoco.mj_step(self._m, d)
            # Refresh xpos/xquat to match post-step qpos (eliminates 1-substep FK lag from mj_step1/mj_step2).
            mujoco.mj_kinematics(self._m, d)
            last = int(self._clip_ends[i] - 1)
            if self._frames[i] < last:
                self._frames[i] += 1
            else:
                truncated[i] = True
            self._update_obs_lane(i, reset=False)
        self._sync_command()
        self.state = SimpleNamespace(
            obs={"obs": torch.from_numpy(self._obs.copy())},
            reward=torch.zeros(self.num_envs, dtype=torch.float32),
            terminated=torch.zeros(self.num_envs, dtype=torch.bool),
            truncated=torch.from_numpy(truncated),
        )
        return self.state

    def close(self) -> None:
        return None


class _MjwarpDirectEvalEnv:
    """Deterministic batched MJWarp evaluation adapter backed by ``flashmimic.engine.sim.Engine``."""

    def __init__(
        self,
        xml_path: Path | str,
        ref_np: np.ndarray,
        clip_lengths: np.ndarray,
        cfg: Mapping[str, Any],
        *,
        spec: RobotSpec,
        device: torch.device,
    ) -> None:
        import warp as wp

        from flashmimic.engine.sim import Engine, model as build_sim_model

        wp.init()
        self.spec = spec
        self.device = device
        self.num_envs = int(len(clip_lengths))
        self._clip_lengths = np.asarray(clip_lengths, dtype=np.int64)
        self._ends = np.cumsum(self._clip_lengths, dtype=np.int64)
        ref_dev = torch.from_numpy(np.ascontiguousarray(ref_np, dtype=np.float32)).to(device=device)

        env_cfg = cfg["env"]
        action_cfg = env_cfg["actions"]["joint_pos"]
        motion_params = env_cfg["commands"]["motion"]["params"]
        fm_cfg = cfg.get("flashmimic") or {}
        raw_offsets = motion_params.get("future_frame_offsets") or fm_cfg.get("future_frame_offsets")
        vff = spec.resolve_vff(action_cfg.get("reference_velocity_feedforward"))
        seed = int(env_cfg.get("seed", 7))
        njmax = int(env_cfg.get("mjwarp_njmax") or fm_cfg.get("mjwarp_njmax") or 768)
        nconmax = int(env_cfg.get("mjwarp_nconmax") or fm_cfg.get("mjwarp_nconmax") or 64)

        m, drive = build_sim_model(xml_path, action_cfg, spec=spec)
        self.mj_model = m
        self._wp = wp
        with wp.ScopedDevice(str(device)):
            self._engine = Engine(
                m,
                drive,
                ref_dev,
                self._ends,
                n=self.num_envs,
                train=False,
                seed=seed,
                njmax=njmax,
                nconmax=nconmax,
                future_offsets=raw_offsets,
                spec=spec,
                vff=vff,
            )
        self._body_ids_t = self._engine.ids.long()
        self.command = SimpleNamespace(
            cfg=SimpleNamespace(body_names=spec.bodies),
            anchor_body_idx=0,
            motion=SimpleNamespace(clip_lengths=self._clip_lengths),
            time_steps=self._engine.frame.long().clone(),
            body_pos_w=torch.zeros((self.num_envs, len(spec.bodies), 3), device=device),
            body_quat_w=torch.zeros((self.num_envs, len(spec.bodies), 4), device=device),
            robot_body_pos_w=torch.zeros((self.num_envs, len(spec.bodies), 3), device=device),
            robot_body_quat_w=torch.zeros((self.num_envs, len(spec.bodies), 4), device=device),
            joint_pos=torch.zeros((self.num_envs, spec.dof), device=device),
            robot_joint_pos=torch.zeros((self.num_envs, spec.dof), device=device),
        )
        self.state: Any = None

    def set_autoreset(self, enabled: bool) -> None:
        del enabled

    def seed(self, seed: int) -> None:
        del seed

    def _sync_command(self) -> None:
        nb = len(self.spec.bodies)
        dof = self.spec.dof
        frames = self._engine.frame.long()
        ref_rows = self._engine.ref[frames]
        bodies = ref_rows[:, : 13 * nb].reshape(self.num_envs, nb, 13)
        self.command.time_steps = frames.clone()
        self.command.body_pos_w = bodies[:, :, :3].clone()
        self.command.body_quat_w = bodies[:, :, 3:7].clone()
        self.command.joint_pos = ref_rows[:, 182 : 182 + dof].clone()
        self.command.robot_body_pos_w = self._engine.pos[:, self._body_ids_t].clone()
        self.command.robot_body_quat_w = self._engine.rot[:, self._body_ids_t].clone()
        self.command.robot_joint_pos = self._engine.q[:, 7 : 7 + dof].clone()

    def init_state(self) -> None:
        self.reset()

    def reset(self, *, seed: int | None = None, env_ids: torch.Tensor | None = None) -> None:
        del seed
        if env_ids is None:
            with self._wp.ScopedDevice(str(self.device)):
                self._engine.reset()
        self._sync_command()
        self.state = SimpleNamespace(
            obs={"obs": self._engine.obs.clone()},
            reward=torch.zeros(self.num_envs, device=self.device, dtype=torch.float32),
            terminated=torch.zeros(self.num_envs, device=self.device, dtype=torch.bool),
            truncated=torch.zeros(self.num_envs, device=self.device, dtype=torch.bool),
        )

    def step(self, action: torch.Tensor) -> Any:
        with self._wp.ScopedDevice(str(self.device)):
            self._engine.units.copy_(action.to(device=self.device, dtype=torch.float32))
            self._engine.step()
            self._engine.check()
        self._sync_command()
        self.state = SimpleNamespace(
            obs={"obs": self._engine.obs.clone()},
            reward=torch.zeros(self.num_envs, device=self.device, dtype=torch.float32),
            terminated=self._engine.flags[:, 0].bool().clone(),
            truncated=self._engine.flags[:, 2].bool().clone(),
        )
        return self.state

    def close(self) -> None:
        return None


def run_evaluation_rollout(
    *,
    env: Any,
    command: Any,
    policy_fn: Callable[[torch.Tensor], torch.Tensor],
    protocol: str,
    selected_indices: Sequence[int],
    motion_clip_indices: Sequence[int],
    clip_names: Sequence[str],
    output_dir: Path | str,
    seed: int = 7,
    max_steps: int | None = None,
    protocol_metadata: dict[str, Any] | None = None,
    checkpoint_metadata: dict[str, Any] | None = None,
    manifest_file: Path | str | None = None,
    manifest_sha256: str | None = None,
    start_monotonic: float | None = None,
    spec: RobotSpec = G1,
    actuator_alignment: Mapping[str, Any] | None = None,
    manifest_total_clips: int | None = None,
    clip_integrity_verified: bool | None = None,
) -> dict[str, Any]:
    """Execute a post-step same-frame aligned evaluation rollout and write summary/eval_summary/CSV/NPZ.

    Alignment contract:
      - At reset (``k = 0``), ``gmt.start`` initializes finite-difference velocity/acceleration
        tracking using frame 0 poses.
      - On each step ``k = 1..L-1`` (``tick = k - 1``), ``env.step(action)`` advances physics
        to ``sim(k)`` and advances ``command.time_steps`` to ``start + k`` (``ref(k)``).
      - Post-step alignment ``command.time_steps == start + k`` is verified explicitly on all
        active lanes before calling ``gmt.update`` and strict failure checks.
      - Clips that fail unified tracking freeze immediately on their failure frame; clips that
        neither terminate nor reach clip end before ``max_steps`` are marked ``unresolved`` and
        never counted as ``unified_success`` or ``native_success``.
    """
    if protocol not in ("supermimic", "strict"):
        raise ValueError(
            f"Unsupported evaluation protocol {protocol!r}; expected 'supermimic' or 'strict'"
        )
    validated_max_steps = _validate_max_steps(max_steps)

    selected = [int(i) for i in selected_indices]
    motion_indices = [int(i) for i in motion_clip_indices]
    names_list = [str(name) for name in clip_names]
    n = len(selected)
    if n == 0 or len(motion_indices) != n or len(names_list) != n:
        raise ValueError(
            "selected_indices, motion_clip_indices, and clip_names must share non-empty length"
        )

    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic() if start_monotonic is None else float(start_monotonic)

    env.set_autoreset(False)
    batch_seed = int(seed) * 100000
    if env.state is None:
        env.init_state()
    env.reset(seed=batch_seed)

    body_names = list(command.cfg.body_names)
    if tuple(body_names) == BODY_NAMES or tuple(body_names) == spec.bodies:
        body_perm = None
    elif set(BODY_NAMES).issubset(set(body_names)):
        body_perm = torch.tensor(
            [body_names.index(b) for b in BODY_NAMES], dtype=torch.long, device=env.device
        )
    else:
        body_perm = torch.tensor(
            [body_names.index(b) for b in spec.bodies], dtype=torch.long, device=env.device
        )

    def _ordered_bodies(pos: torch.Tensor, quat: torch.Tensor):
        if body_perm is not None:
            pos = pos.index_select(1, body_perm)
            quat = quat.index_select(1, body_perm)
        return pos, quat_wxyz_to_mat(quat)

    start_frames = command.time_steps.clone().to(device=env.device, dtype=torch.int64)
    clip_lengths_arr = np.asarray(command.motion.clip_lengths[motion_indices], dtype=np.int64)
    clip_lengths_t = torch.as_tensor(clip_lengths_arr, device=env.device, dtype=torch.int64)
    clip_ends = start_frames + (clip_lengths_t - 1).clamp_min(0)

    clip_ids_t = torch.arange(n, dtype=torch.long, device=env.device)
    gmt = GMTAccumulator(n, env.device)
    sim_p0, sim_R0 = _ordered_bodies(command.robot_body_pos_w, command.robot_body_quat_w)
    ref_p0, ref_R0 = _ordered_bodies(command.body_pos_w, command.body_quat_w)
    gmt.start(clip_ids_t, sim_p0, sim_R0, ref_p0, ref_R0)

    reached_end = clip_lengths_t <= 1
    active = ~reached_end
    steps = torch.zeros(n, device=env.device, dtype=torch.int64)
    returns = torch.zeros(n, device=env.device, dtype=torch.float64)
    errors = torch.zeros((n, len(GEOMETRY_METRICS)), device=env.device, dtype=torch.float64)
    terminated = torch.zeros(n, device=env.device, dtype=torch.bool)
    truncated = reached_end.clone()
    failed_strict = torch.zeros(n, device=env.device, dtype=torch.bool)
    failed_native = torch.zeros(n, device=env.device, dtype=torch.bool)
    native_fail_frame = torch.full((n,), -1, device=env.device, dtype=torch.int64)

    max_clip_transitions = int((clip_lengths_t - 1).clamp_min(0).max().item())
    total_steps = max_clip_transitions if validated_max_steps is None else validated_max_steps

    control_steps = 0
    for tick in range(total_steps):
        if not bool(active.any()):
            break
        k = tick + 1

        action = policy_fn(env.state.obs["obs"])
        action = action.masked_fill(~active[:, None], 0.0)
        env.seed(batch_seed * 100000 + k)
        state = env.step(action.contiguous())
        control_steps = k

        active_rows = active.nonzero(as_tuple=False).flatten()
        if active_rows.numel() > 0:
            expected_steps = start_frames[active_rows] + k
            actual_steps = command.time_steps[active_rows].to(device=env.device, dtype=torch.int64)
            if not bool(torch.equal(actual_steps, expected_steps)):
                raise RuntimeError(
                    f"Post-step temporal alignment mismatch at step k={k}: "
                    f"expected command.time_steps={expected_steps.tolist()}, got {actual_steps.tolist()}"
                )

            ref_pos_post = command.body_pos_w
            ref_quat_post = command.body_quat_w
            ref_joint_post = command.joint_pos
            sim_p, sim_R = _ordered_bodies(
                command.robot_body_pos_w[active_rows], command.robot_body_quat_w[active_rows]
            )
            ref_p, ref_R = _ordered_bodies(ref_pos_post[active_rows], ref_quat_post[active_rows])
            failed_u_rows = gmt.update(active_rows, sim_p, sim_R, ref_p, ref_R)

            if protocol == "strict":
                rel_pos = getattr(command, "body_pos_relative_w", None)
                if rel_pos is not None:
                    rel_pos_rows = rel_pos[active_rows]
                    if body_perm is not None:
                        rel_pos_rows = rel_pos_rows.index_select(1, body_perm)
                else:
                    rel_pos_rows = None
                running_z = getattr(command, "running_ref_root_height", None)
                ref_root_z_rows = running_z[active_rows] if running_z is not None else None
                strict_terms = strict_failure_terms(
                    sim_p,
                    sim_R,
                    ref_p,
                    ref_R,
                    ref_body_pos_relative_w=rel_pos_rows,
                    ref_root_z=ref_root_z_rows,
                )
                failed_s_rows = (
                    strict_terms["anchor_pos"]
                    | strict_terms["anchor_ori"]
                    | strict_terms["ee_body_pos"]
                    | strict_terms["foot_pos_xyz"]
                )
            else:
                failed_s_rows = torch.zeros_like(failed_u_rows)

            failed_native_rows = failed_s_rows | failed_u_rows
            failed_strict[active_rows] |= failed_s_rows
            new_native = failed_native_rows & ~failed_native[active_rows]
            if bool(new_native.any()):
                native_fail_frame[active_rows[new_native]] = k
            failed_native[active_rows] |= failed_native_rows

            err = _geometry_errors(
                ref_pos_post, ref_quat_post, ref_joint_post, command, spec=spec
            )
            if not bool(torch.isfinite(err[active]).all() & torch.isfinite(state.reward[active]).all()):
                raise FloatingPointError("Non-finite geometry error or reward during evaluation")

            returns[active] += state.reward[active].double()
            errors[active] += err[active].double()
            steps[active] += 1

            at_clip_end_rows = actual_steps >= clip_ends[active_rows]
            reached_end[active_rows] |= at_clip_end_rows
            terminated[active_rows[failed_u_rows]] = True
            truncated[active_rows[at_clip_end_rows & ~failed_u_rows]] = True
            ended_rows = active_rows[failed_u_rows | at_clip_end_rows]
            active[ended_rows] = False

        if not bool(active.any()):
            break

        done = state.terminated | state.truncated
        if bool(done.any()) and bool(active.any()):
            reset_ids = (done & active).nonzero(as_tuple=False).flatten()
            if reset_ids.numel() > 0:
                env.reset(env_ids=reset_ids)

    per_clip_gmt = gmt.per_clip()
    failed_unified_np = per_clip_gmt["failed_unified"].astype(bool)
    failed_strict_np = failed_strict.cpu().numpy().astype(bool)
    failed_native_np = failed_strict_np | failed_unified_np
    reached_end_np = reached_end.cpu().numpy().astype(bool)
    unresolved_np = ~(reached_end_np | failed_unified_np)
    unified_success = reached_end_np & ~failed_unified_np
    native_success = reached_end_np & ~failed_native_np

    if bool((native_success & ~unified_success).any()):
        raise RuntimeError("Invariant violation: native_success must be a subset of unified_success")
    if bool((unresolved_np & (unified_success | native_success)).any()):
        raise RuntimeError(
            "Invariant violation: unresolved clips must never be counted as success"
        )

    formal_complete = not bool(unresolved_np.any())
    gmt_macro = gmt.macro_summary(per_clip_gmt)
    gmt_micro = gmt.micro_summary()

    write_csv(
        out / "per_clip.csv",
        names_list,
        per_clip_gmt,
        extra={
            "clip_index": np.asarray(selected, dtype=np.int64),
            "clip_length": clip_lengths_arr,
            "reached_end": reached_end_np.astype(np.int64),
            "unresolved": unresolved_np.astype(np.int64),
            "failed_strict": failed_strict_np.astype(np.int64),
            "failed_native": failed_native_np.astype(np.int64),
            "native_fail_frame": native_fail_frame.cpu().numpy(),
            "native_success": native_success.astype(np.int64),
            "unified_success": unified_success.astype(np.int64),
            "return": returns.cpu().numpy(),
        },
    )
    np.savez_compressed(
        out / "clips.npz",
        clip_indices=np.asarray(selected, dtype=np.int64),
        clip_lengths=clip_lengths_arr,
        steps=steps.cpu().numpy(),
        returns=returns.cpu().numpy(),
        errors_sum=errors.cpu().numpy(),
        terminated=terminated.cpu().numpy(),
        truncated=truncated.cpu().numpy(),
        reached_end=reached_end_np,
        unresolved=unresolved_np,
        failed_unified=failed_unified_np,
        failed_strict=failed_strict_np,
        failed_native=failed_native_np,
        native_fail_frame=native_fail_frame.cpu().numpy(),
        native_success=native_success,
        unified_success=unified_success,
        metric_names=np.asarray(GEOMETRY_METRICS),
    )

    geom_means = (errors / steps.clamp_min(1)[:, None]).mean(0).tolist()
    default_proto_meta = {
        "protocol": protocol,
        "active_terminations": list(
            STRICT_TERMINATION_NAMES if protocol == "strict" else TERMINATION_NAMES
        ),
        "native_failure_union": (
            "failed_strict | failed_unified" if protocol == "strict" else "failed_unified"
        ),
        "sliding_friction": 1.0,
        "obs_noise_enabled": False,
        "reset_perturbation_enabled": False,
        "action_latency_enabled": False,
        "alignment_clock": "post_step_same_frame_k_eq_1_to_L_minus_1",
    }
    proto_meta = dict(default_proto_meta)
    if protocol_metadata is not None:
        proto_meta.update(protocol_metadata)

    summary: dict[str, Any] = {
        "schema": "flashmimic.evaluation.v1",
        "protocol": protocol,
        "protocol_metadata": proto_meta,
        "checkpoint": dict(checkpoint_metadata or {}),
        "manifest": str(manifest_file) if manifest_file is not None else None,
        "manifest_sha256": manifest_sha256,
        "num_clips": n,
        "clip_indices": selected,
        "max_steps": validated_max_steps,
        "control_steps": control_steps,
        "total_evaluated_frames": int(gmt.frames.sum().item()),
        "formal_complete": formal_complete,
        "resolved_count": int((~unresolved_np).sum()),
        "unresolved_count": int(unresolved_np.sum()),
        "elapsed_seconds": round(time.monotonic() - start, 3),
        "return_mean": round(float(returns.mean().item()), 6),
        "gmt_metrics": gmt_macro,
        "gmt_metrics_macro": gmt_macro,
        "gmt_metrics_micro": gmt_micro,
        "geometry_clip_mean": dict(zip(GEOMETRY_METRICS, geom_means, strict=True)),
    }
    if formal_complete:
        summary["native_success_count"] = int(native_success.sum())
        summary["native_success_pct"] = round(float(native_success.mean() * 100.0), 4)
        summary["unified_success_count"] = int(unified_success.sum())
        summary["unified_success_pct"] = round(float(unified_success.mean() * 100.0), 4)
    else:
        summary["prefix_debug_stats"] = {
            "max_steps": validated_max_steps,
            "resolved_count": int((~unresolved_np).sum()),
            "unresolved_count": int(unresolved_np.sum()),
            "completed_unified_count": int(unified_success.sum()),
            "completed_native_count": int(native_success.sum()),
            "failed_unified_count": int(failed_unified_np.sum()),
            "failed_strict_count": int(failed_strict_np.sum()),
            "failed_native_count": int(failed_native_np.sum()),
        }

    # Exact clip conservation for check_eval.py (passed + failed + unresolved == total_clips).
    if protocol == "strict":
        passed_for_audit = int(native_success.sum())
        failed_for_audit = int(((~unresolved_np) & failed_native_np).sum())
    else:
        passed_for_audit = int(unified_success.sum())
        failed_for_audit = int(failed_unified_np.sum())
    eval_summary = _build_check_eval_summary(
        protocol=protocol,
        seed=seed,
        robot_name=spec.name,
        checkpoint_metadata=checkpoint_metadata,
        total_clips=n,
        passed_count=passed_for_audit,
        failed_count=failed_for_audit,
        unresolved_count=int(unresolved_np.sum()),
        gmt_macro=gmt_macro,
        root_drift_m=float(geom_means[0]),
        manifest_sha256=manifest_sha256,
        actuator_alignment=actuator_alignment,
        manifest_total_clips=manifest_total_clips,
        formal_complete=formal_complete,
        clip_integrity_verified=clip_integrity_verified,
    )

    atomic_json(out / "summary.json", summary)
    atomic_json(out / "eval_summary.json", eval_summary)
    return summary


def evaluate_policy(
    *,
    checkpoint_path: Path | str,
    manifest_path: Path | str,
    output_dir: Path | str,
    config_path: Path | str | None = None,
    protocol: str = "supermimic",
    clip_indices: Sequence[int] | None = None,
    max_clips: int | None = None,
    max_steps: int | None = None,
    seed: int = 7,
    ema_half_life: float | None = None,
    mesh_dir: Path | str | None = None,
    xml_path: Path | str | None = None,
    motion_store_dir: Path | str | None = None,
    materialize_selected: bool = False,
    device: str = "auto",
) -> dict[str, Any]:
    """Evaluate a FlashMimic policy checkpoint on a motion manifest and compute GMT metrics.

    Supports both newly trained FlashMimic checkpoints and portable actor packs on
    native CPU MuJoCo (``device="cpu"``) or GPU MJWarp (``device="cuda:0"``), writing
    ``summary.json``, ``eval_summary.json`` (for ``check_eval.py``), ``per_clip.csv``,
    and ``clips.npz``.
    """
    if protocol not in ("supermimic", "strict"):
        raise ValueError(
            f"Unsupported evaluation protocol {protocol!r}; expected 'supermimic' or 'strict'"
        )
    validated_max_steps = _validate_max_steps(max_steps)

    apply_runtime_config(mode="eval", warn_mps=False)

    manifest_file = Path(manifest_path).expanduser().resolve(strict=True)
    manifest_doc = json.loads(manifest_file.read_text(encoding="utf-8"))
    clips_list = manifest_doc.get("clips") or []
    total_clips = len(clips_list)
    if total_clips == 0:
        raise ValueError(f"Manifest contains zero clips: {manifest_file}")

    if clip_indices is not None:
        selected_indices = [int(i) for i in clip_indices]
    else:
        limit = total_clips if max_clips is None else min(int(max_clips), total_clips)
        selected_indices = list(range(limit))

    if not selected_indices or len(set(selected_indices)) != len(selected_indices):
        raise ValueError("Evaluation requires non-empty distinct clip indices")
    if any(i < 0 or i >= total_clips for i in selected_indices):
        raise ValueError(f"clip_indices out of range [0, {total_clips})")

    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()

    torch.set_num_threads(2)
    torch.manual_seed(int(seed))

    resolved_device_str = (
        ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else str(device)
    )
    dev = torch.device(resolved_device_str)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA device {resolved_device_str!r} requested, but CUDA is not available on this host; "
            "pass --device cpu (or --device auto) for native CPU MuJoCo evaluation."
        )
    if dev.type == "cuda":
        try:
            from unilab.base.process_device import configure_backend_process_device

            configure_backend_process_device("mjwarp", str(dev))
        except ImportError:
            pass

    restored = load_actor_checkpoint(
        checkpoint_path,
        config_path=config_path,
        device=dev,
        ema_half_life=ema_half_life,
    )
    spec = from_cfg(restored.config)
    if mesh_dir is not None:
        mesh_env = (
            "FLASHMIMIC_T800_MESH_DIR"
            if spec.name == "engineai_t800_25dof"
            else "FLASHMIMIC_G1_MESH_DIR"
        )
        os.environ[mesh_env] = str(Path(mesh_dir).expanduser().resolve())

    cfg = OmegaConf.create(restored.config)
    motion_manifest = manifest_file
    motion_clip_indices = selected_indices
    effective_store_dir = motion_store_dir
    if materialize_selected and effective_store_dir is None:
        cohort_dir = out / "selected-clips"
        cohort = prepare_evaluation_cohorts(
            manifest_file,
            cohort_dir,
            batch_size=len(selected_indices),
            global_clip_indices=selected_indices,
        )
        batch = cohort["batches"][0]
        motion_manifest = cohort_dir / batch["manifest"]
        motion_clip_indices = list(batch["local_clip_indices"])

    n = len(selected_indices)
    with open_dict(cfg):
        disable_training_terms(cfg)
        cfg.algo.num_envs = n
        cfg.env.seed = int(seed)
        cfg.env.autoreset_cuda_graph = False
        cfg.env.commands.motion.params.motion_file = str(motion_manifest)
        cfg.env.commands.motion.params.motion_rank = 0
        cfg.env.commands.motion.params.motion_world_size = 1
        cfg.env.commands.motion.params.motion_shard_clips = False
        cfg.env.commands.motion.params.global_mmap_sidecar = None
        cfg.env.commands.motion.params.global_mmap_trusted_receipt = None
        cfg.env.commands.motion.params.evaluation_clip_indices = motion_clip_indices
        if protocol == "supermimic":
            protocol_record = configure_supermimic(cfg)
        else:
            protocol_record = configure_strict(cfg)

    cfg_resolved = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(cfg_resolved, dict)

    if xml_path is not None:
        scene_file = str(Path(xml_path).expanduser().resolve(strict=True))
    else:
        raw_model_file = str(cfg_resolved.get("env", {}).get("scene", {}).get("model_file") or "")
        if raw_model_file == SCENE_URI or not raw_model_file:
            scene_file = str(
                materialize_scene(
                    robot=spec.name,
                    cache_root=out / "scene-cache",
                    mesh_dir=mesh_dir,
                )
            )
        elif "://" in raw_model_file:
            raise ValueError(
                f"Unsupported scene URI {raw_model_file!r}; expected {SCENE_URI!r} or a filesystem XML path."
            )
        else:
            scene_file = str(Path(raw_model_file).expanduser().resolve(strict=True))

    friction_scene = out / f"scene-{protocol}.xml"
    if friction_scene.exists():
        friction_scene.unlink()
    physics = materialize_friction_scene(scene_file, friction_scene, friction=1.0)
    eval_xml = physics["materialized"]["path"]

    ref_np, clip_lengths, clip_integrity_verified = _load_selected_clips_packed(
        motion_manifest,
        motion_clip_indices,
        spec=spec,
        motion_store_dir=effective_store_dir,
    )

    backend_label = "mjwarp_direct" if dev.type == "cuda" else "mujoco_cpu"
    protocol_metadata = {
        "protocol": protocol,
        "protocol_schema": protocol_record["schema"],
        "backend": backend_label,
        "robot": spec.name,
        "active_terminations": list(protocol_record["active_terminations"]),
        "native_failure_union": (
            "failed_strict | failed_unified" if protocol == "strict" else "failed_unified"
        ),
        "sliding_friction": float(physics["sliding_coefficient"]),
        "obs_noise_enabled": False,
        "reset_perturbation_enabled": False,
        "action_latency_enabled": False,
        "alignment_clock": "post_step_same_frame_k_eq_1_to_L_minus_1",
        "scene_sha256": physics["materialized"]["sha256"],
        "clip_integrity_verified": bool(clip_integrity_verified),
    }

    clip_names = [str(clips_list[idx].get("id", f"clip_{idx:06d}")) for idx in selected_indices]
    env: Any
    if dev.type == "cuda":
        env = _MjwarpDirectEvalEnv(
            eval_xml, ref_np, clip_lengths, cfg_resolved, spec=spec, device=dev
        )
    else:
        env = _CpuMujocoEvalEnv(eval_xml, ref_np, clip_lengths, cfg_resolved, spec=spec)

    actuator_alignment = _audit_actuator_pd_alignment(env.mj_model, cfg_resolved, spec=spec)
    protocol_metadata["actuator_alignment"] = actuator_alignment

    try:
        return run_evaluation_rollout(
            env=env,
            command=env.command,
            policy_fn=restored.deterministic_action,
            protocol=protocol,
            selected_indices=selected_indices,
            motion_clip_indices=list(range(n)),
            clip_names=clip_names,
            output_dir=out,
            seed=seed,
            max_steps=validated_max_steps,
            protocol_metadata=protocol_metadata,
            checkpoint_metadata=restored.metadata,
            manifest_file=manifest_file,
            manifest_sha256=sha256_file(manifest_file),
            start_monotonic=start,
            spec=spec,
            actuator_alignment=actuator_alignment,
            manifest_total_clips=total_clips,
            clip_integrity_verified=clip_integrity_verified,
        )
    finally:
        env.close()


__all__ = ["GEOMETRY_METRICS", "evaluate_policy", "run_evaluation_rollout"]
