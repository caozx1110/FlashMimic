#!/usr/bin/env python3
"""Optional pure-CPU interactive browser Sim2Sim viewer for FlashMimic (MuJoCo + ONNXRuntime + Viser).

Install optional viewer dependencies with:
    pip install -e ".[viewer]"

HARD ZERO-TRUST INVARIANT:
  This script MUST NOT import ``torch``, ``unilab``, ``unisim``, ``mjwarp``,
  ``mujoco_warp``, ``warp``, ``tkinter``, or ``mujoco.viewer``. It executes the
  exact same ``Sim2SimRolloutSession`` from ``deploy/sim2sim_core.py`` used by
  offline ``deploy/sim2sim_mujoco.py``, guaranteeing 1:1 stepping parity.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from queue import Queue
import sys
import tempfile
import time
from typing import Any

import mujoco
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from flashmimic_contract import (  # noqa: E402
    SONIC_JOINT_ORDER,
    quat_apply,
    quat_mul,
    quat_normalize,
)
from sim2sim_core import (  # noqa: E402
    LoadedMotionClip,
    Sim2SimRolloutSession,
    Sim2SimStepResult,
    assert_zero_trust_imports,
    build_native_scene_xml,
    create_ort_session,
    default_scene_xml,
    load_decoder_from_deploy_yaml,
    load_motion_clip,
    resolve_mesh_dir,
    verify_motion_pack_lookahead,
    verify_mujoco_model_contract,
    verify_standalone_motion_agreement,
    write_telemetry_csv,
)

DESKTOP_FORBIDDEN: tuple[str, ...] = ("tkinter", "mujoco.viewer")


def assert_runtime() -> None:
    """Enforce pure-CPU zero-trust runtime without training or desktop GUI frameworks."""
    assert_zero_trust_imports(extra_forbidden=DESKTOP_FORBIDDEN)


assert_runtime()

TITLE = "FlashMimic · Unitree G1 Sim2Sim Viewer"
DT = 0.02
PUSH_DIRECTIONS: dict[str, tuple[float, float, float]] = {
    "+X": (1.0, 0.0, 0.0),
    "-X": (-1.0, 0.0, 0.0),
    "+Y": (0.0, 1.0, 0.0),
    "-Y": (0.0, -1.0, 0.0),
}
HIP_PITCH_INDICES: tuple[int, ...] = tuple(
    i for i, name in enumerate(SONIC_JOINT_ORDER) if "hip_pitch" in name
)
REFERENCE_MODES: tuple[str, ...] = ("off", "overlay", "side")
REFERENCE_MODE_LABELS: dict[str, str] = {
    "off": "Off",
    "overlay": "Overlay",
    "side": "Side-by-Side (+1.2 m)",
}


@dataclass(frozen=True)
class MotionEntry:
    name: str
    bin_path: Path | None
    npz_path: Path | None
    duration_s: float | None = None


def resolve_motion_manifest(motion_arg: Path, motions_dir: Path | None = None) -> Path | None:
    """Locate the motion pack manifest.json governing ``motion_arg`` / ``motions_dir``, if present."""
    if motion_arg.is_dir():
        cand = motion_arg.resolve() / "manifest.json"
        return cand if cand.is_file() else None
    if motion_arg.is_file():
        resolved = motion_arg.resolve()
        if resolved.name == "manifest.json":
            return resolved
        if motions_dir is not None:
            cand = motions_dir.resolve() / "manifest.json"
            if cand.is_file():
                return cand
        return None
    if motions_dir is not None:
        cand = motions_dir.resolve() / "manifest.json"
        return cand if cand.is_file() else None
    return None


def discover_motions(motion_arg: Path, motions_dir: Path | None = None) -> tuple[list[MotionEntry], int]:
    """Resolve one or more motion clips from a file, directory, or manifest.json."""
    entries: list[MotionEntry] = []

    def _collect_from_dir(directory: Path) -> list[MotionEntry]:
        found: list[MotionEntry] = []
        manifest_path = directory / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for item in manifest.get("clips", []):
                cname = str(item["name"])
                bpath = directory / item["bin_file"] if item.get("bin_file") else None
                npath = directory / item["npz_file"] if item.get("npz_file") else None
                dur = float(item["duration_s"]) if item.get("duration_s") is not None else None
                found.append(MotionEntry(name=cname, bin_path=bpath, npz_path=npath, duration_s=dur))
            if found:
                return found
        bins = sorted(directory.glob("*.bin"))
        if bins:
            for bpath in bins:
                npath = bpath.with_suffix(".npz")
                found.append(
                    MotionEntry(
                        name=bpath.stem,
                        bin_path=bpath,
                        npz_path=npath if npath.is_file() else None,
                    )
                )
            return found
        for npath in sorted(directory.glob("*.npz")):
            found.append(MotionEntry(name=npath.stem, bin_path=None, npz_path=npath))
        return found

    if motions_dir is not None:
        resolved_dir = motions_dir.resolve()
        if not resolved_dir.is_dir():
            raise FileNotFoundError(f"Motions directory not found: {resolved_dir}")
        entries = _collect_from_dir(resolved_dir)
        if not entries:
            raise ValueError(f"No motion packs (.bin/.npz) found in {resolved_dir}")

    if motion_arg.is_dir():
        entries = _collect_from_dir(motion_arg.resolve())
        if not entries:
            raise ValueError(f"No motion packs (.bin/.npz) found in {motion_arg}")
        return entries, 0

    if motion_arg.is_file():
        resolved_file = motion_arg.resolve()
        if resolved_file.name == "manifest.json":
            entries = _collect_from_dir(resolved_file.parent)
            if not entries:
                raise ValueError(f"No clips listed in {resolved_file}")
            return entries, 0
        if resolved_file.suffix == ".bin":
            cand_npz = resolved_file.with_suffix(".npz")
            single = MotionEntry(
                name=resolved_file.stem,
                bin_path=resolved_file,
                npz_path=cand_npz if cand_npz.is_file() else None,
            )
        elif resolved_file.suffix == ".npz":
            cand_bin = resolved_file.with_suffix(".bin")
            single = MotionEntry(
                name=resolved_file.stem,
                bin_path=cand_bin if cand_bin.is_file() else None,
                npz_path=resolved_file,
            )
        else:
            raise ValueError(f"Unsupported motion file extension (expected .bin, .npz, or manifest.json): {resolved_file}")
        if entries:
            for idx, item in enumerate(entries):
                if item.name == single.name or item.bin_path == single.bin_path or item.npz_path == single.npz_path:
                    return entries, idx
            entries.insert(0, single)
            return entries, 0
        return [single], 0

    if entries:
        selector = str(motion_arg)
        for idx, item in enumerate(entries):
            if selector in (str(idx), item.name):
                return entries, idx
        raise ValueError(
            f"Motion {selector!r} not found in {motions_dir} (available: 0..{len(entries) - 1} or clip names)"
        )

    raise FileNotFoundError(f"Motion path does not exist: {motion_arg}")


def load_mujoco_model(
    robot_xml: Path,
    mesh_dir: Path | None,
    *,
    sliding_friction: float = 1.0,
) -> mujoco.MjModel:
    """Compile a native CPU MuJoCo model with expanded includes and friction settings."""
    with tempfile.TemporaryDirectory(prefix="flashmimic_viser_mj_") as tmp:
        expanded = build_native_scene_xml(
            robot_xml,
            mesh_dir,
            Path(tmp) / "scene.xml",
            sliding_friction=sliding_friction,
        )
        return mujoco.MjModel.from_xml_path(str(expanded))


class InteractiveSim2SimPlayer:
    """Interactive controller wrapping the shared ``Sim2SimRolloutSession``."""

    def __init__(
        self,
        *,
        onnx_path: Path,
        deploy_yaml: Path,
        motions: list[MotionEntry],
        initial_index: int = 0,
        robot_xml: Path,
        mesh_dir: Path | None = None,
        yaw_deg: float = 0.0,
        sliding_friction: float = 1.0,
        reference_mode: str = "overlay",
        enable_safety_guards: bool | None = None,
        telemetry_dir: Path | None = None,
        policy_dir: Path | None = None,
        motion_manifest_path: Path | None = None,
    ) -> None:
        assert_runtime()
        if not motions:
            raise ValueError("InteractiveSim2SimPlayer requires at least one motion entry")
        if reference_mode not in REFERENCE_MODES:
            raise ValueError(f"Invalid reference_mode={reference_mode!r}; expected one of {REFERENCE_MODES}")

        self.onnx_path = onnx_path.resolve()
        self.deploy_yaml = deploy_yaml.resolve()
        self.policy_dir = policy_dir.resolve() if policy_dir is not None else self._infer_policy_dir()
        self.motion_manifest_path = (
            motion_manifest_path.resolve() if motion_manifest_path is not None else None
        )
        self.motion_manifest_verified = False
        self.verified_future_offsets: list[int] | None = None
        self.motions = list(motions)
        self.index = int(initial_index) % len(self.motions)
        self.yaw_deg = float(yaw_deg)
        self.reference_mode = reference_mode
        self.show_future_path = True
        self.follow_camera = True
        self.speed = 1.0
        self.impulse_ns = 16.67
        self.paused = False
        self.recording = False
        self.telemetry_dir = telemetry_dir.resolve() if telemetry_dir is not None else None
        self.telemetry_rows: list[list[float]] = []

        self.decoder_cfg, self.def_sdk, self.kp_sdk, self.kd_sdk = load_decoder_from_deploy_yaml(
            self.deploy_yaml,
            enable_safety_guards=enable_safety_guards,
        )
        self.model = load_mujoco_model(robot_xml, mesh_dir, sliding_friction=sliding_friction)
        verify_mujoco_model_contract(self.model, self.kp_sdk, self.kd_sdk)
        self.ort_session = create_ort_session(self.onnx_path)

        if self.motion_manifest_path is not None and self.motion_manifest_path.is_file():
            manifest = json.loads(self.motion_manifest_path.read_text(encoding="utf-8"))
            self.verified_future_offsets = verify_motion_pack_lookahead(
                self.policy_dir,
                manifest,
                ort_session=self.ort_session,
                motion_dir=self.motion_manifest_path.parent,
                policy_onnx=self.onnx_path,
                deploy_yaml=self.deploy_yaml,
            )
            self.motion_manifest_verified = True
        else:
            for entry in self.motions:
                self.verified_future_offsets = verify_standalone_motion_agreement(
                    ort_session=self.ort_session,
                    deploy_yaml=self.deploy_yaml,
                    bin_path=entry.bin_path,
                    npz_path=entry.npz_path,
                )
            print(
                "WARNING: Loading unverified standalone motion file(s) without manifest.json; "
                "pass a motion pack directory or manifest.json for full SHA-256 + lookahead verification.",
                file=sys.stderr,
            )
        self.session = Sim2SimRolloutSession(
            self.model,
            self.ort_session,
            self.decoder_cfg,
            self.def_sdk,
            self.kp_sdk,
            self.kd_sdk,
        )
        self.ref_data = mujoco.MjData(self.model)

        self._clip_cache: dict[int, LoadedMotionClip] = {}
        self.clip: LoadedMotionClip
        self.reset_id = 0
        self.pending_push_key: str | None = None
        self.arrow_direction = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
        self.arrow_until = 0.0
        self.notice = ""
        self.notice_until = 0.0

        self.peak_hip_torque_nm = 0.0
        self.last_rmse_rad = 0.0
        self.last_tilt_deg = 0.0
        self.last_infer_ms = 0.0
        self.last_step_result: Sim2SimStepResult | None = None

        self.reset(index=self.index)

    def _infer_policy_dir(self) -> Path | None:
        if self.deploy_yaml.parent.name == "params":
            return self.deploy_yaml.parent.parent
        if self.onnx_path.parent.name == "exported":
            return self.onnx_path.parent.parent
        return None

    @property
    def data(self) -> mujoco.MjData:
        return self.session.data

    @property
    def frame(self) -> int:
        return self.session.frame

    @property
    def name(self) -> str:
        return self.clip.name

    def _get_clip(self, idx: int) -> LoadedMotionClip:
        if idx not in self._clip_cache:
            entry = self.motions[idx]
            self._clip_cache[idx] = load_motion_clip(
                bin_path=entry.bin_path,
                npz_path=entry.npz_path,
                name=entry.name,
            )
        return self._clip_cache[idx]

    def flush_telemetry(self) -> Path | None:
        if not self.telemetry_rows:
            return None
        out_dir = self.telemetry_dir or (Path.cwd() / "telemetry")
        filename = f"{self.name}-{self.yaw_deg:g}deg-{time.time_ns()}.csv"
        out_path = out_dir / filename
        write_telemetry_csv(out_path, self.telemetry_rows)
        self.telemetry_rows.clear()
        return out_path

    def reset(self, *, index: int | None = None, yaw_deg: float | None = None) -> None:
        self.flush_telemetry()
        self.notice_until = 0.0
        if index is not None:
            self.index = int(index) % len(self.motions)
        if yaw_deg is not None:
            self.yaw_deg = float(yaw_deg)
        self.clip = self._get_clip(self.index)
        self.session.reset(self.clip, init_yaw_offset_deg=self.yaw_deg)
        self.reset_id += 1
        self.peak_hip_torque_nm = 0.0
        self.last_rmse_rad = 0.0
        self.last_tilt_deg = 0.0
        self.last_infer_ms = 0.0
        self.pending_push_key = None
        self.arrow_until = 0.0
        self.last_step_result = None

    def step(self) -> Sim2SimStepResult:
        """Execute one 50 Hz closed-loop step via the shared ``Sim2SimRolloutSession``."""
        assert_runtime()
        push_dv: np.ndarray | None = None
        if self.pending_push_key is not None:
            direction = np.asarray(PUSH_DIRECTIONS[self.pending_push_key], dtype=np.float64)
            dv_mag = 0.5 if abs(self.impulse_ns - 16.67) < 1e-6 else self.impulse_ns / self.session.total_mass
            push_dv = direction * dv_mag
            self.arrow_direction = direction
            self.arrow_until = time.monotonic() + 0.4
            self.pending_push_key = None

        res = self.session.step(
            push_delta_vel_world=push_dv,
            record_telemetry=self.recording,
        )
        self.last_step_result = res
        self.last_infer_ms = res.infer_ms
        self.last_rmse_rad = res.joint_pos_rmse_rad
        self.last_tilt_deg = res.tilt_deg
        if res.tau_est is not None and HIP_PITCH_INDICES:
            hip_peak = float(np.max(np.abs(res.tau_est[list(HIP_PITCH_INDICES)])))
            self.peak_hip_torque_nm = max(self.peak_hip_torque_nm, hip_peak)
        if self.recording and res.telemetry_row is not None:
            self.telemetry_rows.append(res.telemetry_row)
        return res

    def command(self, action: str, value: Any = None) -> None:
        if action == "pause":
            self.paused = not self.paused if value is None else bool(value)
        elif action == "reset":
            self.reset()
        elif action == "move":
            self.reset(index=self.index + int(value))
        elif action == "clip":
            self.reset(index=int(value))
        elif action == "push":
            if str(value) not in PUSH_DIRECTIONS:
                raise ValueError(f"Unknown push direction: {value!r}")
            self.pending_push_key = str(value)
        elif action == "yaw":
            self.reset(yaw_deg=73.0 if bool(value) else 0.0)
        elif action == "record":
            self.flush_telemetry()
            self.recording = bool(value)
        elif action == "reference_mode":
            if str(value) not in REFERENCE_MODES:
                raise ValueError(f"Unknown reference_mode: {value!r}")
            self.reference_mode = str(value)
        elif action == "future_path":
            self.show_future_path = bool(value)
        elif action == "follow_camera":
            self.follow_camera = bool(value)
        elif action == "speed":
            self.speed = min(1.5, max(0.25, float(value)))
        elif action == "impulse":
            self.impulse_ns = min(25.0, max(5.0, float(value)))
        else:
            raise ValueError(f"Unknown viewer command: {action!r}")

    def status_line(self) -> str:
        state_lbl = "PAUSED" if self.paused else "PLAY"
        rec_lbl = " REC" if self.recording else ""
        return (
            f"{self.name} {self.frame}/{self.clip.num_frames} yaw={self.yaw_deg:g}deg "
            f"qRMSE={self.last_rmse_rad:.4f}rad tilt={self.last_tilt_deg:.1f}deg "
            f"hipPeak={self.peak_hip_torque_nm:.1f}Nm infer={self.last_infer_ms:.3f}ms "
            f"[{state_lbl}{rec_lbl}]"
        )


def compute_reference_pose(player: InteractiveSim2SimPlayer) -> np.ndarray:
    """Update forward kinematics of the reference skeleton (anchored at reset XY + yaw)."""
    ref_data = player.ref_data
    clip = player.clip
    idx = min(player.frame, clip.num_frames - 1)
    q_align = player.session.obs_builder.q_align
    points = clip.root_pos_ref[idx : idx + 51 : 5]
    rotations = np.broadcast_to(q_align, (len(points), 4))
    path = quat_apply(rotations, points - clip.root_pos_ref[0]) + player.session.anchor_pos
    if player.reference_mode == "side":
        path[:, 1] += 1.2
    ref_data.qpos[0:3] = path[0]
    ref_data.qpos[3:7] = quat_normalize(quat_mul(q_align, clip.root_quat_ref[idx]))
    ref_data.qpos[7:36] = clip.q_ref_sdk[idx]
    mujoco.mj_forward(player.model, ref_data)
    return path


def _arrow_segments(origin: np.ndarray, direction: np.ndarray, length: float) -> np.ndarray:
    tip = origin + direction * length
    normal = np.cross(direction, [0.0, 0.0, 1.0])
    base = tip - direction * length * 0.26
    wing = normal * length * 0.13
    return np.asarray([[origin, tip], [tip, base + wing], [tip, base - wing]], dtype=np.float32)


def compute_reference_skeleton(
    ref_data: mujoco.MjData,
    offset: np.ndarray | float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build 14-segment reference humanoid wireframe + heading arrow from MuJoCo FK."""
    pelvis = ref_data.body("pelvis").xpos - offset
    head_id = mujoco.mj_name2id(ref_data.model, mujoco.mjtObj.mjOBJ_GEOM, "head_collision")
    if head_id >= 0:
        head = ref_data.geom_xpos[head_id] - offset
    else:
        head = pelvis + np.asarray([0.0, 0.0, 0.55], dtype=np.float64)
    shoulders = [
        ref_data.body(f"{side}_shoulder_pitch_link").xpos - offset for side in ("left", "right")
    ]
    chest = np.mean(shoulders, axis=0)
    links = [(pelvis, chest), (chest, head)]
    for side, shoulder in zip(("left", "right"), shoulders):
        elbow, wrist, hip, knee, ankle = [
            ref_data.body(f"{side}_{joint}_link").xpos - offset
            for joint in ("elbow", "wrist_yaw", "hip_pitch", "knee", "ankle_pitch")
        ]
        links.extend(
            [
                (chest, shoulder),
                (shoulder, elbow),
                (elbow, wrist),
                (pelvis, hip),
                (hip, knee),
                (knee, ankle),
            ]
        )
    joints = np.asarray([pelvis] + [end for _, end in links], dtype=np.float32)
    heading = ref_data.body("pelvis").xmat.reshape(3, 3)[:, 0]
    return np.asarray(links, dtype=np.float32), joints, _arrow_segments(pelvis, heading, 0.26)


_PRIMITIVE_GEOM_TYPES: tuple[int, ...] = (
    int(mujoco.mjtGeom.mjGEOM_SPHERE),
    int(mujoco.mjtGeom.mjGEOM_CAPSULE),
    int(mujoco.mjtGeom.mjGEOM_CYLINDER),
    int(mujoco.mjtGeom.mjGEOM_BOX),
    int(mujoco.mjtGeom.mjGEOM_ELLIPSOID),
)


def count_renderable_geoms(model: mujoco.MjModel) -> tuple[int, bool]:
    """Return ``(geom_count, is_mesh_free)`` matching ``extract_visual_meshes``."""
    mesh_type = int(mujoco.mjtGeom.mjGEOM_MESH)
    mesh_count = sum(
        1
        for i in range(model.ngeom)
        if int(model.geom_group[i]) == 2 and int(model.geom_type[i]) == mesh_type
    )
    if mesh_count > 0:
        return mesh_count, False
    prim_count = sum(
        1
        for i in range(model.ngeom)
        if int(model.geom_bodyid[i]) > 0 and int(model.geom_type[i]) in _PRIMITIVE_GEOM_TYPES
    )
    return prim_count, True


def extract_visual_meshes(model: mujoco.MjModel):
    """Yield compiled visual triangle meshes, falling back to MJCF primitive geometry when mesh-free."""
    import trimesh

    def _apply_silver_pbr(mesh: Any) -> Any:
        mesh.visual = trimesh.visual.TextureVisuals(
            material=trimesh.visual.material.PBRMaterial(
                baseColorFactor=(171, 181, 194, 255),
                metallicFactor=0.48,
                roughnessFactor=0.44,
            )
        )
        return mesh

    mesh_type = int(mujoco.mjtGeom.mjGEOM_MESH)
    found_stl = False
    for i in range(model.ngeom):
        if int(model.geom_group[i]) != 2 or int(model.geom_type[i]) != mesh_type:
            continue
        found_stl = True
        mesh_id = int(model.geom_dataid[i])
        v = int(model.mesh_vertadr[mesh_id])
        f = int(model.mesh_faceadr[mesh_id])
        mesh = trimesh.Trimesh(
            model.mesh_vert[v : v + int(model.mesh_vertnum[mesh_id])].copy(),
            model.mesh_face[f : f + int(model.mesh_facenum[mesh_id])].copy(),
            process=False,
        )
        material = int(model.geom_matid[i])
        dark = material >= 0 and model.material(material).name == "black"
        if not dark:
            _apply_silver_pbr(mesh)
        yield i, mesh, dark

    if found_stl:
        return

    for i in range(model.ngeom):
        if int(model.geom_bodyid[i]) <= 0:
            continue
        gtype = int(model.geom_type[i])
        size = model.geom_size[i]
        if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            if float(size[0]) <= 0.0:
                continue
            mesh = trimesh.creation.icosphere(subdivisions=2, radius=float(size[0]))
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            if float(size[0]) <= 0.0:
                continue
            mesh = trimesh.creation.capsule(
                height=max(2.0 * float(size[1]), 1e-4),
                radius=float(size[0]),
                count=[12, 16],
            )
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            if float(size[0]) <= 0.0 or float(size[1]) <= 0.0:
                continue
            mesh = trimesh.creation.cylinder(
                radius=float(size[0]),
                height=2.0 * float(size[1]),
                sections=16,
            )
        elif gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            if np.any(size[:3] <= 0.0):
                continue
            mesh = trimesh.creation.box(extents=2.0 * np.asarray(size[:3], dtype=np.float64))
        elif gtype == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            if np.any(size[:3] <= 0.0):
                continue
            mesh = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
            mesh.apply_scale(np.asarray(size[:3], dtype=np.float64))
        else:
            continue

        gname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "").lower()
        bname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[i])) or "").lower()
        dark = ("head" in gname) or ("foot" in gname) or ("ankle_roll" in bname) or ("hand" in gname)
        if not dark:
            _apply_silver_pbr(mesh)
        yield i, mesh, dark


class WebScene:
    """Uploads robot visual meshes once and streams per-frame body poses and reference overlays."""

    def __init__(self, server: Any, player: InteractiveSim2SimPlayer) -> None:
        import trimesh

        self.server = server
        scene, model = server.scene, player.model
        scene.configure_default_lights(False)
        scene.configure_environment_map("studio", environment_intensity=0.53)
        for name, axis, color, power in (
            ("key", (3, -4, 6), (255, 247, 236), 2.3),
            ("fill", (-4, 2, 3), (197, 221, 255), 1.25),
            ("rim", (1, 4, 4), (240, 249, 255), 1.7),
        ):
            rotation = trimesh.geometry.align_vectors([0, 0, 1], axis)
            scene.add_light_directional(
                "/light/" + name,
                color=color,
                intensity=power,
                wxyz=trimesh.transformations.quaternion_from_matrix(rotation),
            )
        self.section_size = 1.0
        self.grid = scene.add_grid(
            "/ground",
            infinite_grid=True,
            fade_distance=16,
            fade_from="camera",
            cell_size=0.25,
            section_size=self.section_size,
            cell_color=(201, 213, 224),
            section_color=(157, 177, 194),
            section_thickness=1.15,
        )
        self.bodies: dict[int, Any] = {}
        self.pose = mujoco.MjData(model)
        for i, mesh, dark in extract_visual_meshes(model):
            body = int(model.geom_bodyid[i])
            name = "/G1/" + model.body(body).name
            if body not in self.bodies:
                self.bodies[body] = scene.add_frame(name, show_axes=False)
            pose_kw = dict(
                position=model.geom_pos[i].copy(),
                wxyz=model.geom_quat[i].copy(),
                cast_shadow=False,
                receive_shadow=False,
            )
            if dark:
                scene.add_mesh_simple(
                    f"{name}/visual-{i}",
                    mesh.vertices,
                    mesh.faces,
                    color=(26, 32, 40),
                    side="double",
                    **pose_kw,
                )
            else:
                scene.add_mesh_trimesh(f"{name}/visual-{i}", mesh, **pose_kw)

        def _lines(path_name: str, count: int, color: tuple[int, int, int], width: float) -> Any:
            return scene.add_line_segments(
                path_name,
                np.zeros((count, 2, 3), dtype=np.float32),
                color,
                thickness=width,
                thickness_units="screen",
            )

        teal = (0, 177, 158)
        self.links = _lines("/reference/links", 14, teal, 2.4)
        self.joints = scene.add_point_cloud(
            "/reference/joints",
            np.zeros((15, 3), dtype=np.float32),
            (0, 202, 174),
            point_shape="circle",
            point_size=0.019,
            precision="float32",
        )
        self.heading = _lines("/reference/heading", 3, teal, 2.2)
        self.path = _lines("/reference/path", 10, (248, 155, 20), 2.4)
        self.force = _lines("/push", 3, (234, 52, 64), 5.0)
        self.anchor_xy = np.zeros(2, dtype=np.float64)
        self.last_reset: int | None = None
        self.view_target: tuple[float, float, float] = (0.0, 0.0, 0.72)
        self.update(player)
        server.on_client_connect(self.reset_view)

    def reset_view(self, client: Any) -> None:
        """Set camera only on client connect or explicit Reset View button press."""
        target = self.view_target
        with client.atomic():
            camera = client.camera
            camera.up_direction = (0.0, 0.0, 1.0)
            camera.position = np.asarray(target) + (2.23, -1.10, 0.65)
            camera.look_at = target
            camera.fov = math.radians(49)

    def _render_offset(self, player: InteractiveSim2SimPlayer) -> np.ndarray:
        target = self.pose.qpos[:2].copy()
        if player.reference_mode == "side":
            target[1] += 0.6
        if not player.follow_camera:
            self.anchor_xy.fill(0.0)
            self.last_reset = None
        elif self.last_reset != player.reset_id:
            self.anchor_xy[:] = target
            self.last_reset = player.reset_id
        else:
            self.anchor_xy += 0.22 * (target - self.anchor_xy)
        self.view_target = (0.0, 0.0, 0.72) if player.follow_camera else (float(target[0]), float(target[1]), 0.72)
        return np.array([self.anchor_xy[0], self.anchor_xy[1], 0.0], dtype=np.float64)

    def update(self, player: InteractiveSim2SimPlayer) -> None:
        self.pose.qpos[:] = player.data.qpos
        mujoco.mj_kinematics(player.model, self.pose)
        offset = self._render_offset(player)
        path = compute_reference_pose(player) - offset
        with self.server.atomic():
            self.grid.position = -np.remainder(offset, self.section_size)
            for body, handle in self.bodies.items():
                handle.position = self.pose.xpos[body] - offset
                handle.wxyz = self.pose.xquat[body].copy()
            show_ref = player.reference_mode != "off"
            self.links.visible = self.joints.visible = self.heading.visible = show_ref
            if show_ref:
                self.links.points, self.joints.points, self.heading.points = compute_reference_skeleton(
                    player.ref_data, offset
                )
            self.path.visible = player.show_future_path and len(path) > 1
            if self.path.visible:
                padded = np.pad(path, ((0, max(0, 11 - len(path))), (0, 0)), mode="edge")[:11]
                self.path.points = np.stack([padded[:-1], padded[1:]], axis=1).astype(np.float32)
            self.force.visible = time.monotonic() < player.arrow_until
            if self.force.visible:
                self.force.points = _arrow_segments(
                    self.pose.qpos[:3] - offset, player.arrow_direction, 0.43
                )


def render_telemetry_html(player: InteractiveSim2SimPlayer) -> str:
    n = max(1, player.clip.num_frames)
    state = "Paused" if player.paused else "Running"
    if not player.motion_manifest_verified:
        state += " · Unverified Standalone Clip"
    if player.recording:
        state += " · Recording"
    if time.monotonic() < player.notice_until and player.notice:
        state = f"{state} · {player.notice}"
    metrics = (
        ("Joint qRMSE", f"{player.last_rmse_rad:.4f} rad"),
        ("Pelvis Tilt", f"{player.last_tilt_deg:.1f} deg"),
        ("Peak Hip Torque", f"{player.peak_hip_torque_nm:.1f} Nm"),
        ("CPU Inference", f"{player.last_infer_ms:.2f} ms"),
    )
    cells = "".join(
        f'<div><small style="color:#63758a">{title}</small><br><b>{value}</b></div>'
        for title, value in metrics
    )
    return (
        '<div style="box-sizing:border-box;height:176px;overflow:hidden;white-space:nowrap;'
        "padding:13px 16px;background:#f0f6f8;color:#173044;border-radius:10px;"
        'font:13px/1.5 sans-serif;font-variant-numeric:tabular-nums">'
        f'<strong title="{state}" style="display:block;overflow:hidden;text-overflow:ellipsis;color:#08786e">{state}</strong>'
        f'<div style="display:flex;justify-content:space-between"><span>{player.frame} / {n} steps</span>'
        f"<span>{player.frame * DT:.2f} / {n * DT:.1f} s</span></div>"
        f'<div style="background:#d7e6eb;margin:7px 0 10px"><div style="width:{player.frame / n:.2%};'
        'height:4px;background:#079d8d"></div></div>'
        f'<div style="display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr);gap:8px">{cells}</div></div>'
    )


class WebPanel:
    """Thread-safe GUI command queue that never mutates MuJoCo state inside callbacks."""

    def __init__(self, gui: Any, player: InteractiveSim2SimPlayer, reset_view: Any) -> None:
        self.commands: Queue[tuple[str, Any]] = Queue()
        gui.configure_theme(
            control_width="large",
            show_logo=False,
            show_share_button=False,
            brand_color=(24, 62, 82),
        )
        main_panel = getattr(gui, "main_panel", None)
        if main_panel is not None and hasattr(main_panel, "dock_right"):
            main_panel.dock_right()

        def bind(widget: Any, action: str, convert: Any = lambda v: v) -> Any:
            @widget.on_update
            def _changed(event: Any) -> None:
                if event.client_id is not None:
                    self.commands.put((action, convert(event.target.value)))

            return widget

        def buttons(label: str, options: dict[str, tuple[str, Any]]) -> None:
            group = gui.add_button_group(label, tuple(options))

            @group.on_click
            def _click(event: Any) -> None:
                self.commands.put(options[event.target.value])

        self.labels = [
            (
                f"{i:02d}  {m.name}  ({m.duration_s:.1f}s)"
                if m.duration_s is not None
                else f"{i:02d}  {m.name}"
            )
            for i, m in enumerate(player.motions)
        ]

        with gui.add_folder("Motion & Playback"):
            self.clip = bind(
                gui.add_dropdown("Motion", self.labels, initial_value=self.labels[player.index]),
                "clip",
                self.labels.index,
            )
            buttons(
                "Controls",
                {
                    "Prev": ("move", -1),
                    "Next": ("move", 1),
                    "Reset": ("reset", None),
                    "Play / Pause": ("pause", None),
                },
            )
            bind(gui.add_slider("Playback Speed", 0.25, 1.5, 0.05, 1.0), "speed")

        with gui.add_folder("Reference & Camera"):
            label_to_mode = {v: k for k, v in REFERENCE_MODE_LABELS.items()}
            bind(
                gui.add_dropdown(
                    "Reference Skeleton",
                    tuple(REFERENCE_MODE_LABELS[m] for m in REFERENCE_MODES),
                    initial_value=REFERENCE_MODE_LABELS[player.reference_mode],
                ),
                "reference_mode",
                label_to_mode.__getitem__,
            )
            bind(gui.add_checkbox("Future 1.0 s Trajectory", True), "future_path")
            bind(
                gui.add_checkbox(
                    "Follow Robot",
                    True,
                    hint="Disable to view world coordinates; click Reset View to re-center.",
                ),
                "follow_camera",
            )

            @gui.add_button("Reset View").on_click
            def _reset_camera(event: Any) -> None:
                if event.client_id is not None:
                    reset_view(event.client)

        with gui.add_folder("Disturbance & Telemetry"):
            bind(gui.add_slider("Impulse (N*s)", 5.0, 25.0, 0.01, 16.67), "impulse")
            buttons(
                "World Push",
                {f"Push {k}": ("push", k) for k in PUSH_DIRECTIONS},
            )
            bind(gui.add_checkbox("+73 deg Yaw Offset", abs(player.yaw_deg - 73.0) < 1e-3), "yaw")
            bind(gui.add_checkbox("Record 50 Hz CSV", False), "record")

        with gui.add_folder("Live Telemetry"):
            self.status = gui.add_html(render_telemetry_html(player))
        gui.add_html(
            '<div style="font-size:12px;color:#506174;text-align:center;padding:6px 0">'
            '<b style="color:#009783">●</b> Reference Pose &nbsp; '
            '<b style="color:#e89612">━</b> Future Path &nbsp; '
            '<b style="color:#d83146">➜</b> External Push</div>'
        )

    def dispatch(self, player: InteractiveSim2SimPlayer) -> None:
        while not self.commands.empty():
            action, value = self.commands.get_nowait()
            player.command(action, value)
            if action == "move":
                self.clip.value = self.labels[player.index]


def run_headless(player: InteractiveSim2SimPlayer, *, max_steps: int | None = None) -> dict[str, Any]:
    """Advance the viewer player headlessly using the exact same stepping core."""
    limit = player.clip.num_frames if max_steps is None else min(int(max_steps), player.clip.num_frames)
    last_reason = "completed"
    terminated = False
    safety_fault = False
    for _ in range(limit):
        res = player.step()
        if res.terminated:
            terminated = True
            safety_fault = bool(res.safety_fault)
            last_reason = res.termination_reason or "terminated"
            break
        if res.completed:
            last_reason = "completed"
            break
    render_geom_count, mesh_free = count_renderable_geoms(player.model)
    return {
        "clip": player.name,
        "motion_manifest_verified": bool(player.motion_manifest_verified),
        "mesh_free": bool(mesh_free),
        "rendered_geom_count": int(render_geom_count),
        "steps": player.frame,
        "total_steps": player.clip.num_frames,
        "seconds": round(player.frame * DT, 3),
        "completed": (not terminated) and (player.frame == limit),
        "terminated": terminated,
        "safety_fault": safety_fault,
        "reason": last_reason,
        "joint_pos_rmse_rad": round(player.last_rmse_rad, 5),
        "tilt_deg": round(player.last_tilt_deg, 3),
        "peak_hip_torque_nm": round(player.peak_hip_torque_nm, 3),
    }


def serve(player: InteractiveSim2SimPlayer, args: argparse.Namespace) -> None:
    try:
        import viser
    except ImportError as exc:
        raise RuntimeError(
            "Viser viewer dependencies are not installed. Run: pip install -e '.[viewer]'"
        ) from exc

    assert_runtime()
    server = viser.ViserServer(host=args.host, port=args.port, label=TITLE, verbose=False)
    try:
        port = server.get_port()
        if args.port != 0 and port != args.port:
            raise RuntimeError(f"Port {args.port} is already in use; pass --port <free-port>")
        view = WebScene(server, player)
        panel = WebPanel(server.gui, player, view.reset_view)
        assert_runtime()
        print(TITLE, flush=True)
        print(f"Open in browser: http://{args.host}:{port}", flush=True)
        print("Simulation only (CPU MuJoCo + ONNXRuntime) · Press Ctrl+C to stop", flush=True)

        start = deadline = draw = report = time.monotonic()
        while not args.auto_exit_seconds or time.monotonic() - start < args.auto_exit_seconds:
            panel.dispatch(player)
            now = time.monotonic()
            if now >= deadline:
                deadline = max(deadline + DT / player.speed, now)
                if not player.paused:
                    res = player.step()
                    if res.terminated or res.completed:
                        reason = res.termination_reason or "completed"
                        player.notice = f"Last run {player.frame} steps ({reason})"
                        print(player.status_line(), reason, flush=True)
                        player.reset()
                        player.notice_until = time.monotonic() + 3.0
            now = time.monotonic()
            if now >= draw:
                view.update(player)
                draw = max(draw + DT, now + DT * 0.5)
            if now >= report:
                content = render_telemetry_html(player)
                if panel.status.content != content:
                    panel.status.content = content
                report = now + 0.25
            time.sleep(max(0.0, min(deadline, draw) - time.monotonic()))
    finally:
        server.stop()
        print("Stopped:", player.status_line(), flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for the Viser server (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Bind port for the Viser server (default: 8080)")
    parser.add_argument("--onnx", type=Path, default=None, help="Path to exported policy.onnx")
    parser.add_argument("--deploy-yaml", type=Path, default=None, help="Path to exported params/deploy.yaml")
    parser.add_argument(
        "--policy-dir",
        type=Path,
        default=None,
        help="Optional exported policy bundle dir (fills --onnx and --deploy-yaml automatically)",
    )
    parser.add_argument(
        "--motion",
        type=Path,
        required=True,
        help="Path to a .bin/.npz motion pack, manifest.json, motion directory, or clip name (with --motions-dir)",
    )
    parser.add_argument(
        "--motions-dir",
        type=Path,
        default=None,
        help="Optional directory of motion packs for interactive clip switching",
    )
    parser.add_argument(
        "--robot-xml",
        type=Path,
        default=default_scene_xml(),
        help="Path to Unitree G1 MuJoCo scene XML (defaults to bundled scene_flashmimic.xml)",
    )
    parser.add_argument(
        "--mesh-dir",
        type=str,
        default=None,
        help="Optional path to Unitree G1 STL mesh directory (or set FLASHMIMIC_G1_MESH_DIR; runs mesh-free if omitted)",
    )
    parser.add_argument("--yaw-deg", type=float, default=0.0, help="Initial world heading yaw offset in degrees")
    parser.add_argument("--friction", type=float, default=1.0, help="Sliding friction coefficient (default: 1.0)")
    parser.add_argument(
        "--reference",
        choices=REFERENCE_MODES,
        default="overlay",
        help="Reference skeleton display mode (default: overlay)",
    )
    parser.add_argument(
        "--disable-safety-guards",
        action="store_true",
        help="Disable joint-limit and torque guards to inspect raw policy behavior",
    )
    parser.add_argument(
        "--telemetry-dir",
        type=Path,
        default=None,
        help="Directory for optional 50 Hz telemetry CSV recording",
    )
    parser.add_argument(
        "--headless-steps",
        type=int,
        default=None,
        help="Run N headless steps without launching the Viser web server and print JSON summary",
    )
    parser.add_argument(
        "--auto-exit-seconds",
        type=float,
        default=0.0,
        help="Optional automatic server shutdown timeout in seconds (0 = stay open)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.policy_dir is not None:
        if args.onnx is None:
            args.onnx = args.policy_dir / "exported" / "policy.onnx"
        if args.deploy_yaml is None:
            args.deploy_yaml = args.policy_dir / "params" / "deploy.yaml"
    if args.onnx is None or args.deploy_yaml is None:
        parser.error("Provide --onnx and --deploy-yaml (or --policy-dir).")

    if not all(map(math.isfinite, (args.friction, args.yaw_deg, args.auto_exit_seconds))):
        parser.error("--friction, --yaw-deg, and --auto-exit-seconds must be finite numbers.")
    if args.friction < 0.0 or args.auto_exit_seconds < 0.0 or not (0 <= args.port < 65536):
        parser.error("Check --friction (>= 0), --auto-exit-seconds (>= 0), and --port (0..65535).")
    if args.headless_steps is not None and args.headless_steps < 1:
        parser.error("--headless-steps must be >= 1.")

    mesh_dir = resolve_mesh_dir(args.mesh_dir)

    motions, initial_idx = discover_motions(args.motion, args.motions_dir)
    manifest_path = resolve_motion_manifest(args.motion, args.motions_dir)
    try:
        player = InteractiveSim2SimPlayer(
            onnx_path=args.onnx,
            deploy_yaml=args.deploy_yaml,
            motions=motions,
            initial_index=initial_idx,
            robot_xml=args.robot_xml,
            mesh_dir=mesh_dir,
            yaw_deg=args.yaw_deg,
            sliding_friction=args.friction,
            reference_mode=args.reference,
            enable_safety_guards=False if args.disable_safety_guards else None,
            telemetry_dir=args.telemetry_dir,
            policy_dir=args.policy_dir,
            motion_manifest_path=manifest_path,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: Sim2Sim Viser pre-rollout contract check failed: {exc}", file=sys.stderr)
        return 2
    try:
        if args.headless_steps is not None:
            summary = run_headless(player, max_steps=args.headless_steps)
            print(json.dumps(summary, indent=2))
            return 0 if summary["completed"] else 1
        serve(player, args)
        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        player.flush_telemetry()
        assert_runtime()


if __name__ == "__main__":
    raise SystemExit(main())
