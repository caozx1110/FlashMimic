"""Convert Bones CSV files into motion-store robot fields using the pinned GEAR-SONIC source.

Callers must place the pinned upstream checkout on ``PYTHONPATH`` with its dependencies
installed in an isolated environment. No interpolation, FK, or velocity code is duplicated here.
"""

from __future__ import annotations

import hashlib
import importlib
from pathlib import Path
import subprocess
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
import torch

OFFICIAL_COMMIT = "c374bae5b9039cd0ee71377e654d11ce1bc69e1d"
TRACKED_BODIES = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)
def robot_field_shapes_for_spec(spec: Any) -> dict[str, tuple[int, ...]]:
    """Return canonical motion-store robot field shapes for a ``RobotSpec`` (G1, T800, ...)."""
    dof = int(spec.dof)
    num_bodies = len(spec.bodies)
    return {
        "root_pos": (3,),
        "root_quat": (4,),
        "root_lin_vel_w": (3,),
        "root_ang_vel_w": (3,),
        "joint_pos": (dof,),
        "joint_vel": (dof,),
        "body_pos_w": (num_bodies, 3),
        "body_quat_w": (num_bodies, 4),
        "body_lin_vel_w": (num_bodies, 3),
        "body_ang_vel_w": (num_bodies, 3),
    }


ROBOT_FIELD_SHAPES = {
    "root_pos": (3,),
    "root_quat": (4,),
    "root_lin_vel_w": (3,),
    "root_ang_vel_w": (3,),
    "joint_pos": (29,),
    "joint_vel": (29,),
    "body_pos_w": (14, 3),
    "body_quat_w": (14, 4),
    "body_lin_vel_w": (14, 3),
    "body_ang_vel_w": (14, 3),
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_robot_fields(fields: dict[str, np.ndarray]) -> int:
    """Validate persisted motion-store robot field ABI without modifying values or quaternion signs."""
    if set(fields) != set(ROBOT_FIELD_SHAPES):
        raise ValueError("Robot fields do not match the motion-store ABI")
    frames = len(fields["root_pos"])
    if frames < 3:
        raise ValueError("Official forward-difference endpoint requires at least three frames")
    for key, tail in ROBOT_FIELD_SHAPES.items():
        value = fields[key]
        if value.shape != (frames, *tail) or value.dtype != np.float32:
            raise ValueError(f"Invalid robot field {key}: {value.shape}, {value.dtype}")
        if not np.isfinite(value).all():
            raise ValueError(f"Non-finite robot field: {key}")
    for key in ("root_quat", "body_quat_w"):
        if not np.allclose(np.linalg.norm(fields[key], axis=-1), 1, atol=2e-5, rtol=0):
            raise ValueError(f"Non-unit quaternion: {key}")
    return frames


class OfficialRobotAdapter:
    """CPU adapter converting motions sequentially while reusing the upstream mesh parser."""

    def __init__(self, official_root: str | Path, *, asset_root: str | Path | None = None):
        from omegaconf import OmegaConf

        self.official_root = Path(official_root).resolve(strict=True)
        head = subprocess.check_output(
            ["git", "-C", str(self.official_root), "rev-parse", "HEAD"], text=True
        ).strip()
        if head != OFFICIAL_COMMIT:
            raise ValueError(f"Expected official commit {OFFICIAL_COMMIT}, got {head}")
        relevant = [
            "gear_sonic/data_process",
            "gear_sonic/utils/motion_lib",
            "gear_sonic/isaac_utils",
            "gear_sonic/trl/utils",
            "gear_sonic/data/assets/robot_description",
        ]
        dirty = subprocess.check_output(
            ["git", "-C", str(self.official_root), "status", "--porcelain", "--", *relevant],
            text=True,
        )
        if dirty:
            raise ValueError(f"Official sources/assets must be clean: {dirty}")
        self.converter = self._import("gear_sonic.data_process.convert_soma_csv_to_motion_lib")
        batch = self._import("gear_sonic.utils.motion_lib.torch_humanoid_batch")
        source_asset_root = self.official_root / "gear_sonic/data/assets/robot_description/mjcf"
        self.asset_root = Path(asset_root).resolve() if asset_root else source_asset_root
        self._validate_assets(source_asset_root)
        self.config = OmegaConf.create(
            {
                "asset": {
                    "assetRoot": str(self.asset_root),
                    "assetFileName": "g1_29dof_rev_1_0.xml",
                    "urdfFileName": "",
                },
                "extend_config": [],
                "target_fps": 50,
                "step_dt": 0.02,
                "multi_thread": False,
                "use_parallel_fk": False,
                "adaptive_sampling": {"enable": False},
                "cat_upper_body_poses": False,
                "randomize_wrist_poses": False,
                "randomize_heading": False,
                "freeze_frame_aug": False,
            }
        )
        self.humanoid = batch.Humanoid_Batch(self.config, device=torch.device("cpu"))
        self.body_indices = [self.humanoid.body_names.index(name) for name in TRACKED_BODIES]
        self.joint_names = tuple(
            name
            for body, name in self.humanoid.mjcf_data["body_to_joint"].items()
            if body != "pelvis"
        )
        if len(self.joint_names) != 29 or self.humanoid.body_names[0] != "pelvis":
            raise ValueError("Official G1 body/joint ABI mismatch")

    def _validate_assets(self, source_root: Path) -> None:
        filename = "g1_29dof_rev_1_0.xml"
        source_xml, xml = source_root / filename, self.asset_root / filename
        if file_sha256(source_xml) != file_sha256(xml):
            raise ValueError("Materialized MJCF differs from the pinned official source")
        tree = ET.parse(xml).getroot()
        compiler = tree.find("compiler")
        meshdir = compiler.get("meshdir", "") if compiler is not None else ""
        self.asset_hashes = {filename: file_sha256(xml)}
        for mesh in tree.findall("asset/mesh"):
            relative = Path(meshdir) / mesh.attrib["file"]
            source, actual = source_root / relative, self.asset_root / relative
            prefix = source.read_bytes()[:200]
            if prefix.startswith(b"version https://git-lfs.github.com/spec/v1"):
                expected = prefix.decode().split("oid sha256:")[1].splitlines()[0]
            else:
                expected = file_sha256(source)
            if file_sha256(actual) != expected:
                raise ValueError(f"Missing or non-matching official mesh (LFS pointer?): {actual}")
            self.asset_hashes[str(relative)] = expected

    def _import(self, name: str) -> Any:
        module = importlib.import_module(name)
        actual = Path(module.__file__).resolve()
        expected = self.official_root.joinpath(*name.split(".")).with_suffix(".py")
        if actual != expected:
            raise ValueError(f"Wrong official import source for {name}: {actual}")
        return module

    def provenance(self) -> dict[str, Any]:
        """Record exact source, MJCF, and mesh SHA-256 hashes for full reproducibility."""
        module_names = (
            "gear_sonic.data_process.convert_soma_csv_to_motion_lib",
            "gear_sonic.utils.motion_lib.torch_humanoid_batch",
            "gear_sonic.utils.motion_lib.motion_lib_base",
            "gear_sonic.utils.motion_lib.motion_lib_robot",
            "gear_sonic.isaac_utils.rotations",
            "gear_sonic.trl.utils.torch_transform",
        )
        paths = [
            self.official_root.joinpath(*name.split(".")).with_suffix(".py")
            for name in module_names
        ]
        return {
            "official_root": str(self.official_root),
            "official_commit": OFFICIAL_COMMIT,
            "source_sha256": {
                str(path.relative_to(self.official_root)): file_sha256(path)
                for path in sorted(set(paths))
            },
            "asset_root": str(self.asset_root),
            "asset_sha256": dict(self.asset_hashes),
            "source_fps": 120,
            "stride": 4,
            "intermediate_fps": 30,
            "target_fps": 50,
            "fix_height": "no_fix",
            "use_parallel_fk": False,
            "quaternion_order": "wxyz",
            "body_names": list(TRACKED_BODIES),
            "joint_names": list(self.joint_names),
        }

    def convert_csv(self, csv_path: str | Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """Run upstream 120 Hz CSV -> stride-4 30 Hz PKL -> 50 Hz FK directly from source."""
        sequence = self.converter.load_bones_csv(str(csv_path))
        entry = self.converter.convert_sequence(sequence, fps=120)
        entry = self.converter.downsample_sequence(entry, fps_source=120, fps_target=30)
        return entry, self.load_entry(entry)

    @torch.no_grad()
    def load_entry(self, entry: dict[str, Any]) -> dict[str, np.ndarray]:
        if entry["fps"] != 30:
            raise ValueError(
                f"Expected official stride4 intermediate at 30 fps, got {entry['fps']}"
            )
        if len(entry["pose_aa"]) < 3:
            raise ValueError("Too few source frames for official velocity endpoints")
        motion = self.humanoid.fk_batch(
            torch.as_tensor(entry["pose_aa"], dtype=torch.float32)[None],
            torch.as_tensor(entry["root_trans_offset"], dtype=torch.float32)[None],
            return_full=True,
            fps=30,
            target_fps=50,
            interpolate_data=True,
            use_parallel_fk=False,
        )
        body = self.body_indices
        fields = {
            "root_pos": motion.global_translation[0, :, 0],
            "root_quat": motion.global_rotation[0, :, 0][..., [3, 0, 1, 2]],
            "root_lin_vel_w": motion.global_root_velocity[0],
            "root_ang_vel_w": motion.global_root_angular_velocity[0],
            "joint_pos": motion.dof_pos[0],
            "joint_vel": motion.dof_vels[0],
            "body_pos_w": motion.global_translation[0, :, body],
            "body_quat_w": motion.global_rotation[0, :, body][..., [3, 0, 1, 2]],
            "body_lin_vel_w": motion.global_velocity[0, :, body],
            "body_ang_vel_w": motion.global_angular_velocity[0, :, body],
        }
        arrays = {
            key: np.ascontiguousarray(value.cpu().numpy(), dtype=np.float32)
            for key, value in fields.items()
        }
        validate_robot_fields(arrays)
        return arrays
