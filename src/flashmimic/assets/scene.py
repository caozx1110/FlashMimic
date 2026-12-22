"""Cold-path MJCF scene materialization outside the installed package."""

from __future__ import annotations

import hashlib
import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from flashmimic.robots import T800, robot_spec

SCENE_URI = "flashmimic://scene_flashmimic.xml"
SCENE_URI_ALIASES = frozenset({SCENE_URI, "sonic://scene_sonic.xml"})


def resolve_g1_mesh_dir(mesh_dir: Path | str | None = None) -> Path:
    """Resolve the Unitree G1 29-DoF STL mesh directory (containing ``pelvis.STL``)."""
    explicit = mesh_dir or os.environ.get("FLASHMIMIC_G1_MESH_DIR")
    if explicit:
        meshes = Path(explicit).expanduser().resolve(strict=True)
        if not (meshes / "pelvis.STL").is_file():
            raise FileNotFoundError(f"G1 mesh directory lacks pelvis.STL: {meshes}")
        return meshes

    from unilab.assets.hub import resolve_robot_asset_dir

    return resolve_robot_asset_dir("robots/g1/assets", marker="pelvis.STL")


def _t800_model(mesh_dir: Path | str | None = None) -> bytes:
    source = Path(__file__).parent / "t800"
    explicit = mesh_dir or os.environ.get("FLASHMIMIC_T800_MESH_DIR")
    if not explicit:
        raise ValueError(
            "EngineAI T800 mesh directory is not set; export FLASHMIMIC_T800_MESH_DIR "
            "or pass mesh_dir=..."
        )
    meshes = Path(explicit).expanduser().resolve(strict=True)
    model = ET.parse(source / "t800_sonic.xml").getroot()
    assets = model.find("asset")
    if assets is None:
        raise RuntimeError("t800_sonic.xml is missing <asset> element")
    include_el = assets.find("include")
    if include_el is not None:
        assets.remove(include_el)
    for elem in ET.parse(source / "assets.xml").getroot():
        if "file" in elem.attrib:
            root = meshes if elem.tag == "mesh" else meshes.parent / "texture"
            elem.set("file", str((root / Path(elem.get("file")).name).resolve(strict=True)))
        assets.append(elem)
    # Preserve SDK joint force ranges. Lower PD saturation on hip/knee is applied at the actuator.
    actuators = ET.SubElement(model, "actuator")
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
    return ET.tostring(model)


def materialize_scene(
    cache_root: Path | None = None,
    *,
    robot: str = "g1_29dof",
    mesh_dir: Path | str | None = None,
    terrain_box_slots: int = 0,
) -> Path:
    """Materialize a G1 29-DoF or EngineAI T800 25-DoF MJCF scene with resolved mesh paths."""
    spec = robot_spec(robot)
    if spec is T800:
        if terrain_box_slots:
            raise ValueError("Analytical terrain_box_slots is currently supported for g1_29dof only")
        data = _t800_model(mesh_dir=mesh_dir)
        cache = cache_root or Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        target = cache / "flashmimic" / hashlib.sha256(data).hexdigest()[:20] / "scene_t800.xml"
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(data)
            temporary.replace(target)
        return target

    if (
        isinstance(terrain_box_slots, bool)
        or not isinstance(terrain_box_slots, int)
        or not 0 <= terrain_box_slots <= 12
    ):
        raise ValueError(
            f"terrain_box_slots must be an integer in [0, 12], got {terrain_box_slots!r}"
        )
    source = Path(__file__).parent / "g1"
    meshes = resolve_g1_mesh_dir(mesh_dir)
    names = ("g1_flashmimic.xml", "scene_flashmimic.xml", "locomotion_task.xml")
    identity = hashlib.sha256(str(meshes).encode())
    for name in names:
        identity.update((source / name).read_bytes())
    if terrain_box_slots > 0:
        identity.update(f":analytical_terrain_boxes={terrain_box_slots}".encode())
    cache = cache_root or Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    destination = cache / "flashmimic" / identity.hexdigest()[:20]
    destination.mkdir(parents=True, exist_ok=True)
    for name in names:
        target = destination / name
        if target.exists():
            continue
        data = (source / name).read_bytes()
        if name == "g1_flashmimic.xml":
            model = ET.fromstring(data)
            compiler = model.find("compiler")
            if compiler is None:
                raise RuntimeError("g1_flashmimic.xml is missing <compiler> element")
            compiler.set("meshdir", str(meshes.resolve()))
            data = ET.tostring(model)
        elif name == "scene_flashmimic.xml" and terrain_box_slots > 0:
            model = ET.fromstring(data)
            worldbody = model.find("worldbody")
            if worldbody is None:
                raise RuntimeError("scene_flashmimic.xml missing <worldbody>")
            for idx in range(terrain_box_slots):
                ET.SubElement(
                    worldbody,
                    "geom",
                    {
                        "name": f"terrain_box_{idx:02d}",
                        "type": "box",
                        "pos": "0 0 -10",
                        "quat": "1 0 0 0",
                        "size": "0.01 0.01 0.01",
                        "contype": "1",
                        "conaffinity": "1",
                        "condim": "3",
                        "friction": "1.0 0.005 0.0001",
                        "rgba": "0.76 0.45 0.24 1.0",
                    },
                )
            data = ET.tostring(model)
        # Concurrent ranks may materialize the same scene simultaneously.
        with tempfile.NamedTemporaryFile(dir=destination, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        temporary.replace(target)
    return destination / "scene_flashmimic.xml"
