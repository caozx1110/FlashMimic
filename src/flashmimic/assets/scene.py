"""Cold-path G1 MJCF scene materialization outside the installed package."""

from __future__ import annotations

import hashlib
import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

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


def materialize_scene(
    cache_root: Path | None = None,
    *,
    mesh_dir: Path | str | None = None,
) -> Path:
    """Materialize the Unitree G1 29-DoF MJCF scene with resolved STL mesh paths."""
    source = Path(__file__).parent / "g1"
    meshes = resolve_g1_mesh_dir(mesh_dir)
    names = ("g1_flashmimic.xml", "scene_flashmimic.xml", "locomotion_task.xml")
    identity = hashlib.sha256(str(meshes).encode())
    for name in names:
        identity.update((source / name).read_bytes())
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
        # Concurrent ranks may materialize the same scene simultaneously.
        with tempfile.NamedTemporaryFile(dir=destination, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        temporary.replace(target)
    return destination / "scene_flashmimic.xml"
