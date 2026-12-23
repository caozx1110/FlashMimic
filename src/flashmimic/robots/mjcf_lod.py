"""MJCF simplification and two-stage physics LOD helpers for humanoid training acceleration."""

from __future__ import annotations

from xml.etree import ElementTree as ET

from flashmimic.robots import G1

PHYSICS_LOD_MODES = frozenset({"none", "stage1_spheres"})

# Statically verified unreachable G1 body pairs (min geom distance > 20 mm across
# 5,000 random/extreme poses in [jnt_range +- 0.1 rad] + BONES-SEED poses).
G1_UNREACHABLE_BODY_PAIRS: tuple[tuple[str, str], ...] = (
    ("left_hip_yaw_link", "left_ankle_roll_link"),
    ("right_hip_yaw_link", "right_ankle_roll_link"),
    ("pelvis", "left_shoulder_yaw_link"),
    ("pelvis", "right_shoulder_yaw_link"),
    ("pelvis", "torso_link"),
    ("left_elbow_link", "left_wrist_yaw_link"),
    ("right_elbow_link", "right_wrist_yaw_link"),
    ("left_hip_roll_link", "right_hip_roll_link"),
)


def apply_mjcf_simplifications(
    root: ET.Element,
    spec,
    *,
    disable_sensors: bool = False,
    prune_self_collision: bool = False,
    physics_lod: str | None = None,
) -> str:
    """Apply optional sensor removal, unreachable self-collision pruning, and Stage-1 sphere LOD."""
    lod = "none" if physics_lod is None else str(physics_lod).strip().lower()
    if lod not in PHYSICS_LOD_MODES:
        raise ValueError(
            f"invalid physics_lod: {physics_lod!r}; expected one of {sorted(PHYSICS_LOD_MODES)}"
        )
    if spec is G1:
        if lod == "stage1_spheres":
            # Retain the 4 contact spheres (same sole plane z = -0.035 as capsules)
            # and remove the 7 redundant foot_capsule geoms.
            for side in ("left", "right"):
                body = root.find(f".//body[@name='{side}_ankle_roll_link']")
                if body is not None:
                    for geom in list(body.findall("geom[@class='foot_capsule']")):
                        body.remove(geom)
        if prune_self_collision and lod == "none":
            contact_el = root.find("contact")
            if contact_el is None:
                contact_el = ET.SubElement(root, "contact")
            existing = {
                tuple(sorted((el.get("body1", ""), el.get("body2", ""))))
                for el in contact_el.findall("exclude")
            }
            for b1, b2 in G1_UNREACHABLE_BODY_PAIRS:
                key = tuple(sorted((b1, b2)))
                if key not in existing:
                    ET.SubElement(contact_el, "exclude", {"body1": b1, "body2": b2})
                    existing.add(key)
    if lod == "stage1_spheres":
        # Disable robot-robot self-collision in Stage 1 while preserving 100% of
        # robot-floor / robot-terrain contacts (including Critic body_support forces).
        worldbody = root.find("worldbody")
        if worldbody is not None:
            for g in worldbody.findall("geom"):
                g.set("contype", "1")
                g.set("conaffinity", "2")
            for body in worldbody.findall(".//body"):
                for g in body.findall("geom"):
                    if g.get("class") == "visual" or (
                        g.get("contype") == "0" and g.get("conaffinity") == "0"
                    ):
                        continue
                    g.set("contype", "2")
                    g.set("conaffinity", "1")
    if disable_sensors:
        # TrainingEngine reads kinematics/qpos/qvel/efc.force directly and never reads
        # d.sensordata; stripping unused sensors eliminates _contact_sort + rne_postconstraint.
        for s in list(root.findall("sensor")):
            root.remove(s)
    return lod


def append_terrain_box_slots(root: ET.Element, terrain_box_slots: int) -> None:
    """Append placeholder analytical terrain box geoms to an MJCF ``<worldbody>``."""
    if terrain_box_slots <= 0:
        return
    worldbody = root.find(".//worldbody")
    if worldbody is None:
        raise ValueError("MJCF missing <worldbody>")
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


def apply_mjmodel_options(
    m,
    *,
    disable_sensors: bool = False,
    solver_iterations: int | None = None,
    solver_ls_iterations: int | None = None,
    noslip: bool = False,
) -> None:
    """Apply optional sensor/solver/noslip flags onto a compiled ``mujoco.MjModel``."""
    import mujoco as mj

    if disable_sensors:
        m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_SENSOR)
    if solver_iterations is not None:
        if int(solver_iterations) < 1:
            raise ValueError(f"solver_iterations must be >= 1, got {solver_iterations!r}")
        m.opt.iterations = int(solver_iterations)
    if solver_ls_iterations is not None:
        if int(solver_ls_iterations) < 1:
            raise ValueError(f"solver_ls_iterations must be >= 1, got {solver_ls_iterations!r}")
        m.opt.ls_iterations = int(solver_ls_iterations)
    if noslip:
        primal_noslip = getattr(mj.mjtEnableBit, "mjENBL_PRIMALNOSLIP", None)
        if primal_noslip is not None:
            m.opt.enableflags |= int(primal_noslip)
        m.opt.noslip_iterations = 2
