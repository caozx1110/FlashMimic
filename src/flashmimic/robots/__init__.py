from collections.abc import Mapping

from .base import RobotSpec
from .g1 import G1
from .t800 import T800

REGISTERED_ROBOT_SPECS: tuple[RobotSpec, ...] = (G1, T800)


def robot_spec(robot="g1_29dof") -> RobotSpec:
    if isinstance(robot, RobotSpec):
        return robot
    for spec in REGISTERED_ROBOT_SPECS:
        if robot == spec.name:
            return spec
    raise ValueError(f"Unknown SONIC robot {robot!r}")


def from_cfg(cfg) -> RobotSpec:
    if isinstance(cfg, RobotSpec):
        return cfg
    if isinstance(cfg, str):
        return robot_spec(cfg)
    if isinstance(cfg, Mapping):
        explicit = cfg.get("robot_spec")
        if isinstance(explicit, RobotSpec):
            return explicit
        if isinstance(cfg.get("robot"), str):
            return robot_spec(cfg["robot"])
        v2 = cfg.get("flashmimic_v2")
        if isinstance(v2, Mapping) and isinstance(v2.get("robot"), str):
            return robot_spec(v2["robot"])
        if isinstance(cfg.get("config"), Mapping):
            return from_cfg(cfg["config"])
        env = cfg.get("env")
        if isinstance(env, Mapping):
            act = env.get("actions", {}).get("joint_pos")
            if isinstance(act, Mapping) and isinstance(act.get("robot"), str):
                return robot_spec(act["robot"])
            mp = env.get("commands", {}).get("motion", {}).get("params")
            if isinstance(mp, Mapping) and isinstance(mp.get("robot"), str):
                return robot_spec(mp["robot"])
        return G1
    explicit = getattr(cfg, "robot_spec", None)
    if isinstance(explicit, RobotSpec):
        return explicit
    robot = getattr(cfg, "robot", G1.name)
    return robot_spec(G1.name if robot is None else robot)
