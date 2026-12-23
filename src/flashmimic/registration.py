"""Public UniLab task registration entry point for FlashMimic (TorchEnv Direct)."""

from __future__ import annotations

from unilab.base import registry

from flashmimic.robots import G1, T800

TASK_NAME = "FlashMimicDirectG1Tracking"
DIRECT_G1_TASK_NAME = TASK_NAME
DIRECT_T800_TASK_NAME = "FlashMimicDirectT800Tracking"


def make_flashmimic_env(cfg, num_envs: int = 1, backend_type: str = "mjwarp"):
    """Build a FlashMimic ``UniLab TorchEnv`` Direct tracking environment."""
    from flashmimic.engine.unilab_direct import make_direct_env

    return make_direct_env(cfg, num_envs=num_envs, backend_type=backend_type)


def _register_tasks() -> None:
    for task_name, robot_name in (
        (DIRECT_G1_TASK_NAME, G1.name),
        (DIRECT_T800_TASK_NAME, T800.name),
    ):
        if not registry.contains(task_name):
            def _make_cfg(robot: str = robot_name):
                from flashmimic.engine.unilab_direct import FlashMimicDirectEnvCfg

                return FlashMimicDirectEnvCfg(robot=robot)

            registry.register_env_config(task_name, _make_cfg)
            registry.register_env(task_name, make_flashmimic_env, sim_backend="mjwarp")


def ensure_registered() -> None:
    """Idempotently register FlashMimic Direct tasks with UniLab."""
    registry.ensure_registries()
    _register_tasks()


_register_tasks()
