"""Public UniLab task registration entry point for FlashMimic."""

from __future__ import annotations

from unilab.base import registry
from unilab.envs import ManagerBasedRlEnvCfg, make_manager_based_rl_env

from flashmimic.assets.scene import SCENE_URI_ALIASES, materialize_scene

TASK_NAME = "FlashMimicG1Tracking"
LEGACY_TASK_ALIAS = "SonicTorchFlashSACG1Tracking"


def make_flashmimic_env(
    cfg: ManagerBasedRlEnvCfg, num_envs: int = 1, backend_type: str = "mjwarp"
):
    """Build the FlashMimic Unitree G1 29-DoF whole-body motion tracking environment."""
    from flashmimic.tasks.tensor_env import FlashMimicG1Env

    if str(cfg.scene.model_file) in SCENE_URI_ALIASES:
        cfg.scene.model_file = str(materialize_scene())
    return make_manager_based_rl_env(
        cfg, num_envs=num_envs, backend_type=backend_type, env_cls=FlashMimicG1Env
    )


def ensure_registered() -> None:
    """Ensure FlashMimic tasks are registered with UniLab (safe to call repeatedly)."""
    registry.ensure_registries()


for _task_name in (TASK_NAME, LEGACY_TASK_ALIAS):
    registry.register_env_config(_task_name, ManagerBasedRlEnvCfg)
    registry.register_env(_task_name, make_flashmimic_env, sim_backend="mjwarp")
