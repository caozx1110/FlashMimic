"""仅供 critic 使用的支撑观测：接触标志和刚体世界系高度。

默认 CC 使用 motion 刚体和全部接触。指定 ground_geom_names 后，使用独立的
碰撞刚体顺序，只聚合这些地面 geom 的接触，仍取最近四个子步的最大法向合力。
"""

from __future__ import annotations

import torch
from unilab.base.reset_selection import is_reset_selection
from unilab.managers import ManagerTermBase

from .tensor_observations import _command

SUPPORT_THRESHOLD_N = 1.0
SUPPORT_FORCE_HISTORY = 4


class robot_body_support(ManagerTermBase):
    supports_reset_selection = True

    def __init__(self, cfg, env):
        super().__init__(env)
        names = tuple(cfg.params["body_names"])
        if not names:
            raise ValueError("robot_body_support needs the motion command body_names")
        sensor = cfg.params.get("sensor_cfg")
        if sensor is not None and dict(sensor) != {"name": "contact_forces"}:
            raise ValueError("robot_body_support requires the contact_forces source")
        self.body_names = names
        self.ground_only = "ground_geom_names" in cfg.params
        binding = (
            {"ground_geom_names": tuple(cfg.params["ground_geom_names"])}
            if self.ground_only else {}
        )
        self.physics = env.backend.bind_physics_step_tensor_data(
            body_names=names,
            history_length=int(cfg.params.get("force_history", SUPPORT_FORCE_HISTORY)),
            device=env.device,
            **binding,
        )

    def reset(self, env_ids=None):
        # A ResetSelection clears through the view's full-width bool mask (fixed shape, graph capturable).
        self.physics.reset(env_ids.mask if is_reset_selection(env_ids) else env_ids)

    def __call__(self, env, body_names, command_name="motion", threshold=SUPPORT_THRESHOLD_N,
                 force_history=SUPPORT_FORCE_HISTORY, ground_geom_names=None,
                 include_log_force: bool = False, sensor_cfg=None):
        force = torch.linalg.vector_norm(self.physics.contact_force_history, dim=-1).amax(1)  # [N, B]
        contact = (force > threshold).to(force.dtype)
        height = (
            self.physics.body_height
            if self.ground_only else _command(env, command_name).robot_body_pos_w[..., 2]
        ).to(force.dtype)
        features = (contact, height)
        if include_log_force:
            features += (torch.log1p(force * 0.01),)
        return torch.cat(features, dim=-1)
