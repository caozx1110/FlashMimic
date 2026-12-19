"""Full Domain Randomization and 6-DOF push perturbation terms for Unitree G1."""

from __future__ import annotations

import os

import torch
from unilab.managers import ManagerTermBase

try:
    from unilab.base.reset_selection import is_reset_selection
except ImportError:  # pragma: no cover

    def is_reset_selection(selector) -> bool:
        return False


class OfficialVelocityPush(ManagerTermBase):
    """6-DOF root linear/angular velocity impulse push perturbation with per-env timer."""

    def __init__(self, cfg, env):
        super().__init__(env)
        if cfg.mode != "step":
            raise ValueError("OfficialVelocityPush owns its interval clock; use step mode")
        self._rng = env.rng
        self._dt = env.step_dt
        self._robot = env.scene["robot"]
        self._robot.bind_root_linear_velocity_delta(term_name="flashmimic_push")
        self._robot.bind_root_angular_velocity_delta(term_name="flashmimic_push")
        self._ranges = torch.tensor(
            [[-0.5, 0.5], [-0.5, 0.5], [-0.2, 0.2], [-0.52, 0.52], [-0.52, 0.52], [-0.78, 0.78]],
            device=env.device,
        )
        self.time_left = self._intervals(env.num_envs)
        self.push_count = torch.zeros(env.num_envs, dtype=torch.int64, device=env.device)
        params = getattr(cfg, "params", None) or {}
        flag = params.get("sync_free", False)
        if not isinstance(flag, bool):
            raise ValueError("OfficialVelocityPush sync_free must be a bool")
        self.sync_free = flag
        if flag:
            self._bind_device_push()
        graph = params.get("fixed_shape_cuda_graph", False)
        if not isinstance(graph, bool):
            raise ValueError("OfficialVelocityPush fixed_shape_cuda_graph must be a bool")
        if graph and flag:
            raise ValueError(
                "OfficialVelocityPush: choose sync_free or fixed_shape_cuda_graph, not both"
            )
        self._push_graph = None
        if graph:
            from .push_graph import MjwarpPushGraph

            self._push_graph = MjwarpPushGraph(
                self._robot,
                self.time_left,
                self.push_count,
                self._dt,
                self._rng.generator.initial_seed(),
            )
        self._audit_every = int(os.environ.get("FLASHMIMIC_PUSH_AUDIT_EVERY", "0"))
        self._audit_calls = 0

    def _bind_device_push(self):
        b = getattr(self._robot, "_backend", None)
        need = (
            "_stable_tensor_field_view",
            "_execute_device_forward",
            "_interval_root_velocity_qvel_ids",
        )
        if b is None or not all(hasattr(b, k) for k in need) or b._interval_root_velocity_qvel_ids is None:
            raise NotImplementedError(
                "sync_free push requires the MJWarp device root-velocity path (free root body)"
            )
        ids = getattr(self._robot, "_root_body_ids", None)
        if ids is None or len(ids) != 1 or int(ids[0]) != int(b._base_body_id):
            raise NotImplementedError("sync_free push supports only the configured free root body")
        qvel_ids, quat_ids = b._interval_root_velocity_qvel_ids
        dev = self.time_left.device
        self._lin_cols = torch.as_tensor(qvel_ids[:3], dtype=torch.int64, device=dev)
        self._ang_cols = torch.as_tensor(qvel_ids[3:6], dtype=torch.int64, device=dev)
        self._quat_cols = torch.as_tensor(quat_ids, dtype=torch.int64, device=dev)
        self._device_backend = b

    def _intervals(self, n):
        return torch.rand(n, device=self._rng.device, generator=self._rng.generator) * 2.0 + 4.0

    supports_reset_selection = True

    def reset(self, env_ids=None):
        if is_reset_selection(env_ids):
            fresh = self._intervals(self.time_left.numel())
            self.time_left.copy_(torch.where(env_ids.mask, fresh, self.time_left))
            return
        ids = slice(None) if env_ids is None else env_ids
        count = self.time_left.numel() if env_ids is None else len(env_ids)
        self.time_left[ids] = self._intervals(count)

    def __call__(self, env, env_ids=None, sync_free=False, fixed_shape_cuda_graph=False):
        del fixed_shape_cuda_graph
        if self._audit_every > 0:
            self._audit_calls += 1
            if self._audit_calls % self._audit_every == 0:
                self._audit()
        if self._push_graph is not None:
            self._push_graph.step()
            return
        if self.sync_free:
            return self._call_sync_free()
        del env, env_ids, sync_free
        self.time_left -= self._dt
        rows = (self.time_left < 1.0e-6).nonzero().flatten()
        if rows.numel():
            self.time_left[rows] = self._intervals(rows.numel())
            values = torch.rand(
                (rows.numel(), 6), device=self._rng.device, generator=self._rng.generator
            )
            values = self._ranges[:, 0] + values * (self._ranges[:, 1] - self._ranges[:, 0])
            sync = getattr(getattr(self._robot, "_backend", None), "_sync_host_cache", None)
            if sync is not None:
                sync()
            self._robot.apply_root_velocity_delta_to_sim(
                values[:, :3], values[:, 3:], env_ids=rows, term_name="flashmimic_push"
            )
            self.push_count[rows] += 1

    def _audit(self):
        pc = self.push_count.detach().to("cpu")
        tl = self.time_left.detach().to("cpu")
        cnt = torch.bincount(pc.clamp(max=63), minlength=64)
        last = int(cnt.nonzero().max()) + 1 if cnt.any() else 1
        hist = torch.histc(tl, bins=12, min=0.0, max=6.0).to(torch.int64)
        mode = "graph" if self._push_graph is not None else "sync_free" if self.sync_free else "host"
        print(
            f"[PushAudit] mode={mode} calls={self._audit_calls} envs={pc.numel()} total={int(pc.sum())} "
            f"mean={float(pc.double().mean()):.4f} std={float(pc.double().std()):.4f} "
            f"count_hist={cnt[:last].tolist()} clock_hist_0to6_by0p5={hist.tolist()} "
            f"clock_min={float(tl.min()):.4f} clock_max={float(tl.max()):.4f}",
            flush=True,
        )

    def _draw_intervals_full(self):
        return self._intervals(self.time_left.numel())

    def _draw_unit_values_full(self):
        return torch.rand(
            (self.time_left.numel(), 6), device=self._rng.device, generator=self._rng.generator
        )

    def _call_sync_free(self):
        from unisim.utils import math as tensor_math

        self.time_left -= self._dt
        fire = self.time_left < 1.0e-6
        self.time_left.copy_(torch.where(fire, self._draw_intervals_full(), self.time_left))
        values = self._draw_unit_values_full()
        values = self._ranges[:, 0] + values * (self._ranges[:, 1] - self._ranges[:, 0])
        values = torch.where(fire[:, None], values, torch.zeros_like(values))
        b = self._device_backend
        if b._xfrc_pending:
            raise NotImplementedError("mixing host and device-resident interval wrenches is unsupported")
        b._device_xfrc_pending = False
        qvel = b._stable_tensor_field_view("qvel")
        qvel[:, self._lin_cols] += values[:, :3]
        b._execute_device_forward()
        quat = b._stable_tensor_field_view("qpos")[:, self._quat_cols]
        qvel[:, self._ang_cols] += tensor_math.quat_apply_inverse(quat, values[:, 3:])
        b._execute_device_forward()
        b._tracked_body_state_dirty = False
        b._host_cache_stale = True
        self.push_count += fire.to(self.push_count.dtype)


class OfficialPartialPhysics(ManagerTermBase):
    """Startup per-environment randomization of torso/wrist mass, inertia, COM, and default qpos."""

    uses_startup_rows = True
    mass_body_names = ("torso_link", "left_wrist_yaw_link", "right_wrist_yaw_link")

    def __init__(self, cfg, env):
        super().__init__(env)
        if cfg.mode != "startup" or cfg.params:
            raise ValueError("OfficialPartialPhysics requires startup mode and empty params")
        self.robot = env.scene["robot"]
        ids, names = self.robot.find_bodies(self.mass_body_names, preserve_order=True)
        if tuple(names) != self.mass_body_names:
            raise ValueError("Physical randomization requires torso and wrist_yaw bodies")
        self.mass_ids, self.default_mass = self.robot.bind_body_mass_write(
            ids, term_name="flashmimic_physics_dr"
        )
        _, self.default_inertia = self.robot.bind_body_inertia_write(
            ids, term_name="flashmimic_physics_dr"
        )
        self.com_ids, self.default_com = self.robot.bind_body_ipos_write(
            [ids[0]], term_name="flashmimic_physics_dr"
        )
        self.values = None

    def reset(self, env_ids=None):
        del env_ids

    @staticmethod
    def _default(values, n, tail_dims, device):
        values = values.to(device=device, dtype=torch.float32)
        if values.ndim == tail_dims:
            values = values.unsqueeze(0).expand(n, *values.shape)
        if values.shape[0] != n:
            raise ValueError("Physical randomization default environment dimension mismatch")
        return values

    def __call__(self, env, env_ids=None):
        rows = torch.arange(env.num_envs, device=env.device, dtype=torch.int64)
        if env_ids is not None and not torch.equal(env_ids, rows):
            raise ValueError("OfficialPartialPhysics startup requires every environment row")
        if self.values is None:

            def uniform(low, high, shape):
                return low + (high - low) * torch.rand(
                    shape, device=env.rng.device, generator=env.rng.generator
                )

            mass = self._default(self.default_mass, env.num_envs, 1, env.device)
            scale = uniform(0.8, 2.5, (env.num_envs, len(self.mass_ids)))
            randomized_mass = (mass * scale).clamp_min(1e-6)
            ratio = randomized_mass / mass
            inertia = self._default(self.default_inertia, env.num_envs, 2, env.device)
            bounds = torch.tensor([0.025, 0.05, 0.05], device=env.device)
            com = self._default(self.default_com, env.num_envs, 2, env.device)
            com = com + uniform(-bounds, bounds, (env.num_envs, 3))[:, None, :]
            default = self.robot.data.default_joint_pos(env.device)
            if default.shape != (env.num_envs, 29):
                raise ValueError("Joint defaults require writable per-environment 29D rows")
            self.nominal_joint_pos = default.clone()
            self.values = {
                "mass": randomized_mass,
                "inertia": inertia * ratio[..., None],
                "com": com,
                "joint_pos": default + uniform(-0.01, 0.01, default.shape),
            }
            if not all(bool(torch.isfinite(value).all()) for value in self.values.values()):
                raise ValueError("Non-finite physical randomization values")
        self.robot.record_startup_body_mass_to_sim(
            self.values["mass"], body_ids=self.mass_ids, env_ids=rows, term_name="flashmimic_physics_dr"
        )
        self.robot.write_body_inertia_to_sim(
            self.values["inertia"],
            body_ids=self.mass_ids,
            env_ids=rows,
            term_name="flashmimic_physics_dr",
        )
        self.robot.record_startup_body_ipos_to_sim(
            self.values["com"], body_ids=self.com_ids, env_ids=rows, term_name="flashmimic_physics_dr"
        )
        self.robot.data.default_joint_pos(env.device).copy_(self.values["joint_pos"])
        env.command_manager.get_term("motion")._sonic_default_joint_pos.copy_(
            self.values["joint_pos"]
        )
        env.action_manager.get_term("joint_pos").refresh_default_position_offset()


class ParitySlidingFriction(ManagerTermBase):
    """Startup 64-bucket sliding friction randomization across all robot collision geoms."""

    uses_startup_rows = True

    def __init__(self, cfg, env):
        super().__init__(env)
        if cfg.mode != "startup" or dict(cfg.params) != {
            "sliding_range": [0.3, 1.6],
            "num_buckets": 64,
        }:
            raise ValueError("ParitySlidingFriction requires sliding_range=[0.3, 1.6], num_buckets=64")
        self.robot = env.scene["robot"]
        self.geom_ids, self.defaults = self.robot.bind_geom_friction_write(
            term_name="flashmimic_friction_dr"
        )
        self.values = None

    def reset(self, env_ids=None):
        del env_ids

    def __call__(self, env, env_ids=None, sliding_range=(0.3, 1.6), num_buckets=64):
        if tuple(sliding_range) != (0.3, 1.6) or num_buckets != 64:
            raise ValueError("Unexpected sliding friction parameters")
        rows = torch.arange(env.num_envs, device=env.device, dtype=torch.int64)
        if env_ids is not None and not torch.equal(env_ids, rows):
            raise ValueError("ParitySlidingFriction startup requires every environment row")
        if self.values is None:
            self.buckets = 0.3 + 1.3 * torch.rand(
                (64,), device=env.rng.device, generator=env.rng.generator
            )
            # Sample one coherent ground friction bucket per environment and broadcast across all geoms.
            self.bucket_ids = torch.randint(
                64,
                (env.num_envs, 1),
                device=env.rng.device,
                generator=env.rng.generator,
            )
            self.values = OfficialPartialPhysics._default(
                self.defaults, env.num_envs, 2, env.device
            ).clone()
            self.values[..., 0] = self.buckets[self.bucket_ids].to(device=env.device)
        self.robot.write_geom_friction_to_sim(
            self.values, geom_ids=self.geom_ids, env_ids=rows, term_name="flashmimic_friction_dr"
        )


__all__ = [
    "OfficialPartialPhysics",
    "OfficialVelocityPush",
    "ParitySlidingFriction",
]
