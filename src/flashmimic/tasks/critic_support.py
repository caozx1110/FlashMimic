"""Critic-only body support observation: ground-contact flags, heights, and shock history.

When ``ground_geom_names`` is specified (e.g. ``["floor"]``), contacts are filtered
purely downstream inside FlashMimic so only collisions between robot collision geoms
and the named world ground geoms contribute to ``contact_force_history`` — self-collisions
contribute strictly ``0.0 N`` while grounded contact forces stay bit-exact with MuJoCo/MJWarp.
"""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from unilab.base.reset_selection import is_reset_selection
from unilab.managers import ManagerTermBase

from .tensor_observations import _command

SUPPORT_THRESHOLD_N = 1.0
SUPPORT_FORCE_HISTORY = 4

wp: Any = None
_GROUND_KERNELS: tuple[Any, Any] | None = None


def _get_ground_contact_kernels() -> tuple[Any, Any]:
    """Lazily compile Warp kernels for ground-only substep contact accumulation."""
    global wp, _GROUND_KERNELS
    if _GROUND_KERNELS is not None:
        return _GROUND_KERNELS

    import warp as _wp

    wp = _wp

    @wp.kernel
    def _shift_ground_history(history: wp.array4d(dtype=wp.float32), length: int):
        env, body, axis = wp.tid()
        for h in range(length - 1, 0, -1):
            history[env, h, body, axis] = history[env, h - 1, body, axis]
        history[env, 0, body, axis] = 0.0

    @wp.kernel
    def _accumulate_ground_contacts(
        nacon: wp.array(dtype=wp.int32),
        worlds: wp.array(dtype=wp.int32),
        geoms: wp.array(dtype=wp.vec2i),
        frames: wp.array(dtype=wp.mat33),
        forces: wp.array(dtype=wp.spatial_vector),
        geom_body: wp.array(dtype=wp.int32),
        selected: wp.array(dtype=wp.int32),
        geom_kind: wp.array(dtype=wp.int32),
        history: wp.array4d(dtype=wp.float32),
    ):
        contact = wp.tid()
        if contact < nacon[0]:
            world = worlds[contact]
            for side in range(2):
                geom = geoms[contact][side]
                if geom >= 0:
                    other = geoms[contact][1 - side]
                    if other < 0 or geom_kind[geom] != 1 or geom_kind[other] != 2:
                        geom = -1
                if geom >= 0:
                    body = selected[geom_body[geom]]
                    if body >= 0:
                        sign = float(2 * side - 1)
                        for axis in range(3):
                            wp.atomic_add(
                                history,
                                world,
                                0,
                                body,
                                axis,
                                sign * forces[contact][0] * frames[contact][0, axis],
                            )

    _GROUND_KERNELS = (_shift_ground_history, _accumulate_ground_contacts)
    return _GROUND_KERNELS


def _validate_ground_geom_names(names: Sequence[str]) -> tuple[str, ...]:
    if isinstance(names, (str, bytes)) or not isinstance(names, Sequence):
        raise ValueError("ground_geom_names must be a sequence of nonempty names")
    result = tuple(names)
    if any(not isinstance(name, str) or not name for name in result):
        raise ValueError("ground_geom_names must contain nonempty names")
    if len(set(result)) != len(result):
        raise ValueError("ground_geom_names must not contain duplicate names")
    return result


def _build_mjwarp_ground_contact_view(
    backend: Any,
    *,
    body_names: Sequence[str],
    history_length: int,
    device: Any | None,
    ground_geom_names: Sequence[str],
) -> Any:
    """Create and register a downstream ground-only physics-step view on stock MJWarp."""
    import warp as wp
    from unisim.backend.mjwarp.physics_step_tensor_data import MjwarpPhysicsStepTensorDataView

    ground_names = _validate_ground_geom_names(ground_geom_names)
    backend._require_entity_healthy()
    reference = backend._stable_tensor_field_view("qvel")
    if device is not None:
        requested = torch.device(device)
        if requested.type == "cuda" and requested.index is None:
            requested = torch.device("cuda", torch.cuda.current_device())
        if requested != reference.device:
            raise ValueError(
                f"mjwarp physics-step tensor data must live on {reference.device}, "
                f"requested {requested}"
            )

    shift_kernel, accumulate_kernel = _get_ground_contact_kernels()

    class MjwarpGroundContactStepView(MjwarpPhysicsStepTensorDataView):
        """Downstream ground-filtered ``MjwarpPhysicsStepTensorDataView``.

        Subclasses ``unisim``'s standard physics-step view without modifying ``unisim``:
        runs on every MJWarp substep in the native Warp stream (CUDA-Graph capturable,
        zero host sync), accumulates only robot-vs-ground contact normal forces, and
        exposes fixed-address ``body_height`` from ``data.xpos[..., 2]``.
        """

        def __init__(self) -> None:
            super().__init__(
                backend,
                joint_names=(),
                body_names=body_names,
                history_length=history_length,
            )
            contype, conaffinity = backend.get_geom_contact_masks()
            geom_bodyid = backend.get_geom_body_ids()
            collision = (contype != 0) | (conaffinity != 0)
            geom_kind = np.where(collision & (geom_bodyid != 0), 1, 0).astype(np.int32)
            for name in ground_names:
                try:
                    index = int(backend.get_geom_id(name))
                except (KeyError, ValueError) as exc:
                    raise ValueError(
                        f"Ground geom {name!r} must be a collidable world geom"
                    ) from exc
                if geom_bodyid[index] != 0 or not bool(collision[index]):
                    raise ValueError(f"Ground geom {name!r} must be a collidable world geom")
                geom_kind[index] = 2
            self.ground_geom_names = ground_names
            self._geom_kind = wp.array(geom_kind, dtype=wp.int32, device=self._device)
            self._body_world_z = backend._torch_view(backend._device_data.xpos)[..., 2]
            body_ids = backend.get_body_ids(self.body_names)
            self._body_indices = torch.as_tensor(
                body_ids, dtype=torch.int64, device=self._body_world_z.device
            )

        def after_step(self) -> None:
            b = self._backend
            data = b._device_data
            if self._b:
                wp.launch(
                    shift_kernel,
                    (self._n, self._b, 3),
                    inputs=[self._history, self.history_length],
                    device=self._device,
                )
                if self._contacts.size:
                    b._mujoco_warp.contact_force(
                        b._device_model, data, self._contacts, False, self._forces
                    )
                    wp.launch(
                        accumulate_kernel,
                        self._contacts.size,
                        inputs=[
                            data.nacon,
                            data.contact.worldid,
                            data.contact.geom,
                            data.contact.frame,
                            self._forces,
                            self._geom_body,
                            self._selected,
                            self._geom_kind,
                            self._history,
                        ],
                        device=self._device,
                    )

        @property
        def body_height(self) -> torch.Tensor:
            self._backend._require_entity_healthy()
            return self._body_world_z.index_select(1, self._body_indices)

    view = MjwarpGroundContactStepView()
    backend._physics_step_tensor_views += (view,)
    return view


def bind_ground_contact_step_data(
    backend: Any,
    *,
    body_names: Sequence[str],
    history_length: int,
    device: Any | None = None,
    ground_geom_names: Sequence[str] | None = None,
) -> Any:
    """Bind physics-step contact history, filtering to ``ground_geom_names`` when requested.

    Uses native ``backend.bind_physics_step_tensor_data(..., ground_geom_names=...)`` if the
    backend exposes that parameter; otherwise builds the pure-downstream MJWarp ground-contact
    view compatible with official PyPI ``unisim-core==2.11.1`` + ``mujoco-warp==4.1.0``.
    """
    if not ground_geom_names:
        return backend.bind_physics_step_tensor_data(
            body_names=body_names,
            history_length=history_length,
            device=device,
        )
    ground_tuple = _validate_ground_geom_names(ground_geom_names)
    bind_fn = backend.bind_physics_step_tensor_data
    try:
        sig = inspect.signature(bind_fn)
    except (TypeError, ValueError):
        sig = None
    if sig is not None and (
        "ground_geom_names" in sig.parameters
        or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    ):
        return bind_fn(
            body_names=body_names,
            history_length=history_length,
            device=device,
            ground_geom_names=ground_tuple,
        )
    if getattr(backend, "backend_type", None) != "mjwarp":
        raise NotImplementedError(
            "Downstream ground_geom_names contact filtering requires the mjwarp backend"
        )
    return _build_mjwarp_ground_contact_view(
        backend,
        body_names=body_names,
        history_length=history_length,
        device=device,
        ground_geom_names=ground_tuple,
    )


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
        ground_geom_names = (
            tuple(cfg.params["ground_geom_names"]) if self.ground_only else None
        )
        self.physics = bind_ground_contact_step_data(
            env.backend,
            body_names=names,
            history_length=int(cfg.params.get("force_history", SUPPORT_FORCE_HISTORY)),
            device=env.device,
            ground_geom_names=ground_geom_names,
        )

    def reset(self, env_ids=None):
        # A ResetSelection clears through the view's full-width bool mask (fixed shape, graph capturable).
        self.physics.reset(env_ids.mask if is_reset_selection(env_ids) else env_ids)

    def __call__(
        self,
        env,
        body_names,
        command_name="motion",
        threshold=SUPPORT_THRESHOLD_N,
        force_history=SUPPORT_FORCE_HISTORY,
        ground_geom_names=None,
        include_log_force: bool = False,
        sensor_cfg=None,
    ):
        force = torch.linalg.vector_norm(self.physics.contact_force_history, dim=-1).amax(1)  # [N, B]
        contact = (force > threshold).to(force.dtype)
        height = (
            self.physics.body_height
            if self.ground_only
            else _command(env, command_name).robot_body_pos_w[..., 2]
        ).to(force.dtype)
        features = (contact, height)
        if include_log_force:
            features += (torch.log1p(force * 0.01),)
        return torch.cat(features, dim=-1)
