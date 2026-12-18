"""CUDA graph for the fixed-width SONIC root-velocity push on MJWarp."""

from __future__ import annotations

import torch
import warp as wp


@wp.kernel
def _push_root(
    time_left: wp.array(dtype=wp.float32),
    push_count: wp.array(dtype=wp.int64),
    qpos: wp.array2d(dtype=wp.float32),
    qvel: wp.array2d(dtype=wp.float32),
    refresh: wp.array(dtype=wp.int32),
    num_envs: int,
    vel_col: int,
    quat_col: int,
    dt: float,
    seed: int,
):
    row = wp.tid()
    remaining = time_left[row] - dt
    time_left[row] = remaining
    if not remaining < 1.0e-6:
        return

    offset = wp.int32(push_count[row] * wp.int64(num_envs) + wp.int64(row))
    rng = wp.rand_init(seed, offset)
    time_left[row] = wp.randf(rng, 4.0, 6.0)
    push_count[row] += wp.int64(1)
    qvel[row, vel_col] += wp.randf(rng, -0.5, 0.5)
    qvel[row, vel_col + 1] += wp.randf(rng, -0.5, 0.5)
    qvel[row, vel_col + 2] += wp.randf(rng, -0.2, 0.2)
    angular = wp.vec3(
        wp.randf(rng, -0.52, 0.52),
        wp.randf(rng, -0.52, 0.52),
        wp.randf(rng, -0.78, 0.78),
    )
    quat = wp.quat(
        qpos[row, quat_col + 1],
        qpos[row, quat_col + 2],
        qpos[row, quat_col + 3],
        qpos[row, quat_col],
    )
    local = wp.quat_rotate_inv(quat, angular)
    qvel[row, vel_col + 3] += local[0]
    qvel[row, vel_col + 4] += local[1]
    qvel[row, vel_col + 5] += local[2]
    wp.atomic_max(refresh, 0, 1)


class MjwarpPushGraph:
    """Bind MJWarp 2.7.2's stable views and refresh derived state on demand."""

    def __init__(
        self,
        robot,
        time_left: torch.Tensor,
        push_count: torch.Tensor,
        dt: float,
        seed: int,
    ):
        backend = robot._backend
        layout = getattr(backend, "_interval_root_velocity_qvel_ids", None)
        if time_left.device.type != "cuda" or layout is None:
            raise ValueError("fixed-shape push requires MJWarp with a CUDA free-root layout")
        if tuple(robot._root_body_ids) != (backend._base_body_id,):
            raise ValueError("fixed-shape push requires the backend's free root body")
        qvel_ids, quat_ids = layout
        views = backend.get_state_views(("qpos", "qvel"), device=time_left.device)
        self._backend = backend
        self._device = time_left.device
        self._num_envs = time_left.numel()
        self._refresh = wp.zeros(1, dtype=wp.int32, device=str(self._device))
        self._inputs = [
            wp.from_torch(time_left),
            wp.from_torch(push_count),
            wp.from_torch(views["qpos"]),
            wp.from_torch(views["qvel"]),
            self._refresh,
            self._num_envs,
            qvel_ids[0],
            quat_ids[0],
            dt,
            (seed ^ 0x534F4E49) & 0x7FFFFFFF,
        ]
        self._graph = None

    def _refresh_kinematics(self) -> None:
        # CUDA conditional bodies cannot contain the temporary allocations of
        # a full forward solve. _push_root mutates only qvel (never qpos), so
        # position-dependent sensors remain valid from the preceding substep
        # unless kinetic-energy sensors are configured. In mujoco-warp 4.0.1,
        # mjwarp.sensor_pos unconditionally allocates a temporary collision
        # sensor buffer even when nsensorcollision == 0, which aborts
        # wp.capture_if; skip it when no kinetic-energy sensor is present.
        backend = self._backend
        mjwarp = backend._mujoco_warp
        model, data = backend._device_model, backend._device_data
        mjwarp.kinematics(model, data)
        mjwarp.com_pos(model, data)
        mjwarp.com_vel(model, data)
        if getattr(model, "sensor_e_kinetic", False):
            mjwarp.sensor_pos(model, data)
        mjwarp.sensor_vel(model, data)

    def step(self) -> None:
        stream = wp.stream_from_torch(torch.cuda.current_stream(self._device))
        if self._graph is None:
            capture_stream = wp.Stream(device=stream.device)
            wp.load_module(device=stream.device)
            with wp.ScopedStream(capture_stream, sync_enter=False), wp.ScopedCapture(
                stream=capture_stream
            ) as capture:
                # Refresh only when at least one lane is due.
                self._refresh.zero_()
                wp.launch(_push_root, dim=self._num_envs, inputs=self._inputs, stream=capture_stream)
                wp.capture_if(self._refresh, on_true=self._refresh_kinematics, stream=capture_stream)
            self._graph = capture.graph
        wp.capture_launch(self._graph, stream=stream)
        self._backend._host_cache_stale = True
