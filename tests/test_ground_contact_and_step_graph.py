"""Physics gate for downstream ground-contact filtering and UniLab 1.7.0 StepGraph parity."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from flashmimic.tasks.critic_support import bind_ground_contact_step_data
from flashmimic.tasks.step_graph import ReadBoundaryGraph

# Self-contained MJCF with a world ground plane ("floor") and a 3-body articulated probe
# whose sibling arms can deliberately self-collide while airborne or rest clear while
# the pelvis stands grounded on the floor.
_GROUND_GATE_XML = """\
<mujoco model="ground_contact_gate">
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" contype="1" conaffinity="1"/>
    <body name="pelvis" pos="0 0 0.25">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="10.0" diaginertia="0.1 0.1 0.1"/>
      <geom name="pelvis_col" type="sphere" size="0.15" contype="1" conaffinity="1"/>
      <body name="arm_left" pos="0.30 0 0.05">
        <joint name="arm_left_slide" type="slide" axis="1 0 0" range="-0.5 0.5"/>
        <inertial pos="0 0 0" mass="2.0" diaginertia="0.02 0.02 0.02"/>
        <geom name="arm_left_col" type="sphere" size="0.10" contype="1" conaffinity="1"/>
      </body>
      <body name="arm_right" pos="-0.30 0 0.05">
        <joint name="arm_right_slide" type="slide" axis="1 0 0" range="-0.5 0.5"/>
        <inertial pos="0 0 0" mass="2.0" diaginertia="0.02 0.02 0.02"/>
        <geom name="arm_right_col" type="sphere" size="0.10" contype="1" conaffinity="1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="arm_left_act" joint="arm_left_slide" kp="200" kv="10"/>
    <position name="arm_right_act" joint="arm_right_slide" kp="200" kv="10"/>
  </actuator>
</mujoco>
"""


def test_bind_ground_contact_validation_and_native_passthrough() -> None:
    calls: list[dict] = []

    class _NativeBackend:
        backend_type = "mjwarp"

        def bind_physics_step_tensor_data(
            self,
            *,
            body_names=(),
            history_length=4,
            device=None,
            ground_geom_names=(),
        ):
            calls.append(
                {
                    "body_names": tuple(body_names),
                    "history_length": history_length,
                    "device": device,
                    "ground_geom_names": tuple(ground_geom_names),
                }
            )
            return "native_view"

    out = bind_ground_contact_step_data(
        _NativeBackend(),
        body_names=("pelvis",),
        history_length=4,
        device="cpu",
        ground_geom_names=("floor",),
    )
    assert out == "native_view"
    assert calls[0]["ground_geom_names"] == ("floor",)

    with pytest.raises(ValueError, match="duplicate"):
        bind_ground_contact_step_data(
            _NativeBackend(),
            body_names=("pelvis",),
            history_length=4,
            ground_geom_names=("floor", "floor"),
        )

    class _NonMjwarpStockBackend:
        backend_type = "mujoco"

        def bind_physics_step_tensor_data(self, *, body_names=(), history_length=4, device=None):
            return "unfiltered"

    with pytest.raises(NotImplementedError, match="mjwarp"):
        bind_ground_contact_step_data(
            _NonMjwarpStockBackend(),
            body_names=("pelvis",),
            history_length=4,
            ground_geom_names=("floor",),
        )


def test_read_boundary_graph_reuses_body_packet_buffers() -> None:
    """UniLab 1.7.0+ records rp._body_packet_buffers addresses; ReadBoundaryGraph must reuse them."""
    num_envs = 4
    body_names = ("pelvis", "torso_link")
    qpos = torch.zeros((num_envs, 7), dtype=torch.float32)
    qvel = torch.zeros((num_envs, 6), dtype=torch.float32)
    # 2 bodies * (3 + 4 + 3 + 3) = 26 sensor columns
    sens = torch.zeros((num_envs, 26), dtype=torch.float32)

    existing_buffers = {
        "body_pos_w": torch.empty((num_envs, 6), dtype=torch.float32),
        "body_quat_w": torch.empty((num_envs, 8), dtype=torch.float32),
        "body_lin_vel_w": torch.empty((num_envs, 6), dtype=torch.float32),
        "body_ang_vel_w": torch.empty((num_envs, 6), dtype=torch.float32),
    }
    captured_ptrs = {k: v.data_ptr() for k, v in existing_buffers.items()}

    class _MockBackend:
        backend_type = "mjwarp"

        def __init__(self) -> None:
            self._num_envs = num_envs
            self._mujoco_warp = object()
            self._tracked_body_names = body_names
            self._tracked_sensor_slots = {
                "track_pos_w": (0, 6),
                "track_quat_w": (6, 8),
                "track_linvel_w": (14, 6),
                "track_angvel_w": (20, 6),
            }

        def _stable_tensor_field_view(self, name: str) -> torch.Tensor:
            return {"qpos": qpos, "qvel": qvel, "sensordata": sens}[name]

    rp = SimpleNamespace(
        _host_plan_value=None,
        _body_pair_contact_names=(),
        _packet_sensor_owners={},
        _site_names={},
        _packet_body_blocks=True,
        _packet_names=("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"),
        _packet_body_axes={
            k: tuple(f"robot/{b}" for b in body_names)
            for k in ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
        },
        _body_packet_buffers=existing_buffers,
        _packet={},
    )
    env = SimpleNamespace(
        device=torch.device("cpu"),
        backend=_MockBackend(),
        scene=SimpleNamespace(read_plan=rp),
        event_manager=None,
    )
    graph = ReadBoundaryGraph(env, capture_stream=None)  # type: ignore[arg-type]
    assert graph.stats.enabled is True
    graph._init_stationary_packet()
    assert graph._use_body_packet_buffers is True
    assert graph._fixed_packet is not None
    for key, ptr in captured_ptrs.items():
        assert graph._fixed_packet[key] is existing_buffers[key]
        assert graph._fixed_packet[key].data_ptr() == ptr
    assert graph._pointers_valid() is True


@pytest.mark.cuda
def test_mjwarp_ground_contact_physics_gate_and_sync_free(tmp_path: Path) -> None:
    """Mandatory Physics Gate on real MJWarp 4.1.0 + stock unisim-core 2.11.1:

    1. Airborne self-collision: unfiltered leaks > 10 N, filtered ground_max_n == 0.0 N (exact).
    2. Grounded stance: filtered ground forces match unfiltered / MuJoCo reference within < 1e-3 N.
    3. Zero host sync (`sync_debug_mode(2)`) and CUDA Graph capturable masked reset & read.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for MJWarp ground-contact physics gate")

    from unisim.backend.mjwarp.backend import MjwarpBackend
    from unisim.scene import SceneCfg

    xml_path = tmp_path / "gate.xml"
    xml_path.write_text(_GROUND_GATE_XML, encoding="utf-8")

    num_envs = 8
    device = torch.device("cuda:0")
    backend = MjwarpBackend(
        SceneCfg(model_file=str(xml_path)),
        num_envs=num_envs,
        sim_dt=0.005,
    )
    try:
        body_names = ("pelvis", "arm_left", "arm_right")
        unfiltered = backend.bind_physics_step_tensor_data(
            body_names=body_names, history_length=4, device=device
        )
        filtered = bind_ground_contact_step_data(
            backend,
            body_names=body_names,
            history_length=4,
            device=device,
            ground_geom_names=("floor",),
        )
        assert filtered.contact_force_history.shape == (num_envs, 4, 3, 3)
        assert filtered.body_height.shape == (num_envs, 3)

        all_mask = torch.ones(num_envs, dtype=torch.bool, device=device)

        # --- Gate 1: Airborne deliberate self-collision ---
        # Suspend pelvis at z=3.0m (far above floor at z=0) and drive sibling spheres
        # (radius 0.10m each) into overlap at x = +/- 0.05m (0.10m penetration -> huge force).
        qpos = torch.zeros((num_envs, 9), dtype=torch.float32, device=device)
        qpos[:, 2] = 3.0  # z = 3.0 m
        qpos[:, 3] = 1.0  # unit quat w=1
        qpos[:, 7] = -0.25  # arm_left x = 0.30 - 0.25 = +0.05 m
        qpos[:, 8] = 0.25   # arm_right x = -0.30 + 0.25 = -0.05 m
        qvel = torch.zeros((num_envs, 8), dtype=torch.float32, device=device)
        backend.set_state_tensor_mask(all_mask, qpos, qvel)
        ctrl_collide = torch.tensor([[-0.25, 0.25]], dtype=torch.float32, device=device).expand(
            num_envs, 2
        ).contiguous()
        backend.step_tensor(ctrl_collide, nsteps=4)

        unfilt_air = torch.linalg.vector_norm(unfiltered.contact_force_history, dim=-1).amax(1)
        filt_air = torch.linalg.vector_norm(filtered.contact_force_history, dim=-1).amax(1)
        assert float(unfilt_air.max().item()) > 10.0, (
            f"Expected deliberate airborne self-collision > 10 N, got {float(unfilt_air.max().item())}"
        )
        assert float(filt_air.max().item()) == 0.0, (
            f"Airborne self-collision leaked into ground contact force: {float(filt_air.max().item())} N"
        )
        # Height sanity check while airborne
        assert float(filtered.body_height[:, 0].mean().item()) > 2.5

        # --- Gate 2: Grounded stance parity (< 1e-3 N) ---
        # Place pelvis on the floor (z=0.145m, sphere radius 0.15m -> grounded contact)
        # with arms extended far apart (x = +/- 0.50m, z = 0.195m > radius 0.10m -> no self/floor contact).
        qpos_g = torch.zeros((num_envs, 9), dtype=torch.float32, device=device)
        qpos_g[:, 2] = 0.145
        qpos_g[:, 3] = 1.0
        qpos_g[:, 7] = 0.20
        qpos_g[:, 8] = -0.20
        backend.set_state_tensor_mask(all_mask, qpos_g, qvel)
        ctrl_clear = torch.tensor([[0.20, -0.20]], dtype=torch.float32, device=device).expand(
            num_envs, 2
        ).contiguous()
        for _ in range(8):
            backend.step_tensor(ctrl_clear, nsteps=4)

        unfilt_ground = unfiltered.contact_force_history
        filt_ground = filtered.contact_force_history
        ground_max_n = float(torch.linalg.vector_norm(filt_ground, dim=-1).amax(1).max().item())
        assert ground_max_n > 50.0, f"Expected grounded stance force > 50 N, got {ground_max_n}"
        max_diff_n = float((filt_ground - unfilt_ground).abs().max().item())
        assert max_diff_n < 1e-3, f"Grounded force mismatch vs reference: {max_diff_n} N >= 1e-3 N"

        # --- Gate 2b: Simultaneous grounded + self-collision ---
        # Pelvis grounded on floor while sibling arms collide with each other above floor:
        # pelvis retains > 50 N ground force, while arm_left & arm_right report exact 0.0 N ground force!
        qpos_mix = qpos_g.clone()
        qpos_mix[:, 7] = -0.25
        qpos_mix[:, 8] = 0.25
        backend.set_state_tensor_mask(all_mask, qpos_mix, qvel)
        backend.step_tensor(ctrl_collide, nsteps=4)
        unfilt_arms = float(
            torch.linalg.vector_norm(unfiltered.contact_force_history[:, :, 1:, :], dim=-1).max().item()
        )
        filt_arms = float(
            torch.linalg.vector_norm(filtered.contact_force_history[:, :, 1:, :], dim=-1).max().item()
        )
        filt_pelvis = float(
            torch.linalg.vector_norm(filtered.contact_force_history[:, :, 0, :], dim=-1).max().item()
        )
        assert unfilt_arms > 10.0, f"Expected arm-arm self-collision > 10 N, got {unfilt_arms}"
        assert filt_arms == 0.0, f"Arm self-collision leaked into ground channel: {filt_arms} N"
        assert filt_pelvis > 50.0, f"Pelvis ground force vanished: {filt_pelvis} N"

        # --- Gate 3: Zero host sync + CUDA Graph capture safety ---
        mask = torch.tensor([True, False] * (num_envs // 2), dtype=torch.bool, device=device)
        hist_ptr = filtered.contact_force_history.data_ptr()
        out_buf = torch.empty((num_envs, 3), dtype=torch.float32, device=device)
        height_buf = torch.empty((num_envs, 3), dtype=torch.float32, device=device)

        torch.cuda.synchronize(device)
        prev_mode = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode(2)
            # Masked reset & read must not trigger any host synchronization
            filtered.reset(mask)
            out_buf.copy_(torch.linalg.vector_norm(filtered.contact_force_history, dim=-1).amax(1))
            height_buf.copy_(filtered.body_height)

            # Capture masked reset + feature read in a CUDA Graph and replay cleanly
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            g = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream):
                g.capture_begin(capture_error_mode="thread_local")
                try:
                    filtered.reset(mask)
                    out_buf.copy_(
                        torch.linalg.vector_norm(filtered.contact_force_history, dim=-1).amax(1)
                    )
                    height_buf.copy_(filtered.body_height)
                finally:
                    g.capture_end()
            torch.cuda.current_stream(device).wait_stream(stream)
            g.replay()
            assert filtered.contact_force_history.data_ptr() == hist_ptr
        finally:
            torch.cuda.set_sync_debug_mode(prev_mode)

        torch.cuda.synchronize(device)
        # Masked rows were cleared to exact 0.0, unmasked rows retain non-zero pelvis force
        assert float(out_buf[mask].abs().max().item()) == 0.0
        assert float(out_buf[~mask, 0].min().item()) > 50.0
    finally:
        backend.close()
