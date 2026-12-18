"""Unit, contract, robot-agnosticism, and CUDA-Graph tests for the opt-in ``async_cpu_to`` plugin."""

from __future__ import annotations

import ast
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import mujoco
import numpy as np
import pytest
import torch

DEPLOY_DIR = Path(__file__).resolve().parents[1] / "deploy"
if str(DEPLOY_DIR) not in sys.path:
    sys.path.insert(0, str(DEPLOY_DIR))

from flashmimic_contract import (  # noqa: E402
    ACTOR_OBS_DIM,
    ActionDecoderConfig,
    FlashMimicActionDecoder,
    FlashMimicObsBuilder,
    POLICY_TO_JOINT_ARR,
    SONIC_DEFAULT_JOINT_POS_SDK,
)
from flashmimic.algorithms.replay import build_replay_batch_transform  # noqa: E402
from flashmimic.cli.train import build_parser as build_train_parser  # noqa: E402
from flashmimic.config import load_config  # noqa: E402
from flashmimic.plugins.async_cpu_to import (  # noqa: E402
    AsyncCpuToPool,
    BatchRolloutResult,
    CpuRolloutAdapter,
    DialMppiConfig,
    DialMppiSolver,
    PolicyRolloutResult,
    PriorRing,
    TaskStateSnapshot,
    build_knot_basis,
    compute_dial_noise_schedule,
    parse_async_cpu_to_config,
    select_worker_cpu_ids,
)
from flashmimic.plugins.async_cpu_to.g1_tracking_adapter import (  # noqa: E402
    G1ActionDecoderParams,
    _quat_apply_inverse,
    _quat_to_rot6,
    _yaw_only_quat,
    compute_supermimic_goal_at_frame,
    decode_g1_normalized_action,
)

# ---------------------------------------------------------------------------
# Inline Non-G1 Synthetic MuJoCo Robot (2-DoF Cart-Double-Pendulum)
# Proves DialMppiSolver + CpuRolloutAdapter + AsyncCpuToPool are 100%
# robot-agnostic and task-agnostic (ZERO humanoid/G1 code).
# ---------------------------------------------------------------------------

_SYNTHETIC_CART_DOUBLE_PENDULUM_XML = """
<mujoco model="synthetic_cart_double_pendulum">
  <option timestep="0.01" gravity="0 0 -9.81" integrator="RK4"/>
  <worldbody>
    <geom name="rail" type="capsule" fromto="-2.5 0 0 2.5 0 0" size="0.02" contype="0" conaffinity="0"/>
    <body name="cart" pos="0 0 0">
      <joint name="slider" type="slide" axis="1 0 0" range="-2.0 2.0" damping="0.1"/>
      <geom type="box" size="0.15 0.08 0.08" mass="1.0" contype="0" conaffinity="0"/>
      <body name="pole1" pos="0 0 0">
        <joint name="hinge1" type="hinge" axis="0 1 0" damping="0.02"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.5" size="0.03" mass="0.3" contype="0" conaffinity="0"/>
        <body name="pole2" pos="0 0 0.5">
          <joint name="hinge2" type="hinge" axis="0 1 0" damping="0.02"/>
          <geom type="capsule" fromto="0 0 0 0 0 0.5" size="0.025" mass="0.2" contype="0" conaffinity="0"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="cart_force" joint="slider" gear="35" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="hinge2_torque" joint="hinge2" gear="6" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""


class SyntheticCartDoublePendulumAdapter:
    """Minimal 2-DoF non-G1 MuJoCo ``CpuRolloutAdapter`` used to verify robot-agnostic TO."""

    def __init__(self, substeps: int = 2, max_tilt_rad: float = 0.65) -> None:
        self._model = mujoco.MjModel.from_xml_string(_SYNTHETIC_CART_DOUBLE_PENDULUM_XML)
        self._data = mujoco.MjData(self._model)
        self._substeps = int(substeps)
        self._max_tilt = float(max_tilt_rad)
        self.action_dim = int(self._model.nu)
        self.action_low = np.full((self.action_dim,), -1.0, dtype=np.float32)
        self.action_high = np.full((self.action_dim,), 1.0, dtype=np.float32)
        self.control_dt = float(self._model.opt.timestep) * self._substeps

    def _obs(self) -> np.ndarray:
        return np.concatenate([self._data.qpos, self._data.qvel]).astype(np.float32)

    def _reset_to(self, snapshot: TaskStateSnapshot) -> None:
        mujoco.mj_resetData(self._model, self._data)
        self._data.qpos[:] = np.asarray(snapshot.state_payload["qpos"], dtype=np.float64)
        self._data.qvel[:] = np.asarray(snapshot.state_payload["qvel"], dtype=np.float64)
        mujoco.mj_forward(self._model, self._data)

    def _step(self, action: np.ndarray) -> tuple[float, bool]:
        u = np.clip(action, self.action_low, self.action_high)
        self._data.ctrl[:] = u.astype(np.float64)
        for _ in range(self._substeps):
            mujoco.mj_step(self._model, self._data)
        x, th1, th2 = float(self._data.qpos[0]), float(self._data.qpos[1]), float(self._data.qpos[2])
        upright = math.cos(th1) + math.cos(th1 + th2)
        rew = 1.0 + 0.5 * upright - 0.15 * x * x - 0.02 * float(np.dot(u, u))
        done = abs(th1) > self._max_tilt or abs(th1 + th2) > self._max_tilt * 1.3 or abs(x) > 1.8
        return float(rew), bool(done)

    def rollout_policy(
        self,
        snapshot: TaskStateSnapshot,
        policy_fn: Any,
        horizon: int,
        *,
        discount: float = 1.0,
    ) -> PolicyRolloutResult:
        self._reset_to(snapshot)
        actions = np.zeros((horizon, self.action_dim), dtype=np.float32)
        total_ret = 0.0
        g = 1.0
        surv = 0
        done = False
        obs = self._obs()
        for t in range(horizon):
            a = np.clip(np.asarray(policy_fn(obs), dtype=np.float32), self.action_low, self.action_high)
            actions[t] = a
            rew, step_done = self._step(a)
            total_ret += g * rew
            g *= discount
            surv += 1
            obs = self._obs()
            if step_done:
                done = True
                break
        return PolicyRolloutResult(
            actions=actions,
            total_return=float(total_ret),
            survival_steps=int(surv),
            terminated=bool(done),
            final_obs=obs,
            physics_steps=int(surv),
        )

    def rollout_batch(
        self,
        snapshot: TaskStateSnapshot,
        action_seqs: np.ndarray,
        *,
        discount: float = 1.0,
    ) -> BatchRolloutResult:
        k_n, h_n, _ = action_seqs.shape
        returns = np.zeros((k_n,), dtype=np.float32)
        surv = np.zeros((k_n,), dtype=np.int32)
        dones = np.zeros((k_n,), dtype=np.bool_)
        final_obs = np.zeros((k_n, 6), dtype=np.float32)
        phys_steps = 0
        for i in range(k_n):
            self._reset_to(snapshot)
            ret = 0.0
            g = 1.0
            s_i = 0
            d_i = False
            for t in range(h_n):
                rew, step_done = self._step(action_seqs[i, t])
                ret += g * rew
                g *= discount
                s_i += 1
                if step_done:
                    d_i = True
                    break
            returns[i] = ret
            surv[i] = s_i
            dones[i] = d_i
            final_obs[i] = self._obs()
            phys_steps += s_i
        return BatchRolloutResult(
            returns=returns,
            survival_steps=surv,
            done_flags=dones,
            final_obs=final_obs,
            physics_steps=int(phys_steps),
        )


def _make_synthetic_adapter() -> SyntheticCartDoublePendulumAdapter:
    return SyntheticCartDoublePendulumAdapter()


def _make_weak_linear_policy() -> Any:
    def _policy(obs: np.ndarray) -> np.ndarray:
        del obs
        return np.zeros((2,), dtype=np.float32)

    return _policy


# ---------------------------------------------------------------------------
# 1. Opt-In Default OFF & Config/CLI Contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "config_name",
    [
        "base.yaml",
        "flashmimic_w30.yaml",
        "flashmimic_w90.yaml",
        "flashmimic_w120.yaml",
        "flashmimic_w180.yaml",
    ],
)
def test_async_cpu_to_defaults_strictly_disabled_in_all_configs(config_name: str) -> None:
    cfg = load_config(config_name)
    assert "async_cpu_to" in cfg
    assert cfg["async_cpu_to"]["enabled"] is False
    parsed = parse_async_cpu_to_config(cfg)
    assert parsed.enabled is False


def test_async_cpu_to_config_parser_overlay_and_cli(tmp_path: Path) -> None:
    overlay = tmp_path / "with_to.yaml"
    overlay.write_text(
        "async_cpu_to:\n"
        "  enabled: true\n"
        "  num_workers: 4\n"
        "  prior_ratio: 0.08\n"
        "  prior_ratio_end: 0.02\n"
        "  prior_ratio_anneal_steps: 1000\n"
        "  solver:\n"
        "    horizon_steps: 20\n"
        "    num_knots: 5\n",
        encoding="utf-8",
    )
    cfg = load_config(overlay)
    parsed = parse_async_cpu_to_config(cfg)
    assert parsed.enabled is True
    assert parsed.num_workers == 4
    assert parsed.solver.horizon_steps == 20
    assert parsed.solver.num_knots == 5
    assert math.isclose(parsed.prior_ratio_for_iteration(0), 0.08, rel_tol=1e-6)
    assert math.isclose(parsed.prior_ratio_for_iteration(500), 0.05, rel_tol=1e-6)
    assert math.isclose(parsed.prior_ratio_for_iteration(2000), 0.02, rel_tol=1e-6)

    # Default CLI leaves --async-cpu-to off
    parser = build_train_parser()
    args_off = parser.parse_args(["--output-dir", str(tmp_path / "out")])
    assert args_off.async_cpu_to is False
    args_on = parser.parse_args(
        [
            "--output-dir",
            str(tmp_path / "out"),
            "--async-cpu-to",
            "--async-cpu-to-workers",
            "6",
            "--async-cpu-to-prior-ratio",
            "0.04",
        ]
    )
    assert args_on.async_cpu_to is True
    assert args_on.async_cpu_to_workers == 6
    assert math.isclose(args_on.async_cpu_to_prior_ratio, 0.04)


# ---------------------------------------------------------------------------
# 2. Static Robot- & Task-Agnosticism Verification
# ---------------------------------------------------------------------------


def test_core_plugin_modules_contain_zero_robot_or_task_assumptions() -> None:
    plugin_dir = (
        Path(__file__).resolve().parents[1] / "src" / "flashmimic" / "plugins" / "async_cpu_to"
    )
    core_files = ("__init__.py", "config.py", "adapter.py", "solver.py", "pool.py", "prior_ring.py")
    forbidden_tokens = ("g1_tracking_adapter", "pelvis", "ankle", "humanoid", "unitree", "supermimic")
    for fname in core_files:
        src = (plugin_dir / fname).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = getattr(node, "module", "") or ""
                names = [alias.name for alias in node.names]
                for item in (mod, *names):
                    low = item.lower()
                    for tok in forbidden_tokens:
                        assert tok not in low, f"Core module {fname} imports robot-specific {item!r}"
        lowered = src.lower()
        for tok in forbidden_tokens:
            assert tok not in lowered, f"Core module {fname} mentions robot/task token {tok!r}"


# ---------------------------------------------------------------------------
# 3. Robot-Agnostic DIAL-MPC Solver & AsyncCpuToPool Proof (Non-G1 Robot)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("knot_interp", ["cubic", "linear", "direct"])
def test_dial_mppi_rescues_non_g1_cart_double_pendulum(knot_interp: str) -> None:
    adapter = SyntheticCartDoublePendulumAdapter()
    assert isinstance(adapter, CpuRolloutAdapter)

    # Unstable tilted initial state where zero policy tips over rapidly (~14 steps).
    snap = TaskStateSnapshot(
        task_id=f"tilted_{knot_interp}",
        state_payload={
            "qpos": np.array([0.0, 0.24, 0.14], dtype=np.float64),
            "qvel": np.array([0.0, 0.85, 0.45], dtype=np.float64),
        },
    )
    solver = DialMppiSolver(
        DialMppiConfig(
            horizon_steps=35,
            num_samples=40,
            num_diffuse_steps=4,
            num_knots=6,
            knot_interp=knot_interp,
            noise_scale=0.65,
            temperature=0.25,
            early_termination_penalty=2.0,
            min_survival_gain=1,
            min_return_gain=0.05,
            seed=123,
        )
    )
    res = solver.solve(adapter, snap, policy_fn=_make_weak_linear_policy())
    assert res.baseline_terminated is True
    assert res.baseline_survival < 30
    assert res.accepted is True, f"Expected rescue for {knot_interp}, got {res}"
    assert res.to_survival > res.baseline_survival
    assert res.to_return > res.baseline_return
    assert res.action_seq.shape == (35, 2)
    assert np.all(res.action_seq >= -1.0 - 1e-6) and np.all(res.action_seq <= 1.0 + 1e-6)


def test_dial_mppi_monotonic_gate_and_knot_basis_contracts() -> None:
    for mode in ("cubic", "linear", "direct"):
        basis = build_knot_basis(24, 6, mode)
        assert basis.shape[0] == 24
        np.testing.assert_allclose(basis.sum(axis=1), np.ones(24), atol=1e-5)
    sched = compute_dial_noise_schedule(
        num_diffuse_steps=4,
        num_knots=6,
        noise_scale=0.4,
        traj_beta=1.0,
        horizon_beta=2.0,
    )
    assert sched.shape == (4, 6)
    # Annealing decreases noise across diffusion steps and increases along horizon.
    assert float(sched[-1].mean()) < float(sched[0].mean())
    assert float(sched[0, -1]) > float(sched[0, 0])

    # Monotonic gate must reject if threshold is impossible to exceed.
    adapter = SyntheticCartDoublePendulumAdapter()
    snap = TaskStateSnapshot(
        task_id="stable_impossible_gate",
        state_payload={
            "qpos": np.array([0.0, 0.0, 0.0], dtype=np.float64),
            "qvel": np.array([0.0, 0.0, 0.0], dtype=np.float64),
        },
    )
    strict_solver = DialMppiSolver(
        DialMppiConfig(
            horizon_steps=10,
            num_samples=8,
            num_diffuse_steps=2,
            num_knots=4,
            min_survival_gain=1,
            min_return_gain=1e6,
            seed=7,
        )
    )
    res = strict_solver.solve(adapter, snap, policy_fn=_make_weak_linear_policy())
    assert res.baseline_survival == 10
    assert res.accepted is False


def test_async_cpu_to_pool_non_blocking_end_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    tests_dir = str(Path(__file__).resolve().parent)
    prev_pp = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv("PYTHONPATH", f"{tests_dir}:{prev_pp}" if prev_pp else tests_dir)

    selected = select_worker_cpu_ids(2, reserve_main_cpus=1)
    assert len(selected) == 2

    pool = AsyncCpuToPool(
        adapter_factory=_make_synthetic_adapter,
        policy_factory=_make_weak_linear_policy,
        solver_cfg=DialMppiConfig(
            horizon_steps=32,
            num_samples=48,
            num_diffuse_steps=4,
            num_knots=6,
            noise_scale=0.65,
            early_termination_penalty=2.0,
            seed=19,
        ),
        num_workers=2,
        reserve_main_cpus=1,
        task_queue_capacity=16,
        result_queue_capacity=16,
        start_immediately=True,
    )
    try:
        snaps = [
            TaskStateSnapshot(
                task_id=f"tilt_{i}",
                state_payload={
                    "qpos": np.array([0.0, 0.22 + 0.01 * i, 0.12], dtype=np.float64),
                    "qvel": np.array([0.0, 0.80, 0.40], dtype=np.float64),
                },
            )
            for i in range(4)
        ]
        submitted = pool.try_submit_hard_tasks(snaps)
        assert submitted == 4

        wins = []
        deadline = time.monotonic() + 20.0
        while len(wins) < 2 and time.monotonic() < deadline:
            wins.extend(pool.poll_winning_sequences(max_items=8))
            if len(wins) < 2:
                time.sleep(0.05)

        assert len(wins) >= 2, f"Expected async CPU TO rescues, telemetry={pool.telemetry()}"
        for w in wins:
            assert (w.to_survival > w.baseline_survival) or (
                w.to_survival >= w.baseline_survival and w.to_return > w.baseline_return
            )
            assert w.action_seq.shape == (32, 2)
        assert any(w.to_survival > w.baseline_survival for w in wins)
        telem = pool.telemetry()
        assert telem["solves_attempted"] >= 2
        assert telem["solves_rescued"] >= 2
        assert telem["cpu_physics_steps_per_sec"] > 0.0
    finally:
        pool.close()
        assert pool.telemetry()["workers_alive"] == 0


# ---------------------------------------------------------------------------
# 4. G1 Adapter Math, Action Decoder & MuJoCo cvel Parity Tests
# ---------------------------------------------------------------------------


def test_g1_adapter_decoder_and_obs_math_match_deploy_contract() -> None:
    cfg = load_config("flashmimic_w120.yaml")
    dec_params = G1ActionDecoderParams.from_config(cfg)
    assert dec_params.normalized_action_mode == "reference_residual"
    assert math.isclose(dec_params.normalized_action_gain, 2.25)
    assert dec_params.normalized_action_gain_max is not None and math.isclose(
        dec_params.normalized_action_gain_max, 4.5
    )
    assert math.isclose(dec_params.reference_velocity_feedforward, 0.0637)

    contract_dec = FlashMimicActionDecoder(
        ActionDecoderConfig(
            normalized_action_mode="reference_residual",
            normalized_action_gain=2.25,
            normalized_action_gain_max=4.5,
            reference_velocity_feedforward=0.0637,
            action_clip_value=20.0,
        )
    )
    default_sdk = SONIC_DEFAULT_JOINT_POS_SDK.copy()
    default_pol = default_sdk[POLICY_TO_JOINT_ARR].copy()
    rng = np.random.default_rng(2026)
    for _ in range(16):
        a = rng.uniform(-1.0, 1.0, size=29).astype(np.float32)
        q_ref = rng.uniform(-0.8, 0.8, size=29).astype(np.float32)
        dq_next = rng.uniform(-2.0, 2.0, size=29).astype(np.float32)
        q_tgt_sdk, phys, _res = decode_g1_normalized_action(
            a,
            params=dec_params,
            default_joint_pos_sdk=default_sdk,
            default_joint_pos_policy=default_pol,
            q_ref_policy=q_ref,
            dq_ref_next_policy=dq_next,
        )
        ref_out = contract_dec.decode(
            a, ref_joint_pos_policy=q_ref, ref_joint_vel_next_policy=dq_next
        )
        np.testing.assert_allclose(phys, ref_out.physical_action_policy, atol=1e-5)
        np.testing.assert_allclose(q_tgt_sdk, ref_out.joint_pos_target_sdk, atol=1e-5)

    # Verify rot6 & gravity math parity against FlashMimicObsBuilder
    q_rob = np.array([0.92, 0.11, -0.18, 0.33], dtype=np.float32)
    q_rob /= np.linalg.norm(q_rob)
    q_ref = np.array([0.88, -0.09, 0.15, -0.44], dtype=np.float32)
    q_ref /= np.linalg.norm(q_ref)
    builder = FlashMimicObsBuilder(enable_yaw_alignment=False)
    obs_ref = builder.reset(
        pelvis_quat_wxyz=q_rob,
        pelvis_ang_vel_b=np.array([0.1, -0.2, 0.3], dtype=np.float32),
        joint_pos_sdk=SONIC_DEFAULT_JOINT_POS_SDK.copy(),
        joint_vel_sdk=np.zeros(29, dtype=np.float32),
        ref_root_quat_wxyz=q_ref,
        ref_joint_pos_policy=SONIC_DEFAULT_JOINT_POS_SDK[POLICY_TO_JOINT_ARR],
        goal_vec=np.zeros(730, dtype=np.float32),
    )
    assert obs_ref.shape == (ACTOR_OBS_DIM,)
    grav_ours = _quat_apply_inverse(q_rob, np.array([0.0, 0.0, -1.0], dtype=np.float32))
    np.testing.assert_allclose(grav_ours, obs_ref[900:903], atol=1e-5)

    # Verify goal vector builder shape & finiteness
    t_len = 20
    future_pos = rng.standard_normal((t_len, 3)).astype(np.float32)
    future_quat = rng.standard_normal((t_len, 4)).astype(np.float32)
    future_quat /= np.linalg.norm(future_quat, axis=-1, keepdims=True)
    future_lin = rng.standard_normal((t_len, 3)).astype(np.float32)
    future_ang = rng.standard_normal((t_len, 3)).astype(np.float32)
    future_q = rng.standard_normal((t_len, 29)).astype(np.float32)
    future_dq = rng.standard_normal((t_len, 29)).astype(np.float32)
    goal = compute_supermimic_goal_at_frame(
        2,
        t_len - 1,
        future_pos,
        future_quat,
        future_lin,
        future_ang,
        future_q,
        future_dq,
    )
    assert goal.shape == (730,)
    assert np.all(np.isfinite(goal))
    assert _quat_to_rot6(_yaw_only_quat(q_rob)).shape == (6,)


def test_mujoco_cvel_vectorized_world_velocity_matches_mj_objectVelocity() -> None:
    model = mujoco.MjModel.from_xml_string(_SYNTHETIC_CART_DOUBLE_PENDULUM_XML)
    data = mujoco.MjData(model)
    data.qpos[:] = [0.35, -0.42, 0.61]
    data.qvel[:] = [1.25, -2.1, 3.4]
    mujoco.mj_forward(model, data)

    body_ids = np.array([1, 2, 3], dtype=np.int32)
    root_ids = np.asarray(model.body_rootid[body_ids], dtype=np.int32)
    pos_w = np.asarray(data.xpos[body_ids], dtype=np.float32)
    cvel = np.asarray(data.cvel[body_ids], dtype=np.float32)
    ang_vec = cvel[:, 0:3]
    lin_vec = cvel[:, 3:6] + np.cross(
        ang_vec, pos_w - np.asarray(data.subtree_com[root_ids], dtype=np.float32)
    )
    out6 = np.zeros(6, dtype=np.float64)
    for idx, bid in enumerate(body_ids):
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, int(bid), out6, 0)
        np.testing.assert_allclose(ang_vec[idx], out6[:3], atol=1e-5)
        np.testing.assert_allclose(lin_vec[idx], out6[3:], atol=1e-5)


def test_g1_tracking_adapter_live_mujoco_1749d_obs_parity(tmp_path: Path) -> None:
    """When G1 STL meshes are available, verify live CPU MuJoCo 4.1.0 1749D obs parity (<1e-5)."""
    import json

    from flashmimic.plugins.async_cpu_to.g1_tracking_adapter import G1TrackingCpuAdapter
    from flashmimic.tasks.constants import SONIC_JOINT_ORDER, TRACKED_BODY_ORDER

    mesh_dir = os.environ.get("FLASHMIMIC_G1_MESH_DIR")
    if not mesh_dir or not (Path(mesh_dir) / "pelvis.STL").is_file():
        pytest.skip("FLASHMIMIC_G1_MESH_DIR with binary G1 meshes not configured")

    t_len = 25
    q_stand = np.tile(SONIC_DEFAULT_JOINT_POS_SDK, (t_len, 1)).astype(np.float32)
    dq_zero = np.zeros((t_len, 29), dtype=np.float32)
    bp = np.zeros((t_len, 14, 3), dtype=np.float32)
    bp[:, 0, 2] = 0.793
    bq = np.zeros((t_len, 14, 4), dtype=np.float32)
    bq[:, :, 0] = 1.0
    bv = np.zeros((t_len, 14, 3), dtype=np.float32)
    bw = np.zeros((t_len, 14, 3), dtype=np.float32)

    clip_path = tmp_path / "stand.npz"
    np.savez(
        clip_path,
        joint_pos=q_stand,
        joint_vel=dq_zero,
        body_pos_w=bp,
        body_quat_w=bq,
        body_lin_vel_w=bv,
        body_ang_vel_w=bw,
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "joint_order": list(SONIC_JOINT_ORDER),
                "body_order": list(TRACKED_BODY_ORDER),
                "clips": [{"id": "stand_0", "path": "stand.npz", "num_frames": t_len, "fps": 50}],
            }
        ),
        encoding="utf-8",
    )

    adapter = G1TrackingCpuAdapter(manifest_path=manifest, mesh_dir=mesh_dir)
    snap = adapter.make_clip_snapshot(0, 0)
    assert snap.obs is not None and snap.obs.shape == (ACTOR_OBS_DIM,)
    assert np.all(np.isfinite(snap.obs))

    # Cross-check exact 1749D observation against FlashMimicObsBuilder on identical state
    qpos = snap.state_payload["qpos"]
    qvel = snap.state_payload["qvel"]
    clip = adapter.library.get_clip(0)
    goal0 = compute_supermimic_goal_at_frame(
        0,
        t_len - 1,
        clip.body_pos_w[:, 0],
        clip.body_quat_w[:, 0],
        clip.body_lin_vel_w[:, 0],
        clip.body_ang_vel_w[:, 0],
        clip.joint_pos_policy,
        clip.joint_vel_policy,
    )
    builder = FlashMimicObsBuilder(enable_yaw_alignment=False)
    ref_obs0 = builder.reset(
        pelvis_quat_wxyz=qpos[3:7],
        pelvis_ang_vel_b=qvel[3:6],
        joint_pos_sdk=qpos[7:36],
        joint_vel_sdk=qvel[6:35],
        ref_root_quat_wxyz=clip.body_quat_w[0, 0],
        ref_joint_pos_policy=clip.joint_pos_policy[0],
        goal_vec=goal0,
    )
    np.testing.assert_allclose(snap.obs, ref_obs0, atol=1e-5)

    # Verify batch rollout executes cleanly with finite returns
    batch_res = adapter.rollout_batch(snap, np.zeros((2, 8, 29), dtype=np.float32))
    assert batch_res.returns.shape == (2,)
    assert np.all(np.isfinite(batch_res.returns))
    assert batch_res.physics_steps > 0


# ---------------------------------------------------------------------------
# 5. PriorRing n-step Isolation, RLPD Mixed Sampling & Zero-Recapture Tests
# ---------------------------------------------------------------------------


def test_prior_ring_nstep_segment_isolation_and_rlpd_mix() -> None:
    obs_dim, act_dim, crit_dim, vec_dim = 8, 4, 10, 4
    ring = PriorRing(
        capacity=32,
        obs_dim=obs_dim,
        action_dim=act_dim,
        critic_dim=crit_dim,
        n_step=3,
        vec_reward_dim=vec_dim,
        storage_dtype="float16",
        device="cpu",
        seed=99,
    )

    # Commit two distinct contiguous trajectories of length 5 with distinct obs signatures.
    for traj_id in (1, 2):
        base = float(traj_id * 10)
        t_len = 5
        obs = torch.full((t_len, obs_dim), base) + torch.arange(t_len).unsqueeze(1) * 0.25
        nobs = obs + 0.25
        act = torch.full((t_len, act_dim), 0.1 * traj_id)
        rew = torch.arange(1, t_len + 1, dtype=torch.float32) * traj_id
        dones = torch.zeros(t_len)
        trunc = torch.zeros(t_len)
        crit = torch.full((t_len, crit_dim), -base)
        ncrit = crit - 0.5
        vec_r = rew.unsqueeze(1).repeat(1, vec_dim) * 0.25
        ring.add_trajectory(
            obs, act, rew, nobs, dones, trunc, critic=crit, next_critic=ncrit, vec_rewards=vec_r
        )

    assert ring.size == 10
    assert ring.trajectories_committed == 2

    # Index 4 is the FINAL step of trajectory 1 (traj_end=True): must NOT bleed into index 5 (traj 2)!
    b_end = ring.sample_batch(1, indices=torch.tensor([4], dtype=torch.int64))
    assert b_end["nstep_active"][0].tolist() == [1.0, 0.0, 0.0]
    assert math.isclose(float(b_end["nstep_rewards"][0, 0]), 5.0, abs_tol=1e-5)
    assert math.isclose(float(b_end["nstep_rewards"][0, 1]), 0.0, abs_tol=1e-5)

    # Index 3 is second-to-last step of trajectory 1: active for k=0,1 only, stops before traj 2!
    b_penult = ring.sample_batch(1, indices=torch.tensor([3], dtype=torch.int64))
    assert b_penult["nstep_active"][0].tolist() == [1.0, 1.0, 0.0]
    assert math.isclose(float(b_penult["nstep_rewards"][0, 0]), 4.0, abs_tol=1e-5)
    assert math.isclose(float(b_penult["nstep_rewards"][0, 1]), 5.0, abs_tol=1e-5)
    assert math.isclose(float(b_penult["nstep_rewards"][0, 2]), 0.0, abs_tol=1e-5)

    # Index 0 of trajectory 1 has full 3-step window.
    b_full = ring.sample_batch(1, indices=torch.tensor([0], dtype=torch.int64))
    assert b_full["nstep_active"][0].tolist() == [1.0, 1.0, 1.0]
    assert b_full["nstep_rewards"][0].tolist() == [1.0, 2.0, 3.0]

    # Test RLPD in-place mixing & fallback when below min_prior_size
    batch_size = 20
    updates = 2
    total = batch_size * updates
    target = {
        "obs": torch.zeros((total, obs_dim)),
        "next_obs": torch.zeros((total, obs_dim)),
        "critic": torch.zeros((total, crit_dim)),
        "next_critic": torch.zeros((total, crit_dim)),
        "actions": torch.zeros((total, act_dim)),
        "rewards": torch.zeros((total,)),
        "dones": torch.zeros((total,)),
        "truncated": torch.zeros((total,)),
        "nstep_rewards": torch.zeros((total, 3)),
        "nstep_active": torch.zeros((total, 3)),
        "nstep_dones": torch.zeros((total,)),
        "nstep_truncated": torch.zeros((total,)),
        "nstep_next_obs": torch.zeros((total, obs_dim)),
        "nstep_next_critic": torch.zeros((total, crit_dim)),
        "nstep_mid_obs": torch.zeros((total, 2 * obs_dim)),
        "nstep_vec_rewards": torch.zeros((total, 3, vec_dim)),
        "c51_per_is_weights": torch.full((total,), 0.42),
    }
    ptrs_before = {k: v.data_ptr() for k, v in target.items()}

    # Fallback when size (10) < min_prior_size (16) -> 0 mixed, target untouched
    mixed_fallback = ring.mix_into_batch(
        target, batch_size=batch_size, updates_per_step=updates, prior_ratio=0.1, min_prior_size=16
    )
    assert mixed_fallback == 0
    assert float(target["obs"].abs().max()) == 0.0

    # Active 10% mix -> last 2 rows of each 20-row update slice overwritten in place
    mixed = ring.mix_into_batch(
        target, batch_size=batch_size, updates_per_step=updates, prior_ratio=0.1, min_prior_size=8
    )
    assert mixed == 2
    assert {k: v.data_ptr() for k, v in target.items()} == ptrs_before
    # First 18 rows of each update slice untouched (zeros), last 2 rows populated from PriorRing!
    assert float(target["obs"][:18].abs().max()) == 0.0
    assert float(target["obs"][18:20].abs().min()) >= 10.0
    assert float(target["obs"][20:38].abs().max()) == 0.0
    assert float(target["obs"][38:40].abs().min()) >= 10.0
    np.testing.assert_allclose(target["c51_per_is_weights"][18:20].numpy(), 1.0)
    np.testing.assert_allclose(target["c51_per_is_weights"][:18].numpy(), 0.42)


def test_prior_ring_compatible_with_flashmimic_replay_mirror_transform() -> None:
    cfg = load_config("flashmimic_w120.yaml")
    mirror = build_replay_batch_transform(cfg["algo"]["algo_params"]["replay_batch_transform"])
    assert mirror is not None
    obs_dim, act_dim, crit_dim = 1749, 29, 2043
    ring = PriorRing(
        capacity=64,
        obs_dim=obs_dim,
        action_dim=act_dim,
        critic_dim=crit_dim,
        n_step=3,
        vec_reward_dim=4,
        storage_dtype="float16",
        device="cpu",
        seed=11,
    )
    t_len = 16
    ring.add_trajectory(
        torch.randn(t_len, obs_dim),
        torch.randn(t_len, act_dim).clamp(-1, 1),
        torch.ones(t_len),
        torch.randn(t_len, obs_dim),
        torch.zeros(t_len),
        torch.zeros(t_len),
        critic=torch.randn(t_len, crit_dim),
        next_critic=torch.randn(t_len, crit_dim),
        vec_rewards=torch.ones(t_len, 4),
    )
    b = 20
    target = ring.sample_batch(b)
    target["c51_per_is_weights"] = torch.ones(b)
    mixed = ring.mix_into_batch(
        target,
        batch_size=b,
        updates_per_step=1,
        prior_ratio=0.1,
        min_prior_size=8,
        replay_batch_transform=mirror,
    )
    assert mixed == 2
    assert torch.isfinite(target["obs"]).all()
    assert torch.isfinite(target["critic"]).all()


@pytest.mark.cuda
def test_prior_ring_cuda_graph_zero_recaptures() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda")
    obs_dim, act_dim, crit_dim, vec_dim = 32, 8, 40, 4
    batch_size = 64
    ring = PriorRing(
        capacity=128,
        obs_dim=obs_dim,
        action_dim=act_dim,
        critic_dim=crit_dim,
        n_step=3,
        vec_reward_dim=vec_dim,
        storage_dtype="float16",
        device=device,
        seed=5,
    )
    static_batch = {
        "obs": torch.zeros((batch_size, obs_dim), device=device),
        "next_obs": torch.zeros((batch_size, obs_dim), device=device),
        "critic": torch.zeros((batch_size, crit_dim), device=device),
        "next_critic": torch.zeros((batch_size, crit_dim), device=device),
        "actions": torch.zeros((batch_size, act_dim), device=device),
        "rewards": torch.zeros((batch_size,), device=device),
        "dones": torch.zeros((batch_size,), device=device),
        "truncated": torch.zeros((batch_size,), device=device),
        "nstep_rewards": torch.zeros((batch_size, 3), device=device),
        "nstep_active": torch.ones((batch_size, 3), device=device),
        "nstep_dones": torch.zeros((batch_size,), device=device),
        "nstep_truncated": torch.zeros((batch_size,), device=device),
        "nstep_next_obs": torch.zeros((batch_size, obs_dim), device=device),
        "nstep_next_critic": torch.zeros((batch_size, crit_dim), device=device),
        "nstep_mid_obs": torch.zeros((batch_size, 2 * obs_dim), device=device),
        "nstep_vec_rewards": torch.zeros((batch_size, 3, vec_dim), device=device),
        "c51_per_is_weights": torch.ones((batch_size,), device=device),
    }
    ptrs = {k: v.data_ptr() for k, v in static_batch.items()}
    static_out = torch.zeros((batch_size,), device=device)

    # Capture a single static CUDA graph consuming static_batch
    g = torch.cuda.CUDAGraph()
    torch.cuda.synchronize(device)
    with torch.cuda.graph(g):
        static_out.copy_(
            static_batch["obs"].mean(dim=-1)
            + static_batch["nstep_rewards"].sum(dim=-1)
            + static_batch["nstep_vec_rewards"].sum(dim=(1, 2))
        )

    recaptures = 0

    def _replay_and_check_ptrs() -> None:
        nonlocal recaptures
        if {k: v.data_ptr() for k, v in static_batch.items()} != ptrs:
            recaptures += 1
        g.replay()

    # Phase A: empty ring -> fallback
    static_batch["obs"].zero_()
    static_batch["nstep_rewards"].zero_()
    static_batch["nstep_vec_rewards"].zero_()
    assert (
        ring.mix_into_batch(
            static_batch, batch_size=batch_size, updates_per_step=1, prior_ratio=0.05, min_prior_size=32
        )
        == 0
    )
    _replay_and_check_ptrs()
    assert float(static_out.abs().max().item()) == 0.0

    # Phase B: fill past min_prior_size and wrap around capacity (>128 transitions)
    for seg in range(10):
        t_len = 20
        ring.add_trajectory(
            torch.full((t_len, obs_dim), 2.0, device=device),
            torch.zeros((t_len, act_dim), device=device),
            torch.full((t_len,), 1.5, device=device),
            torch.full((t_len, obs_dim), 2.0, device=device),
            torch.zeros((t_len,), device=device),
            torch.zeros((t_len,), device=device),
            critic=torch.ones((t_len, crit_dim), device=device),
            next_critic=torch.ones((t_len, crit_dim), device=device),
            vec_rewards=torch.full((t_len, vec_dim), 0.5, device=device),
        )
    assert ring.ptr == 200 and ring.size == 128

    static_batch["obs"].zero_()
    static_batch["nstep_rewards"].zero_()
    static_batch["nstep_vec_rewards"].zero_()
    mixed = ring.mix_into_batch(
        static_batch, batch_size=batch_size, updates_per_step=1, prior_ratio=0.05, min_prior_size=32
    )
    assert mixed == 3
    _replay_and_check_ptrs()
    torch.cuda.synchronize(device)
    assert recaptures == 0
    assert float(static_out[:-3].abs().max().item()) == 0.0
    assert float(static_out[-3:].min().item()) > 3.0


def test_async_cpu_to_w30_ablation_preset_and_wall_clock_ckpt_config() -> None:
    from flashmimic.algorithms.single_process_1g import parse_single_process_1g_config

    base_cfg = load_config("base.yaml")
    assert parse_async_cpu_to_config(base_cfg).enabled is False
    assert parse_single_process_1g_config(base_cfg).wall_clock_checkpoint_secs == ()

    w30_to = load_config("configs/ablations/async_cpu_to_w30.yaml")
    assert w30_to["algo"]["max_iterations"] == 50000
    parsed = parse_async_cpu_to_config(w30_to)
    assert parsed.enabled is True
    assert parsed.num_workers == 14
    assert parsed.reserve_main_cpus == 6
    assert parsed.monitored_envs == 128
    assert parsed.replay_env_slots == 8
    assert parsed.weight_sync_interval == 2000
    assert parsed.warmup_steps == 5000
    assert parsed.prior_capacity == 4096
    assert parsed.max_transition_age_steps == 5000
    assert math.isclose(parsed.gpu_min_return_gain, 0.25)
    assert parsed.solver.horizon_steps == 20
    assert parsed.solver.num_knots == 5
    assert parsed.solver.min_survival_gain == 8
    assert math.isclose(parsed.solver.min_return_gain, 0.5)
    assert math.isclose(parsed.max_prior_ratio, 0.02)
    assert math.isclose(parsed.prior_ratio_for_iteration(0), 0.0)
    assert math.isclose(parsed.prior_ratio_for_iteration(4999), 0.0)
    assert math.isclose(parsed.prior_ratio_for_iteration(5000), 0.02, abs_tol=1e-6)
    assert math.isclose(parsed.prior_ratio_for_iteration(25000), 0.01, abs_tol=1e-6)
    assert math.isclose(parsed.prior_ratio_for_iteration(45000), 0.0, abs_tol=1e-6)
    assert math.isclose(parsed.prior_ratio_for_iteration(50000), 0.0, abs_tol=1e-6)
    assert parsed.is_mixing_finished(44999) is False
    assert parsed.is_mixing_finished(45000) is True

    sp_cfg = parse_single_process_1g_config(
        {"training": {"single_process_1g": {"enabled": True, "wall_clock_checkpoint_secs": [1400.0, 1200.5]}}}
    )
    assert sp_cfg.wall_clock_checkpoint_secs == (1200.5, 1400.0)

    parser = build_train_parser()
    args = parser.parse_args(["--output-dir", "/tmp/fm_out", "--wall-clock-checkpoint-secs", "1200,1400.5"])
    assert args.wall_clock_checkpoint_secs == "1200,1400.5"


def test_g1_adapter_self_contained_ref_packets_exact_parity(tmp_path: Path) -> None:
    """Verify zero-corpus-RAM G1TrackingCpuAdapter(manifest_path=None) matches LazyCpuMotionLibrary bit-for-bit."""
    mesh_dir_env = os.environ.get("FLASHMIMIC_G1_MESH_DIR")
    if not mesh_dir_env or not Path(mesh_dir_env).is_dir():
        pytest.skip("FLASHMIMIC_G1_MESH_DIR not set for live G1 MJCF ref-packet parity test")

    import json

    from flashmimic.plugins.async_cpu_to.g1_tracking_adapter import (
        G1TrackingCpuAdapter,
        REF_PACKET_WIDTH,
        SUPERMIMIC_GOAL_FRAMES,
        clip_from_ref_packets,
    )
    from flashmimic.tasks.constants import SONIC_JOINT_ORDER, TRACKED_BODY_ORDER

    t_frames = 45
    rng = np.random.default_rng(77)
    q = (rng.standard_normal((t_frames, 29)) * 0.05).astype(np.float32)
    dq = (rng.standard_normal((t_frames, 29)) * 0.1).astype(np.float32)
    bp = np.zeros((t_frames, 14, 3), dtype=np.float32)
    bp[:, :, 2] = 0.78
    bq = np.zeros((t_frames, 14, 4), dtype=np.float32)
    bq[:, :, 0] = 1.0
    bv = np.zeros((t_frames, 14, 3), dtype=np.float32)
    bw = np.zeros((t_frames, 14, 3), dtype=np.float32)

    clips_dir = tmp_path / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        clips_dir / "000000.npz",
        joint_pos=q,
        joint_vel=dq,
        body_pos_w=bp,
        body_quat_w=bq,
        body_lin_vel_w=bv,
        body_ang_vel_w=bw,
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema": "unilab.sonic.motion",
                "version": 1,
                "joint_order": list(SONIC_JOINT_ORDER),
                "body_order": list(TRACKED_BODY_ORDER),
                "clips": [{"id": "synth_0", "path": "clips/000000.npz", "num_frames": t_frames, "fps": 50}],
            }
        ),
        encoding="utf-8",
    )

    full_table = np.concatenate(
        [q, dq, bp.reshape(t_frames, -1), bq.reshape(t_frames, -1), bv.reshape(t_frames, -1), bw.reshape(t_frames, -1)],
        axis=1,
    )
    assert full_table.shape == (t_frames, REF_PACKET_WIDTH)

    adapter_lib = G1TrackingCpuAdapter(manifest_path=manifest_path, mesh_dir=mesh_dir_env)
    adapter_win = G1TrackingCpuAdapter(manifest_path=None, mesh_dir=mesh_dir_env)
    assert adapter_win.library is None

    horizon = 12
    win_len = horizon + SUPERMIMIC_GOAL_FRAMES + 2
    action_seqs = rng.uniform(-0.2, 0.2, size=(3, horizon, 29)).astype(np.float32)

    def _zero_policy(_obs: np.ndarray) -> np.ndarray:
        return np.zeros((29,), dtype=np.float32)

    # Test BOTH mid-clip (start=5, remaining=40 > win_len) AND near clip-end (start=38, remaining=7 < horizon)
    for start_f in (5, 38):
        snap_lib = adapter_lib.make_clip_snapshot(0, start_f)
        end_f = t_frames - 1
        win_idx = np.minimum(start_f + np.arange(win_len, dtype=np.int64), end_f)
        valid_len = min(win_len, max(1, end_f - start_f + 1))
        payload_win = dict(snap_lib.state_payload)
        payload_win.pop("clip_idx", None)
        payload_win.pop("local_frame", None)
        payload_win["ref_packets"] = full_table[win_idx].copy()
        payload_win["ref_valid_frames"] = valid_len
        snap_win = TaskStateSnapshot(
            task_id=snap_lib.task_id,
            state_payload=payload_win,
            obs=snap_lib.obs.copy() if snap_lib.obs is not None else None,
        )

        # Verify unpacked ClipMotionData matches slice
        unpacked = clip_from_ref_packets(payload_win["ref_packets"], valid_frames=valid_len)
        assert unpacked.num_frames == valid_len

        pr_lib = adapter_lib.rollout_policy(snap_lib, _zero_policy, horizon=horizon)
        pr_win = adapter_win.rollout_policy(snap_win, _zero_policy, horizon=horizon)
        assert pr_lib.survival_steps == pr_win.survival_steps
        assert pr_lib.terminated == pr_win.terminated
        assert pr_lib.completed == pr_win.completed
        assert abs(pr_lib.total_return - pr_win.total_return) < 1e-6

        br_lib = adapter_lib.rollout_batch(snap_lib, action_seqs)
        br_win = adapter_win.rollout_batch(snap_win, action_seqs)
        assert np.array_equal(br_lib.survival_steps, br_win.survival_steps)
        assert np.array_equal(br_lib.done_flags, br_win.done_flags)
        assert np.allclose(br_lib.returns, br_win.returns, atol=1e-6)


@pytest.mark.cuda
def test_prior_ring_cuda_graph_zero_recaptures_during_ratio_annealing() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda")
    b, u, obs_dim, act_dim = 100, 2, 16, 4
    ring = PriorRing(
        capacity=128,
        obs_dim=obs_dim,
        action_dim=act_dim,
        critic_dim=0,
        n_step=3,
        vec_reward_dim=0,
        storage_dtype="float16",
        device=device,
        seed=13,
    )
    for seg_i in range(4):
        ring.add_trajectory(
            torch.full((20, obs_dim), 7.0, device=device),
            torch.zeros((20, act_dim), device=device),
            torch.ones((20,), device=device),
            torch.full((20, obs_dim), 7.0, device=device),
            torch.zeros((20,), device=device),
            torch.zeros((20,), device=device),
            commit_iter=1000 + seg_i * 1000,
        )
    target = {
        "obs": torch.zeros((u * b, obs_dim), device=device),
        "next_obs": torch.zeros((u * b, obs_dim), device=device),
        "critic": torch.zeros((u * b, obs_dim), device=device),
        "next_critic": torch.zeros((u * b, obs_dim), device=device),
        "actions": torch.zeros((u * b, act_dim), device=device),
        "rewards": torch.zeros((u * b,), device=device),
        "dones": torch.zeros((u * b,), device=device),
        "truncated": torch.zeros((u * b,), device=device),
        "nstep_rewards": torch.zeros((u * b, 3), device=device),
        "nstep_active": torch.ones((u * b, 3), device=device),
        "nstep_dones": torch.zeros((u * b,), device=device),
        "nstep_truncated": torch.zeros((u * b,), device=device),
        "nstep_next_obs": torch.zeros((u * b, obs_dim), device=device),
        "nstep_mid_obs": torch.zeros((u * b, 2 * obs_dim), device=device),
        "c51_per_is_weights": torch.full((u * b,), 2.5, device=device),
    }

    # Anneal continuously from 0.10 down to 0.0 (including age eviction mid-schedule) with 0 recaptures!
    schedule = [
        (0.10, 4000),
        (0.10, 4100),
        (0.08, 4500),  # evicts commit_iter=1000 (age 3500 > 3000) -> 60 fresh left
        (0.06, 5200),  # evicts commit_iter=2000 (age 3200 > 3000) -> 40 fresh left
        (0.04, 5500),  # 40 fresh left (3000, 4000) >= min_prior_size=32
        (0.02, 5800),  # 40 fresh left
        (0.01, 5950),  # 40 fresh left
        (0.00, 6000),  # permanently annealed to 0 -> 100% main-ring polish
        (0.00, 7500),
    ]
    for ratio, cur_it in schedule:
        target["obs"].zero_()
        target["c51_per_is_weights"].fill_(2.5)
        active = ring.mix_into_batch(
            target,
            batch_size=b,
            updates_per_step=u,
            prior_ratio=ratio,
            max_prior_ratio=0.10,
            min_prior_size=32,
            current_iter=cur_it,
            max_transition_age_steps=3000,
        )
        expected = int(round(b * ratio))
        assert active == expected
        obs_u = target["obs"].unflatten(0, (u, b))
        is_u = target["c51_per_is_weights"].unflatten(0, (u, b))
        assert float(obs_u[:, : b - expected].abs().max().item()) == 0.0
        assert float((is_u[:, : b - expected] - 2.5).abs().max().item()) == 0.0
        if expected > 0:
            assert float((obs_u[:, b - expected :] - 7.0).abs().max().item()) < 1e-3
            assert float((is_u[:, b - expected :] - 1.0).abs().max().item()) == 0.0

    m = ring.manifest()
    assert m["mix_graph_captures"] == 1
    assert m["mix_graph_recaptures"] == 0
    assert m["mix_graph_replays"] == 6
    assert m["trajectories_evicted_age"] >= 2
    assert m["transitions_evicted_age"] >= 40


def test_update_c51_per_priorities_protected_preserves_decay_and_unmixed_priorities() -> None:
    """Regression test: PriorRing-protected tail rows must NOT latch C51-PER _max_priority."""
    from flashmimic.algorithms.c51_per import C51PERConfig, C51PrioritizedSampler
    from flashmimic.plugins.async_cpu_to.gpu_bridge import AsyncCpuToGpuBridge

    b, u, p = 20, 2, 4
    c51 = C51PrioritizedSampler(
        capacity=128,
        batch_size=b,
        updates_per_step=u,
        cfg=C51PERConfig(
            enabled=True,
            k_cand=2,
            init_priority=50.0,
            max_priority_decay=0.95,
            max_priority_clip=1000.0,
        ),
        device="cpu",
        seed=0,
        use_cudagraph=False,
    )
    # Create minimal stub bridge instance holding only the PER-protection state
    bridge = object.__new__(AsyncCpuToGpuBridge)
    bridge.batch_size = b
    bridge.updates_per_step = u
    bridge._last_prior_per_update = p
    bridge._per_protect_key = None
    bridge._per_protect_mask = None
    bridge._per_existing_buf = None
    bridge._per_protected_buf = None
    bridge._per_zero_buf = None

    chosen = torch.arange(u * b, dtype=torch.int64)
    c51._last_chosen_indices.copy_(chosen)
    # Tail rows [16:20] and [36:40] start at max priority 50.0 (simulating newly-pushed rows)
    c51.priorities.fill_(50.0)
    c51._max_priority.fill_(50.0)

    # Unmixed main-ring rows have low TD loss 3.0; PriorRing-overwritten tail rows have huge loss 999.0
    losses = torch.full((u, b), 3.0, dtype=torch.float32)
    losses[:, b - p :] = 999.0
    flat_losses = losses.reshape(-1)

    for _ in range(30):
        bridge.update_c51_per_priorities_protected(c51, flat_losses)

    # 1. Protected tail rows kept their exact existing priority (50.0), NOT overwritten by 999.0
    tail_idx = torch.cat([torch.arange(16, 20), torch.arange(36, 40)])
    np.testing.assert_allclose(c51.priorities[tail_idx].numpy(), 50.0, atol=1e-6)
    # 2. Unmixed main-ring rows updated cleanly to 3.0
    main_idx = torch.cat([torch.arange(0, 16), torch.arange(20, 36)])
    np.testing.assert_allclose(c51.priorities[main_idx].numpy(), 3.0, atol=1e-6)
    # 3. Running _max_priority decayed cleanly by 0.95^30 (~10.73), NOT latched at 50.0!
    expected_max = 50.0 * (0.95**30)
    assert abs(float(c51._max_priority.item()) - expected_max) < 1e-4
    assert c51._priority_updates == 30


def test_prior_ring_age_eviction_and_warmup_gate() -> None:
    """Verify max_transition_age_steps evicts stale segments cleanly and warmup_steps blocks early mix."""
    obs_dim, act_dim = 8, 3
    ring = PriorRing(
        capacity=64,
        obs_dim=obs_dim,
        action_dim=act_dim,
        critic_dim=0,
        n_step=3,
        vec_reward_dim=0,
        storage_dtype="float32",
        device="cpu",
        seed=99,
    )
    # Segment A at iter 1000 (obs=1.0), Segment B at iter 5000 (obs=2.0), Segment C at iter 8000 (obs=3.0)
    for val, c_it in ((1.0, 1000), (2.0, 5000), (3.0, 8000)):
        ring.add_trajectory(
            torch.full((20, obs_dim), val),
            torch.zeros((20, act_dim)),
            torch.full((20,), val),
            torch.full((20, obs_dim), val),
            torch.zeros((20,)),
            torch.zeros((20,)),
            commit_iter=c_it,
        )
    assert ring.size == 60

    # At iter 9500 with max_age=5000: cutoff=4500 -> Segment A (1000) evicted, B(5000) & C(8000) remain!
    evicted = ring.evict_stale(current_iter=9500, max_age_steps=5000)
    assert evicted == 20
    assert ring.size == 40
    batch = ring.sample_batch(200)
    # ZERO rows from Segment A (obs==1.0) may ever be sampled!
    assert float(batch["obs"].min().item()) >= 2.0
    assert ring.trajectories_evicted_age == 1
    assert ring.transitions_evicted_age == 20

    # Capacity wraparound trims oldest segments accurately
    ring.add_trajectory(
        torch.full((40, obs_dim), 4.0),
        torch.zeros((40, act_dim)),
        torch.full((40,), 4.0),
        torch.full((40, obs_dim), 4.0),
        torch.zeros((40,)),
        torch.zeros((40,)),
        commit_iter=10000,
    )
    assert ring.size == 64
    assert sum(seg_len for _, seg_len in ring._segments) == ring.size
    assert ring.transitions_evicted_capacity == 16

    # At iter 16000 with max_age=5000: cutoff=11000 -> ALL segments expired -> falls back cleanly!
    target = {
        "obs": torch.zeros((20, obs_dim)),
        "next_obs": torch.zeros((20, obs_dim)),
        "critic": torch.zeros((20, obs_dim)),
        "next_critic": torch.zeros((20, obs_dim)),
        "actions": torch.zeros((20, act_dim)),
        "rewards": torch.zeros((20,)),
        "dones": torch.zeros((20,)),
        "truncated": torch.zeros((20,)),
        "nstep_rewards": torch.zeros((20, 3)),
        "nstep_active": torch.ones((20, 3)),
        "nstep_dones": torch.zeros((20,)),
        "nstep_truncated": torch.zeros((20,)),
        "nstep_next_obs": torch.zeros((20, obs_dim)),
        "nstep_mid_obs": torch.zeros((20, 2 * obs_dim)),
        "c51_per_is_weights": torch.full((20,), 1.5),
    }
    mixed = ring.mix_into_batch(
        target,
        batch_size=20,
        updates_per_step=1,
        prior_ratio=0.1,
        min_prior_size=16,
        current_iter=16000,
        max_transition_age_steps=5000,
    )
    assert mixed == 0
    assert ring.size == 0
    assert float(target["obs"].abs().max().item()) == 0.0

    # Warmup gate in AsyncCpuToConfig returns 0.0 before warmup_steps and 0.0 after anneal end
    cfg = parse_async_cpu_to_config(
        {
            "enabled": True,
            "warmup_steps": 5000,
            "prior_capacity": 4096,
            "max_transition_age_steps": 5000,
            "prior_ratio": 0.02,
            "prior_ratio_end": 0.0,
            "prior_ratio_anneal_start": 5000,
            "prior_ratio_anneal_steps": 40000,
        }
    )
    assert cfg.prior_ratio_for_iteration(0) == 0.0
    assert cfg.prior_ratio_for_iteration(4999) == 0.0
    assert math.isclose(cfg.prior_ratio_for_iteration(5000), 0.02)
    assert math.isclose(cfg.prior_ratio_for_iteration(45000), 0.0)
    assert cfg.is_mixing_finished(45000) is True
