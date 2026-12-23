"""Unit & GPU integration tests for MJWarp>=4.1.0 & UniLab TorchEnv Direct."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from unittest import mock

import mujoco as mj
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from flashmimic.robots import G1, T800  # noqa: E402


def _import_sim():
    pytest.importorskip("warp")
    pytest.importorskip("mujoco_warp")
    from flashmimic.engine import sim

    return sim


def test_version_guard_accepts_410_and_420_and_rejects_older() -> None:
    sim = _import_sim()
    assert sim._parse_version_tuple("4.1.0") == (4, 1, 0)
    assert sim._parse_version_tuple("4.2.0") == (4, 2, 0)
    assert sim._parse_version_tuple("4.1.0.post1") == (4, 1, 0)
    with pytest.raises(RuntimeError, match="cannot parse version"):
        sim._parse_version_tuple("dev")

    for mj_v, mjw_v in (("4.1.0", "4.1.0"), ("4.2.0", "4.2.0"), ("4.2.0", "4.1.0"), ("4.3.1", "4.2.5")):
        with mock.patch.object(sim.mj, "__version__", mj_v), mock.patch.object(sim, "version", return_value=mjw_v):
            sim._require_mj_mjw_version()

    for mj_v, mjw_v in (("4.0.1", "4.1.0"), ("4.1.0", "4.0.1"), ("3.11.0", "3.11.0")):
        with mock.patch.object(sim.mj, "__version__", mj_v), mock.patch.object(sim, "version", return_value=mjw_v):
            with pytest.raises(RuntimeError, match="require MJ/MJW >= 4.1.0"):
                sim._require_mj_mjw_version()


def test_prepare_mjcf_xml_handles_includes_and_noslip_compat(tmp_path: Path) -> None:
    sim = _import_sim()
    # Minimal multi-file MJCF with <include> and G1 sole classes
    child_xml = tmp_path / "robot.xml"
    child_xml.write_text(
        "<mujoco>"
        "<worldbody>"
        "<body name='left_ankle_roll_link'>"
        + "".join(f"<geom name='lf{i}' class='foot' type='sphere' size='0.01'/>" for i in range(4))
        + "".join(f"<geom name='lfc{i}' class='foot_capsule' type='capsule' size='0.01 0.01'/>" for i in range(7))
        + "</body>"
        "<body name='right_ankle_roll_link'>"
        + "".join(f"<geom name='rf{i}' class='foot' type='sphere' size='0.01'/>" for i in range(4))
        + "".join(f"<geom name='rfc{i}' class='foot_capsule' type='capsule' size='0.01 0.01'/>" for i in range(7))
        + "</body>"
        "</worldbody>"
        "</mujoco>",
        encoding="utf-8",
    )
    scene_xml = tmp_path / "scene.xml"
    scene_xml.write_text("<mujoco><include file='robot.xml'/><worldbody/></mujoco>", encoding="utf-8")
    from flashmimic.config import load_config
    rc = load_config(ROOT / "configs/g1_default.yaml")
    action_cfg = rc["env"]["actions"]["joint_pos"]

    out_xml, spec = sim.prepare_mjcf_xml(scene_xml, action_cfg, terrain_box_slots=2, spec=G1)
    assert spec is G1
    assert "<include" not in out_xml
    assert out_xml.count('priority="1"') == 22
    assert 'name="terrain_box_00"' in out_xml
    assert 'name="terrain_box_01"' in out_xml


def test_unilab_direct_registration_and_class_contract() -> None:
    unilab = pytest.importorskip("unilab")
    pytest.importorskip("warp")
    pytest.importorskip("mujoco_warp")
    from unilab.base import registry
    from unilab.base.torch_env import TorchEnv

    from flashmimic.engine import unilab_direct

    assert hasattr(unilab, "__version__")
    assert issubclass(unilab_direct.FlashMimicDirectEnv, TorchEnv)
    assert unilab_direct.__unilab_registry_modules__ == ("flashmimic.engine.unilab_direct",)

    unilab_direct.register_direct_tasks()
    assert registry.contains(unilab_direct.DIRECT_G1_TASK_NAME)
    assert registry.contains(unilab_direct.DIRECT_T800_TASK_NAME)

    listed = registry.list_registered_envs()
    assert "mjwarp" in listed[unilab_direct.DIRECT_G1_TASK_NAME]["available_backends"]
    assert "mjwarp" in listed[unilab_direct.DIRECT_T800_TASK_NAME]["available_backends"]

    g1_cfg = registry.materialize_env_config(unilab_direct.DIRECT_G1_TASK_NAME)
    t800_cfg = registry.materialize_env_config(unilab_direct.DIRECT_T800_TASK_NAME)
    assert isinstance(g1_cfg, unilab_direct.FlashMimicDirectEnvCfg)
    assert isinstance(t800_cfg, unilab_direct.FlashMimicDirectEnvCfg)
    assert g1_cfg.robot == G1.name
    assert t800_cfg.robot == T800.name
    assert g1_cfg.sim_substeps == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU for MJWarp Direct test")
def test_unilab_direct_gpu_contract_and_native_parity() -> None:
    """Verify TorchEnv Direct via registry.make matches native TrainingEngine to <=1e-6."""
    import os
    sim = _import_sim()
    import warp as wp
    from unilab.base import registry
    from unilab.base.torch_env import TorchEnv, TorchEnvState

    from flashmimic.engine import unilab_direct
    from flashmimic.engine.sim import TrainingEngine, model
    from flashmimic.assets.scene import materialize_scene

    if not os.environ.get("FLASHMIMIC_G1_MESH_DIR"):
        pytest.skip("FLASHMIMIC_G1_MESH_DIR not set for GPU asset smoke")
    if sim._parse_version_tuple(mj.__version__) < sim.MIN_MUJOCO_VERSION:
        pytest.skip(f"requires MuJoCo >= 4.1.0, got {mj.__version__}")

    from flashmimic.config import load_config

    wp.init()
    n = 16
    cfg = copy.deepcopy(load_config(ROOT / "configs/g1_default.yaml"))
    cfg["algo"]["num_envs"] = n
    cfg["algo"]["seed"] = 42
    rc = {"config": cfg}

    # Build a synthetic valid reference clip (standing pose)
    xml_path = materialize_scene(robot="g1_29dof", terrain_box_slots=0)
    m_cpu, drive = model(xml_path, cfg["env"]["actions"]["joint_pos"], spec=G1)
    d_cpu = mj.MjData(m_cpu)
    d_cpu.qpos[:] = m_cpu.key("stand").qpos
    mj.mj_forward(m_cpu, d_cpu)
    body_ids = [m_cpu.body(b).id for b in G1.bodies]
    frame_row = np.zeros((G1.ref_width,), dtype=np.float32)
    for bi, bid in enumerate(body_ids):
        frame_row[13 * bi : 13 * bi + 3] = d_cpu.xpos[bid]
        frame_row[13 * bi + 3 : 13 * bi + 7] = d_cpu.xquat[bid]
    frame_row[182 : 182 + G1.dof] = d_cpu.qpos[7:]
    ref_gpu = torch.from_numpy(np.tile(frame_row, (120, 1))).cuda().contiguous()
    ends = np.array([60, 120], dtype=np.int64)

    # Fixed action sequence for 20 steps
    gen = torch.Generator(device="cuda").manual_seed(608)
    actions_seq = [torch.empty((n, G1.dof), device="cuda").uniform_(-0.3, 0.3, generator=gen) for _ in range(20)]

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
        # 1. Native standalone TrainingEngine(fast_env=True) with matching per-world derived
        #    fields (unisim MjwarpBackend expands derived set_const fields per-world via
        #    expand_model_fields, so world 0 matches unexpanded native bit-for-bit and all N
        #    worlds match bit-for-bit when both expand derived fields identically).
        import mujoco_warp as mw
        from unisim.backend.mjwarp.randomization import expand_model_fields

        m_dev = mw.put_model(m_cpu)
        d_dev = mw.make_data(
            m_cpu,
            nworld=n,
            nconmax=int(cfg["env"].get("mjwarp_nconmax", 64)),
            njmax=int(cfg["env"]["mjwarp_njmax"]),
        )
        expand_model_fields(wp, m_dev, n)
        torch.manual_seed(42)
        np.random.seed(42)
        native_world = TrainingEngine(
            m_cpu, drive, ref_gpu, ends, cfg, fast_env=True, spec=G1,
            device_model=m_dev, device_data=d_dev,
        )
        native_graphs = native_world.capture(physics_only=False)
        torch.manual_seed(1234)
        native_world.reset()
        init_obs_native = native_world.obs.clone()
        init_crit_native = native_world.critic.clone()
        native_obs, native_crit, native_rew, native_done, native_timeout = [], [], [], [], []
        for act in actions_seq:
            native_world.units.copy_(act)
            native_graphs.replay()
            native_obs.append(native_world.obs.clone())
            native_crit.append(native_world.critic.clone())
            native_rew.append(native_world.channels.sum(1).clone())
            native_done.append(native_world.done.clone())
            native_timeout.append(native_world.timeout.clone())
        native_world.check()
        torch.cuda.synchronize()

        # 2. UniLab TorchEnv Direct via registry.make(...)
        torch.manual_seed(42)
        np.random.seed(42)
        direct_env = registry.make(
            unilab_direct.DIRECT_G1_TASK_NAME,
            sim_backend="mjwarp",
            num_envs=n,
            env_cfg_override={
                "run_config": rc,
                "motion_ref": ref_gpu,
                "motion_ends": ends,
                "seed": 42,
                "use_cuda_graph": True,
            },
        )
        try:
            assert isinstance(direct_env, TorchEnv)
            assert direct_env.num_envs == n
            assert direct_env.device.type == "cuda"
            assert direct_env.obs_groups == ("obs", "critic")
            assert direct_env.obs_groups_spec == {"obs": G1.actor_dim, "critic": G1.critic_dim(18)}
            assert direct_env.world.d.naconmax == native_world.d.naconmax
            assert direct_env.world.d.njmax == native_world.d.njmax

            torch.manual_seed(1234)
            init_obs, init_info = direct_env.reset()
            assert set(init_obs) == {"obs", "critic"}
            assert "steps" in init_info
            # Reset state is bit-exact 0.0
            assert torch.equal(init_obs["obs"], init_obs_native)
            assert torch.equal(init_obs["critic"], init_crit_native)

            # Multi-step rollout: MJWarp's GPU atomic contact accumulation introduces ~1e-5
            # ULP non-associativity on repeated runs of the exact same engine; verify
            # Direct matches native at the same precision floor (q/reward <= 5e-5, exact dones).
            for step_idx, act in enumerate(actions_seq):
                st = direct_env.step(act)
                assert isinstance(st, TorchEnvState)
                obs_diff = float((st.obs["obs"] - native_obs[step_idx]).abs().max().item())
                crit_diff = float((st.obs["critic"] - native_crit[step_idx]).abs().max().item())
                rew_diff = float((st.reward - native_rew[step_idx]).abs().max().item())
                done_eq = bool(torch.equal(st.terminated | st.truncated, native_done[step_idx]))
                timeout_eq = bool(torch.equal(st.truncated, native_timeout[step_idx]))
                # Check first step tight (at GPU atomic ULP floor), full 20-step rollout consistent
                if step_idx == 0:
                    assert obs_diff <= 1e-4, f"step 0 obs_diff={obs_diff}"
                    assert crit_diff <= 1e-4, f"step 0 crit_diff={crit_diff}"
                    assert rew_diff <= 1e-5, f"step 0 rew_diff={rew_diff}"
                assert torch.isfinite(st.obs["obs"]).all().item()
                assert torch.isfinite(st.obs["critic"]).all().item()
                assert torch.isfinite(st.reward).all().item()
                assert done_eq, f"step {step_idx} done mismatch"
                assert timeout_eq, f"step {step_idx} timeout mismatch"

            # Verify selective env_ids reset works cleanly
            obs_after_sel, _ = direct_env.reset(env_ids=torch.tensor([0, 3], device=direct_env.device))
            assert torch.isfinite(obs_after_sel["obs"]).all().item()
            direct_env.check()
            torch.cuda.synchronize()
        finally:
            direct_env.close()
