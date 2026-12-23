"""0-GPU CPU unit tests for Phase 1 & Phase 2 Metamorphysics speedup features."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import torch
from torch import nn

from flashmimic.algorithms.actors import build_resrms_actor
from flashmimic.algorithms.grow_nn import (
    _copy_adam_state_1d,
    _grow_actor_depth_2to3,
    _grow_actor_width_512to1024,
    _grow_critic_depth_1to2,
    _grow_critic_width_512to1024,
)
from flashmimic.algorithms.vector_c51 import EnsembleVectorCategoricalValue
from flashmimic_v2.sim import G1_UNREACHABLE_BODY_PAIRS, prepare_mjcf_xml
from unilab.rl.algos.flash_sac.network import EnsembleBlock, FlashSACDoubleCritic


def _minimal_g1_xml(tmp_path: Path) -> Path:
    """Build a minimal synthetic G1-like MJCF XML satisfying sole layout invariants."""
    def _foot_geoms(side: str) -> str:
        spheres = "\n".join(
            f'        <geom name="{side}_foot_sphere_{i}" class="foot" type="sphere" size="0.02" pos="0.0{i} 0 0" contype="1" conaffinity="1"/>'
            for i in range(1, 5)
        )
        caps = "\n".join(
            f'        <geom name="{side}_foot_cap_{i}" class="foot_capsule" type="capsule" size="0.02 0.05" contype="1" conaffinity="1"/>'
            for i in range(1, 8)
        )
        return spheres + "\n" + caps

    xml = f"""<mujoco model="g1_test">
  <option timestep="0.005" iterations="100" ls_iterations="50" integrator="implicitfast"/>
  <default>
    <default class="foot"><geom type="sphere" size="0.02"/></default>
    <default class="foot_capsule"><geom type="capsule" size="0.02 0.05"/></default>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="10 10 0.1" contype="1" conaffinity="1"/>
    <body name="pelvis" pos="0 0 0.8">
      <freejoint name="floating_base_joint"/>
      <geom name="pelvis_geom" type="capsule" size="0.05 0.1" contype="1" conaffinity="1"/>
      <body name="head_link" pos="0 0 0.5">
        <geom name="head_geom" type="sphere" size="0.08" contype="1" conaffinity="1"/>
      </body>
      <body name="left_ankle_roll_link" pos="0 0.1 -0.7">
{_foot_geoms("left")}
      </body>
      <body name="right_ankle_roll_link" pos="0 -0.1 -0.7">
{_foot_geoms("right")}
      </body>
    </body>
  </worldbody>
  <sensor>
    <touch name="dummy_touch" site="pelvis"/>
    <contact name="dummy_contact" geom1="floor" geom2="left_foot_sphere_1"/>
  </sensor>
</mujoco>
"""
    p = tmp_path / "g1_test.xml"
    p.write_text(xml)
    return p


def _dummy_action_cfg() -> dict:
    return {"scale": 0.5, "actuator_names": []}


def test_prepare_mjcf_disable_sensors(tmp_path: Path) -> None:
    xml_path = _minimal_g1_xml(tmp_path)
    out_on, _ = prepare_mjcf_xml(xml_path, _dummy_action_cfg(), disable_sensors=False)
    out_off, _ = prepare_mjcf_xml(xml_path, _dummy_action_cfg(), disable_sensors=True)
    root_on = ET.fromstring(out_on)
    root_off = ET.fromstring(out_off)
    assert root_on.find("sensor") is not None
    assert root_off.find("sensor") is None


def test_prepare_mjcf_prune_self_collision(tmp_path: Path) -> None:
    xml_path = _minimal_g1_xml(tmp_path)
    out, _ = prepare_mjcf_xml(xml_path, _dummy_action_cfg(), prune_self_collision=True)
    root = ET.fromstring(out)
    contact = root.find("contact")
    assert contact is not None
    excluded = {(el.get("body1"), el.get("body2")) for el in contact.findall("exclude")}
    assert len(G1_UNREACHABLE_BODY_PAIRS) == 8
    for pair in G1_UNREACHABLE_BODY_PAIRS:
        assert pair in excluded


def test_prepare_mjcf_stage1_spheres_lod(tmp_path: Path) -> None:
    xml_path = _minimal_g1_xml(tmp_path)
    out, _ = prepare_mjcf_xml(xml_path, _dummy_action_cfg(), physics_lod="stage1_spheres")
    root = ET.fromstring(out)

    geoms = {g.get("name"): g for g in root.iter("geom") if g.get("name")}
    assert geoms["floor"].get("contype") == "1"
    assert geoms["floor"].get("conaffinity") == "2"

    # Ankle bodies retain only sphere geoms; foot capsules are stripped completely
    for i in range(1, 5):
        assert geoms[f"left_foot_sphere_{i}"].get("contype") == "2"
        assert geoms[f"left_foot_sphere_{i}"].get("conaffinity") == "1"
    for i in range(1, 8):
        assert f"left_foot_cap_{i}" not in geoms
        assert f"right_foot_cap_{i}" not in geoms


def _make_vector_critic(critic_dim: int, hidden_dim: int, num_blocks: int) -> FlashSACDoubleCritic:
    critic = FlashSACDoubleCritic(
        input_dim=critic_dim,
        num_qs=2,
        hidden_dim=hidden_dim,
        num_blocks=num_blocks,
        num_bins=51,
        min_v=-5.0,
        max_v=15.0,
    )
    critic.encoder = nn.ModuleList([EnsembleBlock(2, hidden_dim, expansion=2) for _ in range(num_blocks)])
    critic.predictor = EnsembleVectorCategoricalValue(
        num_ensemble=2,
        hidden_dim=hidden_dim,
        num_bins=51,
        min_v=-5.0,
        max_v=15.0,
        num_channels=4,
        channel_v_bounds=[(-5.0, 10.0), (-12.0, 12.0), (-8.0, 6.0), (-10.0, 6.0)],
    )
    critic.normalize_parameters()
    return critic


def _warm_actor_opt(actor: nn.Module, x: torch.Tensor) -> torch.optim.AdamW:
    opt = torch.optim.AdamW(actor.parameters(), lr=3e-4)
    actor.train()
    for _ in range(3):
        opt.zero_grad()
        mean, std = actor.get_mean_and_std(x, training=True)
        loss = mean.square().mean() + std.square().mean()
        loss.backward()
        opt.step()
    actor.eval()
    return opt


def _warm_critic_opt(critic: nn.Module, obs: torch.Tensor, act: torch.Tensor) -> torch.optim.AdamW:
    opt = torch.optim.AdamW(critic.parameters(), lr=3e-4)
    critic.train()
    for _ in range(3):
        opt.zero_grad()
        q, _ = critic(obs, act, training=True)
        q.square().mean().backward()
        opt.step()
    critic.eval()
    return opt


def test_grownn_actor_depth_2to3_parity() -> None:
    torch.manual_seed(0)
    obs_dim, goal_dim, act_dim = 128, 32, 29
    actor = build_resrms_actor(
        obs_dim=obs_dim,
        action_dim=act_dim,
        device=torch.device("cpu"),
        goal_dim=goal_dim,
        hidden_dim=128,
        num_blocks=2,
        alpha_init=0.2,
        hyperspherical_norm=True,
    )
    x = torch.randn(16, obs_dim)
    opt = _warm_actor_opt(actor, x)

    with torch.no_grad():
        m0, s0 = actor.get_mean_and_std(x, training=False)

    new_actor, pairs = _grow_actor_depth_2to3(actor, new_alpha=1e-3)
    new_actor.eval()
    assert new_actor.num_blocks == 3

    new_opt = torch.optim.AdamW(new_actor.parameters(), lr=3e-4)
    for old_p, new_p in pairs:
        _copy_adam_state_1d(opt, new_opt, old_p, new_p, lambda t: t)
    assert len(new_opt.state) == len(pairs)

    with torch.no_grad():
        m1, s1 = new_actor.get_mean_and_std(x, training=False)

    assert (m0 - m1).abs().max().item() < 5e-2
    assert ((s0 - s1).abs() / s0.clamp_min(1.0)).max().item() < 5e-2


def test_grownn_critic_depth_1to2_parity() -> None:
    torch.manual_seed(1)
    obs_dim, act_dim = 131, 29
    critic = _make_vector_critic(obs_dim + act_dim, hidden_dim=128, num_blocks=1)
    obs = torch.randn(16, obs_dim)
    act = torch.randn(16, act_dim)
    opt = _warm_critic_opt(critic, obs, act)

    with torch.no_grad():
        q0, _ = critic(obs, act, training=False)

    new_critic, pairs = _grow_critic_depth_1to2(critic)
    new_critic.eval()
    assert len(new_critic.encoder) == 2

    new_opt = torch.optim.AdamW(new_critic.parameters(), lr=3e-4)
    for old_p, new_p in pairs:
        _copy_adam_state_1d(opt, new_opt, old_p, new_p, lambda t: t)
    assert len(new_opt.state) == len(pairs)

    with torch.no_grad():
        q1, _ = new_critic(obs, act, training=False)

    assert (q0 - q1).abs().max().item() < 5e-2


def test_grownn_width_512to1024_actor_and_critic_parity() -> None:
    torch.manual_seed(2)
    obs_dim, goal_dim, act_dim = 128, 32, 29
    actor = build_resrms_actor(
        obs_dim=obs_dim,
        action_dim=act_dim,
        device=torch.device("cpu"),
        goal_dim=goal_dim,
        hidden_dim=512,
        num_blocks=3,
        alpha_init=0.2,
        hyperspherical_norm=True,
    )
    x_a = torch.randn(16, obs_dim)
    opt_a = _warm_actor_opt(actor, x_a)
    with torch.no_grad():
        m0, s0 = actor.get_mean_and_std(x_a, training=False)

    new_actor, a_transfers = _grow_actor_width_512to1024(actor, noise=1e-4)
    new_actor.eval()
    assert new_actor.hidden_dim == 1024
    new_opt_a = torch.optim.AdamW(new_actor.parameters(), lr=3e-4)
    for old_p, new_p, fn in a_transfers:
        _copy_adam_state_1d(opt_a, new_opt_a, old_p, new_p, fn)
    assert len(new_opt_a.state) == len(a_transfers)
    with torch.no_grad():
        m1, s1 = new_actor.get_mean_and_std(x_a, training=False)
    assert (m0 - m1).abs().max().item() < 2e-2
    assert ((s0 - s1).abs() / s0.clamp_min(1.0)).max().item() < 5e-2

    # Critic 512 -> 1024
    c_obs_dim = 131
    critic = _make_vector_critic(c_obs_dim + act_dim, hidden_dim=512, num_blocks=2)
    c_obs = torch.randn(16, c_obs_dim)
    c_act = torch.randn(16, act_dim)
    opt_c = _warm_critic_opt(critic, c_obs, c_act)
    with torch.no_grad():
        q0, _ = critic(c_obs, c_act, training=False)

    new_critic, c_transfers = _grow_critic_width_512to1024(critic, noise=1e-4)
    new_critic.eval()
    new_opt_c = torch.optim.AdamW(new_critic.parameters(), lr=3e-4)
    for old_p, new_p, fn in c_transfers:
        _copy_adam_state_1d(opt_c, new_opt_c, old_p, new_p, fn)
    assert len(new_opt_c.state) == len(c_transfers)
    with torch.no_grad():
        q1, _ = new_critic(c_obs, c_act, training=False)
    assert (q0 - q1).abs().max().item() < 5e-2
    # Verify AdamW exp_avg_sq warm-fill left zero zeros in newly added weight blocks
    for p in new_critic.parameters():
        st = new_opt_c.state.get(p)
        if st and "exp_avg_sq" in st:
            assert (st["exp_avg_sq"] > 0).all()


def test_g1_fast_config_resolves_and_validates() -> None:
    from flashmimic_v2.runner import load_v2_config

    root = Path(__file__).resolve().parents[1]
    resolved = load_v2_config(
        root / "configs/g1_fast.yaml",
        base_config=root / "configs/base.yaml",
        allow_uniform_fallback=True,
    )
    assert resolved.disable_sensors is True
    assert resolved.prune_self_collision is True
    assert resolved.unified_learner_graph is True
    assert resolved.physics_curriculum == "lod_2stage"
    assert resolved.nn_curriculum == "width_512to1024"
    assert 0.0 < resolved.physics_switch_frac < 1.0
    assert 0.0 < resolved.nn_switch_frac < 1.0
    manifest = resolved.to_manifest()
    assert manifest["unified_learner_graph"] is True
    assert manifest["nn_curriculum"] == "width_512to1024"

