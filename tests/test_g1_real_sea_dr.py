"""Unit tests for the single-stage 5-pillar FlashMimic-Real (configs/g1_real.yaml) recipe.

Verifies:
  1. Default-OFF bit-for-bit parity on standard presets (g1_default.yaml, g1_h200_45m.yaml).
  2. Parallel ankle series-elastic compliance (actuator_sea_dr) physics & CUDA-Graph tensor contract.
  3. Single-layer torso_link mass + CoM-X DR (eliminating double-stacked mass inflation).
  4. Auto-appended static settle clips (settle_window_dr) excluding tail clips from the main sampler.
  5. Exact 5-pillar g1_real.yaml configuration contract (zero stripped legacy patches).
  6. Exported deploy.yaml contract: uniform 1.0x PD, no joint-limit clamp, no torque guard, 88 Nm hip.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch
import yaml

from flashmimic.algorithms.actors import build_resrms_actor
from flashmimic.algorithms.checkpoint import ACTOR_PACK_SCHEMA
from flashmimic.cli import export as cli_export
from flashmimic.config import load_config
from flashmimic.data.kinematics import load_kinematics_model
from flashmimic.engine.hardware_dr import (
    HardwareDRState,
    extra_model_batch_fields,
    parse_hardware_dr_config,
)
from flashmimic.engine.motion import (
    FlatTerrainMixedSampling,
    PrototypeCriticalSampling,
    Sampling,
    SourceBalancedCriticalSampling,
)
from flashmimic.engine.runner import (
    AssetSpec,
    _apply_runtime_settle_window,
    _prepare_auto_settle_clips,
    _verify_hardware_dr_invariants,
    _verify_sampler_instance,
    validate_training_config,
)
from flashmimic.engine.schedule import TrainingScheduleConfig
from flashmimic.robots import G1

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_g1_model() -> mujoco.MjModel:
    return load_kinematics_model(G1)


def _make_mock_device_model(m_host: mujoco.MjModel, n: int) -> SimpleNamespace:
    return SimpleNamespace(
        geom_solref=torch.as_tensor(m_host.geom_solref, dtype=torch.float32)[None, :, :].repeat(n, 1, 1).clone(),
        geom_friction=torch.as_tensor(m_host.geom_friction, dtype=torch.float32)[None, :, :].repeat(n, 1, 1).clone(),
        actuator_gainprm=torch.as_tensor(m_host.actuator_gainprm, dtype=torch.float32)[None, :, :].repeat(n, 1, 1).clone(),
        actuator_biasprm=torch.as_tensor(m_host.actuator_biasprm, dtype=torch.float32)[None, :, :].repeat(n, 1, 1).clone(),
        actuator_forcerange=torch.as_tensor(m_host.actuator_forcerange, dtype=torch.float32)[None, :, :].repeat(n, 1, 1).clone(),
        body_mass=torch.as_tensor(m_host.body_mass, dtype=torch.float32)[None, :].repeat(n, 1).clone(),
        body_inertia=torch.as_tensor(m_host.body_inertia, dtype=torch.float32)[None, :, :].repeat(n, 1, 1).clone(),
        body_ipos=torch.as_tensor(m_host.body_ipos, dtype=torch.float32)[None, :, :].repeat(n, 1, 1).clone(),
    )


def test_default_presets_keep_hardware_dr_and_sea_strictly_off() -> None:
    for rel in ("configs/g1_default.yaml", "configs/g1_h200_45m.yaml"):
        cfg = load_config(str(REPO_ROOT / rel))
        assert cfg["flashmimic"].get("hardware_dr") is None
        assert cfg["env"].get("hardware_dr") is None
        assert parse_hardware_dr_config(cfg["env"].get("hardware_dr")) is None
    assert extra_model_batch_fields(None) == ()

    # Legacy additive mode (replace_base_mass_scale=False) must still reject negative min_kg.
    with pytest.raises(ValueError, match="min_kg"):
        parse_hardware_dr_config({
            "enabled": True,
            "torso_load_dr": {"body": "torso_link", "prob": 1.0, "min_kg": -0.5, "max_kg": 2.5},
        })


def test_g1_real_five_pillar_config_contract_and_schedule() -> None:
    cfg = load_config(str(REPO_ROOT / "configs/g1_real.yaml"))
    fm = cfg["flashmimic"]
    ap = cfg["algo"]["algo_params"]
    act = cfg["env"]["actions"]["joint_pos"]
    hdr = parse_hardware_dr_config(cfg["env"]["hardware_dr"])
    assert hdr is not None and hdr.any_enabled()

    # Schedule & clock contract (3.0 h single-stage, EMA 10k, SWA 172..178 + final)
    assert fm["wall_clock_minutes"] == 180
    assert fm["schedule_steps"] == 461700
    assert cfg["algo"]["max_iterations"] == 461700
    assert ap["actor_ema_half_lives"] == [10000]
    assert ap["min_log_temp"] == pytest.approx(-6.35)
    assert ap["temp_target_entropy_anneal"]["start"] == 138510
    assert ap["temp_target_entropy_anneal"]["end"] == 415530
    assert ap["temp_target_entropy_anneal"]["final"] == pytest.approx(-16.5)
    sched = TrainingScheduleConfig.from_config(cfg)
    assert sched.swa_clock == "wall_clock"
    assert sched.swa_wall_clock_minutes == (172.0, 174.0, 176.0, 178.0)

    # Tight decoder + condim=4 + delay start=0.15
    assert act["normalized_action_gain"] == pytest.approx(2.0)
    assert act["normalized_action_gain_max"] == pytest.approx(3.2)
    assert act["reference_velocity_feedforward"] == pytest.approx(0.032)
    assert act["foot_condim"] == 4
    assert act["foot_torsional_friction"] == pytest.approx(0.005)
    assert fm["control_delay_prob_start"] == pytest.approx(0.15)
    assert hdr.substep_delay_dr is not None
    assert hdr.substep_delay_dr.start_cov == pytest.approx(0.15)
    assert hdr.substep_delay_dr.target_cov == pytest.approx(0.70)

    # Pillar 1: Parallel ankle SEA DR + single-layer torso mass & CoM-X
    assert hdr.actuator_sea_dr is not None
    assert hdr.actuator_sea_dr.joints == ("left_ankle_pitch_joint", "right_ankle_pitch_joint")
    assert hdr.actuator_sea_dr.prob == pytest.approx(0.60)
    assert hdr.actuator_sea_dr.k_series_range == (200.0, 450.0)
    assert hdr.torso_load_dr is not None
    assert hdr.torso_load_dr.replace_base_mass_scale is True
    assert hdr.torso_load_dr.min_kg == pytest.approx(-0.5)
    assert hdr.torso_load_dr.max_kg == pytest.approx(2.5)
    assert hdr.torso_load_dr.replace_base_com_x is True
    assert hdr.torso_load_dr.com_x_range == (-0.015, 0.040)

    # Pillar 3: Honest parallel roll kd [0.45, 1.20] + 88/50 Nm torque DR
    assert hdr.actuator_pd_dr is not None
    roll_grp, pitch_grp = hdr.actuator_pd_dr.groups
    assert set(roll_grp.joints) == {"left_ankle_roll_joint", "right_ankle_roll_joint", "waist_roll_joint"}
    assert roll_grp.kd_range == (0.45, 1.20)
    assert pitch_grp.kd_range == (0.85, 2.00)
    assert hdr.actuator_forcerange_dr is not None
    ov = dict(hdr.actuator_forcerange_dr.overrides)
    assert ov == {
        "left_hip_pitch_joint": 88.0,
        "right_hip_pitch_joint": 88.0,
        "left_ankle_pitch_joint": 50.0,
        "right_ankle_pitch_joint": 50.0,
        "left_ankle_roll_joint": 50.0,
        "right_ankle_roll_joint": 50.0,
        "waist_roll_joint": 50.0,
        "waist_pitch_joint": 50.0,
    }
    assert hdr.actuator_forcerange_dr.scale_range == (0.85, 1.00)

    # Pillar 4: Clean 3-hotspot unified smoothness (0 stripped legacy patches) + settle prob 0.12
    assert hdr.smoothness_reward_dr is not None
    sr = hdr.smoothness_reward_dr
    assert sr.q_rate_weight == pytest.approx(0.035)
    assert sr.q_acc_weight == pytest.approx(0.018)
    assert sr.tau_rate_weight == pytest.approx(0.18)
    assert sr.default_tau_rate_mult == pytest.approx(1.0)
    expected_hotspots = {
        "left_knee_joint": 2.5,
        "right_knee_joint": 2.5,
        "left_hip_roll_joint": 2.4,
        "right_hip_roll_joint": 2.4,
        "waist_roll_joint": 2.0,
    }
    assert dict(sr.joint_smooth_multipliers) == expected_hotspots
    assert dict(sr.joint_tau_rate_multipliers) == expected_hotspots
    assert sr.hy_whip_weight == 0.0
    assert sr.hy_hr_fine_extra_weight == 0.0
    assert sr.stance_yaw_slip_weight == 0.0
    assert hdr.settle_window_dr is not None
    assert hdr.settle_window_dr.prob == pytest.approx(0.12)
    assert hdr.settle_window_dr.clip_count == 8

    # Pillar 5: Clean 2-tier 29-joint obs_noise_dr
    assert hdr.obs_noise_dr is not None
    assert hdr.obs_noise_dr.gyro_std == pytest.approx(0.15)
    dq_map = dict(hdr.obs_noise_dr.dq_std_by_joint)
    assert set(dq_map.keys()) == set(G1.joints)
    assert sum(1 for v in dq_map.values() if abs(v - 0.55) < 1e-9) == 15
    assert sum(1 for v in dq_map.values() if abs(v - 0.30) < 1e-9) == 14
    assert {"actuator_gainprm", "actuator_biasprm", "body_ipos"} <= set(extra_model_batch_fields(hdr))


def test_actuator_sea_dr_physics_and_observation_deflection_exact() -> None:
    torch.manual_seed(42)
    m_host = _load_g1_model()
    n = 256
    dof = G1.dof
    m_dev = _make_mock_device_model(m_host, n)

    hdr_cfg = parse_hardware_dr_config({
        "enabled": True,
        "actuator_pd_dr": {
            "default_kp_range": [0.85, 1.15],
            "default_kd_range": [0.80, 1.25],
            "groups": [],
        },
        "actuator_sea_dr": {
            "enabled": True,
            "joints": ["left_ankle_pitch_joint", "right_ankle_pitch_joint"],
            "prob": 0.60,
            "k_series_range": [200.0, 450.0],
        },
    })
    assert hdr_cfg is not None
    kp_nom = torch.as_tensor(m_host.actuator_gainprm[:, 0], dtype=torch.float32)
    kd_nom = torch.as_tensor(-m_host.actuator_biasprm[:, 2], dtype=torch.float32)

    state = HardwareDRState(hdr_cfg, m_host, m_dev, n, dof, torch.device("cpu"), torch.zeros((n, dof)))
    assert state.has_sea
    assert state.sea_active_env is not None and state.sea_k_series_env is not None
    assert state.kp_scale is not None and state.kd_scale is not None

    # Exact series stiffness formula kp_eff = kp_pd * K / (kp_pd + K) on SEA joints only
    active = state.sea_active_env
    frac = float(active.float().mean().item())
    assert 0.45 <= frac <= 0.75
    k_act = state.sea_k_series_env[active]
    assert float(k_act.min().item()) >= 200.0 - 1e-4
    assert float(k_act.max().item()) <= 450.0 + 1e-4

    ap_l = G1.joints.index("left_ankle_pitch_joint")
    ap_r = G1.joints.index("right_ankle_pitch_joint")
    for idx in range(dof):
        kp_pd = kp_nom[idx] * state.kp_scale[:, idx]
        if idx in (ap_l, ap_r):
            expected_kp = torch.where(
                active,
                kp_pd * state.sea_k_series_env / (kp_pd + state.sea_k_series_env),
                kp_pd,
            )
        else:
            expected_kp = kp_pd
        torch.testing.assert_close(m_dev.actuator_gainprm[:, idx, 0], expected_kp, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(m_dev.actuator_biasprm[:, idx, 1], -expected_kp, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(m_dev.actuator_biasprm[:, idx, 2], -(kd_nom[idx] * state.kd_scale[:, idx]), rtol=1e-5, atol=1e-5)

    # Exact measured-encoder deflection q_meas = q_phys + tau / K on initial==0 only (policy order)
    obs = torch.zeros((n, 1749), dtype=torch.float32)
    tau_sdk = torch.randn((n, dof), dtype=torch.float32) * 25.0
    fake_engine = SimpleNamespace(
        spec=G1,
        obs=obs,
        obs_rng=torch.zeros((n,), dtype=torch.int32),
        done=torch.zeros((n,), dtype=torch.bool),
        seed=7,
        d=SimpleNamespace(actuator_force=tau_sdk),
    )
    state.bind_training(fake_engine)

    # Reset steps (initial=1, initial=2) must NOT inject SEA deflection
    state.on_after_obs(initial=1)
    assert float(obs.abs().max().item()) == 0.0
    state.on_after_obs(initial=2, done=torch.ones((n,), dtype=torch.bool))
    assert float(obs.abs().max().item()) == 0.0

    # Normal step (initial=0) must inject exact tau / K into latest q_pos slice [30 + 9*dof : 30 + 10*dof]
    state.on_after_obs(initial=0)
    base_q = 30 + 9 * dof
    q_slice = obs[:, base_q : base_q + dof]
    ap_l_pol = G1.policy.index("left_ankle_pitch_joint")
    ap_r_pol = G1.policy.index("right_ankle_pitch_joint")
    for p_idx in range(dof):
        sdk_idx = G1.policy_to_joint[p_idx]
        if p_idx in (ap_l_pol, ap_r_pol):
            expected_dq = torch.where(active, tau_sdk[:, sdk_idx] / state.sea_k_series_env, torch.zeros(n))
        else:
            expected_dq = torch.zeros(n)
        torch.testing.assert_close(q_slice[:, p_idx], expected_dq, rtol=1e-5, atol=1e-6)
    # All other observation slices remain untouched
    assert float(obs[:, :base_q].abs().max().item()) == 0.0
    assert float(obs[:, base_q + dof :].abs().max().item()) == 0.0

    audit = state.sea_comx_audit()
    assert audit["sea"]["enabled"] is True
    assert audit["sea"]["active_envs"] == int(active.sum().item())

    # Fail-closed live invariant check passes on valid SEA state and catches broken gainprm/biasprm
    world_sea = SimpleNamespace(hardware_dr=state, m=m_dev)
    _verify_hardware_dr_invariants(world_sea)
    m_dev.actuator_gainprm[0, 0, 0] += 5.0
    with pytest.raises(RuntimeError, match="actuator_gainprm"):
        _verify_hardware_dr_invariants(world_sea)


def test_single_layer_torso_mass_and_com_x_dr_blocks_double_stacking() -> None:
    torch.manual_seed(123)
    m_host = _load_g1_model()
    n = 128
    dof = G1.dof
    torso_id = int(m_host.body("torso_link").id)
    nom_mass = float(m_host.body_mass[torso_id])
    nom_x = float(m_host.body_ipos[torso_id, 0])
    nom_yz = torch.as_tensor(m_host.body_ipos[torso_id, 1:], dtype=torch.float32)
    nom_inertia = torch.as_tensor(m_host.body_inertia[torso_id], dtype=torch.float32)

    cfg_dict = {
        "enabled": True,
        "torso_load_dr": {
            "body": "torso_link",
            "prob": 1.0,
            "min_kg": -0.5,
            "max_kg": 2.5,
            "replace_base_mass_scale": True,
            "com_x_range": [-0.015, 0.040],
            "replace_base_com_x": True,
        },
    }
    hdr_cfg = parse_hardware_dr_config(cfg_dict)
    assert hdr_cfg is not None

    m_dev = _make_mock_device_model(m_host, n)
    state = HardwareDRState(hdr_cfg, m_host, m_dev, n, dof, torch.device("cpu"), torch.zeros((n, dof)))

    # Single-layer mass strictly in [nom - 0.5, nom + 2.5] (never double-stacked to ~23.5 kg)
    live_mass = m_dev.body_mass[:, torso_id]
    assert float(live_mass.min().item()) >= nom_mass - 0.5 - 1e-5
    assert float(live_mass.max().item()) <= nom_mass + 2.5 + 1e-5
    assert float(live_mass.max().item()) < 11.5

    # Mass-proportional inertia scaling preserved exactly
    ratio = live_mass / nom_mass
    torch.testing.assert_close(m_dev.body_inertia[:, torso_id, :], nom_inertia[None, :] * ratio[:, None], rtol=1e-5, atol=1e-5)

    # Single-layer CoM-X strictly in [nom_x - 0.015, nom_x + 0.040], Y/Z untouched
    live_x = m_dev.body_ipos[:, torso_id, 0]
    assert float(live_x.min().item()) >= nom_x - 0.015 - 1e-5
    assert float(live_x.max().item()) <= nom_x + 0.040 + 1e-5
    torch.testing.assert_close(m_dev.body_ipos[:, torso_id, 1:], nom_yz[None, :].expand(n, 2), rtol=0.0, atol=1e-6)

    # Fail-closed live device invariant check passes on clean single-layer state
    world_ok = SimpleNamespace(hardware_dr=state, m=m_dev)
    _verify_hardware_dr_invariants(world_ok)

    # Fail-closed guard catches prior X stacking before HardwareDRState applies single-layer CoM-X
    m_stacked = _make_mock_device_model(m_host, n)
    m_stacked.body_ipos[:, torso_id, 0] += 0.02
    with pytest.raises(RuntimeError, match="prior X stacking"):
        HardwareDRState(hdr_cfg, m_host, m_stacked, n, dof, torch.device("cpu"), torch.zeros((n, dof)))

    # Fail-closed live invariant check catches inflated/double-stacked torso mass
    m_dev.body_mass[0, torso_id] += 10.0
    with pytest.raises(RuntimeError, match="Single-layer torso mass invariant violated"):
        _verify_hardware_dr_invariants(world_ok)


def test_auto_settle_clips_append_and_exclude_from_main_sampler() -> None:
    cfg = load_config(str(REPO_ROOT / "configs/g1_real.yaml"))
    cfg["flashmimic"]["allow_uniform_fallback"] = True
    resolved = validate_training_config(cfg)
    auto = _prepare_auto_settle_clips(resolved, AssetSpec())
    assert auto is not None
    tail_ref_np, tail_lengths = auto
    assert len(tail_lengths) == 8
    tail_ref = torch.as_tensor(tail_ref_np, dtype=torch.float32)
    assert tail_ref.shape[0] == sum(tail_lengths)
    assert torch.isfinite(tail_ref).all()

    orig_n = 12
    orig_ref = tail_ref[: orig_n * 20].clone()
    orig_ends = torch.arange(20, (orig_n + 1) * 20, 20, dtype=torch.int32)
    full_ref = torch.cat((orig_ref, tail_ref), dim=0)
    full_ends = torch.cat((orig_ends, orig_ends[-1] + torch.tensor(tail_lengths, dtype=torch.int32).cumsum(0)))

    patched = _apply_runtime_settle_window(resolved.raw_config, orig_n, len(tail_lengths))
    hdr_cfg = parse_hardware_dr_config(patched["env"]["hardware_dr"])
    assert hdr_cfg is not None and hdr_cfg.settle_window_dr is not None
    assert hdr_cfg.settle_window_dr.clip_start == orig_n
    assert hdr_cfg.settle_window_dr.clip_count == 8

    # Main sampler excludes the appended settle tail so active corpus stays exact orig_n
    excluded_tail = set(range(orig_n, orig_n + 8))
    sampler = Sampling(full_ref, full_ends, excluded_clips=excluded_tail)
    _verify_sampler_instance(resolved, sampler, verified_exclusions=excluded_tail)
    assert int(sampler.num_active_clips) == orig_n

    # HardwareDRState.maybe_sample_settle samples strictly from [orig_n, orig_n + 8)
    m_host = _load_g1_model()
    n = 64
    m_dev = _make_mock_device_model(m_host, n)
    state = HardwareDRState(hdr_cfg, m_host, m_dev, n, G1.dof, torch.device("cpu"), torch.zeros((n, G1.dof)))
    assert state.has_settle_window
    state.bind_training(
        SimpleNamespace(
            spec=G1,
            obs=torch.zeros((n, 1749), dtype=torch.float32),
            obs_rng=torch.zeros((n,), dtype=torch.int32),
            done=torch.zeros((n,), dtype=torch.bool),
            seed=7,
            ends=full_ends,
            d=SimpleNamespace(actuator_force=torch.zeros((n, G1.dof), dtype=torch.float32)),
        )
    )
    torch.manual_seed(0)
    clip = torch.zeros((n,), dtype=torch.int32)
    frame = torch.zeros((n,), dtype=torch.int32)
    state.maybe_sample_settle(clip, frame)
    picked = clip >= orig_n
    assert int(picked.sum().item()) > 0
    assert int(clip[picked].min().item()) >= orig_n
    assert int(clip[picked].max().item()) < orig_n + 8


def test_g1_real_export_produces_uniform_1x_pd_and_no_clamp(tmp_path: Path) -> None:
    import sys

    deploy_dir = REPO_ROOT / "deploy"
    if str(deploy_dir) not in sys.path:
        sys.path.insert(0, str(deploy_dir))
    from flashmimic_contract import SONIC_KD_SDK, SONIC_KP_SDK

    cfg = load_config(str(REPO_ROOT / "configs/g1_real.yaml"))
    ap = cfg["algo"]["algo_params"]
    ap["actor_config"]["kwargs"].update({"hidden_dim": 64, "num_blocks": 1})
    actor_kwargs = dict(ap["actor_config"]["kwargs"])
    actor = build_resrms_actor(
        obs_dim=G1.actor_dim, action_dim=G1.dof, device=torch.device("cpu"), **actor_kwargs
    ).eval()
    pack = {
        "schema": ACTOR_PACK_SCHEMA,
        "actor": actor.state_dict(),
        "obs_normalizer": {
            "_mean": torch.zeros(1, G1.actor_dim, dtype=torch.float32),
            "_std": torch.ones(1, G1.actor_dim, dtype=torch.float32),
            "count": torch.tensor(100),
        },
        "actor_semantics": {
            "builder": ap["actor_config"]["builder"],
            "kwargs": actor_kwargs,
            "obs_dim": G1.actor_dim,
            "action_dim": G1.dof,
        },
        "portable_run_config": {"config": cfg},
    }
    ckpt_path = tmp_path / "actor_ema.pt"
    torch.save(pack, ckpt_path)
    out_dir = tmp_path / "bundle"
    rc = cli_export.main(["--checkpoint", str(ckpt_path), "--output-dir", str(out_dir), "--verify-samples", "4"])
    assert rc == 0

    deploy_yaml = yaml.safe_load((out_dir / "params/deploy.yaml").read_text(encoding="utf-8"))
    np.testing.assert_allclose(deploy_yaml["stiffness"], SONIC_KP_SDK, rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(deploy_yaml["damping"], SONIC_KD_SDK, rtol=0.0, atol=1e-5)

    dec = deploy_yaml["flashmimic_decoder"]
    assert dec["normalized_action_gain"] == pytest.approx(2.0)
    assert dec["normalized_action_gain_max"] == pytest.approx(3.2)
    assert dec["reference_velocity_feedforward"] == pytest.approx(0.032)

    safety = dec["safety"]
    assert safety["enable_joint_limit_clamp"] is False
    assert safety["enable_torque_guard"] is False
    assert safety["use_hw_88nm_hip_pitch_limit"] is True
    assert safety["bad_orientation_limit_rad"] == pytest.approx(1.0)


def test_excluded_settle_clips_masked_from_critical_replay(tmp_path: Path) -> None:
    """Failed frames on excluded/settle clips must never enter or replay from critical replay."""
    torch.manual_seed(7)
    orig_n = 12
    settle_n = 8
    total_n = orig_n + settle_n
    clip_len = 60
    num_envs = 32

    ends = torch.arange(clip_len, (total_n + 1) * clip_len, clip_len, dtype=torch.int32)
    ref = torch.zeros((total_n * clip_len, G1.ref_width), dtype=torch.float32)
    ref[:, 2] = 0.78

    core_path = tmp_path / "core_index.json"
    core_path.write_text(
        json.dumps({"eligible": list(range(orig_n)), "core": [0, 1, 2, 3]}),
        encoding="utf-8",
    )
    excluded_tail = set(range(orig_n, total_n))
    sampler = PrototypeCriticalSampling(
        ref,
        ends,
        core_path,
        num_envs,
        schedule_mode="hard_tail",
        excluded_clips=excluded_tail,
    )
    sampler.p_core.fill_(0.0)
    sampler.p_crit.fill_(1.0)

    # Settle-tail frames: even if observed without an explicit mask, critical & bin stats stay clean.
    settle_clips = torch.arange(orig_n, total_n, dtype=torch.int32).repeat(num_envs // settle_n)
    settle_frames = settle_clips * clip_len + 25
    all_failed = torch.ones((num_envs,), dtype=torch.bool)
    fail_before = sampler.fail.clone()
    visit_before = sampler.visit.clone()

    sampler.observe(settle_frames, all_failed)
    assert bool((sampler.critical == -1).all().item())
    torch.testing.assert_close(sampler.fail, fail_before)
    torch.testing.assert_close(sampler.visit, visit_before)

    # Explicit sim.py-style settle mask (clip < settle_clip_start) also excludes settle failures
    # while allowing active-clip failures to record and replay normally.
    mixed_clips = torch.cat(
        (
            torch.arange(0, 16, dtype=torch.int32) % orig_n,
            torch.arange(orig_n, total_n, dtype=torch.int32).repeat(2),
        )
    )
    mixed_frames = mixed_clips * clip_len + 30
    sampler.observe(mixed_frames, all_failed, mask=mixed_clips < orig_n)
    assert bool((sampler.critical[:16] == mixed_frames[:16]).all().item())
    assert bool((sampler.critical[16:] == -1).all().item())

    sampled_c, _ = sampler.sample(4096)
    assert int(sampled_c.max().item()) < orig_n

    # Defense-in-depth: even if critical buffer were forcibly polluted with a settle frame,
    # sample() refuses to replay any excluded clip.
    sampler.critical.fill_(int(orig_n * clip_len + 25))
    sampled_c2, _ = sampler.sample(4096)
    assert int(sampled_c2.max().item()) < orig_n

    # Verify HardwareDRState.settle_clip_start parity (None when off, orig_n when active).
    m_host = _load_g1_model()
    m_dev = _make_mock_device_model(m_host, num_envs)
    hdr_off = parse_hardware_dr_config({"enabled": True, "obs_noise_dr": {"gyro_std": 0.25}})
    assert hdr_off is not None
    state_off = HardwareDRState(hdr_off, m_host, m_dev, num_envs, G1.dof, torch.device("cpu"), torch.zeros((num_envs, G1.dof)))
    assert state_off.settle_clip_start is None

    hdr_on = parse_hardware_dr_config(
        {"enabled": True, "settle_window_dr": {"prob": 0.12, "clip_start": orig_n, "clip_count": settle_n}}
    )
    assert hdr_on is not None
    state_on = HardwareDRState(hdr_on, m_host, m_dev, num_envs, G1.dof, torch.device("cpu"), torch.zeros((num_envs, G1.dof)))
    assert state_on.settle_clip_start == orig_n

    # FlatTerrainMixedSampling.observe accepts optional mask and protects flat_sampler.critical.
    terr_ends = torch.tensor([60, 120], dtype=torch.int32)
    terr_ref = torch.zeros((120, G1.ref_width), dtype=torch.float32)
    terr_ref[:, 2] = 0.78
    terr_sampler = SourceBalancedCriticalSampling(terr_ref, terr_ends, num_envs)
    sampler.reset()
    mixed = FlatTerrainMixedSampling(
        sampler,
        terr_sampler,
        flat_clip_count=total_n,
        flat_total_frames=int(ends[-1].item()),
        terrain_prob_start=0.5,
    )
    mixed.observe(mixed_frames, all_failed, mask=mixed_clips < state_on.settle_clip_start)
    assert bool((sampler.critical[:16] == mixed_frames[:16]).all().item())
    assert bool((sampler.critical[16:] == -1).all().item())
