"""CPU contract & parity tests for opt-in fast-preset controls and public YAML configs."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from flashmimic.algorithms.actors import build_resrms_actor
from flashmimic.algorithms.fast_learner_ops import SonicRowRenormalizer
from flashmimic.algorithms.flashsac_learner import SonicFlashSACLearner
from flashmimic.algorithms.vector_c51 import apply_vector_c51
from flashmimic.config import load_config
from flashmimic.engine.dynamic_physics import (
    apply_excitation_balance_to_sampler,
    parse_excitation_sampling_config,
)
from flashmimic.engine.motion import PrototypeCriticalSampling
from flashmimic.engine.runner import validate_training_config
from flashmimic.engine.schedule import eval_sampler_probs
from flashmimic.robots import G1

_ALL_PRESETS = (
    "configs/g1_default.yaml",
    "configs/g1_robust.yaml",
    "configs/g1_real.yaml",
    "configs/g1_terrain.yaml",
    "configs/g1_rtx5090_32gb.yaml",
    "configs/g1_rtx4090_24gb.yaml",
    "configs/g1_rtx4090_48gb.yaml",
    "configs/g1_l40s_45gb.yaml",
    "configs/t800_default.yaml",
    "configs/g1_rtx4090_10m.yaml",
    "configs/g1_rtx4090_15m.yaml",
    "configs/g1_h200_10m.yaml",
    "configs/g1_h200_15m.yaml",
    "configs/g1_h200_45m.yaml",
)


@pytest.mark.parametrize("cfg_path", _ALL_PRESETS)
def test_all_public_presets_validate_cleanly(cfg_path: str):
    cfg = load_config(cfg_path)
    resolved = validate_training_config(cfg)
    assert resolved.num_envs >= 1
    assert resolved.batch_size >= 1


@pytest.mark.parametrize(
    "cfg_path",
    ("configs/g1_default.yaml", "configs/g1_rtx4090_24gb.yaml", "configs/g1_rtx5090_32gb.yaml"),
)
def test_existing_presets_keep_fast_options_default_off(cfg_path: str):
    cfg = load_config(cfg_path)
    fm = cfg["flashmimic"]
    ap = cfg["algo"]["algo_params"]
    assert fm.get("wall_clock_schedules", False) is False
    assert fm.get("gpu_ref_cache_frames", 0) == 0
    assert ap.get("compact_replay", False) is False
    assert ap.get("critic_single_batch_bn", False) is False
    assert float(ap.get("critic_lr_scale", 1.0)) == pytest.approx(1.0)
    assert ap["actor_config"]["kwargs"].get("equivariant_mode", "output_avg") == "output_avg"


def _make_cpu_learner(*, with_vector_c51: bool = True, **overrides) -> SonicFlashSACLearner:
    kwargs = dict(
        obs_dim=32,
        action_dim=G1.dof,
        critic_obs_dim=32,
        device="cpu",
        use_amp=False,
        use_compile=False,
        actor_hidden_dim=32,
        critic_hidden_dim=64,
        actor_num_blocks=1,
        critic_num_blocks=1,
        num_atoms=21,
        n_step=3,
        learning_rate_init=1e-4,
        learning_rate_peak=4e-4,
        learning_rate_end=4e-5,
        learning_rate_warmup_steps=10,
        learning_rate_decay_steps=110,
        lr_cosine_power=1.25,
    )
    kwargs.update(overrides)
    learner = SonicFlashSACLearner(**kwargs)
    learner.robot_spec = G1
    if with_vector_c51:
        apply_vector_c51(
            learner,
            {
                "enabled": True,
                "vector_reward_channels": True,
                "num_channels": 4,
                "entropy_channel_weights": [0.0, 1.0, 0.0, 0.0],
                "channel_gammas": [0.985, 0.96, 0.96, 0.96],
                "channel_reward_scales": [0.48, 1.0, 1.0, 1.0],
                "channel_v_bounds": [[-5.0, 12.0], [-12.0, 12.0], [-8.0, 6.0], [-10.0, 6.0]],
                "loss_reduction": "mean",
            },
        )
    return learner


def test_critic_single_batch_bn_halves_critic_flops():
    torch.manual_seed(0)
    b = 16
    actions = torch.randn(b, G1.dof)
    vec_rewards = torch.randn(b, 4)
    next_obs = torch.randn(b, 32)
    dones = torch.zeros(b)
    truncated = torch.zeros(b)
    critic_obs = torch.randn(b, 32)
    critic_next_obs = torch.randn(b, 32)
    discount = torch.full((b, 4), 0.96)
    mid_obs = torch.zeros(b, 0, 32)
    mid_w = torch.zeros(b, 0, 4)

    flops = {}
    for single in (False, True):
        learner = _make_cpu_learner(critic_single_batch_bn=single)
        with FlopCounterMode(display=False) as fc:
            loss, _, _ = learner._vector_c51_n_step_critic_core(
                actions,
                vec_rewards,
                next_obs,
                dones,
                truncated,
                critic_obs,
                critic_next_obs,
                discount,
                mid_obs,
                mid_w,
                is_weights=None,
            )
            loss.backward()
        assert torch.isfinite(loss)
        flops[single] = fc.get_total_flops()
    assert flops[True] < 0.60 * flops[False]


def test_critic_lr_scale_and_wall_clock_schedules():
    learner = _make_cpu_learner(
        with_vector_c51=False,
        critic_lr_scale=1.28,
        gamma=0.96,
        learning_rate_warmup_steps=10,
        learning_rate_decay_steps=100,
        lr_cosine_power=1.0,
    )
    learner._reward_denominator_tensor = torch.tensor(1.58)
    learner.configure_gamma_ramp({"start_iteration": 50, "end_iteration": 100, "final_gamma": 0.98})
    learner.configure_target_entropy_anneal({"start": 20, "end": 80, "final": -12.0})

    # Critic LR scales cleanly relative to actor LR at every step.
    act_lr_10 = learner._lr_for_scheduler_step(learner.actor_scheduler, 10)
    crit_lr_10 = learner._lr_for_scheduler_step(learner.critic_scheduler, 10)
    assert crit_lr_10 == pytest.approx(1.28 * act_lr_10)

    # Wall-clock progress drives LR, entropy, and gamma_ramp cleanly to completion at p=1.0.
    learner.set_wall_clock_progress(0.5, total_updates=100, refresh_tensors=True)
    assert learner.critic_optimizer.param_groups[0]["lr"] == pytest.approx(
        learner._lr_for_scheduler_step(learner.critic_scheduler, 50.0)
    )
    assert learner.actor_optimizer.param_groups[0]["lr"] == pytest.approx(
        learner._lr_for_scheduler_step(learner.actor_scheduler, 50.0)
    )
    assert float(learner._discount_scalars[1].item()) == pytest.approx(0.96)

    learner.set_wall_clock_progress(1.0, total_updates=100, refresh_tensors=True)
    assert learner.actor_optimizer.param_groups[0]["lr"] == pytest.approx(4e-5)
    assert learner.critic_optimizer.param_groups[0]["lr"] == pytest.approx(1.28 * 4e-5)
    assert float(learner._target_entropy_tensor.item()) == pytest.approx(-12.0)
    assert float(learner._discount_scalars[1].item()) == pytest.approx(0.98)


@pytest.mark.parametrize("mode", ("fast_10m", "fast_10m_v2", "sprint_air_10m"))
def test_fast_sampler_schedule_modes(mode: str):
    p0_core, p0_crit = eval_sampler_probs(mode, 0.0)
    p1_core, p1_crit = eval_sampler_probs(mode, 1.0)
    assert p0_core == pytest.approx(1.0)
    assert p0_crit == pytest.approx(0.0)
    assert p1_core == pytest.approx(0.0)
    assert 0.15 <= p1_crit <= 0.25


def test_pure_physics_aerial_inversion_and_two_stage_anneal(tmp_path: Path):
    # Synthetic 40-clip reference table: clips 0..38 upright across speeds/heights, clip 39 airborne inverted.
    n_bodies = len(G1.bodies)
    cols = 13 * n_bodies + 2 * G1.dof
    frames_per_clip = 50
    n_clips = 40
    ref = torch.zeros((n_clips * frames_per_clip, cols), dtype=torch.float32)
    roles = G1.body_role_indices
    fl_z = 13 * int(roles[3]) + 2
    fr_z = 13 * int(roles[4]) + 2
    # Upright standing quaternion [w=1, x=0, y=0, z=0] at cols 3..6 -> r22 = +1.0
    ref[:, 2] = 0.78
    ref[:, 3] = 1.0
    ref[:, fl_z] = 0.05
    ref[:, fr_z] = 0.05
    # Spread grounded clips across speed/height cells so natural inverted mass stays well below 0.07.
    for i in range(n_clips - 1):
        sl = slice(i * frames_per_clip, (i + 1) * frames_per_clip)
        ref[sl, 2] = 0.50 + 0.08 * (i % 7)
        ref[sl, 7] = 0.55 * (i % 6)
    # Clip 39 airborne inverted segment: quat [w=0, x=1, y=0, z=0] -> r22 = -1.0, root_z=1.1, foot_z=0.5
    c_inv = slice((n_clips - 1) * frames_per_clip + 10, (n_clips - 1) * frames_per_clip + 40)
    ref[c_inv, 2] = 1.1
    ref[c_inv, 3] = 0.0
    ref[c_inv, 4] = 1.0
    ref[c_inv, fl_z] = 0.5
    ref[c_inv, fr_z] = 0.5
    ends = torch.tensor([(i + 1) * frames_per_clip for i in range(n_clips)], dtype=torch.long)

    core_path = tmp_path / "core.json"
    core_path.write_text(
        json.dumps({"eligible": list(range(n_clips)), "core": [0, 1]}), encoding="utf-8"
    )
    sampler = PrototypeCriticalSampling(
        ref,
        ends,
        core_path,
        num_envs=8,
        rewind=(15, 60),
        schedule_mode="sprint_air_10m",
        fail_prior=0.05,
        visit_prior=1.0,
        base_rewind=70,
        fail_decay=0.992,
    )
    assert sampler.fail_mix == pytest.approx(0.65)
    assert (sampler.rewind_min, sampler.rewind_max) == (15, 60)

    exc_cfg = parse_excitation_sampling_config(
        {
            "enabled": True,
            "blend_with_2d": 0.70,
            "late_anneal_start_frac": 0.76,
            "late_anneal_end_frac": 0.97,
            "propagate_t3_to_clip": True,
            "split_inverted_tier": True,
            "inverted_root_z_min": 0.70,
            "inverted_foot_z_min": 0.30,
            "inverted_tier_floor": 0.26,
            "inverted_tier_floor_post_blend": True,
            "inverted_tier_floor_late": 0.07,
            "inverted_tier_uniform_blend": 0.20,
        }
    )
    assert exc_cfg is not None
    audit = apply_excitation_balance_to_sampler(sampler, ref, G1, exc_cfg)
    assert "tier4_inverted_airborne" in audit["tiers"]

    c_inv_mask = sampler.ids == (n_clips - 1)
    mass_early = float(sampler.balance[c_inv_mask].sum().item())
    sampler.set_schedule(0.99)
    mass_late = float(sampler.balance[c_inv_mask].sum().item())
    assert mass_early == pytest.approx(0.26, abs=1e-4)
    assert mass_late == pytest.approx(0.07, abs=1e-4)

    # Verify fail_decay moves failure counts back toward prior on refresh.
    sampler.fail.fill_(10.0)
    sampler.refresh()
    assert float(sampler.fail.mean().item()) < 10.0


def test_row_renormalizer_cpu_skip_flag():
    actor = build_resrms_actor(
        obs_dim=G1.actor_dim,
        action_dim=G1.dof,
        goal_dim=G1.goal_dim,
        hidden_dim=64,
        num_blocks=1,
        hyperspherical_norm=True,
        exact_reflection_equivariance=True,
        equivariant_mode="paired_1x",
        device="cpu",
    )
    with torch.no_grad():
        for p in actor.parameters():
            p.mul_(1.5)
    before = copy.deepcopy(actor.state_dict())
    renorm = SonicRowRenormalizer(actor)

    renorm(skip_flag=torch.tensor(True))
    for k, v in before.items():
        assert torch.equal(actor.state_dict()[k], v)

    renorm(skip_flag=torch.tensor(False))
    ref_actor = copy.deepcopy(actor)
    ref_actor.load_state_dict(before)
    ref_actor.normalize_parameters()
    torch.testing.assert_close(actor.state_dict(), ref_actor.state_dict())
