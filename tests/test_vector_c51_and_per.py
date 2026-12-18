"""Unit tests for 4-channel Vector-C51 distributional critic and SIR-PER replay."""

from __future__ import annotations

import torch

from flashmimic.algorithms.c51_per import (
    C51PERConfig,
    C51PrioritizedSampler,
    gumbel_topk_resample,
    parse_c51_per_config,
)
from flashmimic.algorithms.vector_c51 import (
    DEFAULT_CHANNEL_TERMS,
    NUM_VECTOR_CHANNELS,
    EnsembleVectorCategoricalValue,
    build_reward_channel_matrix,
    compute_vector_categorical_td_target,
    vector_c51_critic_losses,
    vector_c51_critic_losses_with_per,
)


def test_reward_channel_matrix_is_exhaustive_partition() -> None:
    terms = [
        *DEFAULT_CHANNEL_TERMS["r_root"],
        *DEFAULT_CHANNEL_TERMS["r_body"],
        *DEFAULT_CHANNEL_TERMS["r_foot"],
        *DEFAULT_CHANNEL_TERMS["r_reg"],
        "residual_action_acc_l2",  # extra term must fall back to r_reg (ch 3)
    ]
    mat, assignment = build_reward_channel_matrix(terms)
    assert mat.shape == (len(terms), NUM_VECTOR_CHANNELS)
    # Every term maps to exactly one channel -> exact algebraic sum conservation.
    torch.testing.assert_close(mat.sum(dim=1), torch.ones(len(terms)))
    assert "residual_action_acc_l2" in assignment["r_reg"]

    raw_step_rewards = torch.randn(32, len(terms))
    vec = raw_step_rewards @ mat
    torch.testing.assert_close(vec.sum(dim=-1), raw_step_rewards.sum(dim=-1), atol=1e-5, rtol=0.0)


def test_ensemble_vector_c51_expectation_and_bellman_projection() -> None:
    torch.manual_seed(11)
    bounds = ((-5.0, 10.0), (-12.0, 12.0), (-8.0, 6.0), (-10.0, 6.0))
    head = EnsembleVectorCategoricalValue(
        num_ensemble=2,
        hidden_dim=32,
        num_bins=51,
        min_v=-5.0,
        max_v=15.0,
        num_channels=4,
        channel_v_bounds=bounds,
    )
    x = torch.randn(2, 16, 32)
    values, info = head(x)
    log_probs = info["log_prob"]
    assert values.shape == (2, 16, 4)
    assert log_probs.shape == (2, 16, 4, 51)

    probs = log_probs.exp()
    torch.testing.assert_close(probs.sum(dim=-1), torch.ones(2, 16, 4), atol=1e-5, rtol=0.0)
    expected_values = (probs * head.channel_supports.view(1, 1, 4, 51)).sum(dim=-1)
    torch.testing.assert_close(values, expected_values, atol=1e-5, rtol=0.0)

    # Bellman projection: probability mass sums to 1.0; terminal (done=1, trunc=0) collapses onto r.
    B = 16
    vec_rewards = torch.tensor([[1.2, -0.5, -0.3, -0.1]] * B, dtype=torch.float32)
    dones = torch.zeros(B)
    truncated = torch.zeros(B)
    dones[0] = 1.0  # true terminal: bootstrap = 0
    dones[1] = 1.0
    truncated[1] = 1.0  # timeout truncation: bootstrap = 1
    vec_ent = torch.zeros(B, 4)
    vec_ent[:, 1] = -0.25

    target_probs = compute_vector_categorical_td_target(
        channel_supports=head.channel_supports,
        target_log_probs=log_probs[0],
        vec_rewards=vec_rewards,
        dones=dones,
        truncated=truncated,
        vec_actor_entropy=vec_ent,
        gamma=0.96,
    )
    assert target_probs.shape == (B, 4, 51)
    torch.testing.assert_close(target_probs.sum(dim=-1), torch.ones(B, 4), atol=1e-5, rtol=0.0)
    assert bool((target_probs >= -1e-7).all())

    # True terminal row 0 must have expected value equal to vec_rewards[0] (all inside bounds).
    term_expected = (target_probs[0] * head.channel_supports).sum(dim=-1)
    torch.testing.assert_close(term_expected, vec_rewards[0], atol=2e-5, rtol=0.0)
    # Timeout row 1 must bootstrap and differ from pure immediate reward.
    trunc_expected = (target_probs[1] * head.channel_supports).sum(dim=-1)
    assert float((trunc_expected - vec_rewards[1]).detach().abs().max()) > 1e-3

    # Uniform IS weights == 1 must match non-PER vector_c51_critic_losses identically.
    pred_x = torch.randn(2, B, 32)
    _, pred_info = head(pred_x)
    pred_lp = pred_info["log_prob"]
    loss_ref, per_ch_ref = vector_c51_critic_losses(
        next_q_values=values,
        next_q_log_probs_full=log_probs,
        channel_supports=head.channel_supports,
        vec_rewards=vec_rewards,
        dones=dones,
        truncated=truncated,
        vec_actor_entropy=vec_ent,
        pred_log_probs=pred_lp,
        gamma=0.96,
    )
    ones_w = torch.ones(B)
    loss_per, per_ch_per, sample_prio = vector_c51_critic_losses_with_per(
        next_q_values=values,
        next_q_log_probs_full=log_probs,
        channel_supports=head.channel_supports,
        vec_rewards=vec_rewards,
        dones=dones,
        truncated=truncated,
        vec_actor_entropy=vec_ent,
        pred_log_probs=pred_lp,
        gamma=0.96,
        is_weights=ones_w,
    )
    torch.testing.assert_close(loss_per, loss_ref, atol=1e-5, rtol=0.0)
    torch.testing.assert_close(per_ch_per, per_ch_ref, atol=1e-5, rtol=0.0)
    assert sample_prio.shape == (B,)
    assert bool(torch.isfinite(sample_prio).all() and (sample_prio > 0).all())


def test_sir_per_dedup_is_weights_and_priority_writeback() -> None:
    cfg = parse_c51_per_config(
        {
            "enabled": True,
            "k_cand": 4,
            "alpha": 0.6,
            "beta_start": 0.4,
            "beta_end": 1.0,
            "beta_anneal_steps": 1000,
            "dedup_candidates": True,
        }
    )
    assert isinstance(cfg, C51PERConfig) and cfg.enabled

    sampler = C51PrioritizedSampler(
        capacity=512,
        batch_size=32,
        updates_per_step=1,
        cfg=cfg,
        device="cpu",
        seed=7,
        use_cudagraph=False,
    )
    # Check linear beta schedule.
    assert abs(sampler.beta_for_iteration(0) - 0.4) < 1e-7
    assert abs(sampler.beta_for_iteration(500) - 0.7) < 1e-7
    assert abs(sampler.beta_for_iteration(2000) - 1.0) < 1e-7
    sampler.update_beta_for_iteration(500)

    # Non-uniform priorities + duplicated candidates -> dedup must return 32 distinct indices.
    sampler.priorities.copy_(torch.linspace(0.1, 10.0, 512))
    unique_pool = torch.arange(0, 64, dtype=torch.int64)
    cand = torch.cat([unique_pool, unique_pool], dim=0)  # 128 candidates = 4 * 32 with 2x duplicates
    chosen = sampler.resample_candidates(cand)
    assert chosen.shape == (32,)
    assert int(torch.unique(chosen).numel()) == 32

    # IS weights must be finite, strictly positive, and normalized to mean 1.0.
    is_w = sampler.last_is_weights
    assert bool(torch.isfinite(is_w).all() and (is_w > 0).all())
    torch.testing.assert_close(is_w.mean(), torch.tensor(1.0), atol=1e-5, rtol=0.0)

    # Priority update must scatter finite values and safely replace NaN/Inf with running max.
    losses = torch.linspace(1.0, 5.0, 32)
    losses[0] = float("nan")
    losses[1] = float("inf")
    sampler.update_priorities(chosen, losses)
    updated = sampler.priorities.index_select(0, chosen)
    assert bool(torch.isfinite(updated).all())
    torch.testing.assert_close(updated[2:], losses[2:], atol=1e-5, rtol=0.0)

    # Higher-priority items must receive strictly higher empirical draw rate in gumbel_topk_resample.
    prio = torch.full((64,), 1.0)
    prio[:8] = 50.0
    cand_pool = torch.arange(64, dtype=torch.int64)
    gen = torch.Generator(device="cpu").manual_seed(99)
    beta_t = torch.tensor(0.5)
    high_hits = 0
    for _ in range(40):
        c, w, _ = gumbel_topk_resample(
            cand_pool, prio, sample_size=16, alpha=0.6, beta_tensor=beta_t, generator=gen
        )
        high_hits += int((c < 8).sum().item())
        torch.testing.assert_close(w.mean(), torch.tensor(1.0), atol=1e-5, rtol=0.0)
    # Random uniform expectation would be 40 * (16 * 8 / 64) = 80; prioritized must be >> 200.
    assert high_hits > 200
