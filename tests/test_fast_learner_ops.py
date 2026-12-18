"""Unit tests for FastLearner lossless ops (L1/L2/L3/L4) and absence of disproven L4b."""

from __future__ import annotations

import pytest
import torch

from unilab.rl.algos.flash_sac.network import FlashSACDoubleCritic

import flashmimic.algorithms.fast_learner_ops as flo
from flashmimic.algorithms.vector_c51 import (
    EnsembleVectorCategoricalValue,
    vector_c51_critic_losses_with_per,
)


def test_fast_learner_defaults_on_and_l4b_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "FLASHMIMIC_FAST_LEARNER",
        "FLASHMIMIC_FREEZE_CRITIC_IN_ACTOR",
        "FLASHMIMIC_CRITIC_HALF_PREDICTOR",
        "FLASHMIMIC_FUSED_VECTOR_C51",
        "FLASHMIMIC_FUSED_LEARNER_STEPS",
    ):
        monkeypatch.delenv(var, raising=False)

    flags = flo.fast_learner_flags()
    assert flags == {
        "umbrella": True,
        "freeze_critic_in_actor": True,
        "critic_half_predictor": True,
        "fused_vector_c51": True,
        "fused_learner_steps": True,
    }
    assert flo.any_fast_learner_opt_enabled() is True

    # Disproven L4b (EnsembleBlockLinear) must remain omitted.
    assert not hasattr(flo, "SonicEnsembleBlockLinear")
    assert not hasattr(flo, "install_ensemble_block_linear")

    # Umbrella opt-out disables all sub-flags unless explicitly re-enabled.
    monkeypatch.setenv("FLASHMIMIC_FAST_LEARNER", "0")
    assert all(not v for v in flo.fast_learner_flags().values())
    monkeypatch.setenv("FLASHMIMIC_FUSED_VECTOR_C51", "1")
    assert flo.fused_vector_c51_enabled() is True
    assert flo.freeze_critic_in_actor_enabled() is False


def test_l2_half_predictor_matches_full_critic_forward() -> None:
    torch.manual_seed(3)
    critic = FlashSACDoubleCritic(
        num_blocks=2,
        input_dim=48 + 12,
        hidden_dim=64,
        num_bins=51,
        min_v=-5.0,
        max_v=15.0,
        num_qs=2,
        device="cpu",
    )
    critic.predictor = EnsembleVectorCategoricalValue(
        num_ensemble=2,
        hidden_dim=64,
        num_bins=51,
        min_v=-5.0,
        max_v=15.0,
        num_channels=4,
    )
    assert flo.can_use_half_predictor(critic)

    B = 10
    obs_2b = torch.randn(2 * B, 48)
    act_2b = torch.randn(2 * B, 12)

    critic.eval()
    _, full_info = critic(obs_2b, act_2b, training=False)
    full_lp_first_half = full_info["log_prob"][:, :B]

    trunk_2b = flo.critic_trunk_forward(critic, obs_2b, act_2b, training=False)
    post_first_half = critic.post_norm(trunk_2b[:, :B])
    half_lp = flo.vector_c51_head_log_probs_only(critic.predictor, post_first_half)
    torch.testing.assert_close(half_lp, full_lp_first_half, atol=1e-5, rtol=0.0)


@pytest.mark.cuda
def test_l3_triton_fused_vector_c51_forward_and_backward_parity() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA + Triton required for L3 fused Vector-C51 parity test")
    dev = torch.device("cuda:0")
    if not flo.can_use_fused_vector_c51(
        num_ensemble=2,
        num_bins=201,
        device=dev,
        q_aggregation="min",
        critic_target_reduction="mean",
    ):
        pytest.skip("Triton L3 fused Vector-C51 unavailable on this device")

    torch.manual_seed(17)
    E, B, K, M = 2, 64, 4, 201
    bounds = ((-5.0, 10.0), (-12.0, 12.0), (-8.0, 6.0), (-10.0, 6.0))
    channel_supports = torch.stack(
        [torch.linspace(lo, hi, M, device=dev, dtype=torch.float32) for lo, hi in bounds],
        dim=0,
    )
    next_lw = torch.randn(E, B, K, M, device=dev, dtype=torch.float32) * 0.5
    next_bias = torch.randn(E, K, M, device=dev, dtype=torch.float32) * 0.1
    pred_lw_ref = (torch.randn(E, B, K, M, device=dev, dtype=torch.float32) * 0.5).requires_grad_(True)
    pred_bias_ref = (torch.randn(E, K, M, device=dev, dtype=torch.float32) * 0.1).requires_grad_(True)
    pred_lw_fused = pred_lw_ref.detach().clone().requires_grad_(True)
    pred_bias_fused = pred_bias_ref.detach().clone().requires_grad_(True)

    vec_rewards = torch.randn(B, K, device=dev, dtype=torch.float32) * 0.5
    dones = torch.zeros(B, device=dev, dtype=torch.float32)
    truncated = torch.zeros(B, device=dev, dtype=torch.float32)
    dones[:4] = 1.0  # true terminals
    dones[4:8] = 1.0
    truncated[4:8] = 1.0  # timeout truncations
    vec_ent = torch.zeros(B, K, device=dev, dtype=torch.float32)
    vec_ent[:, 1] = -0.35 * torch.rand(B, device=dev)
    is_weights = torch.rand(B, device=dev, dtype=torch.float32) + 0.5
    is_weights = is_weights / is_weights.mean()

    # PyTorch reference
    next_lp_ref = torch.log_softmax(next_lw + next_bias.unsqueeze(1), dim=-1)
    next_q_ref = (next_lp_ref.exp() * channel_supports.view(1, 1, K, M)).sum(dim=-1)
    pred_lp_ref = torch.log_softmax(pred_lw_ref + pred_bias_ref.unsqueeze(1), dim=-1)
    loss_ref, per_ch_ref, prio_ref = vector_c51_critic_losses_with_per(
        next_q_values=next_q_ref,
        next_q_log_probs_full=next_lp_ref,
        channel_supports=channel_supports,
        vec_rewards=vec_rewards,
        dones=dones,
        truncated=truncated,
        vec_actor_entropy=vec_ent,
        pred_log_probs=pred_lp_ref,
        gamma=0.96,
        is_weights=is_weights,
        loss_reduction="mean",
    )
    loss_ref.backward()

    # Triton L3 fused op
    loss_fused, per_ch_fused, prio_fused = flo.fused_vector_c51_critic_losses(
        next_lw=next_lw,
        next_bias=next_bias,
        pred_lw=pred_lw_fused,
        pred_bias=pred_bias_fused,
        channel_supports=channel_supports,
        vec_rewards=vec_rewards,
        dones=dones,
        truncated=truncated,
        vec_actor_entropy=vec_ent,
        gamma=0.96,
        is_weights=is_weights,
        loss_reduction="mean",
    )
    loss_fused.backward()

    torch.testing.assert_close(loss_fused, loss_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(per_ch_fused, per_ch_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(prio_fused, prio_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(pred_lw_fused.grad, pred_lw_ref.grad, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(pred_bias_fused.grad, pred_bias_ref.grad, atol=1e-4, rtol=1e-4)


@pytest.mark.cuda
def test_l4c_table_lerp_and_row_renormalizer_parity() -> None:
    if not torch.cuda.is_available() or not flo._HAS_TRITON:
        pytest.skip("CUDA + Triton required for L4c Triton kernel parity test")

    torch.manual_seed(21)
    dev = torch.device("cuda:0")

    # SonicTableLerp parity vs eager torch.lerp_
    targets = [torch.randn(64, 128, device=dev), torch.randn(1024, device=dev)]
    sources = [torch.randn(64, 128, device=dev), torch.randn(1024, device=dev)]
    ref_targets = [t.clone() for t in targets]
    tau = torch.tensor(0.02, device=dev, dtype=torch.float32)

    lerp = flo.SonicTableLerp(targets, sources)
    lerp(tau)
    for rt, s in zip(ref_targets, sources, strict=True):
        rt.lerp_(s, 0.02)
    for t, rt in zip(targets, ref_targets, strict=True):
        torch.testing.assert_close(t, rt, atol=1e-6, rtol=0.0)

    # SonicRowRenormalizer parity vs eager UnitLinear.normalize_parameters()
    from flashmimic.algorithms.actors import build_resrms_actor

    actor_ref = build_resrms_actor(
        obs_dim=96, action_dim=12, device=dev, goal_dim=32, hidden_dim=64, num_blocks=2, hyperspherical_norm=True
    )
    actor_triton = build_resrms_actor(
        obs_dim=96, action_dim=12, device=dev, goal_dim=32, hidden_dim=64, num_blocks=2, hyperspherical_norm=True
    )
    with torch.no_grad():
        for p in actor_ref.parameters():
            p.mul_(2.3)
        actor_triton.load_state_dict(actor_ref.state_dict())

    actor_ref.normalize_parameters()
    renorm = flo.SonicRowRenormalizer(actor_triton)
    renorm()
    for (k1, v1), (k2, v2) in zip(
        actor_ref.state_dict().items(), actor_triton.state_dict().items(), strict=True
    ):
        assert k1 == k2
        torch.testing.assert_close(v2, v1, atol=1e-5, rtol=0.0)
