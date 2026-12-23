"""Unit tests for SimBaV2 ResRMS actor, hyperspherical norms, and builder resolution."""

from __future__ import annotations

import pytest
import torch

from flashmimic.algorithms.actors import (
    ResRMSSuperMimicActor,
    build_actor,
    build_resrms_actor,
    resolve_actor_builder,
)


def _make_tiny_actor(*, hyperspherical_norm: bool, temporal_smoothness_weight: float = 0.015):
    return build_resrms_actor(
        obs_dim=96,
        action_dim=12,
        device="cpu",
        goal_dim=32,
        hidden_dim=64,
        num_blocks=2,
        alpha_init=0.2,
        noise_zeta_mu=2.0,
        noise_zeta_max=16,
        goal_bottleneck=False,
        temporal_smoothness_weight=temporal_smoothness_weight,
        hyperspherical_norm=hyperspherical_norm,
        hs_eps=1e-6,
        hs_lerp_init=0.2,
    )


def test_simbav2_hyperspherical_actor_invariants_and_zero_bn() -> None:
    torch.manual_seed(0)
    actor = _make_tiny_actor(hyperspherical_norm=True)
    assert isinstance(actor, ResRMSSuperMimicActor)
    assert actor.hyperspherical_norm is True
    assert not any(
        isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d))
        for m in actor.modules()
    )

    # All UnitLinear weights must have unit row L2 norms after normalize_parameters().
    actor.normalize_parameters()
    for mod in actor.modules():
        if hasattr(mod, "w") and isinstance(mod.w, torch.nn.Linear):
            row_norms = torch.linalg.vector_norm(mod.w.weight.detach(), ord=2, dim=-1)
            torch.testing.assert_close(row_norms, torch.ones_like(row_norms), atol=1e-5, rtol=0.0)

    # Zero-BN guarantee: train mode and eval mode must produce bit-identical mean/std.
    x = torch.randn(16, 96)
    actor.train()
    mean_tr, std_tr = actor.get_mean_and_std(x, training=True)
    actor.eval()
    mean_ev, std_ev = actor.get_mean_and_std(x, training=False)
    torch.testing.assert_close(mean_tr, mean_ev, atol=0.0, rtol=0.0)
    torch.testing.assert_close(std_tr, std_ev, atol=0.0, rtol=0.0)

    # Encoded representation after each SimBaV2 residual block must lie on the unit hypersphere.
    with torch.no_grad():
        h = torch.nn.functional.silu(actor.in_norm(actor.in_proj(x)))
        h = h / torch.linalg.vector_norm(h, ord=2, dim=-1, keepdim=True).clamp_min(actor.hs_eps)
        for blk in actor.encoder:
            h = blk(h)
            norms = torch.linalg.vector_norm(h, ord=2, dim=-1)
            torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-5, rtol=0.0)


def test_actor_forward_and_forward_actor_update_smoothness_parity() -> None:
    torch.manual_seed(42)
    for hs in (True, False):
        actor = _make_tiny_actor(hyperspherical_norm=hs, temporal_smoothness_weight=0.02)
        obs = torch.randn(8, 96)
        next_obs = torch.randn(8, 96)

        _, info = actor(torch.cat((obs, next_obs), dim=0), training=True)
        ts_from_forward = info["aux_losses"]["temporal_smoothness"]

        actions_t, log_prob_t, aux = actor.forward_actor_update(obs, next_obs)
        assert actions_t.shape == (8, 12)
        assert log_prob_t.shape == (8,)
        assert torch.all(torch.isfinite(actions_t))
        assert torch.all(torch.abs(actions_t) <= 1.0 + 1e-6)
        torch.testing.assert_close(aux["temporal_smoothness"], ts_from_forward, atol=1e-6, rtol=0.0)

        # Backprop through policy action + log_prob + smoothness must produce finite gradients.
        loss = (actions_t.square().mean() + 0.01 * log_prob_t.mean() + aux["temporal_smoothness"])
        actor.zero_grad()
        loss.backward()
        grad_params = [p for p in actor.parameters() if p.requires_grad and p.grad is not None]
        assert len(grad_params) > 0
        for p in grad_params:
            assert torch.isfinite(p.grad).all()


def test_resolve_actor_builder_requires_exact_canonical_name() -> None:
    assert resolve_actor_builder("flashmimic.algorithms.actors:build_resrms_actor") is build_resrms_actor
    assert resolve_actor_builder("flashmimic.algorithms.actors:build_actor") is build_actor
    for retired in (
        ("flashmimic_" + "v2") + ".actors:build_resrms_actor",
        "legacy_pkg.supermimic_actor:build_resrms_actor",
        "legacy_pkg.supermimic_actor:build_actor",
        "build_resrms_actor",
        "flashmimic_typo.algorithms.actors:build_resrms_actor",
        "os:system",
    ):
        with pytest.raises(ValueError, match="Unsupported actor builder"):
            resolve_actor_builder(retired)
