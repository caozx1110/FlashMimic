"""CPU contract and regression tests for opt-in Z2 equivariant critic, batched Muon, and critic time_left.

Covers:
  - Batched HybridMuonAdamW optimizer (5-step BF16 Newton-Schulz spectrum, exact hidden-weight
    partitioning excluding norms/heads/embeddings, wall-clock proportional LR scaling,
    load_state_dict stale-momentum clearing, and real public update_critic NaN-gradient guarding
    across one-step & three-step Vector-C51, apply_to in {"critic", "both"}, and both host-CPU
    and simulated device-gate modes).
  - Exact Z2 reflection-equivariant PairedEquivDoubleCritic (Q(Ms, Ma) == Q(s, a) < 1e-5 in both
    training=True and training=False, d_action equivariance, row-renormalizer invariance, ~2x FLOP
    reduction) and FrozenEmbed / SplitStateActionEmbedder exact d_action & d_weight parity.
  - Asymmetric Critic-only time_left (2044D) preserving the exact 1749D Actor & ONNX contract,
    ReplayMirrorTransform involution, and G1 compact replay deduplication.
  - Strict default-off isolation on all standard presets alongside contract verification of the
    four upgraded 10-15 minute fast presets.
"""

from __future__ import annotations

import copy

import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from flashmimic.algorithms.actors import build_resrms_actor
from flashmimic.algorithms.equiv_critic import (
    PairedEquivDoubleCritic,
    SplitFirstLayerDoubleCritic,
    apply_critic_split_first_layer,
    apply_equivariant_critic,
    resolve_critic_reflection_tables,
)
from flashmimic.algorithms.fast_learner_ops import SonicRowRenormalizer
from flashmimic.algorithms.flashsac_learner import SonicFlashSACLearner
from flashmimic.algorithms.mirror import ReplayMirrorTransform
from flashmimic.algorithms.muon import (
    HybridMuonAdamW,
    apply_muon_optimizer,
    newton_schulz_orthogonalize,
    partition_muon_parameters,
)
from flashmimic.algorithms.replay import InProcessDeviceReplayBuffer, build_replay_batch_transform
from flashmimic.algorithms.vector_c51 import apply_vector_c51
from flashmimic.config import apply_overlay_sections, load_config
from flashmimic.engine.runner import validate_training_config
from flashmimic.robots import G1


# ---------------------------------------------------------------------------
# Batched HybridMuonAdamW Optimizer
# ---------------------------------------------------------------------------


def test_muon_newton_schulz_spectrum_2d_and_3d():
    torch.manual_seed(0)
    for shape in ((64, 128), (128, 64), (2, 128, 64), (2, 64, 128)):
        g = torch.randn(shape, dtype=torch.float32)
        orth = newton_schulz_orthogonalize(g, steps=5)
        assert orth.shape == g.shape
        assert orth.dtype == torch.float32
        assert torch.isfinite(orth).all()
        svals = torch.linalg.svdvals(orth)
        assert float(svals.min()) > 0.45
        assert float(svals.max()) < 1.35


def test_muon_partitions_actor_and_critic_cleanly():
    actor = build_resrms_actor(
        obs_dim=G1.actor_dim,
        action_dim=G1.dof,
        goal_dim=G1.goal_dim,
        hidden_dim=64,
        num_blocks=2,
        hyperspherical_norm=True,
        exact_reflection_equivariance=True,
        equivariant_mode="paired_1x",
        device="cpu",
    )
    m_p, a_p, m_names = partition_muon_parameters(actor, role="actor")
    assert len(m_p) == 4  # 2 blocks x (fc1, fc2)
    assert all("encoder." in n and ".fc" in n for n in m_names)
    assert len(m_p) + len(a_p) == sum(1 for p in actor.parameters() if p.requires_grad)

    # Critic (paired_1x): must ONLY select encoder w1/w2 (3D), never BatchNorm (2D) or heads.
    cfg = load_config("configs/g1_default.yaml")
    c_perm, c_sign, a_perm, a_sign = resolve_critic_reflection_tables(
        cfg["algo"], critic_obs_dim=2043, action_dim=G1.dof, spec=G1
    )
    critic = PairedEquivDoubleCritic(
        num_blocks=2,
        obs_perm=c_perm,
        obs_sign=c_sign,
        act_perm=a_perm,
        act_sign=a_sign,
        hidden_dim=64,
        expansion=2,
        num_bins=21,
        min_v=-5.0,
        max_v=10.0,
        device="cpu",
    )
    cm_p, ca_p, cm_names = partition_muon_parameters(critic, role="critic")
    assert len(cm_p) == 4  # 2 blocks x (w1, w2)
    assert all(p.ndim == 3 for p in cm_p)
    assert all("norm" not in n and "embedder" not in n and "predictor" not in n for n in cm_names)
    assert len(cm_p) + len(ca_p) == sum(1 for p in critic.parameters() if p.requires_grad)


def test_muon_learner_integration_finite_gate_and_lr_schedule():
    torch.manual_seed(42)
    learner = SonicFlashSACLearner(
        obs_dim=G1.actor_dim,
        action_dim=G1.dof,
        critic_obs_dim=32,
        device="cpu",
        use_amp=False,
        use_compile=False,
        actor_config={
            "builder": "flashmimic.algorithms.actors:build_resrms_actor",
            "kwargs": {
                "goal_dim": G1.goal_dim,
                "hidden_dim": 64,
                "num_blocks": 2,
                "hyperspherical_norm": True,
                "exact_reflection_equivariance": True,
                "equivariant_mode": "paired_1x",
            },
        },
        critic_hidden_dim=64,
        critic_num_blocks=2,
        num_atoms=21,
        n_step=3,
        learning_rate_init=1e-4,
        learning_rate_peak=1e-3,
        learning_rate_end=1e-5,
        learning_rate_warmup_steps=5,
        learning_rate_decay_steps=50,
    )
    learner.robot_spec = G1
    apply_vector_c51(
        learner,
        {
            "enabled": True,
            "num_channels": 4,
            "entropy_channel_weights": [0.0, 1.0, 0.0, 0.0],
            "channel_v_bounds": [[-5.0, 10.0], [-12.0, 12.0], [-8.0, 6.0], [-10.0, 6.0]],
        },
    )
    muon_cfg = apply_muon_optimizer(
        learner, {"enabled": True, "lr": 0.02, "momentum": 0.95, "compile_ns": False}
    )
    assert muon_cfg is not None
    assert isinstance(learner.actor_optimizer, HybridMuonAdamW)
    assert isinstance(learner.critic_optimizer, HybridMuonAdamW)
    assert learner.actor_optimizer.ns_compiled is False

    # Wall-clock progress updates BOTH Adam and Muon param_group LRs proportionally.
    learner.set_wall_clock_progress(0.5, total_updates=50, refresh_tensors=True)
    m_lr = learner.actor_optimizer.param_groups[0]["lr"]
    a_lr = learner.actor_optimizer.param_groups[1]["lr"]
    assert m_lr == pytest.approx(20.0 * a_lr, rel=1e-5)

    # found_inf gate skips Muon & Adam updates cleanly when found_inf == 1.
    opt = learner.actor_optimizer
    before = [p.detach().clone() for p in learner.actor.parameters()]
    for p in learner.actor.parameters():
        p.grad = torch.ones_like(p)
    opt.found_inf = torch.tensor(1.0)
    opt.step()
    for p, b in zip(learner.actor.parameters(), before, strict=True):
        assert torch.equal(p, b)

    # When found_inf == 0, parameters update cleanly and state_dict roundtrips.
    opt.found_inf = torch.tensor(0.0)
    opt.stage_lr_tensor(torch.tensor(5e-4))
    opt.step()
    assert any(not torch.equal(p, b) for p, b in zip(learner.actor.parameters(), before, strict=True))
    opt.clear_staged_lr()
    sd = copy.deepcopy(opt.state_dict())
    opt.load_state_dict(sd)


def test_muon_load_state_dict_clears_stale_momentum():
    """Loading an empty/initial snapshot MUST clear later momentum entries cleanly."""
    torch.manual_seed(771)
    w1 = torch.nn.Parameter(torch.randn(16, 24))
    b1 = torch.nn.Parameter(torch.randn(16))
    w2 = torch.nn.Parameter(w1.detach().clone())
    b2 = torch.nn.Parameter(b1.detach().clone())

    opt1 = HybridMuonAdamW(
        muon_params=[w1],
        adam_params=[b1],
        muon_lr=0.02,
        adam_lr=1e-3,
        fused_adam=False,
        capturable=False,
        compile_ns=False,
    )
    opt2 = HybridMuonAdamW(
        muon_params=[w2],
        adam_params=[b2],
        muon_lr=0.02,
        adam_lr=1e-3,
        fused_adam=False,
        capturable=False,
        compile_ns=False,
    )

    init_snap = copy.deepcopy(opt1.state_dict())
    opt1.stage_lr_tensor(torch.tensor(0.0))
    w1.grad = torch.randn_like(w1)
    b1.grad = torch.randn_like(b1)
    opt1.step()
    assert w1 in opt1.state
    opt1.clear_staged_lr()

    opt1.load_state_dict(init_snap)
    assert w1 not in opt1.state

    g_w = torch.randn_like(w1)
    g_b = torch.randn_like(b1)
    w1.grad, b1.grad = g_w.clone(), g_b.clone()
    w2.grad, b2.grad = g_w.clone(), g_b.clone()
    opt1.step()
    opt2.step()
    assert float((w1 - w2).abs().max().item()) == 0.0
    assert float((b1 - b2).abs().max().item()) == 0.0


def _make_critic_batch(batch_size: int, obs_dim: int, critic_dim: int, action_dim: int, n_step: int):
    batch: dict[str, torch.Tensor] = {
        "obs": torch.randn(batch_size, obs_dim),
        "next_obs": torch.randn(batch_size, obs_dim),
        "critic": torch.randn(batch_size, critic_dim),
        "next_critic": torch.randn(batch_size, critic_dim),
        "actions": torch.randn(batch_size, action_dim),
        "rewards": torch.randn(batch_size),
        "dones": torch.zeros(batch_size),
        "truncated": torch.zeros(batch_size),
    }
    if n_step > 1:
        batch["nstep_rewards"] = torch.randn(batch_size, n_step)
        batch["nstep_vec_rewards"] = torch.randn(batch_size, n_step, 4)
        batch["nstep_dones"] = torch.zeros(batch_size)
        batch["nstep_truncated"] = torch.zeros(batch_size)
        batch["nstep_next_obs"] = torch.randn(batch_size, obs_dim)
        batch["nstep_next_critic"] = torch.randn(batch_size, critic_dim)
        batch["nstep_active"] = torch.ones(batch_size, n_step)
        batch["nstep_mid_obs"] = torch.randn(batch_size, (n_step - 1) * obs_dim)
    return batch


def _snapshot_optimizer_tensors(opt: HybridMuonAdamW) -> dict[int, dict[str, torch.Tensor]]:
    snap: dict[int, dict[str, torch.Tensor]] = {}
    for p, st in opt.state.items():
        snap[id(p)] = {k: v.detach().clone() for k, v in st.items() if isinstance(v, torch.Tensor)}
    return snap


@pytest.mark.parametrize("n_step", (1, 3))
@pytest.mark.parametrize("apply_to", ("critic", "both"))
@pytest.mark.parametrize("gate_mode", ("host_cpu", "simulated_device_gate"))
def test_update_critic_muon_nan_grad_skips_step_momentum_and_projection(
    n_step: int,
    apply_to: str,
    gate_mode: str,
):
    """Real public update_critic(batch, read_metrics=False) regression across 1-step & 3-step Vector-C51.

    Injecting a single NaN into a Muon matrix gradient via a backward hook while keeping the loss
    finite MUST reject the critic step, skip critic.normalize_parameters(), and leave both all
    critic parameters and all optimizer momentum/Adam states bitwise unchanged and finite — on both
    native host-CPU checks and the simulated device gate.
    """
    torch.manual_seed(17)
    batch_size, obs_dim, critic_dim, action_dim = 8, 32, 32, G1.dof
    learner = SonicFlashSACLearner(
        obs_dim=obs_dim,
        action_dim=action_dim,
        critic_obs_dim=critic_dim,
        device="cpu",
        use_amp=False,
        use_compile=False,
        actor_hidden_dim=32,
        critic_hidden_dim=32,
        actor_num_blocks=1,
        critic_num_blocks=1,
        num_atoms=11,
        n_step=n_step,
        learning_rate_init=1e-3,
        learning_rate_peak=1e-3,
        learning_rate_end=1e-4,
        learning_rate_warmup_steps=1,
        learning_rate_decay_steps=50,
    )
    learner.robot_spec = G1
    if n_step > 1:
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
    apply_muon_optimizer(
        learner,
        {"enabled": True, "apply_to": apply_to, "lr": 0.02, "weight_decay": 0.0, "compile_ns": False},
    )
    assert isinstance(learner.critic_optimizer, HybridMuonAdamW)

    if gate_mode == "simulated_device_gate":
        learner._device_type = "cuda"
        learner._host_finite_checks = False
        learner._gradient_sync = None
        learner._optimizer_found_inf = torch.zeros((), dtype=torch.float32)
        learner._optimizer_grad_scale = torch.ones((), dtype=torch.float32)
        learner._critic_update_finite = torch.ones((), dtype=torch.float32)
    else:
        assert learner._host_finite_checks is True
        assert learner._device_type == "cpu"

    batch = _make_critic_batch(batch_size, obs_dim, critic_dim, action_dim, n_step)
    muon_p0 = learner.critic_optimizer.param_groups[0]["params"][0]

    def _inject_nan_grad(grad: torch.Tensor) -> torch.Tensor:
        out = grad.clone()
        out.view(-1)[0] = float("nan")
        return out

    # Phase 1: Unmodified initial weights + injected NaN gradient -> ZERO change (including norm skip).
    params_before_1 = [p.detach().clone() for p in learner.critic.parameters()]
    state_before_1 = _snapshot_optimizer_tensors(learner.critic_optimizer)
    hook = muon_p0.register_hook(_inject_nan_grad)
    try:
        learner.update_critic(batch, read_metrics=False)
    finally:
        hook.remove()

    assert learner._pending_cycle_critic_metric_values is not None
    assert torch.isfinite(learner._pending_cycle_critic_metric_values[0])
    assert float(learner._optimizer_found_inf.item()) == 1.0
    assert float(learner._critic_update_finite.item()) == 0.0
    for p, prev in zip(learner.critic.parameters(), params_before_1, strict=True):
        assert torch.isfinite(p).all()
        assert torch.equal(p, prev)
    assert _snapshot_optimizer_tensors(learner.critic_optimizer) == state_before_1

    # Phase 2: Clean finite step -> updates weights and populates finite Muon momentum.
    learner.update_critic(batch, read_metrics=False)
    assert float(learner._optimizer_found_inf.item()) == 0.0
    assert float(learner._critic_update_finite.item()) == 1.0
    assert muon_p0 in learner.critic_optimizer.state
    assert torch.isfinite(learner.critic_optimizer.state[muon_p0]["momentum_buffer"]).all()
    assert any(not torch.equal(p, prev) for p, prev in zip(learner.critic.parameters(), params_before_1, strict=True))

    # Phase 3: Populated momentum + injected NaN gradient -> weights AND momentum bitwise preserved.
    params_before_3 = [p.detach().clone() for p in learner.critic.parameters()]
    state_before_3 = _snapshot_optimizer_tensors(learner.critic_optimizer)
    hook = muon_p0.register_hook(_inject_nan_grad)
    try:
        learner.update_critic(batch, read_metrics=False)
    finally:
        hook.remove()

    assert float(learner._optimizer_found_inf.item()) == 1.0
    assert float(learner._critic_update_finite.item()) == 0.0
    for p, prev in zip(learner.critic.parameters(), params_before_3, strict=True):
        assert torch.isfinite(p).all()
        assert torch.equal(p, prev)
    state_after_3 = _snapshot_optimizer_tensors(learner.critic_optimizer)
    assert set(state_after_3.keys()) == set(state_before_3.keys())
    for pid, before_map in state_before_3.items():
        after_map = state_after_3[pid]
        assert set(after_map.keys()) == set(before_map.keys())
        for k, v_prev in before_map.items():
            assert torch.isfinite(after_map[k]).all()
            assert torch.equal(after_map[k], v_prev)


# ---------------------------------------------------------------------------
# Z2 Equivariant Critic & FrozenEmbed First-Layer d_state Pruning
# ---------------------------------------------------------------------------


def test_split_first_layer_exact_grad_parity_and_d_state_prune():
    torch.manual_seed(7)
    learner_dense = SonicFlashSACLearner(
        obs_dim=32,
        action_dim=G1.dof,
        critic_obs_dim=64,
        device="cpu",
        use_amp=False,
        use_compile=False,
        actor_hidden_dim=32,
        critic_hidden_dim=64,
        actor_num_blocks=1,
        critic_num_blocks=1,
        num_atoms=21,
    )
    learner_split = copy.deepcopy(learner_dense)
    apply_critic_split_first_layer(learner_split)
    assert isinstance(learner_split.critic, SplitFirstLayerDoubleCritic)

    s = torch.randn(16, 64, requires_grad=False)
    a_dense = torch.randn(16, G1.dof, requires_grad=True)
    a_split = a_dense.detach().clone().requires_grad_(True)

    # Eval / actor-update mode: exact Q forward & d_action parity.
    q_d, _ = learner_dense.critic(s, a_dense, training=False)
    q_s, _ = learner_split.critic(s, a_split, training=False)
    torch.testing.assert_close(q_s, q_d, atol=1e-5, rtol=1e-5)
    q_d.sum().backward()
    q_s.sum().backward()
    torch.testing.assert_close(a_split.grad, a_dense.grad, atol=1e-5, rtol=1e-5)

    # Critic-update mode (training=True): exact Q forward & d_weight parity.
    learner_dense.critic.zero_grad()
    learner_split.critic.zero_grad()
    a_det = a_dense.detach()
    q_dt, _ = learner_dense.critic(s, a_det, training=True)
    q_st, _ = learner_split.critic(s, a_det, training=True)
    torch.testing.assert_close(q_st, q_dt, atol=1e-5, rtol=1e-5)
    q_dt.sum().backward()
    q_st.sum().backward()
    torch.testing.assert_close(
        learner_split.critic.embedder.w.weight.grad,
        learner_dense.critic.embedder.w.weight.grad,
        atol=1e-5,
        rtol=1e-5,
    )

    # FLOP reduction in actor backward when critic_obs_dim is large (2043 vs 29).
    learner_big_d = SonicFlashSACLearner(
        obs_dim=32,
        action_dim=G1.dof,
        critic_obs_dim=2043,
        device="cpu",
        use_amp=False,
        use_compile=False,
        actor_hidden_dim=32,
        critic_hidden_dim=128,
        actor_num_blocks=1,
        critic_num_blocks=1,
        num_atoms=21,
    )
    learner_big_s = copy.deepcopy(learner_big_d)
    apply_critic_split_first_layer(learner_big_s)
    for p in learner_big_d.critic.parameters():
        p.requires_grad_(False)
    for p in learner_big_s.critic.parameters():
        p.requires_grad_(False)
    sb = torch.randn(32, 2043)
    ab1 = torch.randn(32, G1.dof, requires_grad=True)
    ab2 = ab1.detach().clone().requires_grad_(True)
    with FlopCounterMode(display=False) as fc_d:
        learner_big_d.critic(sb, ab1, training=False)[0].sum().backward()
    with FlopCounterMode(display=False) as fc_s:
        learner_big_s.critic(sb, ab2, training=False)[0].sum().backward()
    torch.testing.assert_close(ab2.grad, ab1.grad, atol=1e-5, rtol=1e-5)
    assert fc_s.get_total_flops() < fc_d.get_total_flops()


@pytest.mark.parametrize(
    ("cfg_path", "critic_dim"),
    (("configs/g1_default.yaml", 2043), ("configs/g1_h200_10m.yaml", 2044)),
)
def test_paired_equiv_critic_invariance_flops_and_vector_c51(cfg_path: str, critic_dim: int):
    torch.manual_seed(13)
    cfg = load_config(cfg_path)
    c_perm, c_sign, a_perm, a_sign = resolve_critic_reflection_tables(
        cfg["algo"], critic_obs_dim=critic_dim, action_dim=G1.dof, spec=G1
    )
    c_perm_t = torch.tensor(c_perm, dtype=torch.long)
    c_sign_t = torch.tensor(c_sign, dtype=torch.float32)
    a_perm_t = torch.tensor(a_perm, dtype=torch.long)
    a_sign_t = torch.tensor(a_sign, dtype=torch.float32)

    learner_eq = SonicFlashSACLearner(
        obs_dim=32,
        action_dim=G1.dof,
        critic_obs_dim=critic_dim,
        device="cpu",
        use_amp=False,
        use_compile=False,
        actor_hidden_dim=32,
        critic_hidden_dim=128,
        actor_num_blocks=1,
        critic_num_blocks=2,
        num_atoms=21,
    )
    learner_eq.robot_spec = G1
    apply_equivariant_critic(
        learner_eq,
        mode="paired_1x",
        expansion=2,
        obs_perm=c_perm,
        obs_sign=c_sign,
        act_perm=a_perm,
        act_sign=a_sign,
    )
    apply_vector_c51(
        learner_eq,
        {
            "enabled": True,
            "num_channels": 4,
            "entropy_channel_weights": [0.0, 1.0, 0.0, 0.0],
            "channel_v_bounds": [[-5.0, 10.0], [-12.0, 12.0], [-8.0, 6.0], [-10.0, 6.0]],
        },
    )
    critic = learner_eq.critic
    assert isinstance(critic, PairedEquivDoubleCritic)
    assert critic.predictor.logit_w.weight.shape == (2, 4 * 21, 64)

    s = torch.randn(32, critic_dim)
    a = torch.randn(32, G1.dof)
    sm = s.index_select(-1, c_perm_t) * c_sign_t
    am = a.index_select(-1, a_perm_t) * a_sign_t

    # Exact Z2 invariance in BOTH training=True and training=False.
    for training in (True, False):
        q, info = critic(s, a, training=training)
        qm, infom = critic(sm, am, training=training)
        assert float((q - qm).detach().abs().max()) < 1e-5
        assert float((info["log_prob"] - infom["log_prob"]).detach().abs().max()) < 1e-5

    # Exact Z2 equivariance of d_action gradient.
    a1 = a.clone().requires_grad_(True)
    a2 = am.clone().requires_grad_(True)
    critic(s, a1, training=False)[0].sum().backward()
    critic(sm, a2, training=False)[0].sum().backward()
    assert float((a2.grad - a1.grad.index_select(-1, a_perm_t) * a_sign_t).abs().max()) < 1e-5

    # SonicRowRenormalizer preserves Z2 invariance.
    with torch.no_grad():
        for p in critic.parameters():
            p.mul_(1.3)
    SonicRowRenormalizer(critic)()
    q_post, _ = critic(s, a, training=False)
    qm_post, _ = critic(sm, am, training=False)
    assert float((q_post - qm_post).detach().abs().max()) < 1e-5

    # ~2x FLOP reduction vs dense critic.
    learner_dense = SonicFlashSACLearner(
        obs_dim=32,
        action_dim=G1.dof,
        critic_obs_dim=critic_dim,
        device="cpu",
        use_amp=False,
        use_compile=False,
        actor_hidden_dim=32,
        critic_hidden_dim=128,
        actor_num_blocks=1,
        critic_num_blocks=2,
        num_atoms=21,
    )
    learner_dense.robot_spec = G1
    from flashmimic.algorithms.value_heads import apply_critic_expansion

    apply_critic_expansion(learner_dense, 2)
    apply_vector_c51(
        learner_dense,
        {
            "enabled": True,
            "num_channels": 4,
            "entropy_channel_weights": [0.0, 1.0, 0.0, 0.0],
            "channel_v_bounds": [[-5.0, 10.0], [-12.0, 12.0], [-8.0, 6.0], [-10.0, 6.0]],
        },
    )
    with FlopCounterMode(display=False) as fc_d:
        learner_dense.critic(s, a, training=True)
    with FlopCounterMode(display=False) as fc_eq:
        critic(s, a, training=True)
    assert fc_eq.get_total_flops() / fc_d.get_total_flops() < 0.55


# ---------------------------------------------------------------------------
# Asymmetric Critic time_left (2044D) & G1 Compact Replay Deduplication
# ---------------------------------------------------------------------------


def test_asymmetric_critic_time_left_config_mirror_and_g1_dedup():
    base = load_config("configs/g1_default.yaml")
    patched = apply_overlay_sections(
        copy.deepcopy(base),
        {"flashmimic": {"critic_time_left_scale": 2.0}},
    )
    resolved = validate_training_config(patched)
    # Actor observation dimension MUST remain strictly 1749 (ONNX contract untouched).
    assert resolved.actor_dim == 1749
    # Critic grows by exactly +1 scalar time_left feature -> 2044.
    assert resolved.critic_dim == 2044
    assert resolved.is_runnable or "replay_batch_transform" not in str(resolved.runnable_missing_fields)

    rbt = resolved.raw_config["algo"]["algo_params"]["replay_batch_transform"]
    tx = build_replay_batch_transform(rbt)
    assert isinstance(tx, ReplayMirrorTransform)
    assert len(tx._maps["actor"][0]) == 1749
    assert len(tx._maps["critic"][0]) == 2044
    # Scalar time_left is Z2 self-even (index 2043 maps to itself with sign +1).
    assert tx._maps["critic"][0][2043] == 2043
    assert tx._maps["critic"][1][2043] == pytest.approx(1.0)

    # Compact replay keeps G1 deduplication ON for critic_dim == 2044 (+1 col, not +1021 cols).
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        rb = InProcessDeviceReplayBuffer(
            capacity=16,
            num_envs=4,
            obs_dim=1749,
            action_dim=29,
            critic_dim=2044,
            sample_count=8,
            batch_size=8,
            device="cpu",
            storage_dtype="float16",
            n_step=3,
            vec_reward_dim=4,
            compact_replay=True,
        )
        assert rb._dedup_g1 is True
        assert rb._critic_store_dim == 2044 - 1020
        assert rb._storage_width == 1749 + (2044 - 1020) + 29

    # Non-positive critic_time_left_scale must fail fast at config validation.
    bad = apply_overlay_sections(
        copy.deepcopy(base),
        {"flashmimic": {"critic_time_left_scale": 0.0}},
    )
    with pytest.raises(ValueError, match="critic_time_left_scale"):
        validate_training_config(bad)


# ---------------------------------------------------------------------------
# Preset Isolation & Upgraded Fast Preset Contracts
# ---------------------------------------------------------------------------


_STANDARD_PRESETS = (
    "configs/g1_default.yaml",
    "configs/g1_robust.yaml",
    "configs/g1_real.yaml",
    "configs/g1_terrain.yaml",
    "configs/g1_rtx5090_32gb.yaml",
    "configs/g1_rtx4090_24gb.yaml",
    "configs/g1_rtx4090_48gb.yaml",
    "configs/g1_l40s_45gb.yaml",
    "configs/t800_default.yaml",
)


@pytest.mark.parametrize("cfg_path", _STANDARD_PRESETS)
def test_standard_presets_keep_new_features_default_off(cfg_path: str):
    cfg = load_config(cfg_path)
    ap = cfg["algo"]["algo_params"]
    fm = cfg["flashmimic"]
    assert ap.get("muon") is None
    assert ap.get("critic_equivariant_mode", "none") == "none"
    assert ap.get("critic_split_first_layer", False) is False
    assert fm.get("critic_time_left_scale") is None


def test_upgraded_fast_presets_contracts():
    h10 = validate_training_config(load_config("configs/g1_h200_10m.yaml"))
    assert h10.actor_dim == 1749
    assert h10.critic_dim == 2044
    assert h10.num_envs == 24576
    assert h10.raw_config["algo"]["learning_starts"] == 24
    assert h10.raw_config["algo"]["algo_params"]["critic_equivariant_mode"] == "paired_1x"
    assert h10.raw_config["algo"]["algo_params"]["muon"]["apply_to"] == "actor"
    assert h10.raw_config["algo"]["algo_params"]["muon"]["lr"] == pytest.approx(0.02)

    h15 = validate_training_config(load_config("configs/g1_h200_15m.yaml"))
    assert h15.actor_dim == 1749
    assert h15.critic_dim == 2044
    assert h15.num_envs == 24576
    assert h15.batch_size == 8192
    assert h15.raw_config["algo"]["algo_params"]["critic_equivariant_mode"] == "paired_1x"
    assert h15.raw_config["algo"]["algo_params"]["muon"]["apply_to"] == "actor"
    assert h15.raw_config["algo"]["algo_params"]["muon"]["lr"] == pytest.approx(0.02)

    h45 = validate_training_config(load_config("configs/g1_h200_45m.yaml"))
    assert h45.actor_dim == 1749
    assert h45.critic_dim == 2044
    assert h45.num_envs == 24576
    assert h45.batch_size == 8192
    assert h45.raw_config["algo"]["updates_per_env_step"] == 12
    assert h45.raw_config["algo"]["tau"] == pytest.approx(0.020)
    assert h45.raw_config["algo"]["algo_params"]["compact_replay"] is True
    assert h45.raw_config["algo"]["algo_params"]["critic_equivariant_mode"] == "none"
    assert h45.raw_config["algo"]["algo_params"]["actor_config"]["kwargs"]["equivariant_mode"] == "paired_1x"
    assert h45.raw_config["algo"]["algo_params"]["muon"]["apply_to"] == "actor"
    assert h45.raw_config["algo"]["algo_params"]["muon"]["lr"] == pytest.approx(0.011)
    assert h45.raw_config["flashmimic"]["wall_clock_minutes"] == 45
    assert h45.raw_config["flashmimic"]["source_schedule_mode"] == "hard_tail"
    assert h45.raw_config["flashmimic"]["critic_time_left_scale"] == pytest.approx(2.0)

    r10 = validate_training_config(load_config("configs/g1_rtx4090_10m.yaml"))
    assert r10.actor_dim == 1749
    assert r10.critic_dim == 2043
    assert r10.num_envs == 8192
    assert r10.raw_config["algo"]["algo_params"]["critic_equivariant_mode"] == "paired_1x"
    assert r10.raw_config["algo"]["algo_params"].get("muon") is None

    r15 = validate_training_config(load_config("configs/g1_rtx4090_15m.yaml"))
    assert r15.actor_dim == 1749
    assert r15.critic_dim == 2043
    assert r15.num_envs == 8192
    assert r15.raw_config["algo"]["algo_params"]["critic_equivariant_mode"] == "paired_1x"
    assert r15.raw_config["algo"]["algo_params"]["muon"]["apply_to"] == "actor"
    assert r15.raw_config["algo"]["algo_params"]["muon"]["lr"] == pytest.approx(0.005)
