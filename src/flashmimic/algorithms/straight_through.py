"""Opt-in straight-through tanh gradient for the FlashSAC actor-loss sample.

UniLab's ``NormalTanhPolicy.forward`` (flash_sac/layers.py:142-153) samples ``u = mu + sigma * eps``
and returns ``a = tanh(u)`` with ``log pi = log N(u; mu, sigma) - sum log|tanh'(u)|``. The actor loss
``alpha * log pi - min Q(s, a)`` therefore reaches ``mu`` and ``sigma`` through ``dQ/da * tanh'(u)``,
which vanishes once ``|u|`` saturates. With ``tanh_gradient: "straight_through"`` the returned action
is ``tanh(u).detach() + (u - u.detach())``: the forward value is exactly ``tanh(u)`` (``u - u.detach()``
is exactly 0 for finite ``u``) and the backward of ``a`` w.r.t. ``u`` is the identity, so ``dQ/da``
reaches ``mu`` (factor 1) and ``sigma`` (factor ``eps``) undamped. ``log pi`` is computed from the
ordinary ``u`` with UniLab's exact op sequence, so the entropy term, its gradient and the temperature
loss are unchanged.

Scope: the straight-through action is only built when autograd is recording (``torch.is_grad_enabled``).
In the learner that is only the actor objective (UniLab ``_full_actor_objective``, actor called with
``training=True``). The critic targets (one-step and SONIC n-step) call the actor under ``torch.no_grad``
and get UniLab's tensors; collection ``explore()``, the pink-noise sampler, deterministic evaluation and
the ONNX export use ``get_mean_and_std`` and never reach ``forward``. Values are identical everywhere;
only gradients through ``a`` in grad-enabled forwards change.

Mechanism: the actor's ``predictor`` instance switches class to ``StraightThroughNormalTanhPolicy`` (a
subclass that adds no parameters or buffers, so optimizer state, state_dict keys, checkpoints and actor
EMA are unaffected). It runs from ``build_sonic_flashsac_runner`` right after learner construction, i.e.
before the first call of any lazily compiled objective, so Dynamo traces the subclass ``forward``.
The first actor update runs a one-off probe that compares the training objective (compiled when
``compile_full_objectives``) against eager straight-through and eager stock gradients on the same batch.

Config (default off): ``algo.algo_params.tanh_gradient: "straight_through"``. Run
``python tools/straight_tanh_cpu_check.py`` for the CPU check.
"""

from __future__ import annotations

from typing import Any

import torch
from unilab.rl.algos.flash_sac.layers import NormalTanhPolicy, safe_tanh_log_det_jacobian

TANH_GRADIENT_MODES = ("straight_through",)
#: actor updates (actor_scheduler.last_epoch before the update) with one ``[StraightTanh] stats`` line
#: (no_grad mu/sigma saturation statistics on the replay batch; one host sync each), then every REPORT_EVERY.
REPORT_UPDATES = (0, 1000, 10000)
REPORT_EVERY = 25000
PROBE_SEED = 20261118


def parse_tanh_gradient(spec: Any) -> str | None:
    """Validate ``algo_params.tanh_gradient``; ``None`` keeps UniLab's tanh backward."""
    if spec is None:
        return None
    if not isinstance(spec, str) or spec not in TANH_GRADIENT_MODES:
        raise ValueError(f"tanh_gradient must be null or one of {TANH_GRADIENT_MODES}, got {spec!r}")
    return spec


def straight_through_tanh(raw_action: torch.Tensor, tanh_action: torch.Tensor) -> torch.Tensor:
    """Forward ``tanh_action`` (bitwise for finite inputs), backward identity to ``raw_action``."""
    return tanh_action.detach() + (raw_action - raw_action.detach())


class StraightThroughNormalTanhPolicy(NormalTanhPolicy):
    """``NormalTanhPolicy`` whose grad-enabled action sample has an identity tanh backward."""

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        mean, std = self.get_mean_and_std(x)
        return self.sample(mean, std)

    def sample(
        self, mean: torch.Tensor, std: torch.Tensor, straight_through: bool = True
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # Same op sequence as NormalTanhPolicy.forward (UniLab ba848d0 layers.py:147-153).
        dist = torch.distributions.Normal(mean, std, validate_args=False)
        raw_action = dist.rsample()
        tanh_action = torch.tanh(raw_action)
        log_prob = dist.log_prob(raw_action)
        log_prob = log_prob - safe_tanh_log_det_jacobian(raw_action)
        log_prob = log_prob.sum(dim=-1)
        if straight_through and torch.is_grad_enabled():
            tanh_action = straight_through_tanh(raw_action, tanh_action)
        return tanh_action, {"log_prob": log_prob, "mean": mean, "std": std}


def _rng_devices(device: Any) -> list[int]:
    device = torch.device(device)
    if device.type != "cuda":
        return []
    return [device.index if device.index is not None else torch.cuda.current_device()]


def module_probe(predictor: StraightThroughNormalTanhPolicy) -> dict[str, Any]:
    """Eager install-time check on the real head (RNG forked, no parameter or state change).

    Forward/log-prob bit-identity against UniLab's ``NormalTanhPolicy.forward`` on random features, and
    on leaf (mu, sigma) with saturated ``mu`` (|mu| up to 4): d(sum w*a)/d mu equals w exactly
    (stock: w * tanh'(u)) and d/d sigma equals w * eps.
    """
    weight = predictor.mean_w.w.weight
    device, dtype = weight.device, weight.dtype
    hidden, action_dim = int(weight.shape[1]), int(weight.shape[0])
    with torch.random.fork_rng(devices=_rng_devices(device)), torch.enable_grad():
        torch.manual_seed(PROBE_SEED)
        x = torch.randn(64, hidden, device=device, dtype=dtype)
        torch.manual_seed(PROBE_SEED + 1)
        a_stock, info_stock = NormalTanhPolicy.forward(predictor, x)
        torch.manual_seed(PROBE_SEED + 1)
        a_st, info_st = predictor(x)
        forward_identical = bool(torch.equal(a_st, a_stock))
        log_prob_identical = bool(torch.equal(info_st["log_prob"], info_stock["log_prob"]))
        (g_lp_st,) = torch.autograd.grad(info_st["log_prob"].sum(), predictor.mean_bias)
        (g_lp_stock,) = torch.autograd.grad(info_stock["log_prob"].sum(), predictor.mean_bias)
        log_prob_grad_identical = bool(torch.equal(g_lp_st, g_lp_stock))

        torch.manual_seed(PROBE_SEED + 2)
        mu = (4.0 * torch.rand(256, action_dim, device=device) * torch.randn(256, action_dim, device=device).sign()).requires_grad_()
        sigma = torch.full_like(mu, 0.05).requires_grad_()
        w = torch.randn_like(mu)
        torch.manual_seed(PROBE_SEED + 3)
        a1, _ = predictor.sample(mu, sigma, straight_through=True)
        g_mu_st, g_sigma_st = torch.autograd.grad((w * a1).sum(), (mu, sigma))
        torch.manual_seed(PROBE_SEED + 3)
        a0, _ = predictor.sample(mu, sigma, straight_through=False)
        g_mu_stock, _ = torch.autograd.grad((w * a0).sum(), (mu, sigma))
        torch.manual_seed(PROBE_SEED + 3)
        u = torch.distributions.Normal(mu.detach(), sigma.detach(), validate_args=False).rsample()
    eps = (u - mu.detach()) / sigma.detach()
    deriv = 1.0 - torch.tanh(u).square()
    saturated = u.abs() > 2.0
    return {
        "forward_identical": forward_identical and bool(torch.equal(a1, a0)),
        "log_prob_identical": log_prob_identical,
        "log_prob_grad_identical": log_prob_grad_identical,
        "dmu_equals_w": bool(torch.equal(g_mu_st, w)),
        "dmu_stock_err": float((g_mu_stock - w * deriv).abs().max()),
        "dsigma_err": float((g_sigma_st - w * eps).abs().max()),
        "saturated_frac": float(saturated.float().mean()),
        "saturated_dmu_ratio_median": float((g_mu_st[saturated] / g_mu_stock[saturated]).median()),
        "saturated_inv_tanh_deriv_median": float((1.0 / deriv[saturated]).median()),
    }


def _flat_grads(loss: torch.Tensor, params: list[torch.nn.Parameter]) -> torch.Tensor:
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    return torch.cat([
        (g if g is not None else torch.zeros_like(p)).detach().float().flatten() for g, p in zip(grads, params)
    ])


def first_update_probe(learner: Any, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
    """One-off: training actor objective vs eager straight-through vs eager stock on the first batch.

    Same seed for the three passes, RNG forked, actor buffers (BN running stats) restored after each
    pass, gradients via ``torch.autograd.grad`` (no ``.grad`` accumulation, no optimizer step). The
    training objective is ``learner._full_actor_objective`` (Dynamo-compiled when compile_full_objectives);
    its noise equals eager only with Inductor ``fallback_random`` (production compile_options), otherwise
    the verdict is inconclusive.
    """
    from unilab.rl.algos.flash_sac.learner import FlashSACLearner

    device = learner.device
    obs = learner._maybe_normalize_obs(batch["obs"].to(device), update=False)
    next_obs = learner._maybe_normalize_obs(batch["next_obs"].to(device), update=False)
    expert_actions = batch["actions"].to(device)
    critic_obs = batch["critic"].to(device)
    actor = learner.actor
    predictor = actor.predictor
    params = [p for p in actor.parameters() if p.requires_grad]
    saved = {name: buf.detach().clone() for name, buf in actor.named_buffers()}

    def restore() -> None:
        with torch.no_grad():
            for name, buf in actor.named_buffers():
                if name in saved and buf.shape == saved[name].shape:
                    buf.copy_(saved[name])

    def run(objective: Any, cls: type) -> tuple[float, float, torch.Tensor]:
        predictor.__class__ = cls
        try:
            torch.manual_seed(PROBE_SEED)
            with torch.enable_grad():
                loss, entropy, _ = objective(obs, next_obs, expert_actions, critic_obs)
                flat = _flat_grads(loss, params)
            return float(loss.detach()), float(entropy.detach()), flat
        finally:
            predictor.__class__ = StraightThroughNormalTanhPolicy
            restore()

    def eager(*args: torch.Tensor) -> Any:
        return FlashSACLearner._full_actor_objective(learner, *args)

    with torch.random.fork_rng(devices=_rng_devices(device)):
        _, ent_c, g_c = run(learner._full_actor_objective, StraightThroughNormalTanhPolicy)
        loss_st, ent_st, g_st = run(eager, StraightThroughNormalTanhPolicy)
        loss_0, ent_0, g_0 = run(eager, NormalTanhPolicy)
        with torch.no_grad():
            encoded = actor._encode(obs, training=True)
            mean, std = predictor.get_mean_and_std(encoded)
            torch.manual_seed(PROBE_SEED)
            u = torch.distributions.Normal(mean, std, validate_args=False).rsample().float()
        restore()

    def rel(a: torch.Tensor, b: torch.Tensor) -> float:
        return float((a - b).norm() / b.norm().clamp_min(1e-30))

    gap, d_st, d_stock = rel(g_st, g_0), rel(g_c, g_st), rel(g_c, g_0)
    same_noise = abs(ent_c - ent_st) <= 1e-3 * max(1.0, abs(ent_st))
    if not same_noise or gap < 1e-4:
        verdict = "inconclusive"
    else:
        verdict = "straight_through" if d_st < d_stock else "stock"
    return {
        "verdict": verdict,
        "eager_loss_identical": loss_st == loss_0,
        "eager_entropy_identical": ent_st == ent_0,
        "training_vs_eager_entropy": ent_c - ent_st,
        "grad_gap_st_vs_stock": gap,
        "training_rel_err_to_st": d_st,
        "training_rel_err_to_stock": d_stock,
        "grad_norm_ratio_st_over_stock": float(g_st.norm() / g_0.norm().clamp_min(1e-30)),
        "frac_abs_u_gt_2": float((u.abs() > 2.0).float().mean()),
        "mean_tanh_deriv": float((1.0 - torch.tanh(u).square()).mean()),
    }


class StraightTanhActorUpdate:
    """Instance-level wrapper of ``learner.update_actor``: first-update probe and periodic saturation stats."""

    def __init__(self, learner: Any, upstream: Any) -> None:
        self.learner, self.upstream = learner, upstream
        self.probed = False

    def __call__(self, batch: dict[str, torch.Tensor], **kwargs: Any) -> dict[str, float]:
        learner = self.learner
        if not getattr(learner, "_capture_update_cycle", False):
            count = int(learner.actor_scheduler.last_epoch)
            if not self.probed:
                self.probed = True
                self._probe(batch)
            if count in REPORT_UPDATES or (count > 0 and count % REPORT_EVERY == 0):
                self._stats(batch, count)
        return self.upstream(batch, **kwargs)

    def _probe(self, batch: dict[str, torch.Tensor]) -> None:
        state = self.learner.tanh_gradient
        try:
            result = first_update_probe(self.learner, batch)
        except Exception as exc:  # noqa: BLE001 - diagnostics must not stop training
            state["first_update"] = {"verdict": "error", "error": repr(exc)}
            print(f"[StraightTanh] first-update probe failed (training continues): {exc!r}", flush=True)
            return
        state["first_update"] = result
        print("[StraightTanh] first-update probe " + _fmt(result), flush=True)
        if result["verdict"] == "stock" or not (result["eager_loss_identical"] and result["eager_entropy_identical"]):
            raise RuntimeError(f"straight-through tanh not in effect on the training objective: {result}")

    @torch.no_grad()
    def _stats(self, batch: dict[str, torch.Tensor], count: int) -> None:
        learner = self.learner
        obs = learner._maybe_normalize_obs(batch["obs"].to(learner.device), update=False)
        mean, std = learner.actor.get_mean_and_std(obs, training=False)
        mean, std = mean.float(), std.float()
        a = mean.abs()
        print(
            f"[StraightTanh] stats actor_updates={count} mu_abs_mean={float(a.mean()):.4f} "
            f"mu_abs_p99={float(torch.quantile(a.flatten()[:1_000_000], 0.99)):.4f} mu_abs_max={float(a.max()):.4f} "
            f"frac_mu_gt_2={float((a > 2.0).float().mean()):.4f} frac_mu_gt_3={float((a > 3.0).float().mean()):.4f} "
            f"mean_tanh_deriv_mu={float((1.0 - torch.tanh(mean).square()).mean()):.4f} "
            f"sigma_mean={float(std.mean()):.4f}",
            flush=True,
        )


def _fmt(values: dict[str, Any]) -> str:
    return " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in values.items())


def install_tanh_gradient(learner: Any, mode: str | None) -> dict[str, Any] | None:
    """Switch ``learner.actor.predictor`` to the straight-through head; ``mode=None`` is a no-op."""
    learner.tanh_gradient = None
    if mode is None:
        return None
    from unilab.rl.algos.flash_sac.network import FlashSACActor

    actor = learner.actor
    predictor = getattr(actor, "predictor", None)
    if not isinstance(actor, FlashSACActor) or type(actor).forward is not FlashSACActor.forward:
        raise ValueError(f"tanh_gradient needs a FlashSACActor that keeps UniLab's forward(); got {type(actor).__name__}")
    if type(predictor) is not NormalTanhPolicy:
        raise ValueError(f"tanh_gradient needs UniLab's NormalTanhPolicy head; got {type(predictor).__name__}")
    if getattr(learner, "_update_cycle_graph", None) is not None:
        raise ValueError("tanh_gradient must be installed before the whole-cycle CUDA graph is captured")
    if "update_actor" in vars(learner):
        raise ValueError("learner.update_actor is already replaced on this instance")
    predictor.__class__ = StraightThroughNormalTanhPolicy
    probe = module_probe(predictor)
    ok = (
        probe["forward_identical"] and probe["log_prob_identical"] and probe["log_prob_grad_identical"]
        and probe["dmu_equals_w"] and probe["dsigma_err"] < 1e-4 and probe["dmu_stock_err"] < 1e-4
    )
    if not ok:
        predictor.__class__ = NormalTanhPolicy
        raise RuntimeError(f"straight-through tanh install probe failed: {probe}")
    whole_cycle = bool(getattr(learner, "use_update_cycle", False))
    state: dict[str, Any] = {"mode": mode, "install_probe": probe, "first_update": None}
    if whole_cycle:
        state["first_update"] = {"verdict": "skipped (whole-cycle CUDA graph)"}
    else:
        learner.update_actor = StraightTanhActorUpdate(learner, learner.update_actor)  # type: ignore[method-assign]
    learner.tanh_gradient = state
    print(
        f"[StraightTanh] enabled tanh_gradient={mode} actor={type(actor).__name__} "
        f"predictor=NormalTanhPolicy->StraightThroughNormalTanhPolicy (actor-loss sample only: grad-enabled forward; "
        f"critic targets no_grad, explore/eval/export unchanged); install probe " + _fmt(probe),
        flush=True,
    )
    return state


def straight_through_summary(learner: Any) -> dict[str, Any] | None:
    state = getattr(learner, "tanh_gradient", None)
    if state is None:
        return None
    actor = getattr(learner, "actor", None)
    predictor = getattr(actor, "predictor", None)
    return {
        "mode": state["mode"],
        "predictor_class": type(predictor).__name__,
        "installed": isinstance(predictor, StraightThroughNormalTanhPolicy),
        "update_actor_wrapper": isinstance(vars(learner).get("update_actor"), StraightTanhActorUpdate),
        "install_probe": state["install_probe"],
        "first_update": state["first_update"],
    }
