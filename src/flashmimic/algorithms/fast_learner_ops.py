"""Lossless Learner throughput optimizations for FlashSAC + 4-channel Vector-C51.

Enabled by default in FlashMimic training (``FLASHMIMIC_FAST_LEARNER=1``; set
``0`` for ablations or debugging). Individual toggles override the umbrella when
explicitly set to ``0`` or ``1``:

  - L1 ``FLASHMIMIC_FREEZE_CRITIC_IN_ACTOR``:
      Freeze ``critic.parameters()`` ``requires_grad`` inside ``update_actor`` so
      AOTAutograd omits unused critic weight-gradient GEMMs and norm-parameter
      gradient reductions (0-ULP exact for actor gradients).
  - L2 ``FLASHMIMIC_CRITIC_HALF_PREDICTOR``:
      Run ``target_critic`` and online ``critic`` trunks (``embedder + encoder``) on
      full ``2B`` rows, then slice ``[:, B:]`` / ``[:, :B]`` before ``post_norm``
      and the 4-channel ``Vector-C51`` predictor head.
  - L3 ``FLASHMIMIC_FUSED_VECTOR_C51``:
      Single-kernel zero-atomic inverse-affine Triton fused 4-channel Vector-C51
      Bellman projection + cross-entropy + IS weighting + PER priority + analytical
      ``dL/d(pred_logits)`` wrapped in ``torch.library.custom_op`` (``flashmimic::fused_vector_c51_fwd``).
  - L4 ``FLASHMIMIC_FUSED_LEARNER_STEPS``:
      (a) Cycle-scoped obs-normalizer cache between ``update_critic`` and ``update_actor``;
      (c) Device-table Triton ``SonicRowRenormalizer`` (critic + actor unit-ball
          normalization) and 1-kernel ``SonicTableLerp`` for ``soft_update_target``
          and ``ActorEMA``.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


_TRUE_VALUES = ("1", "true", "yes", "on")
_FALSE_VALUES = ("0", "false", "no", "off")


def _parse_bool_env(name: str, *, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    val = raw.strip().lower()
    if val in _TRUE_VALUES:
        return True
    if val in _FALSE_VALUES:
        return False
    return default


def fast_learner_umbrella_enabled() -> bool:
    return _parse_bool_env("FLASHMIMIC_FAST_LEARNER", default=True)


def freeze_critic_in_actor_enabled() -> bool:
    return _parse_bool_env(
        "FLASHMIMIC_FREEZE_CRITIC_IN_ACTOR", default=fast_learner_umbrella_enabled()
    )


def critic_half_predictor_enabled() -> bool:
    return _parse_bool_env(
        "FLASHMIMIC_CRITIC_HALF_PREDICTOR", default=fast_learner_umbrella_enabled()
    )


def fused_vector_c51_enabled() -> bool:
    return _parse_bool_env(
        "FLASHMIMIC_FUSED_VECTOR_C51", default=fast_learner_umbrella_enabled()
    )


def fused_learner_steps_enabled() -> bool:
    return _parse_bool_env(
        "FLASHMIMIC_FUSED_LEARNER_STEPS", default=fast_learner_umbrella_enabled()
    )


def fast_learner_flags() -> dict[str, bool]:
    return {
        "umbrella": fast_learner_umbrella_enabled(),
        "freeze_critic_in_actor": freeze_critic_in_actor_enabled(),
        "critic_half_predictor": critic_half_predictor_enabled(),
        "fused_vector_c51": fused_vector_c51_enabled(),
        "fused_learner_steps": fused_learner_steps_enabled(),
    }


def any_fast_learner_opt_enabled() -> bool:
    flags = fast_learner_flags()
    return any(
        flags[k]
        for k in (
            "freeze_critic_in_actor",
            "critic_half_predictor",
            "fused_vector_c51",
            "fused_learner_steps",
        )
    )


# ---------------------------------------------------------------------------
# L2: Half-Batch Critic Predictor Helper (Full-2B Trunk BN, B-Row Head)
# ---------------------------------------------------------------------------


def can_use_half_predictor(critic: nn.Module) -> bool:
    """Return True when ``critic`` has standard FlashSACDoubleCritic + Vector-C51 layout."""
    from .vector_c51 import EnsembleVectorCategoricalValue

    return (
        hasattr(critic, "embedder")
        and hasattr(critic, "encoder")
        and hasattr(critic, "post_norm")
        and isinstance(getattr(critic, "predictor", None), EnsembleVectorCategoricalValue)
    )


def critic_trunk_forward(
    critic: nn.Module,
    observations: torch.Tensor,
    actions: torch.Tensor,
    *,
    training: bool,
) -> torch.Tensor:
    """Run ``embedder + encoder`` on the supplied B or joint 2B rows."""
    if hasattr(critic, "trunk_forward"):
        return cast(torch.Tensor, critic.trunk_forward(observations, actions, training=training))
    x = torch.cat((observations, actions), dim=-1)
    num_qs = critic.predictor.logit_w.weight.shape[0]
    x = x.unsqueeze(0).expand(num_qs, -1, -1)
    x = critic.embedder(x, training=training)
    for block in critic.encoder:
        x = block(x, training=training)
    return cast(torch.Tensor, x)


def vector_c51_head_log_probs_only(
    predictor: Any,
    x: torch.Tensor,
) -> torch.Tensor:
    """Compute ``log_probs (E, B, K, M)`` skipping unused ``exp()`` and ``values`` expectation."""
    logits = predictor.logit_w(x) + predictor.logit_bias.unsqueeze(1)
    logits = logits.unflatten(-1, (predictor.num_channels, predictor.num_bins))
    return F.log_softmax(logits, dim=-1)


def vector_c51_head_raw_lw(
    predictor: Any,
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute raw ``logit_w(x)`` reshaped to ``(E, B, K, M)`` and ``logit_bias (E, K, M)``."""
    lw = predictor.logit_w(x).unflatten(-1, (predictor.num_channels, predictor.num_bins))
    bias = predictor.logit_bias.unflatten(-1, (predictor.num_channels, predictor.num_bins))
    return lw, bias


# ---------------------------------------------------------------------------
# L3: Zero-Atomic Inverse-Affine Fused Triton Vector-C51 Loss + Analytical Grad
# ---------------------------------------------------------------------------

_FUSED_VEC_C51_MAX_BINS = 256

if _HAS_TRITON:

    @triton.jit
    def _fused_vec_c51_ce_grad_kernel(
        next_lw_ptr,
        next_bias_ptr,
        pred_lw_ptr,
        pred_bias_ptr,
        vmin_ptr,
        dz_ptr,
        rew_ptr,
        done_ptr,
        trunc_ptr,
        ent_ptr,
        gamma_ptr,
        is_w_ptr,
        ce_bk_ptr,
        grad_lw_ptr,
        stride_n_e,
        stride_n_b,
        stride_n_k,
        stride_p_e,
        stride_p_b,
        stride_p_k,
        stride_g_e,
        stride_g_b,
        stride_g_k,
        gamma_b_stride,
        gamma_k_stride,
        B,
        K: tl.constexpr,
        M: tl.constexpr,
        BLOCK: tl.constexpr,
        INV_SCALE: tl.constexpr,
    ):
        """Fused 4-channel Vector-C51 Bellman projection + CE + analytical grad_pred_lw.

        One program per ``(b, k)`` pair (grid ``(B * K,)``), zero global atomics, zero
        ``target_probs`` HBM materialization, IEEE ``div_rn`` matching ATen FP32 division.
        """
        pid = tl.program_id(0).to(tl.int64)
        b = pid // K
        k = pid - b * K
        offs = tl.arange(0, BLOCK)
        valid = offs < M
        m_f = offs.to(tl.float32)

        # Target logits (E=2) in FP32: z_e = next_lw[e, b, k, :] + next_bias[e, k, :]
        nb0 = tl.load(next_bias_ptr + k * M + offs, mask=valid, other=0.0).to(tl.float32)
        nb1 = tl.load(next_bias_ptr + (K + k) * M + offs, mask=valid, other=0.0).to(tl.float32)
        n0_row = next_lw_ptr + b * stride_n_b + k * stride_n_k
        n1_row = next_lw_ptr + stride_n_e + b * stride_n_b + k * stride_n_k
        z0 = tl.load(n0_row + offs, mask=valid, other=0.0).to(tl.float32) + nb0
        z1 = tl.load(n1_row + offs, mask=valid, other=0.0).to(tl.float32) + nb1

        max0 = tl.max(tl.where(valid, z0, -float("inf")), axis=0)
        e0 = tl.where(valid, tl.exp(z0 - max0), 0.0)
        sum0 = tl.sum(e0, axis=0)
        lse0 = max0 + tl.log(sum0)

        max1 = tl.max(tl.where(valid, z1, -float("inf")), axis=0)
        e1 = tl.where(valid, tl.exp(z1 - max1), 0.0)
        sum1 = tl.sum(e1, axis=0)
        lse1 = max1 + tl.log(sum1)

        # Mixture probability p[j] = 0.5 * (softmax(z0)[j] + softmax(z1)[j])
        p_offs = 0.5 * (tl.math.div_rn(e0, sum0) + tl.math.div_rn(e1, sum1))

        # Per-(b, k) affine projection parameters: offset_j = clamp(a + s * j, 0, M - 1)
        v_min = tl.load(vmin_ptr + k).to(tl.float32)
        dz = tl.load(dz_ptr + k).to(tl.float32)
        step_ratio = tl.load(dz_ptr + K + k).to(tl.float32)
        r = tl.load(rew_ptr + b * K + k).to(tl.float32)
        done = tl.load(done_ptr + b).to(tl.float32)
        trunc = tl.load(trunc_ptr + b).to(tl.float32)
        ent = tl.load(ent_ptr + b * K + k).to(tl.float32)
        gamma = tl.load(gamma_ptr + b * gamma_b_stride + k * gamma_k_stride).to(tl.float32)

        bootstrap = tl.minimum(tl.maximum(1.0 - done + trunc, 0.0), 1.0)
        s_raw = bootstrap * gamma
        a = tl.math.div_rn(r - s_raw * ent - (1.0 - s_raw) * v_min, dz)
        s = s_raw * step_ratio
        M_m1 = float(M - 1)

        if s <= 1e-12:
            # Terminal (s == 0): entire probability mass 1.0 collapses onto floor(c) and ceil(c).
            c = tl.minimum(tl.maximum(a, 0.0), M_m1)
            lo = tl.floor(c)
            hi = tl.ceil(c)
            frac = c - lo
            tp = tl.where(m_f == lo, 1.0 - frac, 0.0) + tl.where(m_f == hi, frac, 0.0)
        else:
            raw_off = a + s * m_f
            tail_lo = tl.sum(tl.where(valid & (raw_off <= 0.0), p_offs, 0.0), axis=0)
            tail_hi = tl.sum(tl.where(valid & (raw_off >= M_m1), p_offs, 0.0), axis=0)
            tp = tl.where(offs == 0, tail_lo, 0.0) + tl.where(offs == M - 1, tail_hi, 0.0)

            inv_s = tl.math.div_rn(1.0, s)
            j0 = tl.maximum(0, tl.floor((m_f - 1.0 - a) * inv_s).to(tl.int32))
            max_span = tl.minimum(M, tl.ceil(2.0 * inv_s).to(tl.int32) + 2)
            for d in range(0, max_span):
                j = j0 + d
                u_j = a + s * j.to(tl.float32)
                w_hat = tl.maximum(0.0, 1.0 - tl.abs(u_j - m_f))
                keep = valid & (j >= 0) & (j < M) & (u_j > 0.0) & (u_j < M_m1) & (w_hat > 0.0)
                z0_j = tl.load(n0_row + j, mask=keep, other=0.0).to(tl.float32) + tl.load(
                    next_bias_ptr + k * M + j, mask=keep, other=0.0
                ).to(tl.float32)
                z1_j = tl.load(n1_row + j, mask=keep, other=0.0).to(tl.float32) + tl.load(
                    next_bias_ptr + (K + k) * M + j, mask=keep, other=0.0
                ).to(tl.float32)
                p_j = 0.5 * (tl.exp(z0_j - lse0) + tl.exp(z1_j - lse1))
                tp += tl.where(keep, w_hat * p_j, 0.0)

        # Online predicted logits (E=2) in FP32
        pb0 = tl.load(pred_bias_ptr + k * M + offs, mask=valid, other=0.0).to(tl.float32)
        pb1 = tl.load(pred_bias_ptr + (K + k) * M + offs, mask=valid, other=0.0).to(tl.float32)
        p0_row = pred_lw_ptr + b * stride_p_b + k * stride_p_k
        p1_row = pred_lw_ptr + stride_p_e + b * stride_p_b + k * stride_p_k
        q0 = tl.load(p0_row + offs, mask=valid, other=0.0).to(tl.float32) + pb0
        q1 = tl.load(p1_row + offs, mask=valid, other=0.0).to(tl.float32) + pb1

        pm0 = tl.max(tl.where(valid, q0, -float("inf")), axis=0)
        pe0 = tl.where(valid, tl.exp(q0 - pm0), 0.0)
        ps0 = tl.sum(pe0, axis=0)
        lp0 = q0 - (pm0 + tl.log(ps0))
        prob0 = tl.math.div_rn(pe0, ps0)

        pm1 = tl.max(tl.where(valid, q1, -float("inf")), axis=0)
        pe1 = tl.where(valid, tl.exp(q1 - pm1), 0.0)
        ps1 = tl.sum(pe1, axis=0)
        lp1 = q1 - (pm1 + tl.log(ps1))
        prob1 = tl.math.div_rn(pe1, ps1)

        ce0 = -tl.sum(tl.where(valid, tp * lp0, 0.0), axis=0)
        ce1 = -tl.sum(tl.where(valid, tp * lp1, 0.0), axis=0)
        ce_bk = 0.5 * (ce0 + ce1)
        tl.store(ce_bk_ptr + pid, ce_bk)

        is_w = tl.load(is_w_ptr + b).to(tl.float32)
        scale = is_w * INV_SCALE
        g0_row = grad_lw_ptr + b * stride_g_b + k * stride_g_k
        g1_row = grad_lw_ptr + stride_g_e + b * stride_g_b + k * stride_g_k
        tl.store(g0_row + offs, scale * (prob0 - tp), mask=valid)
        tl.store(g1_row + offs, scale * (prob1 - tp), mask=valid)


@torch.library.custom_op("flashmimic::fused_vector_c51_fwd", mutates_args=())
def _fused_vector_c51_fwd(
    next_lw: torch.Tensor,
    next_bias: torch.Tensor,
    pred_lw: torch.Tensor,
    pred_bias: torch.Tensor,
    v_min: torch.Tensor,
    dz: torch.Tensor,
    vec_rewards: torch.Tensor,
    dones: torch.Tensor,
    truncated: torch.Tensor,
    vec_actor_entropy: torch.Tensor,
    gamma: torch.Tensor,
    is_weights: torch.Tensor,
    loss_reduction_is_sum: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not _HAS_TRITON:  # pragma: no cover
        raise RuntimeError("flashmimic::fused_vector_c51_fwd requires Triton")
    num_ens, batch_size, num_ch, num_bins = pred_lw.shape
    if num_ens != 2:
        raise ValueError(f"fused_vector_c51_fwd requires num_ensemble == 2, got {num_ens}")
    if num_bins > _FUSED_VEC_C51_MAX_BINS:
        raise ValueError(
            f"fused_vector_c51_fwd requires num_bins <= {_FUSED_VEC_C51_MAX_BINS}, got {num_bins}"
        )

    if next_lw.stride(-1) != 1:
        next_lw = next_lw.contiguous()
    if pred_lw.stride(-1) != 1:
        pred_lw = pred_lw.contiguous()
    next_bias_c = next_bias.contiguous()
    pred_bias_c = pred_bias.contiguous()
    v_min_c = v_min.float().contiguous()
    dz_c = dz.float().contiguous()
    rew_c = vec_rewards.float().contiguous()
    dones_c = dones.float().reshape(-1).contiguous()
    trunc_c = truncated.float().reshape(-1).contiguous()
    ent_c = vec_actor_entropy.float().contiguous()
    if gamma.ndim == 2 and gamma.shape == (batch_size, num_ch):
        gamma_c = gamma.float().contiguous().reshape(-1)
        gamma_b_stride = num_ch
        gamma_k_stride = 1
    else:
        gamma_c = gamma.float().reshape(-1).contiguous()
        gamma_b_stride = 1 if gamma_c.numel() > 1 else 0
        gamma_k_stride = 0
    is_w_c = is_weights.float().reshape(-1).contiguous()

    ce_bk = torch.empty((batch_size, num_ch), device=pred_lw.device, dtype=torch.float32)
    grad_pred_lw = torch.empty(
        (num_ens, batch_size, num_ch, num_bins), device=pred_lw.device, dtype=pred_lw.dtype
    )

    denom_k = 1.0 if loss_reduction_is_sum else float(num_ch)
    inv_scale = 1.0 / float(num_ens * batch_size * denom_k)
    block = int(triton.next_power_of_2(num_bins))
    num_warps = 4 if block <= 256 else 8

    _fused_vec_c51_ce_grad_kernel[(batch_size * num_ch,)](
        next_lw,
        next_bias_c,
        pred_lw,
        pred_bias_c,
        v_min_c,
        dz_c,
        rew_c,
        dones_c,
        trunc_c,
        ent_c,
        gamma_c,
        is_w_c,
        ce_bk,
        grad_pred_lw,
        next_lw.stride(0),
        next_lw.stride(1),
        next_lw.stride(2),
        pred_lw.stride(0),
        pred_lw.stride(1),
        pred_lw.stride(2),
        grad_pred_lw.stride(0),
        grad_pred_lw.stride(1),
        grad_pred_lw.stride(2),
        gamma_b_stride,
        gamma_k_stride,
        batch_size,
        K=num_ch,
        M=num_bins,
        BLOCK=block,
        INV_SCALE=inv_scale,
        num_warps=num_warps,
    )
    weighted_ch = (ce_bk * is_w_c.unsqueeze(-1)).mean(dim=0)
    total_loss = weighted_ch.sum() if loss_reduction_is_sum else weighted_ch.mean()
    return total_loss, ce_bk, grad_pred_lw


@_fused_vector_c51_fwd.register_fake
def _fused_vector_c51_fwd_fake(
    next_lw: torch.Tensor,
    next_bias: torch.Tensor,
    pred_lw: torch.Tensor,
    pred_bias: torch.Tensor,
    v_min: torch.Tensor,
    dz: torch.Tensor,
    vec_rewards: torch.Tensor,
    dones: torch.Tensor,
    truncated: torch.Tensor,
    vec_actor_entropy: torch.Tensor,
    gamma: torch.Tensor,
    is_weights: torch.Tensor,
    loss_reduction_is_sum: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del next_lw, next_bias, pred_bias, v_min, dz, vec_rewards, dones, truncated
    del vec_actor_entropy, gamma, is_weights, loss_reduction_is_sum
    num_ens, batch_size, num_ch, num_bins = pred_lw.shape
    total_loss = torch.empty((), device=pred_lw.device, dtype=torch.float32)
    ce_bk = torch.empty((batch_size, num_ch), device=pred_lw.device, dtype=torch.float32)
    grad_pred_lw = torch.empty(
        (num_ens, batch_size, num_ch, num_bins), device=pred_lw.device, dtype=pred_lw.dtype
    )
    return total_loss, ce_bk, grad_pred_lw


def _fused_vector_c51_setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    _, _, _, pred_bias, *_ = inputs
    _, _, grad_pred_lw = output
    ctx.save_for_backward(grad_pred_lw)
    ctx.bias_dtype = pred_bias.dtype


def _fused_vector_c51_backward(
    ctx: Any,
    grad_total_loss: torch.Tensor | None,
    grad_ce_bk: torch.Tensor | None,
    grad_dpred: torch.Tensor | None,
) -> tuple[torch.Tensor | None, ...]:
    del grad_ce_bk, grad_dpred
    (grad_pred_lw,) = ctx.saved_tensors
    if grad_total_loss is None:
        return (None,) * 13
    g_lw = (
        grad_pred_lw * grad_total_loss.to(grad_pred_lw.dtype)
        if ctx.needs_input_grad[2]
        else None
    )
    g_bias = (
        grad_pred_lw.float().sum(dim=1).to(ctx.bias_dtype) * grad_total_loss.to(ctx.bias_dtype)
        if ctx.needs_input_grad[3]
        else None
    )
    return (None, None, g_lw, g_bias, None, None, None, None, None, None, None, None, None)


_fused_vector_c51_fwd.register_autograd(
    _fused_vector_c51_backward,
    setup_context=_fused_vector_c51_setup_context,
)


def can_use_fused_vector_c51(
    *,
    num_ensemble: int,
    num_bins: int,
    device: torch.device,
    q_aggregation: str,
    critic_target_reduction: str,
) -> bool:
    return (
        _HAS_TRITON
        and device.type == "cuda"
        and num_ensemble == 2
        and 2 <= num_bins <= _FUSED_VEC_C51_MAX_BINS
        and q_aggregation != "mean"
        and critic_target_reduction == "mean"
    )


def fused_vector_c51_critic_losses(
    next_lw: torch.Tensor,
    next_bias: torch.Tensor,
    pred_lw: torch.Tensor,
    pred_bias: torch.Tensor,
    channel_supports: torch.Tensor,
    vec_rewards: torch.Tensor,
    dones: torch.Tensor,
    truncated: torch.Tensor,
    vec_actor_entropy: torch.Tensor,
    gamma: torch.Tensor | float,
    is_weights: torch.Tensor | None = None,
    *,
    loss_reduction: str = "mean",
    per_channel_weights: torch.Tensor | None = None,
    v_min: torch.Tensor | None = None,
    dz: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Vector-C51 loss returning ``(total_loss, per_ch_loss, per_sample_priority)``."""
    batch_size = pred_lw.shape[1]
    dev = pred_lw.device
    if v_min is None:
        v_min = channel_supports[:, 0].float().contiguous()
    if dz is None:
        bin_w = (channel_supports[:, 1] - channel_supports[:, 0]).float().clamp_min(1e-8)
        true_step = (channel_supports[:, -1] - channel_supports[:, 0]).float() / float(
            max(int(channel_supports.shape[1]) - 1, 1)
        )
        dz = torch.cat([bin_w, true_step / bin_w], dim=0).contiguous()
    if isinstance(gamma, torch.Tensor):
        num_ch = int(pred_lw.shape[2])
        if gamma.ndim == 2 and gamma.shape == (batch_size, num_ch):
            gamma_t = gamma.float().contiguous()
        else:
            gamma_t = gamma.float().reshape(-1)
    else:
        gamma_t = torch.full((1,), float(gamma), device=dev, dtype=torch.float32)
    if is_weights is None:
        is_w_t = torch.ones((batch_size,), device=dev, dtype=torch.float32)
    else:
        is_w_t = is_weights.float().reshape(-1)

    total_loss, ce_bk, _ = _fused_vector_c51_fwd(
        next_lw,
        next_bias,
        pred_lw,
        pred_bias,
        v_min,
        dz,
        vec_rewards,
        dones,
        truncated,
        vec_actor_entropy,
        gamma_t,
        is_w_t,
        loss_reduction == "sum",
    )
    ce_det = ce_bk.detach()
    per_ch_loss = (ce_det * is_w_t.unsqueeze(-1)).mean(dim=0)
    if per_channel_weights is not None:
        pw = per_channel_weights.to(device=dev, dtype=torch.float32).view(1, -1)
        per_sample_priority = (ce_det * pw).sum(dim=-1)
    else:
        per_sample_priority = ce_det.sum(dim=-1)
    return total_loss, per_ch_loss, per_sample_priority


# ---------------------------------------------------------------------------
# L4c: Device-Table Triton RowRenormalizer & TableLerp
# ---------------------------------------------------------------------------

_RENORM_EPS = 1e-8
_RENORM_JOINT = 0
_RENORM_CLAMP = 1
_RENORM_UNIT_BALL = 2
_RENORM_MAX_ROW = 4096
_RENORM_WARPS = {64: 2, 128: 2, 256: 2, 512: 4, 1024: 4, 2048: 8, 4096: 16}

if _HAS_TRITON:

    @triton.jit
    def _table_renorm_rows_kernel(
        base,
        joint,
        len_a,
        len_b,
        gain,
        eps,
        mode,
        group,
        row,
        skip_ptr,
        HAS_SKIP: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        if HAS_SKIP:
            if tl.load(skip_ptr) != 0:
                return
        pid = tl.program_id(0).to(tl.int64)
        g = tl.load(group + pid).to(tl.int64)
        r = tl.load(row + pid).to(tl.int64)
        la = tl.load(len_a + g).to(tl.int64)
        lb = tl.load(len_b + g).to(tl.int64)
        a_ptr = tl.load(base + g).to(tl.pointer_type(tl.float32)) + r * la
        b_ptr = tl.load(joint + g).to(tl.pointer_type(tl.float32)) + r * lb
        offs = tl.arange(0, BLOCK).to(tl.int64)
        in_a = offs < la
        in_b = (offs >= la) & (offs < la + lb)
        a = tl.load(a_ptr + offs, mask=in_a, other=0.0)
        b = tl.load(b_ptr + offs - la, mask=in_b, other=0.0)
        total = tl.sum(a * a, axis=0) + tl.sum(b * b, axis=0)
        e = tl.load(eps + g)
        m = tl.load(mode + g)
        min_denom = tl.where(m == 2, 1.0, e)
        denom = tl.maximum(tl.sqrt_rn(total), min_denom)
        factor = tl.load(gain + g) * tl.rsqrt(total + e)
        is_div = m != 0
        tl.store(a_ptr + offs, tl.where(is_div, tl.math.div_rn(a, denom), a * factor), mask=in_a)
        tl.store(
            b_ptr + offs - la, tl.where(is_div, tl.math.div_rn(b, denom), b * factor), mask=in_b
        )

    @triton.jit
    def _table_lerp_rows_kernel(
        target,
        source,
        piece,
        offset,
        size,
        weight,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        i = tl.load(piece + pid).to(tl.int64)
        start = tl.load(offset + pid).to(tl.int64)
        t_ptr = tl.load(target + i).to(tl.pointer_type(tl.float32)) + start
        s_ptr = tl.load(source + i).to(tl.pointer_type(tl.float32)) + start
        offs = tl.arange(0, BLOCK).to(tl.int64)
        valid = offs < (tl.load(size + i).to(tl.int64) - start)
        t = tl.load(t_ptr + offs, mask=valid, other=0.0)
        s = tl.load(s_ptr + offs, mask=valid, other=0.0)
        w = tl.load(weight)
        tl.store(t_ptr + offs, t + w * (s - t), mask=valid)


class SonicRowRenormalizer:
    """Device-table Triton ``normalize_parameters`` for SONIC FlashSAC critic & actor."""

    def __init__(self, root_module: nn.Module) -> None:
        self._root = root_module
        self._groups: list[tuple[torch.Tensor, torch.Tensor | None, int, float]] = []
        self._fallbacks: list[Callable[[], None]] = []
        self._pointers: list[tuple[int, int]] = []
        self._tables: tuple[torch.Tensor, ...] | None = None
        self._launches: list[tuple[torch.Tensor, torch.Tensor, int]] = []
        self._collect_and_build()

    def _collect_and_build(self) -> None:
        from unilab.rl.algos.flash_sac import layers as fs_layers
        from .fast_param_ops import (
            _triton_inplace_row_l2_norm,
            _triton_inplace_row_unit_ball_clamp,
        )

        groups: list[tuple[torch.Tensor, torch.Tensor | None, int, float]] = []
        fallbacks: list[Callable[[], None]] = []

        def _fits_table(first: torch.Tensor, joint: torch.Tensor | None) -> bool:
            if not _HAS_TRITON or first.device.type != "cuda" or first.dtype != torch.float32:
                return False
            if not first.is_contiguous():
                return False
            width = int(first.shape[-1]) + (int(joint.shape[-1]) if joint is not None else 0)
            if width <= 0 or int(triton.next_power_of_2(width)) > _RENORM_MAX_ROW:
                return False
            if joint is not None:
                if (
                    joint.device != first.device
                    or joint.dtype != torch.float32
                    or joint.shape != first.shape
                    or not joint.is_contiguous()
                ):
                    return False
            return True

        for mod in self._root.modules():
            if mod is self._root:
                continue
            if isinstance(mod, fs_layers.UnitLinear):
                if getattr(mod, "_skip_unit_norm", False):
                    continue
                w = mod.w.weight
                if getattr(mod, "_unit_ball_clamp", False):
                    if _fits_table(w, None):
                        groups.append((w, None, _RENORM_UNIT_BALL, 1.0))
                    else:
                        fallbacks.append(lambda _w=w: _triton_inplace_row_unit_ball_clamp(_w))
                else:
                    if _fits_table(w, None):
                        groups.append((w, None, _RENORM_CLAMP, 1.0))
                    else:
                        fallbacks.append(lambda _w=w: _triton_inplace_row_l2_norm(_w))
            elif isinstance(mod, fs_layers.EnsembleUnitLinear):
                w = mod.weight
                if _fits_table(w, None):
                    groups.append((w, None, _RENORM_CLAMP, 1.0))
                else:
                    fallbacks.append(lambda _w=w: _triton_inplace_row_l2_norm(_w))
            elif isinstance(mod, (fs_layers.UnitBatchNorm, fs_layers.EnsembleUnitBatchNorm)):
                w, b = mod.weight, mod.bias
                if _fits_table(w, b):
                    groups.append((w, b, _RENORM_JOINT, math.sqrt(float(w.shape[-1]))))
                else:
                    fallbacks.append(mod.normalize_parameters)
            elif isinstance(mod, (fs_layers.UnitRMSNorm, fs_layers.EnsembleUnitRMSNorm)):
                w = mod.weight
                if _fits_table(w, None):
                    groups.append((w, None, _RENORM_JOINT, math.sqrt(float(w.shape[-1]))))
                else:
                    fallbacks.append(mod.normalize_parameters)
            elif callable(getattr(mod, "normalize_parameters", None)):
                if len(list(mod.children())) == 0:
                    fallbacks.append(mod.normalize_parameters)

        self._groups = groups
        self._fallbacks = fallbacks
        self._build_tables()

    def _build_tables(self) -> None:
        if not self._groups:
            self._pointers = []
            self._tables = None
            self._launches = []
            return
        device = self._groups[0][0].device

        def col(values: list[Any], dtype: torch.dtype) -> torch.Tensor:
            return torch.tensor(values, dtype=dtype, device=device)

        self._pointers = [
            (first.data_ptr(), (joint if joint is not None else first).data_ptr())
            for first, joint, _m, _g in self._groups
        ]
        self._tables = (
            col([p[0] for p in self._pointers], torch.int64),
            col([p[1] for p in self._pointers], torch.int64),
            col([int(first.shape[-1]) for first, _j, _m, _g in self._groups], torch.int32),
            col(
                [int(joint.shape[-1]) if joint is not None else 0 for _f, joint, _m, _g in self._groups],
                torch.int32,
            ),
            col([float(gain) for _f, _j, _m, gain in self._groups], torch.float32),
            col([_RENORM_EPS] * len(self._groups), torch.float32),
            col([int(mode) for _f, _j, mode, _g in self._groups], torch.int32),
        )
        classes: dict[int, list[tuple[int, int]]] = {}
        for idx, (first, joint, _m, _g) in enumerate(self._groups):
            width = int(first.shape[-1]) + (int(joint.shape[-1]) if joint is not None else 0)
            block = max(64, int(triton.next_power_of_2(width)))
            rows = int(first.numel() // first.shape[-1])
            classes.setdefault(block, []).extend((idx, r) for r in range(rows))
        self._launches = [
            (
                col([g for g, _r in items], torch.int32),
                col([r for _g, r in items], torch.int32),
                block,
            )
            for block, items in sorted(classes.items())
        ]

    @property
    def supports_skip_flag(self) -> bool:
        return not self._fallbacks and self._tables is not None and all(
            first.is_cuda and (joint is None or joint.is_cuda)
            for first, joint, _mode, _gain in self._groups
        )

    @torch.no_grad()
    def __call__(self, skip_flag: torch.Tensor | None = None) -> None:
        if skip_flag is not None and not skip_flag.is_cuda:
            if bool(skip_flag.item()):
                return
            skip_flag = None
        if skip_flag is not None and not self.supports_skip_flag:
            raise ValueError("Device-side skip requires table-only CUDA normalization")
        if self._groups and any(
            first.device.type != "cuda" or (joint is not None and joint.device.type != "cuda")
            for first, joint, _m, _g in self._groups
        ):
            # Module was moved off CUDA (e.g., deepcopy(actor).cpu() during SWA reprojection).
            for first, joint, mode, gain in self._groups:
                total = first.pow(2).sum(dim=-1, keepdim=True)
                if joint is not None:
                    total = total + joint.pow(2).sum(dim=-1, keepdim=True)
                if mode == _RENORM_JOINT:
                    factor = float(gain) * torch.rsqrt(total + _RENORM_EPS)
                    first.mul_(factor)
                    if joint is not None:
                        joint.mul_(factor)
                else:
                    min_denom = 1.0 if mode == _RENORM_UNIT_BALL else _RENORM_EPS
                    denom = total.sqrt().clamp_min(min_denom)
                    first.div_(denom)
                    if joint is not None:
                        joint.div_(denom)
            for fn in self._fallbacks:
                fn()
            return
        if self._tables is not None:
            current_ptrs = [
                (first.data_ptr(), (joint if joint is not None else first).data_ptr())
                for first, joint, _m, _g in self._groups
            ]
            if current_ptrs != self._pointers:
                self._build_tables()
            assert self._tables is not None
            base, joint, len_a, len_b, gain, eps, mode = self._tables
            for group, row, block in self._launches:
                _table_renorm_rows_kernel[(row.numel(),)](
                    base,
                    joint,
                    len_a,
                    len_b,
                    gain,
                    eps,
                    mode,
                    group,
                    row,
                    skip_flag,
                    HAS_SKIP=skip_flag is not None,
                    BLOCK=block,
                    num_warps=_RENORM_WARPS.get(block, 16),
                )
        for fn in self._fallbacks:
            fn()


class SonicTableLerp:
    """Single-kernel Triton ``target_i += weight * (source_i - target_i)`` over float32 tensors."""

    BLOCK = 2048

    def __init__(self, targets: list[torch.Tensor], sources: list[torch.Tensor]) -> None:
        if len(targets) != len(sources) or not targets:
            raise ValueError("SonicTableLerp needs equally many non-empty targets and sources")
        if not _HAS_TRITON:
            raise RuntimeError("SonicTableLerp requires Triton")
        device = targets[0].device
        if device.type != "cuda":
            raise ValueError("SonicTableLerp requires CUDA tensors")
        if any(
            t.device != device
            or s.device != device
            or t.dtype != torch.float32
            or s.dtype != torch.float32
            or t.shape != s.shape
            or not t.is_contiguous()
            or not s.is_contiguous()
            for t, s in zip(targets, sources, strict=True)
        ):
            raise ValueError("SonicTableLerp requires contiguous float32 CUDA tensor pairs")
        self._targets = targets
        self._sources = sources
        self._pointers: list[tuple[int, int]] = []
        self._tables: tuple[torch.Tensor, ...] = ()
        self._build_tables()

    def _build_tables(self) -> None:
        device = self._targets[0].device
        self._pointers = [
            (t.data_ptr(), s.data_ptr()) for t, s in zip(self._targets, self._sources, strict=True)
        ]
        blocks = [
            (i, start)
            for i, t in enumerate(self._targets)
            for start in range(0, t.numel(), self.BLOCK)
        ]

        def col(values: list[int], dtype: torch.dtype) -> torch.Tensor:
            return torch.tensor(values, dtype=dtype, device=device)

        self._tables = (
            col([t for t, _s in self._pointers], torch.int64),
            col([s for _t, s in self._pointers], torch.int64),
            col([i for i, _s in blocks], torch.int32),
            col([start for _i, start in blocks], torch.int32),
            col([t.numel() for t in self._targets], torch.int32),
        )

    @torch.no_grad()
    def __call__(self, weight: torch.Tensor) -> None:
        current = [
            (t.data_ptr(), s.data_ptr()) for t, s in zip(self._targets, self._sources, strict=True)
        ]
        if current != self._pointers:
            self._build_tables()
        target, source, piece, offset, size = self._tables
        _table_lerp_rows_kernel[(piece.numel(),)](
            target,
            source,
            piece,
            offset,
            size,
            weight,
            BLOCK=self.BLOCK,
            num_warps=4,
        )


def _install_table_polyak(learner: Any) -> bool:
    if not _HAS_TRITON or torch.device(learner.device).type != "cuda":
        return False
    target_mod, source_mod = learner._whole_cycle_target_modules()
    try:
        lerp = SonicTableLerp(list(target_mod.parameters()), list(source_mod.parameters()))
    except (ValueError, RuntimeError):
        return False

    @torch.no_grad()
    def _fast_soft_update_target() -> None:
        if learner._crossq_no_target:
            return
        with learner._whole_cycle_target_update_range():
            tau = learner._target_tau * learner._whole_cycle_finite_gate().to(
                learner._target_tau.dtype
            )
            lerp(tau)

    learner.soft_update_target = _fast_soft_update_target
    learner._sonic_table_polyak = lerp
    return True


def _install_table_actor_ema(learner: Any) -> bool:
    ema = getattr(learner, "actor_ema", None)
    if ema is None or not getattr(ema, "half_lives", ()):
        return False
    if not _HAS_TRITON or torch.device(learner.device).type != "cuda":
        return False
    actor = learner.actor
    current = actor.state_dict()
    plans: list[tuple[SonicTableLerp | None, torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]] = []
    for half_life, state in zip(ema.half_lives, ema._states, strict=True):
        if state.keys() != current.keys():
            return False
        fp_targets: list[torch.Tensor] = []
        fp_sources: list[torch.Tensor] = []
        non_fp_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for key, src in current.items():
            tgt = state[key]
            if src.is_floating_point():
                if tgt.dtype != torch.float32 or src.dtype != torch.float32 or not tgt.is_contiguous() or not src.is_contiguous():
                    return False
                fp_targets.append(tgt)
                fp_sources.append(src)
            else:
                non_fp_pairs.append((tgt, src))
        alpha = -math.expm1(-math.log(2.0) / float(half_life))
        alpha_t = torch.tensor(alpha, dtype=torch.float32, device=learner.device)
        lerp = SonicTableLerp(fp_targets, fp_sources) if fp_targets else None
        plans.append((lerp, alpha_t, non_fp_pairs))

    @torch.no_grad()
    def _fast_ema_update(actor_arg: nn.Module, *, increment_updates: bool = True) -> None:
        if actor_arg is not actor:
            # Fallback for non-canonical caller
            from .actor_ema import ActorEMA

            ActorEMA.update(ema, actor_arg, increment_updates=increment_updates)
            return
        for lerp, alpha_t, non_fp_pairs in plans:
            if lerp is not None:
                lerp(alpha_t)
            for tgt, src in non_fp_pairs:
                tgt.copy_(src)
        if increment_updates:
            ema.updates += 1

    ema.update = _fast_ema_update
    ema._sonic_table_plans = plans
    return True


def _install_obs_norm_cycle_cache(learner: Any) -> bool:
    """Install cycle-scoped obs-norm cache (+ Triton apply/update) between critic & actor."""
    from unilab.rl.algos.common.normalization import EmpiricalNormalization
    from .fast_param_ops import _triton_obs_norm_apply, _triton_obs_norm_update

    obs_norm = getattr(learner, "obs_normalizer", None)
    if not isinstance(obs_norm, EmpiricalNormalization):
        return False
    eps = float(obs_norm.eps)
    cache: dict[tuple[int, tuple[int, ...], tuple[int, ...]], torch.Tensor] = {}
    learner._obs_norm_cycle_cache = cache

    @torch.no_grad()
    def _cached_maybe_normalize_obs(obs: torch.Tensor, *, update: bool = False) -> torch.Tensor:
        key = (obs.data_ptr(), tuple(obs.shape), tuple(obs.stride()))
        if update:
            if _HAS_TRITON and obs.is_cuda and obs.dtype == torch.float32:
                _triton_obs_norm_update(obs_norm, obs)
                if getattr(learner.actor, "exact_reflection_equivariance", False):
                    from .actors import symmetrize_obs_normalizer_

                    symmetrize_obs_normalizer_(
                        obs_norm, learner.actor._eq_obs_perm, learner.actor._eq_obs_sign
                    )
                out = _triton_obs_norm_apply(obs, obs_norm._mean, obs_norm._std, eps)
            else:
                learner._update_obs_normalizer(obs)
                out = cast(torch.Tensor, obs_norm(obs, update=False))
            cache.clear()
            cache[key] = out
            return out
        cached = cache.pop(key, None)
        if cached is not None:
            return cached
        if _HAS_TRITON and obs.is_cuda and obs.dtype == torch.float32:
            return _triton_obs_norm_apply(obs, obs_norm._mean, obs_norm._std, eps)
        return cast(torch.Tensor, obs_norm(obs, update=False))

    learner._maybe_normalize_obs = _cached_maybe_normalize_obs
    return True


# ---------------------------------------------------------------------------
# Public Installer
# ---------------------------------------------------------------------------


def install_fast_learner_ops(learner: Any) -> dict[str, Any]:
    """Install all enabled lossless FastLearner optimizations on ``learner``.

    Must be called AFTER ``apply_configured_critic_expansion`` / ``apply_vector_c51`` /
    ``install_tanh_gradient`` so parameter layouts and predictor heads are final.
    Safe to call more than once (idempotent).
    """
    flags = fast_learner_flags()
    info: dict[str, Any] = {
        "flags": flags,
        "triton_available": _HAS_TRITON,
        "freeze_critic_in_actor": False,
        "critic_half_predictor": False,
        "fused_vector_c51": False,
        "obs_norm_cache": False,
        "critic_row_renorm": False,
        "actor_row_renorm": False,
        "table_polyak": False,
        "table_actor_ema": False,
    }

    learner._freeze_critic_in_actor = bool(flags["freeze_critic_in_actor"])
    info["freeze_critic_in_actor"] = learner._freeze_critic_in_actor

    learner._critic_half_predictor = bool(flags["critic_half_predictor"])
    info["critic_half_predictor"] = learner._critic_half_predictor

    learner._fused_vector_c51 = bool(flags["fused_vector_c51"]) and _HAS_TRITON
    info["fused_vector_c51"] = learner._fused_vector_c51
    if learner._fused_vector_c51 and getattr(learner, "vector_c51", None) is not None:
        pred = getattr(learner.target_critic, "predictor", None)
        supports = getattr(pred, "channel_supports", None)
        if isinstance(supports, torch.Tensor):
            learner._vec_c51_v_min = supports[:, 0].float().contiguous()
            bin_w = (supports[:, 1] - supports[:, 0]).float().clamp_min(1e-8)
            true_step = (supports[:, -1] - supports[:, 0]).float() / float(
                max(int(supports.shape[1]) - 1, 1)
            )
            learner._vec_c51_dz = torch.cat([bin_w, true_step / bin_w], dim=0).contiguous()

    if flags["fused_learner_steps"] and torch.device(learner.device).type == "cuda":
        info["obs_norm_cache"] = _install_obs_norm_cycle_cache(learner)

        if _HAS_TRITON:
            if getattr(learner, "critic_normalize_parameters", True) and hasattr(
                learner.critic, "normalize_parameters"
            ):
                critic_renorm = SonicRowRenormalizer(learner.critic)
                learner.critic.normalize_parameters = critic_renorm
                learner._sonic_critic_renorm = critic_renorm
                info["critic_row_renorm"] = True
            if getattr(learner, "actor_normalize_parameters", True) and hasattr(
                learner.actor, "normalize_parameters"
            ):
                actor_renorm = SonicRowRenormalizer(learner.actor)
                learner.actor.normalize_parameters = actor_renorm
                learner._sonic_actor_renorm = actor_renorm
                info["actor_row_renorm"] = True

            info["table_polyak"] = _install_table_polyak(learner)
            info["table_actor_ema"] = _install_table_actor_ema(learner)

    learner._fast_learner_ops_info = info
    return info


__all__ = [
    "SonicRowRenormalizer",
    "SonicTableLerp",
    "any_fast_learner_opt_enabled",
    "can_use_fused_vector_c51",
    "can_use_half_predictor",
    "critic_half_predictor_enabled",
    "critic_trunk_forward",
    "fast_learner_flags",
    "fast_learner_umbrella_enabled",
    "freeze_critic_in_actor_enabled",
    "fused_learner_steps_enabled",
    "fused_vector_c51_critic_losses",
    "fused_vector_c51_enabled",
    "install_fast_learner_ops",
    "vector_c51_head_log_probs_only",
    "vector_c51_head_raw_lw",
]
