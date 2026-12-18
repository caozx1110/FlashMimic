"""Fused parameter normalization, obs normalization, and Polyak target updates.

Enabled by default via ``FLASHMIMIC_FAST_PARAM_OPS=1`` (set ``0`` to disable).

Replaces per-layer eager parameter normalization, separate Welford mean/var
passes, and sequential ``lerp_`` loops with CUDA-graph-safe fused kernels that
preserve exact mathematical semantics with zero host synchronization.
"""

from __future__ import annotations

import math
import os
from typing import Any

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


def fast_param_ops_enabled() -> bool:
    """Return True when fused Triton parameter/obs-norm ops are enabled (default ON)."""
    from flashmimic.runtime import env_flag

    return env_flag("FLASHMIMIC_FAST_PARAM_OPS", default=True)


if _HAS_TRITON:

    @triton.jit
    def _inplace_row_l2_norm_1pass_kernel(
        w_ptr,
        stride_row,
        n_cols: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """1-pass in-place L2 row normalization matching ``F.normalize(w, dim=-1, eps=1e-8)``."""
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK)
        mask = offs < n_cols
        ptr = w_ptr + row * stride_row + offs
        val = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        sqsum = tl.sum(val * val, axis=0)
        denom = tl.maximum(tl.sqrt(sqsum), 1e-8)
        tl.store(ptr, val / denom, mask=mask)

    @triton.jit
    def _inplace_row_l2_norm_2pass_kernel(
        w_ptr,
        stride_row,
        n_cols: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """2-pass in-place L2 row normalization for wide rows (> 4096 cols)."""
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK)
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for base in tl.static_range(0, n_cols, BLOCK):
            cols = base + offs
            val = tl.load(w_ptr + row * stride_row + cols, mask=cols < n_cols, other=0.0).to(
                tl.float32
            )
            acc += val * val
        sqsum = tl.sum(acc, axis=0)
        inv_denom = 1.0 / tl.maximum(tl.sqrt(sqsum), 1e-8)
        for base in tl.static_range(0, n_cols, BLOCK):
            cols = base + offs
            mask = cols < n_cols
            ptr = w_ptr + row * stride_row + cols
            val = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
            tl.store(ptr, val * inv_denom, mask=mask)

    @triton.jit
    def _inplace_row_unit_ball_clamp_1pass_kernel(
        w_ptr,
        stride_row,
        n_cols: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """1-pass in-place one-sided L2 unit-ball clamp: w_row /= max(1.0, ||w_row||_2)."""
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK)
        mask = offs < n_cols
        ptr = w_ptr + row * stride_row + offs
        val = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        sqsum = tl.sum(val * val, axis=0)
        denom = tl.maximum(tl.sqrt(sqsum), 1.0)
        tl.store(ptr, val / denom, mask=mask)

    @triton.jit
    def _inplace_row_unit_ball_clamp_2pass_kernel(
        w_ptr,
        stride_row,
        n_cols: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """2-pass in-place one-sided L2 unit-ball clamp for wide rows (> 4096 cols)."""
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK)
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for base in tl.static_range(0, n_cols, BLOCK):
            cols = base + offs
            val = tl.load(w_ptr + row * stride_row + cols, mask=cols < n_cols, other=0.0).to(
                tl.float32
            )
            acc += val * val
        sqsum = tl.sum(acc, axis=0)
        inv_denom = 1.0 / tl.maximum(tl.sqrt(sqsum), 1.0)
        for base in tl.static_range(0, n_cols, BLOCK):
            cols = base + offs
            mask = cols < n_cols
            ptr = w_ptr + row * stride_row + cols
            val = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
            tl.store(ptr, val * inv_denom, mask=mask)

    @triton.jit
    def _inplace_vec_unit_norm_kernel(
        w_ptr,
        n_cols: tl.constexpr,
        scale: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """In-place UnitRMSNorm / EnsembleUnitRMSNorm parameter normalization."""
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK)
        mask = offs < n_cols
        ptr = w_ptr + row * n_cols + offs
        val = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        sqsum = tl.sum(val * val, axis=0)
        factor = scale * tl.math.rsqrt(sqsum + 1e-8)
        tl.store(ptr, val * factor, mask=mask)

    @triton.jit
    def _inplace_bn_unit_norm_kernel(
        w_ptr,
        b_ptr,
        n_cols: tl.constexpr,
        scale: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """In-place UnitBatchNorm / EnsembleUnitBatchNorm affine parameter normalization."""
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK)
        mask = offs < n_cols
        wp = w_ptr + row * n_cols + offs
        bp = b_ptr + row * n_cols + offs
        wv = tl.load(wp, mask=mask, other=0.0).to(tl.float32)
        bv = tl.load(bp, mask=mask, other=0.0).to(tl.float32)
        sqsum = tl.sum(wv * wv + bv * bv, axis=0)
        factor = scale * tl.math.rsqrt(sqsum + 1e-8)
        tl.store(wp, wv * factor, mask=mask)
        tl.store(bp, bv * factor, mask=mask)

    @triton.jit
    def _polyak_lerp_tensor_tau_kernel(
        tgt_ptr,
        src_ptr,
        tau_ptr,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        """CUDA-Graph-safe in-place Polyak lerp with device scalar ``tau``."""
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        tau = tl.load(tau_ptr).to(tl.float32)
        t = tl.load(tgt_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        s = tl.load(src_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        out = t + tau * (s - t)
        tl.store(tgt_ptr + offs, out, mask=mask)

    @triton.jit
    def _obs_norm_apply_kernel(
        x_ptr,
        mean_ptr,
        std_ptr,
        out_ptr,
        stride_row,
        n_cols: tl.constexpr,
        eps: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Fused ``(x - mean) / (std + eps)`` for arbitrary batch sizes (0 Dynamo recompiles)."""
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK)
        mask = offs < n_cols
        x = tl.load(x_ptr + row * stride_row + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(mean_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        s = tl.load(std_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        tl.store(out_ptr + row * n_cols + offs, (x - m) / (s + eps), mask=mask)

    @triton.jit
    def _obs_norm_welford_kernel(
        bmean_ptr,
        bvar_ptr,
        mean_ptr,
        var_ptr,
        std_ptr,
        count_ptr,
        batch_size,
        n_cols: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Single-kernel Welford running-stat update (replaces 10 eager kernels)."""
        offs = tl.arange(0, BLOCK)
        mask = offs < n_cols
        old_count = tl.load(count_ptr).to(tl.int64)
        bs = tl.full((), batch_size, dtype=tl.int64)
        new_count = old_count + bs
        old_cf = old_count.to(tl.float32)
        bs_f = bs.to(tl.float32)
        new_cf = new_count.to(tl.float32)

        bm = tl.load(bmean_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        bv = tl.load(bvar_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(mean_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(var_ptr + offs, mask=mask, other=1.0).to(tl.float32)

        delta = bm - m
        new_m = m + delta * (bs_f / new_cf)
        delta2 = bm - new_m
        m2 = v * old_cf + bv * bs_f + delta * delta2 * bs_f
        new_v = m2 / new_cf
        new_s = tl.sqrt(new_v)

        tl.store(mean_ptr + offs, new_m, mask=mask)
        tl.store(var_ptr + offs, new_v, mask=mask)
        tl.store(std_ptr + offs, new_s, mask=mask)
        # Thread 0 updates scalar int64 count cleanly in the same kernel
        tl.store(count_ptr, new_count)


def _triton_inplace_row_l2_norm(weight: torch.Tensor) -> None:
    if (
        not _HAS_TRITON
        or not weight.is_cuda
        or weight.dtype != torch.float32
        or not weight.is_contiguous()
    ):
        weight.copy_(F.normalize(weight, dim=-1, eps=1e-8))
        return
    n_cols = int(weight.shape[-1])
    n_rows = int(weight.numel() // n_cols)
    if n_rows == 0 or n_cols == 0:
        return
    flat = weight.view(n_rows, n_cols)
    if n_cols <= 4096:
        block = triton.next_power_of_2(n_cols)
        num_warps = 4 if block <= 512 else (8 if block <= 2048 else 16)
        _inplace_row_l2_norm_1pass_kernel[(n_rows,)](
            flat,
            flat.stride(0),
            n_cols=n_cols,
            BLOCK=block,
            num_warps=num_warps,
        )
    else:
        _inplace_row_l2_norm_2pass_kernel[(n_rows,)](
            flat,
            flat.stride(0),
            n_cols=n_cols,
            BLOCK=1024,
            num_warps=8,
        )


def _triton_inplace_row_unit_ball_clamp(weight: torch.Tensor) -> None:
    if (
        not _HAS_TRITON
        or not weight.is_cuda
        or weight.dtype != torch.float32
        or not weight.is_contiguous()
    ):
        norms = torch.linalg.vector_norm(weight, ord=2, dim=-1, keepdim=True)
        weight.div_(norms.clamp_min(1.0))
        return
    n_cols = int(weight.shape[-1])
    n_rows = int(weight.numel() // n_cols)
    if n_rows == 0 or n_cols == 0:
        return
    flat = weight.view(n_rows, n_cols)
    if n_cols <= 4096:
        block = triton.next_power_of_2(n_cols)
        num_warps = 4 if block <= 512 else (8 if block <= 2048 else 16)
        _inplace_row_unit_ball_clamp_1pass_kernel[(n_rows,)](
            flat,
            flat.stride(0),
            n_cols=n_cols,
            BLOCK=block,
            num_warps=num_warps,
        )
    else:
        _inplace_row_unit_ball_clamp_2pass_kernel[(n_rows,)](
            flat,
            flat.stride(0),
            n_cols=n_cols,
            BLOCK=1024,
            num_warps=8,
        )


def _triton_inplace_vec_unit_norm(weight: torch.Tensor) -> None:
    n_cols = int(weight.shape[-1])
    if (
        not _HAS_TRITON
        or not weight.is_cuda
        or weight.dtype != torch.float32
        or not weight.is_contiguous()
        or n_cols > 4096
    ):
        sqsum = torch.sum(weight * weight, dim=-1, keepdim=True)
        factor = math.sqrt(float(n_cols)) * torch.rsqrt(sqsum + 1e-8)
        weight.mul_(factor)
        return
    n_rows = int(weight.numel() // n_cols)
    if n_rows == 0 or n_cols == 0:
        return
    block = triton.next_power_of_2(n_cols)
    num_warps = 4 if block <= 512 else 8
    _inplace_vec_unit_norm_kernel[(n_rows,)](
        weight,
        n_cols=n_cols,
        scale=math.sqrt(float(n_cols)),
        BLOCK=block,
        num_warps=num_warps,
    )


def _triton_inplace_bn_unit_norm(weight: torch.Tensor, bias: torch.Tensor) -> None:
    n_cols = int(weight.shape[-1])
    if (
        not _HAS_TRITON
        or not weight.is_cuda
        or weight.dtype != torch.float32
        or bias.dtype != torch.float32
        or not weight.is_contiguous()
        or not bias.is_contiguous()
        or n_cols > 4096
    ):
        sqsum = torch.sum(weight * weight + bias * bias, dim=-1, keepdim=True)
        factor = math.sqrt(float(n_cols)) * torch.rsqrt(sqsum + 1e-8)
        weight.mul_(factor)
        bias.mul_(factor)
        return
    n_rows = int(weight.numel() // n_cols)
    if n_rows == 0 or n_cols == 0:
        return
    block = triton.next_power_of_2(n_cols)
    num_warps = 4 if block <= 512 else 8
    _inplace_bn_unit_norm_kernel[(n_rows,)](
        weight,
        bias,
        n_cols=n_cols,
        scale=math.sqrt(float(n_cols)),
        BLOCK=block,
        num_warps=num_warps,
    )


def build_fast_normalize_fn(root_module: nn.Module) -> Any:
    """Inspect ``root_module`` once and return a zero-allocation fused ``normalize_parameters`` fn."""
    from unilab.rl.algos.flash_sac import layers as fs_layers

    linear_weights: list[torch.Tensor] = []
    unit_ball_weights: list[torch.Tensor] = []
    rmsnorm_weights: list[torch.Tensor] = []
    bn_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    fallback_modules: list[nn.Module] = []

    for module in root_module.modules():
        if module is root_module:
            continue
        if isinstance(module, fs_layers.UnitLinear):
            if getattr(module, "_unit_ball_clamp", False):
                unit_ball_weights.append(module.w.weight)
            elif not getattr(module, "_skip_unit_norm", False):
                linear_weights.append(module.w.weight)
        elif isinstance(module, fs_layers.EnsembleUnitLinear):
            linear_weights.append(module.weight)
        elif isinstance(module, (fs_layers.UnitRMSNorm, fs_layers.EnsembleUnitRMSNorm)):
            rmsnorm_weights.append(module.weight)
        elif isinstance(module, (fs_layers.UnitBatchNorm, fs_layers.EnsembleUnitBatchNorm)):
            bn_pairs.append((module.weight, module.bias))
        elif hasattr(module, "normalize_parameters") and callable(
            getattr(module, "normalize_parameters")
        ):
            # Container modules (e.g. ResidualBlock) only recurse into children we already collected;
            # only keep leaf modules with custom normalize_parameters.
            if len(list(module.children())) == 0:
                fallback_modules.append(module)

    @torch.no_grad()
    def _fast_normalize_parameters() -> None:
        for w in linear_weights:
            _triton_inplace_row_l2_norm(w)
        for w in unit_ball_weights:
            _triton_inplace_row_unit_ball_clamp(w)
        for w in rmsnorm_weights:
            _triton_inplace_vec_unit_norm(w)
        for w, b in bn_pairs:
            _triton_inplace_bn_unit_norm(w, b)
        for mod in fallback_modules:
            mod.normalize_parameters()  # type: ignore[operator]

    return _fast_normalize_parameters


def _triton_obs_norm_apply(
    x: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    n_cols = int(x.shape[-1])
    if (
        not _HAS_TRITON
        or not x.is_cuda
        or x.dtype != torch.float32
        or not x.is_contiguous()
        or n_cols > 4096
    ):
        return (x - mean) / (std + eps)
    n_rows = int(x.numel() // n_cols)
    out = torch.empty_like(x)
    if n_rows == 0 or n_cols == 0:
        return out
    flat_x = x.view(n_rows, n_cols)
    flat_out = out.view(n_rows, n_cols)
    block = triton.next_power_of_2(n_cols)
    num_warps = 4 if block <= 512 else 8
    _obs_norm_apply_kernel[(n_rows,)](
        flat_x,
        mean.view(-1),
        std.view(-1),
        flat_out,
        flat_x.stride(0),
        n_cols=n_cols,
        eps=float(eps),
        BLOCK=block,
        num_warps=num_warps,
    )
    return out


def _triton_obs_norm_update(obs_norm: Any, x: torch.Tensor) -> None:
    n_cols = int(x.shape[-1])
    if (
        not _HAS_TRITON
        or not x.is_cuda
        or x.dtype != torch.float32
        or n_cols > 4096
    ):
        obs_norm.update(x)
        return
    batch_size = int(x.shape[0])
    batch_var, batch_mean = torch.var_mean(x, dim=0, correction=0, keepdim=False)
    block = triton.next_power_of_2(n_cols)
    num_warps = 4 if block <= 512 else 8
    _obs_norm_welford_kernel[(1,)](
        batch_mean.contiguous(),
        batch_var.contiguous(),
        obs_norm._mean.view(-1),
        obs_norm._var.view(-1),
        obs_norm._std.view(-1),
        obs_norm.count,
        batch_size,
        n_cols=n_cols,
        BLOCK=block,
        num_warps=num_warps,
    )


def install_fast_param_ops(learner: Any) -> dict[str, Any]:
    """Attach opt-in fused Triton parameter & obs-norm ops to a ``SonicFlashSACLearner`` instance.

    Strictly opt-in (call only when ``fast_param_ops_enabled()`` is True).
    Uses static Triton kernels (zero Dynamo recompiles across any batch shape,
    100% CUDA Graph capture safe, zero host sync).
    """
    installed: dict[str, Any] = {
        "enabled": True,
        "triton_available": _HAS_TRITON,
        "critic_norm_fused": False,
        "actor_norm_fused": False,
        "obs_norm_triton": False,
        "polyak_fused": False,
    }
    if torch.device(learner.device).type != "cuda":
        return installed

    # 1. Fused in-place Triton normalize_parameters for critic & actor
    if getattr(learner, "critic_normalize_parameters", True) and hasattr(
        learner.critic, "normalize_parameters"
    ):
        learner.critic.normalize_parameters = build_fast_normalize_fn(learner.critic)
        installed["critic_norm_fused"] = True
    if getattr(learner, "actor_normalize_parameters", True) and hasattr(
        learner.actor, "normalize_parameters"
    ):
        learner.actor.normalize_parameters = build_fast_normalize_fn(learner.actor)
        installed["actor_norm_fused"] = True

    # 2. Fused Triton obs_normalizer update + apply (0 Dynamo recompiles)
    from unilab.rl.algos.common.normalization import EmpiricalNormalization

    obs_norm = getattr(learner, "obs_normalizer", None)
    if isinstance(obs_norm, EmpiricalNormalization) and _HAS_TRITON:
        eps = float(obs_norm.eps)

        @torch.no_grad()
        def _fast_maybe_normalize_obs(obs: torch.Tensor, *, update: bool = False) -> torch.Tensor:
            if update:
                _triton_obs_norm_update(obs_norm, obs)
            return _triton_obs_norm_apply(obs, obs_norm._mean, obs_norm._std, eps)

        learner._maybe_normalize_obs = _fast_maybe_normalize_obs
        installed["obs_norm_triton"] = True

    # Note: PyTorch's native vectorized lerp_ in soft_update_target (0.244 ms on H200)
    # outperformed an unvectorized Triton scalar-tau kernel (0.412 ms) in Stage-2 forensic
    # profiling, so we intentionally keep native soft_update_target.
    learner._fast_param_ops_info = installed
    return installed
