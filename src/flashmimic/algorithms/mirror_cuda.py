"""Fused signed permutation and mask selection for packed FP32/FP16 replay views."""

import torch
import triton
import triton.language as tl


@triton.jit
def _masked_mirror(x, mask, perm, sign, out, total, cols: tl.constexpr,
                   width: tl.constexpr, row_stride: tl.constexpr,
                   col_stride: tl.constexpr, upcast_fp32: tl.constexpr,
                   block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    active = i < total
    row = i // cols
    column = i % cols
    col = column % width
    mirrored = tl.load(mask + row, active, other=False)
    source_col = tl.load(perm + col, mirrored, other=0).to(tl.int32)
    factor = tl.load(sign + col, mirrored, other=1.0)
    source = tl.where(mirrored, column - col + source_col, column)
    value = tl.load(x + row.to(tl.int64) * row_stride + source.to(tl.int64) * col_stride,
                    active, other=0.0)
    if upcast_fp32:
        value_f32 = value.to(tl.float32)
        # Preserve the original bits on unselected rows, including signed zeros.
        tl.store(out + i, tl.where(mirrored, value_f32 * factor, value_f32), active)
    else:
        factor_cast = factor.to(value.dtype)
        # Preserve the original bits on unselected rows, including signed zeros.
        tl.store(out + i, tl.where(mirrored, value * factor_cast, value), active)


def masked_mirror(x, mask, perm, sign, *, out_dtype=None):
    if x.dtype not in (torch.float32, torch.float16):
        raise ValueError(f"masked_mirror supports float32 and float16 inputs; got {x.dtype}")
    target_dtype = x.dtype if out_dtype is None else out_dtype
    if target_dtype not in (x.dtype, torch.float32):
        raise ValueError(
            f"masked_mirror unsupported out_dtype={target_dtype} for input dtype={x.dtype}"
        )
    out = torch.empty(x.shape, device=x.device, dtype=target_dtype)
    block = 512
    upcast_fp32 = target_dtype == torch.float32 and x.dtype != torch.float32
    with torch.cuda.device(x.device):
        _masked_mirror[(triton.cdiv(x.numel(), block),)](
            x, mask, perm, sign, out, x.numel(), x.shape[-1], perm.numel(),
            *x.stride(), upcast_fp32, block,
        )
    return out
