"""CUDA-only 1-pass wide-row (>4096 cols) fused Triton replay gather kernels.

Supports arbitrary row widths (including WBSCAPS 7,616 columns > 4,096 where
single-block kernels cannot cover a row) by loading per-row indices and
authoritative FP32 scalars once into registers per program and sweeping columns
in a single static-tiled pass with FP16->FP32 upcast and scalar overlay.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def pack_three(
    storage, scalars, indices, packed, out, frontier, initialized,
    CAP: tl.constexpr, ENVS: tl.constexpr, SW: tl.constexpr, OW: tl.constexpr,
    OBS: tl.constexpr, CRITIC: tl.constexpr, R: tl.constexpr, D: tl.constexpr,
    T: tl.constexpr, OBS_START: tl.constexpr, NEXT_OBS: tl.constexpr, NEXT_CRITIC: tl.constexpr,
    HAS_SCALARS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # With best's full replay ring, row * SW exceeds the int32 range.
    # Single program per row: load indices + authoritative FP32 scalars once into
    # registers, then stream across arbitrarily wide rows (e.g. 7,616 cols) in 1 pass.
    row = tl.program_id(0).to(tl.int64)
    start = tl.load(indices + row).to(tl.int64)
    s1 = (start + ENVS) % CAP
    s2 = (start + 2 * ENVS) % CAP
    row0 = storage + start * SW
    row1 = storage + s1 * SW
    row2 = storage + s2 * SW
    distance = (frontier.to(tl.int64) - start + CAP) % CAP
    if HAS_SCALARS:
        done0 = tl.load(scalars + start * 3 + 1)
        active1 = initialized & (distance >= ENVS) & ~(done0 > 0.5)
        done1 = tl.load(scalars + s1 * 3 + 1, active1, other=0.0)
    else:
        done0 = tl.load(row0 + D)
        active1 = initialized & (distance >= ENVS) & ~(done0 > 0.5)
        done1 = tl.load(row1 + D, active1, other=0.0)
    active2 = active1 & (distance >= 2 * ENVS) & ~(done1 > 0.5)
    tail_idx = tl.where(active2, s2, tl.where(active1, s1, start))
    tail = storage + tail_idx * SW

    if HAS_SCALARS:
        rew0_s = tl.load(scalars + start * 3 + 0)
        trunc0_s = tl.load(scalars + start * 3 + 2)
        reward1 = tl.load(scalars + s1 * 3 + 0, active1, other=0.0)
        reward2 = tl.load(scalars + s2 * 3 + 0, active2, other=0.0)
        tail_done = tl.load(scalars + tail_idx * 3 + 1)
        tail_trunc = tl.load(scalars + tail_idx * 3 + 2)
    else:
        rew0_s = tl.load(row0 + R)
        trunc0_s = tl.load(row0 + T)
        reward1 = tl.load(row1 + R, active1, other=0.0)
        reward2 = tl.load(row2 + R, active2, other=0.0)
        tail_done = tl.load(tail + D)
        tail_trunc = tl.load(tail + T)

    MAX_W: tl.constexpr = SW if SW > OW else OW
    offs = tl.arange(0, BLOCK)
    for base in tl.static_range(0, MAX_W, BLOCK):
        col = base + offs
        if base < SW:
            first = tl.load(row0 + col, col < SW, other=0.0).to(tl.float32)
            if HAS_SCALARS:
                if (R >= base) and (R < base + BLOCK):
                    first = tl.where(col == R, rew0_s, first)
                if (D >= base) and (D < base + BLOCK):
                    first = tl.where(col == D, done0, first)
                if (T >= base) and (T < base + BLOCK):
                    first = tl.where(col == T, trunc0_s, first)
            tl.store(packed + row * SW + col, first, col < SW)

        if base < OW:
            next_obs = (col >= 8) & (col < 8 + OBS)
            next_critic = (col >= 8 + OBS) & (col < 8 + OBS + CRITIC)
            mid_offset = col - (8 + OBS + CRITIC)
            middle1 = (mid_offset >= 0) & (mid_offset < OBS)
            middle2 = (mid_offset >= OBS) & (mid_offset < 2 * OBS)
            obs_address = tl.where(
                middle2, row2 + OBS_START + mid_offset - OBS, row1 + OBS_START + mid_offset
            )
            tail_address = tail + tl.where(
                next_obs, NEXT_OBS + col - 8, NEXT_CRITIC + col - 8 - OBS
            )
            address = tl.where(next_obs | next_critic, tail_address, obs_address)
            active = next_obs | next_critic | (middle1 & active1) | (middle2 & active2)
            value = tl.load(address, active, other=0.0).to(tl.float32)
            if base == 0:
                value = tl.where(col == 0, rew0_s, value)
                value = tl.where(col == 1, reward1, value)
                value = tl.where(col == 2, reward2, value)
                value = tl.where(col == 3, 1.0, value)
                value = tl.where(col == 4, active1.to(tl.float32), value)
                value = tl.where(col == 5, active2.to(tl.float32), value)
                value = tl.where(col == 6, tail_done, value)
                value = tl.where(col == 7, tail_trunc, value)
            tl.store(out + row * OW + col, value, col < OW)


@triton.jit
def pack_one_wide(
    storage, scalars, indices, out,
    SW: tl.constexpr, R: tl.constexpr, D: tl.constexpr, T: tl.constexpr,
    HAS_SCALARS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """1-pass wide-row FP16->FP32 + FP32 scalar register-fused single-step gather."""
    row = tl.program_id(0).to(tl.int64)
    src_idx = tl.load(indices + row).to(tl.int64)
    src = storage + src_idx * SW
    dst = out + row * SW
    if HAS_SCALARS:
        rew_s = tl.load(scalars + src_idx * 3 + 0)
        done_s = tl.load(scalars + src_idx * 3 + 1)
        trunc_s = tl.load(scalars + src_idx * 3 + 2)
    else:
        rew_s = 0.0
        done_s = 0.0
        trunc_s = 0.0
    offs = tl.arange(0, BLOCK)
    for base in tl.static_range(0, SW, BLOCK):
        col = base + offs
        val = tl.load(src + col, col < SW, other=0.0).to(tl.float32)
        if HAS_SCALARS:
            if (R >= base) and (R < base + BLOCK):
                val = tl.where(col == R, rew_s, val)
            if (D >= base) and (D < base + BLOCK):
                val = tl.where(col == D, done_s, val)
            if (T >= base) and (T < base + BLOCK):
                val = tl.where(col == T, trunc_s, val)
        tl.store(dst + col, val, col < SW)


def gather_packed_rows_triton(
    storage: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
    *,
    rew_col: int,
    done_col: int,
    trunc_col: int,
    scalars: torch.Tensor | None = None,
) -> None:
    """1-pass wide-row (>4096) FP16->FP32 + FP32 scalar fused gather on CUDA."""
    cap, sw = storage.shape
    if storage.dtype != torch.float32 and scalars is None:
        raise ValueError(
            f"gather_packed_rows_triton with storage dtype {storage.dtype} requires authoritative float32 scalars"
        )
    if out.dtype != torch.float32:
        raise ValueError(f"gather_packed_rows_triton requires float32 output; got {out.dtype}")
    has_scalars = scalars is not None
    if has_scalars and (scalars.dtype != torch.float32 or scalars.shape != (cap, 3)):
        raise ValueError(
            f"gather_packed_rows_triton scalars must have shape ({cap}, 3) and dtype float32; "
            f"got {tuple(scalars.shape)} {scalars.dtype}"
        )
    if indices.numel() == 0:
        return
    scalars_ptr = scalars if has_scalars else storage
    block = 4096
    pack_one_wide[(indices.numel(),)](
        storage,
        scalars_ptr,
        indices,
        out,
        sw,
        int(rew_col),
        int(done_col),
        int(trunc_col),
        has_scalars,
        block,
        num_warps=8,
    )


def gather_three_step_triton(storage, indices, packed, out, *, pointer, envs, rb, scalars=None):
    """Gather one-step and three-step replay fields in 1 pass on the current CUDA stream."""
    cap, sw = storage.shape
    if storage.dtype != torch.float32 and scalars is None:
        raise ValueError(
            f"gather_three_step_triton with storage dtype {storage.dtype} requires authoritative float32 scalars"
        )
    if packed.dtype != torch.float32 or out.dtype != torch.float32:
        raise ValueError(
            f"gather_three_step_triton requires float32 outputs; got packed={packed.dtype}, out={out.dtype}"
        )
    has_scalars = scalars is not None
    if has_scalars:
        if scalars.dtype != torch.float32 or scalars.shape != (cap, 3):
            raise ValueError(
                f"gather_three_step_triton scalars must have shape ({cap}, 3) and dtype float32; "
                f"got {tuple(scalars.shape)} {scalars.dtype}"
            )
    if indices.numel() == 0:
        return
    scalars_ptr = scalars if has_scalars else storage
    block = 4096
    ow = out.shape[1]
    pack_three[(indices.numel(),)](
        storage, scalars_ptr, indices, packed, out, (pointer - 1) % cap, pointer > 0,
        cap, envs, sw, ow, rb._obs_dim, rb._critic_dim, rb._rew_col,
        rb._done_col, rb._trunc_col, rb._obs_sl.start, rb._nobs_sl.start,
        rb._ncritic_sl.start if rb._critic_dim else 0,
        has_scalars,
        block, num_warps=8,
    )


@triton.jit
def pack_three_mirror_direct(
    storage, scalars, indices, mirror_mask,
    actor_perm, actor_sign, critic_perm, critic_sign, action_perm, action_sign,
    out_obs, out_nobs, out_critic, out_ncritic, out_act,
    out_rew, out_done, out_trunc,
    out_nstep_rew, out_nstep_act, out_nstep_done, out_nstep_trunc,
    out_nstep_nobs, out_nstep_ncritic, out_nstep_mid,
    frontier, initialized,
    CAP: tl.constexpr, ENVS: tl.constexpr, SW: tl.constexpr,
    OBS: tl.constexpr, CRITIC: tl.constexpr, ACT: tl.constexpr,
    OBS_OFF: tl.constexpr, CRITIC_OFF: tl.constexpr, ACT_OFF: tl.constexpr,
    R: tl.constexpr, D: tl.constexpr, T: tl.constexpr,
    NOBS_OFF: tl.constexpr, NCRITIC_OFF: tl.constexpr,
    HAS_SCALARS: tl.constexpr, BLOCK: tl.constexpr,
):
    """1-pass fused n_step=3 FP16->FP32 gather + MirrorFuse directly into static_batch."""
    row = tl.program_id(0).to(tl.int64)
    start = tl.load(indices + row).to(tl.int64)
    mirrored = tl.load(mirror_mask + row).to(tl.int1)
    s1, s2 = (start + ENVS) % CAP, (start + 2 * ENVS) % CAP
    row0, row1, row2 = storage + start * SW, storage + s1 * SW, storage + s2 * SW
    distance = (frontier.to(tl.int64) - start + CAP) % CAP
    if HAS_SCALARS:
        done0 = tl.load(scalars + start * 3 + 1)
        active1 = initialized & (distance >= ENVS) & ~(done0 > 0.5)
        done1 = tl.load(scalars + s1 * 3 + 1, active1, other=0.0)
        active2 = active1 & (distance >= 2 * ENVS) & ~(done1 > 0.5)
        tail_idx = tl.where(active2, s2, tl.where(active1, s1, start))
        rew0_s, trunc0_s = tl.load(scalars + start * 3 + 0), tl.load(scalars + start * 3 + 2)
        reward1 = tl.load(scalars + s1 * 3 + 0, active1, other=0.0)
        reward2 = tl.load(scalars + s2 * 3 + 0, active2, other=0.0)
        tail_done, tail_trunc = tl.load(scalars + tail_idx * 3 + 1), tl.load(scalars + tail_idx * 3 + 2)
    else:
        done0 = tl.load(row0 + D).to(tl.float32)
        active1 = initialized & (distance >= ENVS) & ~(done0 > 0.5)
        done1 = tl.load(row1 + D, active1, other=0.0).to(tl.float32)
        active2 = active1 & (distance >= 2 * ENVS) & ~(done1 > 0.5)
        tail_idx = tl.where(active2, s2, tl.where(active1, s1, start))
        rew0_s, trunc0_s = tl.load(row0 + R).to(tl.float32), tl.load(row0 + T).to(tl.float32)
        reward1 = tl.load(row1 + R, active1, other=0.0).to(tl.float32)
        reward2 = tl.load(row2 + R, active2, other=0.0).to(tl.float32)
        tail_done = tl.load(storage + tail_idx * SW + D).to(tl.float32)
        tail_trunc = tl.load(storage + tail_idx * SW + T).to(tl.float32)
    tail = storage + tail_idx * SW
    tl.store(out_rew + row, rew0_s)
    tl.store(out_done + row, done0)
    tl.store(out_trunc + row, trunc0_s)
    tl.store(out_nstep_rew + row * 3 + 0, rew0_s)
    tl.store(out_nstep_rew + row * 3 + 1, reward1)
    tl.store(out_nstep_rew + row * 3 + 2, reward2)
    tl.store(out_nstep_act + row * 3 + 0, 1.0)
    tl.store(out_nstep_act + row * 3 + 1, active1.to(tl.float32))
    tl.store(out_nstep_act + row * 3 + 2, active2.to(tl.float32))
    tl.store(out_nstep_done + row, tail_done)
    tl.store(out_nstep_trunc + row, tail_trunc)
    offs_a = tl.arange(0, 64)
    am = offs_a < ACT
    ap = tl.where(mirrored, tl.load(action_perm + offs_a, am & mirrored, other=0).to(tl.int64), offs_a.to(tl.int64))
    asgn = tl.load(action_sign + offs_a, am & mirrored, other=1.0)
    aval = tl.load(row0 + ACT_OFF + ap, am, other=0.0).to(tl.float32)
    tl.store(out_act + row * ACT + offs_a, tl.where(mirrored, aval * asgn, aval), am)
    offs = tl.arange(0, BLOCK)
    for base in tl.static_range(0, OBS, BLOCK):
        col = base + offs
        m = col < OBS
        src = tl.where(mirrored, tl.load(actor_perm + col, m & mirrored, other=0).to(tl.int64), col.to(tl.int64))
        sgn = tl.load(actor_sign + col, m & mirrored, other=1.0)
        v0 = tl.load(row0 + OBS_OFF + src, m, other=0.0).to(tl.float32)
        tl.store(out_obs + row * OBS + col, tl.where(mirrored, v0 * sgn, v0), m)
        vn = tl.load(row0 + NOBS_OFF + src, m, other=0.0).to(tl.float32)
        tl.store(out_nobs + row * OBS + col, tl.where(mirrored, vn * sgn, vn), m)
        vtn = tl.load(tail + NOBS_OFF + src, m, other=0.0).to(tl.float32)
        tl.store(out_nstep_nobs + row * OBS + col, tl.where(mirrored, vtn * sgn, vtn), m)
        vm1 = tl.load(row1 + OBS_OFF + src, m & active1, other=0.0).to(tl.float32)
        tl.store(out_nstep_mid + row * (2 * OBS) + col, tl.where(mirrored, vm1 * sgn, vm1), m)
        vm2 = tl.load(row2 + OBS_OFF + src, m & active2, other=0.0).to(tl.float32)
        tl.store(out_nstep_mid + row * (2 * OBS) + OBS + col, tl.where(mirrored, vm2 * sgn, vm2), m)
    for base in tl.static_range(0, CRITIC, BLOCK):
        col = base + offs
        m = col < CRITIC
        src = tl.where(mirrored, tl.load(critic_perm + col, m & mirrored, other=0).to(tl.int64), col.to(tl.int64))
        sgn = tl.load(critic_sign + col, m & mirrored, other=1.0)
        vc = tl.load(row0 + CRITIC_OFF + src, m, other=0.0).to(tl.float32)
        tl.store(out_critic + row * CRITIC + col, tl.where(mirrored, vc * sgn, vc), m)
        vnc = tl.load(row0 + NCRITIC_OFF + src, m, other=0.0).to(tl.float32)
        tl.store(out_ncritic + row * CRITIC + col, tl.where(mirrored, vnc * sgn, vnc), m)
        vtnc = tl.load(tail + NCRITIC_OFF + src, m, other=0.0).to(tl.float32)
        tl.store(out_nstep_ncritic + row * CRITIC + col, tl.where(mirrored, vtnc * sgn, vtnc), m)


def gather_three_step_mirror_direct(
    storage, indices, mirror_mask, tables, target, *, pointer, envs, rb, scalars=None,
):
    """Fused 1-pass gather + MirrorFuse directly into contiguous static_batch tensors."""
    cap, sw = storage.shape
    if indices.numel() == 0:
        return
    has_scalars = scalars is not None
    scalars_ptr = scalars if has_scalars else storage
    ap, asgn = tables["actor"]
    cp, csgn = tables["critic"]
    actp, actsgn = tables["action"]
    if (
        int(ap.numel()) != rb._obs_dim
        or int(cp.numel()) != rb._critic_dim
        or int(actp.numel()) != rb._action_dim
    ):
        raise ValueError(
            f"Fused mirror table size mismatch: actor={ap.numel()}/{rb._obs_dim}, "
            f"critic={cp.numel()}/{rb._critic_dim}, action={actp.numel()}/{rb._action_dim}"
        )
    pack_three_mirror_direct[(indices.numel(),)](
        storage, scalars_ptr, indices, mirror_mask,
        ap, asgn, cp, csgn, actp, actsgn,
        target["obs"], target["next_obs"], target["critic"], target["next_critic"], target["actions"],
        target["rewards"], target["dones"], target["truncated"],
        target["nstep_rewards"], target["nstep_active"], target["nstep_dones"], target["nstep_truncated"],
        target["nstep_next_obs"], target["nstep_next_critic"], target["nstep_mid_obs"],
        (pointer - 1) % cap, pointer > 0,
        cap, envs, sw, rb._obs_dim, rb._critic_dim, rb._action_dim,
        rb._obs_sl.start, rb._critic_sl.start, rb._act_sl.start,
        rb._rew_col, rb._done_col, rb._trunc_col, rb._nobs_sl.start, rb._ncritic_sl.start,
        has_scalars, 512, num_warps=8,
    )


@triton.jit
def pack_three_mirror_direct_devptr(
    storage, scalars, vec_rewards, indices, mirror_mask,
    actor_perm, actor_sign, critic_perm, critic_sign, action_perm, action_sign,
    out_obs, out_nobs, out_critic, out_ncritic, out_act,
    out_rew, out_done, out_trunc,
    out_nstep_rew, out_nstep_act, out_nstep_done, out_nstep_trunc,
    out_nstep_nobs, out_nstep_ncritic, out_nstep_mid,
    out_nstep_vec_rew,
    ptr_dev,
    CAP: tl.constexpr, ENVS: tl.constexpr, SW: tl.constexpr,
    OBS: tl.constexpr, CRITIC: tl.constexpr, ACT: tl.constexpr,
    OBS_OFF: tl.constexpr, CRITIC_OFF: tl.constexpr, ACT_OFF: tl.constexpr,
    R: tl.constexpr, D: tl.constexpr, T: tl.constexpr,
    NOBS_OFF: tl.constexpr, NCRITIC_OFF: tl.constexpr,
    HAS_SCALARS: tl.constexpr, HAS_VEC_REW: tl.constexpr, VEC_DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """CUDA-Graph-capturable 1-pass n_step=3 gather + MirrorFuse + vec_rewards using device ptr."""
    row = tl.program_id(0).to(tl.int64)
    pointer = tl.load(ptr_dev).to(tl.int64)
    initialized = pointer > 0
    frontier = (pointer - 1) % CAP
    start = tl.load(indices + row).to(tl.int64)
    mirrored = tl.load(mirror_mask + row).to(tl.int1)
    s1, s2 = (start + ENVS) % CAP, (start + 2 * ENVS) % CAP
    row0, row1, row2 = storage + start * SW, storage + s1 * SW, storage + s2 * SW
    distance = (frontier - start + CAP) % CAP
    if HAS_SCALARS:
        done0 = tl.load(scalars + start * 3 + 1)
        active1 = initialized & (distance >= ENVS) & ~(done0 > 0.5)
        done1 = tl.load(scalars + s1 * 3 + 1, active1, other=0.0)
        active2 = active1 & (distance >= 2 * ENVS) & ~(done1 > 0.5)
        tail_idx = tl.where(active2, s2, tl.where(active1, s1, start))
        rew0_s, trunc0_s = tl.load(scalars + start * 3 + 0), tl.load(scalars + start * 3 + 2)
        reward1 = tl.load(scalars + s1 * 3 + 0, active1, other=0.0)
        reward2 = tl.load(scalars + s2 * 3 + 0, active2, other=0.0)
        tail_done, tail_trunc = tl.load(scalars + tail_idx * 3 + 1), tl.load(scalars + tail_idx * 3 + 2)
    else:
        done0 = tl.load(row0 + D).to(tl.float32)
        active1 = initialized & (distance >= ENVS) & ~(done0 > 0.5)
        done1 = tl.load(row1 + D, active1, other=0.0).to(tl.float32)
        active2 = active1 & (distance >= 2 * ENVS) & ~(done1 > 0.5)
        tail_idx = tl.where(active2, s2, tl.where(active1, s1, start))
        rew0_s, trunc0_s = tl.load(row0 + R).to(tl.float32), tl.load(row0 + T).to(tl.float32)
        reward1 = tl.load(row1 + R, active1, other=0.0).to(tl.float32)
        reward2 = tl.load(row2 + R, active2, other=0.0).to(tl.float32)
        tail_done = tl.load(storage + tail_idx * SW + D).to(tl.float32)
        tail_trunc = tl.load(storage + tail_idx * SW + T).to(tl.float32)
    tail = storage + tail_idx * SW
    tl.store(out_rew + row, rew0_s)
    tl.store(out_done + row, done0)
    tl.store(out_trunc + row, trunc0_s)
    tl.store(out_nstep_rew + row * 3 + 0, rew0_s)
    tl.store(out_nstep_rew + row * 3 + 1, reward1)
    tl.store(out_nstep_rew + row * 3 + 2, reward2)
    tl.store(out_nstep_act + row * 3 + 0, 1.0)
    tl.store(out_nstep_act + row * 3 + 1, active1.to(tl.float32))
    tl.store(out_nstep_act + row * 3 + 2, active2.to(tl.float32))
    tl.store(out_nstep_done + row, tail_done)
    tl.store(out_nstep_trunc + row, tail_trunc)
    if HAS_VEC_REW:
        for ch in tl.static_range(0, VEC_DIM):
            vr0 = tl.load(vec_rewards + start * VEC_DIM + ch)
            vr1 = tl.load(vec_rewards + s1 * VEC_DIM + ch, active1, other=0.0)
            vr2 = tl.load(vec_rewards + s2 * VEC_DIM + ch, active2, other=0.0)
            base_v = row * (3 * VEC_DIM)
            tl.store(out_nstep_vec_rew + base_v + 0 * VEC_DIM + ch, vr0)
            tl.store(out_nstep_vec_rew + base_v + 1 * VEC_DIM + ch, vr1)
            tl.store(out_nstep_vec_rew + base_v + 2 * VEC_DIM + ch, vr2)
    offs_a = tl.arange(0, 64)
    am = offs_a < ACT
    ap = tl.where(mirrored, tl.load(action_perm + offs_a, am & mirrored, other=0).to(tl.int64), offs_a.to(tl.int64))
    asgn = tl.load(action_sign + offs_a, am & mirrored, other=1.0)
    aval = tl.load(row0 + ACT_OFF + ap, am, other=0.0).to(tl.float32)
    tl.store(out_act + row * ACT + offs_a, tl.where(mirrored, aval * asgn, aval), am)
    offs = tl.arange(0, BLOCK)
    for base in tl.static_range(0, OBS, BLOCK):
        col = base + offs
        m = col < OBS
        src = tl.where(mirrored, tl.load(actor_perm + col, m & mirrored, other=0).to(tl.int64), col.to(tl.int64))
        sgn = tl.load(actor_sign + col, m & mirrored, other=1.0)
        v0 = tl.load(row0 + OBS_OFF + src, m, other=0.0).to(tl.float32)
        tl.store(out_obs + row * OBS + col, tl.where(mirrored, v0 * sgn, v0), m)
        vn = tl.load(row0 + NOBS_OFF + src, m, other=0.0).to(tl.float32)
        tl.store(out_nobs + row * OBS + col, tl.where(mirrored, vn * sgn, vn), m)
        vtn = tl.load(tail + NOBS_OFF + src, m, other=0.0).to(tl.float32)
        tl.store(out_nstep_nobs + row * OBS + col, tl.where(mirrored, vtn * sgn, vtn), m)
        vm1 = tl.load(row1 + OBS_OFF + src, m & active1, other=0.0).to(tl.float32)
        tl.store(out_nstep_mid + row * (2 * OBS) + col, tl.where(mirrored, vm1 * sgn, vm1), m)
        vm2 = tl.load(row2 + OBS_OFF + src, m & active2, other=0.0).to(tl.float32)
        tl.store(out_nstep_mid + row * (2 * OBS) + OBS + col, tl.where(mirrored, vm2 * sgn, vm2), m)
    for base in tl.static_range(0, CRITIC, BLOCK):
        col = base + offs
        m = col < CRITIC
        src = tl.where(mirrored, tl.load(critic_perm + col, m & mirrored, other=0).to(tl.int64), col.to(tl.int64))
        sgn = tl.load(critic_sign + col, m & mirrored, other=1.0)
        vc = tl.load(row0 + CRITIC_OFF + src, m, other=0.0).to(tl.float32)
        tl.store(out_critic + row * CRITIC + col, tl.where(mirrored, vc * sgn, vc), m)
        vnc = tl.load(row0 + NCRITIC_OFF + src, m, other=0.0).to(tl.float32)
        tl.store(out_ncritic + row * CRITIC + col, tl.where(mirrored, vnc * sgn, vnc), m)
        vtnc = tl.load(tail + NCRITIC_OFF + src, m, other=0.0).to(tl.float32)
        tl.store(out_nstep_ncritic + row * CRITIC + col, tl.where(mirrored, vtnc * sgn, vtnc), m)


def gather_three_step_mirror_direct_devptr(
    storage, indices, mirror_mask, tables, target, *, ptr_dev, envs, rb, scalars=None, vec_rewards=None,
):
    """CUDA-Graph-safe 1-pass gather + MirrorFuse + vec_rewards reading pointer from device tensor."""
    cap, sw = storage.shape
    if indices.numel() == 0:
        return
    has_scalars = scalars is not None
    scalars_ptr = scalars if has_scalars else storage
    has_vec = vec_rewards is not None and "nstep_vec_rewards" in target
    vec_ptr = vec_rewards if has_vec else storage
    out_vec = target["nstep_vec_rewards"] if has_vec else storage
    vec_dim = int(vec_rewards.shape[-1]) if has_vec else 1
    ap, asgn = tables["actor"]
    cp, csgn = tables["critic"]
    actp, actsgn = tables["action"]
    pack_three_mirror_direct_devptr[(indices.numel(),)](
        storage, scalars_ptr, vec_ptr, indices, mirror_mask,
        ap, asgn, cp, csgn, actp, actsgn,
        target["obs"], target["next_obs"], target["critic"], target["next_critic"], target["actions"],
        target["rewards"], target["dones"], target["truncated"],
        target["nstep_rewards"], target["nstep_active"], target["nstep_dones"], target["nstep_truncated"],
        target["nstep_next_obs"], target["nstep_next_critic"], target["nstep_mid_obs"],
        out_vec,
        ptr_dev,
        cap, envs, sw, rb._obs_dim, rb._critic_dim, rb._action_dim,
        rb._obs_sl.start, rb._critic_sl.start, rb._act_sl.start,
        rb._rew_col, rb._done_col, rb._trunc_col, rb._nobs_sl.start, rb._ncritic_sl.start,
        has_scalars, has_vec, vec_dim, 512, num_warps=8,
    )
