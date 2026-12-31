"""Fused non-physics environment kernels (contacts, health, dual-channel EE rewards, 2D obs/critic)."""

from typing import Any

import torch
import warp as wp
from mujoco_warp._src.support import contact_force_fn
from mujoco_warp._src.types import vec5

from .acceleration_gate import compute_ref_acc_gate_wp
from .mdp import F, IntVector, angle2, quat, vec, yaw

wp.set_module_options({"max_unroll": 1, "enable_backward": False})


@wp.func
def _huber(x: float):
    z = wp.max(x, 0.0)
    return wp.where(z < 0.10, 5.0 * z * z, z - 0.05)


@wp.func
def _wc(critic: F, term: F, i: int, col: int, val: float, save: bool):
    critic[i, col] = val
    if save:
        term[i, col] = val


@wp.func
def _shift_c(
    critic: F, term: F, i: int, base: int, stride: int, steps: int, val: float, reset: bool, save: bool
):
    k = int(base)
    for _ in range(steps):
        nv = wp.where(reset, val, critic[i, k + stride])
        critic[i, k] = nv
        if save:
            term[i, k] = nv
        k += stride
    critic[i, k] = val
    if save:
        term[i, k] = val


@wp.kernel
def fused_contact_force_reduce(
    opt_cone: int, contact_frame: wp.array(dtype=wp.mat33), contact_friction: wp.array(dtype=vec5),
    contact_dim: IntVector, contact_efc_address: wp.array2d(dtype=int), contact_worldid: IntVector,
    contact_adhesion: wp.array(dtype=float), efc_force: F, nacon: IntVector,
    geoms: wp.array(dtype=wp.vec2i), mapping: IntVector, floor: int,
    terrain_start: int, terrain_end: int, net: wp.array3d(dtype=float),
    num_support: int, foot_l: int, foot_r: int,
):
    tid = wp.tid()
    if tid >= wp.min(nacon[0], contact_worldid.shape[0]):
        return
    pair = geoms[tid]
    b0, b1 = mapping[pair[0]], mapping[pair[1]]
    if b0 < 0 and b1 < 0:
        return
    row = contact_worldid[tid]
    fv = contact_force_fn(
        opt_cone, contact_frame, contact_friction, contact_dim,
        contact_efc_address, contact_adhesion, efc_force, nacon, row, tid, True,
    )
    if b0 >= 0:
        other = pair[1]
        is_floor = other == floor or (terrain_start >= 0 and other >= terrain_start and other < terrain_end)
        for axis in range(3):
            f = -fv[axis]
            if is_floor:
                wp.atomic_add(net, row, b0, axis, f)
            if b0 == foot_l:
                wp.atomic_add(net, row, num_support, axis, f)
            elif b0 == foot_r:
                wp.atomic_add(net, row, num_support + 1, axis, f)
    if b1 >= 0:
        other = pair[0]
        is_floor = other == floor or (terrain_start >= 0 and other >= terrain_start and other < terrain_end)
        for axis in range(3):
            f = fv[axis]
            if is_floor:
                wp.atomic_add(net, row, b1, axis, f)
            if b1 == foot_l:
                wp.atomic_add(net, row, num_support, axis, f)
            elif b1 == foot_r:
                wp.atomic_add(net, row, num_support + 1, axis, f)


@wp.kernel
def contact_peak_and_zero(net: wp.array3d(dtype=float), peak: F):
    i, b = wp.tid()
    fx = net[i, b, 0]
    fy = net[i, b, 1]
    fz = net[i, b, 2]
    net[i, b, 0] = 0.0
    net[i, b, 1] = 0.0
    net[i, b, 2] = 0.0
    nrm = wp.sqrt(fx * fx + fy * fy + fz * fz)
    if nrm > peak[i, b]:
        peak[i, b] = nrm


@wp.kernel
def check_health_substep(
    overflow: IntVector, nacon: IntVector, nefc: IntVector, naconmax: int, njmax: int, health: IntVector
):
    i = wp.tid()
    ov = overflow[i]
    if ov != 0:
        wp.atomic_or(health, 0, ov)
    if nefc[i] > njmax:
        wp.atomic_add(health, 2, 1)
    if i == 0 and nacon[0] > naconmax:
        wp.atomic_add(health, 1, 1)


@wp.struct
class RefWindow:
    frames: wp.array3d(dtype=float)
    base: IntVector


# Warp specializes each consumer at compile time. The uncached overload still
# takes a plain 2-D table and has no cache lookup, branch or extra kernel input.
@wp.func
def ref_view(table: F, i: int):
    return table, int(0)


@wp.func
def ref_view(table: RefWindow, i: int):  # noqa: F811
    return table.frames[i], table.base[i]


@wp.func_native("""
#ifdef __CUDA_ARCH__
    __syncwarp();
    return lane == 0;
#else
    return lane == 31;
#endif
""")
def _publish_window(lane: int) -> bool:
    """All lanes must see the old tags before publishing. CPU lanes run serially."""
    ...


@wp.kernel
def refresh_gpu_ref_window(
    ref_uva: F, ends: IntVector, clip_starts: IntVector, clip: IntVector,
    reward_frame: IntVector, frame: IntVector, history: int, max_future: int,
    window: RefWindow, ref_win_clip: IntVector,
):
    """One warp per environment, including both sides of a training advance."""
    i, lane = wp.tid()
    c = clip[i]
    last = ends[c] - 1
    lo = wp.max(clip_starts[c], reward_frame[i] - history)
    hi = wp.min(last, frame[i] + max_future)
    base = window.base[i]
    width = window.frames.shape[1]
    if ref_win_clip[i] == c and base >= 0 and lo >= base and hi < base + width:
        return

    for slot in range(width):
        src_f = wp.min(last, lo + slot)
        for col in range(lane, ref_uva.shape[1], 32):
            window.frames[i, slot, col] = ref_uva[src_f, col]
    if _publish_window(lane):
        window.base[i] = lo
        ref_win_clip[i] = c


@wp.kernel
def build_obs_2d(
    table: Any, ends: IntVector, clip: IntVector, frame: IntVector, order: IntVector,
    q: F, v: F, defaults: F, action: F, obs: F, flags: wp.array2d(dtype=int),
    future_offsets: IntVector, obs_rng: IntVector, dof: int, training: int, initial: int, seed: int,
):
    i, lane = wp.tid()
    if initial == 2 and flags[i, 0] == 0 and flags[i, 2] == 0:
        return
    reset = initial != 0 or (training == 1 and (flags[i, 0] == 1 or flags[i, 2] == 1))
    ref, base = ref_view(table, i)
    f = frame[i] - base
    last = ends[clip[i]] - 1 - base
    noise = float(wp.min(training, 1))
    state = wp.rand_init(seed ^ 0x51F15E, obs_rng[i] * 32 + lane)
    robot_q = quat(q, i, 3)
    goal_q = quat(ref, f, 3)
    inv = wp.quat_inverse(yaw(goal_q, 1.0))
    grav_off, rot_off = 30 + 30 * dof, 60 + 30 * dof
    ref_q_off, goal_off, goal_stride = 120 + 30 * dof, 120 + 31 * dof, 15 + 2 * dof

    if lane < 3:
        x = v[i, 3 + lane] + noise * wp.randf(state, -0.2, 0.2)
        k = lane
        for _ in range(9):
            obs[i, k] = wp.where(reset, x, obs[i, k + 3])
            k += 3
        obs[i, k] = x
    elif lane < 6:
        j = lane - 3
        x = wp.quat_rotate_inv(robot_q, wp.vec3(0.0, 0.0, -1.0))[j] + noise * wp.randf(state, -0.05, 0.05)
        k = grav_off + j
        for _ in range(9):
            obs[i, k] = wp.where(reset, x, obs[i, k + 3])
            k += 3
        obs[i, k] = x
    elif lane < 12:
        idx = lane - 6
        rel = wp.quat_to_matrix(wp.quat_inverse(robot_q) * goal_q)
        x = rel[idx // 2, idx % 2] + noise * wp.randf(state, -0.05, 0.05)
        k = rot_off + idx
        for _ in range(9):
            obs[i, k] = wp.where(reset, x, obs[i, k + 6])
            k += 6
        obs[i, k] = x

    if lane < dof:
        b = order[lane]
        jp = q[i, 7 + b] - defaults[i, b] + noise * wp.randf(state, -0.01, 0.01)
        jv = v[i, 6 + b] + noise * wp.randf(state, -0.5, 0.5)
        ac = action[i, lane]
        k1, k2, k3 = 30 + lane, 30 + 10 * dof + lane, 30 + 20 * dof + lane
        for _ in range(9):
            obs[i, k1] = wp.where(reset, jp, obs[i, k1 + dof])
            obs[i, k2] = wp.where(reset, jv, obs[i, k2 + dof])
            obs[i, k3] = wp.where(reset, ac, obs[i, k3 + dof])
            k1 += dof
            k2 += dof
            k3 += dof
        obs[i, k1] = jp
        obs[i, k2] = jv
        obs[i, k3] = ac
        obs[i, ref_q_off + lane] = ref[f, 182 + b]

    rf_pos = vec(ref, f, 0)
    for t in range(10):
        g = wp.min(last, f + future_offsets[t])
        k0 = goal_off + t * goal_stride
        if lane < 15:
            future = quat(ref, g, 3)
            if lane < 3:
                obs[i, k0 + lane] = wp.quat_rotate(inv, vec(ref, g, 0) - rf_pos)[lane]
            elif lane < 9:
                idx = lane - 3
                obs[i, k0 + lane] = wp.quat_to_matrix(inv * future)[idx // 2, idx % 2]
            elif lane < 12:
                obs[i, k0 + lane] = wp.quat_rotate_inv(future, vec(ref, g, 7))[lane - 9]
            else:
                obs[i, k0 + lane] = wp.quat_rotate_inv(future, vec(ref, g, 10))[lane - 12]
        if lane < dof:
            b = order[lane]
            obs[i, k0 + 15 + lane] = ref[g, 182 + b]
            obs[i, k0 + 15 + dof + lane] = 0.1 * ref[g, 182 + dof + b]


@wp.func
def _fused_rewards_core(
    i: int, f: int, ref: F, ids: IntVector, pos: wp.array3d(dtype=float), rot: wp.array3d(dtype=float),
    cv: wp.array3d(dtype=float), com: wp.array3d(dtype=float), q: F, v: F, ankle_before: F, peak: F,
    stats: F, score: F, limits: F, delta: wp.array3d(dtype=float), error_out: F, ground_z_5pt: F,
    ankle_ids: IntVector, body_roles: IntVector, dof: int, num_support: int, upright_z: float,
    head_off: wp.vec3, fine_mode: int, use_terrain_gz: int,
) -> wp.vec4:
    head_idx, knee_l, knee_r = body_roles[0], body_roles[1], body_roles[2]
    foot_l, foot_r, elbow_l, elbow_r = body_roles[3], body_roles[4], body_roles[5], body_roles[6]
    wrist_l, wrist_r = body_roles[7], body_roles[8]
    com1 = wp.vec3(com[i, 1, 0], com[i, 1, 1], com[i, 1, 2])
    b0 = ids[0]
    p0 = wp.vec3(pos[i, b0, 0], pos[i, b0, 1], pos[i, b0, 2])
    q0 = wp.quat(rot[i, b0, 1], rot[i, b0, 2], rot[i, b0, 3], rot[i, b0, 0])
    rf_p0, rf_q0 = vec(ref, f, 0), quat(ref, f, 3)

    drift = p0 - rf_p0
    fresh = stats[i, 3] == 1.0
    ex = wp.where(fresh, 0.0, drift[0] - delta[i, 0, 0])
    ey = wp.where(fresh, 0.0, drift[1] - delta[i, 0, 1])
    error_out[i, 0] = ex
    error_out[i, 1] = ey
    for k in range(24):
        delta[i, k, 0] = wp.where(fresh, drift[0], delta[i, k + 1, 0])
        delta[i, k, 1] = wp.where(fresh, drift[1], delta[i, k + 1, 1])
    delta[i, 24, 0] = drift[0]
    delta[i, 24, 1] = drift[1]

    omg0 = wp.vec3(cv[i, b0, 0], cv[i, b0, 1], cv[i, b0, 2])
    vel0 = wp.vec3(cv[i, b0, 3], cv[i, b0, 4], cv[i, b0, 5]) + wp.cross(omg0, p0 - com1)
    dvx, dvy = vel0[0] - ref[f, 7], vel0[1] - ref[f, 8]
    drift_sq = wp.dot(drift, drift)
    root_sq = angle2(wp.quat_inverse(q0) * rf_q0)
    r_root = (
        wp.exp(-drift_sq / 0.09)
        + wp.exp(-root_sq / 0.16)
        + wp.exp(-(dvx * dvx + dvy * dvy) / 0.0625)
        + wp.exp(-(ex * ex + ey * ey) / 0.04)
    )
    if fine_mode > 0:
        drift_c = wp.sqrt(drift_sq + 1.0e-5) - 3.1622777e-3
        root_pos_f = 0.5 * wp.exp(-drift_c / 0.06) + 0.5 * wp.exp(-drift_sq / 0.0064)
        root_z_f = wp.exp(-(drift[2] * drift[2]) / 0.001225)
        ang_c = wp.sqrt(root_sq + 2.5e-5) - 5.0e-3
        root_ori_f = 0.5 * wp.exp(-ang_c / 0.045) + 0.5 * wp.exp(-root_sq / 0.0036)
        if fine_mode == 2:
            r_root += 1.2 * root_pos_f + 0.8 * root_z_f + 1.0 * root_ori_f
        else:
            r_root += 1.0 * root_pos_f + 0.7 * root_z_f + 1.3 * root_ori_f

    lin_err = float(0.0)
    ang_err = float(0.0)
    track_sum = float(0.0)
    limb_cos = float(0.0)
    foot_loss = float(0.0)
    wrel_sum = float(0.0)
    loc_sum = float(0.0)
    oriw_sum = float(0.0)
    ee_mid_sum = float(0.0)
    a_prev = wp.vec3(0.0, 0.0, 0.0)
    b_prev = wp.vec3(0.0, 0.0, 0.0)
    for j in range(14):
        bj = ids[j]
        pj = wp.vec3(pos[i, bj, 0], pos[i, bj, 1], pos[i, bj, 2])
        qj = wp.quat(rot[i, bj, 1], rot[i, bj, 2], rot[i, bj, 3], rot[i, bj, 0])
        omgj = wp.vec3(cv[i, bj, 0], cv[i, bj, 1], cv[i, bj, 2])
        velj = wp.vec3(cv[i, bj, 3], cv[i, bj, 4], cv[i, bj, 5]) + wp.cross(omgj, pj - com1)
        tpj, tqj = vec(ref, f, 13 * j), quat(ref, f, 13 * j + 3)
        dv, dw = velj - vec(ref, f, 13 * j + 7), omgj - vec(ref, f, 13 * j + 10)
        lin_err += wp.dot(dv, dv)
        ang_err += wp.dot(dw, dw)

        rel_p = pj - p0
        rel_t = tpj - rf_p0
        is_ee = j == foot_l or j == foot_r or j == wrist_l or j == wrist_r
        if fine_mode > 0 and j > 0:
            dwrel = wp.dot(rel_p - rel_t, rel_p - rel_t)
            dwrel_c = wp.sqrt(dwrel + 4.0e-6) - 2.0e-3
            wrel_sum += 0.5 * wp.exp(-dwrel_c / 0.020) + 0.5 * wp.exp(-dwrel / 0.000625)
            ploc = wp.quat_rotate_inv(q0, rel_p)
            tloc = wp.quat_rotate_inv(rf_q0, rel_t)
            dloc = wp.dot(ploc - tloc, ploc - tloc)
            dloc_c = wp.sqrt(dloc + 4.0e-6) - 2.0e-3
            loc_sum += 0.5 * wp.exp(-dloc_c / 0.020) + 0.5 * wp.exp(-dloc / 0.000625)
            qdot = wp.dot(qj, tqj)
            ori_w = wp.max(4.0 * (1.0 - qdot * qdot), 0.0)
            ow_c = wp.sqrt(ori_w + 2.5e-5) - 5.0e-3
            oriw_sum += 0.5 * wp.exp(-ow_c / 0.050) + 0.5 * wp.exp(-ori_w / 0.0049)
            if fine_mode == 2 and is_ee:
                ee_mid_sum += 0.5 * wp.exp(-dwrel_c / 0.080) + 0.5 * wp.exp(-dwrel / 0.0025)

        off_a = wp.vec3(0.0, 0.0, 0.0)
        off_b = wp.vec3(0.0, 0.0, 0.0)
        if j == head_idx:
            off_a = wp.quat_rotate(qj, head_off)
            off_b = wp.quat_rotate(tqj, head_off)
        aj = wp.quat_rotate_inv(q0, rel_p + off_a)
        bj_loc = wp.quat_rotate_inv(rf_q0, rel_t + off_b)
        d2 = wp.dot(aj - bj_loc, aj - bj_loc)
        if j == knee_l or j == knee_r or j == head_idx:
            track_sum += 0.3 * wp.exp(-d2 / 0.09) + 0.7 * wp.exp(-d2 / 0.01)
        elif is_ee:
            track_sum += 0.3 * wp.exp(-d2 / 0.09) + 0.7 * wp.exp(-d2 / 0.005625)

        if j == knee_l or j == knee_r or j == elbow_l or j == elbow_r:
            a_prev, b_prev = aj, bj_loc
        elif is_ee:
            da, db = aj - a_prev, bj_loc - b_prev
            limb_cos += wp.dot(da, db) / wp.max(wp.length(da) * wp.length(db), 1.0e-8)

        if j == foot_l or j == foot_r:
            fk = wp.where(j == foot_l, 0, 1)
            zf = tpj[2]
            rf = pj[2]
            if use_terrain_gz != 0:
                zf = zf - ground_z_5pt[i, 1 + fk]
                rf = rf - ground_z_5pt[i, 3 + fk]
            clear = _huber(zf - rf - 0.02)
            lateral = _huber(wp.sqrt(d2) - 0.03)
            touch = wp.where(zf > 0.15, wp.log(1.0 + peak[i, num_support + fk] / 25.0), 0.0)
            swing = wp.clamp((zf - 0.12) / 0.08, 0.0, 1.0)
            foot_loss += swing * (0.5 * (clear + lateral) + touch)

    r_body = (
        score[i, 0] + score[i, 1] + (2.0 / 7.0) * track_sum + (0.5 + 0.125 * limb_cos)
        + wp.exp(-(lin_err / 14.0)) + wp.exp(-(ang_err / 14.0) / (3.14 * 3.14))
    )
    anchor_z = ref[f, 2]
    if use_terrain_gz != 0:
        anchor_z = anchor_z - ground_z_5pt[i, 0]
    weight = 1.0 / (1.0 + wp.exp(-(anchor_z - upright_z) / 0.04))
    accel = float(0.0)
    for fk in range(2):
        f_body = wp.where(fk == 0, foot_l, foot_r)
        a0 = ankle_ids[2 * fk]
        a1 = ankle_ids[2 * fk + 1]
        acc0 = (v[i, 6 + a0] - ankle_before[i, 2 * fk]) / 0.005
        acc1 = (v[i, 6 + a1] - ankle_before[i, 2 * fk + 1]) / 0.005
        ftv = vec(ref, f, 13 * f_body + 7)
        accel += (acc0 * acc0 + acc1 * acc1) * wp.exp(-wp.dot(ftv, ftv) / 0.64)
    r_foot = -2.5 * weight * foot_loss - 2.5e-6 * accel

    lim = float(0.0)
    jpos_sum = float(0.0)
    jvel_sum = float(0.0)
    for j in range(dof):
        lo = limits[j, 0]
        hi = limits[j, 1]
        rj = ref[f, 182 + j]
        margin = 0.05 * (hi - lo)
        low = wp.min(lo + margin, wp.max(lo + 0.02, rj - 0.03))
        high = wp.max(hi - margin, wp.min(hi - 0.02, rj + 0.03))
        qj_val = q[i, 7 + j]
        lim += wp.max(low - qj_val, 0.0) + wp.max(qj_val - high, 0.0)
        if fine_mode > 0:
            dq = qj_val - rj
            dq2 = dq * dq
            dq_c = wp.sqrt(dq2 + 2.5e-5) - 5.0e-3
            jpos_sum += 0.35 * wp.exp(-dq2 / 0.0225) + 0.65 * wp.exp(-dq_c / 0.035)
            dvj = v[i, 6 + j] - ref[f, 182 + dof + j]
            jvel_sum += wp.exp(-(dvj * dvj) / 2.25)

    inv_dof = 1.0 / float(dof)
    if fine_mode == 1:
        r_body += (
            (1.2 / 13.0) * wrel_sum + (0.8 / 13.0) * loc_sum + (1.0 / 13.0) * oriw_sum
            + (1.5 * inv_dof) * jpos_sum + (0.5 * inv_dof) * jvel_sum
        )
    elif fine_mode == 2:
        r_body += (
            (1.2 / 13.0) * wrel_sum + (0.8 / 13.0) * loc_sum + (1.2 / 13.0) * oriw_sum
            + (1.2 / 4.0) * ee_mid_sum + (1.3 * inv_dof) * jpos_sum + (0.3 * inv_dof) * jvel_sum
        )
    return wp.vec4(r_root, r_body, r_foot, lim)


@wp.kernel
def fused_rewards_kernel(
    table: Any, old_frame: IntVector, ids: IntVector, pos: wp.array3d(dtype=float),
    rot: wp.array3d(dtype=float), cv: wp.array3d(dtype=float), com: wp.array3d(dtype=float),
    q: F, v: F, ankle_before: F, peak: F, stats: F, score: F, limits: F,
    delta: wp.array3d(dtype=float), error_out: F, acc_weight: wp.array(dtype=float),
    channels: F, ground_z_5pt: F, ankle_ids: IntVector, body_roles: IntVector,
    dof: int, num_support: int, upright_z: float, head_off: wp.vec3,
    fine_mode: int, reg_scale: float, use_terrain_gz: int,
):
    """fine_mode: 0=off, 1=dual, 2=dual_ee (distal-EE + balanced root/ori)."""
    i = wp.tid()
    ref, base = ref_view(table, i)
    res = _fused_rewards_core(
        i, old_frame[i] - base, ref, ids, pos, rot, cv, com, q, v, ankle_before, peak, stats, score, limits,
        delta, error_out, ground_z_5pt, ankle_ids, body_roles, dof, num_support, upright_z, head_off,
        fine_mode, use_terrain_gz,
    )
    r_reg = reg_scale * (score[i, 2] + acc_weight[0] * score[i, 3]) - 10.0 * res[3]
    channels[i, 0] = 0.02 * res[0]
    channels[i, 1] = 0.02 * res[1]
    channels[i, 2] = 0.02 * res[2]
    channels[i, 3] = 0.02 * r_reg


@wp.kernel
def fused_rewards_gated_kernel(
    table: Any, old_frame: IntVector, ids: IntVector, pos: wp.array3d(dtype=float),
    rot: wp.array3d(dtype=float), cv: wp.array3d(dtype=float), com: wp.array3d(dtype=float),
    q: F, v: F, ankle_before: F, peak: F, stats: F, score: F, limits: F,
    delta: wp.array3d(dtype=float), error_out: F, acc_weight: wp.array(dtype=float),
    channels: F, ground_z_5pt: F, ankle_ids: IntVector, body_roles: IntVector,
    dof: int, num_support: int, upright_z: float, head_off: wp.vec3,
    fine_mode: int, reg_scale: float, use_terrain_gz: int,
    ends: IntVector, clip: IntVector, acc_gate_out: wp.array(dtype=float),
    body_cols: int, root_vel_col: int,
    gate_tau: float, gate_power: float, gate_w_min: float,
    gate_win_back: int, gate_win_fwd: int,
    gate_inv_root_dv: float, gate_inv_joint_ddq: float,
):
    """Single-launch fused rewards kernel with inlined reference-acceleration smoothness gate."""
    i = wp.tid()
    ref, base = ref_view(table, i)
    f = old_frame[i] - base
    res = _fused_rewards_core(
        i, f, ref, ids, pos, rot, cv, com, q, v, ankle_before, peak, stats, score, limits,
        delta, error_out, ground_z_5pt, ankle_ids, body_roles, dof, num_support, upright_z, head_off,
        fine_mode, use_terrain_gz,
    )
    w_gate = compute_ref_acc_gate_wp(
        ref, ends, clip, f, i, body_cols, root_vel_col, dof,
        gate_tau, gate_power, gate_w_min, gate_win_back, gate_win_fwd,
        gate_inv_root_dv, gate_inv_joint_ddq, base,
    )
    acc_gate_out[i] = w_gate
    r_reg = reg_scale * (score[i, 2] + acc_weight[0] * w_gate * score[i, 3]) - 10.0 * res[3]
    channels[i, 0] = 0.02 * res[0]
    channels[i, 1] = 0.02 * res[1]
    channels[i, 2] = 0.02 * res[2]
    channels[i, 3] = 0.02 * r_reg


@wp.kernel
def fused_critic_2d(
    table: Any, frame: IntVector, ids: IntVector, contact_ids: IntVector, order: IntVector,
    q: F, v: F, pos: wp.array3d(dtype=float), rot: wp.array3d(dtype=float), defaults: F,
    act: F, peak: F, error_in: F, obs: F, critic: F, terminal_obs: F, terminal_critic: F,
    done: wp.array(dtype=wp.uint8), dof: int, num_support: int, mode: int,
):
    """mode=0: full reset; mode=1: step + copy terminal on done; mode=2: masked reset on done only."""
    i, lane = wp.tid()
    is_done = done[i] != wp.uint8(0)
    if mode == 2 and not is_done:
        return
    reset = mode != 1
    save = mode == 1 and is_done
    ref, base = ref_view(table, i)
    f = frame[i] - base
    root_p, root_q = vec(q, i, 0), quat(q, i, 3)
    inv_rq = wp.quat_inverse(root_q)
    goal_dim, obs_goal, obs_dim = 10 * (15 + 2 * dof), 120 + 31 * dof, 270 + 51 * dof
    c_qpos, c_qvel, c_act = goal_dim + 195, goal_dim + 195 + 10 * dof, goal_dim + 195 + 20 * dof
    c_grav, c_err, c_sup, sup_stride = c_act + 10 * dof, c_act + 10 * dof + 30, c_act + 10 * dof + 32, 3 * num_support

    c = int(lane)
    while c < goal_dim:
        _wc(critic, terminal_critic, i, c, obs[i, obs_goal + c], save)
        c += 32

    if lane < 3:
        _wc(critic, terminal_critic, i, goal_dim + lane, wp.quat_rotate_inv(root_q, vec(ref, f, 0) - root_p)[lane], save)
    elif lane < 9:
        idx = lane - 3
        rmat = wp.quat_to_matrix(inv_rq * quat(ref, f, 3))
        _wc(critic, terminal_critic, i, goal_dim + lane, rmat[idx // 2, idx % 2], save)
    elif lane < 23:
        j = lane - 9
        bj = ids[j]
        bp = wp.quat_rotate_inv(root_q, wp.vec3(pos[i, bj, 0], pos[i, bj, 1], pos[i, bj, 2]) - root_p)
        kp = goal_dim + 9 + 3 * j
        _wc(critic, terminal_critic, i, kp + 0, bp[0], save)
        _wc(critic, terminal_critic, i, kp + 1, bp[1], save)
        _wc(critic, terminal_critic, i, kp + 2, bp[2], save)
        bq = wp.quat(rot[i, bj, 1], rot[i, bj, 2], rot[i, bj, 3], rot[i, bj, 0])
        bmat = wp.quat_to_matrix(inv_rq * bq)
        k0 = goal_dim + 51 + 6 * j
        for r in range(3):
            _wc(critic, terminal_critic, i, k0 + 2 * r + 0, bmat[r, 0], save)
            _wc(critic, terminal_critic, i, k0 + 2 * r + 1, bmat[r, 1], save)

    if lane < 3:
        _shift_c(critic, terminal_critic, i, goal_dim + 135 + lane, 3, 9, wp.quat_rotate_inv(root_q, vec(v, i, 0))[lane], reset, save)
    elif lane < 6:
        j = lane - 3
        _shift_c(critic, terminal_critic, i, goal_dim + 165 + j, 3, 9, v[i, 3 + j], reset, save)
    elif lane < 9:
        j = lane - 6
        _shift_c(critic, terminal_critic, i, c_grav + j, 3, 9, wp.quat_rotate_inv(root_q, wp.vec3(0.0, 0.0, -1.0))[j], reset, save)

    if lane < dof:
        b = order[lane]
        _shift_c(critic, terminal_critic, i, c_qpos + lane, dof, 9, q[i, 7 + b] - defaults[i, b], reset, save)
        _shift_c(critic, terminal_critic, i, c_qvel + lane, dof, 9, v[i, 6 + b], reset, save)
        _shift_c(critic, terminal_critic, i, c_act + lane, dof, 9, act[i, lane], reset, save)

    if lane < 2:
        if mode == 2:
            error_in[i, lane] = 0.0
        _wc(critic, terminal_critic, i, c_err + lane, wp.where(reset, 0.0, wp.clamp(error_in[i, lane] / 0.1, -5.0, 5.0)), save)

    if lane < num_support:
        force = wp.where(reset, 0.0, peak[i, lane])
        _shift_c(critic, terminal_critic, i, c_sup + lane, sup_stride, 3, wp.where(force > 1.0, 1.0, 0.0), reset, save)
        _shift_c(critic, terminal_critic, i, c_sup + num_support + lane, sup_stride, 3, pos[i, contact_ids[lane], 2], reset, save)
        _shift_c(critic, terminal_critic, i, c_sup + 2 * num_support + lane, sup_stride, 3, wp.log(1.0 + 0.01 * force), reset, save)

    if save:
        c = int(lane)
        while c < obs_dim:
            terminal_obs[i, c] = obs[i, c]
            c += 32


@wp.kernel
def write_critic_time_left(
    ends: IntVector, clip: IntVector, frame: IntVector,
    critic: F, terminal_critic: F, done: wp.array(dtype=wp.uint8),
    col: int, inv_time_scale: float, mode: int,
):
    """Append opt-in asymmetric Critic-only ``exp(-time_left / scale)`` scalar feature.

    Strictly writes column ``col`` of ``critic`` (and ``terminal_critic`` when
    ``mode == 1 and done``). Actor observation is never modified.
    """
    i = wp.tid()
    is_done = done[i] != wp.uint8(0)
    if mode == 2 and not is_done:
        return
    save = mode == 1 and is_done
    last = ends[clip[i]] - 1
    rem_s = 0.02 * float(wp.max(0, last - frame[i]))
    val = wp.exp(-rem_s * inv_time_scale)
    _wc(critic, terminal_critic, i, col, val, save)


def reference_kernels(kernel):
    return wp.overload(kernel, {"table": F}), wp.overload(kernel, {"table": RefWindow})


build_obs_2d, build_obs_2d_cached = reference_kernels(build_obs_2d)
fused_rewards_kernel, fused_rewards_cached = reference_kernels(fused_rewards_kernel)
fused_rewards_gated_kernel, fused_rewards_gated_cached = reference_kernels(fused_rewards_gated_kernel)
fused_critic_2d, fused_critic_2d_cached = reference_kernels(fused_critic_2d)


class FusedContactHistory:
    """Drop-in fused ContactHistory eliminating intermediate force writes & PyTorch norms."""

    def __init__(self, engine, m, names, terrain_geom_range=(-1, -1), spec=None):
        spec = engine.spec if spec is None else spec
        cf = spec.resolved_contact_foot_bodies
        if len(cf) != 2 or cf[0] not in names or cf[1] not in names:
            raise ValueError("support order")
        self.num_support = len(names)
        self.foot_l, self.foot_r = names.index(cf[0]), names.index(cf[1])
        self.ids = torch.tensor([m.body(k).id for k in names], device=engine.device)
        self.ids_i32 = self.ids.to(torch.int32)
        order = self.ids.tolist()
        self.map = wp.array([order.index(int(b)) if b in order else -1 for b in m.geom_bodyid], dtype=wp.int32)
        self.floor = int(m.geom("floor").id)
        self.terrain_start = int(terrain_geom_range[0])
        self.terrain_end = int(terrain_geom_range[1])
        self.peak = engine.q.new_zeros(engine.n, self.num_support + 2)
        self.net = engine.q.new_zeros(engine.n, self.num_support + 2, 3)
        self.n = engine.n
        self._wp_net, self._wp_peak = wp.from_torch(self.net), wp.from_torch(self.peak)

    def observe(self, m, d):
        wp.launch(
            fused_contact_force_reduce,
            d.naconmax,
            inputs=[
                m.opt.cone, d.contact.frame, d.contact.friction, d.contact.dim,
                d.contact.efc_address, d.contact.worldid, d.contact.adhesion,
                d.efc.force, d.nacon, d.contact.geom, self.map, self.floor,
                self.terrain_start, self.terrain_end, self._wp_net,
                self.num_support, self.foot_l, self.foot_r,
            ],
        )
        wp.launch(contact_peak_and_zero, (self.n, self.num_support + 2), inputs=[self._wp_net, self._wp_peak])
