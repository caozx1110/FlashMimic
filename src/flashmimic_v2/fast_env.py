"""S1 fused non-physics env kernels (contacts, health, v2_dual/v2_dual_ee rewards, 2D obs/critic)."""

import torch
import warp as wp
from mujoco_warp._src.support import contact_force_fn
from mujoco_warp._src.types import vec5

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
    geoms: wp.array(dtype=wp.vec2i), mapping: IntVector, floor: int, net: wp.array3d(dtype=float),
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
        is_floor, is_ankle = pair[1] == floor, (b0 == 4 or b0 == 8)
        for axis in range(3):
            f = -fv[axis]
            if is_floor:
                wp.atomic_add(net, row, b0, axis, f)
            if is_ankle:
                wp.atomic_add(net, row, 18 + b0 // 4 - 1, axis, f)
    if b1 >= 0:
        is_floor, is_ankle = pair[0] == floor, (b1 == 4 or b1 == 8)
        for axis in range(3):
            f = fv[axis]
            if is_floor:
                wp.atomic_add(net, row, b1, axis, f)
            if is_ankle:
                wp.atomic_add(net, row, 18 + b1 // 4 - 1, axis, f)


@wp.kernel
def contact_peak_and_zero(net: wp.array3d(dtype=float), peak: F):
    i, b = wp.tid()
    fx = net[i, b, 0]
    fy = net[i, b, 1]
    fz = net[i, b, 2]
    net[i, b, 0] = 0.0; net[i, b, 1] = 0.0; net[i, b, 2] = 0.0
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


@wp.kernel
def build_obs_2d(
    ref: F, ends: IntVector, clip: IntVector, frame: IntVector, order: IntVector,
    q: F, v: F, defaults: F, action: F, obs: F, flags: wp.array2d(dtype=int),
    future_offsets: IntVector, obs_rng: IntVector, training: int, initial: int, seed: int,
):
    i, lane = wp.tid()
    if initial == 2 and flags[i, 0] == 0 and flags[i, 2] == 0:
        return
    reset = initial != 0 or (training == 1 and (flags[i, 0] == 1 or flags[i, 2] == 1))
    f = frame[i]
    last = ends[clip[i]] - 1
    noise = float(wp.min(training, 1))
    state = wp.rand_init(seed ^ 0x51F15E, obs_rng[i] * 32 + lane)
    robot_q = quat(q, i, 3)
    goal_q = quat(ref, f, 3)
    inv = wp.quat_inverse(yaw(goal_q, 1.0))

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
        k = 900 + j
        for _ in range(9):
            obs[i, k] = wp.where(reset, x, obs[i, k + 3])
            k += 3
        obs[i, k] = x
    elif lane < 12:
        idx = lane - 6
        rel = wp.quat_to_matrix(wp.quat_inverse(robot_q) * goal_q)
        x = rel[idx // 2, idx % 2] + noise * wp.randf(state, -0.05, 0.05)
        k = 930 + idx
        for _ in range(9):
            obs[i, k] = wp.where(reset, x, obs[i, k + 6])
            k += 6
        obs[i, k] = x

    if lane < 29:
        b = order[lane]
        jp = q[i, 7 + b] - defaults[i, b] + noise * wp.randf(state, -0.01, 0.01)
        jv = v[i, 6 + b] + noise * wp.randf(state, -0.5, 0.5)
        ac = action[i, lane]
        k1, k2, k3 = 30 + lane, 320 + lane, 610 + lane
        for _ in range(9):
            obs[i, k1] = wp.where(reset, jp, obs[i, k1 + 29])
            obs[i, k2] = wp.where(reset, jv, obs[i, k2 + 29])
            obs[i, k3] = wp.where(reset, ac, obs[i, k3 + 29])
            k1 += 29
            k2 += 29
            k3 += 29
        obs[i, k1] = jp; obs[i, k2] = jv; obs[i, k3] = ac
        obs[i, 990 + lane] = ref[f, 182 + b]

    rf_pos = vec(ref, f, 0)
    for t in range(10):
        g = wp.min(last, f + future_offsets[t])
        k0 = 1019 + t * 73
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
        if lane < 29:
            b = order[lane]
            obs[i, k0 + 15 + lane] = ref[g, 182 + b]
            obs[i, k0 + 44 + lane] = 0.1 * ref[g, 211 + b]


@wp.kernel
def fused_rewards_kernel(
    ref: F, old_frame: IntVector, ids: IntVector, pos: wp.array3d(dtype=float),
    rot: wp.array3d(dtype=float), cv: wp.array3d(dtype=float), com: wp.array3d(dtype=float),
    q: F, v: F, ankle_before: F, peak: F, stats: F, score: F, limits: F,
    delta: wp.array3d(dtype=float), error_out: F, acc_weight: wp.array(dtype=float),
    channels: F, fine_mode: int, reg_scale: float,
):
    """fine_mode: 0=off, 1=v2_dual (3D P4), 2=v2_dual_ee (3C distal-EE + balanced root/ori)."""
    i = wp.tid()
    f = old_frame[i]
    com1 = wp.vec3(com[i, 1, 0], com[i, 1, 1], com[i, 1, 2])
    b0 = ids[0]
    p0 = wp.vec3(pos[i, b0, 0], pos[i, b0, 1], pos[i, b0, 2])
    q0 = wp.quat(rot[i, b0, 1], rot[i, b0, 2], rot[i, b0, 3], rot[i, b0, 0])
    rf_p0, rf_q0 = vec(ref, f, 0), quat(ref, f, 3)

    drift = p0 - rf_p0
    fresh = stats[i, 3] == 1.0
    ex = wp.where(fresh, 0.0, drift[0] - delta[i, 0, 0])
    ey = wp.where(fresh, 0.0, drift[1] - delta[i, 0, 1])
    error_out[i, 0] = ex; error_out[i, 1] = ey
    for k in range(24):
        delta[i, k, 0] = wp.where(fresh, drift[0], delta[i, k + 1, 0])
        delta[i, k, 1] = wp.where(fresh, drift[1], delta[i, k + 1, 1])
    delta[i, 24, 0] = drift[0]; delta[i, 24, 1] = drift[1]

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

    lin_err = float(0.0); ang_err = float(0.0); track_sum = float(0.0)
    limb_cos = float(0.0); foot_loss = float(0.0)
    wrel_sum = float(0.0); loc_sum = float(0.0); oriw_sum = float(0.0); ee_mid_sum = float(0.0)
    a_prev = wp.vec3(0.0, 0.0, 0.0); b_prev = wp.vec3(0.0, 0.0, 0.0)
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
            if fine_mode == 2 and (j == 3 or j == 6 or j == 10 or j == 13):
                ee_mid_sum += 0.5 * wp.exp(-dwrel_c / 0.080) + 0.5 * wp.exp(-dwrel / 0.0025)

        off_a = wp.vec3(0.0, 0.0, 0.0)
        off_b = wp.vec3(0.0, 0.0, 0.0)
        if j == 7:
            off_a = wp.quat_rotate(qj, wp.vec3(0.0, 0.0, 0.5))
            off_b = wp.quat_rotate(tqj, wp.vec3(0.0, 0.0, 0.5))
        aj = wp.quat_rotate_inv(q0, rel_p + off_a)
        bj_loc = wp.quat_rotate_inv(rf_q0, rel_t + off_b)
        d2 = wp.dot(aj - bj_loc, aj - bj_loc)
        if j == 2 or j == 5 or j == 7:
            track_sum += 0.3 * wp.exp(-d2 / 0.09) + 0.7 * wp.exp(-d2 / 0.01)
        elif j == 3 or j == 6 or j == 10 or j == 13:
            track_sum += 0.3 * wp.exp(-d2 / 0.09) + 0.7 * wp.exp(-d2 / 0.005625)

        if j == 2 or j == 5 or j == 9 or j == 12:
            a_prev, b_prev = aj, bj_loc
        elif j == 3 or j == 6 or j == 10 or j == 13:
            da, db = aj - a_prev, bj_loc - b_prev
            limb_cos += wp.dot(da, db) / wp.max(wp.length(da) * wp.length(db), 1.0e-8)

        if j == 3 or j == 6:
            fk = wp.where(j == 3, 0, 1)
            zf = tpj[2]
            clear = _huber(zf - pj[2] - 0.02)
            lateral = _huber(wp.sqrt(d2) - 0.03)
            touch = wp.where(zf > 0.15, wp.log(1.0 + peak[i, 18 + fk] / 25.0), 0.0)
            swing = wp.clamp((zf - 0.12) / 0.08, 0.0, 1.0)
            foot_loss += swing * (0.5 * (clear + lateral) + touch)

    r_body = (
        score[i, 0] + score[i, 1] + (2.0 / 7.0) * track_sum + (0.5 + 0.125 * limb_cos)
        + wp.exp(-(lin_err / 14.0)) + wp.exp(-(ang_err / 14.0) / (3.14 * 3.14))
    )
    weight = 1.0 / (1.0 + wp.exp(-(ref[f, 2] - 0.55) / 0.04))
    accel = float(0.0)
    for fk in range(2):
        f_body = wp.where(fk == 0, 3, 6)
        a0 = wp.where(fk == 0, 4, 10)
        a1 = wp.where(fk == 0, 5, 11)
        acc0 = (v[i, 6 + a0] - ankle_before[i, 2 * fk]) / 0.005
        acc1 = (v[i, 6 + a1] - ankle_before[i, 2 * fk + 1]) / 0.005
        ftv = vec(ref, f, 13 * f_body + 7)
        accel += (acc0 * acc0 + acc1 * acc1) * wp.exp(-wp.dot(ftv, ftv) / 0.64)
    r_foot = -2.5 * weight * foot_loss - 2.5e-6 * accel

    lim = float(0.0); jpos_sum = float(0.0); jvel_sum = float(0.0)
    for j in range(29):
        lo = limits[j, 0]; hi = limits[j, 1]; rj = ref[f, 182 + j]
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
            dvj = v[i, 6 + j] - ref[f, 211 + j]
            jvel_sum += wp.exp(-(dvj * dvj) / 2.25)

    if fine_mode == 1:
        r_body += (
            (1.2 / 13.0) * wrel_sum + (0.8 / 13.0) * loc_sum + (1.0 / 13.0) * oriw_sum
            + (1.5 / 29.0) * jpos_sum + (0.5 / 29.0) * jvel_sum
        )
    elif fine_mode == 2:
        r_body += (
            (1.2 / 13.0) * wrel_sum + (0.8 / 13.0) * loc_sum + (1.2 / 13.0) * oriw_sum
            + (1.2 / 4.0) * ee_mid_sum + (1.3 / 29.0) * jpos_sum + (0.3 / 29.0) * jvel_sum
        )
    r_reg = reg_scale * (score[i, 2] + acc_weight[0] * score[i, 3]) - 10.0 * lim
    channels[i, 0] = 0.02 * r_root; channels[i, 1] = 0.02 * r_body
    channels[i, 2] = 0.02 * r_foot; channels[i, 3] = 0.02 * r_reg


@wp.kernel
def fused_critic_2d(
    ref: F, frame: IntVector, ids: IntVector, contact_ids: IntVector, order: IntVector,
    q: F, v: F, pos: wp.array3d(dtype=float), rot: wp.array3d(dtype=float), defaults: F,
    act: F, peak: F, error_in: F, obs: F, critic: F, terminal_obs: F, terminal_critic: F,
    done: wp.array(dtype=wp.uint8), mode: int,
):
    """mode=0: full reset; mode=1: step + copy terminal on done; mode=2: masked reset on done only."""
    i, lane = wp.tid()
    is_done = done[i] != wp.uint8(0)
    if mode == 2 and not is_done:
        return
    reset = mode != 1
    save = mode == 1 and is_done
    f = frame[i]
    root_p, root_q = vec(q, i, 0), quat(q, i, 3)
    inv_rq = wp.quat_inverse(root_q)

    c = int(lane)
    while c < 730:
        _wc(critic, terminal_critic, i, c, obs[i, 1019 + c], save)
        c += 32

    if lane < 3:
        _wc(critic, terminal_critic, i, 730 + lane, wp.quat_rotate_inv(root_q, vec(ref, f, 0) - root_p)[lane], save)
    elif lane < 9:
        idx = lane - 3
        rmat = wp.quat_to_matrix(inv_rq * quat(ref, f, 3))
        _wc(critic, terminal_critic, i, 730 + lane, rmat[idx // 2, idx % 2], save)
    elif lane < 23:
        j = lane - 9
        bj = ids[j]
        bp = wp.quat_rotate_inv(root_q, wp.vec3(pos[i, bj, 0], pos[i, bj, 1], pos[i, bj, 2]) - root_p)
        kp = 739 + 3 * j
        _wc(critic, terminal_critic, i, kp + 0, bp[0], save)
        _wc(critic, terminal_critic, i, kp + 1, bp[1], save)
        _wc(critic, terminal_critic, i, kp + 2, bp[2], save)
        bq = wp.quat(rot[i, bj, 1], rot[i, bj, 2], rot[i, bj, 3], rot[i, bj, 0])
        bmat = wp.quat_to_matrix(inv_rq * bq)
        k0 = 781 + 6 * j
        for r in range(3):
            _wc(critic, terminal_critic, i, k0 + 2 * r + 0, bmat[r, 0], save)
            _wc(critic, terminal_critic, i, k0 + 2 * r + 1, bmat[r, 1], save)

    if lane < 3:
        _shift_c(critic, terminal_critic, i, 865 + lane, 3, 9, wp.quat_rotate_inv(root_q, vec(v, i, 0))[lane], reset, save)
    elif lane < 6:
        j = lane - 3
        _shift_c(critic, terminal_critic, i, 895 + j, 3, 9, v[i, 3 + j], reset, save)
    elif lane < 9:
        j = lane - 6
        _shift_c(critic, terminal_critic, i, 1795 + j, 3, 9, wp.quat_rotate_inv(root_q, wp.vec3(0.0, 0.0, -1.0))[j], reset, save)

    if lane < 29:
        b = order[lane]
        _shift_c(critic, terminal_critic, i, 925 + lane, 29, 9, q[i, 7 + b] - defaults[i, b], reset, save)
        _shift_c(critic, terminal_critic, i, 1215 + lane, 29, 9, v[i, 6 + b], reset, save)
        _shift_c(critic, terminal_critic, i, 1505 + lane, 29, 9, act[i, lane], reset, save)

    if lane < 2:
        if mode == 2:
            error_in[i, lane] = 0.0
        _wc(critic, terminal_critic, i, 1825 + lane, wp.where(reset, 0.0, wp.clamp(error_in[i, lane] / 0.1, -5.0, 5.0)), save)

    if lane < 18:
        force = wp.where(reset, 0.0, peak[i, lane])
        _shift_c(critic, terminal_critic, i, 1827 + lane, 54, 3, wp.where(force > 1.0, 1.0, 0.0), reset, save)
        _shift_c(critic, terminal_critic, i, 1845 + lane, 54, 3, pos[i, contact_ids[lane], 2], reset, save)
        _shift_c(critic, terminal_critic, i, 1863 + lane, 54, 3, wp.log(1.0 + 0.01 * force), reset, save)

    if save:
        c = int(lane)
        while c < 1749:
            terminal_obs[i, c] = obs[i, c]
            c += 32


class FusedContactHistory:
    """Drop-in fused ContactHistory eliminating intermediate force writes & PyTorch norms."""

    def __init__(self, engine, m, names):
        from .motion import BODIES

        if len(names) != 18 or [names[4], names[8]] != [BODIES[3], BODIES[6]]:
            raise ValueError("support order")
        self.ids = torch.tensor([m.body(k).id for k in names], device=engine.device)
        self.ids_i32 = self.ids.to(torch.int32)
        order = self.ids.tolist()
        self.map = wp.array([order.index(int(b)) if b in order else -1 for b in m.geom_bodyid], dtype=wp.int32)
        self.floor = int(m.geom("floor").id)
        self.peak = engine.q.new_zeros(engine.n, 20)
        self.net = engine.q.new_zeros(engine.n, 20, 3)
        self.n = engine.n
        self._wp_net, self._wp_peak = wp.from_torch(self.net), wp.from_torch(self.peak)

    def observe(self, m, d):
        wp.launch(
            fused_contact_force_reduce,
            d.naconmax,
            inputs=[
                m.opt.cone, d.contact.frame, d.contact.friction, d.contact.dim,
                d.contact.efc_address, d.contact.worldid, d.contact.adhesion,
                d.efc.force, d.nacon, d.contact.geom, self.map, self.floor, self._wp_net,
            ],
        )
        wp.launch(contact_peak_and_zero, (self.n, 20), inputs=[self._wp_net, self._wp_peak])
