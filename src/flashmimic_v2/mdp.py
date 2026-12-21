"""Fused post-integrator transition. No host indexing or data-dependent launches."""

import warp as wp

wp.set_module_options({"max_unroll": 1, "enable_backward": False})
F = wp.array2d(dtype=wp.float32)
IntVector = wp.array(dtype=wp.int32)


@wp.func
def vec(x: F, i: int, j: int):
    return wp.vec3(x[i, j], x[i, j + 1], x[i, j + 2])


@wp.func
def quat(x: F, i: int, j: int):
    return wp.quat(x[i, j + 1], x[i, j + 2], x[i, j + 3], x[i, j])


@wp.func
def yaw(q: wp.quat, fraction: float):
    a = wp.atan2(2.0 * (q[3] * q[2] + q[0] * q[1]), 1.0 - 2.0 * (q[1] * q[1] + q[2] * q[2]))
    half = 0.5 * fraction * a
    return wp.quat(0.0, 0.0, wp.sin(half), wp.cos(half))


@wp.func
def angle2(q: wp.quat):
    a = 2.0 * wp.atan2(wp.length(wp.vec3(q[0], q[1], q[2])), wp.abs(q[3]))
    return a * a


@wp.func
def mix(e: float, broad: float, narrow: float):
    return 0.3 * wp.exp(-e / (broad * broad)) + 0.7 * wp.exp(-e / (narrow * narrow))


@wp.func
def history(obs: F, i: int, first: int, width: int, j: int, x: float, reset: bool):
    k = first + j
    for h in range(9):
        v = x
        if not reset:
            v = obs[i, k + width]
        obs[i, k] = v
        k += width
    obs[i, k] = x


@wp.kernel
def decode(
    obs: F,
    units: F,
    defaults: F,
    scale: wp.array(dtype=float),
    order: IntVector,
    physical: F,
    ctrl: F,
):
    i, j = wp.tid()
    c = order[j]
    u = units[i, j]
    base = (obs[i, 990 + j] - defaults[i, c]) / scale[c]
    base += 0.0637 * (10.0 * obs[i, 1063 + j]) / scale[c]
    a = wp.clamp(base + 2.25 * u + 2.25 * u * u * u, -20.0, 20.0)
    ctrl[i, c] = defaults[i, c] + scale[c] * a
    physical[i, j] = a


@wp.kernel
def transition(
    ref: F,
    ends: IntVector,
    clip: IntVector,
    frame: IntVector,
    ids: IntVector,
    order: IntVector,
    q: F,
    v: F,
    pos: wp.array3d(dtype=float),
    rot: wp.array3d(dtype=float),
    warm: F,
    defaults: F,
    action: F,
    units: F,
    prev: F,
    obs: F,
    mirror: F,
    sym: IntVector,
    sign: wp.array(dtype=float),
    stats: F,
    score: F,
    flags: wp.array2d(dtype=int),
    limits: F,
    command_root: F,
    future_offsets: IntVector,
    obs_rng: IntVector,
    training: int,
    initial: int,
    seed: int,
    skip_obs: int,
):
    i = wp.tid()
    if initial == 2 and flags[i, 0] == 0 and flags[i, 2] == 0:
        return
    f = frame[i]
    last = ends[clip[i]] - 1
    # Only the two-phase trainer (2) scores the command before advancing it.
    if initial == 0 and training != 2:
        f = wp.min(f + 1, last)
    rng_step = int(stats[i, 2])
    obs_rng[i] = i + rng_step * q.shape[0]
    state = wp.rand_init(seed, obs_rng[i])
    stats[i, 2] = float(rng_step + 1)
    noise = float(wp.min(training, 1))
    reset = initial != 0
    if not reset:
        p = vec(q, i, 0)
        r = quat(q, i, 3)
        root = vec(ref, f, 0)
        delta = r * wp.quat_inverse(quat(ref, f, 3))
        heading = yaw(delta, 1.0)
        height = 0.9 * stats[i, 0] + 0.1 * root[2]
        stats[i, 0] = height
        limit = wp.where(height < 0.5, 0.75, 0.15)
        dz = wp.abs(root[2] - p[2])
        down = wp.vec3(0.0, 0.0, -1.0)
        tilt = wp.abs(wp.quat_rotate(r, down)[2] - wp.quat_rotate(quat(ref, f, 3), down)[2])
        unified = dz > 0.25 or tilt > 0.8
        strict = dz > limit or angle2(delta) > 0.2
        ep = float(0.0)
        er = float(0.0)
        anchor = wp.vec3(p[0], p[1], root[2])
        if training == 2:
            # v161 post_compute publishes relative K7 targets with the command.
            # The relative heading is halved before conversion to a quaternion.
            prior = quat(command_root, i, 3)
            heading = yaw(prior * wp.quat_inverse(quat(ref, f, 3)), 0.5)
            anchor = wp.vec3(command_root[i, 0], command_root[i, 1], root[2])
        for j in range(14):
            b = ids[j]
            error = (
                anchor
                + wp.quat_rotate(heading, vec(ref, f, 13 * j) - root)
                - wp.vec3(pos[i, b, 0], pos[i, b, 1], pos[i, b, 2])
            )
            robot = wp.quat(rot[i, b, 1], rot[i, b, 2], rot[i, b, 3], rot[i, b, 0])
            ep += wp.dot(error, error)
            er += angle2(heading * quat(ref, f, 13 * j + 3) * wp.quat_inverse(robot))
            foot = j == 3 or j == 6
            if (foot or j == 10 or j == 13) and wp.abs(error[2]) > limit:
                strict = True
            if foot and wp.length(error) > 0.2:
                strict = True
        rate = float(0.0)
        acc = float(0.0)
        for j in range(29):
            u = units[i, j]
            residual = 2.25 * u * (1.0 + u * u)
            d = residual - prev[i, j]
            a = d - prev[i, j] + prev[i, j + 29]
            rate += d * d
            acc += a * a
            prev[i, j + 29] = prev[i, j]
            prev[i, j] = residual
        score[i, 0] = mix(ep / 14.0, 0.30, 0.105)
        score[i, 1] = mix(er / 14.0, 0.40, 0.15)
        score[i, 2] = -0.02 * rate
        score[i, 3] = wp.where(stats[i, 3] >= 2.0, -0.025 * acc, 0.0)
        stats[i, 3] += 1.0
        flags[i, 0] = int(unified)
        flags[i, 1] = int(strict)
        flags[i, 2] = int(f == last or (training == 1 and stats[i, 3] >= 500.0))
        if training == 2 and not unified and f < last:
            f += 1
        reset = training == 1 and (unified or flags[i, 2] == 1)
    if reset:
        if training == 1:
            c = wp.randi(state, 0, ends.shape[0])
            first = int(0)
            if c > 0:
                first = ends[c - 1]
            clip[i] = c
            last = ends[c] - 1
            f = wp.randi(state, first, last)
        stats[i, 3] = 0.0
        stats[i, 0] = ref[f, 2]
        if initial == 1:
            stats[i, 1] = wp.randf(state, 4.0, 6.0)
        for j in range(7):
            q[i, j] = ref[f, j]
        ang = wp.quat_rotate_inv(quat(q, i, 3), vec(ref, f, 10))
        for j in range(3):
            v[i, j] = ref[f, 7 + j]
            v[i, 3 + j] = ang[j]
        for j in range(29):
            q[i, 7 + j] = ref[f, 182 + j]
            v[i, 6 + j] = ref[f, 211 + j]
            action[i, j] = 0.0
            prev[i, j] = 0.0
            prev[i, j + 29] = 0.0
        if training > 0:
            euler = wp.quat_rpy(
                wp.randf(state, -0.1, 0.1), wp.randf(state, -0.1, 0.1), wp.randf(state, -0.2, 0.2)
            )
            pose = euler * quat(q, i, 3)
            q[i, 3] = pose[3]
            for j in range(3):
                q[i, 4 + j] = pose[j]
                q[i, j] += wp.randf(state, -1.0, 1.0) * wp.where(j == 2, 0.01, 0.05)
                v[i, j] += wp.randf(state, -1.0, 1.0) * wp.where(j == 2, 0.2, 0.5)
            perturb = wp.vec3(
                wp.randf(state, -0.52, 0.52),
                wp.randf(state, -0.52, 0.52),
                wp.randf(state, -0.78, 0.78),
            )
            av = wp.quat_rotate_inv(pose, vec(ref, f, 10) + perturb)
            for j in range(3):
                v[i, j + 3] = av[j]
            for j in range(29):
                noisy = q[i, j + 7] + wp.randf(state, -0.1, 0.1)
                q[i, j + 7] = wp.clamp(noisy, limits[j, 0], limits[j, 1])
        for j in range(35):
            warm[i, j] = 0.0
    frame[i] = f
    robot_q = quat(q, i, 3)
    if training > 0 and initial != 2:
        stats[i, 1] -= 0.02
        if stats[i, 1] < 1.0e-6:
            stats[i, 1] = wp.randf(state, 4.0, 6.0)
            push = wp.quat_rotate_inv(
                robot_q,
                wp.vec3(
                    wp.randf(state, -0.52, 0.52),
                    wp.randf(state, -0.52, 0.52),
                    wp.randf(state, -0.78, 0.78),
                ),
            )
            for j in range(3):
                v[i, j] += wp.where(j == 2, 0.2, 0.5) * wp.randf(state, -1.0, 1.0)
                v[i, j + 3] += push[j]
    if skip_obs != 0:
        return
    gravity = wp.quat_rotate_inv(robot_q, wp.vec3(0.0, 0.0, -1.0))
    goal_q = quat(ref, f, 3)
    inv = wp.quat_inverse(yaw(goal_q, 1.0))
    relative = wp.quat_to_matrix(wp.quat_inverse(robot_q) * goal_q)
    for j in range(3):
        history(obs, i, 0, 3, j, v[i, 3 + j] + noise * wp.randf(state, -0.2, 0.2), reset)
        history(obs, i, 900, 3, j, gravity[j] + noise * wp.randf(state, -0.05, 0.05), reset)
        for k in range(2):
            history(
                obs,
                i,
                930,
                6,
                2 * j + k,
                relative[j, k] + noise * wp.randf(state, -0.05, 0.05),
                reset,
            )
    for j in range(29):
        b = order[j]
        history(
            obs,
            i,
            30,
            29,
            j,
            q[i, 7 + b] - defaults[i, b] + noise * wp.randf(state, -0.01, 0.01),
            reset,
        )
        history(obs, i, 320, 29, j, v[i, 6 + b] + noise * wp.randf(state, -0.5, 0.5), reset)
        history(obs, i, 610, 29, j, action[i, j], reset)
        obs[i, 990 + j] = ref[f, 182 + b]
    for t in range(10):
        g = wp.min(last, f + future_offsets[t])
        k0 = 1019 + t * 73
        future = quat(ref, g, 3)
        xyz = wp.quat_rotate(inv, vec(ref, g, 0) - vec(ref, f, 0))
        mat = wp.quat_to_matrix(inv * future)
        lin = wp.quat_rotate_inv(future, vec(ref, g, 7))
        omega = wp.quat_rotate_inv(future, vec(ref, g, 10))
        for j in range(3):
            obs[i, k0 + j] = xyz[j]
            obs[i, k0 + 3 + 2 * j] = mat[j, 0]
            obs[i, k0 + 4 + 2 * j] = mat[j, 1]
            obs[i, k0 + 9 + j] = lin[j]
            obs[i, k0 + 12 + j] = omega[j]
        for j in range(29):
            obs[i, k0 + 15 + j] = ref[g, 182 + order[j]]
            obs[i, k0 + 44 + j] = 0.1 * ref[g, 211 + order[j]]
    if training == 1:
        for j in range(1749):
            mirror[i, j] = obs[i, sym[j]] * sign[j]


@wp.kernel
def reduce_contacts(
    n: IntVector,
    worlds: IntVector,
    geoms: wp.array(dtype=wp.vec2i),
    mapping: IntVector,
    floor: int,
    force: wp.array(dtype=wp.spatial_vector),
    net: wp.array3d(dtype=float),
):
    j = wp.tid()
    if j < n[0]:
        pair = geoms[j]
        row = worlds[j]
        for k in range(2):
            b = mapping[pair[k]]
            if b >= 0:
                for axis in range(3):
                    f = wp.where(k == 0, -1.0, 1.0) * force[j][axis]
                    if pair[1 - k] == floor:
                        wp.atomic_add(net, row, b, axis, f)
                    if b == 4 or b == 8:
                        wp.atomic_add(net, row, 18 + b // 4 - 1, axis, f)
