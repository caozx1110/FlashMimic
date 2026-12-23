"""Opt-in MJWarp <=12-box analytical terrain, 11x11 height scan, and Critic privileged boxes.

Strict Actor / Critic privilege isolation (Direct engine, RobotSpec-generic):
  - Actor observes ONLY base proprio+goal (e.g. G1 1749D, T800 1545D) + 121D pelvis-yaw-aligned
    local 11x11 height scan (G1 1870D, T800 1666D). Actor NEVER receives terrain_box_00..11
    geometry, body linear velocity, global root height, or env/clip IDs.
  - Critic appends noise-free 121D local height scan (cols base_critic..base_critic+121) + 156D
    privileged terrain_box_00..11 geometry in pelvis body frame
    (12 x [pos_b(3), rot6_b(6), half(3), active(1)], inactive slots strictly zeroed).
  - Default OFF: when ``terrain_pack is None``, zero XML edits, zero extra buffers, and zero
    kernels execute, preserving bit-exact flat behavior.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco as mj
import numpy as np
import torch
import warp as wp

from flashmimic.tasks.analytical_terrain import (
    AnalyticalTerrainTable,
    DEFAULT_HEIGHT_SCAN_CLIP,
    DEFAULT_HEIGHT_SCAN_DIM,
    DEFAULT_HEIGHT_SCAN_OFFSET_Z,
    DEFAULT_RAY_ORIGIN_Z_OFFSET,
    MAX_TERRAIN_BOXES,
    TERRAIN_GEOM_PREFIX,
    UNUSED_BOX_HALF,
    UNUSED_BOX_POS,
    UNUSED_BOX_QUAT_WXYZ,
    UNUSED_BOX_RBOUND,
    compute_height_scan_torch,
    make_height_scan_grid,
    quat_wxyz_to_rotmat_np,
)

from .mdp import F, IntVector, quat, vec

wp.set_module_options({"max_unroll": 1, "enable_backward": False})

BASE_ACTOR_OBS_DIM = 1749
BASE_CRITIC_OBS_DIM = 2043
TERRAIN_HEIGHT_SCAN_DIM = DEFAULT_HEIGHT_SCAN_DIM  # 121
TERRAIN_BOX_FEAT_DIM = 13  # pos_b(3) + rot6_b(6) + half(3) + active(1)
TERRAIN_BOXES_DIM = MAX_TERRAIN_BOXES * TERRAIN_BOX_FEAT_DIM  # 156
TERRAIN_ACTOR_OBS_DIM = BASE_ACTOR_OBS_DIM + TERRAIN_HEIGHT_SCAN_DIM  # 1870 (G1 default)
TERRAIN_CRITIC_OBS_DIM = BASE_CRITIC_OBS_DIM + TERRAIN_HEIGHT_SCAN_DIM + TERRAIN_BOXES_DIM  # 2320 (G1 default)


def terrain_actor_obs_dim(spec, *, actor_blind_terrain: bool = False) -> int:
    """Return Actor observation width with opt-in terrain height scan for any ``RobotSpec``."""
    return int(spec.actor_dim) + (0 if actor_blind_terrain else TERRAIN_HEIGHT_SCAN_DIM)


def terrain_critic_obs_dim(spec, num_support: int, *, num_slots: int = MAX_TERRAIN_BOXES) -> int:
    """Return Critic observation width with terrain height scan + privileged boxes for any ``RobotSpec``."""
    return int(spec.critic_dim(num_support)) + TERRAIN_HEIGHT_SCAN_DIM + int(num_slots) * TERRAIN_BOX_FEAT_DIM


@dataclass(frozen=True)
class TerrainPack:
    """Device-ready clip-indexed <=12-box analytical terrain table for FlashMimic."""

    table_pos: torch.Tensor      # (R, K, 3) float32
    table_quat: torch.Tensor     # (R, K, 4) float32 wxyz
    table_rot: torch.Tensor      # (R, K, 3, 3) float32
    table_half: torch.Tensor     # (R, K, 3) float32
    table_rbound: torch.Tensor   # (R, K) float32
    table_active: torch.Tensor   # (R, K) float32
    clip_to_row: torch.Tensor    # (num_clips,) int32
    num_slots: int = MAX_TERRAIN_BOXES
    floor_z: float = 0.0

    @classmethod
    def from_table(
        cls,
        table: AnalyticalTerrainTable,
        *,
        clip_to_row: np.ndarray | torch.Tensor | None = None,
        device: str | torch.device = "cuda:0",
        floor_z: float = 0.0,
    ) -> "TerrainPack":
        dev = torch.device(device)
        if clip_to_row is None:
            c2r = torch.arange(table.num_clips, dtype=torch.int32, device=dev)
        else:
            c2r = torch.as_tensor(clip_to_row, dtype=torch.int32, device=dev).contiguous()
        return cls(
            table_pos=torch.as_tensor(table.clip_pos, dtype=torch.float32, device=dev).contiguous(),
            table_quat=torch.as_tensor(table.clip_quat, dtype=torch.float32, device=dev).contiguous(),
            table_rot=torch.as_tensor(table.clip_rot, dtype=torch.float32, device=dev).contiguous(),
            table_half=torch.as_tensor(table.clip_half, dtype=torch.float32, device=dev).contiguous(),
            table_rbound=torch.as_tensor(table.clip_rbound, dtype=torch.float32, device=dev).contiguous(),
            table_active=torch.as_tensor(table.clip_active, dtype=torch.float32, device=dev).contiguous(),
            clip_to_row=c2r,
            num_slots=int(table.num_slots),
            floor_z=float(floor_z),
        )

    @classmethod
    def for_mixed_corpus(
        cls,
        flat_clip_count: int,
        terrain_table: AnalyticalTerrainTable,
        *,
        device: str | torch.device = "cuda:0",
        floor_z: float = 0.0,
    ) -> "TerrainPack":
        """Prepend row 0 (all-inactive parked boxes) for flat clips ``[0, flat_clip_count)``."""
        if flat_clip_count < 0:
            raise ValueError(f"flat_clip_count must be >= 0, got {flat_clip_count}")
        k = int(terrain_table.num_slots)
        empty_pos = np.broadcast_to(np.asarray(UNUSED_BOX_POS, dtype=np.float32), (1, k, 3)).copy()
        empty_quat = np.broadcast_to(
            np.asarray(UNUSED_BOX_QUAT_WXYZ, dtype=np.float32), (1, k, 4)
        ).copy()
        empty_rot = quat_wxyz_to_rotmat_np(empty_quat).astype(np.float32)
        empty_half = np.broadcast_to(np.asarray(UNUSED_BOX_HALF, dtype=np.float32), (1, k, 3)).copy()
        empty_rbound = np.full((1, k), UNUSED_BOX_RBOUND, dtype=np.float32)
        empty_active = np.zeros((1, k), dtype=np.float32)

        table = AnalyticalTerrainTable(
            clip_pos=np.ascontiguousarray(np.concatenate([empty_pos, terrain_table.clip_pos], axis=0)),
            clip_quat=np.ascontiguousarray(np.concatenate([empty_quat, terrain_table.clip_quat], axis=0)),
            clip_rot=np.ascontiguousarray(np.concatenate([empty_rot, terrain_table.clip_rot], axis=0)),
            clip_half=np.ascontiguousarray(np.concatenate([empty_half, terrain_table.clip_half], axis=0)),
            clip_rbound=np.ascontiguousarray(np.concatenate([empty_rbound, terrain_table.clip_rbound], axis=0)),
            clip_active=np.ascontiguousarray(np.concatenate([empty_active, terrain_table.clip_active], axis=0)),
        )
        c2r = np.concatenate(
            [
                np.zeros((flat_clip_count,), dtype=np.int32),
                np.arange(1, 1 + terrain_table.num_clips, dtype=np.int32),
            ]
        )
        return cls.from_table(table, clip_to_row=c2r, device=device, floor_z=floor_z)


@wp.func
def _slab_lo(o: float, d: float, h: float) -> float:
    par = wp.abs(d) < 1.0e-8
    sd = wp.where(par, 1.0, d)
    inv = 1.0 / sd
    t1 = (-h - o) * inv
    t2 = (h - o) * inv
    return wp.where(par, wp.where(wp.abs(o) <= h, -1.0e9, 1.0e9), wp.min(t1, t2))


@wp.func
def _slab_hi(o: float, d: float, h: float) -> float:
    par = wp.abs(d) < 1.0e-8
    sd = wp.where(par, 1.0, d)
    inv = 1.0 / sd
    t1 = (-h - o) * inv
    t2 = (h - o) * inv
    return wp.where(par, wp.where(wp.abs(o) <= h, 1.0e9, -1.0e9), wp.max(t1, t2))


@wp.func
def _raycast_vertical_obbs_at_xy(
    rx: float,
    ry: float,
    z0: float,
    env_id: int,
    num_slots: int,
    floor_z: float,
    box_pos: wp.array3d(dtype=float),
    box_rot: wp.array4d(dtype=float),
    box_half: wp.array3d(dtype=float),
    box_active: F,
) -> float:
    best_z = float(floor_z)
    for k in range(num_slots):
        if box_active[env_id, k] > 0.5:
            prx = rx - box_pos[env_id, k, 0]
            pry = ry - box_pos[env_id, k, 1]
            prz = z0 - box_pos[env_id, k, 2]
            r00 = float(box_rot[env_id, k, 0, 0])
            r01 = float(box_rot[env_id, k, 0, 1])
            r02 = float(box_rot[env_id, k, 0, 2])
            r10 = float(box_rot[env_id, k, 1, 0])
            r11 = float(box_rot[env_id, k, 1, 1])
            r12 = float(box_rot[env_id, k, 1, 2])
            r20 = float(box_rot[env_id, k, 2, 0])
            r21 = float(box_rot[env_id, k, 2, 1])
            r22 = float(box_rot[env_id, k, 2, 2])

            ox = r00 * prx + r10 * pry + r20 * prz
            oy = r01 * prx + r11 * pry + r21 * prz
            oz = r02 * prx + r12 * pry + r22 * prz
            dx, dy, dz = -r20, -r21, -r22
            hx = float(box_half[env_id, k, 0])
            hy = float(box_half[env_id, k, 1])
            hz = float(box_half[env_id, k, 2])

            tx_lo = _slab_lo(ox, dx, hx)
            tx_hi = _slab_hi(ox, dx, hx)
            ty_lo = _slab_lo(oy, dy, hy)
            ty_hi = _slab_hi(oy, dy, hy)
            tz_lo = _slab_lo(oz, dz, hz)
            tz_hi = _slab_hi(oz, dz, hz)

            t_enter = wp.max(wp.max(tx_lo, ty_lo), tz_lo)
            t_exit = wp.min(wp.min(tx_hi, ty_hi), tz_hi)
            if t_exit >= t_enter and t_exit >= 0.0 and t_enter >= 0.0:
                best_z = wp.max(best_z, z0 - t_enter)
    return best_z


@wp.kernel
def apply_terrain_boxes_kernel(
    clip: IntVector,
    clip_to_row: IntVector,
    done: wp.array(dtype=wp.uint8),
    table_pos: wp.array3d(dtype=float),
    table_quat: wp.array3d(dtype=float),
    table_rot: wp.array4d(dtype=float),
    table_half: wp.array3d(dtype=float),
    table_rbound: F,
    table_active: F,
    env_pos: wp.array3d(dtype=float),
    env_quat: wp.array3d(dtype=float),
    env_rot: wp.array4d(dtype=float),
    env_half: wp.array3d(dtype=float),
    env_active: F,
    m_geom_pos: wp.array3d(dtype=float),
    m_geom_quat: wp.array3d(dtype=float),
    m_geom_size: wp.array3d(dtype=float),
    m_geom_rbound: F,
    m_geom_aabb: wp.array4d(dtype=float),
    d_geom_xpos: wp.array3d(dtype=float),
    d_geom_xquat: wp.array3d(dtype=float),
    geom_start: int,
    masked: int,
):
    i, k = wp.tid()
    if masked != 0 and done[i] == wp.uint8(0):
        return
    row = clip_to_row[clip[i]]
    g = geom_start + k

    px, py, pz = table_pos[row, k, 0], table_pos[row, k, 1], table_pos[row, k, 2]
    qw, qx, qy, qz = (
        table_quat[row, k, 0],
        table_quat[row, k, 1],
        table_quat[row, k, 2],
        table_quat[row, k, 3],
    )
    hx, hy, hz = table_half[row, k, 0], table_half[row, k, 1], table_half[row, k, 2]
    rb = table_rbound[row, k]
    act = table_active[row, k]

    env_pos[i, k, 0] = px
    env_pos[i, k, 1] = py
    env_pos[i, k, 2] = pz
    env_quat[i, k, 0] = qw
    env_quat[i, k, 1] = qx
    env_quat[i, k, 2] = qy
    env_quat[i, k, 3] = qz
    env_half[i, k, 0] = hx
    env_half[i, k, 1] = hy
    env_half[i, k, 2] = hz
    env_active[i, k] = act
    for r in range(3):
        for c in range(3):
            env_rot[i, k, r, c] = table_rot[row, k, r, c]

    # Sync all 7 MJWarp 4.2 per-world static geom buffers (kinematics() skips worldbody geoms).
    m_geom_pos[i, g, 0] = px
    m_geom_pos[i, g, 1] = py
    m_geom_pos[i, g, 2] = pz
    m_geom_quat[i, g, 0] = qw
    m_geom_quat[i, g, 1] = qx
    m_geom_quat[i, g, 2] = qy
    m_geom_quat[i, g, 3] = qz
    m_geom_size[i, g, 0] = hx
    m_geom_size[i, g, 1] = hy
    m_geom_size[i, g, 2] = hz
    m_geom_rbound[i, g] = rb
    m_geom_aabb[i, g, 0, 0] = 0.0
    m_geom_aabb[i, g, 0, 1] = 0.0
    m_geom_aabb[i, g, 0, 2] = 0.0
    m_geom_aabb[i, g, 1, 0] = hx
    m_geom_aabb[i, g, 1, 1] = hy
    m_geom_aabb[i, g, 1, 2] = hz
    d_geom_xpos[i, g, 0] = px
    d_geom_xpos[i, g, 1] = py
    d_geom_xpos[i, g, 2] = pz
    d_geom_xquat[i, g, 0] = qw
    d_geom_xquat[i, g, 1] = qx
    d_geom_xquat[i, g, 2] = qy
    d_geom_xquat[i, g, 3] = qz


@wp.kernel
def write_actor_height_scan_kernel(
    height_scan: F,
    obs: F,
    done: wp.array(dtype=wp.uint8),
    obs_rng: IntVector,
    seed: int,
    noise_max: float,
    masked: int,
    clip_range: float,
    blind_mode: int,  # 0=none, 1=zero, 2=center_flat
):
    """Write 121D local height scan into obs[:, obs_dim-121:obs_dim] with optional graph-safe uniform noise."""
    i, j = wp.tid()
    if masked != 0 and done[i] == wp.uint8(0):
        return
    val = float(height_scan[i, j])
    if blind_mode == 1:
        val = float(0.0)
    elif blind_mode == 2:
        val = float(height_scan[i, 60])  # (11//2)*11 + (11//2) = 60
    elif noise_max > 0.0:
        state = wp.rand_init(seed ^ 0x7E44A1, obs_rng[i] * 128 + j)
        val = wp.clamp(val + wp.randf(state, -noise_max, noise_max), -clip_range, clip_range)
    actor_base = obs.shape[1] - 121
    obs[i, actor_base + j] = val


@wp.kernel
def terrain_ground_z_5pt_kernel(
    ref: F,
    old_frame: IntVector,
    ids: IntVector,
    pos: wp.array3d(dtype=float),
    box_pos: wp.array3d(dtype=float),
    box_rot: wp.array4d(dtype=float),
    box_half: wp.array3d(dtype=float),
    box_active: F,
    ground_z_out: F,
    num_slots: int,
    floor_z: float,
    ray_z_offset: float,
):
    """Query exact local terrain surface z at 5 points: ref_pelvis, ref_lfoot, ref_rfoot, rob_lfoot, rob_rfoot."""
    i, pt = wp.tid()
    f = old_frame[i]
    z0 = float(ref[f, 2]) + ray_z_offset
    rx = float(0.0)
    ry = float(0.0)
    if pt == 0:
        rx = float(ref[f, 0])
        ry = float(ref[f, 1])
    elif pt == 1:
        rx = float(ref[f, 13 * 3 + 0])
        ry = float(ref[f, 13 * 3 + 1])
    elif pt == 2:
        rx = float(ref[f, 13 * 6 + 0])
        ry = float(ref[f, 13 * 6 + 1])
    elif pt == 3:
        b = int(ids[3])
        rx = float(pos[i, b, 0])
        ry = float(pos[i, b, 1])
    else:
        b = int(ids[6])
        rx = float(pos[i, b, 0])
        ry = float(pos[i, b, 1])
    ground_z_out[i, pt] = _raycast_vertical_obbs_at_xy(
        rx, ry, z0, i, num_slots, floor_z, box_pos, box_rot, box_half, box_active
    )


@wp.func
def _wc_t(critic: F, term: F, i: int, col: int, val: float, save: bool):
    critic[i, col] = val
    if save:
        term[i, col] = val


@wp.kernel
def write_critic_terrain_2d(
    q: F,
    height_scan: F,
    box_pos: wp.array3d(dtype=float),
    box_quat: wp.array3d(dtype=float),
    box_half: wp.array3d(dtype=float),
    box_active: F,
    obs: F,
    critic: F,
    terminal_obs: F,
    terminal_critic: F,
    done: wp.array(dtype=wp.uint8),
    num_slots: int,
    mode: int,  # 0=full reset, 1=step + save terminal on done, 2=masked reset on done only
    copy_actor_height: int,  # 1=perceptual (base+121)D Actor, 0=blind base Actor (T2)
):
    """Append noise-free 121D height scan + privileged 156D terrain_box_00..11 to Critic ONLY."""
    i, lane = wp.tid()
    is_done = done[i] != wp.uint8(0)
    if mode == 2 and not is_done:
        return
    save = mode == 1 and is_done

    critic_base = critic.shape[1] - (121 + 13 * num_slots)
    box_base = critic_base + 121
    actor_base = obs.shape[1] - 121

    # 1. Noise-free 121D height scan -> critic[:, critic_base : critic_base + 121]
    #    (+ terminal_obs[:, actor_base : actor_base + 121] on save if perceptual Actor).
    c = int(lane)
    while c < 121:
        _wc_t(critic, terminal_critic, i, critic_base + c, height_scan[i, c], save)
        if save and copy_actor_height != 0:
            terminal_obs[i, actor_base + c] = obs[i, actor_base + c]
        c += 32

    # 2. Privileged terrain_box_00..11 in pelvis body frame -> critic[:, box_base : box_base + 13 * num_slots].
    if lane < num_slots:
        k = lane
        base = box_base + 13 * k
        if box_active[i, k] > 0.5:
            root_p = vec(q, i, 0)
            root_q = quat(q, i, 3)
            inv_rq = wp.quat_inverse(root_q)
            bp = wp.quat_rotate_inv(
                root_q,
                wp.vec3(box_pos[i, k, 0], box_pos[i, k, 1], box_pos[i, k, 2]) - root_p,
            )
            _wc_t(critic, terminal_critic, i, base + 0, wp.clamp(bp[0], -10.0, 10.0), save)
            _wc_t(critic, terminal_critic, i, base + 1, wp.clamp(bp[1], -10.0, 10.0), save)
            _wc_t(critic, terminal_critic, i, base + 2, wp.clamp(bp[2], -10.0, 10.0), save)
            bq = wp.quat(box_quat[i, k, 1], box_quat[i, k, 2], box_quat[i, k, 3], box_quat[i, k, 0])
            rmat = wp.quat_to_matrix(inv_rq * bq)
            for r in range(3):
                _wc_t(critic, terminal_critic, i, base + 3 + 2 * r + 0, rmat[r, 0], save)
                _wc_t(critic, terminal_critic, i, base + 3 + 2 * r + 1, rmat[r, 1], save)
            _wc_t(critic, terminal_critic, i, base + 9, box_half[i, k, 0], save)
            _wc_t(critic, terminal_critic, i, base + 10, box_half[i, k, 1], save)
            _wc_t(critic, terminal_critic, i, base + 11, box_half[i, k, 2], save)
            _wc_t(critic, terminal_critic, i, base + 12, 1.0, save)
        else:
            for off in range(13):
                _wc_t(critic, terminal_critic, i, base + off, 0.0, save)


@wp.kernel
def apply_terrain_termination_kernel(
    ref: F,
    ends: IntVector,
    clip: IntVector,
    old_frame: IntVector,
    frame: IntVector,
    ids: IntVector,
    q: F,
    pos: wp.array3d(dtype=float),
    cv: wp.array3d(dtype=float),
    com: wp.array3d(dtype=float),
    contacts_peak: F,
    box_pos: wp.array3d(dtype=float),
    box_rot: wp.array4d(dtype=float),
    box_half: wp.array3d(dtype=float),
    box_active: F,
    flags: wp.array2d(dtype=int),
    slip_streak: IntVector,
    num_slots: int,
    floor_z: float,
    ray_z_offset: float,
    slip_force_n: float,
    slip_vel_mps: float,
    slip_streak_steps: int,
    terrain_dz_limit: float,
    min_pelvis_height: float,
):
    """SuperSONIC Sec 4.3 / App B.2.3.3 opt-in terrain termination (terrain envs ONLY).

    Flat environments (0 active terrain boxes) are 100% untouched (flags and frame unchanged,
    slip_streak kept at 0). On uneven terrain environments (>=1 active box):
      1. Slip-foot early termination: either foot ground/terrain contact force > slip_force_n
         (20 N) AND horizontal foot velocity > slip_vel_mps (0.4 m/s) for slip_streak_steps
         (3 consecutive 50 Hz steps = 60 ms).
      2. Moderately relaxed vertical tracking tolerance (terrain_dz_limit = 0.35 m vs flat
         0.25 m) so stepping/stair-down stride adjustments are not falsely killed, while
         preserving posture tilt (> 0.8) and minimum pelvis height above local terrain
         (< min_pelvis_height = 0.30 m) safety termination.
    """
    i = wp.tid()
    is_terrain = int(0)
    for k in range(num_slots):
        if box_active[i, k] > 0.5:
            is_terrain = 1
    if is_terrain == 0:
        slip_streak[i] = 0
        return

    # 1. Foot slip detection: ground-only contact forces (cols 4=left_ankle, 8=right_ankle).
    cx = float(com[i, 1, 0])
    cy = float(com[i, 1, 1])
    cz = float(com[i, 1, 2])
    bl = int(ids[3])
    br = int(ids[6])

    wl = wp.vec3(float(cv[i, bl, 0]), float(cv[i, bl, 1]), float(cv[i, bl, 2]))
    rl = wp.vec3(float(pos[i, bl, 0]) - cx, float(pos[i, bl, 1]) - cy, float(pos[i, bl, 2]) - cz)
    vl = wp.vec3(float(cv[i, bl, 3]), float(cv[i, bl, 4]), float(cv[i, bl, 5])) + wp.cross(wl, rl)
    vxy_l = wp.sqrt(vl[0] * vl[0] + vl[1] * vl[1])
    fl = float(contacts_peak[i, 4])

    wr = wp.vec3(float(cv[i, br, 0]), float(cv[i, br, 1]), float(cv[i, br, 2]))
    rr = wp.vec3(float(pos[i, br, 0]) - cx, float(pos[i, br, 1]) - cy, float(pos[i, br, 2]) - cz)
    vr = wp.vec3(float(cv[i, br, 3]), float(cv[i, br, 4]), float(cv[i, br, 5])) + wp.cross(wr, rr)
    vxy_r = wp.sqrt(vr[0] * vr[0] + vr[1] * vr[1])
    fr = float(contacts_peak[i, 8])

    slipping = (fl > slip_force_n and vxy_l > slip_vel_mps) or (fr > slip_force_n and vxy_r > slip_vel_mps)
    streak = int(0)
    if slipping:
        streak = slip_streak[i] + 1
    slip_streak[i] = streak
    slip_fail = streak >= slip_streak_steps

    # 2. Relaxed vertical tracking tolerance + strict tilt & local-ground pelvis height safety.
    old_f = int(old_frame[i])
    last = int(ends[clip[i]]) - 1
    px = float(q[i, 0])
    py = float(q[i, 1])
    pz = float(q[i, 2])
    r = quat(q, i, 3)
    ref_z = float(ref[old_f, 2])
    dz = wp.abs(ref_z - pz)
    down = wp.vec3(0.0, 0.0, -1.0)
    tilt = wp.abs(wp.quat_rotate(r, down)[2] - wp.quat_rotate(quat(ref, old_f, 3), down)[2])
    gz_pelvis = _raycast_vertical_obbs_at_xy(
        px, py, pz + ray_z_offset, i, num_slots, floor_z, box_pos, box_rot, box_half, box_active
    )
    safe_min_h = wp.min(min_pelvis_height, ref_z - gz_pelvis - 0.20)
    low_pelvis = (pz - gz_pelvis) < safe_min_h

    new_fail = (dz > terrain_dz_limit) or (tilt > 0.8) or low_pelvis or slip_fail
    flags[i, 0] = int(new_fail)
    next_f = old_f
    if not new_fail and old_f < last:
        next_f = old_f + 1
    frame[i] = next_f


def compute_critic_terrain_boxes_torch(
    root_pos: torch.Tensor,
    root_quat_wxyz: torch.Tensor,
    box_pos: torch.Tensor,
    box_quat_wxyz: torch.Tensor,
    box_half: torch.Tensor,
    box_active: torch.Tensor,
) -> torch.Tensor:
    """Pure-PyTorch exact reference for Critic privileged terrain_box_00..11 features ``(N, 12*13)``."""
    from .sim import rotation

    r_root = rotation(root_quat_wxyz)  # (N, 3, 3)
    r_box = rotation(box_quat_wxyz)    # (N, K, 3, 3)
    rel_pos = ((box_pos - root_pos[:, None, :]) @ r_root).clamp(-10.0, 10.0)  # (N, K, 3)
    rel_rot = (r_root[:, None].transpose(-1, -2) @ r_box)[..., :2].flatten(-2)  # (N, K, 6)
    act = (box_active > 0.5).to(root_pos.dtype).unsqueeze(-1)  # (N, K, 1)
    feats = torch.cat((rel_pos, rel_rot, box_half, act), dim=-1)  # (N, K, 13)
    feats = feats * act  # zero out inactive slots completely
    return feats.reshape(root_pos.shape[0], -1)


class TerrainAdapter:
    """Static-shape CUDA-graph-safe analytical terrain owner for FlashMimic ``Engine``."""

    def __init__(
        self,
        engine,
        mj_model: mj.MjModel,
        pack: TerrainPack,
        *,
        height_noise_max: float = 0.0,
        blind_mode: str = "none",
    ) -> None:
        if pack.num_slots != MAX_TERRAIN_BOXES:
            raise ValueError(f"Expected {MAX_TERRAIN_BOXES} terrain slots, got {pack.num_slots}")
        if blind_mode not in ("none", "zero", "center_flat"):
            raise ValueError(f"Invalid blind_mode: {blind_mode!r}")
        self.engine = engine
        self.spec = engine.spec
        self.base_actor_dim = int(self.spec.actor_dim)
        self._foot_body_idxs = tuple(self.spec.bodies.index(b) for b in self.spec.foot_bodies)
        if self._foot_body_idxs != (3, 6):
            raise ValueError(
                f"TerrainAdapter requires foot bodies at tracked indices (3, 6), got {self._foot_body_idxs}"
            )
        expected_obs_dim = terrain_actor_obs_dim(
            self.spec, actor_blind_terrain=bool(getattr(engine, "actor_blind_terrain", False))
        )
        if int(engine.obs.shape[1]) != expected_obs_dim:
            raise ValueError(f"Expected engine.obs width {expected_obs_dim}, got {int(engine.obs.shape[1])}")
        self.pack = pack
        self.device = engine.device
        self.n = int(engine.n)
        self.num_slots = int(pack.num_slots)
        self.floor_z = float(pack.floor_z)
        self.height_noise_max = float(height_noise_max)
        self.blind_mode = blind_mode
        self._blind_id = {"none": 0, "zero": 1, "center_flat": 2}[blind_mode]

        geom_ids: list[int] = []
        for k in range(self.num_slots):
            name = f"{TERRAIN_GEOM_PREFIX}{k:02d}"
            gid = int(mj.mj_name2id(mj_model, mj.mjtObj.mjOBJ_GEOM, name))
            if gid < 0:
                raise RuntimeError(
                    f"Missing geom {name!r} in MJCF; pass terrain_box_slots=12 to flashmimic.engine.sim.model()"
                )
            if int(mj_model.geom_bodyid[gid]) != 0:
                raise RuntimeError(f"Terrain geom {name!r} must be attached to worldbody (body 0)")
            geom_ids.append(gid)
        if geom_ids != list(range(geom_ids[0], geom_ids[0] + self.num_slots)):
            raise RuntimeError(f"Terrain box geoms must be contiguous, got {geom_ids}")
        self.geom_start = geom_ids[0]
        self.geom_end = geom_ids[0] + self.num_slots

        # Verify MJWarp 4.2 per-world batching on all 7 target geom buffers.
        m, d = engine.m, engine.d
        self._m_geom_pos = wp.to_torch(m.geom_pos)
        self._m_geom_quat = wp.to_torch(m.geom_quat)
        self._m_geom_size = wp.to_torch(m.geom_size)
        self._m_geom_rbound = wp.to_torch(m.geom_rbound)
        self._m_geom_aabb = wp.to_torch(m.geom_aabb)
        self._d_geom_xpos = wp.to_torch(d.geom_xpos)
        self._d_geom_xquat = wp.to_torch(d.geom_xquat)
        for label, arr in (
            ("m.geom_pos", self._m_geom_pos),
            ("m.geom_quat", self._m_geom_quat),
            ("m.geom_size", self._m_geom_size),
            ("m.geom_rbound", self._m_geom_rbound),
            ("m.geom_aabb", self._m_geom_aabb),
            ("d.geom_xpos", self._d_geom_xpos),
            ("d.geom_xquat", self._d_geom_xquat),
        ):
            if int(arr.shape[0]) != self.n:
                raise RuntimeError(f"MJWarp 4.2 {label} batch dim {arr.shape[0]} != num_envs {self.n}")

        # Fixed-address per-env OBB & height-scan buffers (100% CUDA Graph safe).
        self.env_box_pos = torch.tensor(UNUSED_BOX_POS, dtype=torch.float32, device=self.device).view(
            1, 1, 3
        ).expand(self.n, self.num_slots, 3).contiguous()
        self.env_box_quat = torch.tensor(
            UNUSED_BOX_QUAT_WXYZ, dtype=torch.float32, device=self.device
        ).view(1, 1, 4).expand(self.n, self.num_slots, 4).contiguous()
        self.env_box_rot = torch.eye(3, dtype=torch.float32, device=self.device).view(
            1, 1, 3, 3
        ).expand(self.n, self.num_slots, 3, 3).contiguous()
        self.env_box_half = torch.tensor(UNUSED_BOX_HALF, dtype=torch.float32, device=self.device).view(
            1, 1, 3
        ).expand(self.n, self.num_slots, 3).contiguous()
        self.env_box_active = torch.zeros((self.n, self.num_slots), dtype=torch.float32, device=self.device)
        self.height_grid = torch.as_tensor(
            make_height_scan_grid(), dtype=torch.float32, device=self.device
        ).contiguous()
        self.height_scan = torch.zeros((self.n, TERRAIN_HEIGHT_SCAN_DIM), dtype=torch.float32, device=self.device)
        self.ground_z_5pt = torch.zeros((self.n, 5), dtype=torch.float32, device=self.device)
        self._anchor_pos = torch.zeros((self.n, 3), dtype=torch.float32, device=self.device)
        self._anchor_quat = torch.zeros((self.n, 4), dtype=torch.float32, device=self.device)
        self.slip_streak = torch.zeros((self.n,), dtype=torch.int32, device=self.device)
        self._wp_slip_streak = wp.from_torch(self.slip_streak)
        self._dummy_done_u8 = torch.ones((self.n,), dtype=torch.uint8, device=self.device)

        # Pre-wrapped Warp views (0 allocation inside CUDA Graph).
        self._wp_apply_base = list(
            map(
                wp.from_torch,
                [
                    pack.clip_to_row,
                    pack.table_pos,
                    pack.table_quat,
                    pack.table_rot,
                    pack.table_half,
                    pack.table_rbound,
                    pack.table_active,
                    self.env_box_pos,
                    self.env_box_quat,
                    self.env_box_rot,
                    self.env_box_half,
                    self.env_box_active,
                    self._m_geom_pos,
                    self._m_geom_quat,
                    self._m_geom_size,
                    self._m_geom_rbound,
                    self._m_geom_aabb,
                    self._d_geom_xpos,
                    self._d_geom_xquat,
                ],
            )
        )
        self._wp_gz_box = list(
            map(
                wp.from_torch,
                [
                    self.env_box_pos,
                    self.env_box_rot,
                    self.env_box_half,
                    self.env_box_active,
                    self.ground_z_5pt,
                ],
            )
        )
        self._wp_critic_box = list(
            map(
                wp.from_torch,
                [
                    self.height_scan,
                    self.env_box_pos,
                    self.env_box_quat,
                    self.env_box_half,
                    self.env_box_active,
                ],
            )
        )

    def apply_for_clips(self, clip: torch.Tensor, done: torch.Tensor | None = None) -> None:
        done_u8 = self._dummy_done_u8 if done is None else done.view(torch.uint8)
        masked = 0 if done is None else 1
        wp.launch(
            apply_terrain_boxes_kernel,
            (self.n, self.num_slots),
            inputs=[
                wp.from_torch(clip),
                self._wp_apply_base[0],
                wp.from_torch(done_u8),
                *self._wp_apply_base[1:],
                self.geom_start,
                masked,
            ],
        )

    def update_height_scan(
        self,
        q: torch.Tensor,
        obs: torch.Tensor,
        obs_rng: torch.Tensor,
        *,
        seed: int,
        training: int,
        initial: int,
        done: torch.Tensor | None = None,
        write_to_actor_obs: bool = True,
    ) -> None:
        # Compute noise-free 11x11 elevation scan via fused Triton Ray-OBB kernel.
        self._anchor_pos.copy_(q[:, :3])
        self._anchor_quat.copy_(q[:, 3:7])
        compute_height_scan_torch(
            self._anchor_pos,
            self._anchor_quat,
            self.height_grid,
            self.env_box_pos,
            self.env_box_rot,
            self.env_box_half,
            self.env_box_active,
            floor_z=self.floor_z,
            ray_z_offset=DEFAULT_RAY_ORIGIN_Z_OFFSET,
            height_offset=DEFAULT_HEIGHT_SCAN_OFFSET_Z,
            clip_range=DEFAULT_HEIGHT_SCAN_CLIP,
            out=self.height_scan,
            use_triton=(self.device.type == "cuda"),
        )
        if not write_to_actor_obs:
            return
        expected_obs_dim = self.base_actor_dim + TERRAIN_HEIGHT_SCAN_DIM
        if int(obs.shape[1]) != expected_obs_dim:
            raise ValueError(f"Expected actor obs width {expected_obs_dim}, got {int(obs.shape[1])}")
        noise_max = self.height_noise_max if training > 0 else 0.0
        done_u8 = self._dummy_done_u8 if (done is None or initial != 2) else done.view(torch.uint8)
        masked = 1 if (done is not None and initial == 2) else 0
        wp.launch(
            write_actor_height_scan_kernel,
            (self.n, TERRAIN_HEIGHT_SCAN_DIM),
            inputs=[
                wp.from_torch(self.height_scan),
                wp.from_torch(obs),
                wp.from_torch(done_u8),
                wp.from_torch(obs_rng),
                int(seed),
                float(noise_max),
                masked,
                float(DEFAULT_HEIGHT_SCAN_CLIP),
                self._blind_id,
            ],
        )

    def reset_slip_streak(self, done: torch.Tensor | None = None) -> None:
        if done is None:
            self.slip_streak.zero_()
        else:
            self.slip_streak.masked_fill_(done, 0)

    def _validate_wp_ref(self, ref: torch.Tensor | wp.array, caller: str) -> wp.array:
        expected_wp = wp.device_from_torch(self.engine.device)
        if isinstance(ref, wp.array):
            if ref.device != expected_wp:
                raise ValueError(
                    f"{caller} ref Warp array device {ref.device} does not match engine device {expected_wp}"
                )
            wp_ref = ref
        elif isinstance(ref, torch.Tensor):
            if ref.device != self.engine.device:
                raise ValueError(
                    f"{caller} ref device {ref.device} does not match engine device {self.engine.device}"
                )
            wp_ref = wp.from_torch(ref)
        else:
            raise TypeError(f"{caller} ref must be a torch.Tensor or wp.array, got {type(ref).__name__}")
        if self.engine.device.type == "cuda" and wp.get_device() != expected_wp:
            raise ValueError(
                f"{caller} Warp active device {wp.get_device()} does not match engine device {expected_wp}"
            )
        return wp_ref

    def apply_terrain_termination(
        self,
        ref: torch.Tensor | wp.array,
        ends: torch.Tensor,
        clip: torch.Tensor,
        old_frame: torch.Tensor,
        frame: torch.Tensor,
        ids: torch.Tensor,
        q: torch.Tensor,
        pos: torch.Tensor,
        cv: torch.Tensor,
        com: torch.Tensor,
        contacts_peak: torch.Tensor,
        flags: torch.Tensor,
        *,
        slip_force_n: float = 20.0,
        slip_vel_mps: float = 0.4,
        slip_streak_steps: int = 3,
        terrain_dz_limit: float = 0.35,
        min_pelvis_height: float = 0.30,
    ) -> None:
        if hasattr(self.engine, "contacts") and (self.engine.contacts.foot_l, self.engine.contacts.foot_r) != (4, 8):
            raise ValueError(
                f"apply_terrain_termination requires contact foot cols (4, 8), "
                f"got {(self.engine.contacts.foot_l, self.engine.contacts.foot_r)}"
            )
        wp_ref = self._validate_wp_ref(ref, "apply_terrain_termination")
        wp.launch(
            apply_terrain_termination_kernel,
            self.n,
            inputs=[
                wp_ref,
                wp.from_torch(ends),
                wp.from_torch(clip),
                wp.from_torch(old_frame),
                wp.from_torch(frame),
                wp.from_torch(ids),
                wp.from_torch(q),
                wp.from_torch(pos),
                wp.from_torch(cv),
                wp.from_torch(com),
                wp.from_torch(contacts_peak),
                *self._wp_gz_box[:4],
                wp.from_torch(flags),
                self._wp_slip_streak,
                self.num_slots,
                self.floor_z,
                float(DEFAULT_RAY_ORIGIN_Z_OFFSET),
                float(slip_force_n),
                float(slip_vel_mps),
                int(slip_streak_steps),
                float(terrain_dz_limit),
                float(min_pelvis_height),
            ],
        )

    def update_ground_z_5pt(
        self,
        ref: torch.Tensor | wp.array,
        old_frame: torch.Tensor,
        ids: torch.Tensor,
        pos: torch.Tensor,
    ) -> None:
        wp_ref = self._validate_wp_ref(ref, "update_ground_z_5pt")
        wp.launch(
            terrain_ground_z_5pt_kernel,
            (self.n, 5),
            inputs=[
                wp_ref,
                wp.from_torch(old_frame),
                wp.from_torch(ids),
                wp.from_torch(pos),
                *self._wp_gz_box,
                self.num_slots,
                self.floor_z,
                float(DEFAULT_RAY_ORIGIN_Z_OFFSET),
            ],
        )

    def write_critic_terrain(
        self,
        q: torch.Tensor,
        obs: torch.Tensor,
        critic: torch.Tensor,
        terminal_obs: torch.Tensor,
        terminal_critic: torch.Tensor,
        done: torch.Tensor,
        mode: int,
        copy_actor_height: bool = True,
    ) -> None:
        tail = TERRAIN_HEIGHT_SCAN_DIM + self.num_slots * TERRAIN_BOX_FEAT_DIM
        if int(critic.shape[1]) <= tail or int(terminal_critic.shape[1]) != int(critic.shape[1]):
            raise ValueError(
                f"Invalid critic terrain shape: {tuple(critic.shape)} vs {tuple(terminal_critic.shape)}"
            )
        if hasattr(self.engine, "contacts"):
            expected_critic_dim = terrain_critic_obs_dim(
                self.spec, self.engine.contacts.num_support, num_slots=self.num_slots
            )
            if int(critic.shape[1]) != expected_critic_dim:
                raise ValueError(f"Expected critic width {expected_critic_dim}, got {int(critic.shape[1])}")
        if copy_actor_height:
            expected_obs_dim = self.base_actor_dim + TERRAIN_HEIGHT_SCAN_DIM
            if int(obs.shape[1]) != expected_obs_dim or int(terminal_obs.shape[1]) != expected_obs_dim:
                raise ValueError(
                    f"Expected actor obs width {expected_obs_dim}, got {int(obs.shape[1])}/{int(terminal_obs.shape[1])}"
                )
        wp.launch(
            write_critic_terrain_2d,
            (self.n, 32),
            inputs=[
                wp.from_torch(q),
                *self._wp_critic_box,
                wp.from_torch(obs),
                wp.from_torch(critic),
                wp.from_torch(terminal_obs),
                wp.from_torch(terminal_critic),
                wp.from_torch(done.view(torch.uint8)),
                self.num_slots,
                int(mode),
                int(bool(copy_actor_height)),
            ],
        )
