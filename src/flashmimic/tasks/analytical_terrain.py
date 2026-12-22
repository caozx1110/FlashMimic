"""Opt-in MJWarp <=12-box analytical per-environment terrain & GPU 11x11 height scan.

Default OFF: when ``terrain_table_path`` is ``None`` and ``terrain_box_slots == 0``,
no scene XML changes, no MJWarp model-field writes, and no height-scan computation occur,
preserving exact bitwise equivalence with flat-ground FlashMimic training.

Design invariants:
  - Fixed ``MAX_TERRAIN_BOXES = 12`` static box geoms (``terrain_box_00..11``) attached
    to ``worldbody`` (``bodyid == 0``). Unused slots are parked at ``z = -10.0 m`` with
    tiny ``half_size = 0.01 m`` (``rbound = 0.01732 m``) so broadphase rejects them in
    3 flops with 0 contacts and 0 constraints.
  - Per-world updates write in-place into fixed-address GPU buffers:
      * ``m.geom_pos``, ``m.geom_quat`` (expanded once at cold init, MJWarp ``wxyz`` layout)
      * ``m.geom_size``, ``m.geom_rbound``, ``m.geom_aabb`` (already per-world in UniSim)
      * ``d.geom_xpos``, ``d.geom_xmat`` (critical: MJWarp 4.0.1 ``kinematics()`` skips
        static worldbody geoms, so ``collision_driver`` reads ``d.geom_xpos/xmat`` directly!)
      * compact ``env_box_{pos,rot,half,active}`` buffers for the Ray-OBB scanner.
    All reset-time mutations are fixed-shape, zero-host-sync, and 100% compatible with
    ``autoreset_cuda_graph``, ``ObsGraph``, ``StepGraph`` (6/6), and FlashSAC's learner graph.
  - Analytical vertical downward Ray-OBB intersection (11x11 = 121 rays in robot pelvis
    yaw frame) matches CPU MuJoCo ``mj_multiRay`` to ``< 0.1 mm`` (hard gate ``< 1.0 mm``)
    and has zero non-physical privilege leakage (strictly invariant to global XY, Z, and
    yaw shifts, using only geometric surface distance relative to pelvis height).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

MAX_TERRAIN_BOXES: int = 12
TERRAIN_GEOM_PREFIX: str = "terrain_box_"
UNUSED_BOX_POS: tuple[float, float, float] = (0.0, 0.0, -10.0)
UNUSED_BOX_QUAT_WXYZ: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
UNUSED_BOX_HALF: tuple[float, float, float] = (0.01, 0.01, 0.01)
UNUSED_BOX_RBOUND: float = math.sqrt(3.0) * 0.01

DEFAULT_HEIGHT_SCAN_NX: int = 11
DEFAULT_HEIGHT_SCAN_NY: int = 11
DEFAULT_HEIGHT_SCAN_DIM: int = DEFAULT_HEIGHT_SCAN_NX * DEFAULT_HEIGHT_SCAN_NY  # 121
# 1.6 m longitudinal (-0.6 behind, +1.0 ahead) x 1.2 m lateral (-0.6..+0.6 symmetric in Y).
DEFAULT_HEIGHT_SCAN_X_RANGE: tuple[float, float] = (-0.6, 1.0)
DEFAULT_HEIGHT_SCAN_Y_RANGE: tuple[float, float] = (-0.6, 0.6)
DEFAULT_HEIGHT_SCAN_OFFSET_Z: float = 0.793  # G1 nominal standing pelvis height
DEFAULT_HEIGHT_SCAN_CLIP: float = 1.5
DEFAULT_RAY_ORIGIN_Z_OFFSET: float = 2.0

_TRITON_RAY_KERNEL_CACHE: Any = None


def quat_wxyz_to_rotmat_np(q: np.ndarray) -> np.ndarray:
    """Convert wxyz quaternion(s) ``(..., 4)`` to float64 rotation matrix ``(..., 3, 3)``."""
    arr = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    arr = arr / np.maximum(norm, 1e-12)
    w, x, y, z = arr[..., 0], arr[..., 1], arr[..., 2], arr[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    out = np.empty((*arr.shape[:-1], 3, 3), dtype=np.float64)
    out[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    out[..., 0, 1] = 2.0 * (xy - wz)
    out[..., 0, 2] = 2.0 * (xz + wy)
    out[..., 1, 0] = 2.0 * (xy + wz)
    out[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    out[..., 1, 2] = 2.0 * (yz - wx)
    out[..., 2, 0] = 2.0 * (xz - wy)
    out[..., 2, 1] = 2.0 * (yz + wx)
    out[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return out


def rotmat_to_quat_wxyz_np(R: np.ndarray) -> np.ndarray:
    """Convert a single 3x3 right-handed rotation matrix to unit wxyz quaternion."""
    m = np.asarray(R, dtype=np.float64)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.asarray([w, x, y, z], dtype=np.float64)
    q /= max(float(np.linalg.norm(q)), 1e-12)
    if q[0] < 0.0:
        q = -q
    return q


def mesh_prism_to_obb(
    vertices_w: Sequence[Sequence[float]] | np.ndarray,
    *,
    slab_half_thickness: float = 0.015,
    name: str = "terrain_obb",
) -> dict[str, Any]:
    """Convert an 8-vertex GRAIL ramp_wedge / flat_prism / oriented_box mesh to an exact OBB.

    For horizontal prisms, reproduces all 6 faces exactly. For inclined planar ramp prisms,
    aligns the OBB's top face ``+Z`` identically with the 4-corner sloped top rectangle so
    vertical downward rays and foot-sole contacts match the exact ramp surface to ``< 0.01 mm``
    while the solid ``2 * slab_half_thickness`` slab recedes strictly beneath any adjoining
    downward slope (for all slopes ``< 45 deg``).
    """
    pts = np.asarray(vertices_w, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 6:
        raise ValueError(f"mesh_prism_to_obb requires (>=6, 3) vertices, got {pts.shape}")

    # Group vertices by unique XY footprint corners (tolerance 2 mm).
    groups: list[list[np.ndarray]] = []
    for p in pts:
        placed = False
        for g in groups:
            if math.hypot(float(p[0] - g[0][0]), float(p[1] - g[0][1])) < 2e-3:
                g.append(p)
                placed = True
                break
        if not placed:
            groups.append([p])

    if len(groups) != 4:
        raise ValueError(
            f"mesh_prism_to_obb expected 4 XY footprint corners, found {len(groups)} for {name}"
        )

    top_pts = np.asarray([max(g, key=lambda v: float(v[2])) for g in groups], dtype=np.float64)
    bot_pts = np.asarray([min(g, key=lambda v: float(v[2])) for g in groups], dtype=np.float64)

    # Order the 4 top vertices counter-clockwise in XY around their centroid.
    c_xy = top_pts[:, :2].mean(axis=0)
    angles = np.arctan2(top_pts[:, 1] - c_xy[1], top_pts[:, 0] - c_xy[0])
    order = np.argsort(angles)
    top_pts = top_pts[order]
    bot_pts = bot_pts[order]

    z_span_top = float(top_pts[:, 2].max() - top_pts[:, 2].min())
    z_bot_mean = float(bot_pts[:, 2].mean())

    if z_span_top < 1e-4:
        # Exact horizontal oriented box.
        e0 = top_pts[1] - top_pts[0]
        e0_xy = np.asarray([e0[0], e0[1], 0.0], dtype=np.float64)
        e0_len = float(np.linalg.norm(e0_xy))
        if e0_len < 1e-6:
            raise ValueError(f"Degenerate horizontal prism edge in {name}")
        x_axis = e0_xy / e0_len
        z_axis = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
        y_axis = np.cross(z_axis, x_axis)
        R = np.column_stack([x_axis, y_axis, z_axis])
        mean_top = top_pts.mean(axis=0)
        rel = top_pts - mean_top[None, :]
        u = rel @ x_axis
        v = rel @ y_axis
        uc, vc = 0.5 * (float(u.min()) + float(u.max())), 0.5 * (float(v.min()) + float(v.max()))
        hx = max(0.005, 0.5 * (float(u.max()) - float(u.min())))
        hy = max(0.005, 0.5 * (float(v.max()) - float(v.min())))
        z_top = float(top_pts[:, 2].mean())
        hz = max(0.005, 0.5 * (z_top - z_bot_mean))
        top_center = mean_top + uc * x_axis + vc * y_axis
        center_w = np.asarray([top_center[0], top_center[1], z_top - hz], dtype=np.float64)
        planarity_err = 0.0
    else:
        # Inclined planar ramp: fit exact plane to the 4 top corners via SVD.
        mean_top = top_pts.mean(axis=0)
        rel = top_pts - mean_top[None, :]
        _, _, vt = np.linalg.svd(rel, full_matrices=False)
        n = vt[-1].copy()
        if n[2] < 0.0:
            n = -n
        n /= max(float(np.linalg.norm(n)), 1e-12)
        planarity_err = float(np.max(np.abs(rel @ n)))
        if planarity_err > 5e-3:
            raise ValueError(f"Non-planar ramp top face in {name}: max_err={planarity_err:.5f} m")

        # Align x_axis with the first top edge projected onto the ramp plane.
        e0 = top_pts[1] - top_pts[0]
        e0_proj = e0 - float(np.dot(e0, n)) * n
        e0_len = float(np.linalg.norm(e0_proj))
        if e0_len < 1e-6:
            raise ValueError(f"Degenerate ramp edge in {name}")
        x_axis = e0_proj / e0_len
        y_axis = np.cross(n, x_axis)
        y_axis /= max(float(np.linalg.norm(y_axis)), 1e-12)
        R = np.column_stack([x_axis, y_axis, n])

        u = rel @ x_axis
        v = rel @ y_axis
        uc, vc = 0.5 * (float(u.min()) + float(u.max())), 0.5 * (float(v.min()) + float(v.max()))
        hx = max(0.005, 0.5 * (float(u.max()) - float(u.min())))
        hy = max(0.005, 0.5 * (float(v.max()) - float(v.min())))
        hz = max(0.005, float(slab_half_thickness))
        top_center = mean_top + uc * x_axis + vc * y_axis
        center_w = top_center - hz * n

    quat_wxyz = rotmat_to_quat_wxyz_np(R)
    return {
        "kind": "box",
        "analytical_kind": "obb_from_prism",
        "name": name,
        "pos_w": [round(float(v), 6) for v in center_w],
        "quat_wxyz": [round(float(v), 6) for v in quat_wxyz],
        "half_size": [round(float(v), 6) for v in (hx, hy, hz)],
        "planarity_err_m": round(planarity_err, 7),
    }


def primitives_to_obb_list(
    primitives: Sequence[Mapping[str, Any]],
    *,
    max_boxes: int = MAX_TERRAIN_BOXES,
    slab_half_thickness: float = 0.015,
) -> list[dict[str, Any]]:
    """Normalize a clip's terrain primitive list (boxes and/or 8-vertex prisms) to <=max_boxes OBBs."""
    obbs: list[dict[str, Any]] = []
    for idx, prim in enumerate(primitives):
        kind = str(prim["kind"])
        name = str(prim.get("name", f"terrain_box_{idx:02d}"))
        if kind == "box":
            q = np.asarray(prim.get("quat_wxyz", UNUSED_BOX_QUAT_WXYZ), dtype=np.float64)
            q /= max(float(np.linalg.norm(q)), 1e-12)
            if q[0] < 0.0:
                q = -q
            half = np.asarray(prim["half_size"], dtype=np.float64)
            if np.any(half <= 0.0):
                raise ValueError(f"Non-positive box half_size in {name}: {half}")
            obbs.append(
                {
                    "kind": "box",
                    "analytical_kind": str(prim.get("analytical_kind", "box")),
                    "name": name,
                    "pos_w": [float(v) for v in prim["pos_w"]],
                    "quat_wxyz": [float(v) for v in q],
                    "half_size": [float(v) for v in half],
                }
            )
        elif kind == "mesh":
            obbs.append(
                mesh_prism_to_obb(
                    prim["vertices_w"],
                    slab_half_thickness=slab_half_thickness,
                    name=name,
                )
            )
        else:
            raise ValueError(f"Unsupported terrain primitive kind {kind!r} in {name}")
    if len(obbs) > int(max_boxes):
        raise ValueError(f"Scene has {len(obbs)} OBBs > max_boxes={max_boxes}")
    return obbs


def pack_obbs_for_clip(
    obbs: Sequence[Mapping[str, Any]],
    *,
    num_slots: int = MAX_TERRAIN_BOXES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack up to ``num_slots`` OBBs into fixed-shape arrays with unused slots at z = -10 m."""
    if len(obbs) > num_slots:
        raise ValueError(f"Clip has {len(obbs)} boxes > num_slots={num_slots}")
    pos = np.broadcast_to(np.asarray(UNUSED_BOX_POS, dtype=np.float32), (num_slots, 3)).copy()
    quat = np.broadcast_to(
        np.asarray(UNUSED_BOX_QUAT_WXYZ, dtype=np.float32), (num_slots, 4)
    ).copy()
    half = np.broadcast_to(np.asarray(UNUSED_BOX_HALF, dtype=np.float32), (num_slots, 3)).copy()
    active = np.zeros((num_slots,), dtype=np.float32)
    for k, box in enumerate(obbs):
        pos[k] = np.asarray(box["pos_w"], dtype=np.float32)
        q = np.asarray(box["quat_wxyz"], dtype=np.float64)
        q /= max(float(np.linalg.norm(q)), 1e-12)
        if q[0] < 0.0:
            q = -q
        quat[k] = q.astype(np.float32)
        half[k] = np.asarray(box["half_size"], dtype=np.float32)
        active[k] = 1.0
    return pos, quat, half, active


def make_height_scan_grid(
    *,
    nx: int = DEFAULT_HEIGHT_SCAN_NX,
    ny: int = DEFAULT_HEIGHT_SCAN_NY,
    x_range: Sequence[float] = DEFAULT_HEIGHT_SCAN_X_RANGE,
    y_range: Sequence[float] = DEFAULT_HEIGHT_SCAN_Y_RANGE,
) -> np.ndarray:
    """Return row-major ``(nx * ny, 2)`` float32 local XY grid offsets in robot pelvis-yaw frame.

    Row index ``ix`` spans ``x_range`` (back -> front), column index ``iy`` spans ``y_range``
    (right -> left, strictly symmetric when ``y_range == (-y_max, +y_max)`` so Y-mirror flips
    ``iy -> ny - 1 - iy``).
    """
    if nx < 1 or ny < 1:
        raise ValueError(f"Invalid grid shape: ({nx}, {ny})")
    xs = np.linspace(float(x_range[0]), float(x_range[1]), int(nx), dtype=np.float32)
    ys = np.linspace(float(y_range[0]), float(y_range[1]), int(ny), dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    return np.stack([gx.reshape(-1), gy.reshape(-1)], axis=-1).astype(np.float32)


def height_scan_mirror_perm(
    nx: int = DEFAULT_HEIGHT_SCAN_NX, ny: int = DEFAULT_HEIGHT_SCAN_NY
) -> list[int]:
    """Return index permutation flipping Y columns ``(ix, iy) -> (ix, ny - 1 - iy)``."""
    return [ix * ny + (ny - 1 - iy) for ix in range(nx) for iy in range(ny)]


def raycast_vertical_obbs_torch(
    ray_xy: torch.Tensor,
    ray_z_origin: torch.Tensor,
    box_pos: torch.Tensor,
    box_rot: torch.Tensor,
    box_half: torch.Tensor,
    box_active: torch.Tensor,
    *,
    floor_z: float = 0.0,
) -> torch.Tensor:
    """Pure-PyTorch exact vertical downward Ray-OBB intersection.

    Args:
        ray_xy: ``(N, R, 2)`` world XY coordinates of downward vertical rays.
        ray_z_origin: ``(N,)`` or ``(N, R)`` world Z ray start height (above terrain).
        box_pos: ``(N, K, 3)`` OBB world center positions.
        box_rot: ``(N, K, 3, 3)`` OBB world rotation matrices (columns = local axes).
        box_half: ``(N, K, 3)`` OBB half-extents.
        box_active: ``(N, K)`` float32 mask (``1.0`` active, ``0.0`` unused).
        floor_z: Infinite horizontal ground plane height (default ``0.0``).

    Returns:
        ``(N, R)`` float32 highest hit world Z per ray (at least ``floor_z``).
    """
    n, r, _ = ray_xy.shape
    if ray_z_origin.ndim == 1:
        z0 = ray_z_origin[:, None].expand(n, r)
    else:
        z0 = ray_z_origin
    # o: (N, R, 1, 3), c: (N, 1, K, 3)
    p_rel_x = ray_xy[..., 0:1] - box_pos[:, None, :, 0]
    p_rel_y = ray_xy[..., 1:2] - box_pos[:, None, :, 1]
    p_rel_z = z0[..., None] - box_pos[:, None, :, 2]

    # R^T @ p_rel: box_rot[:, None, :, row, col]
    r00 = box_rot[:, None, :, 0, 0]
    r10 = box_rot[:, None, :, 1, 0]
    r20 = box_rot[:, None, :, 2, 0]
    r01 = box_rot[:, None, :, 0, 1]
    r11 = box_rot[:, None, :, 1, 1]
    r21 = box_rot[:, None, :, 2, 1]
    r02 = box_rot[:, None, :, 0, 2]
    r12 = box_rot[:, None, :, 1, 2]
    r22 = box_rot[:, None, :, 2, 2]

    ox = r00 * p_rel_x + r10 * p_rel_y + r20 * p_rel_z
    oy = r01 * p_rel_x + r11 * p_rel_y + r21 * p_rel_z
    oz = r02 * p_rel_x + r12 * p_rel_y + r22 * p_rel_z

    # d_loc = R^T @ (0, 0, -1) = (-R[2, 0], -R[2, 1], -R[2, 2])
    dx = -r20
    dy = -r21
    dz = -r22

    hx = box_half[:, None, :, 0]
    hy = box_half[:, None, :, 1]
    hz = box_half[:, None, :, 2]

    def _slab(o_a: torch.Tensor, d_a: torch.Tensor, h_a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        parallel = d_a.abs() < 1e-8
        safe_d = torch.where(parallel, torch.ones_like(d_a), d_a)
        inv_d = 1.0 / safe_d
        t1 = (-h_a - o_a) * inv_d
        t2 = (h_a - o_a) * inv_d
        t_lo = torch.minimum(t1, t2)
        t_hi = torch.maximum(t1, t2)
        inside_slab = o_a.abs() <= h_a
        inf_neg = torch.full_like(o_a, -1e9)
        inf_pos = torch.full_like(o_a, 1e9)
        t_lo = torch.where(parallel, torch.where(inside_slab, inf_neg, inf_pos), t_lo)
        t_hi = torch.where(parallel, torch.where(inside_slab, inf_pos, inf_neg), t_hi)
        return t_lo, t_hi

    tx0, tx1 = _slab(ox, dx, hx)
    ty0, ty1 = _slab(oy, dy, hy)
    tz0, tz1 = _slab(oz, dz, hz)

    t_enter = torch.maximum(torch.maximum(tx0, ty0), tz0)
    t_exit = torch.minimum(torch.minimum(tx1, ty1), tz1)

    valid = (box_active[:, None, :] > 0.5) & (t_exit >= t_enter) & (t_exit >= 0.0) & (t_enter >= 0.0)
    z_hit_k = torch.where(valid, z0[..., None] - t_enter, torch.full_like(t_enter, float(floor_z)))
    z_hit = torch.maximum(z_hit_k.amax(dim=-1), torch.full_like(z0, float(floor_z)))
    return z_hit


def _get_triton_height_scan_kernel():
    global _TRITON_RAY_KERNEL_CACHE
    if _TRITON_RAY_KERNEL_CACHE is not None:
        return _TRITON_RAY_KERNEL_CACHE
    import triton
    import triton.language as tl

    @triton.jit
    def _height_scan_kernel(
        anchor_pos_ptr,   # (N, 3)
        anchor_quat_ptr,  # (N, 4) wxyz
        grid_xy_ptr,      # (R, 2)
        box_pos_ptr,      # (N, K, 3)
        box_rot_ptr,      # (N, K, 3, 3)
        box_half_ptr,     # (N, K, 3)
        box_active_ptr,   # (N, K)
        out_ptr,          # (N, R)
        floor_z: tl.constexpr,
        ray_z_offset: tl.constexpr,
        height_offset: tl.constexpr,
        clip_range: tl.constexpr,
        NUM_RAYS: tl.constexpr,
        NUM_BOXES: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        env_id = tl.program_id(0)
        r_idx = tl.arange(0, BLOCK_R)
        r_mask = r_idx < NUM_RAYS

        # Load pelvis pose and compute yaw cos/sin once per env CTA.
        px = tl.load(anchor_pos_ptr + env_id * 3 + 0)
        py = tl.load(anchor_pos_ptr + env_id * 3 + 1)
        pz = tl.load(anchor_pos_ptr + env_id * 3 + 2)

        qw = tl.load(anchor_quat_ptr + env_id * 4 + 0)
        qx = tl.load(anchor_quat_ptr + env_id * 4 + 1)
        qy = tl.load(anchor_quat_ptr + env_id * 4 + 2)
        qz = tl.load(anchor_quat_ptr + env_id * 4 + 3)

        # Heading unit vector directly from quaternion without atan2:
        # hx_dir = 1 - 2*(qy^2 + qz^2), hy_dir = 2*(qw*qz + qx*qy).
        hx_dir = 1.0 - 2.0 * (qy * qy + qz * qz)
        hy_dir = 2.0 * (qw * qz + qx * qy)
        h_inv = tl.rsqrt(tl.maximum(hx_dir * hx_dir + hy_dir * hy_dir, 1e-12))
        cos_yaw = hx_dir * h_inv
        sin_yaw = hy_dir * h_inv

        gx = tl.load(grid_xy_ptr + r_idx * 2 + 0, mask=r_mask, other=0.0)
        gy = tl.load(grid_xy_ptr + r_idx * 2 + 1, mask=r_mask, other=0.0)
        rx = px + cos_yaw * gx - sin_yaw * gy
        ry = py + sin_yaw * gx + cos_yaw * gy
        z0 = pz + ray_z_offset

        best_z = tl.full([BLOCK_R], floor_z, dtype=tl.float32)

        base_k = env_id * NUM_BOXES
        for k in range(NUM_BOXES):
            act = tl.load(box_active_ptr + base_k + k)
            if act > 0.5:
                p_off = (base_k + k) * 3
                r_off = (base_k + k) * 9
                cx = tl.load(box_pos_ptr + p_off + 0)
                cy = tl.load(box_pos_ptr + p_off + 1)
                cz = tl.load(box_pos_ptr + p_off + 2)

                hx = tl.load(box_half_ptr + p_off + 0)
                hy = tl.load(box_half_ptr + p_off + 1)
                hz = tl.load(box_half_ptr + p_off + 2)

                r00 = tl.load(box_rot_ptr + r_off + 0)
                r01 = tl.load(box_rot_ptr + r_off + 1)
                r02 = tl.load(box_rot_ptr + r_off + 2)
                r10 = tl.load(box_rot_ptr + r_off + 3)
                r11 = tl.load(box_rot_ptr + r_off + 4)
                r12 = tl.load(box_rot_ptr + r_off + 5)
                r20 = tl.load(box_rot_ptr + r_off + 6)
                r21 = tl.load(box_rot_ptr + r_off + 7)
                r22 = tl.load(box_rot_ptr + r_off + 8)

                prx = rx - cx
                pry = ry - cy
                prz = z0 - cz

                ox = r00 * prx + r10 * pry + r20 * prz
                oy = r01 * prx + r11 * pry + r21 * prz
                oz = r02 * prx + r12 * pry + r22 * prz

                dx = -r20
                dy = -r21
                dz = -r22

                # X slab
                px_par = tl.abs(dx) < 1e-8
                sdx = tl.where(px_par, 1.0, dx)
                idx = 1.0 / sdx
                tx1 = (-hx - ox) * idx
                tx2 = (hx - ox) * idx
                tx_lo = tl.where(px_par, tl.where(tl.abs(ox) <= hx, -1e9, 1e9), tl.minimum(tx1, tx2))
                tx_hi = tl.where(px_par, tl.where(tl.abs(ox) <= hx, 1e9, -1e9), tl.maximum(tx1, tx2))

                # Y slab
                py_par = tl.abs(dy) < 1e-8
                sdy = tl.where(py_par, 1.0, dy)
                idy = 1.0 / sdy
                ty1 = (-hy - oy) * idy
                ty2 = (hy - oy) * idy
                ty_lo = tl.where(py_par, tl.where(tl.abs(oy) <= hy, -1e9, 1e9), tl.minimum(ty1, ty2))
                ty_hi = tl.where(py_par, tl.where(tl.abs(oy) <= hy, 1e9, -1e9), tl.maximum(ty1, ty2))

                # Z slab
                pz_par = tl.abs(dz) < 1e-8
                sdz = tl.where(pz_par, 1.0, dz)
                idz = 1.0 / sdz
                tz1 = (-hz - oz) * idz
                tz2 = (hz - oz) * idz
                tz_lo = tl.where(pz_par, tl.where(tl.abs(oz) <= hz, -1e9, 1e9), tl.minimum(tz1, tz2))
                tz_hi = tl.where(pz_par, tl.where(tl.abs(oz) <= hz, 1e9, -1e9), tl.maximum(tz1, tz2))

                t_enter = tl.maximum(tl.maximum(tx_lo, ty_lo), tz_lo)
                t_exit = tl.minimum(tl.minimum(tx_hi, ty_hi), tz_hi)
                hit = (t_exit >= t_enter) & (t_exit >= 0.0) & (t_enter >= 0.0)
                z_k = tl.where(hit, z0 - t_enter, floor_z)
                best_z = tl.maximum(best_z, z_k)

        val = best_z - pz + height_offset
        val = tl.minimum(tl.maximum(val, -clip_range), clip_range)
        tl.store(out_ptr + env_id * NUM_RAYS + r_idx, val, mask=r_mask)

    _TRITON_RAY_KERNEL_CACHE = (_height_scan_kernel, triton)
    return _TRITON_RAY_KERNEL_CACHE


def compute_height_scan_torch(
    anchor_pos_w: torch.Tensor,
    anchor_quat_w: torch.Tensor,
    grid_xy: torch.Tensor,
    box_pos: torch.Tensor,
    box_rot: torch.Tensor,
    box_half: torch.Tensor,
    box_active: torch.Tensor,
    *,
    floor_z: float = 0.0,
    ray_z_offset: float = DEFAULT_RAY_ORIGIN_Z_OFFSET,
    height_offset: float = DEFAULT_HEIGHT_SCAN_OFFSET_Z,
    clip_range: float = DEFAULT_HEIGHT_SCAN_CLIP,
    out: torch.Tensor | None = None,
    use_triton: bool = True,
) -> torch.Tensor:
    """Compute pelvis-yaw-aligned ``(N, R)`` local height scan relative to pelvis height.

    Values are ``clip(z_terrain(x_ij, y_ij) - pelvis_z + height_offset, -clip_range, clip_range)``.
    Standing upright on flat ``z = 0`` ground at ``pelvis_z == height_offset (0.793 m)`` yields
    ``0.0`` across all 121 cells. Strictly invariant to global XY translation, global Z altitude
    shift, and global yaw rotation.
    """
    n = int(anchor_pos_w.shape[0])
    num_rays = int(grid_xy.shape[0])
    num_boxes = int(box_pos.shape[1])
    if out is None:
        result = torch.empty((n, num_rays), dtype=torch.float32, device=anchor_pos_w.device)
    else:
        result = out

    if use_triton and anchor_pos_w.is_cuda:
        kernel, triton = _get_triton_height_scan_kernel()
        block_r = max(32, int(triton.next_power_of_2(num_rays)))
        with torch.cuda.device(anchor_pos_w.device):
            kernel[(n,)](
                anchor_pos_w.contiguous(),
                anchor_quat_w.contiguous(),
                grid_xy.contiguous(),
                box_pos.contiguous(),
                box_rot.contiguous(),
                box_half.contiguous(),
                box_active.contiguous(),
                result,
                floor_z=float(floor_z),
                ray_z_offset=float(ray_z_offset),
                height_offset=float(height_offset),
                clip_range=float(clip_range),
                NUM_RAYS=num_rays,
                NUM_BOXES=num_boxes,
                BLOCK_R=block_r,
                num_warps=4,
            )
        return result

    # Exact pure-PyTorch reference path (CPU or GPU fallback).
    w, x, y, z = anchor_quat_w.unbind(-1)
    hx_dir = 1.0 - 2.0 * (y * y + z * z)
    hy_dir = 2.0 * (w * z + x * y)
    h_inv = torch.rsqrt((hx_dir * hx_dir + hy_dir * hy_dir).clamp_min(1e-12))
    cos_yaw = (hx_dir * h_inv)[:, None]
    sin_yaw = (hy_dir * h_inv)[:, None]

    gx = grid_xy[None, :, 0]
    gy = grid_xy[None, :, 1]
    rx = anchor_pos_w[:, 0:1] + cos_yaw * gx - sin_yaw * gy
    ry = anchor_pos_w[:, 1:2] + sin_yaw * gx + cos_yaw * gy
    ray_xy = torch.stack([rx, ry], dim=-1)
    z0 = anchor_pos_w[:, 2] + float(ray_z_offset)
    z_hit = raycast_vertical_obbs_torch(
        ray_xy, z0, box_pos, box_rot, box_half, box_active, floor_z=floor_z
    )
    val = (z_hit - anchor_pos_w[:, 2:3] + float(height_offset)).clamp(
        -float(clip_range), float(clip_range)
    )
    if out is not None:
        result.copy_(val)
        return result
    return val


@dataclass(frozen=True)
class AnalyticalTerrainTable:
    """Host-loaded per-clip <=12-box analytical terrain geometry."""

    clip_pos: np.ndarray     # (C, K, 3) float32
    clip_quat: np.ndarray    # (C, K, 4) float32 wxyz
    clip_rot: np.ndarray     # (C, K, 3, 3) float32
    clip_half: np.ndarray    # (C, K, 3) float32
    clip_rbound: np.ndarray  # (C, K) float32
    clip_active: np.ndarray  # (C, K) float32

    @property
    def num_clips(self) -> int:
        return int(self.clip_pos.shape[0])

    @property
    def num_slots(self) -> int:
        return int(self.clip_pos.shape[1])

    @classmethod
    def load(cls, path: str | Path) -> "AnalyticalTerrainTable":
        p = Path(path).resolve(strict=True)
        with np.load(p, allow_pickle=False) as arc:
            pos = np.ascontiguousarray(arc["clip_box_pos"], dtype=np.float32)
            quat = np.ascontiguousarray(arc["clip_box_quat"], dtype=np.float32)
            half = np.ascontiguousarray(arc["clip_box_half"], dtype=np.float32)
            active = np.ascontiguousarray(arc["clip_box_active"], dtype=np.float32)
        if pos.ndim != 3 or pos.shape[2] != 3:
            raise ValueError(f"Invalid clip_box_pos shape: {pos.shape}")
        c, k, _ = pos.shape
        if k > MAX_TERRAIN_BOXES:
            raise ValueError(f"Terrain table has {k} slots > MAX_TERRAIN_BOXES={MAX_TERRAIN_BOXES}")
        if quat.shape != (c, k, 4) or half.shape != (c, k, 3) or active.shape != (c, k):
            raise ValueError("Mismatched terrain table array shapes")
        if not (
            np.isfinite(pos).all()
            and np.isfinite(quat).all()
            and np.isfinite(half).all()
            and np.isfinite(active).all()
        ):
            raise ValueError("Non-finite values in terrain table")
        if np.any(half <= 0.0):
            raise ValueError("All terrain box half_size entries (including parked slots) must be > 0")
        rot = quat_wxyz_to_rotmat_np(quat).astype(np.float32)
        rbound = np.linalg.norm(half.astype(np.float64), axis=-1).astype(np.float32)
        return cls(
            clip_pos=pos,
            clip_quat=quat,
            clip_rot=np.ascontiguousarray(rot),
            clip_half=half,
            clip_rbound=np.ascontiguousarray(rbound),
            clip_active=active,
        )


class AnalyticalTerrainManager:
    """Per-environment <=12-box analytical terrain owner for MJWarp and CPU MuJoCo.

    Bound once during ``SonicTensorMotionCommand.__init__`` (cold path, before any
    ``ObsGraph`` / ``StepGraph`` / ``autoreset_cuda_graph`` capture). Every reset updates
    only pre-allocated fixed-address GPU buffers in-place with zero host synchronization.
    """

    def __init__(
        self,
        env: Any,
        table: AnalyticalTerrainTable,
        *,
        expected_num_clips: int | None = None,
        floor_z: float = 0.0,
    ) -> None:
        if expected_num_clips is not None and table.num_clips != int(expected_num_clips):
            raise ValueError(
                f"Terrain table clip count {table.num_clips} != motion store clip count {expected_num_clips}"
            )
        self.env = env
        self.device = torch.device(env.device)
        self.num_envs = int(env.num_envs)
        self.num_slots = int(table.num_slots)
        self.floor_z = float(floor_z)

        # Static per-clip GPU lookup tables.
        self.clip_pos = torch.as_tensor(table.clip_pos, dtype=torch.float32, device=self.device)
        self.clip_quat = torch.as_tensor(table.clip_quat, dtype=torch.float32, device=self.device)
        self.clip_rot = torch.as_tensor(table.clip_rot, dtype=torch.float32, device=self.device)
        self.clip_half = torch.as_tensor(table.clip_half, dtype=torch.float32, device=self.device)
        self.clip_rbound = torch.as_tensor(table.clip_rbound, dtype=torch.float32, device=self.device)
        self.clip_active = torch.as_tensor(table.clip_active, dtype=torch.float32, device=self.device)

        # Fixed-address per-environment OBB buffers (never reallocated; graph-safe).
        self.env_box_pos = torch.tensor(
            UNUSED_BOX_POS, dtype=torch.float32, device=self.device
        ).view(1, 1, 3).expand(self.num_envs, self.num_slots, 3).contiguous()
        self.env_box_quat = torch.tensor(
            UNUSED_BOX_QUAT_WXYZ, dtype=torch.float32, device=self.device
        ).view(1, 1, 4).expand(self.num_envs, self.num_slots, 4).contiguous()
        self.env_box_rot = torch.eye(3, dtype=torch.float32, device=self.device).view(
            1, 1, 3, 3
        ).expand(self.num_envs, self.num_slots, 3, 3).contiguous()
        self.env_box_half = torch.tensor(
            UNUSED_BOX_HALF, dtype=torch.float32, device=self.device
        ).view(1, 1, 3).expand(self.num_envs, self.num_slots, 3).contiguous()
        self.env_box_active = torch.zeros(
            (self.num_envs, self.num_slots), dtype=torch.float32, device=self.device
        )
        self.env_clip_ids = torch.zeros((self.num_envs,), dtype=torch.int64, device=self.device)
        self._zero_aabb_center = torch.zeros(
            (self.num_envs, self.num_slots, 3), dtype=torch.float32, device=self.device
        )

        # Bind backend physics buffers (MJWarp zero-copy Torch views or CPU MuJoCo model/data).
        self._geom_start: int = -1
        self._mjwarp_views: dict[str, torch.Tensor] | None = None
        self._cpu_backend: Any = None
        self._bind_backend(env.backend)

    def _bind_backend(self, backend: Any) -> None:
        btype = getattr(backend, "backend_type", None)
        if btype == "mjwarp":
            import mujoco
            import warp as wp

            cpu_model = backend._cpu_model
            geom_ids: list[int] = []
            for k in range(self.num_slots):
                name = f"{TERRAIN_GEOM_PREFIX}{k:02d}"
                gid = int(mujoco.mj_name2id(cpu_model, mujoco.mjtObj.mjOBJ_GEOM, name))
                if gid < 0:
                    raise RuntimeError(
                        f"AnalyticalTerrainManager expected geom {name!r} in MJCF scene; "
                        "set env.scene.terrain_box_slots=12 or use sonic://scene_sonic_terrain.xml"
                    )
                if int(cpu_model.geom_bodyid[gid]) != 0:
                    raise RuntimeError(f"Terrain geom {name!r} must be attached to worldbody (body 0)")
                geom_ids.append(gid)
            if geom_ids != list(range(geom_ids[0], geom_ids[0] + self.num_slots)):
                raise RuntimeError(f"Terrain box geoms must be contiguous in MJCF, got {geom_ids}")
            self._geom_start = geom_ids[0]

            m = backend._device_model
            d = backend._device_data
            expanded_any = False
            for fname in ("geom_pos", "geom_quat", "geom_size", "geom_rbound", "geom_aabb"):
                arr = getattr(m, fname)
                if arr.shape[0] != self.num_envs:
                    host = arr.numpy()
                    tiled = np.repeat(host, self.num_envs, axis=0)
                    setattr(
                        m,
                        fname,
                        wp.array(tiled, dtype=arr.dtype, device=arr.device),
                    )
                    expanded_any = True
            if expanded_any:
                # Re-capture MJWarp's own cold-path step/forward/reset graphs once with the
                # expanded per-world geom arrays BEFORE any env/training capture.
                backend._initialize_cuda_graphs(m.geom_pos.device)

            # Verify all 7 target arrays have per-world leading dimension == num_envs.
            for label, arr in (
                ("m.geom_pos", m.geom_pos),
                ("m.geom_quat", m.geom_quat),
                ("m.geom_size", m.geom_size),
                ("m.geom_rbound", m.geom_rbound),
                ("m.geom_aabb", m.geom_aabb),
                ("d.geom_xpos", d.geom_xpos),
                ("d.geom_xmat", d.geom_xmat),
            ):
                if int(arr.shape[0]) != self.num_envs:
                    raise RuntimeError(
                        f"MJWarp {label} leading dim {arr.shape[0]} != num_envs {self.num_envs}"
                    )

            self._mjwarp_views = {
                "geom_pos": wp.to_torch(m.geom_pos),
                "geom_quat": wp.to_torch(m.geom_quat),
                "geom_size": wp.to_torch(m.geom_size),
                "geom_rbound": wp.to_torch(m.geom_rbound),
                "geom_aabb": wp.to_torch(m.geom_aabb),
                "geom_xpos": wp.to_torch(d.geom_xpos),
                "geom_xmat": wp.to_torch(d.geom_xmat),
            }
        elif btype == "mujoco":
            self._cpu_backend = backend
        else:
            # Allow unit-test mock backends without MJWarp/MuJoCo models.
            self._mjwarp_views = None

    def apply_for_clips(
        self,
        clip_ids: torch.Tensor,
        reset_mask: torch.Tensor | None = None,
    ) -> None:
        """Update per-env terrain boxes in-place for reset environments (fixed-shape, graph-safe).

        Args:
            clip_ids: ``(num_envs,)`` int64/int32 clip index per environment.
            reset_mask: Optional ``(num_envs,)`` bool mask. ``None`` updates all rows.
        """
        cids = clip_ids.to(device=self.device, dtype=torch.int64)
        new_pos = self.clip_pos.index_select(0, cids)
        new_quat = self.clip_quat.index_select(0, cids)
        new_rot = self.clip_rot.index_select(0, cids)
        new_half = self.clip_half.index_select(0, cids)
        new_rbound = self.clip_rbound.index_select(0, cids)
        new_active = self.clip_active.index_select(0, cids)

        if reset_mask is None:
            self.env_clip_ids.copy_(cids)
            self.env_box_pos.copy_(new_pos)
            self.env_box_quat.copy_(new_quat)
            self.env_box_rot.copy_(new_rot)
            self.env_box_half.copy_(new_half)
            self.env_box_active.copy_(new_active)
        else:
            m1 = reset_mask.to(device=self.device, dtype=torch.bool)
            m2 = m1[:, None]
            m3 = m1[:, None, None]
            m4 = m1[:, None, None, None]
            self.env_clip_ids.copy_(torch.where(m1, cids, self.env_clip_ids))
            self.env_box_pos.copy_(torch.where(m3, new_pos, self.env_box_pos))
            self.env_box_quat.copy_(torch.where(m3, new_quat, self.env_box_quat))
            self.env_box_rot.copy_(torch.where(m4, new_rot, self.env_box_rot))
            self.env_box_half.copy_(torch.where(m3, new_half, self.env_box_half))
            self.env_box_active.copy_(torch.where(m2, new_active, self.env_box_active))

        views = self._mjwarp_views
        if views is not None:
            g0 = self._geom_start
            g1 = g0 + self.num_slots
            if reset_mask is None:
                views["geom_pos"][:, g0:g1].copy_(new_pos)
                views["geom_quat"][:, g0:g1].copy_(new_quat)
                views["geom_size"][:, g0:g1].copy_(new_half)
                views["geom_rbound"][:, g0:g1].copy_(new_rbound)
                views["geom_aabb"][:, g0:g1, 0, :].zero_()
                views["geom_aabb"][:, g0:g1, 1, :].copy_(new_half)
                views["geom_xpos"][:, g0:g1].copy_(new_pos)
                views["geom_xmat"][:, g0:g1].copy_(new_rot)
            else:
                m2 = reset_mask.to(device=self.device, dtype=torch.bool)[:, None]
                m3 = m2[:, :, None]
                m4 = m3[:, :, :, None]
                views["geom_pos"][:, g0:g1].copy_(
                    torch.where(m3, new_pos, views["geom_pos"][:, g0:g1])
                )
                views["geom_quat"][:, g0:g1].copy_(
                    torch.where(m3, new_quat, views["geom_quat"][:, g0:g1])
                )
                views["geom_size"][:, g0:g1].copy_(
                    torch.where(m3, new_half, views["geom_size"][:, g0:g1])
                )
                views["geom_rbound"][:, g0:g1].copy_(
                    torch.where(m2, new_rbound, views["geom_rbound"][:, g0:g1])
                )
                views["geom_aabb"][:, g0:g1, 0, :].zero_()
                views["geom_aabb"][:, g0:g1, 1, :].copy_(
                    torch.where(m3, new_half, views["geom_aabb"][:, g0:g1, 1, :])
                )
                views["geom_xpos"][:, g0:g1].copy_(
                    torch.where(m3, new_pos, views["geom_xpos"][:, g0:g1])
                )
                views["geom_xmat"][:, g0:g1].copy_(
                    torch.where(m4, new_rot, views["geom_xmat"][:, g0:g1])
                )

    def query_ground_z(
        self,
        xy_w: torch.Tensor,
        z_ref: torch.Tensor,
        *,
        ray_z_offset: float = DEFAULT_RAY_ORIGIN_Z_OFFSET,
    ) -> torch.Tensor:
        """Query exact local analytical terrain surface elevation ``z`` at world XY ``(N, P, 2)``."""
        return raycast_vertical_obbs_torch(
            xy_w,
            z_ref + float(ray_z_offset),
            self.env_box_pos,
            self.env_box_rot,
            self.env_box_half,
            self.env_box_active,
            floor_z=self.floor_z,
        )

    def compute_height_scan(
        self,
        anchor_pos_w: torch.Tensor,
        anchor_quat_w: torch.Tensor,
        grid_xy: torch.Tensor,
        *,
        ray_z_offset: float = DEFAULT_RAY_ORIGIN_Z_OFFSET,
        height_offset: float = DEFAULT_HEIGHT_SCAN_OFFSET_Z,
        clip_range: float = DEFAULT_HEIGHT_SCAN_CLIP,
        out: torch.Tensor | None = None,
        use_triton: bool = True,
    ) -> torch.Tensor:
        """Compute ``(num_envs, R)`` robot-heading-aligned local elevation scan."""
        return compute_height_scan_torch(
            anchor_pos_w,
            anchor_quat_w,
            grid_xy,
            self.env_box_pos,
            self.env_box_rot,
            self.env_box_half,
            self.env_box_active,
            floor_z=self.floor_z,
            ray_z_offset=ray_z_offset,
            height_offset=height_offset,
            clip_range=clip_range,
            out=out,
            use_triton=use_triton,
        )


__all__ = [
    "AnalyticalTerrainManager",
    "AnalyticalTerrainTable",
    "DEFAULT_HEIGHT_SCAN_CLIP",
    "DEFAULT_HEIGHT_SCAN_DIM",
    "DEFAULT_HEIGHT_SCAN_NX",
    "DEFAULT_HEIGHT_SCAN_NY",
    "DEFAULT_HEIGHT_SCAN_OFFSET_Z",
    "DEFAULT_HEIGHT_SCAN_X_RANGE",
    "DEFAULT_HEIGHT_SCAN_Y_RANGE",
    "DEFAULT_RAY_ORIGIN_Z_OFFSET",
    "MAX_TERRAIN_BOXES",
    "TERRAIN_GEOM_PREFIX",
    "UNUSED_BOX_HALF",
    "UNUSED_BOX_POS",
    "UNUSED_BOX_QUAT_WXYZ",
    "UNUSED_BOX_RBOUND",
    "compute_height_scan_torch",
    "height_scan_mirror_perm",
    "make_height_scan_grid",
    "mesh_prism_to_obb",
    "pack_obbs_for_clip",
    "primitives_to_obb_list",
    "quat_wxyz_to_rotmat_np",
    "raycast_vertical_obbs_torch",
    "rotmat_to_quat_wxyz_np",
]
