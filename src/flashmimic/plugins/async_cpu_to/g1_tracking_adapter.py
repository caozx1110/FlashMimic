"""Reference FlashMimic Unitree G1 29-DoF CPU rollout adapter for ``async_cpu_to``.

Thin task/robot adapter connecting ``FlashMimic``'s Unitree G1 motion tracking task
(``scene_flashmimic.xml``, ``mujoco==4.1.0`` CPU, 1749D pure-proprioceptive actor obs,
``reference_residual + soft-knee + VFF`` action decoder, tracking reward & SuperMimic
termination) to the robot-agnostic ``CpuRolloutAdapter`` protocol.

Operates directly in ``FlashMimic``'s normalized ``[-1, 1]^29`` action space — no
inverse dynamics needed.
"""

from __future__ import annotations

import json
import math
from collections import OrderedDict, deque
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from flashmimic.assets.scene import materialize_scene
from flashmimic.tasks.actions import (
    SONIC_ACTION_DIM,
    SONIC_ACTION_SCALE,
    SONIC_JOINT_TO_POLICY,
    SONIC_POLICY_TO_JOINT,
)
from flashmimic.tasks.constants import (
    SONIC_JOINT_ORDER,
    SONIC_LIMB_SEGMENT_PAIRS,
    SONIC_WHOLEBODY_7POINT_BODY_NAMES,
    SONIC_WHOLEBODY_7POINT_DISTAL_MASK,
    SONIC_WHOLEBODY_7POINT_OFFSETS,
    TRACKED_BODY_ORDER,
)

from .adapter import BatchRolloutResult, PolicyFn, PolicyRolloutResult, TaskStateSnapshot

ACTOR_OBS_DIM = 1749
HISTORY_LENGTH = 10
SUPERMIMIC_GOAL_FRAMES = 10
SUPERMIMIC_GOAL_FRAME_DIM = 73
SUPERMIMIC_GOAL_DIM = SUPERMIMIC_GOAL_FRAMES * SUPERMIMIC_GOAL_FRAME_DIM  # 730
# Canonical single-frame motion packet layout matching SonicTensorMotionCommand._motion_features:
#   joint_pos (29) + joint_vel (29) + body_pos_w (14*3) + body_quat_w (14*4)
#   + body_lin_vel_w (14*3) + body_ang_vel_w (14*3) = 240 float32 values (~960 bytes/frame).
REF_PACKET_WIDTH = 29 + 29 + 14 * (3 + 4 + 3 + 3)  # 240

SLICE_BASE_ANG_VEL = slice(0, 30)
SLICE_JOINT_POS = slice(30, 320)
SLICE_JOINT_POS_NEWEST = slice(320 - 29, 320)
SLICE_JOINT_VEL = slice(320, 610)
SLICE_ACTIONS = slice(610, 900)
SLICE_GRAVITY_DIR = slice(900, 930)
SLICE_ROOT_ROTATION = slice(930, 990)
SLICE_REFERENCE_JOINT_POS = slice(990, 1019)
SLICE_GOAL = slice(1019, 1749)
SLICE_VFF_DQ_SCALED = slice(1019 + 44, 1019 + 73)

POLICY_TO_JOINT_ARR = np.asarray(SONIC_POLICY_TO_JOINT, dtype=np.int64)
JOINT_TO_POLICY_ARR = np.asarray(SONIC_JOINT_TO_POLICY, dtype=np.int64)
ACTION_SCALE_POLICY = np.asarray(SONIC_ACTION_SCALE, dtype=np.float32)
ACTION_SCALE_SDK = ACTION_SCALE_POLICY[JOINT_TO_POLICY_ARR].copy()

DEFAULT_STAND_JOINT_POS_SDK = np.asarray(
    [
        -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
        -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
        0.0, 0.0, 0.0,
        0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
        0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
    ],
    dtype=np.float32,
)

ROOT_Z_FAIL_M = 0.25
GRAVITY_Z_FAIL = 0.80


# ---------------------------------------------------------------------------
# Pure-NumPy wxyz quaternion & rot6 helpers (matching unisim/flashmimic math)
# ---------------------------------------------------------------------------


def _quat_normalize(q: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    return (q / np.maximum(norm, np.float32(1e-12))).astype(np.float32, copy=False)


def _quat_conjugate(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    out[..., 1:] = -out[..., 1:]
    return out


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    ).astype(np.float32, copy=False)


def _quat_apply(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w = q[..., 0]
    x, y, z = q[..., 1], q[..., 2], q[..., 3]
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return np.stack(
        (
            vx + w * tx + y * tz - z * ty,
            vy + w * ty + z * tx - x * tz,
            vz + w * tz + x * ty - y * tx,
        ),
        axis=-1,
    ).astype(np.float32, copy=False)


def _quat_apply_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w = q[..., 0]
    x, y, z = q[..., 1], q[..., 2], q[..., 3]
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return np.stack(
        (
            vx - w * tx + y * tz - z * ty,
            vy - w * ty + z * tx - x * tz,
            vz - w * tz + x * ty - y * tx,
        ),
        axis=-1,
    ).astype(np.float32, copy=False)


def _quat_to_rot6(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.stack(
        (
            1.0 - 2.0 * (yy + zz),
            2.0 * (xy - wz),
            2.0 * (xy + wz),
            1.0 - 2.0 * (xx + zz),
            2.0 * (xz - wy),
            2.0 * (yz + wx),
        ),
        axis=-1,
    ).astype(np.float32, copy=False)


def _yaw_only_quat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    half = 0.5 * np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    zero = np.zeros_like(half)
    return np.stack((np.cos(half), zero, zero, np.sin(half)), axis=-1).astype(
        np.float32, copy=False
    )


def _quat_angle(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    rel = _quat_mul(_quat_conjugate(q1), q2)
    xyz = np.linalg.norm(rel[..., 1:4], axis=-1)
    w = np.clip(np.abs(rel[..., 0]), 0.0, 1.0)
    return (2.0 * np.arctan2(xyz, w)).astype(np.float32, copy=False)


def compute_supermimic_goal_at_frame(
    frame_idx: int,
    clip_end_frame: int,
    root_pos_w: np.ndarray,
    root_quat_w: np.ndarray,
    root_lin_vel_w: np.ndarray,
    root_ang_vel_w: np.ndarray,
    joint_pos_policy: np.ndarray,
    joint_vel_policy: np.ndarray,
    *,
    frame_step: int = 1,
) -> np.ndarray:
    """Compute the 730D SuperMimic goal vector matching ``tensor_observations.supermimic_goal``."""
    t0 = min(max(int(frame_idx), 0), int(clip_end_frame))
    future_idx = np.minimum(
        t0 + np.arange(1, SUPERMIMIC_GOAL_FRAMES + 1, dtype=np.int64) * int(frame_step),
        int(clip_end_frame),
    )

    heading = _yaw_only_quat(root_quat_w[t0])
    inv_heading = _quat_conjugate(heading)
    inv_heading_b = np.broadcast_to(inv_heading, (SUPERMIMIC_GOAL_FRAMES, 4))

    f_pos = root_pos_w[future_idx]
    f_quat = root_quat_w[future_idx]
    inv_f_quat = _quat_conjugate(f_quat)

    dpos = _quat_apply(inv_heading_b, f_pos - root_pos_w[t0 : t0 + 1])
    rot6 = _quat_to_rot6(_quat_mul(inv_heading_b, f_quat))
    lin_vel = _quat_apply(inv_f_quat, root_lin_vel_w[future_idx])
    ang_vel = _quat_apply(inv_f_quat, root_ang_vel_w[future_idx])
    q_fut = joint_pos_policy[future_idx]
    dq_fut_scaled = joint_vel_policy[future_idx] * np.float32(0.1)

    features = np.concatenate((dpos, rot6, lin_vel, ang_vel, q_fut, dq_fut_scaled), axis=-1)
    return features.reshape(SUPERMIMIC_GOAL_DIM).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Lightweight Pure-NumPy Motion Clip Store (manifest + optional mmap sidecar)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClipMotionData:
    """Reference arrays for a single clip (in canonical G1 joint & 14-body order)."""

    clip_idx: int
    clip_id: str
    num_frames: int
    fps: int
    joint_pos: np.ndarray  # (T, 29) SDK order
    joint_vel: np.ndarray  # (T, 29) SDK order
    joint_pos_policy: np.ndarray  # (T, 29) policy order
    joint_vel_policy: np.ndarray  # (T, 29) policy order
    body_pos_w: np.ndarray  # (T, 14, 3)
    body_quat_w: np.ndarray  # (T, 14, 4) wxyz
    body_lin_vel_w: np.ndarray  # (T, 14, 3)
    body_ang_vel_w: np.ndarray  # (T, 14, 3)


def clip_from_ref_packets(
    ref_packets: np.ndarray,
    *,
    clip_id: str = "window",
    valid_frames: int | None = None,
    fps: int = 50,
) -> ClipMotionData:
    """Unpack a self-contained ``(W, 240)`` reference packet window into ``ClipMotionData``.

    Allows spawned CPU TO workers to roll out G1 tracking windows with ZERO motion-table
    RAM allocation and ZERO filesystem/manifest reads (critical for large corpora such as
    45+ GB BONES-129k on 200 GiB nodes).
    """
    arr = np.asarray(ref_packets, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != REF_PACKET_WIDTH or arr.shape[0] < 1:
        raise ValueError(
            f"Expected ref_packets shape (W >= 1, {REF_PACKET_WIDTH}), got {arr.shape}"
        )
    if valid_frames is not None:
        n = max(1, min(int(valid_frames), int(arr.shape[0])))
        arr = arr[:n]
    n = int(arr.shape[0])
    q = np.ascontiguousarray(arr[:, 0:29])
    dq = np.ascontiguousarray(arr[:, 29:58])
    bp = np.ascontiguousarray(arr[:, 58:100].reshape(n, 14, 3))
    bq = np.ascontiguousarray(arr[:, 100:156].reshape(n, 14, 4))
    bv = np.ascontiguousarray(arr[:, 156:198].reshape(n, 14, 3))
    bw = np.ascontiguousarray(arr[:, 198:240].reshape(n, 14, 3))
    return ClipMotionData(
        clip_idx=-1,
        clip_id=str(clip_id),
        num_frames=n,
        fps=int(fps),
        joint_pos=q,
        joint_vel=dq,
        joint_pos_policy=np.ascontiguousarray(q[:, POLICY_TO_JOINT_ARR]),
        joint_vel_policy=np.ascontiguousarray(dq[:, POLICY_TO_JOINT_ARR]),
        body_pos_w=bp,
        body_quat_w=bq,
        body_lin_vel_w=bv,
        body_ang_vel_w=bw,
    )


class LazyCpuMotionLibrary:
    """Read-only manifest/mmap motion library with bounded LRU clip cache for CPU workers."""

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        mmap_sidecar: str | Path | None = None,
        cache_max_clips: int = 128,
    ) -> None:
        self.manifest_path = Path(manifest_path).expanduser().resolve(strict=True)
        raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.joint_order = tuple(raw["joint_order"])
        self.body_order = tuple(raw["body_order"])
        if self.joint_order != SONIC_JOINT_ORDER:
            self._joint_perm: np.ndarray | None = np.asarray(
                [self.joint_order.index(name) for name in SONIC_JOINT_ORDER], dtype=np.int64
            )
        else:
            self._joint_perm = None
        if self.body_order != TRACKED_BODY_ORDER:
            self._body_perm: np.ndarray | None = np.asarray(
                [self.body_order.index(name) for name in TRACKED_BODY_ORDER], dtype=np.int64
            )
        else:
            self._body_perm = None

        clips = raw["clips"]
        self.num_clips = len(clips)
        self.clip_ids = tuple(str(c.get("id", f"clip_{i:06d}")) for i, c in enumerate(clips))
        self.clip_paths = tuple(
            (self.manifest_path.parent / str(c["path"])).resolve() for c in clips
        )
        self.clip_lengths = np.asarray([int(c["num_frames"]) for c in clips], dtype=np.int64)
        self.clip_offsets = np.zeros(self.num_clips, dtype=np.int64)
        if self.num_clips > 1:
            self.clip_offsets[1:] = np.cumsum(self.clip_lengths[:-1], dtype=np.int64)
        self.clip_end_frames = self.clip_offsets + self.clip_lengths - 1
        self.fps = int(clips[0]["fps"]) if clips else 50
        self.cache_max_clips = max(1, int(cache_max_clips))
        self._cache: OrderedDict[int, ClipMotionData] = OrderedDict()

        self._mmap_arrays: dict[str, np.ndarray] = {}
        if mmap_sidecar is not None and str(mmap_sidecar).strip():
            sidecar_dir = Path(mmap_sidecar).expanduser().resolve(strict=True)
            meta = json.loads((sidecar_dir / "metadata.json").read_text(encoding="utf-8"))
            for key in (
                "joint_pos",
                "joint_vel",
                "body_pos_w",
                "body_quat_w",
                "body_lin_vel_w",
                "body_ang_vel_w",
            ):
                entry = meta["fields"][key]
                self._mmap_arrays[key] = np.load(
                    sidecar_dir / entry["path"], mmap_mode="r", allow_pickle=False
                )

    def global_frame_to_clip(self, global_frame: int) -> tuple[int, int]:
        """Map a manifest-global frame index to ``(clip_idx, local_frame_idx)``."""
        gf = int(global_frame)
        clip_idx = int(np.searchsorted(self.clip_offsets, gf, side="right") - 1)
        clip_idx = max(0, min(clip_idx, self.num_clips - 1))
        local_idx = max(0, min(gf - int(self.clip_offsets[clip_idx]), int(self.clip_lengths[clip_idx]) - 1))
        return clip_idx, local_idx

    def get_clip(self, clip_idx: int) -> ClipMotionData:
        idx = int(clip_idx)
        cached = self._cache.get(idx)
        if cached is not None:
            self._cache.move_to_end(idx)
            return cached

        if self._mmap_arrays:
            s = int(self.clip_offsets[idx])
            e = s + int(self.clip_lengths[idx])
            q = np.asarray(self._mmap_arrays["joint_pos"][s:e], dtype=np.float32)
            dq = np.asarray(self._mmap_arrays["joint_vel"][s:e], dtype=np.float32)
            bp = np.asarray(self._mmap_arrays["body_pos_w"][s:e], dtype=np.float32)
            bq = np.asarray(self._mmap_arrays["body_quat_w"][s:e], dtype=np.float32)
            bv = np.asarray(self._mmap_arrays["body_lin_vel_w"][s:e], dtype=np.float32)
            bw = np.asarray(self._mmap_arrays["body_ang_vel_w"][s:e], dtype=np.float32)
        else:
            with np.load(self.clip_paths[idx], allow_pickle=False) as arc:
                q = np.asarray(arc["joint_pos"], dtype=np.float32)
                dq = np.asarray(arc["joint_vel"], dtype=np.float32)
                bp = np.asarray(arc["body_pos_w"], dtype=np.float32)
                bq = np.asarray(arc["body_quat_w"], dtype=np.float32)
                bv = np.asarray(arc["body_lin_vel_w"], dtype=np.float32)
                bw = np.asarray(arc["body_ang_vel_w"], dtype=np.float32)

        if self._joint_perm is not None:
            q = q[:, self._joint_perm]
            dq = dq[:, self._joint_perm]
        if self._body_perm is not None:
            bp = bp[:, self._body_perm]
            bq = bq[:, self._body_perm]
            bv = bv[:, self._body_perm]
            bw = bw[:, self._body_perm]

        clip = ClipMotionData(
            clip_idx=idx,
            clip_id=self.clip_ids[idx],
            num_frames=int(q.shape[0]),
            fps=self.fps,
            joint_pos=np.ascontiguousarray(q),
            joint_vel=np.ascontiguousarray(dq),
            joint_pos_policy=np.ascontiguousarray(q[:, POLICY_TO_JOINT_ARR]),
            joint_vel_policy=np.ascontiguousarray(dq[:, POLICY_TO_JOINT_ARR]),
            body_pos_w=np.ascontiguousarray(bp),
            body_quat_w=np.ascontiguousarray(bq),
            body_lin_vel_w=np.ascontiguousarray(bv),
            body_ang_vel_w=np.ascontiguousarray(bw),
        )
        self._cache[idx] = clip
        while len(self._cache) > self.cache_max_clips:
            self._cache.popitem(last=False)
        return clip


# ---------------------------------------------------------------------------
# Action Decoder & Observation History Ring (Exact FlashMimic Parity)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class G1ActionDecoderParams:
    """Parameters matching ``configs/base.yaml`` ``env.actions.joint_pos``."""

    normalized_action_mode: str = "reference_residual"
    normalized_action_gain: float = 2.25
    normalized_action_gain_max: float | None = 4.5
    normalized_action_atanh_bound: float | None = None
    normalized_action_gain_max_gate: str | None = None
    reference_velocity_feedforward: float = 0.0637
    action_clip_value: float = 20.0

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> G1ActionDecoderParams:
        env_cfg = cfg["config"]["env"] if "config" in cfg else cfg["env"]
        act = env_cfg["actions"]["joint_pos"]
        gmax = act.get("normalized_action_gain_max")
        bound = act.get("normalized_action_atanh_bound")
        return cls(
            normalized_action_mode=str(act.get("normalized_action_mode", "reference_residual")),
            normalized_action_gain=float(act.get("normalized_action_gain", 2.25)),
            normalized_action_gain_max=None if gmax is None else float(gmax),
            normalized_action_atanh_bound=None if bound is None else float(bound),
            normalized_action_gain_max_gate=act.get("normalized_action_gain_max_gate"),
            reference_velocity_feedforward=float(act.get("reference_velocity_feedforward", 0.0637)),
            action_clip_value=float(act.get("action_clip_value", 20.0)),
        )


def decode_g1_normalized_action(
    norm_action_policy: np.ndarray,
    *,
    params: G1ActionDecoderParams,
    default_joint_pos_sdk: np.ndarray,
    default_joint_pos_policy: np.ndarray,
    q_ref_policy: np.ndarray,
    dq_ref_next_policy: np.ndarray,
    q_rel_newest_policy: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode normalized ``[-1, 1]^29`` action -> ``(q_target_sdk, clipped_u_policy, residual_policy)``.

    Matches ``SonicTensorFlashSACEnv.normalized_to_physical_action`` and
    ``SonicTensorJointPositionAction.process_actions`` to ``< 1e-6``.
    """
    a = np.clip(np.asarray(norm_action_policy, dtype=np.float32).reshape(29), -1.0, 1.0)
    if params.normalized_action_mode == "direct":
        u_phys = (a * np.float32(params.normalized_action_gain)).astype(np.float32)
        base_with_vff = np.zeros(29, dtype=np.float32)
    else:
        base = (q_ref_policy - default_joint_pos_policy) / ACTION_SCALE_POLICY
        if params.reference_velocity_feedforward > 0.0:
            base_with_vff = base + (
                np.float32(params.reference_velocity_feedforward)
                * dq_ref_next_policy
                / ACTION_SCALE_POLICY
            )
        else:
            base_with_vff = base
        g0 = np.float32(params.normalized_action_gain)
        if params.normalized_action_atanh_bound is None:
            u_phys = base_with_vff + g0 * a
        else:
            bound = np.float32(params.normalized_action_atanh_bound)
            res = g0 * np.arctanh(np.clip(a, -1.0 + 1e-6, 1.0 - 1e-6))
            u_phys = base_with_vff + np.clip(res, -bound, bound)
        if params.normalized_action_gain_max is not None:
            g1 = np.float32(params.normalized_action_gain_max)
            outer = (g1 - g0) * a * (a * a)
            if params.normalized_action_gain_max_gate == "tracking_error" and q_rel_newest_policy is not None:
                err = np.abs(q_rel_newest_policy / ACTION_SCALE_POLICY - base)
                outer = outer * np.clip(err / g0, 0.0, 1.0)
            u_phys = u_phys + outer
        u_phys = u_phys.astype(np.float32, copy=False)

    clip_val = np.float32(params.action_clip_value)
    u_clipped = np.clip(u_phys, -clip_val, clip_val)
    residual = np.clip(u_phys - base_with_vff, -clip_val, clip_val)
    q_target_sdk = (default_joint_pos_sdk + ACTION_SCALE_SDK * u_clipped[JOINT_TO_POLICY_ARR]).astype(
        np.float32, copy=False
    )
    return q_target_sdk, u_clipped, residual


class _ObsHistoryState:
    """Fast 10-frame history buffers matching ``FlashMimicG1Env`` 1749D actor observation."""

    __slots__ = ("ang_vel", "joint_pos", "joint_vel", "actions", "gravity", "root_rot")

    def __init__(self) -> None:
        self.ang_vel: deque[np.ndarray] = deque(maxlen=HISTORY_LENGTH)
        self.joint_pos: deque[np.ndarray] = deque(maxlen=HISTORY_LENGTH)
        self.joint_vel: deque[np.ndarray] = deque(maxlen=HISTORY_LENGTH)
        self.actions: deque[np.ndarray] = deque(maxlen=HISTORY_LENGTH)
        self.gravity: deque[np.ndarray] = deque(maxlen=HISTORY_LENGTH)
        self.root_rot: deque[np.ndarray] = deque(maxlen=HISTORY_LENGTH)

    def load_from_obs_1749(self, obs_1749: np.ndarray) -> None:
        obs = np.asarray(obs_1749, dtype=np.float32).reshape(ACTOR_OBS_DIM)
        self._load_deque(self.ang_vel, obs[SLICE_BASE_ANG_VEL].reshape(HISTORY_LENGTH, 3))
        self._load_deque(self.joint_pos, obs[SLICE_JOINT_POS].reshape(HISTORY_LENGTH, 29))
        self._load_deque(self.joint_vel, obs[SLICE_JOINT_VEL].reshape(HISTORY_LENGTH, 29))
        self._load_deque(self.actions, obs[SLICE_ACTIONS].reshape(HISTORY_LENGTH, 29))
        self._load_deque(self.gravity, obs[SLICE_GRAVITY_DIR].reshape(HISTORY_LENGTH, 3))
        self._load_deque(self.root_rot, obs[SLICE_ROOT_ROTATION].reshape(HISTORY_LENGTH, 6))

    def backfill(
        self,
        ang_vel: np.ndarray,
        joint_pos_pol: np.ndarray,
        joint_vel_pol: np.ndarray,
        last_u_pol: np.ndarray,
        gravity_b: np.ndarray,
        root_rot6: np.ndarray,
    ) -> None:
        for buf, val in (
            (self.ang_vel, ang_vel),
            (self.joint_pos, joint_pos_pol),
            (self.joint_vel, joint_vel_pol),
            (self.actions, last_u_pol),
            (self.gravity, gravity_b),
            (self.root_rot, root_rot6),
        ):
            buf.clear()
            v = np.asarray(val, dtype=np.float32).copy()
            for _ in range(HISTORY_LENGTH):
                buf.append(v)

    def push(
        self,
        ang_vel: np.ndarray,
        joint_pos_pol: np.ndarray,
        joint_vel_pol: np.ndarray,
        last_u_pol: np.ndarray,
        gravity_b: np.ndarray,
        root_rot6: np.ndarray,
    ) -> None:
        self.ang_vel.append(ang_vel)
        self.joint_pos.append(joint_pos_pol)
        self.joint_vel.append(joint_vel_pol)
        self.actions.append(last_u_pol)
        self.gravity.append(gravity_b)
        self.root_rot.append(root_rot6)

    def assemble(self, ref_joint_pos_policy: np.ndarray, goal_vec: np.ndarray) -> np.ndarray:
        out = np.empty(ACTOR_OBS_DIM, dtype=np.float32)
        out[SLICE_BASE_ANG_VEL] = np.concatenate(tuple(self.ang_vel), axis=0)
        out[SLICE_JOINT_POS] = np.concatenate(tuple(self.joint_pos), axis=0)
        out[SLICE_JOINT_VEL] = np.concatenate(tuple(self.joint_vel), axis=0)
        out[SLICE_ACTIONS] = np.concatenate(tuple(self.actions), axis=0)
        out[SLICE_GRAVITY_DIR] = np.concatenate(tuple(self.gravity), axis=0)
        out[SLICE_ROOT_ROTATION] = np.concatenate(tuple(self.root_rot), axis=0)
        out[SLICE_REFERENCE_JOINT_POS] = ref_joint_pos_policy
        out[SLICE_GOAL] = goal_vec
        return out

    @staticmethod
    def _load_deque(buf: deque[np.ndarray], frames: np.ndarray) -> None:
        buf.clear()
        for i in range(HISTORY_LENGTH):
            buf.append(frames[i].copy())


# ---------------------------------------------------------------------------
# Lightweight CPU Policy Runners (ONNXRuntime & Single-Thread PyTorch)
# ---------------------------------------------------------------------------


class OnnxCpuPolicyRunner:
    """Single-threaded CPU ONNXRuntime deterministic actor runner (~1.2 ms/step)."""

    def __init__(self, onnx_path_or_bytes: str | Path | bytes) -> None:
        import onnxruntime as ort

        self._ort = ort
        self._sess: Any = None
        self._in_name = ""
        self._out_name = ""
        self.update_weights(onnx_path_or_bytes)

    def update_weights(self, onnx_path_or_bytes: str | Path | bytes) -> None:
        opts = self._ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = self._ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        src = (
            onnx_path_or_bytes
            if isinstance(onnx_path_or_bytes, (bytes, bytearray))
            else str(Path(onnx_path_or_bytes).expanduser().resolve(strict=True))
        )
        self._sess = self._ort.InferenceSession(
            src, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._in_name = self._sess.get_inputs()[0].name
        self._out_name = self._sess.get_outputs()[0].name

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)
        squeeze = x.ndim == 1
        if squeeze:
            x = x.reshape(1, -1)
        out = self._sess.run([self._out_name], {self._in_name: x})[0]
        return np.asarray(out[0] if squeeze else out, dtype=np.float32)


class TorchCpuPolicyRunner:
    """Single-threaded CPU PyTorch deterministic actor runner with fast live weight sync."""

    def __init__(
        self,
        *,
        checkpoint_path: str | Path | None = None,
        actor_semantics: Mapping[str, Any] | None = None,
        initial_weights: Mapping[str, Any] | None = None,
        obs_norm_eps: float = 1e-2,
    ) -> None:
        import torch

        torch.set_num_threads(1)
        self._torch = torch
        self._obs_norm_eps = float(obs_norm_eps)
        self._mean: Any = None
        self._std: Any = None

        if checkpoint_path is not None:
            from flashmimic.algorithms.checkpoint import load_actor_checkpoint

            restored = load_actor_checkpoint(checkpoint_path, device="cpu")
            self.actor = restored.actor.eval()
            self.obs_normalizer = restored.obs_normalizer.eval()
            if hasattr(self.obs_normalizer, "_mean") and hasattr(self.obs_normalizer, "_std"):
                self._mean = self.obs_normalizer._mean.detach().clone()
                self._std = self.obs_normalizer._std.detach().clone()
                self._obs_norm_eps = float(getattr(self.obs_normalizer, "eps", self._obs_norm_eps))
        elif actor_semantics is not None:
            from flashmimic.algorithms.actors import resolve_actor_builder

            builder = resolve_actor_builder(str(actor_semantics["builder"]))
            kwargs = dict(actor_semantics.get("kwargs") or {})
            obs_dim = int(actor_semantics.get("obs_dim", ACTOR_OBS_DIM))
            act_dim = int(actor_semantics.get("action_dim", SONIC_ACTION_DIM))
            self.actor = builder(obs_dim=obs_dim, action_dim=act_dim, device="cpu", **kwargs)
            self.actor.eval()
            self.obs_normalizer = None
            if initial_weights is not None:
                self.update_weights(initial_weights)
        else:
            raise ValueError("TorchCpuPolicyRunner requires checkpoint_path or actor_semantics")

    def update_weights(self, payload: Mapping[str, Any]) -> None:
        """Load fresh actor & obs_normalizer weights (numpy arrays or CPU tensors)."""
        torch = self._torch
        actor_sd = payload.get("actor")
        if actor_sd is not None:
            converted = {
                k: (v if isinstance(v, torch.Tensor) else torch.from_numpy(np.asarray(v)))
                for k, v in actor_sd.items()
            }
            self.actor.load_state_dict(converted, strict=True)
            self.actor.eval()
        mean = payload.get("obs_mean")
        std = payload.get("obs_std")
        if mean is not None and std is not None:
            self._mean = torch.as_tensor(mean, dtype=torch.float32).reshape(1, -1).clone()
            self._std = torch.as_tensor(std, dtype=torch.float32).reshape(1, -1).clone()
            if "obs_eps" in payload:
                self._obs_norm_eps = float(payload["obs_eps"])

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        torch = self._torch
        x_np = np.asarray(obs, dtype=np.float32)
        squeeze = x_np.ndim == 1
        if squeeze:
            x_np = x_np.reshape(1, -1)
        with torch.inference_mode():
            x = torch.from_numpy(x_np)
            if self._mean is not None and self._std is not None:
                x = (x - self._mean) / (self._std + self._obs_norm_eps)
            elif self.obs_normalizer is not None:
                x = self.obs_normalizer(x)
            mean, _ = self.actor.get_mean_and_std(x, training=False)
            act = torch.tanh(mean).numpy()
        return np.asarray(act[0] if squeeze else act, dtype=np.float32)


def make_g1_policy_runner(
    *,
    onnx_path: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
    actor_semantics: Mapping[str, Any] | None = None,
    initial_weights: Mapping[str, Any] | None = None,
    obs_norm_eps: float = 1e-2,
) -> Any:
    """Top-level picklable factory for ``AsyncCpuToPool`` policy workers."""
    if onnx_path is not None:
        return OnnxCpuPolicyRunner(onnx_path)
    return TorchCpuPolicyRunner(
        checkpoint_path=checkpoint_path,
        actor_semantics=actor_semantics,
        initial_weights=initial_weights,
        obs_norm_eps=obs_norm_eps,
    )


# ---------------------------------------------------------------------------
# G1TrackingCpuAdapter (Implements CpuRolloutAdapter Protocol)
# ---------------------------------------------------------------------------


class G1TrackingCpuAdapter:
    """CPU MuJoCo 4.1.0 adapter for FlashMimic Unitree G1 29-DoF whole-body tracking."""

    def __init__(
        self,
        *,
        manifest_path: str | Path | None = None,
        mmap_sidecar: str | Path | None = None,
        scene_xml_path: str | Path | None = None,
        mesh_dir: str | Path | None = None,
        sliding_friction: float | None = None,
        decoder_params: G1ActionDecoderParams | None = None,
        substeps: int = 4,
        termination_protocol: str = "supermimic",  # "supermimic" | "strict"
        cache_max_clips: int = 128,
        compute_final_obs: bool = False,
    ) -> None:
        if termination_protocol not in ("supermimic", "strict"):
            raise ValueError(
                f"termination_protocol must be 'supermimic' or 'strict', got {termination_protocol!r}"
            )
        if scene_xml_path is None:
            resolved_scene = materialize_scene(mesh_dir=mesh_dir)
        else:
            resolved_scene = Path(scene_xml_path).expanduser().resolve(strict=True)

        self.scene_xml_path = resolved_scene
        self.model = mujoco.MjModel.from_xml_path(str(resolved_scene))
        if sliding_friction is not None:
            fric = float(sliding_friction)
            self.model.geom_friction[:, 0] = fric
            if self.model.pair_friction.size:
                self.model.pair_friction[:, :2] = fric
        self.data = mujoco.MjData(self.model)

        self.substeps = int(substeps)
        self._sim_dt = float(self.model.opt.timestep)
        self._control_dt = self._sim_dt * self.substeps
        self.decoder_params = decoder_params if decoder_params is not None else G1ActionDecoderParams()
        self.termination_protocol = termination_protocol
        self.compute_final_obs = bool(compute_final_obs)

        # Verify actuator order & resolve default stand pose / soft joint limits from MJCF
        act_names = tuple(
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            for i in range(self.model.nu)
        )
        if act_names != SONIC_JOINT_ORDER:
            raise ValueError(f"G1 MJCF actuator order mismatch: {act_names}")

        stand_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "stand")
        if stand_id >= 0 and self.model.nq >= 36:
            self.default_joint_pos_sdk = np.asarray(
                self.model.key_qpos[stand_id, 7:36], dtype=np.float32
            ).copy()
        else:
            self.default_joint_pos_sdk = DEFAULT_STAND_JOINT_POS_SDK.copy()
        self.default_joint_pos_policy = self.default_joint_pos_sdk[POLICY_TO_JOINT_ARR].copy()

        # Joint limits in SDK order (joints 1..29 after floating base joint 0)
        jnt_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in SONIC_JOINT_ORDER
        ]
        self._jnt_low_sdk = np.asarray(self.model.jnt_range[jnt_ids, 0], dtype=np.float32)
        self._jnt_high_sdk = np.asarray(self.model.jnt_range[jnt_ids, 1], dtype=np.float32)
        jnt_mid = 0.5 * (self._jnt_low_sdk + self._jnt_high_sdk)
        jnt_half = 0.5 * (self._jnt_high_sdk - self._jnt_low_sdk) * 0.9
        self._soft_low_sdk = (jnt_mid - jnt_half).astype(np.float32)
        self._soft_high_sdk = (jnt_mid + jnt_half).astype(np.float32)

        # Precompute MuJoCo body IDs & root IDs for vectorized tracking reward evaluation
        self._tracked_body_ids = np.asarray(
            [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
                for name in TRACKED_BODY_ORDER
            ],
            dtype=np.int64,
        )
        if np.any(self._tracked_body_ids < 0):
            raise RuntimeError("Missing tracked body in G1 MJCF model")
        self._tracked_root_ids = np.asarray(
            self.model.body_rootid[self._tracked_body_ids], dtype=np.int64
        )
        self._anchor_idx = TRACKED_BODY_ORDER.index("pelvis")

        # 7-point multiscale local reward indices & offsets
        self._wb7_indices = np.asarray(
            [TRACKED_BODY_ORDER.index(name) for name in SONIC_WHOLEBODY_7POINT_BODY_NAMES],
            dtype=np.int64,
        )
        self._wb7_offsets = np.asarray(SONIC_WHOLEBODY_7POINT_OFFSETS, dtype=np.float32)
        self._wb7_narrow_denom = np.asarray(
            [0.075**2 if is_dist else 0.1**2 for is_dist in SONIC_WHOLEBODY_7POINT_DISTAL_MASK],
            dtype=np.float32,
        )

        # 4 distal limb segment direction cosine pairs
        self._limb_prox_idx = np.asarray(
            [TRACKED_BODY_ORDER.index(p) for p, _ in SONIC_LIMB_SEGMENT_PAIRS], dtype=np.int64
        )
        self._limb_dist_idx = np.asarray(
            [TRACKED_BODY_ORDER.index(d) for _, d in SONIC_LIMB_SEGMENT_PAIRS], dtype=np.int64
        )

        # Strict protocol foot/upper-body indices (if needed)
        self._foot_indices = np.asarray(
            [TRACKED_BODY_ORDER.index("left_ankle_roll_link"), TRACKED_BODY_ORDER.index("right_ankle_roll_link")],
            dtype=np.int64,
        )

        self._action_low = np.full(SONIC_ACTION_DIM, -1.0, dtype=np.float32)
        self._action_high = np.full(SONIC_ACTION_DIM, 1.0, dtype=np.float32)
        self._down = np.asarray([0.0, 0.0, -1.0], dtype=np.float32)

        self.library: LazyCpuMotionLibrary | None = (
            LazyCpuMotionLibrary(
                manifest_path,
                mmap_sidecar=mmap_sidecar,
                cache_max_clips=cache_max_clips,
            )
            if manifest_path is not None and str(manifest_path).strip()
            else None
        )

    @property
    def action_dim(self) -> int:
        return SONIC_ACTION_DIM

    @property
    def action_low(self) -> np.ndarray:
        return self._action_low

    @property
    def action_high(self) -> np.ndarray:
        return self._action_high

    @property
    def control_dt(self) -> float:
        return self._control_dt

    # ------------------------------------------------------------------
    # State & Observation Helpers
    # ------------------------------------------------------------------

    def _restore_sim_state(
        self,
        qpos: np.ndarray,
        qvel: np.ndarray,
        ctrl: np.ndarray | None = None,
    ) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        if ctrl is not None:
            self.data.ctrl[:] = ctrl
        else:
            self.data.ctrl[:] = qpos[7:36]
        mujoco.mj_forward(self.model, self.data)

    def _read_tracked_body_state(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(pos_w, quat_w, lin_vel_w, ang_vel_w)`` for all 14 tracked bodies."""
        ids = self._tracked_body_ids
        pos_w = np.asarray(self.data.xpos[ids], dtype=np.float32)
        quat_w = np.asarray(self.data.xquat[ids], dtype=np.float32)
        cvel = np.asarray(self.data.cvel[ids], dtype=np.float32)
        ang_vel_w = cvel[:, 0:3]
        com_offset = pos_w - np.asarray(self.data.subtree_com[self._tracked_root_ids], dtype=np.float32)
        lin_vel_w = cvel[:, 3:6] + np.cross(ang_vel_w, com_offset)
        return pos_w, quat_w, lin_vel_w.astype(np.float32, copy=False), ang_vel_w

    def build_obs_frame_terms(
        self,
        *,
        clip: ClipMotionData,
        local_frame: int,
        last_u_clipped_policy: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute current single-frame actor terms directly from live ``self.data``."""
        pelvis_quat = _quat_normalize(np.asarray(self.data.qpos[3:7], dtype=np.float32))
        pelvis_ang_vel_b = np.asarray(self.data.qvel[3:6], dtype=np.float32)
        q_sdk = np.asarray(self.data.qpos[7:36], dtype=np.float32)
        dq_sdk = np.asarray(self.data.qvel[6:35], dtype=np.float32)

        q_rel_pol = (q_sdk - self.default_joint_pos_sdk)[POLICY_TO_JOINT_ARR]
        dq_rel_pol = dq_sdk[POLICY_TO_JOINT_ARR]
        clip_val = np.float32(self.decoder_params.action_clip_value)
        last_u = np.clip(
            np.asarray(last_u_clipped_policy, dtype=np.float32).reshape(29),
            -clip_val,
            clip_val,
        )
        gravity_b = _quat_apply_inverse(pelvis_quat, self._down)
        ref_root_quat = clip.body_quat_w[local_frame, self._anchor_idx]
        root_rot6 = _quat_to_rot6(_quat_mul(_quat_conjugate(pelvis_quat), ref_root_quat))
        ref_q_pol = clip.joint_pos_policy[local_frame]
        goal_vec = compute_supermimic_goal_at_frame(
            local_frame,
            clip.num_frames - 1,
            clip.body_pos_w[:, self._anchor_idx],
            clip.body_quat_w[:, self._anchor_idx],
            clip.body_lin_vel_w[:, self._anchor_idx],
            clip.body_ang_vel_w[:, self._anchor_idx],
            clip.joint_pos_policy,
            clip.joint_vel_policy,
        )
        return (
            pelvis_ang_vel_b,
            q_rel_pol,
            dq_rel_pol,
            last_u,
            gravity_b,
            root_rot6,
            ref_q_pol,
            goal_vec,
        )

    def make_clip_snapshot(
        self,
        clip_idx: int,
        local_frame: int = 0,
        *,
        task_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> TaskStateSnapshot:
        """Build a clean snapshot initialized directly on reference frame ``local_frame`` of ``clip_idx``."""
        if self.library is None:
            raise RuntimeError("make_clip_snapshot requires manifest_path (LazyCpuMotionLibrary)")
        clip = self.library.get_clip(clip_idx)
        lf = max(0, min(int(local_frame), clip.num_frames - 1))
        a = self._anchor_idx

        q0_root_pos = clip.body_pos_w[lf, a]
        q0_root_quat = _quat_normalize(clip.body_quat_w[lf, a])
        v0_lin_w = clip.body_lin_vel_w[lf, a]
        w0_ang_b = _quat_apply_inverse(q0_root_quat, clip.body_ang_vel_w[lf, a])
        q0_joints = np.clip(clip.joint_pos[lf], self._jnt_low_sdk, self._jnt_high_sdk)

        qpos = np.empty(self.model.nq, dtype=np.float64)
        qvel = np.empty(self.model.nv, dtype=np.float64)
        qpos[0:3] = q0_root_pos
        qpos[3:7] = q0_root_quat
        qpos[7:36] = q0_joints
        qvel[0:3] = v0_lin_w
        qvel[3:6] = w0_ang_b
        qvel[6:35] = clip.joint_vel[lf]

        self._restore_sim_state(qpos, qvel)
        zeros29 = np.zeros(29, dtype=np.float32)
        terms = self.build_obs_frame_terms(
            clip=clip, local_frame=lf, last_u_clipped_policy=zeros29
        )
        hist = _ObsHistoryState()
        hist.backfill(*terms[:6])
        obs_1749 = hist.assemble(terms[6], terms[7])

        global_frame = int(self.library.clip_offsets[clip.clip_idx]) + lf
        global_end = int(self.library.clip_end_frames[clip.clip_idx])
        return TaskStateSnapshot(
            task_id=task_id or f"{clip.clip_id}:f{lf:04d}",
            state_payload={
                "clip_idx": int(clip.clip_idx),
                "local_frame": int(lf),
                "global_frame": int(global_frame),
                "clip_end_frame": int(global_end),
                "qpos": qpos.astype(np.float32),
                "qvel": qvel.astype(np.float32),
                "prev_residual": zeros29.copy(),
                "prev2_residual": zeros29.copy(),
                "acc_steps": 0,
            },
            obs=obs_1749,
            metadata=dict(metadata or {}),
        )

    # ------------------------------------------------------------------
    # Step Reward & Termination Evaluation (Matches configs/base.yaml)
    # ------------------------------------------------------------------

    def _check_terminated(
        self,
        clip: ClipMotionData,
        local_frame: int,
        rob_pos: np.ndarray,
        rob_quat: np.ndarray,
    ) -> bool:
        if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()):
            return True
        a = self._anchor_idx
        ref_root_pos = clip.body_pos_w[local_frame, a]
        ref_root_quat = clip.body_quat_w[local_frame, a]
        rob_root_pos = rob_pos[a]
        rob_root_quat = _quat_normalize(rob_quat[a])

        z_err = abs(float(ref_root_pos[2] - rob_root_pos[2]))
        if z_err > ROOT_Z_FAIL_M:
            return True
        g_ref_z = float(_quat_apply_inverse(ref_root_quat, self._down)[2])
        g_rob_z = float(_quat_apply_inverse(rob_root_quat, self._down)[2])
        if abs(g_ref_z - g_rob_z) > GRAVITY_Z_FAIL:
            return True

        if self.termination_protocol == "strict":
            ori_ang = float(_quat_angle(ref_root_quat, rob_root_quat))
            if ori_ang * ori_ang > 0.8:
                return True
            # Yaw-aligned relative body positions for strict foot xyz check
            delta = _yaw_only_quat(_quat_mul(rob_root_quat, _quat_conjugate(ref_root_quat)))
            ref_local = clip.body_pos_w[local_frame] - ref_root_pos[None, :]
            rel_pos = _quat_apply(np.broadcast_to(delta, (14, 4)), ref_local) + rob_root_pos[None, :]
            rel_pos[:, 2] = clip.body_pos_w[local_frame, :, 2]
            foot_err = np.linalg.norm(
                rel_pos[self._foot_indices] - rob_pos[self._foot_indices], axis=-1
            )
            if float(np.max(foot_err)) > 0.25:
                return True
        return False

    def _compute_step_reward(
        self,
        clip: ClipMotionData,
        local_frame: int,
        rob_pos: np.ndarray,
        rob_quat: np.ndarray,
        rob_lin_vel: np.ndarray,
        rob_ang_vel: np.ndarray,
        residual: np.ndarray,
        prev_residual: np.ndarray,
        prev2_residual: np.ndarray,
        acc_steps: int,
    ) -> float:
        a = self._anchor_idx
        ref_pos = clip.body_pos_w[local_frame]
        ref_quat = clip.body_quat_w[local_frame]
        ref_lin = clip.body_lin_vel_w[local_frame]
        ref_ang = clip.body_ang_vel_w[local_frame]

        ref_anchor_pos = ref_pos[a]
        ref_anchor_quat = ref_quat[a]
        rob_anchor_pos = rob_pos[a]
        rob_anchor_quat = _quat_normalize(rob_quat[a])

        # 1. Global root pos & ori (w=1.0, std=0.3 / 0.4)
        root_pos_sq = float(np.sum((ref_anchor_pos - rob_anchor_pos) ** 2))
        r_root_pos = math.exp(-root_pos_sq / 0.09)
        root_ang = float(_quat_angle(ref_anchor_quat, rob_anchor_quat))
        r_root_ori = math.exp(-(root_ang * root_ang) / 0.16)

        # 2. Anchor linear vel xy (w=1.0, std=0.25)
        vel_xy_sq = float(np.sum((ref_lin[a, :2] - rob_lin_vel[a, :2]) ** 2))
        r_root_vel_xy = math.exp(-vel_xy_sq / 0.0625)

        # 3. Relative body pos & ori over 14 tracked bodies (w=1.0 each)
        delta_yaw = _yaw_only_quat(_quat_mul(rob_anchor_quat, _quat_conjugate(ref_anchor_quat)))
        delta_b = np.broadcast_to(delta_yaw, (14, 4))
        rel_body_pos = _quat_apply(delta_b, ref_pos - ref_anchor_pos[None, :]) + rob_anchor_pos[None, :]
        rel_body_pos[:, 2] = ref_pos[:, 2]
        rel_body_quat = _quat_mul(delta_b, ref_quat)

        body_pos_sq = float(np.sum((rel_body_pos - rob_pos) ** 2))
        r_body_pos = math.exp(-body_pos_sq / (14.0 * 0.09))
        body_ang = _quat_angle(rel_body_quat, rob_quat)
        r_body_ori = math.exp(-float(np.sum(body_ang * body_ang)) / (14.0 * 0.16))

        # 4. Global body lin/ang velocities (w=1.0 each, std=1.0 / 3.14)
        body_lin_sq = float(np.sum((ref_lin - rob_lin_vel) ** 2))
        r_body_lin = math.exp(-body_lin_sq / (14.0 * 1.0))
        body_ang_sq = float(np.sum((ref_ang - rob_ang_vel) ** 2))
        r_body_ang = math.exp(-body_ang_sq / (14.0 * 3.14 * 3.14))

        # 5. Multiscale 7-point pelvis-local tracking (w=2.0)
        wb_idx = self._wb7_indices
        ref_7 = ref_pos[wb_idx] + _quat_apply(ref_quat[wb_idx], self._wb7_offsets)
        rob_7 = rob_pos[wb_idx] + _quat_apply(rob_quat[wb_idx], self._wb7_offsets)
        ref_7_l = _quat_apply_inverse(np.broadcast_to(ref_anchor_quat, (7, 4)), ref_7 - ref_anchor_pos[None, :])
        rob_7_l = _quat_apply_inverse(np.broadcast_to(rob_anchor_quat, (7, 4)), rob_7 - rob_anchor_pos[None, :])
        err7_sq = np.sum((ref_7_l - rob_7_l) ** 2, axis=-1)
        narrow = np.exp(-err7_sq / self._wb7_narrow_denom)
        wide = np.exp(-err7_sq / 0.09)
        r_wb7 = 2.0 * float(np.mean(0.7 * narrow + 0.3 * wide))

        # 6. Limb segment direction cosine (w=1.0)
        ref_seg = ref_pos[self._limb_dist_idx] - ref_pos[self._limb_prox_idx]
        rob_seg = rob_pos[self._limb_dist_idx] - rob_pos[self._limb_prox_idx]
        ref_seg_l = _quat_apply_inverse(np.broadcast_to(ref_anchor_quat, (4, 4)), ref_seg)
        rob_seg_l = _quat_apply_inverse(np.broadcast_to(rob_anchor_quat, (4, 4)), rob_seg)
        ref_u = ref_seg_l / np.maximum(np.linalg.norm(ref_seg_l, axis=-1, keepdims=True), 1e-6)
        rob_u = rob_seg_l / np.maximum(np.linalg.norm(rob_seg_l, axis=-1, keepdims=True), 1e-6)
        cos = np.clip(np.sum(rob_u * ref_u, axis=-1), -1.0, 1.0)
        r_limb = float(np.mean(0.5 * (1.0 + cos)))

        # 7. Reference-aware joint position soft limit penalty (w=-10.0)
        q_cur = np.asarray(self.data.qpos[7:36], dtype=np.float32)
        q_ref_sdk = clip.joint_pos[local_frame]
        low_floor = np.minimum(self._jnt_low_sdk + 0.02, self._soft_low_sdk)
        high_ceil = np.maximum(self._jnt_high_sdk - 0.02, self._soft_high_sdk)
        low_eff = np.minimum(self._soft_low_sdk, np.maximum(low_floor, q_ref_sdk - 0.03))
        high_eff = np.maximum(self._soft_high_sdk, np.minimum(high_ceil, q_ref_sdk + 0.03))
        jnt_viol = float(np.sum(np.maximum(low_eff - q_cur, 0.0) + np.maximum(q_cur - high_eff, 0.0)))
        r_jnt_lim = -10.0 * jnt_viol

        # 8. Residual action rate & acceleration penalties (w=-0.02, -0.025)
        rate_sq = float(np.sum((residual - prev_residual) ** 2))
        r_act_rate = -0.02 * rate_sq
        if acc_steps >= 2:
            acc = residual - 2.0 * prev_residual + prev2_residual
            r_act_acc = -0.025 * float(np.sum(acc * acc))
        else:
            r_act_acc = 0.0

        total_rate = (
            r_root_pos
            + r_root_ori
            + r_root_vel_xy
            + r_body_pos
            + r_body_ori
            + r_body_lin
            + r_body_ang
            + r_wb7
            + r_limb
            + r_jnt_lim
            + r_act_rate
            + r_act_acc
        )
        return float(total_rate * self._control_dt)

    # ------------------------------------------------------------------
    # CpuRolloutAdapter Protocol Methods
    # ------------------------------------------------------------------

    def _resolve_snapshot_clip(
        self, snapshot: TaskStateSnapshot
    ) -> tuple[ClipMotionData, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        p = snapshot.state_payload
        if "ref_packets" in p and p["ref_packets"] is not None:
            valid_frames = p.get("ref_valid_frames")
            if valid_frames is None and "global_frame" in p and "clip_end_frame" in p:
                valid_frames = max(1, int(p["clip_end_frame"]) - int(p["global_frame"]) + 1)
            clip = clip_from_ref_packets(
                p["ref_packets"],
                clip_id=snapshot.task_id,
                valid_frames=None if valid_frames is None else int(valid_frames),
                fps=int(p.get("fps", 50)),
            )
            local_frame = 0
        else:
            if self.library is None:
                raise RuntimeError(
                    "G1TrackingCpuAdapter initialized without manifest_path requires "
                    "self-contained 'ref_packets' inside TaskStateSnapshot.state_payload"
                )
            if "clip_idx" in p and "local_frame" in p:
                clip_idx = int(p["clip_idx"])
                local_frame = int(p["local_frame"])
            elif "global_frame" in p:
                clip_idx, local_frame = self.library.global_frame_to_clip(int(p["global_frame"]))
            else:
                raise KeyError(
                    "G1 snapshot state_payload must specify ref_packets, "
                    "(clip_idx, local_frame), or global_frame"
                )
            clip = self.library.get_clip(clip_idx)
            local_frame = max(0, min(local_frame, clip.num_frames - 1))
        qpos = np.asarray(p["qpos"], dtype=np.float64)
        qvel = np.asarray(p["qvel"], dtype=np.float64)
        prev_res = np.asarray(p.get("prev_residual", np.zeros(29, dtype=np.float32)), dtype=np.float32)
        prev2_res = np.asarray(p.get("prev2_residual", np.zeros(29, dtype=np.float32)), dtype=np.float32)
        acc_steps = int(p.get("acc_steps", 0))
        return clip, local_frame, qpos, qvel, prev_res, prev2_res, acc_steps

    def rollout_policy(
        self,
        snapshot: TaskStateSnapshot,
        policy_fn: PolicyFn,
        horizon: int,
    ) -> PolicyRolloutResult:
        """Roll out ``policy_fn(obs_1749) -> norm_action`` from ``snapshot`` for up to ``horizon`` steps."""
        h = int(horizon)
        clip, start_lf, qpos0, qvel0, prev_res0, prev2_res0, acc_steps0 = (
            self._resolve_snapshot_clip(snapshot)
        )
        self._restore_sim_state(qpos0, qvel0)

        hist = _ObsHistoryState()
        if snapshot.obs is not None and snapshot.obs.size == ACTOR_OBS_DIM:
            hist.load_from_obs_1749(snapshot.obs)
            obs = np.asarray(snapshot.obs, dtype=np.float32).copy()
        else:
            terms = self.build_obs_frame_terms(
                clip=clip, local_frame=start_lf, last_u_clipped_policy=np.zeros(29, dtype=np.float32)
            )
            hist.backfill(*terms[:6])
            obs = hist.assemble(terms[6], terms[7])

        actions_out = np.zeros((h, SONIC_ACTION_DIM), dtype=np.float32)
        total_return = 0.0
        survival = 0
        terminated = False
        completed = False
        prev_res = prev_res0.copy()
        prev2_res = prev2_res0.copy()
        acc_steps = acc_steps0
        last_frame = clip.num_frames - 1

        for step in range(h):
            lf = min(start_lf + step, last_frame)
            next_lf = min(lf + 1, last_frame)

            norm_a = np.clip(
                np.asarray(policy_fn(obs), dtype=np.float32).reshape(SONIC_ACTION_DIM),
                -1.0,
                1.0,
            )
            actions_out[step] = norm_a

            q_target_sdk, u_clipped, res = decode_g1_normalized_action(
                norm_a,
                params=self.decoder_params,
                default_joint_pos_sdk=self.default_joint_pos_sdk,
                default_joint_pos_policy=self.default_joint_pos_policy,
                q_ref_policy=clip.joint_pos_policy[lf],
                dq_ref_next_policy=clip.joint_vel_policy[next_lf],
                q_rel_newest_policy=obs[SLICE_JOINT_POS_NEWEST],
            )
            self.data.ctrl[:] = q_target_sdk
            for _ in range(self.substeps):
                mujoco.mj_step(self.model, self.data)

            rob_pos, rob_quat, rob_lin, rob_ang = self._read_tracked_body_state()
            step_rew = self._compute_step_reward(
                clip, lf, rob_pos, rob_quat, rob_lin, rob_ang, res, prev_res, prev2_res, acc_steps
            )
            prev2_res = prev_res
            prev_res = res
            acc_steps = min(acc_steps + 1, 2)

            total_return += step_rew
            survival += 1

            if self._check_terminated(clip, lf, rob_pos, rob_quat):
                terminated = True
                break
            if lf >= last_frame:
                completed = True
                break

            terms = self.build_obs_frame_terms(
                clip=clip, local_frame=next_lf, last_u_clipped_policy=u_clipped
            )
            hist.push(*terms[:6])
            obs = hist.assemble(terms[6], terms[7])

        return PolicyRolloutResult(
            actions=actions_out,
            total_return=float(total_return),
            survival_steps=int(survival),
            terminated=bool(terminated),
            completed=bool(completed),
            final_obs=obs,
            physics_steps=int(survival),
        )

    def rollout_batch(
        self,
        snapshot: TaskStateSnapshot,
        action_seqs: np.ndarray,
    ) -> BatchRolloutResult:
        """Evaluate ``K`` candidate action sequences of shape ``(K, H, 29)`` in pure CPU MuJoCo."""
        seqs = np.asarray(action_seqs, dtype=np.float32)
        if seqs.ndim != 3 or seqs.shape[2] != SONIC_ACTION_DIM:
            raise ValueError(
                f"Expected action_seqs shape (K, H, {SONIC_ACTION_DIM}), got {seqs.shape}"
            )
        k_count, horizon, _ = seqs.shape
        clip, start_lf, qpos0, qvel0, prev_res0, prev2_res0, acc_steps0 = (
            self._resolve_snapshot_clip(snapshot)
        )
        last_frame = clip.num_frames - 1

        returns = np.zeros(k_count, dtype=np.float64)
        survivals = np.zeros(k_count, dtype=np.int32)
        dones = np.zeros(k_count, dtype=np.bool_)
        completed = np.zeros(k_count, dtype=np.bool_)
        final_obs = (
            np.zeros((k_count, ACTOR_OBS_DIM), dtype=np.float32)
            if self.compute_final_obs
            else None
        )
        need_gate_q = self.decoder_params.normalized_action_gain_max_gate == "tracking_error"
        total_phys = 0

        for k in range(k_count):
            self._restore_sim_state(qpos0, qvel0)
            prev_res = prev_res0.copy()
            prev2_res = prev2_res0.copy()
            acc_steps = acc_steps0
            ret_k = 0.0
            surv_k = 0
            done_k = False
            comp_k = False

            hist: _ObsHistoryState | None = None
            if self.compute_final_obs:
                hist = _ObsHistoryState()
                if snapshot.obs is not None and snapshot.obs.size == ACTOR_OBS_DIM:
                    hist.load_from_obs_1749(snapshot.obs)
                else:
                    terms0 = self.build_obs_frame_terms(
                        clip=clip,
                        local_frame=start_lf,
                        last_u_clipped_policy=np.zeros(29, dtype=np.float32),
                    )
                    hist.backfill(*terms0[:6])

            for step in range(horizon):
                lf = min(start_lf + step, last_frame)
                next_lf = min(lf + 1, last_frame)
                q_rel_pol = (
                    (np.asarray(self.data.qpos[7:36], dtype=np.float32) - self.default_joint_pos_sdk)[
                        POLICY_TO_JOINT_ARR
                    ]
                    if need_gate_q
                    else None
                )
                q_target_sdk, u_clipped, res = decode_g1_normalized_action(
                    seqs[k, step],
                    params=self.decoder_params,
                    default_joint_pos_sdk=self.default_joint_pos_sdk,
                    default_joint_pos_policy=self.default_joint_pos_policy,
                    q_ref_policy=clip.joint_pos_policy[lf],
                    dq_ref_next_policy=clip.joint_vel_policy[next_lf],
                    q_rel_newest_policy=q_rel_pol,
                )
                self.data.ctrl[:] = q_target_sdk
                for _ in range(self.substeps):
                    mujoco.mj_step(self.model, self.data)

                rob_pos, rob_quat, rob_lin, rob_ang = self._read_tracked_body_state()
                ret_k += self._compute_step_reward(
                    clip, lf, rob_pos, rob_quat, rob_lin, rob_ang, res, prev_res, prev2_res, acc_steps
                )
                prev2_res = prev_res
                prev_res = res
                acc_steps = min(acc_steps + 1, 2)
                surv_k += 1

                if hist is not None:
                    terms = self.build_obs_frame_terms(
                        clip=clip, local_frame=next_lf, last_u_clipped_policy=u_clipped
                    )
                    hist.push(*terms[:6])

                if self._check_terminated(clip, lf, rob_pos, rob_quat):
                    done_k = True
                    break
                if lf >= last_frame:
                    comp_k = True
                    break

            returns[k] = ret_k
            survivals[k] = surv_k
            dones[k] = done_k
            completed[k] = comp_k
            total_phys += surv_k
            if final_obs is not None and hist is not None:
                end_lf = min(start_lf + surv_k, last_frame)
                terms_end = self.build_obs_frame_terms(
                    clip=clip,
                    local_frame=end_lf,
                    last_u_clipped_policy=np.zeros(29, dtype=np.float32),
                )
                final_obs[k] = hist.assemble(terms_end[6], terms_end[7])

        return BatchRolloutResult(
            returns=returns,
            survival_steps=survivals,
            done_flags=dones,
            final_obs=final_obs,
            completed_flags=completed,
            physics_steps=total_phys,
        )

    def rollout_action_seq_then_policy(
        self,
        snapshot: TaskStateSnapshot,
        action_seq: np.ndarray,
        policy_fn: PolicyFn,
        *,
        max_total_steps: int | None = None,
    ) -> dict[str, Any]:
        """Execute ``action_seq[0:H]`` followed by closed-loop ``policy_fn`` until clip end or failure.

        Useful for Benchmark 0A full-clip rescue verification in CPU MuJoCo.
        """
        seq = np.asarray(action_seq, dtype=np.float32)
        h = int(seq.shape[0])
        clip, start_lf, qpos0, qvel0, prev_res0, prev2_res0, acc_steps0 = (
            self._resolve_snapshot_clip(snapshot)
        )
        self._restore_sim_state(qpos0, qvel0)
        last_frame = clip.num_frames - 1
        remaining = max(1, clip.num_frames - start_lf)
        limit = remaining if max_total_steps is None else min(int(max_total_steps), remaining)

        hist = _ObsHistoryState()
        if snapshot.obs is not None and snapshot.obs.size == ACTOR_OBS_DIM:
            hist.load_from_obs_1749(snapshot.obs)
            obs = np.asarray(snapshot.obs, dtype=np.float32).copy()
        else:
            terms = self.build_obs_frame_terms(
                clip=clip, local_frame=start_lf, last_u_clipped_policy=np.zeros(29, dtype=np.float32)
            )
            hist.backfill(*terms[:6])
            obs = hist.assemble(terms[6], terms[7])

        total_return = 0.0
        survival = 0
        terminated = False
        completed = False
        prev_res = prev_res0.copy()
        prev2_res = prev2_res0.copy()
        acc_steps = acc_steps0

        for step in range(limit):
            lf = min(start_lf + step, last_frame)
            next_lf = min(lf + 1, last_frame)
            if step < h:
                norm_a = np.clip(seq[step], -1.0, 1.0)
            else:
                norm_a = np.clip(
                    np.asarray(policy_fn(obs), dtype=np.float32).reshape(SONIC_ACTION_DIM),
                    -1.0,
                    1.0,
                )
            q_target_sdk, u_clipped, res = decode_g1_normalized_action(
                norm_a,
                params=self.decoder_params,
                default_joint_pos_sdk=self.default_joint_pos_sdk,
                default_joint_pos_policy=self.default_joint_pos_policy,
                q_ref_policy=clip.joint_pos_policy[lf],
                dq_ref_next_policy=clip.joint_vel_policy[next_lf],
                q_rel_newest_policy=obs[SLICE_JOINT_POS_NEWEST],
            )
            self.data.ctrl[:] = q_target_sdk
            for _ in range(self.substeps):
                mujoco.mj_step(self.model, self.data)

            rob_pos, rob_quat, rob_lin, rob_ang = self._read_tracked_body_state()
            total_return += self._compute_step_reward(
                clip, lf, rob_pos, rob_quat, rob_lin, rob_ang, res, prev_res, prev2_res, acc_steps
            )
            prev2_res = prev_res
            prev_res = res
            acc_steps = min(acc_steps + 1, 2)
            survival += 1

            if self._check_terminated(clip, lf, rob_pos, rob_quat):
                terminated = True
                break
            if lf >= last_frame:
                completed = True
                break

            terms = self.build_obs_frame_terms(
                clip=clip, local_frame=next_lf, last_u_clipped_policy=u_clipped
            )
            hist.push(*terms[:6])
            obs = hist.assemble(terms[6], terms[7])

        return {
            "total_return": float(total_return),
            "survival_steps": int(survival),
            "terminated": bool(terminated),
            "completed": bool(completed),
            "remaining_frames": int(remaining),
        }


def make_g1_tracking_adapter(**kwargs: Any) -> G1TrackingCpuAdapter:
    """Top-level picklable factory for ``AsyncCpuToPool``."""
    return G1TrackingCpuAdapter(**kwargs)


__all__ = [
    "ACTOR_OBS_DIM",
    "ClipMotionData",
    "G1ActionDecoderParams",
    "G1TrackingCpuAdapter",
    "LazyCpuMotionLibrary",
    "OnnxCpuPolicyRunner",
    "REF_PACKET_WIDTH",
    "TorchCpuPolicyRunner",
    "clip_from_ref_packets",
    "compute_supermimic_goal_at_frame",
    "decode_g1_normalized_action",
    "make_g1_policy_runner",
    "make_g1_tracking_adapter",
]
