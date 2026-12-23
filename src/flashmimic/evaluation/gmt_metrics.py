"""Standardized GMT motion-tracking evaluation metrics over 14 tracked bodies.

Inputs are synchronized world-frame robot and reference poses (positions in
meters and 3x3 rotation matrices) ordered by ``BODY_NAMES``. Callers align
step ``k`` after reset against reference frame ``k`` (``k = 1..L-1``); frame 0
initializes finite-difference velocity/acceleration tracking only.
"""

from __future__ import annotations

import math

import numpy as np
import torch

BODY_NAMES = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)
PELVIS, TORSO = 0, 7
FM_BODIES = tuple(i for i in range(14) if i != TORSO)
WRISTS, ANKLES = (10, 13), (3, 6)
PCK_M = 0.05
UNIFIED_HEIGHT_M, UNIFIED_TILT = 0.25, 0.8
SUM_FIELDS = (
    "fm_d2", "fm_d", "fm_pck", "mpjpe_l", "mpjpe_g", "root_drift", "root_dz",
    "evel", "eacc",
)  # fmt: skip
GMT_SUMMARY_KEYS = (
    "mpjpe_l_mm",
    "mpjpe_g_mm",
    "fm_mpjpe_mm",
    "fm_rmse_mm",
    "pck50_pct",
    "bodyori_deg",
    "root_drift_mean_mm",
    "wrist_pos_mm",
    "ankle_pos_mm",
    "evel_mm_per_frame",
    "eacc_mm_per_frame2",
)


def quat_wxyz_to_mat(q: torch.Tensor) -> torch.Tensor:
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ),
        -1,
    ).reshape(*q.shape[:-1], 3, 3)  # fmt: skip


def geodesic(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Rotation-matrix geodesic angle in radians using atan2 for small-angle accuracy."""
    m = a.transpose(-1, -2) @ b
    trace = m.diagonal(dim1=-2, dim2=-1).sum(-1)
    vee = torch.stack(
        (m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]), -1
    )
    return torch.atan2(vee.norm(dim=-1), trace - 1)


def unified_failure(sim_p, sim_R, ref_p, ref_R):
    """Unified SuperMimic criterion: pelvis |dz| > 0.25 m or |dR22| > 0.8 (strictly greater)."""
    height = (ref_p[:, PELVIS, 2] - sim_p[:, PELVIS, 2]).abs()
    tilt = (ref_R[:, PELVIS, 2, 2] - sim_R[:, PELVIS, 2, 2]).abs()
    return (height > UNIFIED_HEIGHT_M) | (tilt > UNIFIED_TILT)


class GMTAccumulator:
    """Per-clip float64 GMT metric accumulator indexed by global clip index."""

    def __init__(self, num_clips: int, device):
        f64 = dict(device=device, dtype=torch.float64)
        self.device = device
        self.frames = torch.zeros(num_clips, dtype=torch.int64, device=device)
        self.n_acc = torch.zeros_like(self.frames)
        self.sums = {name: torch.zeros(num_clips, **f64) for name in SUM_FIELDS}
        self.body_pos = torch.zeros((num_clips, 14), **f64)
        self.body_ori = torch.zeros((num_clips, 14), **f64)
        self.drift_max = torch.zeros(num_clips, **f64)
        self.drift_last = torch.zeros(num_clips, **f64)
        self.failed = torch.zeros(num_clips, dtype=torch.bool, device=device)
        self.fail_frame = torch.full((num_clips,), -1, dtype=torch.int64, device=device)
        # Finite-difference history: previous and two-frames-ago world positions.
        self.prev = torch.zeros((num_clips, 2, 14, 3), **f64)
        self.prev2 = torch.zeros_like(self.prev)
        self.max_start_error = 0.0

    def start(self, clips, sim_p, sim_R, ref_p, ref_R):
        """Record frame-0 reset poses and return max position/orientation error for sanity checks."""
        clips = clips.to(self.device)
        sim_p, ref_p = sim_p.double(), ref_p.double()
        self.prev[clips, 0], self.prev[clips, 1] = sim_p, ref_p
        pos = (sim_p - ref_p).norm(dim=-1).max().item() if len(clips) else 0.0
        ori = geodesic(ref_R.double(), sim_R.double()).max().item() if len(clips) else 0.0
        self.max_start_error = max(self.max_start_error, pos)
        return pos, ori

    def update(self, clips, sim_p, sim_R, ref_p, ref_R):
        """Accumulate one frame and return the unified failure mask (frame counted before termination)."""
        clips = clips.to(self.device)
        if clips.numel() == 0:
            return torch.zeros(0, dtype=torch.bool, device=self.device)
        sim_p, sim_R = sim_p.double(), sim_R.double()
        ref_p, ref_R = ref_p.double(), ref_R.double()
        s = self.sums
        # Torso-anchored, yaw-only aligned local error over 13 non-torso bodies.
        m = sim_R[:, TORSO] @ ref_R[:, TORSO].transpose(-1, -2)
        yaw = torch.atan2(m[:, 1, 0], m[:, 0, 0])
        c, si = yaw.cos(), yaw.sin()
        rz = torch.zeros_like(m)
        rz[:, 0, 0], rz[:, 0, 1], rz[:, 1, 0], rz[:, 1, 1], rz[:, 2, 2] = c, -si, si, c, 1
        local = ref_p - ref_p[:, TORSO : TORSO + 1]
        aligned = sim_p[:, TORSO : TORSO + 1] + (rz[:, None] @ local[..., None])[..., 0]
        d = (sim_p - aligned).norm(dim=-1)[:, FM_BODIES]
        s["fm_d2"][clips] += (d * d).sum(-1)
        s["fm_d"][clips] += d.sum(-1)
        s["fm_pck"][clips] += (d <= PCK_M).double().sum(-1)
        # Pelvis-relative MPJPE-L and world-frame MPJPE-G averaged over all 14 bodies.
        rel = (sim_p - sim_p[:, :1]) - (ref_p - ref_p[:, :1])
        s["mpjpe_l"][clips] += rel.norm(dim=-1).mean(-1)
        body = (sim_p - ref_p).norm(dim=-1)
        ori = geodesic(ref_R, sim_R)
        s["mpjpe_g"][clips] += body.mean(-1)
        self.body_pos[clips] += body
        self.body_ori[clips] += ori
        drift = body[:, PELVIS]
        s["root_drift"][clips] += drift
        self.drift_max[clips] = torch.maximum(self.drift_max[clips], drift)
        self.drift_last[clips] = drift
        s["root_dz"][clips] += (sim_p[:, PELVIS, 2] - ref_p[:, PELVIS, 2]).abs()
        # World-frame velocity/acceleration finite-difference errors averaged over bodies (m/frame, m/frame^2).
        prev, prev2 = self.prev[clips], self.prev2[clips]
        vel_sim, vel_ref = sim_p - prev[:, 0], ref_p - prev[:, 1]
        s["evel"][clips] += (vel_sim - vel_ref).norm(dim=-1).mean(-1)
        frames = self.frames[clips]
        has_acc = frames >= 1
        acc = (vel_sim - (prev[:, 0] - prev2[:, 0])) - (vel_ref - (prev[:, 1] - prev2[:, 1]))
        s["eacc"][clips] += torch.where(has_acc, acc.norm(dim=-1).mean(-1), 0.0)
        self.n_acc[clips] += has_acc.long()
        self.prev2[clips] = prev
        self.prev[clips, 0], self.prev[clips, 1] = sim_p, ref_p
        self.frames[clips] += 1
        failed = unified_failure(sim_p, sim_R, ref_p, ref_R)
        new = failed & ~self.failed[clips]
        self.fail_frame[clips[new]] = self.frames[clips[new]]
        self.failed[clips] |= failed
        return failed

    def per_clip(self) -> dict[str, np.ndarray]:
        """Return per-clip means in mm, deg, and percent."""
        t = self.frames.double().clamp_min(1)
        s = {k: v / t for k, v in self.sums.items()}
        deg = 180 / math.pi
        bp, bo = self.body_pos / t[:, None] * 1000, self.body_ori / t[:, None] * deg
        out = {
            "frames": self.frames,
            "n_acc": self.n_acc,
            "failed_unified": self.failed,
            "fail_frame": self.fail_frame,
            "fm_rmse_mm": (s["fm_d2"] / len(FM_BODIES)).sqrt() * 1000,
            "fm_mpjpe_mm": s["fm_d"] / len(FM_BODIES) * 1000,
            "pck50_pct": s["fm_pck"] / len(FM_BODIES) * 100,
            "mpjpe_l_mm": s["mpjpe_l"] * 1000,
            "mpjpe_g_mm": s["mpjpe_g"] * 1000,
            "bodypos_mm": bp.mean(-1),
            "bodyori_deg": bo.mean(-1),
            "root_drift_mean_mm": s["root_drift"] * 1000,
            "root_drift_max_mm": self.drift_max * 1000,
            "root_drift_last_mm": self.drift_last * 1000,
            "root_dz_mm": s["root_dz"] * 1000,
            "root_ori_deg": bo[:, PELVIS],
            "wrist_pos_mm": bp[:, list(WRISTS)].mean(-1),
            "wrist_ori_deg": bo[:, list(WRISTS)].mean(-1),
            "ankle_pos_mm": bp[:, list(ANKLES)].mean(-1),
            "ankle_ori_deg": bo[:, list(ANKLES)].mean(-1),
            "evel_mm_per_frame": s["evel"] * 1000,
            "eacc_mm_per_frame2": self.sums["eacc"] / self.n_acc.double().clamp_min(1) * 1000,
        }
        for i, name in enumerate(BODY_NAMES):
            out[f"pos_mm.{name}"] = bp[:, i]
            out[f"ori_deg.{name}"] = bo[:, i]
        return {k: v.cpu().numpy() for k, v in out.items()}

    def macro_summary(self, per_clip_metrics: dict[str, np.ndarray] | None = None) -> dict[str, float]:
        """Unweighted macro mean across clips for all summary GMT metrics."""
        metrics = self.per_clip() if per_clip_metrics is None else per_clip_metrics
        return {key: round(float(metrics[key].mean()), 4) for key in GMT_SUMMARY_KEYS}

    def micro_summary(self) -> dict[str, float]:
        """Frame-weighted micro mean across all evaluated frames."""
        total_frames = float(max(int(self.frames.sum().item()), 1))
        total_acc = float(max(int(self.n_acc.sum().item()), 1))
        deg = 180.0 / math.pi
        fm_denom = total_frames * float(len(FM_BODIES))
        out = {
            "mpjpe_l_mm": float(self.sums["mpjpe_l"].sum().item()) / total_frames * 1000.0,
            "mpjpe_g_mm": float(self.sums["mpjpe_g"].sum().item()) / total_frames * 1000.0,
            "fm_mpjpe_mm": float(self.sums["fm_d"].sum().item()) / fm_denom * 1000.0,
            "fm_rmse_mm": math.sqrt(float(self.sums["fm_d2"].sum().item()) / fm_denom) * 1000.0,
            "pck50_pct": float(self.sums["fm_pck"].sum().item()) / fm_denom * 100.0,
            "bodyori_deg": float(self.body_ori.sum().item()) / (total_frames * 14.0) * deg,
            "root_drift_mean_mm": float(self.sums["root_drift"].sum().item()) / total_frames * 1000.0,
            "wrist_pos_mm": float(self.body_pos[:, list(WRISTS)].sum().item())
            / (total_frames * float(len(WRISTS)))
            * 1000.0,
            "ankle_pos_mm": float(self.body_pos[:, list(ANKLES)].sum().item())
            / (total_frames * float(len(ANKLES)))
            * 1000.0,
            "evel_mm_per_frame": float(self.sums["evel"].sum().item()) / total_frames * 1000.0,
            "eacc_mm_per_frame2": float(self.sums["eacc"].sum().item()) / total_acc * 1000.0,
        }
        return {key: round(out[key], 4) for key in GMT_SUMMARY_KEYS}


def write_csv(path, names, columns: dict[str, np.ndarray], extra: dict[str, np.ndarray] | None = None):
    import csv

    columns = {**columns, **(extra or {})}
    keys = list(columns)
    with open(path, "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["name", *keys])
        for i, name in enumerate(names):
            row = []
            for key in keys:
                value = columns[key][i]
                row.append(f"{value:.6g}" if isinstance(value, (float, np.floating)) else int(value))
            writer.writerow([name, *row])


def selfcheck(device="cpu", seed=0) -> dict[str, float]:
    """Zero-error and identity self-check: identical reference yields zero error and bodypos == MPJPE-G."""
    g = torch.Generator().manual_seed(seed)
    n, steps = 6, 20
    p = torch.randn((steps, n, 14, 3), generator=g, dtype=torch.float64).cumsum(0) * 0.05
    q = torch.randn((steps, n, 14, 4), generator=g, dtype=torch.float64)
    r = quat_wxyz_to_mat(q)
    p[..., PELVIS, 2] += 0.8
    clips = torch.arange(n)
    acc = GMTAccumulator(n, device)
    acc.start(clips, p[0], r[0], p[0], r[0])
    for k in range(1, steps):
        acc.update(clips, p[k], r[k], p[k], r[k])
    zero = acc.per_clip()
    worst = max(
        float(np.abs(v).max())
        for key, v in zero.items()
        if key not in ("frames", "n_acc", "failed_unified", "fail_frame", "pck50_pct")
    )
    assert worst < 1e-6 and (zero["pck50_pct"] == 100).all() and not zero["failed_unified"].any()
    acc = GMTAccumulator(n, device)
    noisy = p + torch.randn(p.shape, generator=g, dtype=torch.float64) * 0.03
    acc.start(clips, p[0], r[0], p[0], r[0])
    for k in range(1, steps):
        acc.update(clips, noisy[k], r[k], p[k], r[k])
    out = acc.per_clip()
    identity = float(np.abs(out["bodypos_mm"] - out["mpjpe_g_mm"]).max())
    assert identity < 1e-9, identity
    # Pure translation drift leaves local MPJPE unchanged (0) while MPJPE-G equals drift norm.
    acc = GMTAccumulator(n, device)
    shift = torch.tensor([0.1, -0.2, 0.0], dtype=torch.float64)
    acc.start(clips, p[0], r[0], p[0], r[0])
    for k in range(1, steps):
        acc.update(clips, p[k] + shift, r[k], p[k], r[k])
    drift = acc.per_clip()
    assert float(np.abs(drift["fm_mpjpe_mm"]).max()) < 1e-6
    assert float(np.abs(drift["mpjpe_l_mm"]).max()) < 1e-6
    assert float(np.abs(drift["mpjpe_g_mm"] - shift.norm().item() * 1000).max()) < 1e-6
    return {"zero_max": worst, "bodypos_vs_mpjpe_g_max": identity}


if __name__ == "__main__":
    print(selfcheck())
