"""SONIC c374bae release 的失败率分档采样（全库常驻分支）。

公式来源：NVlabs/GR00T-WholeBodyControl, Apache-2.0,
gear_sonic/utils/motion_lib/motion_lib_base.py:2260-2858。
保留官方每 24 个控制步刷新概率的 rollout 时钟；不改变 SAC 更新频率。
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from unilab.tasks.motion_tracking.common.tensor_sampler import MotionSampler


class OfficialFailureDistribution:
    def __init__(
        self, lengths, *, device, bin_size=50, uniform_ratio=0.1, max_over_mean=200.0, backoff=200,
        excluded_clips=(),
    ):
        lengths = np.asarray(lengths, dtype=np.int64)
        if lengths.ndim != 1 or len(lengths) == 0 or np.any(lengths < 1):
            raise ValueError("Expected positive clip frame counts")
        if bin_size != 50 or uniform_ratio != 0.1 or max_over_mean != 200 or backoff != 200:
            raise ValueError("OfficialFailureDistribution requires standard sampling constants")
        self.device = torch.device(device)
        self.bin_size, self.uniform_ratio = bin_size, uniform_ratio
        self.max_over_mean, self.backoff = max_over_mean, backoff
        peers = (lengths + bin_size - 1) // bin_size
        clips = np.repeat(np.arange(len(lengths)), peers)
        bin_offsets = np.concatenate(([0], peers.cumsum()[:-1]))
        starts = (np.arange(peers.sum()) - bin_offsets[clips]) * bin_size
        ends = np.minimum(starts + bin_size, lengths[clips])
        clip_offsets = np.concatenate(([0], lengths.cumsum()[:-1]))
        excluded = np.asarray(sorted(excluded_clips), dtype=np.int64)
        if excluded.size and (excluded[0] < 0 or excluded[-1] >= len(lengths)):
            raise ValueError("Excluded clip outside library")
        keep = ~np.isin(clips, excluded)
        self.keep = torch.as_tensor(keep, device=device) if excluded.size else None
        self.kept_bins = int(keep.sum())
        self.bins = torch.as_tensor(np.stack([clips, starts, ends], 1), device=device)
        self.clip_offsets = torch.as_tensor(clip_offsets, device=device)
        self.bin_offsets = torch.as_tensor(bin_offsets, device=device)
        self.lengths = torch.as_tensor(lengths, device=device)
        self.bin_lengths = torch.as_tensor(ends - starts, device=device)
        self.weights = self.bin_lengths / self.bin_lengths.float().mean()
        self.weights /= torch.as_tensor(peers[clips], device=device)
        self.failures = torch.ones(len(clips), dtype=torch.float32, device=device)
        self.visits = torch.ones_like(self.failures)
        self._counts = torch.zeros(len(clips) + 1, dtype=torch.int64, device=device)
        self.probabilities = torch.empty_like(self.failures)
        self.balance, self.balance_mix = None, 0.0
        self.refresh()

    def set_balance(self, probabilities, mix):
        """Fixed per-bin distribution mixed in after failure sampling: ``(1 - mix) p + mix b``."""
        b = torch.as_tensor(probabilities, device=self.device).double()
        if b.shape != self.failures.shape or not torch.isfinite(b).all() or (b < 0).any() or b.sum() <= 0:
            raise ValueError("coverage balance needs one finite non-negative weight per bin")
        if not 0.0 < float(mix) <= 1.0:  # 1.0 selects the balanced distribution exclusively
            raise ValueError("coverage balance mix must be in (0, 1]")
        if self.keep is not None:
            b = b * self.keep
        self.balance, self.balance_mix = b / b.sum(), float(mix)
        self.refresh()

    def observe(self, global_frames, terminated):
        clips = torch.searchsorted(self.clip_offsets, global_frames.long(), right=True) - 1
        bins = self.bin_offsets[clips] + (global_frames - self.clip_offsets[clips]) // self.bin_size
        self._counts.zero_()
        self._counts.scatter_add_(0, bins, torch.ones_like(bins))
        self.visits += self._counts[:-1] / self.bin_lengths
        self._counts.zero_()
        failed_bins = torch.where(terminated, bins, len(self.failures))
        self._counts.scatter_add_(0, failed_bins, torch.ones_like(bins))
        self.failures += self._counts[:-1]

    def refresh(self):
        # 官方先做 float32 除法再转 double；混合之后乘档长/同片段档数。
        rates = (self.failures / self.visits).double()
        if self.keep is None:
            rates = torch.minimum(rates, rates.mean() * self.max_over_mean).clamp_min(0.0)
            p = rates / rates.sum() * (1 - self.uniform_ratio) + self.uniform_ratio / len(rates)
        else:
            # 排除档退出 rate、均值和均匀项的分母，等价于在缩小后的库上计算。
            rates = rates * self.keep
            rates = torch.minimum(
                rates, rates.sum() / self.kept_bins * self.max_over_mean
            ).clamp_min(0.0)
            p = rates / rates.sum() * (1 - self.uniform_ratio)
            p += self.keep.double() * (self.uniform_ratio / self.kept_bins)
        p *= self.weights
        p /= p.sum()
        if self.balance is not None:
            p = p * (1 - self.balance_mix) + self.balance * self.balance_mix
        self.probabilities.copy_(p.float())

    def clip_probabilities(self):
        result = torch.zeros(len(self.lengths), dtype=torch.float32, device=self.device)
        result.scatter_add_(0, self.bins[:, 0], self.probabilities)
        return result / result.sum()

    def sample(self, n, generator):
        indices = torch.multinomial(self.probabilities, n, replacement=True, generator=generator)
        bins = self.bins[indices]
        frames = (
            torch.rand(n, device=self.device, generator=generator) * (bins[:, 2] - bins[:, 1])
        ).floor().long() + bins[:, 1]
        frames = (
            frames - torch.randint(self.backoff, (n,), device=self.device, generator=generator)
        ).clamp_min(0)
        return bins[:, 0], frames



COVERAGE_Z_STEP, COVERAGE_V_STEP, COVERAGE_CELLS = 0.1, 0.5, 11
# Pelvis tilt (angle between the reference pelvis z axis and world up, i.e. gravity projected in
# the pelvis frame) in degrees; levels upright < 25 <= leaning < 50 <= bent / kneeling < 75 <= lying.
COVERAGE_TILT_EDGES_DEG = (25.0, 50.0, 75.0)


def coverage_balance(dist, anchor_z, anchor_vxy, chunk=1 << 22, anchor_tilt=None):
    """Per-bin square-root inverse-frequency weights over a (mean anchor height, peak planar anchor
    speed) grid; 0.1 m x 0.5 m/s cells, 11 x 11 (the last row / column open-ended).

    ``anchor_z`` / ``anchor_vxy``: per global frame (same frame order as ``dist.clip_offsets``). Each bin gets
    ``frames / sqrt(frames in its cell)``, so a cell's total mass scales with the square root of its frame count
    (Mahajan et al. 2018). Returns (probabilities, bin mean z, bin peak speed).

    ``anchor_tilt`` (optional): per-frame pelvis tilt in degrees; adds a third grid axis on the bin
    mean tilt with levels COVERAGE_TILT_EDGES_DEG (11 x 11 x 4 cells). None keeps the 11 x 11 grid bit-for-bit."""
    n = int(dist.lengths.sum())
    if anchor_z.shape != (n,) or anchor_vxy.shape != (n,):
        raise ValueError("coverage balance needs one anchor height and speed per library frame")
    if anchor_tilt is not None and anchor_tilt.shape != (n,):
        raise ValueError("coverage balance needs one anchor tilt per library frame")
    nb, dev = len(dist.failures), dist.device
    zsum = torch.zeros(nb, dtype=torch.float64, device=dev)
    tsum = None if anchor_tilt is None else torch.zeros(nb, dtype=torch.float64, device=dev)
    vmax = torch.zeros(nb, dtype=torch.float32, device=dev)
    for s in range(0, n, chunk):
        f = torch.arange(s, min(n, s + chunk), device=dev)
        clips = torch.searchsorted(dist.clip_offsets, f, right=True) - 1
        bins = dist.bin_offsets[clips] + (f - dist.clip_offsets[clips]) // dist.bin_size
        zsum.scatter_add_(0, bins, anchor_z[s:s + len(f)].to(dev).double())
        vmax.scatter_reduce_(0, bins, anchor_vxy[s:s + len(f)].to(dev).float(), "amax", include_self=True)
        if tsum is not None:
            tsum.scatter_add_(0, bins, anchor_tilt[s:s + len(f)].to(dev).double())
    zmean = (zsum / dist.bin_lengths).float()
    zc = (zmean / COVERAGE_Z_STEP).floor().clamp(0, COVERAGE_CELLS - 1).long()
    vc = (vmax / COVERAGE_V_STEP).floor().clamp(0, COVERAGE_CELLS - 1).long()
    cell = zc * COVERAGE_CELLS + vc
    ncell = COVERAGE_CELLS ** 2
    if tsum is not None:
        edges = torch.tensor(COVERAGE_TILT_EDGES_DEG, dtype=torch.float32, device=dev)
        tc = torch.bucketize((tsum / dist.bin_lengths).float(), edges, right=True)
        cell = cell * (len(COVERAGE_TILT_EDGES_DEG) + 1) + tc
        ncell *= len(COVERAGE_TILT_EDGES_DEG) + 1
    frames = dist.bin_lengths.double()
    if dist.keep is not None:
        frames = frames * dist.keep
    count = torch.zeros(ncell, dtype=torch.float64, device=dev).scatter_add_(0, cell, frames)
    w = frames / count[cell].clamp_min(1).sqrt()
    return w / w.sum(), zmean, vmax


def coverage_shares(p, zmean, vmax, frames):
    """Probability mass and frame share of low-posture (z < 0.5 m) and fast (peak >= 2 m/s) bins."""
    p = p.double(); f = frames.double() / frames.sum()
    low, fast = zmean < 0.5, vmax >= 2.0
    return {"p_low": float(p[low].sum()), "p_fast": float(p[fast].sum()),
            "frames_low": float(f[low].sum()), "frames_fast": float(f[fast].sum())}

def coverage_tilt(table_quat_wxyz):
    """Pelvis tilt in degrees from (N, 4) wxyz world quaternions: acos of the world-up component of
    the body z axis, 1 - 2 (x^2 + y^2) (= minus the z component of gravity projected into the body frame)."""
    q = torch.nn.functional.normalize(table_quat_wxyz.float(), dim=-1)
    up = 1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2)
    return torch.rad2deg(torch.acos(up.clamp(-1.0, 1.0)))


def coverage_tilt_shares(p, tilt_mean, frames):
    """Probability mass and frame share per tilt level (bin mean tilt)."""
    edges = torch.tensor(COVERAGE_TILT_EDGES_DEG, dtype=torch.float32, device=tilt_mean.device)
    lv = torch.bucketize(tilt_mean.float(), edges, right=True)
    p = p.double(); f = frames.double() / frames.sum()
    k = len(COVERAGE_TILT_EDGES_DEG) + 1
    return {"p_tilt": [float(p[lv == i].sum()) for i in range(k)], "frames_tilt": [float(f[lv == i].sum()) for i in range(k)]}

class OfficialMotionSampler(MotionSampler):
    """沿用框架的帧推进/clip 边界，仅替换统计与 reset 抽样。"""

    # masked_autoreset: sample every row and merge through the mask, with no
    # host read of the reset mask (the selected-row path compacts rows).
    fixed_shape: bool = False

    def __init__(self, **kwargs):
        lengths = kwargs["clip_end_frames"].cpu().numpy() - kwargs["clip_offsets"].cpu().numpy() + 1
        exclusion = os.environ.get("FLASHMIMIC_TRAINING_EXCLUDED_CLIPS_FILE")
        excluded = json.loads(Path(exclusion).read_text())["clips"] if exclusion else ()
        self.official = OfficialFailureDistribution(
            lengths, device=kwargs["device"], excluded_clips=excluded
        )
        self._exclusion_log = None
        if exclusion:
            # ScaleDiagnostics must create its own root, so this log stays outside it.
            self._exclusion_log = Path(os.environ["FLASHMIMIC_TRAINING_EXCLUSION_LOG"])
            self._exclusion_log.parent.mkdir(parents=True, exist_ok=True)
        kwargs.update(mode="mixed", bin_count=len(self.official.failures))
        super().__init__(**kwargs)
        self._official_steps = 0
        self._publish_sampling_metrics(self.official.probabilities)
        if self._exclusion_log is not None:
            self._write_exclusion_hits()

    @property
    def bin_failed_count(self):
        return self.official.failures

    #: Optional per-cell Q-disagreement reweighting hook; None = off.
    q_disagreement = None

    def update_failure_stats(self, terminated):
        qd = self.q_disagreement
        if qd is not None:
            # current_frames is the frame this step's transition started from (advanced after this call).
            qd.publish(self.current_frames)
        self.official.observe(self.current_frames, terminated)
        self._official_steps += 1
        if qd is not None and self._official_steps % 240 == 0:
            qd.poll()
        if self._official_steps % 24 == 0:
            self.official.refresh()
            self._publish_sampling_metrics(self.official.probabilities)
        if self._exclusion_log is not None and self._official_steps % 24000 == 0:
            self._write_exclusion_hits()

    def _write_exclusion_hits(self):
        drop = ~self.official.keep
        row = {
            "official_steps": self._official_steps,
            "excluded_bins": int(drop.sum()),
            "kept_bins": self.official.kept_bins,
            "excluded_visits_above_prior": float((self.official.visits[drop] - 1).sum()),
            "excluded_failures_above_prior": float((self.official.failures[drop] - 1).sum()),
            "excluded_probability_sum": float(self.official.probabilities[drop].sum()),
        }
        with self._exclusion_log.open("a") as f:
            f.write(json.dumps(row) + "\n")

    def sample_frames(self, reset_mask, torch_rng):
        if (
            torch_rng is None
            or reset_mask.shape != (self.num_envs,)
            or reset_mask.dtype != torch.bool
            or reset_mask.device != self.device
        ):
            raise ValueError("Official sampler requires a device reset mask and Manager generator")
        started = time.perf_counter()
        if self.fixed_shape:
            self.diagnostics.record_reset_dispatch()
            clips, local = self.official.sample(self.num_envs, torch_rng)
            frames = (self.official.clip_offsets[clips] + local).int()
            self.current_frames.copy_(torch.where(reset_mask, frames, self.current_frames))
            self.current_clip_end_frames.copy_(
                torch.where(
                    reset_mask, self._clip_end_frames[clips], self.current_clip_end_frames
                )
            )
            self.last_reset_dispatch_ms = (time.perf_counter() - started) * 1000
            return self.current_frames
        rows = reset_mask.nonzero().flatten()
        if rows.numel():
            self.diagnostics.record_reset_dispatch()
            clips, local = self.official.sample(rows.numel(), torch_rng)
            frames = (self.official.clip_offsets[clips] + local).int()
            self.current_frames[rows] = frames
            self.current_clip_end_frames[rows] = self._clip_end_frames[clips]
        self.last_reset_dispatch_ms = (time.perf_counter() - started) * 1000
        return self.current_frames
