"""One row per control frame. Exclusive clip ends. MuJoCo wxyz everywhere."""

import hashlib
import json
from pathlib import Path

import numpy as np

BODIES = (
    "pelvis left_hip_roll_link left_knee_link left_ankle_roll_link "
    "right_hip_roll_link right_knee_link right_ankle_roll_link torso_link "
    "left_shoulder_roll_link left_elbow_link left_wrist_yaw_link "
    "right_shoulder_roll_link right_elbow_link right_wrist_yaw_link"
).split()
ORDER = [
    0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23,
    5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28,
]
# 14 x (xyz wxyz v omega), q, dq
WIDTH = 240


def pack(fields):
    body = np.concatenate(
        [fields["body_" + k + "_w"] for k in ("pos", "quat", "lin_vel", "ang_vel")], axis=-1
    )
    if body.shape[1:] != (14, 13):
        raise ValueError(body.shape)
    return np.concatenate(
        (body.reshape(len(body), 182), fields["joint_pos"], fields["joint_vel"]), axis=-1
    )


def sources(seed, native):
    receipt = json.loads((seed / "receipt.json").read_text())
    manifest = native / "data-official-store-v1/manifest.json"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != receipt["source_manifest_sha256"]:
        raise ValueError("manifest")
    store = native / "data-official-mmap-v1"
    meta = json.loads((store / "metadata.json").read_text())
    if meta["effective_body_order"] != BODIES or meta["effective_joint_order"] != json.loads(
        (seed / "joint_names.json").read_text()
    ):
        raise ValueError("order")
    lengths = np.array([x["num_frames"] for x in json.loads(manifest.read_text())["clips"]])
    ids = np.array(json.loads((seed / "source_clip_index.json").read_text()))
    ends = np.load(seed / "motion_ends.npy")
    np.testing.assert_array_equal(
        np.delete(np.arange(len(lengths)), receipt["excluded_clips"]), ids
    )
    np.testing.assert_array_equal(ends, lengths[ids].cumsum())
    if len(ends) != 129780 or receipt["fps"] != 50 or ends[-1] != 47521707:
        raise ValueError("BONES identity")
    shifts = (lengths.cumsum()[ids] - ends).astype(np.int64)
    arrays = {
        k: np.load(store / "arrays" / (k + ".npy"), mmap_mode="r")
        for k in (
            "body_pos_w",
            "body_quat_w",
            "body_lin_vel_w",
            "body_ang_vel_w",
            "joint_pos",
            "joint_vel",
        )
    }
    return arrays, ends, shifts


def bones(path, seed, native, create=False):
    arrays, ends, shifts = sources(Path(seed), Path(native))
    path = Path(path)
    if create:
        tmp = path.with_suffix(".partial.npy")
        if path.exists() or tmp.exists():
            raise FileExistsError(path)
        out = np.lib.format.open_memmap(tmp, "w+", np.float32, (int(ends[-1]), WIDTH))
        start = 0
        for i in np.r_[np.flatnonzero(np.diff(shifts)), len(ends) - 1]:
            shift = shifts[i]
            for a in range(start, int(ends[i]), 65536):
                b = min(a + 65536, ends[i])
                out[a:b] = pack({k: v[a + shift : b + shift] for k, v in arrays.items()})
            start = int(ends[i])
        out.flush()
        del out
        tmp.rename(path)
    data = np.load(path, mmap_mode="r")
    if data.shape != (ends[-1], WIDTH) or data.dtype != np.float32:
        raise ValueError("packed layout")
    idx = np.unique(
        np.r_[
            0,
            ends[-1] - 1,
            ends[np.flatnonzero(np.diff(shifts))],
            np.random.default_rng(555).integers(ends[-1], size=128),
        ]
    )
    raw = idx + shifts[np.searchsorted(ends, idx, side="right")]
    expect = pack({k: v[raw] for k, v in arrays.items()})
    np.testing.assert_array_equal(data[idx].view("u4"), expect.view("u4"))
    for key, sl in zip(
        ("root_pos_w", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w", "joint_pos", "joint_vel"),
        (slice(3), slice(3, 7), slice(7, 10), slice(10, 13), slice(182, 211), slice(211, 240)),
        strict=True,
    ):
        source = np.load(Path(seed) / (key + ".npy"), mmap_mode="r")
        np.testing.assert_array_equal(data[idx, sl].view("u4"), source[idx].view("u4"))
    return data, ends


class Sampling:
    """50-frame failure bins, mixed 1:1 with inverse sqrt coverage, 24-step refresh."""

    def __init__(self, ref, ends, fail_mix=0.5):
        import torch

        self.fail_mix = float(fail_mix)
        if not (0.0 <= self.fail_mix <= 1.0):
            raise ValueError(f"invalid fail_mix: {fail_mix!r}")

        lengths = np.diff(np.r_[0, ends])
        count = (lengths + 49) // 50
        ids = np.repeat(np.arange(len(ends)), count)
        self.device = ref.device

        def tensor(x):
            return torch.as_tensor(x, device=self.device)

        self.base = tensor(np.r_[0, ends[:-1]])
        self.offset = tensor(count.cumsum() - count)
        self.ids = tensor(ids)
        self.begin = (torch.arange(len(ids), device=self.device) - self.offset[self.ids]) * 50
        self.sizes = (tensor(lengths)[self.ids] - self.begin).clamp_max(50)
        self.weights = self.sizes.double() / tensor(count[ids])
        self.fail = torch.ones(len(ids), device=self.device)
        self.visit = torch.ones_like(self.fail)
        height = self.fail.double().zero_()
        speed = self.fail.clone().zero_()
        for a in range(0, len(ref), 1 << 20):
            piece = ref[a : a + (1 << 20)]
            f = torch.arange(a, a + len(piece), device=self.device)
            idx = self.bin(f)
            height.scatter_add_(0, idx, piece[:, 2].double())
            speed.scatter_reduce_(0, idx, piece[:, 7:9].norm(dim=1), "amax")
        z = (height / self.sizes).float()
        cell = (z / 0.1).floor().clamp(0, 10).long() * 11 + (speed / 0.5).floor().clamp(
            0, 10
        ).long()
        mass = height.new_zeros(121).scatter_add_(0, cell, self.sizes.double())
        weight = self.sizes / mass[cell].sqrt()
        self.balance = weight / weight.sum()
        self.cdf = torch.empty_like(self.fail)
        self.reset()

    def reset(self):
        self.steps = 0
        self.fail.fill_(1.0)
        self.visit.fill_(1.0)
        self.refresh()

    def advance(self):
        # Host-side graph selection counts environment steps, including replay prefill.
        self.steps += 1
        return self.steps % 24 == 0

    def bin(self, frame):
        import torch

        c = torch.searchsorted(self.base, frame.long(), right=True) - 1
        return self.offset[c] + (frame - self.base[c]) // 50

    def observe(self, frame, failed):
        b = self.bin(frame)
        self.visit.scatter_add_(0, b, 1.0 / self.sizes[b])
        self.fail.scatter_add_(0, b, failed.float())

    def refresh(self):
        import torch

        rate = (self.fail / self.visit).double()
        rate = torch.minimum(rate, rate.mean() * 200.0)
        w = (0.9 * rate / rate.sum() + 0.1 / len(rate)) * self.weights
        fm = self.fail_mix
        self.cdf.copy_((fm * (w / w.sum()) + (1.0 - fm) * self.balance).cumsum(0))

    def sample(self, n):
        import torch

        def draw():
            return torch.rand(n, device=self.device)

        b = torch.searchsorted(self.cdf, draw(), right=True).clamp_max(len(self.cdf) - 1)
        clip = self.ids[b]
        local = (
            self.begin[b]
            + (draw() * self.sizes[b]).long()
            - torch.randint(200, (n,), device=self.device)
        )
        return clip.int(), (self.base[clip] + local.clamp_min(0)).int()


class PrototypeCriticalSampling(Sampling):
    """Annealed prototype warmup + failure-critical-point rewind layered on coverage-balanced bins.

    Robot-agnostic, zero reward/termination edits, static-shape CUDA-graph safe, C51-PER compatible.
    """

    def __init__(
        self,
        ref,
        ends,
        core_index,
        num_envs,
        *,
        core_sha256=None,
        rewind=(15, 75),
        schedule_mode="v1",
    ):
        import torch

        self.num_envs = int(num_envs)
        self.schedule_mode = str(schedule_mode)
        if self.schedule_mode not in ("v1", "v2", "v3"):
            raise ValueError(f"invalid schedule_mode: {schedule_mode!r}")
        self.rewind_min, self.rewind_max = int(rewind[0]), int(rewind[1])
        if not (1 <= self.rewind_min <= self.rewind_max):
            raise ValueError("invalid rewind window")
        path = Path(core_index)
        raw_bytes = path.read_bytes()
        if core_sha256 is not None and hashlib.sha256(raw_bytes).hexdigest() != core_sha256:
            raise ValueError("core index sha256 mismatch")
        doc = json.loads(raw_bytes)
        eligible = doc["eligible"]
        core = doc["core"]
        if len(eligible) != len(ends) or len(core) != len(set(core)) or len(core) == 0:
            raise ValueError("invalid prototype coreset")
        pos = {int(src_id): idx for idx, src_id in enumerate(eligible)}
        if len(pos) != len(eligible) or not all(int(c) in pos for c in core):
            raise ValueError("core clips outside eligible corpus")
        self._core_list = [pos[int(c)] for c in core]
        self._lengths_arr = np.diff(np.r_[0, ends])
        super().__init__(ref, ends, fail_mix=0.65 if self.schedule_mode == "v3" else 0.5)
        self.core_clips = torch.as_tensor(self._core_list, dtype=torch.long, device=self.device)
        self.clip_lengths = torch.as_tensor(self._lengths_arr, dtype=torch.long, device=self.device)
        self.critical = torch.full((self.num_envs,), -1, dtype=torch.int32, device=self.device)
        self.p_core = torch.ones((), dtype=torch.float32, device=self.device)
        self.p_crit = torch.zeros((), dtype=torch.float32, device=self.device)

    def reset(self):
        super().reset()
        if hasattr(self, "critical"):
            self.critical.fill_(-1)
            self.p_core.fill_(1.0)
            self.p_crit.fill_(0.0)

    def set_schedule(self, frac):
        f = min(1.0, max(0.0, float(frac)))
        if self.schedule_mode == "v3":
            if f <= 0.06:
                pc, pr = 1.0, 0.0
            elif f <= 0.22:
                t = (f - 0.06) / 0.16
                pc, pr = 1.0 - t, 0.40 * t
            elif f <= 0.72:
                pc, pr = 0.0, 0.40 - 0.22 * (f - 0.22) / 0.50
            else:
                pc, pr = 0.0, 0.18
        elif self.schedule_mode == "v2":
            if f <= 0.06:
                pc, pr = 1.0, 0.0
            elif f <= 0.22:
                t = (f - 0.06) / 0.16
                pc, pr = 1.0 - t, 0.40 * t
            elif f <= 0.70:
                pc, pr = 0.0, 0.40 - 0.32 * (f - 0.22) / 0.48
            else:
                pc, pr = 0.0, 0.08
        else:
            if f <= 0.10:
                pc, pr = 1.0, 0.0
            elif f <= 0.30:
                pc, pr = 1.0 - (f - 0.10) / 0.20, 0.50
            elif f <= 0.80:
                pc, pr = 0.0, 0.50 - 0.40 * (f - 0.30) / 0.50
            else:
                pc, pr = 0.0, 0.10
        self.p_core.fill_(pc)
        self.p_crit.fill_(pr)

    def observe(self, frame, failed):
        import torch

        super().observe(frame, failed)
        self.critical.copy_(torch.where(failed, frame.int(), self.critical))

    def sample(self, n):
        import torch

        c_base, f_base = super().sample(n)
        idx = torch.randint(len(self.core_clips), (n,), device=self.device)
        c_core = self.core_clips[idx]
        span = (self.clip_lengths[c_core] - 1).clamp_min(1)
        f_core = self.base[c_core] + (torch.rand(n, device=self.device) * span).long()

        src_env = torch.randint(self.num_envs, (n,), device=self.device)
        last = self.critical[src_env].long()
        has_crit = last >= 0
        safe_last = last.clamp_min(0)
        c_crit = (torch.searchsorted(self.base, safe_last, right=True) - 1).clamp(
            0, len(self.base) - 1
        )
        rewind = torch.randint(self.rewind_min, self.rewind_max + 1, (n,), device=self.device)
        f_crit = torch.maximum(safe_last - rewind, self.base[c_crit])

        use_core = torch.rand(n, device=self.device) < self.p_core
        c_mix = torch.where(use_core, c_core, c_base.long())
        f_mix = torch.where(use_core, f_core, f_base.long())
        use_crit = (~use_core) & has_crit & (torch.rand(n, device=self.device) < self.p_crit)
        c_out = torch.where(use_crit, c_crit, c_mix)
        f_out = torch.where(use_crit, f_crit, f_mix)
        return c_out.int(), f_out.int()
