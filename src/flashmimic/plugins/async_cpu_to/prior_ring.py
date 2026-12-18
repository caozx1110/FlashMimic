"""Static GPU ``PriorRing`` and zero-recapture RLPD mixed-batch composition.

Robot- and task-agnostic: stores GPU-DR verified trajectory segments in a fixed-size
GPU ring completely independent from the main on-policy/off-policy replay ring, with
contiguous ``stride=1`` trajectory blocks and explicit segment-end masks so ``n_step=3``
bootstrapping never bleeds across unrelated trajectories.

Supports zero-recapture RLPD mixed sampling directly into fixed-address learner
``static_batch`` tensors, seamlessly falling back to 100% main-ring rows whenever
``PriorRing.size < min_prior_size`` (zero shape change, zero pointer change, zero
CUDA Graph recaptures).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from typing import Any

import torch

from flashmimic.algorithms.n_step import N_STEP_KEYS, n_step_columns
from flashmimic.algorithms.replay import normalize_replay_storage_dtype, replay_storage_bytes

try:
    from unilab.rl.runtime.ipc.replay_pipelines.device import _ring_spans
except ImportError:  # pragma: no cover

    def _ring_spans(start: int, end: int, capacity: int) -> list[tuple[int, int]]:
        count = int(end) - int(start)
        if count <= 0:
            return []
        if count >= capacity:
            return [(0, int(capacity))]
        off = int(start) % int(capacity)
        first = min(count, int(capacity) - off)
        spans = [(off, first)]
        rem = count - first
        if rem > 0:
            spans.append((0, rem))
        return spans


class PriorRing:
    """Fixed-capacity GPU ring buffer for verified TO trajectories with ``n_step`` support."""

    def __init__(
        self,
        *,
        capacity: int,
        obs_dim: int,
        action_dim: int,
        critic_dim: int = 0,
        n_step: int = 3,
        vec_reward_dim: int = 0,
        storage_dtype: str | torch.dtype = "float16",
        device: str | torch.device = "cpu",
        seed: int = 0,
    ) -> None:
        self.capacity = int(capacity)
        self._obs_dim = int(obs_dim)
        self._action_dim = int(action_dim)
        self._critic_dim = int(critic_dim)
        self.n_step = int(n_step)
        self._vec_reward_dim = int(vec_reward_dim)
        self._storage_dtype = normalize_replay_storage_dtype(storage_dtype)
        self._device = torch.device(device)
        if self.capacity < max(4, self.n_step + 1):
            raise ValueError(f"PriorRing capacity must be >= {max(4, self.n_step + 1)}, got {self.capacity}")
        if self.n_step < 1:
            raise ValueError(f"PriorRing n_step must be >= 1, got {self.n_step}")
        if self._vec_reward_dim < 0:
            raise ValueError(f"PriorRing vec_reward_dim must be >= 0, got {self._vec_reward_dim}")

        # Exact same column layout as InProcessDeviceReplayBuffer
        self._storage_width = (
            2 * self._obs_dim + self._action_dim + 3 + 2 * self._critic_dim
        )
        c = 0
        self._obs_sl = slice(c, c + self._obs_dim)
        c += self._obs_dim
        self._nobs_sl = slice(c, c + self._obs_dim)
        c += self._obs_dim
        self._act_sl = slice(c, c + self._action_dim)
        c += self._action_dim
        self._rew_col = c
        c += 1
        self._done_col = c
        c += 1
        self._trunc_col = c
        c += 1
        self._scalar_sl = slice(self._rew_col, self._trunc_col + 1)
        if self._critic_dim > 0:
            self._critic_sl: slice | None = slice(c, c + self._critic_dim)
            c += self._critic_dim
            self._ncritic_sl: slice | None = slice(c, c + self._critic_dim)
            c += self._critic_dim
        else:
            self._critic_sl = None
            self._ncritic_sl = None

        self._gpu_storage = torch.zeros(
            (self.capacity, self._storage_width),
            dtype=self._storage_dtype,
            device=self._device,
        )
        self._gpu_scalars: torch.Tensor | None = (
            torch.zeros((self.capacity, 3), dtype=torch.float32, device=self._device)
            if self._storage_dtype != torch.float32
            else None
        )
        # Marks the final step of every committed trajectory segment so n-step windows
        # never cross into a subsequent unrelated trajectory.
        self._gpu_traj_end = torch.ones((self.capacity,), dtype=torch.bool, device=self._device)
        self._gpu_vec_rewards: torch.Tensor | None = (
            torch.zeros(
                (self.capacity, self._vec_reward_dim), dtype=torch.float32, device=self._device
            )
            if self._vec_reward_dim > 0
            else None
        )

        self._nstep_cols: dict[str, slice] | None = (
            n_step_columns(
                n_step=self.n_step,
                obs_dim=self._obs_dim,
                critic_dim=self._critic_dim,
                all_horizons=False,
            )
            if self.n_step > 1
            else None
        )

        self._ptr_int = 0
        self._size_int = 0
        self._ptr_gpu = torch.zeros((1,), dtype=torch.int64, device=self._device)
        self._size_gpu = torch.zeros((1,), dtype=torch.int64, device=self._device)
        self._cap_minus_one_gpu = torch.tensor(
            [self.capacity], dtype=torch.int64, device=self._device
        )
        self.trajectories_committed = 0
        self.transitions_committed = 0
        self.trajectories_evicted_age = 0
        self.transitions_evicted_age = 0
        self.transitions_evicted_capacity = 0
        # FIFO chronological (commit_iter, segment_length) queue so stale age eviction
        # shrinks _size_gpu in O(1) amortized time with 0 CUDA-Graph recaptures and 0 syncs.
        self._segments: deque[tuple[int, int]] = deque()
        self.mix_calls = 0
        self.mixed_rows_total = 0
        self._mix_graph: torch.cuda.CUDAGraph | None = None
        self._mix_graph_key: tuple[Any, ...] | None = None
        self._mix_graph_warmup_seen: set[tuple[Any, ...]] = set()
        self._mix_graph_replays = 0
        self._mix_graph_captures = 0
        self._mix_graph_recaptures = 0
        # GPU-resident active prior count & tail arange so prior_ratio annealing causes 0 recaptures
        self._active_prior_k_gpu = torch.zeros((1,), dtype=torch.int64, device=self._device)
        self._active_prior_k_int = -1
        self._slot_arange_max_p = 0
        self._slot_arange_gpu: torch.Tensor | None = None
        self._one_f32_gpu = torch.ones((1,), dtype=torch.float32, device=self._device)

        self._rng = torch.Generator(device=self._device)
        self._rng.manual_seed(int(seed) + 771123)

        # Lazily cached fixed-shape scratch buffers keyed by sample row count (zero steady-state allocs).
        self._scratch_rows = 0
        self._packed_out: torch.Tensor | None = None
        self._nstep_out: torch.Tensor | None = None
        self._vec_out: torch.Tensor | None = None
        self._gather_scratch: torch.Tensor | None = None
        self._scalar_scratch: torch.Tensor | None = None

        self._ring_bytes, self._scalar_bytes = replay_storage_bytes(
            capacity=self.capacity,
            storage_width=self._storage_width,
            storage_dtype=self._storage_dtype,
        )

    @property
    def size(self) -> int:
        return self._size_int

    @property
    def ptr(self) -> int:
        return self._ptr_int

    @property
    def storage_bytes(self) -> int:
        vec_bytes = (
            int(self._gpu_vec_rewards.numel() * self._gpu_vec_rewards.element_size())
            if self._gpu_vec_rewards is not None
            else 0
        )
        end_bytes = int(self._gpu_traj_end.numel() * self._gpu_traj_end.element_size())
        return int(self._ring_bytes + self._scalar_bytes + vec_bytes + end_bytes)

    def _ensure_scratch(self, rows: int) -> None:
        r = int(rows)
        if self._scratch_rows == r and self._packed_out is not None:
            return
        self._scratch_rows = r
        self._packed_out = torch.empty(
            (r, self._storage_width), dtype=torch.float32, device=self._device
        )
        if self._nstep_cols is not None:
            self._nstep_out = torch.empty(
                (r, self._nstep_cols["_width"].stop), dtype=torch.float32, device=self._device
            )
        else:
            self._nstep_out = None
        if self._vec_reward_dim > 0:
            self._vec_out = torch.empty(
                (r, self.n_step, self._vec_reward_dim), dtype=torch.float32, device=self._device
            )
        else:
            self._vec_out = None
        self._gather_scratch = torch.empty(
            (r, self._storage_width), dtype=self._storage_dtype, device=self._device
        )
        self._scalar_scratch = (
            torch.empty((r, 3), dtype=torch.float32, device=self._device)
            if self._gpu_scalars is not None
            else None
        )

    @torch.no_grad()
    def add_trajectory(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_obs: torch.Tensor,
        dones: torch.Tensor,
        truncated: torch.Tensor,
        *,
        critic: torch.Tensor | None = None,
        next_critic: torch.Tensor | None = None,
        vec_rewards: torch.Tensor | None = None,
        commit_iter: int = 0,
    ) -> int:
        """Commit one contiguous verified trajectory segment of length ``L`` on GPU."""
        length = int(obs.shape[0])
        if length <= 0:
            return 0
        if length > self.capacity:
            # Keep the tail that fits inside capacity.
            sl = slice(length - self.capacity, length)
            obs = obs[sl]
            actions = actions[sl]
            rewards = rewards[sl]
            next_obs = next_obs[sl]
            dones = dones[sl]
            truncated = truncated[sl]
            if critic is not None:
                critic = critic[sl]
            if next_critic is not None:
                next_critic = next_critic[sl]
            if vec_rewards is not None:
                vec_rewards = vec_rewards[sl]
            length = self.capacity

        if self._critic_dim > 0 and (critic is None or next_critic is None):
            raise ValueError("PriorRing with critic_dim > 0 requires critic and next_critic")
        if self._gpu_vec_rewards is not None:
            if vec_rewards is None or vec_rewards.shape != (length, self._vec_reward_dim):
                raise ValueError(
                    f"PriorRing with vec_reward_dim={self._vec_reward_dim} requires "
                    f"vec_rewards shape ({length}, {self._vec_reward_dim})"
                )

        scalars_3 = torch.stack(
            (
                rewards.to(device=self._device, dtype=torch.float32).reshape(length),
                dones.to(device=self._device, dtype=torch.float32).reshape(length),
                truncated.to(device=self._device, dtype=torch.float32).reshape(length),
            ),
            dim=1,
        )
        traj_end_flags = torch.zeros((length,), dtype=torch.bool, device=self._device)
        traj_end_flags[-1:].fill_(True)

        obs_d = (
            obs
            if (obs.device == self._device and obs.dtype == self._storage_dtype)
            else obs.to(device=self._device, dtype=self._storage_dtype)
        )
        nobs_d = (
            next_obs
            if (next_obs.device == self._device and next_obs.dtype == self._storage_dtype)
            else next_obs.to(device=self._device, dtype=self._storage_dtype)
        )
        act_d = (
            actions
            if (actions.device == self._device and actions.dtype == self._storage_dtype)
            else actions.to(device=self._device, dtype=self._storage_dtype)
        )
        crit_d = (
            (
                critic
                if (critic.device == self._device and critic.dtype == self._storage_dtype)
                else critic.to(device=self._device, dtype=self._storage_dtype)
            )
            if (self._critic_dim > 0 and critic is not None)
            else None
        )
        ncrit_d = (
            (
                next_critic
                if (next_critic.device == self._device and next_critic.dtype == self._storage_dtype)
                else next_critic.to(device=self._device, dtype=self._storage_dtype)
            )
            if (self._critic_dim > 0 and next_critic is not None)
            else None
        )
        vec_d = (
            (
                vec_rewards
                if (vec_rewards.device == self._device and vec_rewards.dtype == torch.float32)
                else vec_rewards.to(device=self._device, dtype=torch.float32)
            )
            if (self._gpu_vec_rewards is not None and vec_rewards is not None)
            else None
        )

        start = self._ptr_int
        end = start + length
        src_off = 0
        for dst_off, span_len in _ring_spans(start, end, self.capacity):
            dst = self._gpu_storage[dst_off : dst_off + span_len]
            s_sl = slice(src_off, src_off + span_len)
            dst[:, self._obs_sl].copy_(obs_d[s_sl])
            dst[:, self._nobs_sl].copy_(nobs_d[s_sl])
            dst[:, self._act_sl].copy_(act_d[s_sl])
            if self._gpu_scalars is not None:
                self._gpu_scalars[dst_off : dst_off + span_len].copy_(scalars_3[s_sl])
            else:
                dst[:, self._scalar_sl].copy_(scalars_3[s_sl])
            if self._critic_dim > 0:
                assert crit_d is not None and ncrit_d is not None
                assert self._critic_sl is not None and self._ncritic_sl is not None
                dst[:, self._critic_sl].copy_(crit_d[s_sl])
                dst[:, self._ncritic_sl].copy_(ncrit_d[s_sl])
            if self._gpu_vec_rewards is not None:
                assert vec_d is not None
                self._gpu_vec_rewards[dst_off : dst_off + span_len].copy_(vec_d[s_sl])
            self._gpu_traj_end[dst_off : dst_off + span_len].copy_(traj_end_flags[s_sl])
            src_off += span_len

        overflow = max(0, (self._size_int + length) - self.capacity)
        if overflow > 0:
            rem = overflow
            while rem > 0 and self._segments:
                old_iter, old_len = self._segments[0]
                if old_len <= rem:
                    self._segments.popleft()
                    rem -= old_len
                else:
                    self._segments[0] = (old_iter, old_len - rem)
                    rem = 0
            self.transitions_evicted_capacity += overflow
        self._segments.append((int(commit_iter), length))

        self._ptr_int = end
        self._size_int = min(self.capacity, self._size_int + length)
        self._ptr_gpu.fill_(self._ptr_int)
        self._size_gpu.fill_(self._size_int)
        self.trajectories_committed += 1
        self.transitions_committed += length
        return length

    @torch.no_grad()
    def evict_stale(self, current_iter: int, max_age_steps: int) -> int:
        """Evict oldest segments older than ``max_age_steps`` in O(1) amortized time (0 recaptures)."""
        max_age = int(max_age_steps)
        if max_age <= 0 or not self._segments:
            return 0
        cutoff = int(current_iter) - max_age
        evicted_rows = 0
        evicted_trajs = 0
        while self._segments and self._segments[0][0] < cutoff:
            _, seg_len = self._segments.popleft()
            evicted_rows += seg_len
            evicted_trajs += 1
        if evicted_rows > 0:
            self._size_int = max(0, self._size_int - evicted_rows)
            self._size_gpu.fill_(self._size_int)
            self.trajectories_evicted_age += evicted_trajs
            self.transitions_evicted_age += evicted_rows
        return evicted_rows

    @torch.no_grad()
    def sample_batch(
        self,
        sample_count: int,
        *,
        indices: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Gather ``sample_count`` transitions (with exact ``n_step`` windows respecting ``traj_end``)."""
        if self._size_int <= 0:
            raise RuntimeError("Cannot sample from an empty PriorRing")
        rows = int(sample_count) if indices is None else int(indices.numel())
        if rows <= 0:
            raise ValueError(f"sample_count must be > 0, got {rows}")
        self._ensure_scratch(rows)
        assert self._packed_out is not None and self._gather_scratch is not None

        if indices is None:
            # Graph-safe uniform sampling using GPU-resident _ptr_gpu / _size_gpu (0 host sync)
            u = torch.rand((rows,), generator=self._rng, device=self._device, dtype=torch.float32)
            size_f = self._size_gpu.to(torch.float32)
            max_logical = self._size_gpu - 1
            logical = torch.minimum((u * size_f).to(torch.int64), max_logical)
            idx = torch.remainder(self._ptr_gpu - self._size_gpu + logical, self.capacity)
        else:
            idx = indices.to(device=self._device, dtype=torch.int64)

        # Gather step 0
        if self._gpu_scalars is not None:
            assert self._scalar_scratch is not None
            torch.index_select(self._gpu_storage, 0, idx, out=self._gather_scratch)
            self._packed_out.copy_(self._gather_scratch)
            torch.index_select(self._gpu_scalars, 0, idx, out=self._scalar_scratch)
            self._packed_out[:, self._scalar_sl].copy_(self._scalar_scratch)
        else:
            torch.index_select(self._gpu_storage, 0, idx, out=self._packed_out)

        packed = self._packed_out
        batch: dict[str, torch.Tensor] = {
            "obs": packed[:, self._obs_sl],
            "next_obs": packed[:, self._nobs_sl],
            "actions": packed[:, self._act_sl],
            "rewards": packed[:, self._rew_col],
            "dones": packed[:, self._done_col],
            "truncated": packed[:, self._trunc_col],
        }
        if self._critic_dim > 0:
            assert self._critic_sl is not None and self._ncritic_sl is not None
            batch["critic"] = packed[:, self._critic_sl]
            batch["next_critic"] = packed[:, self._ncritic_sl]
        else:
            batch["critic"] = batch["obs"]
            batch["next_critic"] = batch["next_obs"]

        if self.n_step > 1:
            assert self._nstep_out is not None and self._nstep_cols is not None
            out = self._nstep_out
            cols = self._nstep_cols
            o = self._obs_dim
            c = self._critic_dim
            rew = out[:, cols["nstep_rewards"]]
            act = out[:, cols["nstep_active"]]
            done_last = out[:, cols["nstep_dones"].start]
            trunc_last = out[:, cols["nstep_truncated"].start]
            nobs_last = out[:, cols["nstep_next_obs"]]
            ncrit_last = out[:, cols["nstep_next_critic"]]
            mid = out[:, cols["nstep_mid_obs"]]

            dist = torch.remainder(self._ptr_gpu - 1 - idx, self.capacity)
            rew[:, 0].copy_(packed[:, self._rew_col])
            act[:, 0].fill_(1.0)
            done_last.copy_(packed[:, self._done_col])
            trunc_last.copy_(packed[:, self._trunc_col])
            nobs_last.copy_(packed[:, self._nobs_sl])
            if c > 0:
                assert self._ncritic_sl is not None
                ncrit_last.copy_(packed[:, self._ncritic_sl])

            alive = torch.ones((rows,), dtype=torch.bool, device=self._device)
            prev_done = packed[:, self._done_col] > 0.5
            prev_end = torch.index_select(self._gpu_traj_end, 0, idx)
            zero_f = out.new_zeros(())
            zero_s = self._gather_scratch.new_zeros(())
            same_dtype = self._storage_dtype == torch.float32

            if self._vec_out is not None and self._gpu_vec_rewards is not None:
                torch.index_select(self._gpu_vec_rewards, 0, idx, out=self._vec_out[:, 0, :])

            for k in range(1, self.n_step):
                alive = alive & (~prev_done) & (~prev_end) & (dist >= k)
                next_idx = torch.remainder(idx + k, self.capacity)
                torch.index_select(self._gpu_storage, 0, next_idx, out=self._gather_scratch)
                if self._gpu_scalars is not None:
                    assert self._scalar_scratch is not None
                    torch.index_select(self._gpu_scalars, 0, next_idx, out=self._scalar_scratch)
                    step_rew = self._scalar_scratch[:, 0]
                    step_done = self._scalar_scratch[:, 1]
                    step_trunc = self._scalar_scratch[:, 2]
                else:
                    step_rew = self._gather_scratch[:, self._rew_col]
                    step_done = self._gather_scratch[:, self._done_col]
                    step_trunc = self._gather_scratch[:, self._trunc_col]

                a1 = alive.unsqueeze(1)
                rew[:, k].copy_(torch.where(alive, step_rew, zero_f))
                act[:, k].copy_(alive.to(torch.float32))
                if same_dtype:
                    mid[:, (k - 1) * o : k * o].copy_(
                        torch.where(a1, self._gather_scratch[:, self._obs_sl], zero_f)
                    )
                    nobs_last.copy_(
                        torch.where(a1, self._gather_scratch[:, self._nobs_sl], nobs_last)
                    )
                    if c > 0:
                        assert self._ncritic_sl is not None
                        ncrit_last.copy_(
                            torch.where(a1, self._gather_scratch[:, self._ncritic_sl], ncrit_last)
                        )
                else:
                    mid[:, (k - 1) * o : k * o].copy_(
                        torch.where(a1, self._gather_scratch[:, self._obs_sl], zero_s)
                    )
                    nobs_last.copy_(
                        torch.where(
                            a1, self._gather_scratch[:, self._nobs_sl].to(torch.float32), nobs_last
                        )
                    )
                    if c > 0:
                        assert self._ncritic_sl is not None
                        ncrit_last.copy_(
                            torch.where(
                                a1,
                                self._gather_scratch[:, self._ncritic_sl].to(torch.float32),
                                ncrit_last,
                            )
                        )
                done_last.copy_(torch.where(alive, step_done, done_last))
                trunc_last.copy_(torch.where(alive, step_trunc, trunc_last))

                if self._vec_out is not None and self._gpu_vec_rewards is not None:
                    step_vec = torch.index_select(self._gpu_vec_rewards, 0, next_idx)
                    self._vec_out[:, k, :].copy_(torch.where(a1, step_vec, zero_f))

                prev_done = step_done > 0.5
                prev_end = torch.index_select(self._gpu_traj_end, 0, next_idx)

            for name in N_STEP_KEYS:
                if name == "nstep_next_critic" and self._critic_dim <= 0:
                    continue
                sl = cols[name]
                batch[name] = (
                    out[:, sl.start] if name in ("nstep_dones", "nstep_truncated") else out[:, sl]
                )
            if self._vec_out is not None:
                batch["nstep_vec_rewards"] = self._vec_out
        elif self._vec_out is not None and self._gpu_vec_rewards is not None:
            torch.index_select(self._gpu_vec_rewards, 0, idx, out=self._vec_out[:, 0, :])
            batch["nstep_vec_rewards"] = self._vec_out

        return batch

    @torch.no_grad()
    def mix_into_batch(
        self,
        target_batch: dict[str, torch.Tensor],
        *,
        batch_size: int,
        updates_per_step: int,
        prior_ratio: float,
        min_prior_size: int,
        max_prior_ratio: float | None = None,
        replay_batch_transform: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]] | None = None,
        current_iter: int | None = None,
        max_transition_age_steps: int = 0,
    ) -> int:
        """RLPD in-place tail-slice mix into a fixed-address learner batch (zero recaptures).

        When ``current_iter`` and ``max_transition_age_steps > 0`` are provided, stale segments
        older than ``max_transition_age_steps`` are evicted via ``_size_gpu`` before sampling.
        When ``self.size < min_prior_size`` or ``prior_ratio <= 0``, leaves ``target_batch``
        completely untouched (100% main-ring fallback) and returns ``0``.
        Otherwise overwrites the last ``active_prior_per_update`` rows of each update slice
        in place without changing any tensor shape, stride, or ``data_ptr()``. When
        ``max_prior_ratio`` is specified (e.g. during linear annealing ``0.02 -> 0.0``),
        the static CUDA Graph keeps fixed shape ``max_prior_per_update`` and masks writes
        with a GPU-resident threshold so continuous annealing incurs ZERO recaptures.
        """
        if current_iter is not None and int(max_transition_age_steps) > 0:
            self.evict_stale(int(current_iter), int(max_transition_age_steps))
        if self._size_int < int(min_prior_size) or prior_ratio <= 0.0:
            return 0
        b = int(batch_size)
        u = int(updates_per_step)
        eff_max_ratio = (
            float(prior_ratio)
            if max_prior_ratio is None
            else max(float(max_prior_ratio), float(prior_ratio))
        )
        max_p = min(b - 1, max(1, int(round(b * eff_max_ratio))))
        active_p = min(max_p, int(round(b * float(prior_ratio))))
        if active_p <= 0:
            return 0

        if self._slot_arange_max_p != max_p or self._slot_arange_gpu is None:
            self._slot_arange_gpu = torch.arange(max_p, dtype=torch.int64, device=self._device).view(
                1, max_p
            )
            self._slot_arange_max_p = max_p
        if self._active_prior_k_int != active_p:
            self._active_prior_k_gpu.fill_(active_p)
            self._active_prior_k_int = active_p

        use_masked_anneal = max_prior_ratio is not None and float(max_prior_ratio) > 0.0
        total_prior_cap = max_p * u

        def _mix_body() -> None:
            prior_batch = self.sample_batch(total_prior_cap)
            if replay_batch_transform is not None:
                prior_batch = replay_batch_transform(prior_batch)

            if use_masked_anneal:
                assert self._slot_arange_gpu is not None
                keep_mask = self._slot_arange_gpu >= (max_p - self._active_prior_k_gpu)
                for key, dst in target_batch.items():
                    tail_dst = dst.unflatten(0, (u, b))[:, b - max_p :]
                    if key == "c51_per_is_weights":
                        one = (
                            self._one_f32_gpu
                            if dst.dtype == torch.float32
                            else self._one_f32_gpu.to(dst.dtype)
                        )
                        torch.where(keep_mask, one, tail_dst, out=tail_dst)
                        continue
                    src = prior_batch.get(key)
                    if src is None:
                        continue
                    src_u = src.unflatten(0, (u, max_p))
                    m = keep_mask.view(1, max_p, *([1] * (tail_dst.ndim - 2)))
                    torch.where(m, src_u, tail_dst, out=tail_dst)
            else:
                for key, dst in target_batch.items():
                    if key == "c51_per_is_weights":
                        dst.unflatten(0, (u, b))[:, b - max_p :].fill_(1.0)
                        continue
                    src = prior_batch.get(key)
                    if src is None:
                        continue
                    dst.unflatten(0, (u, b))[:, b - max_p :].copy_(
                        src.unflatten(0, (u, max_p))
                    )

        # Fast static CUDA-Graph path on CUDA (0 host dispatch overhead, 0 recaptures)
        if self._device.type == "cuda" and not torch.cuda.is_current_stream_capturing():
            key = (
                b,
                u,
                max_p,
                use_masked_anneal,
                id(replay_batch_transform),
                tuple((k, int(v.data_ptr())) for k, v in target_batch.items()),
            )
            if self._mix_graph is not None and self._mix_graph_key == key:
                self._mix_graph.replay()
                self._mix_graph_replays += 1
            elif key in self._mix_graph_warmup_seen:
                # Warmup already initialized scratch & transform tables -> capture static graph!
                try:
                    g = torch.cuda.CUDAGraph()
                    cur_s = torch.cuda.current_stream(self._device)
                    cap_s = torch.cuda.Stream(device=self._device)
                    cap_s.wait_stream(cur_s)
                    with torch.cuda.stream(cap_s):
                        g.capture_begin(capture_error_mode="thread_local")
                        try:
                            _mix_body()
                        finally:
                            g.capture_end()
                    cur_s.wait_stream(cap_s)
                    if self._mix_graph is not None:
                        self._mix_graph_recaptures += 1
                    self._mix_graph = g
                    self._mix_graph_key = key
                    self._mix_graph_captures += 1
                    g.replay()
                    self._mix_graph_replays += 1
                except Exception:
                    _mix_body()
            else:
                _mix_body()
                self._mix_graph_warmup_seen.add(key)
        else:
            _mix_body()

        self.mix_calls += 1
        self.mixed_rows_total += active_p * u
        return active_p

    def manifest(self) -> dict[str, Any]:
        return {
            "capacity": int(self.capacity),
            "size": int(self._size_int),
            "ptr": int(self._ptr_int),
            "n_step": int(self.n_step),
            "storage_dtype": str(self._storage_dtype).removeprefix("torch."),
            "storage_bytes": int(self.storage_bytes),
            "trajectories_committed": int(self.trajectories_committed),
            "transitions_committed": int(self.transitions_committed),
            "trajectories_evicted_age": int(self.trajectories_evicted_age),
            "transitions_evicted_age": int(self.transitions_evicted_age),
            "transitions_evicted_capacity": int(self.transitions_evicted_capacity),
            "oldest_commit_iter": int(self._segments[0][0]) if self._segments else None,
            "newest_commit_iter": int(self._segments[-1][0]) if self._segments else None,
            "mix_calls": int(self.mix_calls),
            "mixed_rows_total": int(self.mixed_rows_total),
            "mix_graph_captures": int(self._mix_graph_captures),
            "mix_graph_recaptures": int(self._mix_graph_recaptures),
            "mix_graph_replays": int(self._mix_graph_replays),
        }

    def close(self) -> None:
        self._mix_graph = None
        self._mix_graph_key = None
        self._mix_graph_warmup_seen.clear()
        self._packed_out = None
        self._nstep_out = None
        self._vec_out = None
        self._gather_scratch = None
        self._scalar_scratch = None


__all__ = ["PriorRing"]
