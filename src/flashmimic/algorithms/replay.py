"""In-process GPU replay ring buffer with FP16 storage, 3-step Triton gather, PER, and mirror transform."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import math
import os
from typing import Any

import torch
from unilab.rl.algos.flash_sac.replay import sample_biased_replay_indices
from unilab.rl.runtime.ipc.replay_pipelines.device import _ring_spans

from .c51_per import C51PERConfig, C51PrioritizedSampler
from .n_step import (
    N_STEP_KEYS,
    gather_n_step,
    n_step_columns,
)

_SCALAR_INDEX = {"rewards": 0, "dones": 1, "truncated": 2}

REPLAY_NONFINITE_OBS = 1 << 0
REPLAY_NONFINITE_NEXT_OBS = 1 << 1
REPLAY_NONFINITE_ACTIONS = 1 << 2
REPLAY_NONFINITE_REWARDS = 1 << 3
REPLAY_NONFINITE_DONES = 1 << 4
REPLAY_NONFINITE_TRUNCATED = 1 << 5
REPLAY_NONFINITE_CRITIC = 1 << 6
REPLAY_NONFINITE_NEXT_CRITIC = 1 << 7
REPLAY_NONFINITE_VEC_REWARDS = 1 << 8
REPLAY_NONFINITE_FIELD_NAMES: tuple[tuple[int, str], ...] = (
    (REPLAY_NONFINITE_OBS, "obs"),
    (REPLAY_NONFINITE_NEXT_OBS, "next_obs"),
    (REPLAY_NONFINITE_ACTIONS, "actions"),
    (REPLAY_NONFINITE_REWARDS, "rewards"),
    (REPLAY_NONFINITE_DONES, "dones"),
    (REPLAY_NONFINITE_TRUNCATED, "truncated"),
    (REPLAY_NONFINITE_CRITIC, "critic"),
    (REPLAY_NONFINITE_NEXT_CRITIC, "next_critic"),
    (REPLAY_NONFINITE_VEC_REWARDS, "vec_rewards"),
)

REPLAY_CLAMP_FIELD_INDEX: dict[str, int] = {
    "obs": 0,
    "next_obs": 1,
    "actions": 2,
    "rewards": 3,
    "critic": 4,
    "next_critic": 5,
    "vec_rewards": 6,
}
REPLAY_CLAMP_LIMIT_OBS = 60000.0
REPLAY_CLAMP_LIMIT_VEC_REWARD = 1000.0
REPLAY_CLAMP_LIMIT_SCALAR_REWARD = 4000.0


def decode_replay_nonfinite_mask(mask: int) -> list[str]:
    return [name for bit, name in REPLAY_NONFINITE_FIELD_NAMES if (mask & bit) != 0]


def normalize_replay_storage_dtype(value: str | torch.dtype) -> torch.dtype:
    """Resolve the packed device-ring storage dtype (``float16`` or ``float32``)."""
    if isinstance(value, torch.dtype):
        dtype = value
    else:
        text = str(value).strip().lower()
        aliases = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "half": torch.float16,
            "float32": torch.float32,
            "fp32": torch.float32,
            "float": torch.float32,
        }
        if text not in aliases:
            raise ValueError(
                f"Unsupported replay storage dtype {value!r}; expected 'float16' or 'float32'"
            )
        dtype = aliases[text]
    if dtype not in (torch.float16, torch.float32):
        raise ValueError(
            f"Unsupported replay storage dtype {value!r}; expected 'float16' or 'float32'"
        )
    return dtype


def replay_storage_bytes(
    *,
    capacity: int,
    storage_width: int,
    storage_dtype: str | torch.dtype,
) -> tuple[int, int]:
    """Return ``(ring_bytes, scalar_bytes)`` for the device replay ring."""
    dtype = normalize_replay_storage_dtype(storage_dtype)
    cap = int(capacity)
    width = int(storage_width)
    ring_bytes = cap * width * dtype.itemsize
    scalar_bytes = cap * 3 * 4 if dtype != torch.float32 else 0
    return ring_bytes, scalar_bytes


def build_replay_batch_transform(spec: Mapping[str, Any] | None) -> Callable | None:
    """Resolve ``{"builder": "pkg.module:callable", "kwargs": {...}}`` -> callable, or None."""
    if spec is None:
        return None
    from importlib import import_module

    builder = str(spec["builder"])
    module_path, _, attr = builder.partition(":") if ":" in builder else builder.rpartition(".")
    transform = getattr(import_module(module_path), attr)(**dict(spec.get("kwargs") or {}))
    if not callable(transform):
        raise TypeError(f"replay batch transform {builder!r} is not callable")
    return transform


class InProcessDeviceReplayBuffer:
    """Direct single-process GPU replay ring + sampler preserving exact UniLab packed layout.

    Supports FP16 mixed-precision ring storage (with authoritative FP32 scalars),
    age-biased sampling, prioritized replay (C51-PER), ``n_step=3`` 1-pass Triton
    gather (with startup bitwise parity verification), and fused direct mirroring.

    Compact mode requires full, consecutive steps in stable environment order.
    The newest block is successor-only. Pre-reset states of done rows live in a
    bounded FIFO, and exhausting it latches a fatal replay error. G1 observations
    and critic states must share the goal and action histories from fast_env.
    """

    def __init__(
        self,
        *,
        capacity: int,
        num_envs: int,
        obs_dim: int,
        action_dim: int,
        critic_dim: int,
        sample_count: int,
        batch_size: int,
        device: str | torch.device,
        storage_dtype: str | torch.dtype = "float32",
        n_step: int = 1,
        triton_pack: bool = False,
        decay_step: int = 0,
        min_weight: float = 0.1,
        num_buckets: int = 2000,
        replay_batch_transform: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]] | None = None,
        c51_per_cfg: C51PERConfig | None = None,
        seed: int = 0,
        vec_reward_dim: int = 0,
        clamp_finite_rewards_in_replay: bool = False,
        compact_replay: bool = False,
    ) -> None:
        if not isinstance(clamp_finite_rewards_in_replay, bool):
            raise TypeError(
                f"clamp_finite_rewards_in_replay must be a bool, got {type(clamp_finite_rewards_in_replay).__name__}"
            )
        if not isinstance(compact_replay, bool):
            raise TypeError("compact_replay must be a bool")
        self.compact_replay = compact_replay
        self.capacity = int(capacity)
        self.num_envs = int(num_envs)
        self._obs_dim = int(obs_dim)
        self._action_dim = int(action_dim)
        self._critic_dim = int(critic_dim)
        self._sample_count = int(sample_count)
        self._batch_size = int(batch_size)
        self._device = torch.device(device)
        self._storage_dtype = normalize_replay_storage_dtype(storage_dtype)
        self._trace_finite = os.environ.get("FLASHMIMIC_TRACE_COLLECTOR_FINITE") == "1"
        self._clamp_finite_rewards_in_replay = bool(clamp_finite_rewards_in_replay)
        self.n_step = int(n_step)
        self.decay_step = int(decay_step)
        self.min_weight = float(min_weight)
        self.num_buckets = int(num_buckets)
        self._replay_batch_transform = replay_batch_transform
        self._base_seed = int(seed)
        self._vec_reward_dim = int(vec_reward_dim)
        if self._vec_reward_dim < 0:
            raise ValueError(f"vec_reward_dim must be >= 0, got {self._vec_reward_dim}")

        if self.n_step > 1 and (
            self.num_envs <= 0
            or self.capacity % self.num_envs != 0
            or self.capacity < self.n_step * self.num_envs
        ):
            raise ValueError("n-step replay needs capacity = k * num_envs with k >= n_step")

        if compact_replay and (
            self.num_envs <= 0 or self.capacity % self.num_envs or self.capacity < 2 * self.num_envs
        ):
            raise ValueError("compact replay needs at least two whole environment steps")

        # The learner-facing FP32 batch keeps the original UniLab layout.
        self._packed_width = 2 * self._obs_dim + self._action_dim + 3 + 2 * self._critic_dim
        self._storage_width = self._packed_width
        self._dedup_g1 = compact_replay and (
            (self._obs_dim, self._action_dim) == (1749, 29) and self._critic_dim >= 2043
        )
        self._critic_store_dim = self._critic_dim - (1020 if self._dedup_g1 else 0)
        self._state_width = self._obs_dim + self._critic_store_dim
        if compact_replay:
            self._storage_width = self._state_width + self._action_dim
            # Map original critic coordinates (including mirror permutations) to
            # [observation | unique critic]. See fast_env.fused_critic_2d.
            self._critic_cols = torch.arange(self._critic_dim, device=self._device) + self._obs_dim
            if self._dedup_g1:
                self._critic_cols[:730] = torch.arange(1019, 1749, device=self._device)
                self._critic_cols[730:1505] -= 730
                self._critic_cols[1505:1795] = torch.arange(610, 900, device=self._device)
                self._critic_cols[1795:] -= 1020
            # Scale terminal pool with ring capacity so high-env and high-difficulty
            # curricula never exhaust the terminal FIFO.
            self._term_capacity = max(4096, self.num_envs, self.capacity // 6)
            self._term_storage = torch.empty(
                (self._term_capacity, self._state_width), dtype=self._storage_dtype, device=self._device
            )
            self._term_slot = torch.full((self.capacity,), -1, dtype=torch.int32, device=self._device)
            self._term_ptr = torch.zeros((), dtype=torch.int64, device=self._device)
            self._term_live = torch.zeros_like(self._term_ptr)
            self._term_overflow = torch.zeros((), dtype=torch.bool, device=self._device)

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
            self._critic_sl = slice(c, c + self._critic_dim)
            c += self._critic_dim
            self._ncritic_sl = slice(c, c + self._critic_dim)
            c += self._critic_dim
        else:
            self._critic_sl = None
            self._ncritic_sl = None

        self.ptr = torch.zeros(1, dtype=torch.int64)
        self.size = torch.zeros(1, dtype=torch.int64)
        self._ptr_int = 0
        self._size_int = 0

        self._gpu_storage = torch.empty(
            (self.capacity, self._storage_width),
            dtype=self._storage_dtype,
            device=self._device,
        )
        if compact_replay or self._storage_dtype != torch.float32:
            self._gpu_scalars: torch.Tensor | None = torch.empty(
                (self.capacity, 3), dtype=torch.float32, device=self._device
            )
        else:
            self._gpu_scalars = None

        slot_count = 1 if compact_replay else 2
        if self._vec_reward_dim > 0:
            self._gpu_vec_rewards: torch.Tensor | None = torch.zeros(
                (self.capacity, self._vec_reward_dim),
                dtype=torch.float32,
                device=self._device,
            )
            self._vec_reward_slots: list[torch.Tensor] = [
                torch.zeros(
                    (self._sample_count, self.n_step, self._vec_reward_dim),
                    dtype=torch.float32,
                    device=self._device,
                )
                for _ in range(slot_count)
            ]
            self._vec_step_offsets: torch.Tensor | None = (
                torch.arange(self.n_step, device=self._device, dtype=torch.int64) * int(self.num_envs)
            )
        else:
            self._gpu_vec_rewards = None
            self._vec_reward_slots = []
            self._vec_step_offsets = None

        self._gpu_packed: list[torch.Tensor] = [
            torch.zeros(
                (self._sample_count, self._packed_width),
                dtype=torch.float32,
                device=self._device,
            )
            for _ in range(slot_count)
        ]

        self._triton_gather: Callable[..., None] | None = None
        self._triton_startup_verified = False
        self._triton_fallback_reason: str | None = None
        self._nstep_cols: dict[str, slice] | None = None
        self._nstep_slots: list[torch.Tensor] = []
        self._gather_scratch: torch.Tensor | None = None
        self._scalar_scratch: torch.Tensor | None = None
        self._nstep_scratch: torch.Tensor | None = None

        if self.n_step > 1:
            if triton_pack:
                if self.n_step != 3:
                    raise ValueError("Triton replay packing requires n_step=3")
                if self._device.type != "cuda":
                    raise ValueError("Triton replay packing requires a CUDA device")
                from .n_step_triton import gather_three_step_compact, gather_three_step_triton

                if not compact_replay:
                    self._triton_gather = gather_three_step_triton
                elif self._action_dim <= 64:
                    self._triton_gather = gather_three_step_compact
                self._direct_startup_verified = False
            self._nstep_cols = n_step_columns(
                n_step=self.n_step,
                obs_dim=self._obs_dim,
                critic_dim=self._critic_dim,
            )
            nstep_width = self._nstep_cols["_width"].stop
            self._nstep_slots = [
                torch.zeros(
                    (self._sample_count, nstep_width),
                    dtype=torch.float32,
                    device=self._device,
                )
                for _ in range(slot_count)
            ]

        need_scratch = not compact_replay and self._triton_gather is None and (
            self._gpu_scalars is not None or self.n_step > 1
        )
        if need_scratch:
            self._gather_scratch = torch.empty(
                (self._sample_count, self._storage_width),
                dtype=self._storage_dtype,
                device=self._device,
            )
            if self._gpu_scalars is not None:
                self._scalar_scratch = torch.empty(
                    (self._sample_count, 3), dtype=torch.float32, device=self._device
                )
            self._nstep_scratch = self._gather_scratch

        self._add_scalars_buf = torch.empty(
            (self.num_envs, 3), dtype=torch.float32, device=self._device
        )
        # Device-resident zero-sync non-finite latch & optional finite-clamp telemetry.
        self._nonfinite_flag = torch.zeros((), dtype=torch.int32, device=self._device)
        self._nonfinite_field_mask = torch.zeros((), dtype=torch.int32, device=self._device)
        self._nan_f32 = torch.tensor(float("nan"), dtype=torch.float32, device=self._device)
        self._finite_clamp_counts = torch.zeros(
            len(REPLAY_CLAMP_FIELD_INDEX), dtype=torch.int32, device=self._device
        )
        self._finite_clamp_max_abs = torch.zeros(
            len(REPLAY_CLAMP_FIELD_INDEX), dtype=torch.float32, device=self._device
        )
        self._rng = torch.Generator(device=self._device)
        self._rng.manual_seed(self._base_seed)

        ring_bytes, scalar_bytes = replay_storage_bytes(
            capacity=self.capacity,
            storage_width=self._storage_width,
            storage_dtype=self._storage_dtype,
        )
        self._ring_bytes = ring_bytes
        self._scalar_bytes = self._gpu_scalars.nbytes if compact_replay else scalar_bytes
        if compact_replay:
            self._terminal_bytes = sum(
                t.nbytes for t in (
                    self._term_storage, self._term_slot, self._term_ptr,
                    self._term_live, self._term_overflow,
                )
            )
            self._critic_map_bytes = self._critic_cols.nbytes
        self._slot_cursor = 0
        self._c51_per: C51PrioritizedSampler | None = None
        if c51_per_cfg is not None and c51_per_cfg.enabled:
            if self._sample_count % self._batch_size != 0:
                raise ValueError(
                    f"c51_per requires sample_count ({self._sample_count}) to be a multiple of "
                    f"batch_size ({self._batch_size})"
                )
            self._c51_per = C51PrioritizedSampler(
                capacity=self.capacity,
                batch_size=self._batch_size,
                updates_per_step=self._sample_count // self._batch_size,
                cfg=c51_per_cfg,
                device=self._device,
                seed=self._base_seed + 475001,
            )

    @property
    def c51_per(self) -> C51PrioritizedSampler | None:
        return self._c51_per

    @property
    def clamp_finite_rewards_in_replay(self) -> bool:
        return self._clamp_finite_rewards_in_replay

    def has_nonfinite_latch(self) -> bool:
        return bool(int(self._nonfinite_flag.item()) != 0)

    def nonfinite_fields(self) -> list[str]:
        return decode_replay_nonfinite_mask(int(self._nonfinite_field_mask.item()))

    def check_nonfinite(self, *, context: str = "") -> None:
        """Raise ``FloatingPointError`` if any replay write latched a non-finite input."""
        if int(self._nonfinite_flag.item()) != 0:
            if self.compact_replay and self._term_overflow.item():
                raise RuntimeError(f"Compact replay terminal pool exhausted ({self._term_capacity} rows)")
            fields = self.nonfinite_fields()
            suffix = f" ({context})" if context else ""
            raise FloatingPointError(
                f"Replay buffer latched non-finite input{suffix} at ptr={self._ptr_int}: fields={fields}"
            )

    def finite_clamp_stats(self) -> dict[str, Any]:
        """Return opt-in finite-clamping hit counts and raw max-|value| peaks per field."""
        counts_list = self._finite_clamp_counts.detach().cpu().tolist()
        max_abs_list = self._finite_clamp_max_abs.detach().cpu().tolist()
        counts = {name: int(counts_list[idx]) for name, idx in REPLAY_CLAMP_FIELD_INDEX.items()}
        max_abs = {name: float(max_abs_list[idx]) for name, idx in REPLAY_CLAMP_FIELD_INDEX.items()}
        return {
            "enabled": bool(self._clamp_finite_rewards_in_replay),
            "counts": counts,
            "max_abs": max_abs,
            "total_clamped": int(sum(counts.values())),
        }

    def _apply_nonfinite_latch_to_batch(self, batch: dict[str, torch.Tensor]) -> None:
        """Zero-sync device guard: poison sampled rewards when latched so optimizer finite gate skips updates."""
        ok = self._nonfinite_flag == 0
        for key in ("rewards", "nstep_rewards", "nstep_vec_rewards"):
            t = batch.get(key)
            if t is not None:
                t.copy_(torch.where(ok, t, self._nan_f32))

    def _clamp_finite_only_and_record(
        self, tensor: torch.Tensor, limit: float, field_name: str
    ) -> torch.Tensor:
        """Opt-in finite clamping: clamps ONLY finite values (never washes NaN/Inf) and logs hits."""
        idx = REPLAY_CLAMP_FIELD_INDEX[field_name]
        fin = torch.isfinite(tensor)
        zero = torch.zeros((), dtype=torch.float32, device=tensor.device)
        abs_fin = torch.where(fin, tensor.abs().float(), zero)
        self._finite_clamp_counts[idx].add_((abs_fin > limit).sum().to(torch.int32))
        if tensor.numel() > 0:
            self._finite_clamp_max_abs[idx] = torch.maximum(
                self._finite_clamp_max_abs[idx], abs_fin.amax()
            )
        return torch.where(fin, tensor.clamp(-limit, limit), tensor)

    @property
    def published_ptr(self) -> int:
        return self._ptr_int

    @property
    def storage_manifest(self) -> dict[str, Any]:
        vec_bytes = (
            int(self._gpu_vec_rewards.numel() * self._gpu_vec_rewards.element_size())
            if self._gpu_vec_rewards is not None
            else 0
        )
        out: dict[str, Any] = {
            "storage_dtype": str(self._storage_dtype).removeprefix("torch."),
            "storage_ring_bytes": int(self._ring_bytes),
            "storage_scalar_bytes": int(self._scalar_bytes),
            "storage_bytes": int(self._ring_bytes + self._scalar_bytes + vec_bytes),
            "storage_rows": int(self.capacity),
            "storage_width": int(self._storage_width),
            "in_process_direct": True,
        }
        if self.compact_replay:
            out.update(
                compact_replay=True, critic_store_dim=self._critic_store_dim,
                terminal_capacity=self._term_capacity, storage_terminal_bytes=self._terminal_bytes,
                storage_critic_map_bytes=self._critic_map_bytes,
            )
            out["storage_bytes"] += self._terminal_bytes + self._critic_map_bytes
        if self._vec_reward_dim > 0:
            out["vec_reward_dim"] = int(self._vec_reward_dim)
            out["storage_vec_reward_bytes"] = vec_bytes
        return out

    def field_view(self, packed: torch.Tensor, field_name: str) -> torch.Tensor:
        field = {
            "obs": self._obs_sl,
            "next_obs": self._nobs_sl,
            "actions": self._act_sl,
            "rewards": self._rew_col,
            "dones": self._done_col,
            "truncated": self._trunc_col,
            "critic": self._critic_sl,
            "next_critic": self._ncritic_sl,
        }.get(field_name)
        if field is None:
            raise KeyError(f"Replay field {field_name!r} is unavailable")
        return packed[:, field]

    def _reserve_terminal_slots(self, obs, critic, dones):
        """Assign consecutive side-pool slots in environment order, before the ring write."""
        if obs.shape[0] != self.num_envs:
            raise ValueError("compact replay requires one full num_envs block per write")
        if self._dedup_g1 and self._ptr_int == 0:
            # Compare raw bits once at startup, including on the fused collector path.
            for src, dst in (
                (obs[:, 1019:1749], critic[:, :730]),
                (obs[:, 610:900], critic[:, 1505:1795]),
            ):
                if not torch.equal(src.contiguous().view(torch.uint8), dst.contiguous().view(torch.uint8)):
                    # The fused writer checks for non-finite inputs and overflow
                    # after this guard. Preserve its field-specific failure latch.
                    dtype = torch.float32 if self._clamp_finite_rewards_in_replay else self._storage_dtype
                    limit = torch.finfo(dtype).max
                    if not ((src.abs() <= limit).all() & (dst.abs() <= limit).all()):
                        continue
                    raise ValueError("compact replay G1 critic does not match observation layout")

        offset = self._ptr_int % self.capacity
        slots = self._term_slot[offset : offset + self.num_envs]
        terminal = dones.reshape(-1) > 0.5
        prefix = terminal.cumsum(0, dtype=torch.int64)
        # Ring evictions and terminal inserts are both FIFO. Once the number
        # of live terminals exceeds capacity a retained row would be aliased.
        self._term_live.add_(prefix[-1] - (slots >= 0).sum())
        self._term_overflow.logical_or_(self._term_live > self._term_capacity)
        self._nonfinite_flag.bitwise_or_(self._term_overflow.to(torch.int32))
        if (self._device.type != "cuda" or self._trace_finite) and self._term_overflow.item():
            self.check_nonfinite(context="compact terminal pool")
        assigned = (self._term_ptr + prefix - 1) % self._term_capacity
        slots.copy_(torch.where(terminal, assigned, -1))
        self._term_ptr.add_(prefix[-1])
        return slots

    def _write_compact(self, obs, critic, actions, scalars, next_obs, next_critic, vec_rewards):
        slots = self._reserve_terminal_slots(obs, critic, scalars[:, 1])
        offset = self._ptr_int % self.capacity
        rows = slice(offset, offset + self.num_envs)
        dst = self._gpu_storage[rows]
        dst[:, self._state_width:].copy_(actions)
        self._gpu_scalars[rows].copy_(scalars)
        if self._gpu_vec_rewards is not None:
            self._gpu_vec_rewards[rows].copy_(vec_rewards)

        # In the non-fused collector, copy the same contiguous spans from
        # current and terminal states. Keep sparse CUDA writes free of nonzero()
        # host synchronization when the Triton backend is enabled.
        spans = [(obs, next_obs)]
        if self._dedup_g1:
            spans.extend([
                (critic[:, 730:1505], next_critic[:, 730:1505]),
                (critic[:, 1795:], next_critic[:, 1795:]),
            ])
        elif self._critic_dim:
            spans.append((critic, next_critic))
        if self._triton_gather is None:
            idx = torch.nonzero(slots >= 0).flatten()
            selected = slots[idx].long()
        else:
            from .n_step_triton import store_terminal_columns

        col = 0
        for current, following in spans:
            end = col + current.shape[1]
            dst[:, col:end].copy_(current)
            terminal = self._term_storage[:, col:end]
            if self._triton_gather is None:
                terminal.index_copy_(0, selected, following.index_select(0, idx).to(self._storage_dtype))
            else:
                store_terminal_columns(terminal, slots, following)
            col = end

    @torch.no_grad()
    def add_step(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_obs: torch.Tensor,
        dones: torch.Tensor,
        truncated: torch.Tensor,
        *,
        terminal_mask: torch.Tensor | None = None,
        terminal_next_obs: torch.Tensor | None = None,
        critic: torch.Tensor | None = None,
        next_critic: torch.Tensor | None = None,
        terminal_next_critic: torch.Tensor | None = None,
        vec_rewards: torch.Tensor | None = None,
    ) -> None:
        """Write one env step. Compact replay assumes consecutive states in stable env order."""
        count = int(obs.shape[0])
        if count <= 0:
            return
        if self._critic_dim > 0 and (critic is None or next_critic is None):
            raise ValueError("Replay buffer with critic_dim > 0 requires critic and next_critic")
        if self._gpu_vec_rewards is not None:
            if vec_rewards is None or vec_rewards.shape != (count, self._vec_reward_dim):
                raise ValueError(
                    f"Replay buffer with vec_reward_dim={self._vec_reward_dim} requires "
                    f"vec_rewards of shape ({count}, {self._vec_reward_dim})"
                )

        if (
            terminal_mask is not None
            and terminal_next_obs is not None
            and terminal_mask.ndim == 1
            and terminal_mask.shape[0] == count
        ):
            expanded = terminal_mask[:, None]
            eff_next_obs = torch.where(expanded, terminal_next_obs, next_obs)
            if self._critic_dim > 0 and terminal_next_critic is not None:
                assert next_critic is not None
                eff_next_critic: torch.Tensor | None = torch.where(
                    expanded, terminal_next_critic, next_critic
                )
            else:
                eff_next_critic = next_critic
        else:
            eff_next_obs = next_obs
            eff_next_critic = next_critic

        # 1. Check ALL raw inputs BEFORE any dtype conversion, finite clamp, or scalar overwrite.
        raw_fields: list[tuple[int, str, torch.Tensor]] = [
            (REPLAY_NONFINITE_OBS, "obs", obs),
            (REPLAY_NONFINITE_NEXT_OBS, "next_obs", eff_next_obs),
            (REPLAY_NONFINITE_ACTIONS, "actions", actions),
            (REPLAY_NONFINITE_REWARDS, "rewards", rewards),
            (REPLAY_NONFINITE_DONES, "dones", dones),
            (REPLAY_NONFINITE_TRUNCATED, "truncated", truncated),
        ]
        if self._critic_dim > 0:
            assert critic is not None and eff_next_critic is not None
            raw_fields.append((REPLAY_NONFINITE_CRITIC, "critic", critic))
            raw_fields.append((REPLAY_NONFINITE_NEXT_CRITIC, "next_critic", eff_next_critic))
        if vec_rewards is not None:
            raw_fields.append((REPLAY_NONFINITE_VEC_REWARDS, "vec_rewards", vec_rewards))

        trace_finite = bool(getattr(self, "_trace_finite", False))
        bad_mask_dev: torch.Tensor | None = None
        if self._device.type != "cuda" or trace_finite:
            bad_names: list[str] = []
            bad_mask_int = 0
            for bit, name, tensor in raw_fields:
                if not bool(torch.isfinite(tensor).all().item()):
                    bad_names.append(name)
                    bad_mask_int |= bit
            if bad_mask_int != 0:
                self._nonfinite_flag.fill_(1)
                self._nonfinite_field_mask.bitwise_or_(
                    torch.tensor(bad_mask_int, dtype=torch.int32, device=self._device)
                )
                raise FloatingPointError(
                    f"Non-finite replay input at ptr={self._ptr_int}: fields={bad_names}"
                )
        else:
            bad_mask_dev = torch.zeros((), dtype=torch.int32, device=self._device)
            for bit, _name, tensor in raw_fields:
                is_bad = (~torch.isfinite(tensor).all()).to(torch.int32)
                bad_mask_dev = bad_mask_dev | (is_bad * bit)
            self._nonfinite_field_mask.bitwise_or_(bad_mask_dev)
            self._nonfinite_flag.bitwise_or_((bad_mask_dev != 0).to(torch.int32))

        if count == self.num_envs:
            scalars_3 = self._add_scalars_buf
        else:
            scalars_3 = torch.empty((count, 3), dtype=torch.float32, device=self._device)

        # 2. Optional opt-in finite clamping (strictly OFF by default; preserves exact FP32 inputs).
        if self._clamp_finite_rewards_in_replay:
            obs_store = self._clamp_finite_only_and_record(obs, REPLAY_CLAMP_LIMIT_OBS, "obs")
            nobs_store = self._clamp_finite_only_and_record(eff_next_obs, REPLAY_CLAMP_LIMIT_OBS, "next_obs")
            act_store = self._clamp_finite_only_and_record(actions, REPLAY_CLAMP_LIMIT_OBS, "actions")
            critic_store = (
                self._clamp_finite_only_and_record(critic, REPLAY_CLAMP_LIMIT_OBS, "critic")
                if (self._critic_dim > 0 and critic is not None)
                else critic
            )
            ncritic_store = (
                self._clamp_finite_only_and_record(eff_next_critic, REPLAY_CLAMP_LIMIT_OBS, "next_critic")
                if (self._critic_dim > 0 and eff_next_critic is not None)
                else eff_next_critic
            )
            if vec_rewards is not None:
                vr_store: torch.Tensor | None = self._clamp_finite_only_and_record(
                    vec_rewards, REPLAY_CLAMP_LIMIT_VEC_REWARD, "vec_rewards"
                )
                rew_sum = vr_store.sum(dim=1)
                rew_store = torch.where(torch.isfinite(rewards), rew_sum, rewards)
            else:
                vr_store = None
                rew_store = self._clamp_finite_only_and_record(
                    rewards, REPLAY_CLAMP_LIMIT_SCALAR_REWARD, "rewards"
                )
        else:
            obs_store = obs
            nobs_store = eff_next_obs
            act_store = actions
            critic_store = critic
            ncritic_store = eff_next_critic
            vr_store = vec_rewards
            rew_store = rewards

        # 2b. Check FP16 representability on stored fields so finite FP32 values > 65504.0
        #     never silently overflow to Inf in FP16 storage (zero per-step host sync on CUDA).
        if self._storage_dtype == torch.float16:
            fp16_max = 65504.0
            fp16_fields: list[tuple[int, str, torch.Tensor]] = [
                (REPLAY_NONFINITE_OBS, "obs", obs_store),
                (REPLAY_NONFINITE_NEXT_OBS, "next_obs", nobs_store),
                (REPLAY_NONFINITE_ACTIONS, "actions", act_store),
            ]
            if self._gpu_scalars is None:
                fp16_fields.append((REPLAY_NONFINITE_REWARDS, "rewards", rew_store))
            if self._critic_dim > 0 and critic_store is not None and ncritic_store is not None:
                fp16_fields.append((REPLAY_NONFINITE_CRITIC, "critic", critic_store))
                fp16_fields.append((REPLAY_NONFINITE_NEXT_CRITIC, "next_critic", ncritic_store))
            if self._device.type != "cuda" or trace_finite:
                ov_names: list[str] = []
                ov_mask = 0
                for bit, name, tensor in fp16_fields:
                    ok = torch.isfinite(tensor) & (tensor.abs() <= fp16_max)
                    if not bool(ok.all().item()):
                        ov_names.append(name)
                        ov_mask |= bit
                if ov_mask != 0:
                    self._nonfinite_flag.fill_(1)
                    self._nonfinite_field_mask.bitwise_or_(
                        torch.tensor(ov_mask, dtype=torch.int32, device=self._device)
                    )
                    raise FloatingPointError(
                        f"FP16 replay storage overflow (> 65504.0) at ptr={self._ptr_int}: fields={ov_names}"
                    )
            else:
                assert bad_mask_dev is not None
                for bit, _name, tensor in fp16_fields:
                    is_ov = (~(torch.isfinite(tensor) & (tensor.abs() <= fp16_max)).all()).to(torch.int32)
                    bad_mask_dev = bad_mask_dev | (is_ov * bit)
                self._nonfinite_field_mask.bitwise_or_(bad_mask_dev)
                self._nonfinite_flag.bitwise_or_((bad_mask_dev != 0).to(torch.int32))

        if bad_mask_dev is not None:
            rew_store = torch.where(bad_mask_dev == 0, rew_store, self._nan_f32)

        scalars_3[:, 0].copy_(rew_store)
        scalars_3[:, 1].copy_(dones)
        scalars_3[:, 2].copy_(truncated)

        start = self._ptr_int
        end = start + count
        if trace_finite:
            fields: dict[str, torch.Tensor] = dict(
                obs=obs_store, next_obs=nobs_store, actions=act_store, scalars=scalars_3
            )
            if self._critic_dim > 0:
                assert critic_store is not None and ncritic_store is not None
                fields.update(critic=critic_store, next_critic=ncritic_store)
            if vr_store is not None:
                fields["vec_rewards"] = vr_store
            maxima = torch.stack([v.abs().amax().float() for v in fields.values()]).tolist()
            limits = [
                torch.finfo(
                    self._storage_dtype if k not in ("scalars", "vec_rewards") else torch.float32
                ).max
                for k in fields
            ]
            if any(not math.isfinite(x) or x > limit for x, limit in zip(maxima, limits, strict=True)):
                raise FloatingPointError(
                    f"Invalid replay input at {start}: {dict(zip(fields, maxima, strict=True))}"
                )

        if self.compact_replay:
            self._write_compact(
                obs_store, critic_store, act_store, scalars_3, nobs_store, ncritic_store, vr_store
            )
        else:
            src_off = 0
            for dst_off, length in _ring_spans(start, end, self.capacity):
                dst = self._gpu_storage[dst_off : dst_off + length]
                s_sl = slice(src_off, src_off + length)
                dst[:, self._obs_sl].copy_(obs_store[s_sl])
                dst[:, self._nobs_sl].copy_(nobs_store[s_sl])
                dst[:, self._act_sl].copy_(act_store[s_sl])
                if self._gpu_scalars is not None:
                    self._gpu_scalars[dst_off : dst_off + length].copy_(scalars_3[s_sl])
                else:
                    dst[:, self._scalar_sl].copy_(scalars_3[s_sl])
                if self._critic_dim > 0:
                    assert critic_store is not None and ncritic_store is not None
                    assert self._critic_sl is not None and self._ncritic_sl is not None
                    dst[:, self._critic_sl].copy_(critic_store[s_sl])
                    dst[:, self._ncritic_sl].copy_(ncritic_store[s_sl])
                if self._gpu_vec_rewards is not None:
                    assert vr_store is not None
                    self._gpu_vec_rewards[dst_off : dst_off + length].copy_(vr_store[s_sl])
                src_off += length

        if self._c51_per is not None:
            self._c51_per.initialize_ring_spans(start, end)

        self._ptr_int = end
        self._size_int = min(self.capacity, self._size_int + count)
        self.ptr[0] = self._ptr_int
        self.size[0] = self._size_int

    def _compact_next(self, indices, cols=None):
        """Read a successor state (or selected columns) from the ring or the pre-reset pool."""
        slots = self._term_slot[indices].long()
        successors = (indices + self.num_envs) % self.capacity
        if cols is None:
            normal = self._gpu_storage.index_select(0, successors)[:, :self._state_width]
            terminal = self._term_storage.index_select(0, slots.clamp_min(0))
        else:
            normal = self._gpu_storage[successors[:, None], cols]
            terminal = self._term_storage[slots.clamp_min(0)[:, None], cols]
        return torch.where((slots >= 0)[:, None], terminal, normal)

    def _compact_steps(self, indices, vis_ptr):
        # The newest block is successor-only. Every active tail must have a
        # committed successor, even when n_step runs up against the frontier.
        distance = (vis_ptr - 1 - indices) % self.capacity
        active = torch.ones_like(indices, dtype=torch.bool)
        for k in range(self.n_step):
            rows = (indices + k * self.num_envs) % self.capacity
            scalars = self._gpu_scalars.index_select(0, rows)
            yield rows, active, scalars
            active = active & (scalars[:, 1] <= 0.5) & (distance >= (k + 2) * self.num_envs)

    def _gather_compact(self, indices, batch, vis_ptr):
        first = self._gpu_storage.index_select(0, indices)
        following = self._compact_next(indices)
        o = self._obs_dim
        batch["obs"].copy_(first[:, :o])
        batch["actions"].copy_(first[:, self._state_width:])
        batch["next_obs"].copy_(following[:, :o])
        if self._critic_dim:
            batch["critic"].copy_(first.index_select(1, self._critic_cols))
            batch["next_critic"].copy_(following.index_select(1, self._critic_cols))

        tail = indices
        for k, (rows, active, scalars) in enumerate(self._compact_steps(indices, vis_ptr)):
            if k == 0:
                for col, name in enumerate(("rewards", "dones", "truncated")):
                    batch[name].copy_(scalars[:, col])
                if self.n_step == 1:
                    return
            else:
                mid = self._gpu_storage.index_select(0, rows)[:, :o]
                batch["nstep_mid_obs"][:, (k - 1) * o:k * o].copy_(torch.where(active[:, None], mid, 0))
                tail = torch.where(active, rows, tail)
            batch["nstep_active"][:, k].copy_(active)
            batch["nstep_rewards"][:, k].copy_(torch.where(active, scalars[:, 0], 0))

        last = self._gpu_scalars.index_select(0, tail)
        batch["nstep_dones"].copy_(last[:, 1])
        batch["nstep_truncated"].copy_(last[:, 2])
        following = self._compact_next(tail)
        batch["nstep_next_obs"].copy_(following[:, :o])
        if self._critic_dim:
            batch["nstep_next_critic"].copy_(following.index_select(1, self._critic_cols))

    def _device_field_view(self, field_name: str) -> torch.Tensor:
        if self._gpu_scalars is not None and field_name in _SCALAR_INDEX:
            return self._gpu_scalars[:, _SCALAR_INDEX[field_name]]
        if self.compact_replay:
            if field_name == "actions":
                return self._gpu_storage[:, self._state_width:]
            if field_name != "obs":
                raise KeyError(f"Compact field {field_name!r} requires read_committed_fields")
        return self.field_view(self._gpu_storage, field_name)

    @torch.no_grad()
    def read_committed_fields(
        self,
        field_names: tuple[str, ...],
        *,
        start_ptr: int,
    ) -> tuple[int, dict[str, torch.Tensor]]:
        """Read from ``start_ptr``. Compact reads of next states lag the writer by one step."""
        end_ptr = self._ptr_int
        if self.compact_replay and {"next_obs", "next_critic"}.intersection(field_names):
            # As with sampling, only publish rows with committed successors.
            end_ptr = max(0, end_ptr - self.num_envs)
        count = max(0, end_ptr - max(int(start_ptr), self._ptr_int - self.capacity))
        field_start = end_ptr - count
        index = field_start % self.capacity
        fields: dict[str, torch.Tensor] = {}
        for field_name in field_names:
            if self.compact_replay and field_name in ("critic", "next_obs", "next_critic"):
                self.check_nonfinite(context="read_committed_fields")
                rows = (torch.arange(count, device=self._device) + index) % self.capacity
                if field_name == "next_obs":
                    fields[field_name] = self._compact_next(rows)[:, :self._obs_dim]
                elif self._critic_dim == 0:
                    raise KeyError(f"Replay field {field_name!r} is unavailable")
                elif field_name == "next_critic":
                    fields[field_name] = self._compact_next(rows, self._critic_cols)
                else:
                    fields[field_name] = self._gpu_storage[rows[:, None], self._critic_cols]
                continue
            source = self._device_field_view(field_name)
            if count == 0:
                fields[field_name] = source[:0]
            elif index + count <= self.capacity:
                fields[field_name] = source[index : index + count].clone()
            else:
                split = self.capacity - index
                fields[field_name] = torch.cat(
                    [source[index:], source[: count - split]], dim=0
                ).clone()
        return end_ptr, fields

    def _gather_packed_rows_reference(
        self, indices: torch.Tensor, packed: torch.Tensor
    ) -> None:
        if self._gpu_scalars is None:
            torch.index_select(self._gpu_storage, 0, indices, out=packed)
            return
        rows = int(indices.numel())
        scratch = self._gather_scratch
        scalar_scratch = self._scalar_scratch
        if scratch is None or scratch.shape[0] != rows:
            scratch = torch.empty(
                (rows, self._storage_width),
                dtype=self._storage_dtype,
                device=self._device,
            )
        if scalar_scratch is None or scalar_scratch.shape[0] != rows:
            scalar_scratch = torch.empty((rows, 3), dtype=torch.float32, device=self._device)
        torch.index_select(self._gpu_storage, 0, indices, out=scratch)
        packed.copy_(scratch)
        torch.index_select(self._gpu_scalars, 0, indices, out=scalar_scratch)
        packed[:, self._scalar_sl].copy_(scalar_scratch)

    def _verify_compact_startup(self, indices, target, vis_ptr, mask=None, tables=None):
        """Compare the first raw/direct gather to eager, including signed zero bits."""
        n = min(256, indices.numel())
        ref = {
            key: torch.empty_like(val[:n])
            for key, val in self._slot_batch_view(0).items()
            if key != "nstep_vec_rewards"
        }
        self._gather_compact(indices[:n], ref, vis_ptr)
        if mask is not None:
            ref.pop("next_critic")  # unused in the direct n-step learner
            for key, table in (
                ("actions", "action"), ("obs", "actor"), ("next_obs", "actor"),
                ("nstep_mid_obs", "actor"), ("nstep_next_obs", "actor"),
                ("critic", "critic"), ("nstep_next_critic", "critic"),
            ):
                perm, sign = tables[table]
                x = ref[key].reshape(n, -1, perm.numel())
                x.copy_(torch.where(mask[:n, None, None], x.index_select(2, perm) * sign, x))
        for key, expected in ref.items():
            if not torch.equal(expected.view(torch.int32), target[key][:n].view(torch.int32)):
                raise RuntimeError(f"Compact Triton startup bitwise mismatch in {key}")

    def _verify_triton_startup(self, indices: torch.Tensor, slot: int) -> None:
        check_n = min(256, int(indices.numel()))
        if check_n == 0:
            self._triton_startup_verified = True
            return
        sub_idx = indices[:check_n]
        first_ref = torch.empty(
            (check_n, self._storage_width), dtype=torch.float32, device=self._device
        )
        out_ref = torch.zeros(
            (check_n, self._nstep_slots[slot].shape[1]),
            dtype=torch.float32,
            device=self._device,
        )
        scratch_ref = torch.empty(
            (check_n, self._storage_width),
            dtype=self._storage_dtype,
            device=self._device,
        )
        scalar_ref = (
            torch.empty((check_n, 3), dtype=torch.float32, device=self._device)
            if self._gpu_scalars is not None
            else None
        )
        self._gather_packed_rows_reference(sub_idx, first_ref)
        gather_n_step(
            self._gpu_storage,
            sub_idx,
            first_ref,
            out_ref,
            scratch_ref,
            visible_ptr=self._ptr_int,
            num_envs=self.num_envs,
            n_step=self.n_step,
            layout=self,
            scalars=self._gpu_scalars,
            scalar_scratch=scalar_ref,
        )
        eq_first = bool(
            torch.equal(
                first_ref.view(torch.int32),
                self._gpu_packed[slot][:check_n].view(torch.int32),
            )
        )
        eq_out = bool(
            torch.equal(
                out_ref.view(torch.int32),
                self._nstep_slots[slot][:check_n].view(torch.int32),
            )
        )
        if not (eq_first and eq_out):
            raise RuntimeError(
                f"InProcess Triton startup bitwise mismatch "
                f"(packed_bitwise={eq_first}, nstep_bitwise={eq_out})"
            )
        self._triton_startup_verified = True

    def _slot_batch_view(self, slot: int) -> dict[str, torch.Tensor]:
        packed = self._gpu_packed[slot]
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
            assert self._nstep_cols is not None
            extra = self._nstep_slots[slot]
            for name in N_STEP_KEYS:
                if name == "nstep_next_critic" and self._critic_dim <= 0:
                    continue
                sl = self._nstep_cols[name]
                batch[name] = (
                    extra[:, sl.start]
                    if name in ("nstep_dones", "nstep_truncated")
                    else extra[:, sl]
                )
        if self._vec_reward_slots:
            batch["nstep_vec_rewards"] = self._vec_reward_slots[slot]
        return batch

    def warmup_batch(self) -> dict[str, torch.Tensor]:
        """Zero-filled batch view matching exact shapes/keys for learner graph warmup."""
        self._gpu_packed[0].zero_()
        if self._nstep_slots:
            self._nstep_slots[0].zero_()
        if self._vec_reward_slots:
            self._vec_reward_slots[0].zero_()
        batch = self._slot_batch_view(0)
        if self._c51_per is not None:
            batch["c51_per_is_weights"] = self._c51_per.warmup_is_weights()
        return batch

    def _gather_vec_rewards(self, indices: torch.Tensor, slot: int) -> None:
        if self._gpu_vec_rewards is None:
            return
        if self.n_step > 1:
            assert self._nstep_cols is not None
            from .vector_c51 import gather_n_step_vec_rewards

            nstep_active = self._nstep_slots[slot][:, self._nstep_cols["nstep_active"]]
            gather_n_step_vec_rewards(
                self._gpu_vec_rewards,
                indices,
                nstep_active,
                self._vec_reward_slots[slot],
                num_envs=self.num_envs,
                n_step=self.n_step,
                step_offsets=self._vec_step_offsets,
            )
        else:
            torch.index_select(
                self._gpu_vec_rewards, 0, indices, out=self._vec_reward_slots[slot][:, 0, :]
            )

    _FUSED_MIRROR_KEYS = (
        "obs",
        "next_obs",
        "critic",
        "next_critic",
        "actions",
        "rewards",
        "dones",
        "truncated",
        "nstep_rewards",
        "nstep_active",
        "nstep_dones",
        "nstep_truncated",
        "nstep_next_obs",
        "nstep_next_critic",
        "nstep_mid_obs",
    )

    def _sample_indices(
        self, tick_id: int, vis_ptr: int, vis_size: int, use_override: bool
    ) -> torch.Tensor:
        if self.compact_replay:
            # Draw logical ages before PER. UniLab uniform draws do not apply
            # a physical offset, even when current_ptr has wrapped.
            oldest = vis_ptr - vis_size
            vis_size -= self.num_envs
            if vis_size <= 0:
                raise ValueError("compact replay needs a committed successor before sampling")
            vis_ptr = vis_size
        self._rng.manual_seed(self._base_seed + int(tick_id) * 1000003)
        draw_count = self._c51_per.candidate_count if self._c51_per is not None else self._sample_count
        if self.decay_step == 0 and use_override:
            logical = torch.randint(
                0, vis_size, (draw_count,), generator=self._rng, device=self._device
            )
            indices = (
                logical
                if vis_ptr < self.capacity
                else (vis_ptr - vis_size + logical) % self.capacity
            )
        else:
            indices = sample_biased_replay_indices(
                visible_size=vis_size,
                capacity=self.capacity,
                current_ptr=vis_ptr,
                sample_count=draw_count,
                decay_step=self.decay_step,
                min_weight=self.min_weight,
                num_buckets=self.num_buckets,
                device=self._device,
                generator=self._rng,
            )
        if self.compact_replay:
            indices = (oldest + indices) % self.capacity
        if self._c51_per is not None:
            if not getattr(self._c51_per, "_external_schedule_clock", False):
                self._c51_per.update_beta_for_iteration(int(tick_id))
            indices = self._c51_per.resample_candidates(indices)
        return indices

    def _filter_fused_mirror_mask(
        self,
        indices: torch.Tensor,
        mask: torch.Tensor,
        mirror: Any,
        vis_ptr: int,
    ) -> torch.Tensor:
        """Pre-filter fused 3-step mirror mask against asymmetric joint symmetric sub-ranges."""
        checks = getattr(mirror, "_sym_checks", None)
        if not checks:
            return mask
        if self.compact_replay:
            valid = torch.ones_like(mask)
            tail = indices
            for k, (rows, active, _) in enumerate(self._compact_steps(indices, vis_ptr)):
                if k:
                    tail = torch.where(active, rows, tail)
                    if "actor" in checks:
                        cols, lows, highs, _ = checks["actor"]
                        vals = self._gpu_storage[rows[:, None], cols]
                        vals = torch.where(active[:, None], vals, 0).float()
                        valid &= ((vals >= lows) & (vals <= highs)).all(dim=-1)
            for table, (cols, lows, highs, _) in checks.items():
                if table == "critic":
                    cols = self._critic_cols[cols]
                for vals in (
                    self._gpu_storage[indices[:, None], cols],
                    self._compact_next(indices, cols),
                    self._compact_next(tail, cols),
                ):
                    valid &= ((vals.float() >= lows) & (vals.float() <= highs)).all(dim=-1)
            return mask & valid
        cap = self.capacity
        envs = self.num_envs
        frontier = (vis_ptr - 1) % cap
        initialized = vis_ptr > 0
        s1 = (indices + envs) % cap
        s2 = (indices + 2 * envs) % cap
        distance = (frontier - indices + cap) % cap
        if self._gpu_scalars is not None:
            done0 = self._gpu_scalars.index_select(0, indices)[:, 1]
            active1 = (distance >= envs) & ~(done0 > 0.5) if initialized else torch.zeros_like(mask)
            done1 = torch.where(active1, self._gpu_scalars.index_select(0, s1)[:, 1], 0.0)
            active2 = active1 & (distance >= 2 * envs) & ~(done1 > 0.5)
        else:
            done0 = self._gpu_storage.index_select(0, indices)[:, self._done_col].to(torch.float32)
            active1 = (distance >= envs) & ~(done0 > 0.5) if initialized else torch.zeros_like(mask)
            done1 = torch.where(
                active1,
                self._gpu_storage.index_select(0, s1)[:, self._done_col].to(torch.float32),
                0.0,
            )
            active2 = active1 & (distance >= 2 * envs) & ~(done1 > 0.5)
        tail_idx = torch.where(active2, s2, torch.where(active1, s1, indices))

        valid = torch.ones_like(mask, dtype=torch.bool)
        storage = self._gpu_storage
        if "actor" in checks:
            cols, lows, highs, _ = checks["actor"]
            obs_cols = self._obs_sl.start + cols
            nobs_cols = self._nobs_sl.start + cols
            for row_idx, col_idx in (
                (indices, obs_cols),
                (indices, nobs_cols),
                (tail_idx, nobs_cols),
            ):
                vals = storage[row_idx.unsqueeze(1), col_idx.unsqueeze(0)].to(torch.float32)
                valid &= ((vals >= lows) & (vals <= highs)).all(dim=-1)
            for mid_idx, mid_active in ((s1, active1), (s2, active2)):
                raw_vals = storage[mid_idx.unsqueeze(1), obs_cols.unsqueeze(0)].to(torch.float32)
                vals = torch.where(mid_active.unsqueeze(1), raw_vals, 0.0)
                valid &= ((vals >= lows) & (vals <= highs)).all(dim=-1)
        if "critic" in checks and self._critic_dim > 0:
            assert self._critic_sl is not None and self._ncritic_sl is not None
            cols, lows, highs, _ = checks["critic"]
            crit_cols = self._critic_sl.start + cols
            ncrit_cols = self._ncritic_sl.start + cols
            for row_idx, col_idx in (
                (indices, crit_cols),
                (indices, ncrit_cols),
                (tail_idx, ncrit_cols),
            ):
                vals = storage[row_idx.unsqueeze(1), col_idx.unsqueeze(0)].to(torch.float32)
                valid &= ((vals >= lows) & (vals <= highs)).all(dim=-1)
        return mask & valid

    @torch.no_grad()
    def try_sample_mirror_into_static(
        self,
        tick_id: int,
        sample_count: int,
        target: dict[str, torch.Tensor] | None,
        *,
        visible_ptr_override: int | None = None,
        visible_size_override: int | None = None,
    ) -> dict[str, torch.Tensor] | None:
        """1-pass Triton gather + mirror directly into the learner's static CUDA-graph batch."""
        from flashmimic.algorithms.mirror import ReplayMirrorTransform

        from .n_step_triton import gather_three_step_mirror_direct

        mirror = self._replay_batch_transform
        if (
            target is None
            or self.n_step != 3
            or self._critic_dim <= 0
            or self._action_dim > 64
            or self._triton_gather is None
            or not isinstance(mirror, ReplayMirrorTransform)
            or "row_extra" in target
            or int(sample_count) != self._sample_count
            or not all(
                k in target and target[k].is_contiguous() and target[k].shape[0] == self._sample_count
                for k in self._FUSED_MIRROR_KEYS
            )
        ):
            return None
        if self._device.type != "cuda" or getattr(self, "_trace_finite", False):
            self.check_nonfinite(context="before try_sample_mirror_into_static")
        vis_ptr = self._ptr_int if visible_ptr_override is None else int(visible_ptr_override)
        vis_size = self._size_int if visible_size_override is None else int(visible_size_override)
        indices = self._sample_indices(tick_id, vis_ptr, vis_size, visible_ptr_override is not None)
        if mirror._device != self._device:
            mirror._bind(self._device)
        b = self._batch_size
        n_slices = self._sample_count // b
        if n_slices == 1:
            mask = (
                torch.rand((b, 1), device=self._device, generator=mirror._generator)
                < mirror.probability
            ).squeeze(-1)
        else:
            mask = torch.cat(
                [
                    torch.rand((b, 1), device=self._device, generator=mirror._generator)
                    < mirror.probability
                    for _ in range(n_slices)
                ],
                dim=0,
            ).squeeze(-1)
        if mirror.has_asymmetric_joint_bounds:
            mask = self._filter_fused_mirror_mask(indices, mask, mirror, vis_ptr)
        gather_three_step_mirror_direct(
            self._gpu_storage,
            indices,
            mask,
            mirror._tables,
            target,
            pointer=vis_ptr,
            envs=self.num_envs,
            rb=self,
            scalars=self._gpu_scalars,
        )
        if self.compact_replay and not self._direct_startup_verified:
            self._verify_compact_startup(indices, target, vis_ptr, mask, mirror._tables)
            self._direct_startup_verified = True
        if self._gpu_vec_rewards is not None and "nstep_vec_rewards" in target:
            from .vector_c51 import gather_n_step_vec_rewards

            gather_n_step_vec_rewards(
                self._gpu_vec_rewards,
                indices,
                target["nstep_active"],
                target["nstep_vec_rewards"],
                num_envs=self.num_envs,
                n_step=self.n_step,
                step_offsets=self._vec_step_offsets,
            )
        if self._c51_per is not None and "c51_per_is_weights" in target:
            target["c51_per_is_weights"].copy_(self._c51_per.last_is_weights)
        if self._device.type == "cuda":
            self._apply_nonfinite_latch_to_batch(target)
        mirror.calls += n_slices
        mirror.fused_fields += 8 * n_slices
        return target

    @torch.no_grad()
    def sample_raw_batch(
        self,
        tick_id: int,
        sample_count: int,
        *,
        slot: int = 0,
        visible_ptr_override: int | None = None,
        visible_size_override: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Sample and gather a batch into ``slot`` prior to optional ``replay_batch_transform``."""
        if int(sample_count) != self._sample_count:
            raise ValueError(f"Expected sample_count={self._sample_count}, got {sample_count}")
        if self._device.type != "cuda" or getattr(self, "_trace_finite", False):
            self.check_nonfinite(context="before sample_raw_batch")
        vis_ptr = self._ptr_int if visible_ptr_override is None else int(visible_ptr_override)
        vis_size = self._size_int if visible_size_override is None else int(visible_size_override)
        indices = self._sample_indices(tick_id, vis_ptr, vis_size, visible_ptr_override is not None)
        if self.compact_replay and slot == 1 and len(self._gpu_packed) == 1:
            for buffers in (self._gpu_packed, self._nstep_slots, self._vec_reward_slots):
                if buffers:
                    buffers.append(torch.zeros_like(buffers[0]))
        if self.compact_replay:
            target = self._slot_batch_view(slot)
            if self._triton_gather is None:
                self._gather_compact(indices, target, vis_ptr)
            else:
                self._triton_gather(self, indices, target, vis_ptr)
                if not self._triton_startup_verified:
                    self._verify_compact_startup(indices, target, vis_ptr)
                    self._triton_startup_verified = True
        elif self.n_step > 1:
            if self._triton_gather is not None:
                self._triton_gather(
                    self._gpu_storage,
                    indices,
                    self._gpu_packed[slot],
                    self._nstep_slots[slot],
                    pointer=vis_ptr,
                    envs=self.num_envs,
                    rb=self,
                    scalars=self._gpu_scalars,
                )
                if not self._triton_startup_verified:
                    self._verify_triton_startup(indices, slot)
                self._gather_vec_rewards(indices, slot)
                batch_view = self._slot_batch_view(slot)
                if self._device.type == "cuda":
                    self._apply_nonfinite_latch_to_batch(batch_view)
                return batch_view
            self._gather_packed_rows_reference(indices, self._gpu_packed[slot])
            if self._nstep_scratch is None:
                self._nstep_scratch = torch.empty(
                    (self._sample_count, self._storage_width),
                    dtype=self._storage_dtype,
                    device=self._device,
                )
            gather_n_step(
                self._gpu_storage,
                indices,
                self._gpu_packed[slot],
                self._nstep_slots[slot],
                self._nstep_scratch,
                visible_ptr=vis_ptr,
                num_envs=self.num_envs,
                n_step=self.n_step,
                layout=self,
                scalars=self._gpu_scalars,
                scalar_scratch=self._scalar_scratch,
            )
        else:
            self._gather_packed_rows_reference(indices, self._gpu_packed[slot])
        self._gather_vec_rewards(indices, slot)
        batch_view = self._slot_batch_view(slot)
        if self._device.type == "cuda":
            self._apply_nonfinite_latch_to_batch(batch_view)
        return batch_view

    @torch.no_grad()
    def apply_transform(self, raw_batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Apply optional ``replay_batch_transform`` per minibatch slice."""
        if self._replay_batch_transform is None:
            return raw_batch
        b = self._batch_size
        rows = next(iter(raw_batch.values())).shape[0]
        if rows % b != 0:
            raise ValueError(f"large batch rows {rows} not a multiple of batch_size {b}")
        if rows == b:
            return self._replay_batch_transform(raw_batch)
        parts = [
            self._replay_batch_transform({k: v[s : s + b] for k, v in raw_batch.items()})
            for s in range(0, rows, b)
        ]
        return {k: torch.cat([p[k] for p in parts], dim=0) for k in parts[0]}

    @torch.no_grad()
    def sample_batch(
        self, tick_id: int, sample_count: int, *, slot: int = 0
    ) -> dict[str, torch.Tensor]:
        raw = self.sample_raw_batch(tick_id, sample_count, slot=slot)
        return self.apply_transform(raw)

    def retained_state(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            "replay_buffer_id": id(self),
            "storage_dtype": str(self._storage_dtype).removeprefix("torch."),
            "storage_data_ptr": int(self._gpu_storage.data_ptr()),
            "batch_data_ptrs": [int(s.data_ptr()) for s in self._gpu_packed],
            "published_ptr": int(self._ptr_int),
            "committed_ptr": int(self._ptr_int),
            "committed_size": int(self._size_int),
            "n_step": int(self.n_step),
            "base_seed": int(self._base_seed),
        }
        if self._gpu_scalars is not None:
            state["scalars_data_ptr"] = int(self._gpu_scalars.data_ptr())
        if self._nstep_slots:
            state["nstep_data_ptrs"] = [int(s.data_ptr()) for s in self._nstep_slots]
        if self._gpu_vec_rewards is not None:
            state["vec_rewards_data_ptr"] = int(self._gpu_vec_rewards.data_ptr())
            state["vec_reward_slot_ptrs"] = [int(s.data_ptr()) for s in self._vec_reward_slots]
        return state

    def close(self) -> None:
        self._gpu_packed.clear()
        self._nstep_slots.clear()
        self._vec_reward_slots.clear()
        self._gather_scratch = None
        self._scalar_scratch = None
        self._nstep_scratch = None
        self._gpu_scalars = None
        if self.compact_replay:
            self._term_storage = None
            self._term_slot = None
            self._critic_cols = None
        if self._c51_per is not None:
            self._c51_per.close()
        self._gpu_vec_rewards = None


__all__ = [
    "InProcessDeviceReplayBuffer",
    "REPLAY_CLAMP_FIELD_INDEX",
    "REPLAY_CLAMP_LIMIT_OBS",
    "REPLAY_CLAMP_LIMIT_SCALAR_REWARD",
    "REPLAY_CLAMP_LIMIT_VEC_REWARD",
    "REPLAY_NONFINITE_ACTIONS",
    "REPLAY_NONFINITE_CRITIC",
    "REPLAY_NONFINITE_DONES",
    "REPLAY_NONFINITE_FIELD_NAMES",
    "REPLAY_NONFINITE_NEXT_CRITIC",
    "REPLAY_NONFINITE_NEXT_OBS",
    "REPLAY_NONFINITE_OBS",
    "REPLAY_NONFINITE_REWARDS",
    "REPLAY_NONFINITE_TRUNCATED",
    "REPLAY_NONFINITE_VEC_REWARDS",
    "build_replay_batch_transform",
    "decode_replay_nonfinite_mask",
    "normalize_replay_storage_dtype",
    "replay_storage_bytes",
]
