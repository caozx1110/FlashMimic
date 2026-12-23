"""In-process GPU replay ring buffer with FP16 storage, 3-step Triton gather, PER, and mirror transform."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import torch
from unilab.rl.algos.flash_sac.replay import sample_biased_replay_indices
from unilab.rl.runtime.ipc.replay_pipelines.device import _ring_spans

from .c51_per import C51PERConfig, C51PrioritizedSampler
from .n_step import (
    N_STEP_KEYS,
    TD_LAMBDA_KEYS,
    gather_n_step,
    n_step_columns,
)

_SCALAR_INDEX = {"rewards": 0, "dones": 1, "truncated": 2}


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
        all_horizons: bool = False,
        decay_step: int = 0,
        min_weight: float = 0.1,
        num_buckets: int = 2000,
        replay_batch_transform: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]] | None = None,
        c51_per_cfg: C51PERConfig | None = None,
        seed: int = 0,
        vec_reward_dim: int = 0,
    ) -> None:
        self.capacity = int(capacity)
        self.num_envs = int(num_envs)
        self._obs_dim = int(obs_dim)
        self._action_dim = int(action_dim)
        self._critic_dim = int(critic_dim)
        self._sample_count = int(sample_count)
        self._batch_size = int(batch_size)
        self._device = torch.device(device)
        self._storage_dtype = normalize_replay_storage_dtype(storage_dtype)
        self.n_step = int(n_step)
        self.all_horizons = bool(all_horizons)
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

        self._storage_width = 2 * self._obs_dim + self._action_dim + 3 + 2 * self._critic_dim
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
        if self._storage_dtype != torch.float32:
            self._gpu_scalars: torch.Tensor | None = torch.empty(
                (self.capacity, 3), dtype=torch.float32, device=self._device
            )
        else:
            self._gpu_scalars = None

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
                for _ in range(2)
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
                (self._sample_count, self._storage_width),
                dtype=torch.float32,
                device=self._device,
            )
            for _ in range(2)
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
                if self.all_horizons:
                    raise ValueError("Triton replay packing does not support all_horizons")
                if self.n_step != 3:
                    raise ValueError("Triton replay packing requires n_step=3")
                if self._device.type != "cuda":
                    raise ValueError("Triton replay packing requires a CUDA device")
                from .n_step_triton import gather_three_step_triton

                self._triton_gather = gather_three_step_triton
            self._nstep_cols = n_step_columns(
                n_step=self.n_step,
                obs_dim=self._obs_dim,
                critic_dim=self._critic_dim,
                all_horizons=self.all_horizons,
            )
            nstep_width = self._nstep_cols["_width"].stop
            self._nstep_slots = [
                torch.zeros(
                    (self._sample_count, nstep_width),
                    dtype=torch.float32,
                    device=self._device,
                )
                for _ in range(2)
            ]

        need_scratch = self._triton_gather is None and (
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
        self._rng = torch.Generator(device=self._device)
        self._rng.manual_seed(self._base_seed)

        ring_bytes, scalar_bytes = replay_storage_bytes(
            capacity=self.capacity,
            storage_width=self._storage_width,
            storage_dtype=self._storage_dtype,
        )
        self._ring_bytes = ring_bytes
        self._scalar_bytes = scalar_bytes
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
        """Write one full env step directly into the GPU ring with zero host sync."""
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

        if count == self.num_envs:
            scalars_3 = self._add_scalars_buf
        else:
            scalars_3 = torch.empty((count, 3), dtype=torch.float32, device=self._device)
        scalars_3[:, 0].copy_(rewards)
        scalars_3[:, 1].copy_(dones)
        scalars_3[:, 2].copy_(truncated)

        start = self._ptr_int
        end = start + count
        src_off = 0
        for dst_off, length in _ring_spans(start, end, self.capacity):
            dst = self._gpu_storage[dst_off : dst_off + length]
            s_sl = slice(src_off, src_off + length)
            dst[:, self._obs_sl].copy_(obs[s_sl])
            dst[:, self._nobs_sl].copy_(eff_next_obs[s_sl])
            dst[:, self._act_sl].copy_(actions[s_sl])
            if self._gpu_scalars is not None:
                self._gpu_scalars[dst_off : dst_off + length].copy_(scalars_3[s_sl])
            else:
                dst[:, self._scalar_sl].copy_(scalars_3[s_sl])
            if self._critic_dim > 0:
                assert critic is not None and eff_next_critic is not None
                assert self._critic_sl is not None and self._ncritic_sl is not None
                dst[:, self._critic_sl].copy_(critic[s_sl])
                dst[:, self._ncritic_sl].copy_(eff_next_critic[s_sl])
            if self._gpu_vec_rewards is not None:
                assert vec_rewards is not None
                self._gpu_vec_rewards[dst_off : dst_off + length].copy_(vec_rewards[s_sl])
            src_off += length

        if self._c51_per is not None:
            self._c51_per.initialize_ring_spans(start, end)

        self._ptr_int = end
        self._size_int = min(self.capacity, self._size_int + count)
        self.ptr[0] = self._ptr_int
        self.size[0] = self._size_int

    def _device_field_view(self, field_name: str) -> torch.Tensor:
        if self._gpu_scalars is not None and field_name in _SCALAR_INDEX:
            return self._gpu_scalars[:, _SCALAR_INDEX[field_name]]
        return self.field_view(self._gpu_storage, field_name)

    @torch.no_grad()
    def read_committed_fields(
        self,
        field_names: tuple[str, ...],
        *,
        start_ptr: int,
    ) -> tuple[int, dict[str, torch.Tensor]]:
        """Read committed ring rows from ``start_ptr`` to the current write pointer."""
        end_ptr = self._ptr_int
        count = min(max(end_ptr - int(start_ptr), 0), self.capacity)
        field_start = end_ptr - count
        index = field_start % self.capacity
        fields: dict[str, torch.Tensor] = {}
        for field_name in field_names:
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
            all_horizons=self.all_horizons,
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
            keys = N_STEP_KEYS + (TD_LAMBDA_KEYS if self.all_horizons else ())
            for name in keys:
                if (
                    name in ("nstep_next_critic", "nstep_all_next_critic")
                    and self._critic_dim <= 0
                ):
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
        if self._c51_per is not None:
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
            or self.all_horizons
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
        vis_ptr = self._ptr_int if visible_ptr_override is None else int(visible_ptr_override)
        vis_size = self._size_int if visible_size_override is None else int(visible_size_override)
        indices = self._sample_indices(tick_id, vis_ptr, vis_size, visible_ptr_override is not None)
        if self.n_step > 1:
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
                return self._slot_batch_view(slot)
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
                all_horizons=self.all_horizons,
            )
        else:
            self._gather_packed_rows_reference(indices, self._gpu_packed[slot])
        self._gather_vec_rewards(indices, slot)
        return self._slot_batch_view(slot)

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
        if self._c51_per is not None:
            self._c51_per.close()
        self._gpu_vec_rewards = None


__all__ = [
    "InProcessDeviceReplayBuffer",
    "build_replay_batch_transform",
    "normalize_replay_storage_dtype",
    "replay_storage_bytes",
]
