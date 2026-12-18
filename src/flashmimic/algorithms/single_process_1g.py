"""Single-process zero-MPS dual-stream 1-GPU FlashSAC runner.

Enabled by default in FlashMimic training (``training.single_process_1g.enabled: true``
or ``FLASHMIMIC_SINGLE_PROCESS_1G=1``; pass ``--no-single-process-1g`` to fall back to
multi-process collection). Eliminates 2-process CUDA MPS, cross-process IPC ring copies,
and background replay daemon threads by running Env + Actor inference + GPU FP16
ReplayBuffer + Learner whole-cycle CUDA Graph in a single Python process and single
CUDA context on one GPU.

Preserves 100% of single-GPU FlashSAC algorithmic semantics and lifecycle invariants:
- ``StepUpdateGraph`` + ``SkipTok`` + ``ObsGraph``;
- Static CUDA-Graph Actor inference (sharing live ``learner.actor`` + ``obs_normalizer``
  tensors in-process with zero weight copies and sync-free zeta-repeat exploration);
- Direct in-process GPU FP16 (or FP32) replay ring with authoritative FP32 scalars,
  ``n_step=3`` 1-pass Triton gather (with startup bitwise parity gate & PyTorch
  fallback), and fused ``ReplayMirrorTransform``;
- Whole-cycle static Learner CUDA Graph;
- ``FLASHMIMIC_LOOP_TRIM``, ``FLASHMIMIC_SKIP_FIXED_REWARD_STATS``, ``ActorEMA``,
  ``target_entropy_anneal``, ``gamma_ramp``, ``AsyncCheckpoint``, lifecycle hooks,
  and checkpoint resume prefill invariants.
"""

from __future__ import annotations

import copy
import gc
import json
import os
import statistics
import time
from collections import defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
from unilab.base.contracts.env import get_algo_capabilities, get_backend_runtime_diagnostics
from unilab.base.contracts.observations import split_obs_dict
from unilab.rl.algos.common.normalization import EmpiricalNormalization
from unilab.rl.algos.flash_sac.replay import sample_biased_replay_indices
from unilab.rl.logging import OffPolicyLogger
from unilab.rl.logging.metrics_drain import RewardComponentWindow
from unilab.rl.runtime.collector_timing import extract_env_step_breakdown_timing_ms
from unilab.rl.runtime.device import sync_device
from unilab.rl.runtime.ipc.replay_pipelines.device import _ring_spans
from unilab.rl.runtime.offpolicy.metrics import CollectorMetrics
from unilab.rl.runtime.offpolicy.runner import (
    build_offpolicy_sample_info,
    replay_buffer_ready_for_learning,
)
from unilab.rl.runtime.offpolicy.thread_budget import format_torch_thread_runtime
from unilab.rl.runtime.offpolicy.warmup import (
    OffPolicyWarmupContext,
    capture_rng_state,
    restore_rng_state,
)
from unilab.rl.runtime.offpolicy.worker import (
    COLLECTOR_TIMING_KEYS,
    _record_phase_ms,
    _record_timing_ms,
    sample_offpolicy_actions,
    timeout_bootstrap_mask,
)
from unilab.rl.runtime.seed import apply_worker_seed, derive_worker_seed
from unilab.rl.runtime.tf32 import format_tf32_matmul

from .c51_per import C51PERConfig, C51PrioritizedSampler, parse_c51_per_config
from flashmimic.plugins.async_cpu_to.config import AsyncCpuToConfig, parse_async_cpu_to_config
from .lifecycle import (
    publish_lifecycle_state,
    publish_retention_check,
)
from .loop_trim import (
    SonicFastOffPolicyLogger,
    loop_trim_enabled,
    loop_trim_logger_stats,
    should_skip_fixed_reward_stats,
)
from .n_step import (
    N_STEP_KEYS,
    TD_LAMBDA_KEYS,
    gather_n_step,
    n_step_columns,
)
from .replay import (
    build_replay_batch_transform,
    normalize_replay_storage_dtype,
    replay_storage_bytes,
)
from .runner import LifecycleStop, SonicDoubleBufferRunner

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_SCALAR_INDEX = {"rewards": 0, "dones": 1, "truncated": 2}


@dataclass(frozen=True)
class SingleProcess1GConfig:
    """Validated configuration for opt-in single-process zero-MPS 1-GPU runner."""

    enabled: bool = False
    inference_cudagraph: bool = True
    pacing_mode: str = "event_lag1"  # "event_lag1" | "sync_each_step"
    prefetch_stream: bool = False
    infer_amp: bool = False
    overlap_streams: bool = False
    wall_clock_checkpoint_secs: tuple[float, ...] = ()

    def manifest(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "inference_cudagraph": self.inference_cudagraph,
            "pacing_mode": self.pacing_mode,
            "prefetch_stream": self.prefetch_stream,
            "infer_amp": self.infer_amp,
            "overlap_streams": self.overlap_streams,
            "wall_clock_checkpoint_secs": [float(x) for x in self.wall_clock_checkpoint_secs],
        }


def single_process_1g_env_enabled() -> bool:
    from flashmimic.runtime import env_flag

    return env_flag("FLASHMIMIC_SINGLE_PROCESS_1G", default=True)


def parse_single_process_1g_config(
    cfg: DictConfig | Mapping[str, Any] | None,
) -> SingleProcess1GConfig:
    """Parse ``training.single_process_1g`` and ``FLASHMIMIC_SINGLE_PROCESS_1G`` (default ON)."""
    raw: Any = None
    if cfg is not None:
        if isinstance(cfg, DictConfig):
            raw = OmegaConf.select(cfg, "training.single_process_1g", default=None)
            if isinstance(raw, DictConfig):
                raw = OmegaConf.to_container(raw, resolve=True)
        elif isinstance(cfg, Mapping):
            training = cfg.get("training")
            raw = (
                training.get("single_process_1g")
                if isinstance(training, Mapping)
                else cfg.get("single_process_1g")
            )
    explicit_env = os.environ.get("FLASHMIMIC_SINGLE_PROCESS_1G")
    env_on = single_process_1g_env_enabled()
    if explicit_env is not None and explicit_env.strip() != "" and not env_on:
        return SingleProcess1GConfig(enabled=False)
    if raw is None:
        if not env_on:
            return SingleProcess1GConfig(enabled=False)
        raw = {"enabled": True}
    elif isinstance(raw, bool):
        raw = {"enabled": raw}
    elif isinstance(raw, Mapping):
        raw = dict(raw)
        if "enabled" not in raw:
            raw["enabled"] = env_on
    else:
        raise TypeError(f"training.single_process_1g must be a bool or mapping, got {raw!r}")

    enabled = bool(raw.get("enabled", True))
    if not enabled:
        return SingleProcess1GConfig(enabled=False)

    pacing_env = os.environ.get("FLASHMIMIC_SINGLE_PROCESS_1G_PACING")
    pacing_mode = str(pacing_env or raw.get("pacing_mode", "event_lag1")).strip().lower()
    if pacing_mode not in ("event_lag1", "sync_each_step"):
        raise ValueError(
            f"Unsupported single_process_1g.pacing_mode={pacing_mode!r}; "
            "expected 'event_lag1' or 'sync_each_step'"
        )
    prefetch_env = os.environ.get("FLASHMIMIC_SINGLE_PROCESS_1G_PREFETCH_STREAM")
    if prefetch_env is not None and prefetch_env.strip() != "":
        prefetch_stream = prefetch_env.strip().lower() in _TRUTHY
    else:
        prefetch_stream = bool(raw.get("prefetch_stream", False))

    infer_cg_env = os.environ.get("FLASHMIMIC_SINGLE_PROCESS_1G_INFER_GRAPH")
    if infer_cg_env is not None and infer_cg_env.strip() != "":
        inference_cudagraph = infer_cg_env.strip().lower() in _TRUTHY
    else:
        inference_cudagraph = bool(raw.get("inference_cudagraph", True))

    infer_amp_env = os.environ.get("FLASHMIMIC_SINGLE_PROCESS_1G_INFER_AMP")
    if infer_amp_env is not None and infer_amp_env.strip() != "":
        infer_amp = infer_amp_env.strip().lower() in _TRUTHY
    else:
        infer_amp = bool(raw.get("infer_amp", True))

    overlap_env = os.environ.get("FLASHMIMIC_SINGLE_PROCESS_1G_OVERLAP")
    if overlap_env is not None and overlap_env.strip() != "":
        overlap_streams = overlap_env.strip().lower() in _TRUTHY
    else:
        overlap_streams = bool(raw.get("overlap_streams", True))

    raw_wc = raw.get("wall_clock_checkpoint_secs")
    wc_secs: tuple[float, ...] = ()
    if raw_wc is not None:
        if isinstance(raw_wc, (int, float)):
            wc_list = [float(raw_wc)]
        elif isinstance(raw_wc, str):
            wc_list = [float(tok.strip()) for tok in raw_wc.split(",") if tok.strip()]
        else:
            wc_list = [float(x) for x in raw_wc]
        if any(x <= 0.0 for x in wc_list):
            raise ValueError(f"wall_clock_checkpoint_secs must all be > 0, got {wc_list}")
        wc_secs = tuple(sorted(wc_list))

    return SingleProcess1GConfig(
        enabled=True,
        inference_cudagraph=inference_cudagraph,
        pacing_mode=pacing_mode,
        prefetch_stream=prefetch_stream,
        infer_amp=infer_amp,
        overlap_streams=overlap_streams,
        wall_clock_checkpoint_secs=wc_secs,
    )


def is_single_process_1g_enabled(cfg: DictConfig | Mapping[str, Any] | None) -> bool:
    return parse_single_process_1g_config(cfg).enabled


# ---------------------------------------------------------------------------
# In-process GPU Replay Buffer (Zero IPC, Zero Ingress Slots, Zero Daemon)
# ---------------------------------------------------------------------------


class InProcessDeviceReplayBuffer:
    """Direct single-process GPU replay ring + sampler preserving exact UniLab layout.

    Supports FP16 mixed-precision ring storage (with authoritative FP32 scalars),
    age-biased sampling, ``n_step=3`` 1-pass Triton gather (with 1-shot startup
    bitwise parity check and PyTorch fallback), and ``replay_batch_transform``
    (e.g. ``MirrorFuse``).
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

        # Match UniLab ReplayBuffer._init_packed_layout column slices verbatim.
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
            self._critic_sl = slice(c, c + self._critic_dim)
            c += self._critic_dim
            self._ncritic_sl = slice(c, c + self._critic_dim)
            c += self._critic_dim
        else:
            self._critic_sl = None
            self._ncritic_sl = None

        # Keep UniLab-compatible tensor counters for runner/audit hooks.
        self.ptr = torch.zeros(1, dtype=torch.int64)
        self.size = torch.zeros(1, dtype=torch.int64)
        self._ptr_int = 0
        self._size_int = 0

        # Allocate GPU ring storage (+ authoritative FP32 scalars when FP16).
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

        # Optional independent parallel ring for Vector-C51 multi-channel rewards (0 Triton intrusion).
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

        # Allocate output sample slots (2 slots allow optional prefetch stream overlap).
        self._gpu_packed: list[torch.Tensor] = [
            torch.zeros(
                (self._sample_count, self._storage_width),
                dtype=torch.float32,
                device=self._device,
            )
            for _ in range(2)
        ]

        # n-step buffers & Triton 1-pass wide-row gather setup.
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

        # Pre-allocated scalar stack scratch (num_envs, 3) for add_step to avoid allocs.
        self._add_scalars_buf = torch.empty(
            (self.num_envs, 3), dtype=torch.float32, device=self._device
        )

        # Deterministic per-tick RNG generator matching DeviceReplayPipeline.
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
        """Write one full env step directly into the GPU ring (zero IPC, zero host sync)."""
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

        # Sync-free terminal observation patch (never calls terminal_mask.any()).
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
        """In-process equivalent of ``DeviceReplayPipeline.read_committed_fields``."""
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
        print(
            f"[SingleProc1GReplay] Triton 1-pass wide-row gather startup bitwise check PASSED "
            f"(sw={self._storage_width} ow={self._nstep_slots[slot].shape[1]} "
            f"dtype={str(self._storage_dtype).removeprefix('torch.')} rows_checked={check_n})",
            flush=True,
        )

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
        "obs", "next_obs", "critic", "next_critic", "actions", "rewards", "dones", "truncated",
        "nstep_rewards", "nstep_active", "nstep_dones", "nstep_truncated",
        "nstep_next_obs", "nstep_next_critic", "nstep_mid_obs",
    )

    def _sample_indices(self, tick_id: int, vis_ptr: int, vis_size: int, use_override: bool) -> torch.Tensor:
        self._rng.manual_seed(self._base_seed + int(tick_id) * 1000003)
        draw_count = self._c51_per.candidate_count if self._c51_per is not None else self._sample_count
        if self.decay_step == 0 and use_override:
            logical = torch.randint(0, vis_size, (draw_count,), generator=self._rng, device=self._device)
            indices = logical if vis_ptr < self.capacity else (vis_ptr - vis_size + logical) % self.capacity
        else:
            indices = sample_biased_replay_indices(
                visible_size=vis_size, capacity=self.capacity, current_ptr=vis_ptr,
                sample_count=draw_count, decay_step=self.decay_step, min_weight=self.min_weight,
                num_buckets=self.num_buckets, device=self._device, generator=self._rng,
            )
        if self._c51_per is not None:
            self._c51_per.update_beta_for_iteration(int(tick_id))
            indices = self._c51_per.resample_candidates(indices)
        return indices

    @torch.no_grad()
    def try_sample_mirror_into_static(
        self, tick_id: int, sample_count: int, target: dict[str, torch.Tensor] | None, *,
        visible_ptr_override: int | None = None, visible_size_override: int | None = None,
    ) -> dict[str, torch.Tensor] | None:
        """Opt-in (SONIC_FUSE_REPLAY_MIRROR=1) 1-pass gather+mirror directly into learner static_batch."""
        from flashmimic.algorithms.mirror import ReplayMirrorTransform
        from .n_step_triton import gather_three_step_mirror_direct

        mirror = self._replay_batch_transform
        if (
            target is None or self.n_step != 3 or self.all_horizons or self._critic_dim <= 0
            or self._action_dim > 64 or self._triton_gather is None
            or not isinstance(mirror, ReplayMirrorTransform) or "row_extra" in target
            or int(sample_count) != self._sample_count
            or not all(k in target and target[k].is_contiguous() and target[k].shape[0] == self._sample_count for k in self._FUSED_MIRROR_KEYS)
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
            mask = (torch.rand((b, 1), device=self._device, generator=mirror._generator) < mirror.probability).squeeze(-1)
        else:
            mask = torch.cat([torch.rand((b, 1), device=self._device, generator=mirror._generator) < mirror.probability for _ in range(n_slices)], dim=0).squeeze(-1)
        gather_three_step_mirror_direct(
            self._gpu_storage, indices, mask, mirror._tables, target,
            pointer=vis_ptr, envs=self.num_envs, rb=self, scalars=self._gpu_scalars,
        )
        if self._gpu_vec_rewards is not None and "nstep_vec_rewards" in target:
            from .vector_c51 import gather_n_step_vec_rewards
            gather_n_step_vec_rewards(
                self._gpu_vec_rewards, indices, target["nstep_active"], target["nstep_vec_rewards"],
                num_envs=self.num_envs, n_step=self.n_step, step_offsets=self._vec_step_offsets,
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
        """Sample + gather a batch into ``slot`` (before optional ``replay_batch_transform``).

        When ``visible_ptr_override`` / ``visible_size_override`` are provided (used by
        concurrent 2-stream overlap so sampling strictly excludes the active write slice
        ``[safe_ptr % cap .. (safe_ptr + num_envs) % cap)``), physical ring indices are
        mapped strictly into ``[safe_ptr - safe_size .. safe_ptr - 1] (mod capacity)``.
        """
        if int(sample_count) != self._sample_count:
            raise ValueError(
                f"Expected sample_count={self._sample_count}, got {sample_count}"
            )
        vis_ptr = self._ptr_int if visible_ptr_override is None else int(visible_ptr_override)
        vis_size = self._size_int if visible_size_override is None else int(visible_size_override)
        indices = self._sample_indices(tick_id, vis_ptr, vis_size, visible_ptr_override is not None)
        if self.n_step > 1:
            if self._triton_gather is not None:
                try:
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
                except Exception as exc:
                    self._triton_fallback_reason = f"{type(exc).__name__}: {exc}"
                    self._triton_gather = None
                    print(
                        f"[SingleProc1GReplay] Triton gather fallback to PyTorch: "
                        f"{self._triton_fallback_reason}",
                        flush=True,
                    )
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
        """Apply optional ``replay_batch_transform`` (e.g. ``MirrorFuse``) per update slice."""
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
    def sample_batch(self, tick_id: int, sample_count: int, *, slot: int = 0) -> dict[str, torch.Tensor]:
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


# ---------------------------------------------------------------------------
# In-process Zero-Copy Static CUDA-Graph Actor Inference Engine
# ---------------------------------------------------------------------------


class SingleProcessInferenceEngine:
    """In-process zero-copy Actor inference sharing live ``learner.actor`` + ``obs_normalizer``.

    Eliminates:
    - Cross-process ``SharedInferenceRing`` copies and host-side event waits;
    - ``FlashSACActor.explore``'s per-step implicit host sync (``if torch.any(reinit):``).

    Captures ``obs_normalizer(static_obs, update=False) -> actor.get_mean_and_std`` into
    a single static CUDA Graph using ``capture_begin(capture_error_mode="thread_local")``
    so it never trims or interferes with the learner whole-cycle graph pool or
    ``StepUpdateGraph`` / ``ObsGraph``.
    """

    def __init__(
        self,
        *,
        learner: Any,
        algo_type: str,
        num_envs: int,
        obs_dim: int,
        action_dim: int,
        obs_normalization: bool,
        use_cudagraph: bool = True,
        use_amp: bool = False,
    ) -> None:
        self.learner = learner
        self.algo_type = str(algo_type)
        self.device = torch.device(learner.device)
        self.num_envs = int(num_envs)
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.obs_normalization = bool(obs_normalization) and not isinstance(
            learner.obs_normalizer, nn.Identity
        )
        self.use_amp = bool(use_amp) and callable(getattr(learner, "_autocast", None))
        self._has_external_noise = getattr(learner, "exploration_noise", None) is not None
        self._zeta_cdf: torch.Tensor | None = getattr(learner.actor, "zeta_cdf", None)
        self._sync_free_explore = (
            not self._has_external_noise
            and self._zeta_cdf is not None
            and hasattr(learner.actor, "get_mean_and_std")
        )
        self.use_cudagraph = bool(
            use_cudagraph
            and self.device.type == "cuda"
            and self._sync_free_explore
        )
        self.cudagraph_captured = False
        self._graph: torch.cuda.CUDAGraph | None = None
        self._capture_stream: torch.cuda.Stream | None = None

        self._static_obs = torch.zeros(
            (self.num_envs, self.obs_dim), dtype=torch.float32, device=self.device
        )
        self._static_mean = torch.zeros(
            (self.num_envs, self.action_dim), dtype=torch.float32, device=self.device
        )
        self._static_std = torch.ones(
            (self.num_envs, self.action_dim), dtype=torch.float32, device=self.device
        )

        # Persistent sync-free zeta-repeat exploration state (no torch.any host sync).
        self._noise = torch.zeros(
            (self.num_envs, self.action_dim), dtype=torch.float32, device=self.device
        )
        self._repeat_count = torch.zeros(
            (self.num_envs,), dtype=torch.int32, device=self.device
        )
        self._repeat_target = torch.zeros(
            (self.num_envs,), dtype=torch.int32, device=self.device
        )
        self._zero_i32 = torch.zeros(
            (self.num_envs,), dtype=torch.int32, device=self.device
        )
        if self._zeta_cdf is not None:
            self._zeta_cdf = self._zeta_cdf.to(device=self.device)

        if self.use_cudagraph:
            self._capture_graph()

    def _forward_mean_std(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        actor_in = (
            cast(EmpiricalNormalization, self.learner.obs_normalizer)(obs, update=False)
            if self.obs_normalization
            else obs
        )
        if self.use_amp:
            with self.learner._autocast():
                mean, std = self.learner.actor.get_mean_and_std(actor_in, training=False)
            return mean.float(), std.float()
        return cast(
            tuple[torch.Tensor, torch.Tensor],
            self.learner.actor.get_mean_and_std(actor_in, training=False),
        )

    def _capture_graph(self) -> None:
        rng_state = capture_rng_state(str(self.device))
        try:
            with torch.no_grad(), torch.cuda.device(self.device):
                capture_stream = torch.cuda.Stream(device=self.device)
                self._capture_stream = capture_stream
                cur = torch.cuda.current_stream(self.device)
                capture_stream.wait_stream(cur)
                with torch.cuda.stream(capture_stream):
                    for _ in range(3):
                        m, s = self._forward_mean_std(self._static_obs)
                        self._static_mean.copy_(m)
                        self._static_std.copy_(s)
                cur.wait_stream(capture_stream)
                torch.cuda.synchronize(self.device)

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.stream(capture_stream):
                    graph.capture_begin(capture_error_mode="thread_local")
                    try:
                        m, s = self._forward_mean_std(self._static_obs)
                        self._static_mean.copy_(m)
                        self._static_std.copy_(s)
                    finally:
                        graph.capture_end()
                cur.wait_stream(capture_stream)
                torch.cuda.synchronize(self.device)
                self._graph = graph
                self.cudagraph_captured = True
        finally:
            restore_rng_state(rng_state)

    @torch.no_grad()
    def explore(
        self,
        obs: torch.Tensor,
        dones: torch.Tensor,
        *,
        deterministic: bool = False,
    ) -> torch.Tensor:
        if not self._sync_free_explore:
            actor_in = (
                self.learner.obs_normalizer(obs, update=False)
                if self.obs_normalization
                else obs
            )
            return cast(
                torch.Tensor,
                sample_offpolicy_actions(
                    actor=self.learner.actor,
                    algo_type=self.algo_type,
                    obs=actor_in,
                    prev_dones=dones,
                    priv_info=None,
                ),
            )
        if self._graph is not None:
            self._static_obs.copy_(obs)
            self._graph.replay()
            mean, std = self._static_mean, self._static_std
        else:
            mean, std = self._forward_mean_std(obs)
        if deterministic:
            return torch.tanh(mean)
        assert self._zeta_cdf is not None
        done_mask = dones.reshape(-1) > 0.5
        reinit = (
            done_mask
            | (self._repeat_count <= 0)
            | (self._repeat_count >= self._repeat_target)
        )
        new_noise = torch.randn_like(mean)
        draws = torch.rand(self.num_envs, device=self.device)
        new_target = torch.searchsorted(self._zeta_cdf, draws).to(torch.int32) + 1
        torch.where(reinit.unsqueeze(-1), new_noise, self._noise, out=self._noise)
        torch.where(reinit, new_target, self._repeat_target, out=self._repeat_target)
        torch.where(reinit, self._zero_i32, self._repeat_count, out=self._repeat_count)
        actions = torch.tanh(mean + std * self._noise)
        self._repeat_count.add_(1)
        return actions


# ---------------------------------------------------------------------------
# SingleProcessFlashSACRunner
# ---------------------------------------------------------------------------


class SingleProcessFlashSACRunner(SonicDoubleBufferRunner):
    """Single-process zero-MPS serial full-static-graph 1-GPU FlashSAC runner.

    Reuses ``SonicDoubleBufferRunner`` lifecycle hooks, async checkpointing,
    runtime-manifest persistence, ``SONIC_LOOP_TRIM=1`` and
    ``SONIC_SKIP_FIXED_REWARD_STATS=1``.
    """

    def __init__(
        self,
        *args: Any,
        single_process_cfg: SingleProcess1GConfig,
        replay_storage_dtype: str | torch.dtype = "float32",
        replay_n_step: int = 1,
        replay_triton_pack: bool = False,
        replay_all_horizons: bool = False,
        replay_decay_step: int = 0,
        replay_min_weight: float = 0.1,
        replay_num_buckets: int = 2000,
        replay_batch_transform: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]] | None = None,
        c51_per_cfg: C51PERConfig | None = None,
        step_profiler: Any | None = None,
        replay_vec_reward_dim: int = 0,
        async_cpu_to_cfg: AsyncCpuToConfig | None = None,
        async_cpu_to_full_cfg: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if not single_process_cfg.enabled:
            raise ValueError("SingleProcessFlashSACRunner requires single_process_cfg.enabled=True")
        if self.dp_sync is not None:
            raise ValueError("SingleProcessFlashSACRunner supports single-GPU (world_size=1) only")
        if int(self.env_steps_per_sync) != 1:
            raise ValueError(
                f"SingleProcessFlashSACRunner requires env_steps_per_sync=1, got {self.env_steps_per_sync}"
            )
        self.single_process_cfg = single_process_cfg
        self._sp_storage_dtype = normalize_replay_storage_dtype(replay_storage_dtype)
        self._sp_n_step = int(replay_n_step)
        self._sp_triton_pack = bool(replay_triton_pack)
        self._sp_all_horizons = bool(replay_all_horizons)
        self._sp_decay_step = int(replay_decay_step)
        self._sp_min_weight = float(replay_min_weight)
        self._sp_num_buckets = int(replay_num_buckets)
        self._sp_batch_transform = replay_batch_transform
        self._sp_c51_per_cfg = c51_per_cfg
        self._sp_vec_reward_dim = int(replay_vec_reward_dim)
        self._sp_async_cpu_to_cfg = (
            async_cpu_to_cfg
            if (async_cpu_to_cfg is not None and async_cpu_to_cfg.enabled)
            else None
        )
        self._sp_async_cpu_to_full_cfg = (
            async_cpu_to_full_cfg if self._sp_async_cpu_to_cfg is not None else None
        )
        self.step_profiler = step_profiler

        self._sp_env: Any = None
        self._sp_replay: InProcessDeviceReplayBuffer | None = None
        self._sp_infer_engine: SingleProcessInferenceEngine | None = None
        self._sp_async_to_bridge: Any = None
        self._collector_steps_prefill = 0
        self._collector_steps_training = 0

    def _shutdown_collector(self) -> None:
        if getattr(self.learner, "_skip_deferred_cycle_metric_read", False):
            self.learner._skip_deferred_cycle_metric_read = False
        iteration, self._loop_iteration = self._loop_iteration, None
        env = self._sp_env
        if env is not None:
            sg_stats_fn = getattr(env, "step_graph_stats", None)
            if callable(sg_stats_fn):
                try:
                    sg_stats = sg_stats_fn()
                    if sg_stats is not None:
                        self.runtime_manifest["step_graph"] = sg_stats
                except Exception:
                    pass
        if iteration is not None and self._active_logger is not None:
            if getattr(self, "_loop_trim_active", False):
                self.runtime_manifest["loop_trim"] = loop_trim_logger_stats(self._active_logger)
                self._active_logger.update_runtime_manifest(
                    {"loop_trim": self.runtime_manifest["loop_trim"]}
                )
            if getattr(self, "_skip_fixed_reward_stats_active", False):
                skip_meta = {
                    "enabled": True,
                    "reward_denominator_fixed": float(
                        getattr(self.learner, "reward_denominator_fixed", 0.0)
                    ),
                    "skipped_calls": int(getattr(self, "_skip_fixed_reward_stats_calls", 0)),
                }
                self.runtime_manifest["skip_fixed_reward_stats"] = skip_meta
                self._active_logger.update_runtime_manifest({"skip_fixed_reward_stats": skip_meta})
            self._persist_iteration_evidence(iteration)

        self._sp_env = None
        async_to_bridge = self._sp_async_to_bridge
        self._sp_async_to_bridge = None
        if async_to_bridge is not None:
            try:
                self.runtime_manifest["async_cpu_to"] = async_to_bridge.manifest()
            except Exception:
                pass
            try:
                async_to_bridge.close()
            except Exception:
                pass
        if env is not None:
            try:
                cleanup = getattr(env, "cleanup", None)
                if callable(cleanup):
                    cleanup()
                else:
                    env.close()
            except Exception:
                pass
        self._sp_infer_engine = None

    def _checkpoint_lifecycle(self, *, iteration: int, log_dir: str) -> int:
        """In-process milestone lifecycle hook (no subprocess queue or daemon pause)."""
        hook = self._lifecycle_hook
        if hook is None:
            raise RuntimeError("Checkpoint lifecycle requires an injected hook")
        checkpoint_path = str((Path(log_dir) / f"model_{iteration}.pt").resolve())
        context = self._lifecycle_context(
            phase="checkpoint",
            iteration=iteration,
            log_dir=log_dir,
            checkpoint_path=checkpoint_path,
        )
        publish_lifecycle_state(context, "checkpoint_wait")
        pause_started = time.monotonic()
        stop_reasons: list[str] = []

        def request_stop(reason: str) -> None:
            if stop_reasons and stop_reasons[0] != reason:
                raise ValueError("Conflicting lifecycle stop requests")
            stop_reasons.append(reason)

        try:
            sync_device(self.device)
            replay = self._sp_replay

            def retained_state() -> dict[str, Any]:
                return {
                    "single_process_1g": True,
                    "learner_update_count": getattr(self.learner, "update_count", None),
                    "replay": replay.retained_state() if replay is not None else {},
                }

            checkpoint = Path(checkpoint_path).stat()
            context = replace(
                context,
                checkpoint_token=f"{iteration}:{checkpoint.st_mtime_ns}:{checkpoint.st_size}",
                retained_state=retained_state(),
            )
            context = replace(
                context,
                progress_publisher=partial(publish_lifecycle_state, context, "checkpoint_hook"),
                stop_request=request_stop,
            )
            context.publish_progress()
            hook(context)
            if not publish_retention_check(context, retained_state()):
                raise RuntimeError("Checkpoint hook changed retained training/replay state")
            reason = stop_reasons[0] if stop_reasons else None
            self._lifecycle_stop_reason = reason
            publish_lifecycle_state(
                context,
                "stopping" if reason is not None else "running",
                {"stop_reason": reason} if reason is not None else None,
            )
            return int(iteration)
        except BaseException as exc:
            publish_lifecycle_state(context, "failed", {"error": repr(exc)})
            raise
        finally:
            self._lifecycle_pause_seconds += time.monotonic() - pause_started

    def _finish_lifecycle_stop(self, stop: LifecycleStop) -> None:
        """Finalize single-process run cleanly after an owner lifecycle stop."""
        logger = self._active_logger
        replay = self._sp_replay
        self._shutdown_collector()
        if replay is not None:
            replay.close()
            self._sp_replay = None
        if logger is not None:
            logger.finish()
        ckpt_path = os.path.join(self._lifecycle_log_dir, f"model_{stop.iteration}.pt")
        self.last_run_summary = self._make_summary(
            "completed",
            stop.iteration,
            logger,
            self._last_logged_return,
            self._best_logged_return,
            ckpt_path,
            time.monotonic(),
            None,
        )
        self._active_logger = None

    def _prepare_learner_in_process(
        self,
        *,
        replay_buffer: InProcessDeviceReplayBuffer,
    ) -> None:
        """Warmup/compile Learner whole-cycle graph BEFORE inference/env graph capture."""
        warmup_batch = replay_buffer.warmup_batch()
        dummy_obs = torch.zeros(
            (self.num_envs, self.obs_dim), dtype=torch.float32, device=self.device
        )
        dummy_dones = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        warmup_ctx = OffPolicyWarmupContext(
            inference_observations=dummy_obs,
            inference_dones=dummy_dones,
            batch_size=self.batch_size,
            updates_per_step=self.updates_per_step,
            policy_frequency=self.policy_frequency,
            target_frequency=self.target_frequency,
            policy_before_critic=self.policy_before_critic,
            replay_batch=warmup_batch,
        )
        self.learner.prepare_for_collection(warmup_ctx)
        del dummy_obs, dummy_dones
        process = getattr(self.learner, "exploration_noise", None)
        if process is not None:
            process.reset()
        self.runtime_manifest["replay_storage"] = replay_buffer.storage_manifest
        self.runtime_manifest["cuda_graph"] = self._cuda_graph_runtime_manifest()
        self._persist_runtime_manifest_snapshot(
            self._lifecycle_log_dir, phase="learner_prepared"
        )

    def _learn_impl(
        self,
        max_iterations: int = 1500,
        save_interval: int = 50,
        log_dir: str = "logs",
        logger_type: str = "tensorboard",
    ) -> None:
        os.makedirs(log_dir, exist_ok=True)
        dev = torch.device(self.device)
        if dev.type == "cuda":
            torch.cuda.set_device(dev)

        start_iteration = int(getattr(self, "resume_start_iteration", 1))
        sample_count = int(self.batch_size) * int(self.updates_per_step)
        capacity = int(self.replay_buffer_n) * int(self.num_envs)
        loop_trim = loop_trim_enabled()
        self._loop_trim_active = loop_trim
        self._skip_fixed_reward_stats_active = should_skip_fixed_reward_stats(self.learner)
        self._skip_fixed_reward_stats_calls = 0
        self._collector_steps_prefill = 0
        self._collector_steps_training = 0

        # 1) Create logger (with optional SONIC_LOOP_TRIM=1)
        logger_cls = SonicFastOffPolicyLogger if loop_trim else OffPolicyLogger
        logger = logger_cls(
            algo_name="FlashSAC",
            max_iterations=max_iterations,
            num_envs=self.num_envs,
            env_name=self.env_name,
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            num_gpus=1,
            log_dir=log_dir,
            log_backend=logger_type,
            log_interval=self.log_interval,
        )
        self._active_logger = logger
        self.runtime_manifest.update(
            {
                "replay_h2d_submitter": "in_process_direct",
                "replay_device_submission_thread": False,
                "collector_metrics_interval": int(self.collector_metrics_interval),
                "collector_backend_device": str(dev),
                "inference_ring_capacity": 1,
                "inference_slot_bytes": 0,
                "inference_publication_sync": "in_process_zero_copy",
                "inference_flight": {
                    "queue_depth": 0,
                    "publication_lag": 0,
                    "max_in_flight": 1,
                    "max_publication_lag": 0,
                },
                "inference_memory_budget": {
                    "ipc_event_count": 0,
                },
                "replay_ingress": {
                    "ingress_depth": 0,
                    "ingress_slot_rows": int(self.num_envs),
                    "published_sequence": 0,
                    "release_sequence": 0,
                    "occupancy": 0,
                    "high_water_occupancy": 0,
                    "backpressure_waits": 0,
                    "backpressure_wait_s": 0.0,
                    "early_returns": 0,
                    "dropped_batches": 0,
                    "closed_returns": 0,
                    "stop_returns": 0,
                },
            }
        )
        self.runtime_manifest["single_process_1g"] = {
            **self.single_process_cfg.manifest(),
            "device": str(dev),
            "mps_pipe_dir": os.environ.get("CUDA_MPS_PIPE_DIRECTORY"),
        }
        if loop_trim:
            self.runtime_manifest["loop_trim"] = loop_trim_logger_stats(logger)
        if self._skip_fixed_reward_stats_active:
            self.runtime_manifest["skip_fixed_reward_stats"] = {
                "enabled": True,
                "reward_denominator_fixed": float(
                    getattr(self.learner, "reward_denominator_fixed", 0.0)
                ),
                "skipped_calls": 0,
            }
        logger.update_runtime_manifest(dict(self.runtime_manifest))
        logger.log_status(format_torch_thread_runtime(self.torch_thread_runtime))
        logger.log_status(format_tf32_matmul(self.tf32_matmul_policy))
        logger.log_status(
            f"[SingleProc1G] device={dev} zero_mps=True pacing={self.single_process_cfg.pacing_mode} "
            f"infer_cg={self.single_process_cfg.inference_cudagraph} "
            f"prefetch_stream={self.single_process_cfg.prefetch_stream} "
            f"loop_trim={loop_trim} skip_fixed_rew_stats={self._skip_fixed_reward_stats_active}"
        )

        train_start_wall = time.time()
        ckpt_path: str | None = None
        iteration = start_iteration - 1
        last_mean_reward = 0.0
        best_mean_reward = float("-inf")
        has_logged_reward = False

        # 2) Allocate in-process GPU replay buffer
        replay_seed = 0 if self.seed is None else int(self.seed)
        replay_buffer = InProcessDeviceReplayBuffer(
            capacity=capacity,
            num_envs=self.num_envs,
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            critic_dim=self.critic_obs_dim,
            sample_count=sample_count,
            batch_size=self.batch_size,
            device=dev,
            storage_dtype=self._sp_storage_dtype,
            n_step=self._sp_n_step,
            triton_pack=self._sp_triton_pack,
            all_horizons=self._sp_all_horizons,
            decay_step=self._sp_decay_step,
            min_weight=self._sp_min_weight,
            num_buckets=self._sp_num_buckets,
            replay_batch_transform=self._sp_batch_transform,
            c51_per_cfg=self._sp_c51_per_cfg,
            seed=replay_seed,
            vec_reward_dim=self._sp_vec_reward_dim,
        )
        self._sp_replay = replay_buffer
        if replay_buffer.c51_per is not None:
            c51_cfg = replay_buffer.c51_per.cfg
            logger.log_status(
                f"[C51PER] enabled=True k_cand={c51_cfg.k_cand} alpha={c51_cfg.alpha} "
                f"beta={c51_cfg.beta_start}->{c51_cfg.beta_end} "
                f"anneal_steps={c51_cfg.beta_anneal_steps} "
                f"capacity={capacity} ({capacity * 4 / (1024**2):.2f} MiB) "
                f"dedup={c51_cfg.dedup_candidates}"
            )

        use_overlap_streams = bool(
            self.single_process_cfg.overlap_streams
            and dev.type == "cuda"
            and getattr(self.learner, "use_update_cycle", False)
        )
        # When 2-stream overlap is enabled, create TWO explicit cudaStreamNonBlocking streams:
        #   - env_stream (priority=-1, HIGH) bound as Warp's device stream so MJWarp NEVER touches
        #     legacy blocking stream 0 and never starves behind Learner's 20ms Tensor-Core GEMMs;
        #   - learner_stream (priority=0, NORMAL) for Replay.sample + MirrorFuse + whole-cycle graph.
        env_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=dev, priority=-1) if use_overlap_streams else None
        )
        learner_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=dev, priority=0) if use_overlap_streams else None
        )
        saved_warp_stream: tuple[Any, Any, str] | None = None
        if env_stream is not None:
            try:
                import warp as wp

                wp_dev = f"cuda:{dev.index if dev.index is not None else 0}"
                prev_wp_stream = wp.get_stream(wp_dev)
                wp.set_stream(wp.stream_from_torch(env_stream), wp_dev)
                saved_warp_stream = (wp, prev_wp_stream, wp_dev)
            except Exception:
                saved_warp_stream = None

        try:
            # 3) Create env in-process (same CUDA context; bound to high-prio env_stream if overlap)
            collector_seed = derive_worker_seed(self.seed, worker_index=0)
            rng_before_env = capture_rng_state(str(dev))
            try:
                apply_worker_seed(collector_seed, torch_runtime=False, cuda=False)
                if env_stream is not None:
                    with torch.cuda.stream(env_stream):
                        env = self.env_factory(self.num_envs, self._collector_env_cfg_override())
                        if self.nan_guard_cfg is not None and self.nan_guard_cfg.enabled:
                            if self.nan_guard_factory is None:
                                raise ValueError("collector diagnostics require nan_guard_factory")
                            env.set_nan_guard(
                                self.nan_guard_factory(
                                    self.nan_guard_cfg,
                                    num_envs=env.num_envs,
                                    supports_state_playback=env.play_capabilities.supports_physics_state_playback,
                                )
                            )
                        if env.state is None:
                            env.init_state()
                else:
                    env = self.env_factory(self.num_envs, self._collector_env_cfg_override())
                    if self.nan_guard_cfg is not None and self.nan_guard_cfg.enabled:
                        if self.nan_guard_factory is None:
                            raise ValueError("collector diagnostics require nan_guard_factory")
                        env.set_nan_guard(
                            self.nan_guard_factory(
                                self.nan_guard_cfg,
                                num_envs=env.num_envs,
                                supports_state_playback=env.play_capabilities.supports_physics_state_playback,
                            )
                        )
                    if env.state is None:
                        env.init_state()
            finally:
                restore_rng_state(rng_before_env)
            self._sp_env = env
            if self._sp_vec_reward_dim > 0:
                if not callable(getattr(env, "enable_vector_reward_channels", None)):
                    raise RuntimeError(
                        "vector_c51 requires an environment supporting enable_vector_reward_channels()"
                    )
                assignment = env.enable_vector_reward_channels()
                self.runtime_manifest["vector_reward_channels"] = {
                    "enabled": True,
                    "num_channels": int(self._sp_vec_reward_dim),
                    "channel_assignment": assignment,
                }

            reward_weight_ramp_spec = getattr(self.learner, "residual_action_acc_ramp", None)
            reward_weight_ramp = None
            if reward_weight_ramp_spec is not None:
                from .reward_ramp import RewardWeightRampController

                reward_weight_ramp = RewardWeightRampController(reward_weight_ramp_spec)
                init_ramp_step = max(0, int(start_iteration) - 1)
                if env_stream is not None:
                    with torch.cuda.stream(env_stream):
                        ramp_summary = reward_weight_ramp.bind(env)
                        if init_ramp_step > 0:
                            reward_weight_ramp.update(init_ramp_step, log=True, force=True)
                else:
                    ramp_summary = reward_weight_ramp.bind(env)
                    if init_ramp_step > 0:
                        reward_weight_ramp.update(init_ramp_step, log=True, force=True)
                self._sp_reward_weight_ramp = reward_weight_ramp
                self.runtime_manifest["reward_weight_ramp"] = ramp_summary

            backend_diag = get_backend_runtime_diagnostics(env) or {
                "available": False,
                "unavailable_reason": "env does not expose backend runtime diagnostics",
            }
            self.runtime_manifest["backend_diagnostics"] = dict(backend_diag)

            # Zero-sync GPU MJWarp contact/constraint overflow audit (default ON).
            from flashmimic.runtime import env_flag as _fm_env_flag

            mjwarp_cap_audit: dict[str, Any] | None = None
            if _fm_env_flag("FLASHMIMIC_MJWARP_OVERFLOW_AUDIT", default=True) and dev.type == "cuda":
                _env_raw = getattr(env, "unwrapped", env)
                _b = getattr(_env_raw, "backend", None) or getattr(env, "backend", None)
                _dd = getattr(_b, "_device_data", None)
                if _dd is not None and hasattr(_dd, "nacon") and hasattr(_dd, "nefc"):
                    import warp as _wp

                    mjwarp_cap_audit = {
                        "nacon_t": _wp.to_torch(_dd.nacon),
                        "nefc_t": _wp.to_torch(_dd.nefc),
                        "naconmax": int(_dd.naconmax),
                        "njmax": int(_dd.njmax),
                        "nconmax": int(getattr(_b, "_nconmax", 0)),
                        "nworld": int(getattr(_dd, "nworld", self.num_envs)),
                        "nacon_ovf": torch.zeros((), dtype=torch.int64, device=dev),
                        "nefc_ovf": torch.zeros((), dtype=torch.int64, device=dev),
                        "peak_nacon": torch.zeros((), dtype=torch.int64, device=dev),
                        "peak_nefc": torch.zeros((), dtype=torch.int64, device=dev),
                        "steps": 0,
                    }
            fused_mirror_calls = 0

            # 4) Warmup & capture Learner whole-cycle graph BEFORE inference/env graphs
            if learner_stream is not None:
                with torch.cuda.stream(learner_stream):
                    self._prepare_learner_in_process(replay_buffer=replay_buffer)
            else:
                self._prepare_learner_in_process(replay_buffer=replay_buffer)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)

            # 5) Capture in-process static Actor inference CUDA Graph (thread_local)
            if env_stream is not None:
                with torch.cuda.stream(env_stream):
                    infer_engine = SingleProcessInferenceEngine(
                        learner=self.learner,
                        algo_type=self.algo_type,
                        num_envs=self.num_envs,
                        obs_dim=self.obs_dim,
                        action_dim=self.action_dim,
                        obs_normalization=self.obs_normalization,
                        use_cudagraph=self.single_process_cfg.inference_cudagraph,
                        use_amp=self.single_process_cfg.infer_amp,
                    )
            else:
                infer_engine = SingleProcessInferenceEngine(
                    learner=self.learner,
                    algo_type=self.algo_type,
                    num_envs=self.num_envs,
                    obs_dim=self.obs_dim,
                    action_dim=self.action_dim,
                    obs_normalization=self.obs_normalization,
                    use_cudagraph=self.single_process_cfg.inference_cudagraph,
                    use_amp=self.single_process_cfg.infer_amp,
                )
            self._sp_infer_engine = infer_engine
            self.runtime_manifest["single_process_1g"]["inference_cudagraph_captured"] = (
                infer_engine.cudagraph_captured
            )
            self.runtime_manifest["single_process_1g"]["infer_amp_active"] = (
                infer_engine.use_amp
            )
            self.runtime_manifest["single_process_1g"]["overlap_streams_active"] = (
                use_overlap_streams
            )
            self.runtime_manifest["single_process_1g"]["warp_nonblocking_hiprio_stream"] = (
                saved_warp_stream is not None
            )
            fast_ops_info = getattr(self.learner, "_fast_param_ops_info", None)
            if fast_ops_info is not None:
                self.runtime_manifest["fast_param_ops"] = dict(fast_ops_info)
            if replay_buffer.c51_per is not None:
                self.runtime_manifest["c51_per"] = replay_buffer.c51_per.manifest(
                    replay_buffer._size_int
                )

            # 5b) Opt-in Async CPU TO + GPU-DR PriorRing bridge (strictly no-op when disabled)
            async_to_bridge: Any = None
            if self._sp_async_cpu_to_cfg is not None and self._sp_async_cpu_to_cfg.enabled:
                if self._sp_async_cpu_to_full_cfg is None:
                    raise RuntimeError(
                        "async_cpu_to.enabled=True requires async_cpu_to_full_cfg on runner"
                    )
                from flashmimic.plugins.async_cpu_to.gpu_bridge import AsyncCpuToGpuBridge

                def _build_async_to_bridge() -> Any:
                    return AsyncCpuToGpuBridge(
                        cfg=self._sp_async_cpu_to_cfg,
                        env=env,
                        learner=self.learner,
                        replay_buffer=replay_buffer,
                        full_cfg=self._sp_async_cpu_to_full_cfg,
                        device=dev,
                        batch_size=self.batch_size,
                        updates_per_step=self.updates_per_step,
                        replay_batch_transform=self._sp_batch_transform,
                        seed=0 if self.seed is None else int(self.seed),
                    )

                if env_stream is not None:
                    with torch.cuda.stream(env_stream):
                        async_to_bridge = _build_async_to_bridge()
                else:
                    async_to_bridge = _build_async_to_bridge()
                self._sp_async_to_bridge = async_to_bridge
                self.runtime_manifest["async_cpu_to"] = async_to_bridge.manifest()
                logger.log_status(
                    f"[AsyncCpuTo] enabled=True workers={async_to_bridge.cfg.num_workers} "
                    f"lanes={async_to_bridge.num_lanes} "
                    f"replay_slots={async_to_bridge.replay_env_slots} "
                    f"prior_cap={async_to_bridge.cfg.prior_capacity} "
                    f"prior_ratio={async_to_bridge.cfg.prior_ratio} "
                    f"horizon={async_to_bridge.horizon}"
                )

            self.runtime_manifest["cuda_graph"] = self._cuda_graph_runtime_manifest()
            logger.update_runtime_manifest(dict(self.runtime_manifest))
            logger.start()

            # 6) Collector state & metrics setup
            state = env.state
            assert state is not None
            obs_t, critic_t = split_obs_dict(state.obs)
            assert isinstance(obs_t, torch.Tensor)
            if obs_t.device != dev:
                obs_t = obs_t.to(dev)
            if critic_t is not None and critic_t.device != dev:
                critic_t = critic_t.to(dev)
            reward_component_names = get_algo_capabilities(env).reward_component_names or ()
            if env_stream is not None:
                with torch.cuda.stream(env_stream):
                    prev_dones_t = torch.zeros(self.num_envs, dtype=torch.float32, device=dev)
                    collector_metrics = CollectorMetrics(
                        self.num_envs,
                        interval=self.collector_metrics_interval,
                        device=dev,
                        reward_component_names=reward_component_names,
                    )
            else:
                prev_dones_t = torch.zeros(self.num_envs, dtype=torch.float32, device=dev)
                collector_metrics = CollectorMetrics(
                    self.num_envs,
                    interval=self.collector_metrics_interval,
                    device=dev,
                    reward_component_names=reward_component_names,
                )
            ep_rewards: deque[float] = deque(maxlen=100)
            ep_lengths: deque[int] = deque(maxlen=100)
            reward_history: deque[float] = deque(maxlen=10)
            latest_reward_components = RewardComponentWindow()
            ep_reward_components: defaultdict[str, list[float]] = defaultdict(list)
            timing_accum_ms: defaultdict[str, float] = defaultdict(float)
            timing_counts: defaultdict[str, int] = defaultdict(int)
            done_count_window = 0
            timeout_count_window = 0
            total_steps = 0
            last_buf_log = 0
            write_read_ema = 0.0
            reward_stats_ptr = 0
            train_start_threshold = self.train_start_threshold

            def _flush_collector_metrics(*, final: bool = False) -> None:
                nonlocal done_count_window, timeout_count_window
                if not final and not collector_metrics.ready:
                    return
                if env_stream is not None:
                    with torch.cuda.stream(env_stream):
                        mf = collector_metrics.final_flush() if final else collector_metrics.flush()
                else:
                    mf = collector_metrics.final_flush() if final else collector_metrics.flush()
                if mf.rewards:
                    ep_rewards.extend(mf.rewards)
                if mf.lengths:
                    ep_lengths.extend(mf.lengths)
                done_count_window += mf.done_count
                timeout_count_window += mf.timeout_count
                if ep_rewards:
                    ret_mean = statistics.mean(ep_rewards)
                    reward_history.append(ret_mean)
                if ep_lengths:
                    logger.update_mean_episode_length(statistics.mean(ep_lengths))
                if done_count_window > 0:
                    logger.update_timeout_rate(float(timeout_count_window / done_count_window))
                    done_count_window = 0
                    timeout_count_window = 0
                logger.log_collector(total_steps, replay_buffer._size_int)
                comp_mean = {
                    k: statistics.mean(v) for k, v in ep_reward_components.items() if v
                }
                if mf.reward_component_means:
                    comp_mean.update(mf.reward_component_means)
                if comp_mean:
                    latest_reward_components.update(comp_mean)
                    ep_reward_components.clear()

            def _run_infer(*, prof: Any | None = None) -> tuple[torch.Tensor, float]:
                t_inf0 = time.perf_counter()
                if prof is not None:
                    prof.mark_start("inference")
                actions = infer_engine.explore(obs_t, prev_dones_t, deterministic=False)
                if prof is not None:
                    prof.mark_end("inference")
                return actions, time.perf_counter() - t_inf0

            def _run_env_and_push(
                actions: torch.Tensor,
                t_inf: float,
                *,
                record_timing: bool,
                prof: Any | None = None,
                is_prefill: bool = False,
            ) -> tuple[float, float]:
                nonlocal obs_t, critic_t, prev_dones_t, total_steps
                t_env0 = time.perf_counter()
                if prof is not None:
                    prof.mark_start("env_step")
                next_state = env.step(actions)
                if mjwarp_cap_audit is not None:
                    _cur_nacon = mjwarp_cap_audit["nacon_t"][0].to(torch.int64)
                    _cur_nefc = mjwarp_cap_audit["nefc_t"].amax().to(torch.int64)
                    mjwarp_cap_audit["nacon_ovf"].add_(
                        (_cur_nacon > mjwarp_cap_audit["naconmax"]).to(torch.int64)
                    )
                    mjwarp_cap_audit["nefc_ovf"].add_(
                        (_cur_nefc > mjwarp_cap_audit["njmax"]).to(torch.int64)
                    )
                    torch.maximum(
                        mjwarp_cap_audit["peak_nacon"],
                        _cur_nacon,
                        out=mjwarp_cap_audit["peak_nacon"],
                    )
                    torch.maximum(
                        mjwarp_cap_audit["peak_nefc"],
                        _cur_nefc,
                        out=mjwarp_cap_audit["peak_nefc"],
                    )
                    mjwarp_cap_audit["steps"] += 1
                if prof is not None:
                    prof.mark_end("env_step")
                t_env = time.perf_counter() - t_env0

                t_push0 = time.perf_counter()
                if prof is not None:
                    prof.mark_start("replay_push")
                next_obs_t, next_critic_t = split_obs_dict(next_state.obs)
                assert isinstance(next_obs_t, torch.Tensor)
                if next_obs_t.device != dev:
                    next_obs_t = next_obs_t.to(dev)
                if next_critic_t is not None and next_critic_t.device != dev:
                    next_critic_t = next_critic_t.to(dev)
                rewards_t = next_state.reward.to(device=dev, dtype=torch.float32).ravel()
                truncated_t = next_state.truncated.to(device=dev, dtype=torch.float32).ravel()
                combined_dones_t = (next_state.terminated | next_state.truncated).to(
                    device=dev, dtype=torch.float32
                )
                timeout_bootstrap_t = timeout_bootstrap_mask(
                    next_state.terminated, next_state.truncated
                ).to(device=dev, dtype=torch.float32).ravel()
                prev_dones_t = combined_dones_t
                done_mask_t = combined_dones_t > 0.5
                collector_metrics.update(
                    rewards_t,
                    done_mask_t,
                    truncated_t > 0.5,
                    reward_components=next_state.info.get("reward_components"),
                )
                terminal_final = next_state.final_observation
                terminal_obs_t = (
                    terminal_final.get("obs") if terminal_final is not None else None
                )
                terminal_critic_t = (
                    terminal_final.get("critic") if terminal_final is not None else None
                )
                if terminal_obs_t is not None and terminal_obs_t.device != dev:
                    terminal_obs_t = terminal_obs_t.to(dev)
                if terminal_critic_t is not None and terminal_critic_t.device != dev:
                    terminal_critic_t = terminal_critic_t.to(dev)

                vec_rewards_t = (
                    env.compute_vector_rewards() if self._sp_vec_reward_dim > 0 else None
                )
                if async_to_bridge is not None and not is_prefill:
                    push_dones_t, push_timeout_t = async_to_bridge.after_env_step_before_main_push(
                        obs_t=obs_t,
                        critic_t=critic_t,
                        actions=actions,
                        rewards_t=rewards_t,
                        next_obs_t=next_obs_t,
                        next_critic_t=next_critic_t,
                        terminated_t=next_state.terminated.to(device=dev, dtype=torch.bool).ravel(),
                        truncated_t=next_state.truncated.to(device=dev, dtype=torch.bool).ravel(),
                        combined_dones_t=combined_dones_t,
                        timeout_bootstrap_t=timeout_bootstrap_t,
                        terminal_obs_t=terminal_obs_t,
                        terminal_critic_t=terminal_critic_t,
                        vec_rewards_t=vec_rewards_t,
                    )
                else:
                    push_dones_t = combined_dones_t
                    push_timeout_t = timeout_bootstrap_t
                replay_buffer.add_step(
                    obs_t,
                    actions.to(dtype=torch.float32),
                    rewards_t,
                    next_obs_t,
                    push_dones_t,
                    push_timeout_t,
                    terminal_mask=done_mask_t,
                    terminal_next_obs=terminal_obs_t,
                    critic=critic_t,
                    next_critic=next_critic_t,
                    terminal_next_critic=terminal_critic_t,
                    vec_rewards=vec_rewards_t,
                )
                if prof is not None:
                    prof.mark_end("replay_push")
                t_push = time.perf_counter() - t_push0

                obs_t = next_obs_t
                critic_t = next_critic_t
                total_steps += self.num_envs

                log_info = next_state.info.get("log", {}) if reward_component_names else {}
                if log_info:
                    for k, v in log_info.items():
                        if k.startswith("reward/"):
                            ep_reward_components[k.removeprefix("reward/")].append(v)

                if record_timing:
                    cycle_ms = dict.fromkeys(COLLECTOR_TIMING_KEYS, 0.0)
                    cycle_ms["inference_request_ms"] = t_inf * 1000.0
                    cycle_ms["env_step_ms"] = t_env * 1000.0
                    cycle_ms["replay_write_ms"] = t_push * 1000.0
                    cycle_ms.update(extract_env_step_breakdown_timing_ms(next_state.info))
                    for k, v in cycle_ms.items():
                        _record_timing_ms(timing_accum_ms, timing_counts, k, v)
                return t_env, t_push

            def _collect_one_step(
                *,
                record_timing: bool,
                prof: Any | None = None,
                is_prefill: bool = False,
                iteration: int = 0,
            ) -> tuple[float, float, float]:
                if async_to_bridge is not None and not is_prefill:
                    async_to_bridge.before_infer_and_step(
                        iteration=iteration, obs_t=obs_t, prev_dones_t=prev_dones_t
                    )
                actions, t_inf = _run_infer(prof=prof)
                if async_to_bridge is not None and not is_prefill:
                    async_to_bridge.override_replay_actions(actions)
                t_env, t_push = _run_env_and_push(
                    actions,
                    t_inf,
                    record_timing=record_timing,
                    prof=prof,
                    is_prefill=is_prefill,
                )
                return t_inf, t_env, t_push

            # --- Phase 1: Prefill to train_start_threshold ---
            while True:
                if env_stream is not None:
                    with torch.cuda.stream(env_stream):
                        _collect_one_step(record_timing=False, prof=None, is_prefill=True)
                else:
                    _collect_one_step(record_timing=False, prof=None, is_prefill=True)
                self._collector_steps_prefill += 1
                _flush_collector_metrics(final=False)
                cur_size = replay_buffer._size_int
                if replay_buffer_ready_for_learning(
                    cur_size,
                    batch_size=self.batch_size,
                    learning_starts=self.learning_starts,
                    num_envs=self.num_envs,
                ):
                    break
                if cur_size - last_buf_log >= self.num_envs * 10:
                    last_buf_log = cur_size
                    logger.log_buffer_fill(cur_size, train_start_threshold)

            if dev.type == "cuda":
                torch.cuda.synchronize(dev)

            learner = self.learner
            update_cycle = cast(
                Callable[..., object] | None, getattr(learner, "update_cycle", None)
            )
            use_update_cycle = update_cycle is not None and bool(
                getattr(learner, "use_update_cycle", False)
            )
            step_extra_info = {
                "throughput_steps": self.num_envs * self.env_steps_per_sync,
                **build_offpolicy_sample_info(
                    replay_batch_size_per_rank=self.batch_size,
                    updates_per_step=self.updates_per_step,
                ),
            }

            use_prefetch_stream = (
                self.single_process_cfg.prefetch_stream
                and not use_overlap_streams
                and dev.type == "cuda"
            )
            prefetch_stream = (
                torch.cuda.Stream(device=dev) if use_prefetch_stream else None
            )
            push_done_event = torch.cuda.Event() if use_prefetch_stream else None
            sample_done_event = torch.cuda.Event() if use_prefetch_stream else None
            ev_act_ready = torch.cuda.Event() if use_overlap_streams else None
            ev_learner_done = torch.cuda.Event() if use_overlap_streams else None

            # Pacing event for 1-step in-flight CPU/GPU zero-bubble execution.
            use_event_lag1 = (
                self.single_process_cfg.pacing_mode == "event_lag1"
                and dev.type == "cuda"
            )
            prev_iter_event: torch.cuda.Event | None = None
            cur_stream = (
                env_stream
                if env_stream is not None
                else (torch.cuda.current_stream(dev) if dev.type == "cuda" else None)
            )
            win_iter_s = 0.0
            win_train_s = 0.0
            win_env_s = 0.0
            win_sample_s = 0.0
            win_push_s = 0.0
            win_inf_s = 0.0
            win_n = 0
            prev_loop_wall: float | None = None
            train_start_perf: float | None = None
            wc_targets = self.single_process_cfg.wall_clock_checkpoint_secs
            wc_next_idx = 0
            wc_saved_records: list[dict[str, Any]] = []
            ckpt_wall_records: list[dict[str, Any]] = []

            # --- Phase 2: Single-Process Zero-MPS Full-Static-Graph Training Loop ---
            for iteration in range(start_iteration, max_iterations + 1):
                prof = self.step_profiler
                if prof is not None:
                    if env_stream is not None:
                        with torch.cuda.stream(env_stream):
                            prof.begin_iteration(iteration)
                    else:
                        prof.begin_iteration(iteration)

                self._restore_local_logger_statistics(logger)
                iteration_start = time.perf_counter()
                if prev_loop_wall is None:
                    prev_loop_wall = iteration_start
                if iteration == start_iteration:
                    train_start_wall = logger.start_training_timer()
                    train_start_perf = iteration_start
                will_log_backend = (
                    True
                    if not loop_trim
                    else bool(
                        logger._should_log_backend(iteration)
                        or iteration == start_iteration
                    )
                )

                ptr_before = replay_buffer._ptr_int
                iter_metrics: defaultdict[str, list[float]] = defaultdict(list)

                if use_overlap_streams:
                    # 2-stream non-blocking race-free zero-MPS overlap:
                    #   env_stream (priority=-1, HIGH, non-blocking, Warp-bound):
                    #       Infer(obs_t) -> ev_act_ready -> Env.step + Replay.add_step
                    #   learner_stream (priority=0, NORMAL, non-blocking):
                    #       (launched FIRST -> ~0.8 ms CPU) Sample(safe_ptr, safe_size) + Mirror + update_cycle
                    # Neither stream touches legacy blocking stream 0; Env has strict hardware priority
                    # over Learner Tensor-Core GEMMs so MJWarp never starves!
                    assert env_stream is not None and learner_stream is not None
                    assert ev_act_ready is not None and ev_learner_done is not None
                    assert update_cycle is not None

                    with torch.cuda.stream(env_stream):
                        if async_to_bridge is not None:
                            async_to_bridge.maybe_launch_replay_batch(
                                iteration=iteration, obs_t=obs_t, prev_dones_t=prev_dones_t
                            )
                        actions, t_inf = _run_infer(prof=prof)
                        ev_act_ready.record(env_stream)
                    safe_ptr = replay_buffer._ptr_int
                    safe_size = min(
                        replay_buffer._size_int,
                        max(1, replay_buffer.capacity - self.num_envs),
                    )

                    _sample_t0 = time.perf_counter()
                    learner_stream.wait_event(ev_act_ready)
                    with torch.cuda.stream(learner_stream):
                        if prof is not None:
                            prof.mark_start("replay_sample")
                        _fused_sb = (
                            replay_buffer.try_sample_mirror_into_static(
                                iteration, sample_count,
                                getattr(learner, "_update_cycle_static_batch", None)
                                if (getattr(learner, "_update_cycle_graph", None) is not None or getattr(learner, "_full_cycle_graph", None) is not None)
                                else None,
                                visible_ptr_override=safe_ptr, visible_size_override=safe_size,
                            )
                            if _fm_env_flag("FLASHMIMIC_FUSE_REPLAY_MIRROR", default=True)
                            else None
                        )
                        if _fused_sb is not None:
                            large_batch = _fused_sb
                            fused_mirror_calls += 1
                            if fused_mirror_calls == 1:
                                print(
                                    f"[FusedReplayMirror] active: direct 1-pass gather+mirror into static_batch "
                                    f"(sample_count={sample_count} updates_per_step={self.updates_per_step})",
                                    flush=True,
                                )
                            if prof is not None:
                                prof.mark_end("replay_sample")
                                prof.mark_start("mirror_transform")
                                prof.mark_end("mirror_transform")
                        else:
                            raw_batch = replay_buffer.sample_raw_batch(
                                iteration,
                                sample_count,
                                slot=0,
                                visible_ptr_override=safe_ptr,
                                visible_size_override=safe_size,
                            )
                            if prof is not None:
                                prof.mark_end("replay_sample")
                                prof.mark_start("mirror_transform")
                            large_batch = replay_buffer.apply_transform(raw_batch)
                            if replay_buffer.c51_per is not None:
                                large_batch["c51_per_is_weights"] = replay_buffer.c51_per.last_is_weights
                            if prof is not None:
                                prof.mark_end("mirror_transform")
                        if async_to_bridge is not None:
                            async_to_bridge.mix_prior_into_batch(large_batch, iteration=iteration)
                        learner_replay_sample_time = time.perf_counter() - _sample_t0

                        train_start = time.perf_counter()
                        if prof is not None:
                            prof.mark_start("learner_update")
                        update_cycle(
                            large_batch,
                            updates_per_step=self.updates_per_step,
                            policy_frequency=self.policy_frequency,
                            target_frequency=self.target_frequency,
                            policy_before_critic=self.policy_before_critic,
                            read_metrics=False,
                        )
                        if replay_buffer.c51_per is not None:
                            sample_losses = learner.last_critic_cycle_sample_losses()
                            if sample_losses is not None:
                                if async_to_bridge is not None:
                                    async_to_bridge.update_c51_per_priorities_protected(
                                        replay_buffer.c51_per, sample_losses
                                    )
                                else:
                                    replay_buffer.c51_per.update_priorities(
                                        replay_buffer.c51_per.last_chosen_indices,
                                        sample_losses,
                                    )
                        if prof is not None:
                            prof.mark_end("learner_update")
                        ev_learner_done.record(learner_stream)

                    with torch.cuda.stream(env_stream):
                        if reward_weight_ramp is not None:
                            reward_weight_ramp.update(iteration, log=True)
                        if async_to_bridge is not None:
                            async_to_bridge.record_monitored_pre_step(obs_t=obs_t)
                            async_to_bridge.override_replay_actions(actions)
                        t_env, t_push = _run_env_and_push(
                            actions,
                            t_inf,
                            record_timing=will_log_backend,
                            prof=prof,
                            is_prefill=False,
                        )
                        self._collector_steps_training += 1

                        if collector_metrics.ready and prof is None:
                            _flush_collector_metrics(final=False)
                        if async_to_bridge is not None:
                            async_to_bridge.harvest_snapshots_async(iteration)

                        # GPU-side join: env_stream waits for learner_stream before next Infer(t+1)
                        env_stream.wait_event(ev_learner_done)
                        if replay_buffer.c51_per is not None:
                            replay_buffer.c51_per.sync_env_max_priority()
                        if async_to_bridge is not None:
                            async_to_bridge.commit_verified_trajectories(iteration)

                        if prof is not None:
                            prof.mark_start("reward_stats")
                        reward_stats_ptr = self._update_reward_stats_from_replay(
                            replay_buffer,
                            reward_stats_ptr,
                            replay_buffer._ptr_int,
                            replay_source=replay_buffer,
                        )
                        if prof is not None:
                            prof.mark_end("reward_stats")

                        if not will_log_backend and hasattr(
                            learner, "discard_deferred_cycle_metrics"
                        ):
                            learner.discard_deferred_cycle_metrics()
                        else:
                            deferred_fn = getattr(
                                learner, "read_deferred_cycle_metrics", None
                            )
                            if callable(deferred_fn):
                                for k, v in cast(dict[str, float], deferred_fn()).items():
                                    iter_metrics[k].append(v)
                else:
                    # 1. In-process Collect (Infer + Env.step + Direct GPU Replay Push)
                    if reward_weight_ramp is not None:
                        reward_weight_ramp.update(iteration, log=True)
                    t_inf, t_env, t_push = _collect_one_step(
                        record_timing=will_log_backend,
                        prof=prof,
                        is_prefill=False,
                        iteration=iteration,
                    )
                    self._collector_steps_training += 1

                    # 2. Reward stats (0 us no-op when SONIC_SKIP_FIXED_REWARD_STATS=1)
                    if prof is not None:
                        prof.mark_start("reward_stats")
                    reward_stats_ptr = self._update_reward_stats_from_replay(
                        replay_buffer,
                        reward_stats_ptr,
                        replay_buffer._ptr_int,
                        replay_source=replay_buffer,
                    )
                    if prof is not None:
                        prof.mark_end("reward_stats")

                    # 3. Sample + n-step Triton gather + MirrorFuse
                    _sample_t0 = time.perf_counter()
                    slot = iteration & 1 if use_prefetch_stream else 0
                    if use_prefetch_stream:
                        assert prefetch_stream is not None
                        assert push_done_event is not None and sample_done_event is not None
                        assert cur_stream is not None
                        push_done_event.record(cur_stream)
                        prefetch_stream.wait_event(push_done_event)
                        with torch.cuda.stream(prefetch_stream):
                            if prof is not None:
                                prof.mark_start("replay_sample")
                            raw_batch = replay_buffer.sample_raw_batch(
                                iteration, sample_count, slot=slot
                            )
                            if prof is not None:
                                prof.mark_end("replay_sample")
                                prof.mark_start("mirror_transform")
                            large_batch = replay_buffer.apply_transform(raw_batch)
                            if replay_buffer.c51_per is not None:
                                large_batch["c51_per_is_weights"] = replay_buffer.c51_per.last_is_weights
                            if prof is not None:
                                prof.mark_end("mirror_transform")
                            sample_done_event.record(prefetch_stream)
                        cur_stream.wait_event(sample_done_event)
                    else:
                        if prof is not None:
                            prof.mark_start("replay_sample")
                        raw_batch = replay_buffer.sample_raw_batch(
                            iteration, sample_count, slot=0
                        )
                        if prof is not None:
                            prof.mark_end("replay_sample")
                            prof.mark_start("mirror_transform")
                        large_batch = replay_buffer.apply_transform(raw_batch)
                        if replay_buffer.c51_per is not None:
                            large_batch["c51_per_is_weights"] = replay_buffer.c51_per.last_is_weights
                        if prof is not None:
                            prof.mark_end("mirror_transform")
                    if async_to_bridge is not None:
                        async_to_bridge.mix_prior_into_batch(large_batch, iteration=iteration)
                    learner_replay_sample_time = time.perf_counter() - _sample_t0

                    # 4. Learner Whole-Cycle Static Graph (PD1 or PD2)
                    train_start = time.perf_counter()
                    if prof is not None:
                        prof.mark_start("learner_update")
                    if use_update_cycle:
                        assert update_cycle is not None
                        update_cycle(
                            large_batch,
                            updates_per_step=self.updates_per_step,
                            policy_frequency=self.policy_frequency,
                            target_frequency=self.target_frequency,
                            policy_before_critic=self.policy_before_critic,
                            read_metrics=False,
                        )
                        if replay_buffer.c51_per is not None:
                            sample_losses = learner.last_critic_cycle_sample_losses()
                            if sample_losses is not None:
                                if async_to_bridge is not None:
                                    async_to_bridge.update_c51_per_priorities_protected(
                                        replay_buffer.c51_per, sample_losses
                                    )
                                else:
                                    replay_buffer.c51_per.update_priorities(
                                        replay_buffer.c51_per.last_chosen_indices,
                                        sample_losses,
                                    )
                                replay_buffer.c51_per.sync_env_max_priority()
                        if async_to_bridge is not None:
                            async_to_bridge.after_stream_join_commit_and_harvest(iteration)
                        if prof is not None:
                            prof.mark_end("learner_update")
                        if not will_log_backend and hasattr(
                            learner, "discard_deferred_cycle_metrics"
                        ):
                            learner.discard_deferred_cycle_metrics()
                        else:
                            deferred_fn = getattr(
                                learner, "read_deferred_cycle_metrics", None
                            )
                            if callable(deferred_fn):
                                for k, v in cast(dict[str, float], deferred_fn()).items():
                                    iter_metrics[k].append(v)
                    else:
                        for update_idx in range(self.updates_per_step):
                            s = update_idx * self.batch_size
                            e = s + self.batch_size
                            batch = {k: v[s:e] for k, v in large_batch.items()}
                            do_actor = update_idx % self.policy_frequency == 0
                            if self.policy_before_critic and do_actor:
                                for k, v in learner.update_actor(batch).items():
                                    iter_metrics[k].append(v)
                            for k, v in learner.update_critic(batch).items():
                                iter_metrics[k].append(v)
                            if not self.policy_before_critic and do_actor:
                                for k, v in learner.update_actor(batch).items():
                                    iter_metrics[k].append(v)
                            if update_idx % self.target_frequency == 0:
                                learner.soft_update_target()
                        if replay_buffer.c51_per is not None:
                            sample_losses = learner.last_critic_cycle_sample_losses()
                            if sample_losses is not None:
                                if async_to_bridge is not None:
                                    async_to_bridge.update_c51_per_priorities_protected(
                                        replay_buffer.c51_per, sample_losses
                                    )
                                else:
                                    replay_buffer.c51_per.update_priorities(
                                        replay_buffer.c51_per.last_chosen_indices,
                                        sample_losses,
                                    )
                                replay_buffer.c51_per.sync_env_max_priority()
                        if async_to_bridge is not None:
                            async_to_bridge.after_stream_join_commit_and_harvest(iteration)
                        if prof is not None:
                            prof.mark_end("learner_update")

                # 5. Stream pacing (event_lag1 avoids GPU idle bubble between steps!)
                if dev.type == "cuda":
                    assert cur_stream is not None
                    if use_event_lag1 and prof is None:
                        if prev_iter_event is not None:
                            prev_iter_event.synchronize()
                        ev = torch.cuda.Event()
                        ev.record(cur_stream)
                        prev_iter_event = ev
                    else:
                        if use_overlap_streams:
                            torch.cuda.synchronize(dev)
                        else:
                            sync_device(dev, stream=True)
                train_time = time.perf_counter() - train_start
                self.learner.update_count += 1

                if prof is not None:
                    if env_stream is not None:
                        with torch.cuda.stream(env_stream):
                            prof.end_iteration(iteration)
                    else:
                        prof.end_iteration(iteration)

                # 6. Metrics & Logging (LoopTrim skips all non-log overhead)
                if collector_metrics.ready:
                    _flush_collector_metrics(final=False)
                now_wall = time.perf_counter()
                iteration_time = now_wall - prev_loop_wall
                prev_loop_wall = now_wall
                win_iter_s += iteration_time
                win_train_s += train_time
                win_env_s += t_env
                win_sample_s += learner_replay_sample_time
                win_push_s += t_push
                win_inf_s += t_inf
                win_n += 1
                write_delta = replay_buffer._ptr_int - ptr_before
                consume = self.batch_size * self.updates_per_step
                write_read_ema = 0.9 * write_read_ema + 0.1 * (
                    write_delta / max(consume, 1)
                )
                logger.update_buffer_utilization(write_read_ema)

                avg_metrics = {
                    k: statistics.mean(v) for k, v in iter_metrics.items() if v
                }
                if will_log_backend and timing_counts:
                    logger.update_collector_timing(
                        {
                            tk: tot / timing_counts[tk]
                            for tk, tot in timing_accum_ms.items()
                            if timing_counts[tk] > 0
                        }
                    )
                    timing_accum_ms.clear()
                    timing_counts.clear()
                mean_return_reports10 = (
                    statistics.mean(reward_history) if reward_history else None
                )
                logger.log_collector(total_steps, replay_buffer._size_int)

                if will_log_backend and win_n > 0:
                    inv_n = 1.0 / float(win_n)
                    log_iter_s = win_iter_s * inv_n
                    log_train_s = win_train_s * inv_n
                    log_env_s = win_env_s * inv_n
                    log_sample_s = win_sample_s * inv_n
                    log_push_s = win_push_s * inv_n
                    log_inf_s = win_inf_s * inv_n
                    win_iter_s = win_train_s = win_env_s = win_sample_s = win_push_s = win_inf_s = 0.0
                    win_n = 0
                else:
                    log_iter_s = iteration_time
                    log_train_s = train_time
                    log_env_s = t_env
                    log_sample_s = learner_replay_sample_time
                    log_push_s = t_push
                    log_inf_s = t_inf

                log_payload = self._aggregate_log_statistics(
                    logger,
                    metrics=avg_metrics,
                    checkpoint_return_mean_reports10=mean_return_reports10,
                    return_mean_ep100=(
                        float(reward_history[-1]) if reward_history else None
                    ),
                    reward_components=latest_reward_components.take(),
                    train_time=log_train_s,
                    collector_wait_time=log_env_s,
                    replay_batch_wait_time=0.0,
                    learner_replay_sample_time=log_sample_s,
                    sync_coordination_time=0.0,
                    replay_ingress_h2d_submit_time=log_push_s,
                    inference_h2d_time=0.0,
                    inference_forward_time=log_inf_s,
                    inference_d2h_time=0.0,
                    inference_time=log_inf_s,
                    iteration_time=log_iter_s,
                    extra_info=step_extra_info,
                )
                logged_ret = log_payload["checkpoint_return_mean_reports10"]
                if logged_ret is not None:
                    last_mean_reward = float(logged_ret)
                    best_mean_reward = max(best_mean_reward, last_mean_reward)
                    has_logged_reward = True
                logger.log_step(
                    iteration=iteration,
                    metrics=log_payload["metrics"],
                    return_mean_ep100=log_payload["return_mean_ep100"],
                    reward_components=log_payload["reward_components"],
                    train_time=log_payload["train_time"],
                    collector_wait_time=log_payload["collector_wait_time"],
                    replay_batch_wait_time=log_payload["replay_batch_wait_time"],
                    learner_replay_sample_time=log_payload["learner_replay_sample_time"],
                    sync_coordination_time=log_payload["sync_coordination_time"],
                    replay_ingress_h2d_submit_time=log_payload[
                        "replay_ingress_h2d_submit_time"
                    ],
                    inference_h2d_time=log_payload["inference_h2d_time"],
                    inference_forward_time=log_payload["inference_forward_time"],
                    inference_d2h_time=log_payload["inference_d2h_time"],
                    inference_time=log_payload["inference_time"],
                    iteration_time=log_payload["iteration_time"],
                    extra_info=log_payload["extra_info"],
                )

                if replay_buffer.c51_per is not None and replay_buffer.c51_per.should_audit(
                    iteration, max_iterations
                ):
                    if dev.type == "cuda":
                        torch.cuda.synchronize(dev)
                    snap = replay_buffer.c51_per.audit_snapshot(
                        iteration, replay_buffer._size_int
                    )
                    print("SONIC-C51-PER " + json.dumps(snap, allow_nan=False), flush=True)
                    if mjwarp_cap_audit is not None:
                        _mjw_snap = {
                            "iteration": int(iteration),
                            "steps": int(mjwarp_cap_audit["steps"]),
                            "mjwarp_nconmax": int(mjwarp_cap_audit["nconmax"]),
                            "mjwarp_naconmax": int(mjwarp_cap_audit["naconmax"]),
                            "mjwarp_njmax": int(mjwarp_cap_audit["njmax"]),
                            "mjwarp_nacon_overflow": int(mjwarp_cap_audit["nacon_ovf"].item()),
                            "mjwarp_nefc_overflow": int(mjwarp_cap_audit["nefc_ovf"].item()),
                            "mjwarp_peak_nacon": int(mjwarp_cap_audit["peak_nacon"].item()),
                            "mjwarp_peak_nefc": int(mjwarp_cap_audit["peak_nefc"].item()),
                        }
                        print(
                            "SONIC-MJWARP-CAPACITY " + json.dumps(_mjw_snap, allow_nan=False),
                            flush=True,
                        )

                if save_interval > 0 and iteration % save_interval == 0:
                    if dev.type == "cuda" and self._wants_checkpoint(iteration):
                        torch.cuda.synchronize(dev)
                    saved_path = self._save_checkpoint(
                        log_dir=log_dir, iteration=iteration, logger=logger
                    )
                    if saved_path is not None:
                        ckpt_path = saved_path
                        assert train_start_perf is not None
                        ckpt_wall_records.append(
                            {
                                "iteration": int(iteration),
                                "elapsed_train_sec": round(
                                    float(time.perf_counter() - train_start_perf), 3
                                ),
                                "path": str(saved_path),
                            }
                        )

                if wc_next_idx < len(wc_targets):
                    assert train_start_perf is not None
                    _wc_elapsed = float(time.perf_counter() - train_start_perf)
                    while wc_next_idx < len(wc_targets) and _wc_elapsed >= wc_targets[wc_next_idx]:
                        _wc_target = float(wc_targets[wc_next_idx])
                        _wc_idx = wc_next_idx + 1
                        wc_next_idx += 1
                        if dev.type == "cuda":
                            torch.cuda.synchronize(dev)
                        _wc_path = os.path.join(log_dir, f"model_wc_{_wc_idx}_{iteration}.pt")
                        _wc_state = dict(self.learner.get_state_dict())
                        if self._async_checkpoint_enabled:
                            from .async_checkpoint import AsyncCheckpoint

                            if self._checkpoint_writer is None:
                                self._checkpoint_writer = AsyncCheckpoint()
                            self._checkpoint_writer.save(_wc_state, _wc_path, logger)
                        else:
                            _wc_tmp = f"{_wc_path}.{os.getpid()}.tmp"
                            try:
                                torch.save(_wc_state, _wc_tmp)
                                os.replace(_wc_tmp, _wc_path)
                            finally:
                                if os.path.exists(_wc_tmp):
                                    os.unlink(_wc_tmp)
                        wc_saved_records.append(
                            {
                                "index": int(_wc_idx),
                                "target_sec": round(_wc_target, 3),
                                "actual_sec": round(_wc_elapsed, 3),
                                "iteration": int(iteration),
                                "path": str(_wc_path),
                            }
                        )
                        print(
                            f"[WallClockCkpt] idx={_wc_idx}/{len(wc_targets)} iter={iteration} "
                            f"target={_wc_target:.1f}s actual={_wc_elapsed:.2f}s path={_wc_path}",
                            flush=True,
                        )

            # --- Finalize ---
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            if getattr(self, "_checkpoint_writer", None) is not None:
                self._checkpoint_writer.wait()
            _flush_collector_metrics(final=True)
            if reward_history:
                last_mean_reward = float(reward_history[-1])
                best_mean_reward = max(best_mean_reward, last_mean_reward)
                has_logged_reward = True

            completed_iters = max(iteration - start_iteration + 1, 0)
            ratio = (
                float(self._collector_steps_training) / float(completed_iters)
                if completed_iters > 0
                else 1.0
            )
            total_col_steps = int(self._collector_steps_prefill + self._collector_steps_training)
            cast(dict[str, Any], self.runtime_manifest["replay_ingress"]).update(
                {
                    "published_sequence": total_col_steps,
                    "release_sequence": total_col_steps,
                }
            )
            self.runtime_manifest["single_process_1g"] = {
                **cast(dict[str, Any], self.runtime_manifest.get("single_process_1g", {})),
                "collector_steps_prefill": int(self._collector_steps_prefill),
                "collector_steps_training": int(self._collector_steps_training),
                "learner_iterations": int(completed_iters),
                "collect_to_update_ratio": round(ratio, 6),
                "final_replay_size": int(replay_buffer._size_int),
                "final_replay_ptr": int(replay_buffer._ptr_int),
            }
            if replay_buffer.c51_per is not None:
                self.runtime_manifest["c51_per"] = replay_buffer.c51_per.manifest(
                    replay_buffer._size_int
                )
            if _fm_env_flag("FLASHMIMIC_FUSE_REPLAY_MIRROR", default=True) or fused_mirror_calls > 0:
                self.runtime_manifest["fused_replay_mirror"] = {
                    "enabled": _fm_env_flag("FLASHMIMIC_FUSE_REPLAY_MIRROR", default=True),
                    "calls": int(fused_mirror_calls),
                }
            if mjwarp_cap_audit is not None:
                _mjw_final = {
                    "steps": int(mjwarp_cap_audit["steps"]),
                    "mjwarp_nconmax": int(mjwarp_cap_audit["nconmax"]),
                    "mjwarp_naconmax": int(mjwarp_cap_audit["naconmax"]),
                    "mjwarp_njmax": int(mjwarp_cap_audit["njmax"]),
                    "mjwarp_nacon_overflow": int(mjwarp_cap_audit["nacon_ovf"].item()),
                    "mjwarp_nefc_overflow": int(mjwarp_cap_audit["nefc_ovf"].item()),
                    "mjwarp_peak_nacon": int(mjwarp_cap_audit["peak_nacon"].item()),
                    "mjwarp_peak_nefc": int(mjwarp_cap_audit["peak_nefc"].item()),
                }
                self.runtime_manifest["mjwarp_capacity"] = _mjw_final
                print(
                    "SONIC-MJWARP-CAPACITY " + json.dumps(_mjw_final, allow_nan=False),
                    flush=True,
                )
            if async_to_bridge is not None:
                _to_manifest = async_to_bridge.manifest()
                self.runtime_manifest["async_cpu_to"] = _to_manifest
                print(
                    "FLASHMIMIC-ASYNC-CPU-TO " + json.dumps(_to_manifest, allow_nan=False),
                    flush=True,
                )
            if ckpt_wall_records:
                self.runtime_manifest["checkpoint_wall_times"] = ckpt_wall_records
            if wc_saved_records:
                self.runtime_manifest["wall_clock_checkpoints"] = wc_saved_records
            self.runtime_manifest["cuda_graph"] = self._cuda_graph_runtime_manifest()

            self._shutdown_collector()
            logger.update_runtime_manifest(dict(self.runtime_manifest))
            self._persist_runtime_manifest_snapshot(
                self._lifecycle_log_dir,
                phase="single_process_1g_completed",
                iteration=iteration,
            )

            final_ckpt_path = os.path.join(log_dir, f"model_{max_iterations}.pt")
            if ckpt_path != final_ckpt_path and self._wants_checkpoint(max_iterations):
                saved_path = self._save_checkpoint(
                    log_dir=log_dir, iteration=max_iterations, logger=logger
                )
                if saved_path is not None:
                    ckpt_path = saved_path
            elif ckpt_path is None and save_interval > 0:
                saved_path = self._save_checkpoint(
                    log_dir=log_dir, iteration=max_iterations, logger=logger
                )
                if saved_path is not None:
                    ckpt_path = saved_path

            replay_buffer.close()
            self._sp_replay = None
            logger.finish()
            self.last_run_summary = self._make_summary(
                "completed",
                iteration,
                logger,
                last_mean_reward if has_logged_reward else None,
                best_mean_reward if has_logged_reward else None,
                ckpt_path,
                train_start_wall,
                None,
            )
            self._shutdown_recorder.record_normal_completion()
            self._record_shutdown_diagnostics(logger)
            self._active_logger = None
        except LifecycleStop:
            raise
        except BaseException:
            try:
                self.last_run_summary = self._make_summary(
                    "failed",
                    iteration,
                    logger,
                    None,
                    None,
                    ckpt_path,
                    train_start_wall,
                    None,
                )
            except BaseException:
                self.last_run_summary = self._minimal_failed_summary("failed")
            raise
        finally:
            self._shutdown_collector()
            if saved_warp_stream is not None:
                try:
                    wp_mod, prev_wp_s, wp_d = saved_warp_stream
                    wp_mod.set_stream(prev_wp_s, wp_d)
                except Exception:
                    pass
            if self._sp_replay is not None:
                self._sp_replay.close()
                self._sp_replay = None
            gc.collect()


# ---------------------------------------------------------------------------
# Builder & CLI Entry Point (strictly opt-in)
# ---------------------------------------------------------------------------


class _CachedProbeEnv:
    def __init__(self, obs_groups_spec: Any, action_space: Any) -> None:
        self.obs_groups_spec = obs_groups_spec
        self.action_space = action_space

    def close(self) -> None:
        return None


def build_single_process_1g_runner(
    cfg: DictConfig,
    *,
    log_dir: str | None = None,
    step_profiler: Any | None = None,
) -> SingleProcessFlashSACRunner:
    """Build ``SingleProcessFlashSACRunner`` reusing ``build_sonic_flashsac_runner`` for parity."""
    from unilab.rl.runtime.offpolicy.thread_budget import (
        apply_torch_thread_runtime,
        resolve_torch_thread_runtime,
    )
    from unilab.scripts.train_offpolicy import (
        apply_backend_env_device_override,
        build_offpolicy_env_cfg_override,
        configure_backend_process_device,
        default_device,
        registry_env_factory,
        resolve_backend_process_device,
        resolve_collector_tensor_placement,
        resolve_nan_guard_cfg,
        resolve_runtime_settings,
    )

    from .builder import _algo_param, _replay_storage_dtype, build_sonic_flashsac_runner

    sp_cfg = parse_single_process_1g_config(cfg)
    if not sp_cfg.enabled:
        raise ValueError("build_single_process_1g_runner called with single_process_1g disabled")

    sim_backend = str(cfg.training.sim_backend)
    configured_device = OmegaConf.select(cfg, "training.device", default=None)
    rank_device = str(default_device(torch, configured_device))
    bound_device = configure_backend_process_device(sim_backend, rank_device)
    if bound_device is not None:
        rank_device = bound_device
    if torch.device(rank_device).type == "cuda":
        torch.cuda.set_device(rank_device)

    env_factory = registry_env_factory(str(cfg.training.task_name), sim_backend)
    env_cfg_override = apply_backend_env_device_override(
        build_offpolicy_env_cfg_override("flashsac", cfg),
        sim_backend,
        learner_device=rank_device,
    )

    probe_env = env_factory(1, env_cfg_override)
    try:
        probe_state = probe_env.init_state()
        probe_obs = probe_state.obs.get("obs")
        obs_groups_spec = dict(probe_env.obs_groups_spec)
        action_space = probe_env.action_space
    finally:
        probe_env.close()

    torch_thread_runtime = resolve_torch_thread_runtime(
        getattr(cfg.training, "torch_threads", None), cpu_count=None
    )
    apply_torch_thread_runtime(torch_thread_runtime, role="learner")

    nan_guard_cfg = resolve_nan_guard_cfg(cfg.training)
    if nan_guard_cfg is None:
        nan_guard_factory = None
    else:
        from unilab.training.tensor_runtime_hooks import tensor_nan_guard_factory

        nan_guard_factory = tensor_nan_guard_factory

    runtime_settings = resolve_runtime_settings(
        cfg, algo_name="FlashSAC", num_envs=int(cfg.algo.num_envs)
    )
    placement = resolve_collector_tensor_placement(
        cfg, device=rank_device, algo_name="FlashSAC"
    )
    probe_tensor_native = isinstance(probe_obs, torch.Tensor) and str(
        probe_obs.device
    ).startswith("cuda")
    if probe_tensor_native != placement.collector_tensor_native:
        raise ValueError(
            f"SingleProcess1G probe env produced "
            f"{'CUDA' if probe_tensor_native else 'CPU'} observations, expected "
            f"{'CUDA' if placement.collector_tensor_native else 'CPU'}"
        )

    # Reuse build_sonic_flashsac_runner verbatim for 100% identical learner construction,
    # disabling redundant Inductor-CUDAGraph actor inference wrapper when our in-process
    # SingleProcessInferenceEngine owns static inference CUDA Graph capture.
    learner_cfg = copy.deepcopy(cfg)
    OmegaConf.set_struct(learner_cfg, False)
    if sp_cfg.inference_cudagraph:
        learner_cfg.algo.algo_params.compile_actor_inference = False
        learner_cfg.algo.algo_params.compile_actor_inference_cudagraph = False

    def _cached_probe_factory(num_envs: int, override: Any = None):
        del num_envs, override
        return _CachedProbeEnv(obs_groups_spec, action_space)

    base_runner = build_sonic_flashsac_runner(
        learner_cfg,
        env_factory=_cached_probe_factory,
        env_cfg_override=env_cfg_override,
        replay_prefetch_mode=getattr(cfg.training, "replay_prefetch_mode", "one_tick"),
        device=rank_device,
        nan_guard_cfg=nan_guard_cfg,
        nan_guard_factory=nan_guard_factory,
        torch_thread_runtime=torch_thread_runtime,
        collector_cpu_ids=None,
        dp_sync=None,
        backend_device_resolver=resolve_backend_process_device,
        backend_device_configurer=configure_backend_process_device,
        runtime_settings=runtime_settings,
        inference_placement=placement,
    )

    storage_dtype = _replay_storage_dtype(cfg)
    batch_transform = build_replay_batch_transform(
        _algo_param(cfg.algo, "replay_batch_transform", None)
    )
    td_lambda_on = _algo_param(cfg.algo, "td_lambda", None) is not None
    c51_per_cfg = parse_c51_per_config(_algo_param(cfg.algo, "c51_per", None))
    vec_c51_cfg = getattr(base_runner.learner, "vector_c51", None)
    replay_vec_reward_dim = int(vec_c51_cfg.num_channels) if vec_c51_cfg is not None else 0
    async_cpu_to_cfg = parse_async_cpu_to_config(cfg)
    async_cpu_to_full_cfg = (
        OmegaConf.to_container(cfg, resolve=True) if async_cpu_to_cfg.enabled else None
    )

    return SingleProcessFlashSACRunner(
        learner=base_runner.learner,
        env_name=cfg.training.task_name,
        algo_type="flashsac",
        env_factory=env_factory,
        num_envs=int(cfg.algo.num_envs),
        replay_buffer_n=int(cfg.algo.replay_buffer_n),
        batch_size=runtime_settings.batch_size,
        learning_starts=int(cfg.algo.learning_starts),
        updates_per_step=runtime_settings.updates_per_step,
        policy_frequency=int(cfg.algo.policy_frequency),
        target_frequency=int(_algo_param(cfg.algo, "target_frequency", 1)),
        policy_before_critic=bool(_algo_param(cfg.algo, "policy_before_critic", False)),
        env_steps_per_sync=int(cfg.training.env_steps_per_sync),
        device=rank_device,
        obs_normalization=bool(cfg.algo.obs_normalization),
        sim_backend=sim_backend,
        env_cfg_override=env_cfg_override,
        seed=cfg.algo.seed,
        trace_enabled=False,
        trace_output_dir=None,
        trace_thread_time=False,
        trace_cuda_events=False,
        replay_prefetch_mode=getattr(cfg.training, "replay_prefetch_mode", "one_tick"),
        nan_guard_cfg=nan_guard_cfg,
        nan_guard_factory=nan_guard_factory,
        torch_thread_runtime=torch_thread_runtime,
        collector_cpu_ids=None,
        dp_sync=None,
        backend_device_resolver=resolve_backend_process_device,
        backend_device_configurer=configure_backend_process_device,
        inference_placement=placement,
        runtime_settings=runtime_settings,
        log_interval=int(cfg.training.log_interval),
        async_checkpoint=bool(OmegaConf.select(cfg, "training.async_checkpoint", default=False)),
        replay_pipeline_factory=base_runner.replay_pipeline_factory,
        single_process_cfg=sp_cfg,
        replay_storage_dtype=storage_dtype,
        replay_n_step=int(cfg.algo.algo_params.n_step),
        replay_triton_pack=bool(_algo_param(cfg.algo, "n_step_replay_triton", False)),
        replay_all_horizons=td_lambda_on,
        replay_decay_step=int(_algo_param(cfg.algo, "decay_step", 0)),
        replay_min_weight=float(_algo_param(cfg.algo, "replay_min_weight", 0.1)),
        replay_num_buckets=int(_algo_param(cfg.algo, "replay_num_buckets", 2000)),
        replay_batch_transform=batch_transform,
        c51_per_cfg=c51_per_cfg,
        step_profiler=step_profiler,
        replay_vec_reward_dim=replay_vec_reward_dim,
        async_cpu_to_cfg=async_cpu_to_cfg,
        async_cpu_to_full_cfg=async_cpu_to_full_cfg,
    )


def main(cfg: DictConfig) -> None:
    """Train SONIC FlashSAC with single-process zero-MPS 1-GPU runner."""
    from unilab.scripts.train_offpolicy import (
        ExperimentTracker,
        apply_configured_training_seed,
        assert_offpolicy_task_choice_matches_algo,
        build_failure_summary,
        default_device,
        enable_faulthandler,
        ensure_registries,
        resolve_run_log_dir,
        resolve_train_resume_checkpoint,
    )

    from .lifecycle import resolve_offpolicy_lifecycle

    enable_faulthandler()
    sp_cfg = parse_single_process_1g_config(cfg)
    if not sp_cfg.enabled:
        raise ValueError("single_process_1g.main requires single_process_1g enabled")
    ensure_registries()

    algo_name = cfg.algo.algo
    task_name = cfg.training.task_name
    assert_offpolicy_task_choice_matches_algo(cfg, algo_name=algo_name)
    configured_device = str(OmegaConf.select(cfg, "training.device", default="auto") or "auto")
    resolved_device = str(default_device(torch, configured_device))
    if torch.device(resolved_device).type == "cuda":
        torch.cuda.set_device(resolved_device)
    seed_info = apply_configured_training_seed(cfg, torch_runtime=True, cuda=True)
    log_dir = resolve_run_log_dir(cfg, world_size=1)

    tracker = ExperimentTracker(
        root_dir=Path.cwd(),
        log_dir=log_dir,
        algo_name=algo_name,
        task_name=task_name,
        sim_backend=cfg.training.sim_backend,
        training_cfg=cfg.training,
        full_cfg=cfg,
        device=resolved_device,
        configured_device=configured_device,
        device_resolution={
            "learner": {"configured": configured_device, "resolved": resolved_device},
            "collector": {"configured": configured_device, "resolved": resolved_device},
        },
        seed_info=seed_info,
    )
    tracker.start()
    runner: SingleProcessFlashSACRunner | None = None
    try:
        lifecycle_hook, checkpoint_iterations = resolve_offpolicy_lifecycle(cfg.training)
        runner = build_single_process_1g_runner(cfg, log_dir=log_dir)
        runner.learn(
            max_iterations=cfg.algo.max_iterations,
            save_interval=cfg.algo.save_interval,
            log_dir=log_dir,
            logger_type=cfg.training.logger,
            resume_checkpoint=resolve_train_resume_checkpoint(cfg),
            lifecycle_hook=lifecycle_hook,
            checkpoint_iterations=checkpoint_iterations,
        )
        run_summary = getattr(runner, "last_run_summary", None)
        if isinstance(run_summary, dict) and run_summary.get("status") not in (None, "completed"):
            raise RuntimeError(
                f"SingleProcess1G training ended with status={run_summary.get('status')!r}"
            )
        tracker.update_summary(run_summary)
    except BaseException as exc:
        tracker.update_summary(build_failure_summary(exc, getattr(runner, "last_run_summary", None)))
        raise
    finally:
        if runner is not None:
            runner.close()
        tracker.finish()
