"""Pausable FlashSAC replay pipeline with FP16 GPU ring storage and lifecycle hooks.

Subclasses UniLab's ``AgeBiasedReplayPipeline`` (Apache-2.0) to support
checkpoint lifecycle pause/retention audits and mixed-precision FP16 ring
storage (keeping rewards/dones/truncated authoritative in FP32 and up-casting
sampled batches back to FP32).
"""

from __future__ import annotations

import inspect
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict
from typing import Any, cast

import torch
from unilab.rl.algos.flash_sac.replay import (
    AgeBiasedReplayPipeline,
    sample_biased_replay_indices,
)
from unilab.rl.runtime.device import sync_device
from unilab.rl.runtime.ipc.completion import wait_completion
from unilab.rl.runtime.ipc.replay_pipelines.device import (
    _ring_spans,
    _validate_device_memory_budget,
)

_SCALAR_INDEX = {"rewards": 0, "dones": 1, "truncated": 2}


def normalize_replay_storage_dtype(value: str | torch.dtype) -> torch.dtype:
    """Resolve the packed device-ring storage dtype.

    ``float16`` stores the bounded columns (obs/next_obs/actions and, when
    present, critic/next_critic) as fp16 and keeps rewards/dones/truncated in
    a separate fp32 column block; sampled batches are up-cast to fp32 during
    the gather. ``float32`` keeps the entire ring in fp32. Unknown spellings
    fail closed.
    """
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


def install_storage_dtype_preflight(*, storage_dtype: str | torch.dtype) -> None:
    """Make UniLab's conservative CUDA pre-flight budget aware of ``storage_dtype``.

    ``DoubleBufferOffPolicyRunner._learn_impl`` imports
    ``estimate_cuda_tensor_runtime_bytes`` at call time and assumes full-FP32
    replay storage (``capacity * row_width * 4``). When ``storage_dtype`` is
    ``float16``, replace the storage term with the mixed FP16 ring + FP32 scalar
    block (plus gather scratch) so 24 GB / 48 GB GPUs are not falsely rejected.
    Calling with ``float32`` restores the original estimator.
    """
    from unilab.rl.runtime.ipc import memory_budget as mb

    dtype = normalize_replay_storage_dtype(storage_dtype)
    original = getattr(
        mb.estimate_cuda_tensor_runtime_bytes,
        "_storage_dtype_original",
        mb.estimate_cuda_tensor_runtime_bytes,
    )
    if dtype == torch.float32:
        mb.estimate_cuda_tensor_runtime_bytes = original
        return

    dtype_name = str(dtype).removeprefix("torch.")

    def estimate(**kwargs: Any) -> dict[str, Any]:
        out = dict(original(**kwargs))
        rows = int(kwargs["replay_buffer_n"]) * int(kwargs["num_envs"])
        row_width = int(out["replay_row_width"])
        sample_count = int(kwargs["sample_count"])
        ring_bytes, scalar_bytes = replay_storage_bytes(
            capacity=rows, storage_width=row_width, storage_dtype=dtype
        )
        storage = ring_bytes + scalar_bytes
        gather_scratch = sample_count * (row_width * dtype.itemsize + 3 * 4)
        exact = storage + int(out["learner_batch_slots"]) + gather_scratch + int(out["replay_ingress"])
        overhead = max(
            int(exact * mb.CUDA_TENSOR_RUNTIME_OVERHEAD_FRACTION),
            mb.CUDA_TENSOR_RUNTIME_MIN_OVERHEAD_BYTES,
        )
        packed = int(out["replay_storage"])
        out.update(
            replay_storage=storage,
            replay_storage_dtype=dtype_name,
            replay_storage_ring_bytes=ring_bytes,
            replay_storage_scalar_bytes=scalar_bytes,
            replay_gather_scratch_bytes=gather_scratch,
            conservative_replay_overhead=overhead,
            total=int(out["inference_total"]) + exact + overhead,
        )
        out["breakdown"] = (
            f"[ReplayStorage] dtype={dtype_name} pre-flight replay storage {storage / 1024**2:.1f} MB "
            f"(ring {ring_bytes / 1024**2:.1f} MB + fp32 scalars {scalar_bytes / 1024**2:.1f} MB; "
            f"fp32 would be {packed / 1024**2:.1f} MB); gather scratch {gather_scratch / 1024**2:.1f} MB; "
            f"slack {overhead / 1024**2:.1f} MB; total {out['total'] / 1024**2:.1f} MB\n"
            + str(out["breakdown"])
        )
        return out

    estimate._storage_dtype_original = original  # type: ignore[attr-defined]
    mb.estimate_cuda_tensor_runtime_bytes = estimate


class _CapacityShim:
    """Lets UniLab 1.5.10's FP32 base constructor allocate a 1-row placeholder."""

    def __init__(self, replay_buffer: Any, capacity: int) -> None:
        object.__setattr__(self, "_rb", replay_buffer)
        object.__setattr__(self, "capacity", int(capacity))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._rb, name)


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


class PausableAgeBiasedReplayPipeline(AgeBiasedReplayPipeline):
    """``AgeBiasedReplayPipeline`` whose daemon work can be suspended.

    The daemon loop takes ``_work_lock`` around each work pass, so holding it
    in :meth:`paused` parks the daemon between passes without losing any
    pending prepare, slot, seed, pointer or metadata.

    Also supports optional ``storage_dtype="float16"`` (default ``"float32"``):
    bounded columns live in an FP16 ring while ``rewards``/``dones``/``truncated``
    live in an authoritative FP32 ``_gpu_scalars`` tensor, and gathers up-cast to
    the FP32 ``_gpu_packed`` slots.
    """

    def __init__(
        self,
        replay_buffer: Any,
        *args: Any,
        replay_batch_transform: Callable | None = None,
        transform_batch_size: int | None = None,
        storage_dtype: str | torch.dtype = "float32",
        triton_gather: bool = False,
        _allocate_gather_scratch: bool = True,
        **kwargs: Any,
    ) -> None:
        # The daemon thread may start inside super().__init__.
        self._work_lock = threading.RLock()
        if replay_batch_transform is not None and not transform_batch_size:
            raise ValueError("replay_batch_transform needs transform_batch_size")
        self._replay_batch_transform = replay_batch_transform
        self._transform_batch_size = int(transform_batch_size or 0)
        self._transformed: tuple[int, dict[str, torch.Tensor]] | None = None
        self._storage_dtype = normalize_replay_storage_dtype(storage_dtype)
        rew_col = int(replay_buffer._rew_col)
        done_col = int(replay_buffer._done_col)
        trunc_col = int(replay_buffer._trunc_col)
        if (done_col, trunc_col) != (rew_col + 1, rew_col + 2):
            raise ValueError(
                f"Expected contiguous (rewards, dones, truncated) columns; got {(rew_col, done_col, trunc_col)}"
            )
        self._scalar_sl = slice(rew_col, trunc_col + 1)
        from unilab.rl.runtime.ipc.replay_pipelines.device import DeviceReplayPipeline

        self._upstream_mixed_storage = (
            "storage_dtype" in inspect.signature(DeviceReplayPipeline.__init__).parameters
        )
        if self._upstream_mixed_storage:
            super().__init__(replay_buffer, *args, storage_dtype=self._storage_dtype, **kwargs)
            if self._storage_dtype != torch.float32:
                ring_bytes, scalar_bytes = replay_storage_bytes(
                    capacity=self._capacity,
                    storage_width=self._storage_width,
                    storage_dtype=self._storage_dtype,
                )
                fp32_bytes = self._capacity * self._storage_width * 4
                total_bytes = ring_bytes + scalar_bytes
                saved_gib = (fp32_bytes - total_bytes) / 2**30
                pct = 100.0 * (1.0 - total_bytes / max(fp32_bytes, 1))
                print(
                    f"[ReplayStorage] dtype={str(self._storage_dtype).removeprefix('torch.')} "
                    f"capacity={self._capacity} width={self._storage_width} "
                    f"ring_bytes={ring_bytes} scalar_bytes={scalar_bytes} total_bytes={total_bytes} "
                    f"fp32_bytes={fp32_bytes} saved={saved_gib:.2f}GiB (-{pct:.2f}%) "
                    f"gather_impl={getattr(self, '_gather_impl', 'unknown')}",
                    flush=True,
                )
            return

        self._gpu_scalars: torch.Tensor | None = None
        self._gather_scratch: torch.Tensor | None = None
        self._scalar_scratch: torch.Tensor | None = None
        self._triton_packed_gather: Callable[..., None] | None = None
        self._triton_packed_verified = False
        self._triton_packed_fallback_reason: str | None = None

        if self._storage_dtype == torch.float32:
            super().__init__(replay_buffer, *args, **kwargs)
            return

        if triton_gather:
            from .n_step_triton import gather_packed_rows_triton

            self._triton_packed_gather = gather_packed_rows_triton
            _allocate_gather_scratch = False

        # Hold _work_lock across base construction so the daemon thread cannot
        # touch the 1-row placeholder before we install the real FP16 ring.
        with self._work_lock:
            super().__init__(_CapacityShim(replay_buffer, 1), *args, **kwargs)
            self._replay_buffer = replay_buffer
            if self._submitted_ptr or self._visible_ptr:
                raise RuntimeError("replay ingress started before mixed-precision ring was installed")
            self._capacity = int(replay_buffer.capacity)
            del self._gpu_storage
            if self._device.type == "cuda":
                torch.cuda.empty_cache()
            ring_bytes, scalar_bytes = replay_storage_bytes(
                capacity=self._capacity,
                storage_width=self._storage_width,
                storage_dtype=self._storage_dtype,
            )
            scratch_bytes = (
                self._sample_count * (self._storage_width * self._storage_dtype.itemsize + 3 * 4)
                if _allocate_gather_scratch
                else 0
            )
            _validate_device_memory_budget(
                self._device,
                required_bytes=ring_bytes + scalar_bytes + scratch_bytes,
                storage_bytes=ring_bytes + scalar_bytes,
                batch_bytes=scratch_bytes,
                headroom=self._MEMORY_HEADROOM,
            )
            self._gpu_storage = torch.empty(
                (self._capacity, self._storage_width),
                dtype=self._storage_dtype,
                device=self._device,
            )
            self._gpu_scalars = torch.empty(
                (self._capacity, 3),
                dtype=torch.float32,
                device=self._device,
            )
            if _allocate_gather_scratch:
                self._gather_scratch = torch.empty(
                    (self._sample_count, self._storage_width),
                    dtype=self._storage_dtype,
                    device=self._device,
                )
                self._scalar_scratch = torch.empty(
                    (self._sample_count, 3),
                    dtype=torch.float32,
                    device=self._device,
                )
        fp32_bytes = self._capacity * self._storage_width * 4
        total_bytes = ring_bytes + scalar_bytes
        saved_gib = (fp32_bytes - total_bytes) / 2**30
        pct = 100.0 * (1.0 - total_bytes / max(fp32_bytes, 1))
        print(
            f"[ReplayStorage] dtype={str(self._storage_dtype).removeprefix('torch.')} "
            f"capacity={self._capacity} width={self._storage_width} "
            f"ring_bytes={ring_bytes} scalar_bytes={scalar_bytes} total_bytes={total_bytes} "
            f"fp32_bytes={fp32_bytes} saved={saved_gib:.2f}GiB (-{pct:.2f}%)",
            flush=True,
        )

    @property
    def _uses_mixed_storage(self) -> bool:
        if getattr(self, "_upstream_mixed_storage", False):
            return bool(getattr(self, "_storage_dtype", torch.float32) != torch.float32)
        return getattr(self, "_gpu_scalars", None) is not None

    @property
    def transfer_manifest(self) -> dict[str, object]:
        manifest = super().transfer_manifest
        dtype = getattr(self, "_storage_dtype", torch.float32)
        ring_bytes = int(self._gpu_storage.numel() * self._gpu_storage.element_size())
        gpu_scalars = getattr(self, "_gpu_scalars", None)
        scalar_bytes = (
            int(gpu_scalars.numel() * gpu_scalars.element_size())
            if gpu_scalars is not None
            else 0
        )
        manifest["storage_dtype"] = str(dtype).removeprefix("torch.")
        manifest["storage_ring_bytes"] = ring_bytes
        manifest["storage_scalar_bytes"] = scalar_bytes
        manifest["storage_bytes"] = ring_bytes + scalar_bytes
        return manifest

    def _submit_span_copy(
        self,
        *,
        start: int,
        end: int,
        source: torch.Tensor,
        ingress_slot: int,
    ) -> None:
        gpu_scalars = getattr(self, "_gpu_scalars", None)
        has_slot_tx_events = bool(getattr(self._replay_buffer, "has_slot_tx_events", False))
        compact_fp16 = bool(getattr(self._replay_buffer, "is_compact_fp16_ingress", False))
        if (gpu_scalars is None and not has_slot_tx_events) or getattr(
            self, "_upstream_mixed_storage", False
        ):
            super()._submit_span_copy(
                start=start, end=end, source=source, ingress_slot=ingress_slot
            )
            return

        h2d_begin_ns = time.perf_counter_ns()
        start_event = None
        end_event = None
        record_cuda = self._trace_recorder is not None and self._trace_cuda_events

        def copy_spans(*, non_blocking: bool) -> None:
            source_offset = 0
            scalar_source = (
                self._replay_buffer.get_slot_scalars(ingress_slot, end - start)
                if compact_fp16
                else source[:, self._scalar_sl]
            )
            for offset, length in _ring_spans(start, end, self._capacity):
                source_span = source[source_offset : source_offset + length]
                self._gpu_storage[offset : offset + length].copy_(
                    source_span,
                    non_blocking=non_blocking,
                )
                if gpu_scalars is not None:
                    # Rewards/dones/truncated bypass the FP16 ring so TD targets
                    # and n-step window masks keep full FP32 resolution.
                    gpu_scalars[offset : offset + length].copy_(
                        scalar_source[source_offset : source_offset + length],
                        non_blocking=non_blocking,
                    )
                elif compact_fp16:
                    self._gpu_storage[offset : offset + length, self._scalar_sl].copy_(
                        scalar_source[source_offset : source_offset + length],
                        non_blocking=non_blocking,
                    )
                source_offset += length

        if self._device.type == "cuda":
            with torch.cuda.device(self._device), torch.cuda.stream(self._sync_stream):
                if has_slot_tx_events:
                    self._replay_buffer.wait_slot_tx_done(ingress_slot, self._sync_stream)
                else:
                    completion = self._replay_buffer.last_completion
                    wait_completion(
                        completion,
                        stream=self._sync_stream,
                        operation=completion.operation if completion is not None else "step",
                        producer_id=self._replay_buffer.completion_producer_id,
                        last_sequence=self._replay_buffer.completion_sequence,
                    )
                if record_cuda:
                    start_event = cast(Any, torch.cuda.Event(enable_timing=True))
                    end_event = cast(Any, torch.cuda.Event(enable_timing=True))
                    start_event.record()
                copy_spans(non_blocking=True)
                if end_event is not None:
                    end_event.record()
                done_event = cast(Any, torch.cuda.Event())
                done_event.record(self._sync_stream)
        else:
            copy_spans(non_blocking=True)
            done_event = cast(Any, torch.mps.Event())
            done_event.record()
        self._span_events.append((end, done_event, ingress_slot, start, end - start))
        self._submitted_ptr = end
        self.last_incremental_h2d_time_s = (time.perf_counter_ns() - h2d_begin_ns) / 1e9
        if self._trace_recorder is not None and start_event is not None and end_event is not None:
            self._trace_recorder.add_cuda_pending_span(
                "gpu/replay_pipeline_storage_h2d",
                category="gpu",
                cpu_begin_ns=h2d_begin_ns,
                start_event=start_event,
                end_event=end_event,
                args={
                    "h2d_bytes": (end - start)
                    * (self._storage_width * self._storage_dtype.itemsize + 3 * 4),
                    "rows": end - start,
                    "span_start": start,
                    "span_end": end,
                    "ingress_slot": ingress_slot,
                    "pinned_memory": self._host_pinned,
                    "pipeline": "device",
                    "storage_owner": "device",
                    "storage_dtype": str(self._storage_dtype).removeprefix("torch."),
                },
            )

    def _gather_packed_rows_reference(
        self,
        indices: torch.Tensor,
        packed: torch.Tensor,
    ) -> None:
        """Reference PyTorch gather into an FP32 packed batch buffer."""
        gpu_scalars = getattr(self, "_gpu_scalars", None)
        if gpu_scalars is None:
            torch.index_select(self._gpu_storage, 0, indices, out=packed)
            return
        fused = getattr(self, "_fused_gather", None)
        if fused is not None:
            fused(self._gpu_storage, gpu_scalars, indices, packed)
            return
        rows = int(indices.numel())
        raw_scratch = getattr(self, "_gather_scratch", None)
        raw_scalar_scratch = getattr(self, "_scalar_scratch", None)
        scratch = (
            raw_scratch[0]
            if isinstance(raw_scratch, list) and len(raw_scratch) > 0
            else (raw_scratch if isinstance(raw_scratch, torch.Tensor) else None)
        )
        scalar_scratch = (
            raw_scalar_scratch[0]
            if isinstance(raw_scalar_scratch, list) and len(raw_scalar_scratch) > 0
            else (raw_scalar_scratch if isinstance(raw_scalar_scratch, torch.Tensor) else None)
        )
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
        torch.index_select(gpu_scalars, 0, indices, out=scalar_scratch)
        packed[:, self._scalar_sl].copy_(scalar_scratch)

    def _gather_packed_rows(
        self,
        indices: torch.Tensor,
        slot: int,
        *,
        out: torch.Tensor | None = None,
    ) -> None:
        """Gather ring rows into an FP32 packed batch slot."""
        if out is None and getattr(self, "_upstream_mixed_storage", False):
            super()._gather_packed_rows(indices, slot)
            return
        packed = self._gpu_packed[slot] if out is None else out
        triton_fn = getattr(self, "_triton_packed_gather", None)
        gpu_scalars = getattr(self, "_gpu_scalars", None)
        if triton_fn is not None and gpu_scalars is not None and self._device.type == "cuda":
            try:
                triton_fn(
                    self._gpu_storage,
                    indices,
                    packed,
                    rew_col=self._replay_buffer._rew_col,
                    done_col=self._replay_buffer._done_col,
                    trunc_col=self._replay_buffer._trunc_col,
                    scalars=gpu_scalars,
                )
                if not getattr(self, "_triton_packed_verified", False):
                    check_n = min(256, int(indices.numel()))
                    ref = torch.empty(
                        (check_n, self._storage_width), dtype=torch.float32, device=self._device
                    )
                    self._gather_packed_rows_reference(indices[:check_n], ref)
                    if not torch.equal(ref.view(torch.int32), packed[:check_n].view(torch.int32)):
                        raise RuntimeError("startup bitwise mismatch")
                    self._triton_packed_verified = True
                    print(
                        f"[ReplayStorage] Triton 1-pass wide-row gather startup bitwise check PASSED "
                        f"(sw={self._storage_width} dtype={str(self._storage_dtype).removeprefix('torch.')} "
                        f"rows_checked={check_n})",
                        flush=True,
                    )
                return
            except Exception as exc:
                self._triton_packed_fallback_reason = f"{type(exc).__name__}: {exc}"
                self._triton_packed_gather = None
                print(
                    f"[ReplayStorage] Triton 1-pass gather fallback to PyTorch: "
                    f"{self._triton_packed_fallback_reason}",
                    flush=True,
                )
        self._gather_packed_rows_reference(indices, packed)

    def _gather_rows(self, *, visible_size: int, slot: int, gen: torch.Generator) -> None:
        indices = sample_biased_replay_indices(
            visible_size=visible_size,
            capacity=self._capacity,
            current_ptr=int(self._visible_ptr),
            sample_count=self._sample_count,
            decay_step=self.decay_step,
            min_weight=self.min_weight,
            num_buckets=self.num_buckets,
            device=self._device,
            generator=gen,
        )
        self._gather_packed_rows(indices, slot)

    def _device_field_view(self, field_name: str) -> torch.Tensor:
        """Return the authoritative device column view for a replay field."""
        gpu_scalars = getattr(self, "_gpu_scalars", None)
        if gpu_scalars is not None and field_name in _SCALAR_INDEX:
            return gpu_scalars[:, _SCALAR_INDEX[field_name]]
        return self._replay_buffer.field_view(self._gpu_storage, field_name)

    def read_committed_fields(
        self,
        field_names: tuple[str, ...],
        *,
        start_ptr: int,
    ) -> tuple[int, dict[str, torch.Tensor]]:
        if getattr(self, "_gpu_scalars", None) is None or getattr(self, "_upstream_mixed_storage", False):
            return super().read_committed_fields(field_names, start_ptr=start_ptr)

        published_snapshot = self._replay_buffer.published_ptr
        while self._submitted_ptr < published_snapshot:
            if not self._submit_new_spans():
                time.sleep(self._POLL_INTERVAL_S)

        with self._submission_lock:
            for _, event, _, _, _ in self._span_events:
                event.synchronize()
            self._drain_completed_spans_locked()
            end_ptr = self._visible_ptr
            count = min(max(end_ptr - start_ptr, 0), self._capacity)
            field_start = end_ptr - count
            index = field_start % self._capacity
            fields: dict[str, torch.Tensor] = {}
            for field_name in field_names:
                source = self._device_field_view(field_name)
                if index + count <= self._capacity:
                    fields[field_name] = source[index : index + count].clone()
                    continue
                split = self._capacity - index
                fields[field_name] = torch.cat(
                    [source[index:], source[: count - split]],
                    dim=0,
                ).clone()
            if self._device.type == "cuda":
                snapshot_event = cast(Any, torch.cuda.Event())
                snapshot_event.record(torch.cuda.current_stream(self._device))
                assert self._sync_stream is not None
                self._sync_stream.wait_event(snapshot_event)
            return end_ptr, fields

    def sample_large_batch(self, tick_id: int, sample_count: int) -> dict[str, torch.Tensor]:
        """Apply the owner transform to each per-update slice, in update order.

        The fork applied it inside the runner loop to ``{k: v[s:e]}`` for each
        update; doing it here per slice in the same order keeps the transform's
        RNG stream and output identical without copying the runner loop. A
        repeated call for the same tick returns the cached result.
        """
        large = super().sample_large_batch(tick_id, sample_count)
        if self._replay_batch_transform is None:
            return large
        if self._transformed is not None and self._transformed[0] == int(tick_id):
            return self._transformed[1]
        b = self._transform_batch_size
        rows = next(iter(large.values())).shape[0]
        if rows % b:
            raise ValueError(f"large batch rows {rows} not a multiple of batch_size {b}")
        if rows == b:
            out = self._replay_batch_transform(large)
        else:
            parts = [
                self._replay_batch_transform({k: v[s : s + b] for k, v in large.items()})
                for s in range(0, rows, b)
            ]
            out = {k: torch.cat([p[k] for p in parts], 0) for k in parts[0]}
        self._transformed = (int(tick_id), out)
        return out

    def _sync_worker(self) -> None:
        while True:
            with self._work_lock:
                if self._closed:
                    return
                try:
                    did_work = self._drain_completed_spans()
                    did_work |= self._service_pending_prepare()
                    did_work |= self._submit_new_spans()
                except BaseException as exc:
                    with self._prepare_condition:
                        self._prepare_error = exc
                        self._prepare_condition.notify_all()
                    return
            if not did_work:
                time.sleep(self._POLL_INTERVAL_S)

    def retained_state(self) -> dict[str, Any]:
        """Read pause-audit metadata without advancing replay or copying data.

        Call only while the collector is parked and :meth:`paused` is held.
        Addresses identify retained allocations within this process, not data
        checksums or portable checkpoint identities.
        """
        state: dict[str, Any] = {
            "pipeline_id": id(self),
            "replay_buffer_id": id(self._replay_buffer),
            "storage_dtype": str(getattr(self, "_storage_dtype", torch.float32)).removeprefix("torch."),
            "storage_data_ptr": self._gpu_storage.data_ptr(),
            "batch_data_ptrs": [slot.data_ptr() for slot in self._gpu_packed],
            "published_ptr": self._replay_buffer.published_ptr,
            "committed_ptr": int(self._replay_buffer.ptr[0]),
            "committed_size": int(self._replay_buffer.size[0]),
            "submitted_ptr": self._submitted_ptr,
            "visible_ptr": self._visible_ptr,
            "pending_spans": [
                [end, id(event), slot, start, count]
                for end, event, slot, start, count in self._span_events
            ],
            "prepare_tick_id": self._prepare_tick_id,
            "prepare_required_ptr": self._prepare_required_ptr,
            "prepare_state": self._prepare_state,
            "prepared_metadata": (
                asdict(self._prepared_metadata) if self._prepared_metadata is not None else None
            ),
            "hot_metadata": asdict(self._hot_metadata) if self._hot_metadata is not None else None,
            "hot_slot": self._hot,
            "cold_slot": self._cold,
            "has_hot_batch": self._has_hot_batch,
            "base_seed": self._base_seed,
        }
        gpu_scalars = getattr(self, "_gpu_scalars", None)
        if gpu_scalars is not None:
            state["scalars_data_ptr"] = gpu_scalars.data_ptr()
        return state

    @contextmanager
    def paused(self) -> Iterator[None]:
        """Suspend daemon submissions and retain all ingress/prepare state.

        The caller must first park the collector at its next inference request.
        Already-submitted device work finishes before entry. The learner thread
        must not drive replay while in this scope.
        """
        with self._work_lock:
            if self._closed:
                raise RuntimeError("Cannot pause a closed replay pipeline")
            if self._prepare_error is not None:
                raise self._prepare_error
            if self._sync_stream is not None:
                self._sync_stream.synchronize()
            else:
                sync_device(self._device)
            yield

    def close(self) -> None:
        super().close()
        if not getattr(self, "_upstream_mixed_storage", False):
            self._gather_scratch = None
            self._scalar_scratch = None
            if getattr(self, "_gpu_scalars", None) is not None:
                self._gpu_scalars = None
