"""Multi-step n-step critic targets on the one-step device replay ring.

Owned by SONIC. The ring keeps UniLab's packed one-step rows unchanged; this pipeline
samples the same start rows as ``PausableAgeBiasedReplayPipeline`` (same sampler, same
RNG use), keeps the one-step row in the batch (the actor update still reads it), and
adds an n-step view of the following rows of the same environment.

Layout facts it relies on (checked in ``__init__`` / the CPU smoke):

* the collector writes one full ``num_envs`` vector per env step, in env order, so the
  row with absolute ingress index ``a`` belongs to env ``a % num_envs`` and its next
  step is ``a + num_envs`` (the same fact ``replay_dedup.py`` uses);
* ``capacity`` is a multiple of ``num_envs`` (``replay_buffer_n * num_envs``), so the
  successor's physical row is ``(p + num_envs) % capacity`` across the ring wrap;
* ``dones`` = terminated | truncated and ``truncated`` = timeout-bootstrap mask
  (UniLab ``ReplayBuffer.add`` contract); done rows carry the real terminal next obs.

Per sampled start row (k = 0..n-1) the window stops after the first done row, and
before any row that is not yet committed (``a + k*num_envs >= visible_ptr``). The
last row in the window supplies ``next_obs`` / ``next_critic`` / ``dones`` /
``truncated``, so a truncation inside the window bootstraps from its terminal
observation exactly like the one-step target, a termination does not bootstrap, and
a window cut at the replay frontier bootstraps from the newest committed next obs
with discount gamma**L (L = window length). Rewards are returned per step with an
``active`` mask; discounting happens in the learner with its current gamma.

When ``storage_dtype="float16"`` is enabled on the ring, step-wise rewards, dones
and truncated masks are read from the authoritative FP32 ``_gpu_scalars`` tensor,
while bounded observation/critic columns are up-cast to FP32 into the output slots.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from unilab.rl.algos.flash_sac.replay import sample_biased_replay_indices
from unilab.rl.runtime.ipc.replay_pipelines.device import _validate_device_memory_budget

from .replay import PausableAgeBiasedReplayPipeline

N_STEP_KEYS = (
    "nstep_rewards",
    "nstep_active",
    "nstep_dones",
    "nstep_truncated",
    "nstep_next_obs",
    "nstep_next_critic",
    "nstep_mid_obs",
)

TD_LAMBDA_KEYS = (
    "nstep_step_dones",
    "nstep_step_truncated",
    "nstep_all_next_obs",
    "nstep_all_next_critic",
)


def resolve_td_lambda_weights(
    n_step: int, spec: Mapping[str, Any]
) -> tuple[float | None, tuple[float, ...]]:
    """Resolve normalized truncated TD(lambda) weights for horizons 1..n_step.

    Standard truncated geometric weights:
      w_n = (1 - lam) * lam^(n - 1)  for n = 1 .. N - 1,
      w_N = lam^(N - 1)              (absorbs remaining tail mass so sum(w) == 1).
    Edge cases: lam = 0 -> (1, 0, ..., 0) (exact 1-step); lam = 1 -> (0, ..., 0, 1) (pure N-step).
    Explicit ``weights`` (length N, non-negative, positive sum) are supported for numerical gates
    such as w_3 = 1 equivalence against n_step = 3.
    """
    n = int(n_step)
    if n < 2:
        raise ValueError(f"td_lambda requires n_step >= 2, got {n}")
    if not isinstance(spec, Mapping):
        raise ValueError("td_lambda spec must be a mapping")
    allowed = {"lambda", "lambda_", "weights"}
    unknown = set(spec) - allowed
    if unknown:
        raise ValueError(f"Unknown td_lambda keys: {sorted(unknown)}")
    raw_weights = spec.get("weights")
    has_lam = ("lambda" in spec and spec["lambda"] is not None) or (
        "lambda_" in spec and spec["lambda_"] is not None
    )
    if "lambda" in spec and "lambda_" in spec and spec["lambda"] is not None and spec["lambda_"] is not None:
        raise ValueError("Specify only one of td_lambda.lambda or td_lambda.lambda_")
    if raw_weights is not None:
        if not isinstance(raw_weights, Sequence) or isinstance(raw_weights, (str, bytes)):
            raise ValueError("td_lambda.weights must be a sequence of floats")
        vals = [float(x) for x in raw_weights]
        if len(vals) != n:
            raise ValueError(f"td_lambda.weights must have length n_step={n}, got {len(vals)}")
        if any(not math.isfinite(x) or x < 0.0 for x in vals):
            raise ValueError("td_lambda.weights must be finite and non-negative")
        total = sum(vals)
        if not (math.isfinite(total) and total > 0.0):
            raise ValueError("td_lambda.weights must have positive sum")
        if abs(total - 1.0) > 1e-12:
            vals = [x / total for x in vals]
        lam_val = (
            float(spec["lambda"])
            if spec.get("lambda") is not None
            else (float(spec["lambda_"]) if spec.get("lambda_") is not None else None)
        )
        return lam_val, tuple(vals)
    if not has_lam:
        raise ValueError("td_lambda requires either lambda (in [0, 1]) or explicit weights")
    lam = float(spec["lambda"] if spec.get("lambda") is not None else spec["lambda_"])
    if not math.isfinite(lam) or not (0.0 <= lam <= 1.0):
        raise ValueError(f"td_lambda.lambda must be finite in [0, 1], got {lam!r}")
    if lam == 0.0:
        weights = (1.0,) + (0.0,) * (n - 1)
    elif lam == 1.0:
        weights = (0.0,) * (n - 1) + (1.0,)
    else:
        w = [(1.0 - lam) * (lam ** k) for k in range(n - 1)]
        w.append(lam ** (n - 1))
        weights = tuple(w)
    return lam, weights


def n_step_columns(
    *, n_step: int, obs_dim: int, critic_dim: int, all_horizons: bool = False
) -> dict[str, slice]:
    """Column layout of the per-slot n-step tensor."""
    n, o, c = int(n_step), int(obs_dim), int(critic_dim)
    fields: list[tuple[str, int]] = [
        ("nstep_rewards", n),
        ("nstep_active", n),
        ("nstep_dones", 1),
        ("nstep_truncated", 1),
        ("nstep_next_obs", o),
        ("nstep_next_critic", c),
        ("nstep_mid_obs", (n - 1) * o),
    ]
    if all_horizons:
        fields.extend(
            (
                ("nstep_step_dones", n),
                ("nstep_step_truncated", n),
                ("nstep_all_next_obs", (n - 1) * o),
                ("nstep_all_next_critic", (n - 1) * c),
            )
        )
    cols: dict[str, slice] = {}
    at = 0
    for name, width in fields:
        cols[name] = slice(at, at + width)
        at += width
    cols["_width"] = slice(0, at)
    return cols


@torch.no_grad()
def gather_n_step(
    storage: torch.Tensor,
    indices: torch.Tensor,
    first: torch.Tensor,
    out: torch.Tensor,
    scratch: torch.Tensor,
    *,
    visible_ptr: int,
    num_envs: int,
    n_step: int,
    layout: Any,
    scalars: torch.Tensor | None = None,
    scalar_scratch: torch.Tensor | None = None,
    all_horizons: bool = False,
) -> None:
    """Fill ``out`` (rows x n_step_columns width) for physical start ``indices``.

    ``first`` is the already gathered FP32 one-step row block for ``indices`` (with
    authoritative FP32 scalars); ``scratch`` is a (rows x storage width) buffer of
    ``storage.dtype``. When ``storage`` is mixed-precision (e.g. FP16), ``scalars``
    must supply the authoritative FP32 ``(capacity, 3)`` ``[rewards, dones, truncated]``
    table. Runs on the current stream, no host sync.
    """
    rb = layout
    n, N = int(n_step), int(num_envs)
    capacity = int(storage.shape[0])
    if storage.dtype != torch.float32 and scalars is None:
        raise ValueError(
            f"gather_n_step with storage dtype {storage.dtype} requires authoritative float32 scalars"
        )
    if scratch.dtype != storage.dtype:
        raise ValueError(
            f"gather_n_step scratch dtype {scratch.dtype} must match storage dtype {storage.dtype}"
        )
    if first.dtype != out.dtype:
        raise ValueError(
            f"gather_n_step first dtype {first.dtype} must match out dtype {out.dtype}"
        )
    if scalars is not None:
        if scalars.dtype != out.dtype or scalars.shape != (capacity, 3):
            raise ValueError(
                f"gather_n_step scalars must have shape ({capacity}, 3) and dtype {out.dtype}; "
                f"got {tuple(scalars.shape)} {scalars.dtype}"
            )
        if scalar_scratch is None or scalar_scratch.shape != (indices.numel(), 3):
            scalar_scratch = torch.empty(
                (indices.numel(), 3), dtype=scalars.dtype, device=scalars.device
            )
    o = rb._obs_dim
    c = rb._critic_dim
    cols = n_step_columns(n_step=n, obs_dim=o, critic_dim=c, all_horizons=all_horizons)
    rew = out[:, cols["nstep_rewards"]]
    act = out[:, cols["nstep_active"]]
    done_last = out[:, cols["nstep_dones"].start]
    trunc_last = out[:, cols["nstep_truncated"].start]
    nobs_last = out[:, cols["nstep_next_obs"]]
    ncrit_last = out[:, cols["nstep_next_critic"]]
    mid = out[:, cols["nstep_mid_obs"]]
    if all_horizons:
        all_dones = out[:, cols["nstep_step_dones"]]
        all_trunc = out[:, cols["nstep_step_truncated"]]
        all_nobs = out[:, cols["nstep_all_next_obs"]]
        all_ncrit = out[:, cols["nstep_all_next_critic"]]
    vp = int(visible_ptr)
    if vp > 0:
        # Committed rows newer than each start row (absolute a+k*N exists iff k*N <= dist).
        dist = torch.remainder(vp - 1 - indices, capacity)
    else:
        dist = torch.full_like(indices, -1)
    rew[:, 0].copy_(first[:, rb._rew_col])
    act[:, 0].fill_(1.0)
    done_last.copy_(first[:, rb._done_col])
    trunc_last.copy_(first[:, rb._trunc_col])
    nobs_last.copy_(first[:, rb._nobs_sl])
    if c > 0:
        ncrit_last.copy_(first[:, rb._ncritic_sl])
    if all_horizons:
        all_dones[:, 0].copy_(done_last)
        all_trunc[:, 0].copy_(trunc_last)
    alive = torch.ones_like(indices, dtype=torch.bool)
    prev_done = first[:, rb._done_col] > 0.5
    zero_out = out.new_zeros(())
    zero_store = scratch.new_zeros(())
    same_dtype = storage.dtype == out.dtype
    for k in range(1, n):
        alive = alive & ~prev_done & (dist >= k * N)
        next_idx = torch.remainder(indices + k * N, capacity)
        torch.index_select(storage, 0, next_idx, out=scratch)
        if scalars is not None:
            assert scalar_scratch is not None
            torch.index_select(scalars, 0, next_idx, out=scalar_scratch)
            step_rew = scalar_scratch[:, 0]
            step_done = scalar_scratch[:, 1]
            step_trunc = scalar_scratch[:, 2]
        else:
            step_rew = scratch[:, rb._rew_col]
            step_done = scratch[:, rb._done_col]
            step_trunc = scratch[:, rb._trunc_col]
        a1 = alive.unsqueeze(1)
        rew[:, k].copy_(torch.where(alive, step_rew, zero_out))
        act[:, k].copy_(alive.to(out.dtype))
        if same_dtype:
            mid[:, (k - 1) * o : k * o].copy_(torch.where(a1, scratch[:, rb._obs_sl], zero_out))
            nobs_last.copy_(torch.where(a1, scratch[:, rb._nobs_sl], nobs_last))
            if c > 0:
                ncrit_last.copy_(torch.where(a1, scratch[:, rb._ncritic_sl], ncrit_last))
        else:
            mid[:, (k - 1) * o : k * o].copy_(torch.where(a1, scratch[:, rb._obs_sl], zero_store))
            nobs_last.copy_(torch.where(a1, scratch[:, rb._nobs_sl].to(out.dtype), nobs_last))
            if c > 0:
                ncrit_last.copy_(torch.where(a1, scratch[:, rb._ncritic_sl].to(out.dtype), ncrit_last))
        done_last.copy_(torch.where(alive, step_done, done_last))
        trunc_last.copy_(torch.where(alive, step_trunc, trunc_last))
        if all_horizons:
            all_dones[:, k].copy_(done_last)
            all_trunc[:, k].copy_(trunc_last)
            all_nobs[:, (k - 1) * o : k * o].copy_(nobs_last)
            if c > 0:
                all_ncrit[:, (k - 1) * c : k * c].copy_(ncrit_last)
        prev_done = step_done > 0.5


class NStepAgeBiasedReplayPipeline(PausableAgeBiasedReplayPipeline):
    """``PausableAgeBiasedReplayPipeline`` whose batches also carry n-step windows."""

    def __init__(
        self,
        replay_buffer,
        *args: Any,
        num_envs: int,
        n_step: int,
        triton_pack: bool = False,
        all_horizons: bool = False,
        **kwargs: Any,
    ) -> None:
        if type(n_step) is not int or n_step < 2:
            raise ValueError("NStepAgeBiasedReplayPipeline needs an int n_step >= 2")
        num_envs = int(num_envs)
        capacity = int(replay_buffer.capacity)
        if num_envs <= 0 or capacity % num_envs or capacity < n_step * num_envs:
            raise ValueError("n-step replay needs capacity = k * num_envs with k >= n_step")
        self.num_envs, self.n_step = num_envs, int(n_step)
        self.all_horizons = bool(all_horizons)
        self._triton_gather = None
        self._triton_startup_verified = False
        self._triton_fallback_reason: str | None = None
        if triton_pack:
            if self.all_horizons:
                raise ValueError("Triton replay packing does not support all_horizons (td_lambda)")
            if n_step != 3:
                raise ValueError("Triton replay packing requires n_step=3")
            from .n_step_triton import gather_three_step_triton

            self._triton_gather = gather_three_step_triton
        self._nstep_cols = n_step_columns(
            n_step=self.n_step,
            obs_dim=replay_buffer._obs_dim,
            critic_dim=replay_buffer._critic_dim,
            all_horizons=self.all_horizons,
        )
        super().__init__(
            replay_buffer,
            *args,
            _allocate_gather_scratch=(not triton_pack),
            **kwargs,
        )
        if triton_pack and self._device.type != "cuda":
            raise ValueError("Triton replay packing requires a CUDA learner")
        width = self._nstep_cols["_width"].stop
        # Mixed-precision storage reuses PausableAgeBiasedReplayPipeline._gather_scratch
        # (already allocated and budgeted on the same single stream).
        has_reusable_scratch = (
            isinstance(self._gather_scratch, torch.Tensor)
            or (isinstance(self._gather_scratch, list) and len(self._gather_scratch) > 0)
        )
        reuses_scratch = self._gpu_scalars is not None and has_reusable_scratch
        scratch_width = 0 if (triton_pack or reuses_scratch) else self._storage_width
        extra = (2 * width + scratch_width) * self._sample_count * 4
        _validate_device_memory_budget(
            self._device, required_bytes=extra, storage_bytes=0, batch_bytes=extra, headroom=self._MEMORY_HEADROOM
        )
        self._allocate_n_step_buffers()
        print(
            f"[NStepReplay] n_step={self.n_step} num_envs={num_envs} capacity={capacity} "
            f"storage_dtype={str(self._storage_dtype).removeprefix('torch.')} "
            f"extra_width={width} extra_bytes={extra} triton_pack={triton_pack} "
            f"all_horizons={self.all_horizons}",
            flush=True,
        )

    def _allocate_n_step_buffers(self) -> None:
        width = self._nstep_cols["_width"].stop
        self._nstep_slots = [
            torch.zeros((self._sample_count, width), dtype=torch.float32, device=self._device) for _ in range(2)
        ]
        self._nstep_scratch = None
        if self._triton_gather is None:
            raw_scratch = getattr(self, "_gather_scratch", None)
            if getattr(self, "_gpu_scalars", None) is not None and isinstance(raw_scratch, torch.Tensor):
                self._nstep_scratch = raw_scratch
            elif getattr(self, "_gpu_scalars", None) is not None and isinstance(raw_scratch, list) and raw_scratch:
                self._nstep_scratch = raw_scratch[0]
            else:
                dtype = getattr(self, "_storage_dtype", torch.float32)
                self._nstep_scratch = torch.empty(
                    (self._sample_count, self._storage_width), dtype=dtype, device=self._device
                )

    def _gather_rows(self, *, visible_size: int, slot: int, gen: torch.Generator) -> None:
        # Same start rows and RNG use as AgeBiasedReplayPipeline._gather_rows.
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
        gpu_scalars = getattr(self, "_gpu_scalars", None)
        if self._triton_gather is not None:
            try:
                self._triton_gather(
                    self._gpu_storage,
                    indices,
                    self._gpu_packed[slot],
                    self._nstep_slots[slot],
                    pointer=int(self._visible_ptr),
                    envs=self.num_envs,
                    rb=self._replay_buffer,
                    scalars=gpu_scalars,
                )
                if not getattr(self, "_triton_startup_verified", False):
                    self._verify_triton_startup(indices, slot)
            except Exception as exc:
                self._triton_fallback_reason = f"{type(exc).__name__}: {exc}"
                self._triton_gather = None
                print(
                    f"[NStepReplay] Triton 1-pass wide-row gather fallback to PyTorch: "
                    f"{self._triton_fallback_reason}",
                    flush=True,
                )
            else:
                self._triton_shadow_check(indices, slot)
                return
        self._gather_packed_rows(indices, slot)
        raw_scratch = getattr(self, "_gather_scratch", None)
        if isinstance(raw_scratch, list) and len(raw_scratch) > slot:
            scratch = raw_scratch[slot]
        else:
            if self._nstep_scratch is None:
                dtype = getattr(self, "_storage_dtype", torch.float32)
                self._nstep_scratch = torch.empty(
                    (self._sample_count, self._storage_width), dtype=dtype, device=self._device
                )
            scratch = self._nstep_scratch
        raw_scalar_scratch = getattr(self, "_scalar_scratch", None)
        scalar_scratch = (
            raw_scalar_scratch[slot]
            if isinstance(raw_scalar_scratch, list) and len(raw_scalar_scratch) > slot
            else (raw_scalar_scratch if isinstance(raw_scalar_scratch, torch.Tensor) else None)
        )
        gather_n_step(
            self._gpu_storage,
            indices,
            self._gpu_packed[slot],
            self._nstep_slots[slot],
            scratch,
            visible_ptr=int(self._visible_ptr),
            num_envs=self.num_envs,
            n_step=self.n_step,
            layout=self._replay_buffer,
            scalars=gpu_scalars,
            scalar_scratch=scalar_scratch,
            all_horizons=self.all_horizons,
        )

    def _verify_triton_startup(self, indices: torch.Tensor, slot: int) -> None:
        """One-shot startup bitwise parity gate (bounded ~15 MiB temp VRAM); falls back on mismatch."""
        check_n = min(256, int(indices.numel()))
        if check_n == 0:
            self._triton_startup_verified = True
            return
        storage_dtype = getattr(self, "_storage_dtype", torch.float32)
        gpu_scalars = getattr(self, "_gpu_scalars", None)
        sub_idx = indices[:check_n]
        first_ref = torch.empty(
            (check_n, self._storage_width), dtype=torch.float32, device=self._device
        )
        out_ref = torch.zeros(
            (check_n, self._nstep_slots[slot].shape[1]), dtype=torch.float32, device=self._device
        )
        scratch_ref = torch.empty(
            (check_n, self._storage_width), dtype=storage_dtype, device=self._device
        )
        scalar_ref = (
            torch.empty((check_n, 3), dtype=torch.float32, device=self._device)
            if gpu_scalars is not None
            else None
        )
        self._gather_packed_rows_reference(sub_idx, first_ref)
        gather_n_step(
            self._gpu_storage,
            sub_idx,
            first_ref,
            out_ref,
            scratch_ref,
            visible_ptr=int(self._visible_ptr),
            num_envs=self.num_envs,
            n_step=self.n_step,
            layout=self._replay_buffer,
            scalars=gpu_scalars,
            scalar_scratch=scalar_ref,
        )
        eq_first = bool(
            torch.equal(first_ref.view(torch.int32), self._gpu_packed[slot][:check_n].view(torch.int32))
        )
        eq_out = bool(
            torch.equal(out_ref.view(torch.int32), self._nstep_slots[slot][:check_n].view(torch.int32))
        )
        if not (eq_first and eq_out):
            raise RuntimeError(
                f"startup bitwise check mismatch (packed_bitwise={eq_first}, nstep_bitwise={eq_out})"
            )
        self._triton_startup_verified = True
        print(
            f"[NStepReplay] Triton 1-pass wide-row gather startup bitwise check PASSED "
            f"(sw={self._storage_width} ow={self._nstep_slots[slot].shape[1]} "
            f"dtype={str(storage_dtype).removeprefix('torch.')} rows_checked={check_n})",
            flush=True,
        )

    def _triton_shadow_check(self, indices: torch.Tensor, slot: int) -> None:
        """Opt-in (FLASHMIMIC_TRITON_SHADOW=1) bitwise check of the Triton pack against gather_n_step on real batches."""
        import os

        if os.environ.get("FLASHMIMIC_TRITON_SHADOW", "0") != "1":
            return
        k = getattr(self, "_shadow_calls", 0)
        self._shadow_calls = k + 1
        if not (k < 64 or k in (1000, 5000, 9000, 20000)):
            return
        storage_dtype = getattr(self, "_storage_dtype", torch.float32)
        gpu_scalars = getattr(self, "_gpu_scalars", None)
        if getattr(self, "_shadow_bufs", None) is None:
            self._shadow_bufs = (
                torch.empty_like(self._gpu_packed[slot]),
                torch.empty_like(self._nstep_slots[slot]),
                torch.empty((self._sample_count, self._storage_width), dtype=storage_dtype, device=self._device),
                torch.empty((self._sample_count, 3), dtype=torch.float32, device=self._device)
                if gpu_scalars is not None
                else None,
            )
        first, out, scratch, scalar_scratch = self._shadow_bufs
        self._gather_packed_rows(indices, slot, out=first)
        out.zero_()
        gather_n_step(
            self._gpu_storage,
            indices,
            first,
            out,
            scratch,
            visible_ptr=int(self._visible_ptr),
            num_envs=self.num_envs,
            n_step=self.n_step,
            layout=self._replay_buffer,
            scalars=gpu_scalars,
            scalar_scratch=scalar_scratch,
        )
        eq_first = bool(torch.equal(first.view(torch.int32), self._gpu_packed[slot].view(torch.int32)))
        eq_out = bool(torch.equal(out.view(torch.int32), self._nstep_slots[slot].view(torch.int32)))
        diff = float((out - self._nstep_slots[slot]).abs().nan_to_num(0.0).max())
        print(f"[TritonShadow] call={k} ptr={int(self._visible_ptr)} rows={indices.numel()} "
              f"packed_bitwise={eq_first} nstep_bitwise={eq_out} nstep_maxabs={diff:.3e}", flush=True)
        if not (eq_first and (eq_out or diff <= 1e-6)):
            raise RuntimeError("Triton replay pack differs from gather_n_step (FLASHMIMIC_TRITON_SHADOW)")

    def _large_batch_view(self, slot: int) -> dict[str, torch.Tensor]:
        batch = super()._large_batch_view(slot)
        extra = self._nstep_slots[slot]
        keys = N_STEP_KEYS + (TD_LAMBDA_KEYS if getattr(self, "all_horizons", False) else ())
        for name in keys:
            if name in ("nstep_next_critic", "nstep_all_next_critic") and self._replay_buffer._critic_dim <= 0:
                continue
            sl = self._nstep_cols[name]
            batch[name] = extra[:, sl.start] if name in ("nstep_dones", "nstep_truncated") else extra[:, sl]
        col = getattr(self._replay_buffer, "_rsw_col", None)
        if col is not None:  # Optional per-row coverage cell metadata
            batch["row_extra"] = self._gpu_packed[slot][:, col]
        return batch

    def warmup(self) -> dict[str, torch.Tensor]:
        slot = self._cold
        result = super().warmup()
        self._nstep_slots[slot].zero_()
        return result

    def retained_state(self) -> dict[str, Any]:
        state = super().retained_state()
        state["n_step"] = self.n_step
        state["all_horizons"] = getattr(self, "all_horizons", False)
        state["nstep_data_ptrs"] = [t.data_ptr() for t in self._nstep_slots]
        return state

    def close(self) -> None:
        super().close()
        if hasattr(self, "_nstep_slots"):
            self._nstep_slots.clear()
        self._nstep_scratch = None


@torch.no_grad()
def n_step_critic_inputs(
    batch: dict[str, torch.Tensor], *, gamma: Any, n_step: int, device: torch.device,
    discount_powers: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """One-step-shaped critic batch plus (bootstrap_discount, mid_obs, mid_weight).

    rewards = sum_k active_k gamma^k r_{t+k}; bootstrap_discount = gamma^L;
    mid_weight[:, k-1] = active_k gamma^k (k = 1..n-1) weights the entropy of s_{t+k}.
    """
    n = int(n_step)
    missing = [k for k in N_STEP_KEYS if k != "nstep_next_critic" and k not in batch]
    if missing:
        raise KeyError(f"n_step={n} critic update needs n-step replay fields {missing}")
    r = batch["nstep_rewards"].to(device)
    active = batch["nstep_active"].to(device)
    if r.shape[1] != n or active.shape[1] != n:
        raise ValueError(f"n-step replay fields have {r.shape[1]} steps, learner n_step={n}")
    lengths = active.sum(dim=1)
    if discount_powers is None:
        g = torch.as_tensor(gamma, device=device, dtype=torch.float32)
        powers = torch.pow(g, torch.arange(n, device=device, dtype=torch.float32))
        discount = torch.pow(g, lengths)
    else:
        powers = discount_powers[:-1]
        discount = discount_powers.index_select(0, lengths.long())
    weights = active * powers
    out = dict(batch)
    out["rewards"] = (r * weights).sum(dim=1)
    out["next_obs"] = batch["nstep_next_obs"]
    out["dones"] = batch["nstep_dones"]
    out["truncated"] = batch["nstep_truncated"]
    if "nstep_next_critic" in batch:
        out["next_critic"] = batch["nstep_next_critic"]
    return out, (discount, batch["nstep_mid_obs"].to(device), weights[:, 1:])


@torch.no_grad()
def td_lambda_critic_inputs(
    batch: dict[str, torch.Tensor],
    *,
    gamma: Any,
    n_step: int,
    device: torch.device,
    discount_powers: torch.Tensor | None = None,
) -> tuple[
    dict[str, torch.Tensor],
    tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ],
]:
    """Extract per-horizon fields for truncated soft distributional TD(lambda)."""
    n = int(n_step)
    required = [k for k in (*N_STEP_KEYS, *TD_LAMBDA_KEYS) if "critic" not in k]
    missing = [k for k in required if k not in batch]
    if missing:
        raise KeyError(f"td_lambda n_step={n} critic update needs replay fields {missing}")
    r = batch["nstep_rewards"].to(device)
    active = batch["nstep_active"].to(device)
    step_dones = batch["nstep_step_dones"].to(device)
    step_truncated = batch["nstep_step_truncated"].to(device)
    if r.shape[1] != n or active.shape[1] != n or step_dones.shape[1] != n or step_truncated.shape[1] != n:
        raise ValueError(f"td_lambda replay fields have {r.shape[1]} steps, learner n_step={n}")
    if discount_powers is None:
        g = torch.as_tensor(gamma, device=device, dtype=torch.float32)
        powers = torch.pow(g, torch.arange(n + 1, device=device, dtype=torch.float32))
    else:
        powers = discount_powers
    B = r.shape[0]
    obs_dim = batch["next_obs"].shape[1]
    obs0 = batch["next_obs"].to(device).unsqueeze(1)
    obs_rest = batch["nstep_all_next_obs"].to(device).view(B, n - 1, obs_dim)
    all_next_obs = torch.cat([obs0, obs_rest], dim=1)
    if "nstep_all_next_critic" in batch:
        crit_dim = batch["next_critic"].shape[1]
        crit0 = batch["next_critic"].to(device).unsqueeze(1)
        crit_rest = batch["nstep_all_next_critic"].to(device).view(B, n - 1, crit_dim)
        all_next_critic = torch.cat([crit0, crit_rest], dim=1)
    else:
        all_next_critic = all_next_obs
    weights = active * powers[:n]
    out = dict(batch)
    out["rewards"] = (r * weights).sum(dim=1)
    out["next_obs"] = batch["nstep_next_obs"]
    out["dones"] = batch["nstep_dones"]
    out["truncated"] = batch["nstep_truncated"]
    if "nstep_next_critic" in batch:
        out["next_critic"] = batch["nstep_next_critic"]
    return out, (
        r,
        active,
        step_dones,
        step_truncated,
        all_next_obs,
        all_next_critic,
        batch["nstep_mid_obs"].to(device),
        powers,
    )


__all__ = [
    "N_STEP_KEYS",
    "TD_LAMBDA_KEYS",
    "NStepAgeBiasedReplayPipeline",
    "gather_n_step",
    "n_step_columns",
    "n_step_critic_inputs",
    "resolve_td_lambda_weights",
    "td_lambda_critic_inputs",
]
