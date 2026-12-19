"""CUDA Graph capture for fixed-shape ``FlashMimicG1Env.step()`` phases.

Follows the ``ObsGraph`` (``src/flashmimic/tasks/obs_graph.py``) and
``MjwarpPushGraph`` (``src/flashmimic/tasks/push_graph.py``) capture contracts:

- Enabled by default during training (``FLASHMIMIC_STEP_GRAPH=1``); disabled in eval
  mode or when ``--no-step-graph`` / ``FLASHMIMIC_STEP_GRAPH=0`` is set.
- Captures Torch phases on a dedicated ``capture_stream`` using direct
  ``CUDAGraph.capture_begin(capture_error_mode="thread_local")`` / ``capture_end()``
  without ``torch.cuda.graph``'s allocator trim.
- Keys every cached graph by all upstream/downstream tensor ``data_ptr()`` addresses
  so stale pointers can never be read; unexpected pointer churn safely recaptures or
  falls back to Eager.
- Supports bit-exact shadow verification (``FLASHMIMIC_STEP_GRAPH_SHADOW=1``) comparing
  every captured phase against an Eager reference from an identical pre-phase snapshot.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
import time
from types import MappingProxyType
from typing import Any, Callable

import torch

DEFAULT_STEP_GRAPH_WARMUP = 12
DEFAULT_MAX_RECAPTURES = 4


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    lowered = raw.strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean env var {name}={raw!r}; expected 0 or 1")


def _float32_half_ulp_upper_bound(value: float) -> float:
    if value <= 0.0:
        return math.ldexp(1.0, -150)
    exponent = math.frexp(value)[1]
    return math.ldexp(1.0, max(exponent - 25, -150))


def _tensor_ptr(value: Any) -> int:
    return int(value.data_ptr()) if isinstance(value, torch.Tensor) else 0


def _collect_tensor_snapshots(tensors: list[tuple[str, torch.Tensor]]) -> list[tuple[str, torch.Tensor, torch.Tensor]]:
    seen: set[int] = set()
    out: list[tuple[str, torch.Tensor, torch.Tensor]] = []
    for label, tensor in tensors:
        ident = id(tensor)
        if ident in seen:
            continue
        seen.add(ident)
        out.append((label, tensor, tensor.clone()))
    return out


def _restore_tensor_snapshots(snaps: list[tuple[str, torch.Tensor, torch.Tensor]]) -> None:
    for _, tensor, saved in snaps:
        tensor.copy_(saved)


def _max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.dtype == torch.bool or b.dtype == torch.bool:
        return 0.0 if torch.equal(a, b) else 1.0
    if not a.is_floating_point():
        if torch.equal(a, b):
            return 0.0
        return float((a.to(torch.int64) - b.to(torch.int64)).abs().max().item())
    if not bool(torch.isfinite(a).all() & torch.isfinite(b).all()):
        return float("inf")
    if torch.equal(a, b):
        return 0.0
    return float((a - b).abs().max().item())


def _host_equal(a: Any, b: Any) -> bool:
    if a is b:
        return True
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return (
            a.shape == b.shape
            and a.dtype == b.dtype
            and a.device == b.device
            and torch.equal(a, b)
        )
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(_host_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_host_equal(x, y) for x, y in zip(a, b))
    return bool(a == b)


@dataclass(frozen=True)
class StepGraphConfig:
    """Resolved opt-in switches for ``SonicTensorFlashSACEnv`` step graphs."""

    master: bool = False
    term: bool = False
    reward: bool = False
    action: bool = False
    command: bool = False
    read: bool = False
    skip_unused_tokenizer: bool = False
    shadow: bool = False
    warmup: int = DEFAULT_STEP_GRAPH_WARMUP
    max_recaptures: int = DEFAULT_MAX_RECAPTURES

    @property
    def any_enabled(self) -> bool:
        return self.term or self.reward or self.action or self.command or self.read

    @classmethod
    def from_env(cls) -> "StepGraphConfig":
        master = _env_flag("FLASHMIMIC_STEP_GRAPH", True)
        warmup_raw = os.environ.get("FLASHMIMIC_STEP_GRAPH_WARMUP")
        warmup = DEFAULT_STEP_GRAPH_WARMUP if not warmup_raw else int(warmup_raw)
        if warmup < 1:
            raise ValueError(f"FLASHMIMIC_STEP_GRAPH_WARMUP must be >= 1, got {warmup}")
        return cls(
            master=master,
            term=_env_flag("FLASHMIMIC_TERM_GRAPH", master),
            reward=_env_flag("FLASHMIMIC_REWARD_GRAPH", master),
            action=_env_flag("FLASHMIMIC_ACTION_GRAPH", master),
            command=_env_flag("FLASHMIMIC_CMD_GRAPH", master),
            read=_env_flag("FLASHMIMIC_READ_GRAPH", master),
            skip_unused_tokenizer=_env_flag("FLASHMIMIC_SKIP_UNUSED_TOKENIZER", master),
            shadow=_env_flag("FLASHMIMIC_STEP_GRAPH_SHADOW", False),
            warmup=warmup,
        )


def step_graph_ineligibility_reason(env: Any) -> str | None:
    """Return a short reason if ``env`` must stay on the Eager step path."""
    device = getattr(env, "device", None)
    if device is None or torch.device(device).type != "cuda":
        return "non_cuda_device"
    if int(getattr(env, "num_envs", 0)) <= 1:
        return "single_env"
    if not bool(getattr(env, "_defer_finite_validation", getattr(env, "defer_finite_validation", False))):
        return "defer_finite_validation_disabled"
    return None


def _in_nested_capture_or_reset(env: Any) -> bool:
    if getattr(env, "_autoreset_reset_active", False):
        return True
    if getattr(env, "_active_graph_capture", None) is not None:
        return True
    device = getattr(env, "device", None)
    if device is not None and torch.device(device).type == "cuda":
        try:
            if torch.cuda.is_current_stream_capturing():
                return True
        except Exception:
            pass
    return False


@dataclass
class StageStats:
    """Runtime accounting for one CUDA-graphed step stage."""

    enabled: bool = False
    disabled_reason: str | None = None
    captures: int = 0
    recaptures: int = 0
    replays: int = 0
    shadow_checked: int = 0
    shadow_max_abs_diff: float = 0.0
    fallback_calls: int = 0
    active_phases: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "disabled_reason": self.disabled_reason,
            "captures": self.captures,
            "recaptures": self.recaptures,
            "replays": self.replays,
            "shadow_checked": self.shadow_checked,
            "shadow_max_abs_diff": self.shadow_max_abs_diff,
            "fallback_calls": self.fallback_calls,
            "active_phases": self.active_phases,
        }


@dataclass
class _CapturedEntry:
    graph: torch.cuda.CUDAGraph
    key: tuple[Any, ...]
    meta: dict[str, Any] = field(default_factory=dict)


class _TorchStageGraph:
    """Base capture-and-replay manager for a pure-Torch CUDA step phase.

    Subclasses implement:
      - ``_stage_ineligibility_reason()``: static structural check
      - ``_key(*args, **kwargs)``: pointer + phase key (must include every read/write ptr)
      - ``_save_host_state()`` / ``_restore_host_state(saved)``: host fields mutated by eager
      - ``_capture_meta(result)``: post-capture host deltas/handles stored in ``_CapturedEntry``
      - ``_apply_host_after_replay(entry)``: host bookkeeping replayed after ``graph.replay()``
      - ``_snapshot_mutable_tensors()``: all device tensors mutated by this phase (for shadow)
      - ``_extra_generators()``: any non-default CUDA generators consumed by this phase
    """

    name: str = "stage"
    phase_limit: int = 2
    shadow_tol: float = 0.0

    def __init__(
        self,
        env: Any,
        capture_stream: torch.cuda.Stream,
        *,
        shadow: bool = False,
        warmup: int = DEFAULT_STEP_GRAPH_WARMUP,
        max_recaptures: int = DEFAULT_MAX_RECAPTURES,
    ) -> None:
        self.env = env
        self.device = torch.device(env.device)
        self.capture_stream = capture_stream
        self.shadow = bool(shadow)
        self.warmup = int(warmup)
        self.max_recaptures = int(max_recaptures)
        self.graphs: dict[tuple[Any, ...], _CapturedEntry] = {}
        self.stats = StageStats(enabled=True)
        reason = self._stage_ineligibility_reason()
        if reason is not None:
            self.stats.enabled = False
            self.stats.disabled_reason = reason

    def _stage_ineligibility_reason(self) -> str | None:
        return None

    def _key(self, *args: Any, **kwargs: Any) -> tuple[Any, ...]:
        raise NotImplementedError

    def _save_host_state(self) -> Any:
        return None

    def _restore_host_state(self, saved: Any) -> None:
        del saved

    def _capture_meta(self, result: Any) -> dict[str, Any]:
        del result
        return {}

    def _apply_host_after_replay(self, entry: _CapturedEntry) -> Any:
        del entry
        return None

    def _snapshot_mutable_tensors(self) -> list[tuple[str, torch.Tensor]]:
        return []

    def _extra_generators(self) -> tuple[torch.Generator, ...]:
        return ()

    def _can_run_graphed(self) -> bool:
        if not self.stats.enabled:
            return False
        if _in_nested_capture_or_reset(self.env):
            return False
        return True

    def _capture(self, key: tuple[Any, ...], eager: Callable[[], Any]) -> _CapturedEntry:
        host_before = self._save_host_state()
        graph = torch.cuda.CUDAGraph()
        current = torch.cuda.current_stream(self.device)
        self.capture_stream.wait_stream(current)
        try:
            with torch.cuda.stream(self.capture_stream):
                graph.capture_begin(capture_error_mode="thread_local")
                try:
                    result = eager()
                finally:
                    graph.capture_end()
            current.wait_stream(self.capture_stream)
            meta = self._capture_meta(result)
            return _CapturedEntry(graph=graph, key=key, meta=meta)
        finally:
            # Capture records kernels without executing the logical step.
            self._restore_host_state(host_before)

    def _replay(self, entry: _CapturedEntry) -> Any:
        entry.graph.replay()
        return self._apply_host_after_replay(entry)

    def _shadow(self, entry: _CapturedEntry, eager: Callable[[], Any]) -> Any:
        pre_tensors = _collect_tensor_snapshots(self._snapshot_mutable_tensors())
        pre_host = self._save_host_state()
        pre_default_rng = torch.cuda.get_rng_state(self.device)
        gens = self._extra_generators()
        pre_gen_states = tuple(g.get_state() for g in gens)

        expected_result = eager()
        expected_out = expected_result.clone() if isinstance(expected_result, torch.Tensor) else None
        ref_tensors = _collect_tensor_snapshots(self._snapshot_mutable_tensors())
        ref_host = self._save_host_state()
        ref_default_rng = torch.cuda.get_rng_state(self.device)
        ref_gen_states = tuple(g.get_state() for g in gens)

        # Restore pre-step state completely, then run the captured CUDA graph.
        _restore_tensor_snapshots(pre_tensors)
        self._restore_host_state(pre_host)
        torch.cuda.set_rng_state(pre_default_rng, self.device)
        for g, st in zip(gens, pre_gen_states, strict=True):
            g.set_state(st)

        actual_result = self._replay(entry)
        max_diff = 0.0

        if expected_out is not None:
            if not isinstance(actual_result, torch.Tensor):
                raise AssertionError(f"[{self.name}] return type mismatch: expected Tensor")
            diff = _max_abs_diff(actual_result, expected_out)
            max_diff = max(max_diff, diff)
            if diff > self.shadow_tol:
                raise AssertionError(
                    f"[{self.name}] shadow mismatch on return tensor at check {self.stats.shadow_checked}: "
                    f"max_abs_diff={diff} > tol={self.shadow_tol}"
                )

        for label, live, expected in ref_tensors:
            diff = _max_abs_diff(live, expected)
            max_diff = max(max_diff, diff)
            if diff > self.shadow_tol:
                raise AssertionError(
                    f"[{self.name}] shadow mismatch on '{label}' at check {self.stats.shadow_checked}: "
                    f"max_abs_diff={diff} > tol={self.shadow_tol}"
                )

        obs_host = self._save_host_state()
        if not _host_equal(obs_host, ref_host):
            raise AssertionError(
                f"[{self.name}] shadow host-state mismatch at check {self.stats.shadow_checked}: "
                f"observed={obs_host!r} != expected={ref_host!r}"
            )

        obs_default_rng = torch.cuda.get_rng_state(self.device)
        if not torch.equal(obs_default_rng, ref_default_rng):
            raise AssertionError(
                f"[{self.name}] shadow default CUDA RNG mismatch at check {self.stats.shadow_checked}"
            )
        for idx, (g, ref_st) in enumerate(zip(gens, ref_gen_states, strict=True)):
            if not torch.equal(g.get_state(), ref_st):
                raise AssertionError(
                    f"[{self.name}] shadow extra generator[{idx}] RNG mismatch at check "
                    f"{self.stats.shadow_checked}"
                )

        self.stats.shadow_checked += 1
        self.stats.shadow_max_abs_diff = max(self.stats.shadow_max_abs_diff, max_diff)
        return actual_result

    def run(self, eager: Callable[[], Any], *key_args: Any, **key_kwargs: Any) -> Any:
        if not self._can_run_graphed():
            self.stats.fallback_calls += 1
            return eager()
        if self.warmup > 0:
            self.warmup -= 1
            self.stats.fallback_calls += 1
            return eager()
        key = self._key(*key_args, **key_kwargs)
        entry = self.graphs.get(key)
        first_replay = entry is None
        if entry is None:
            if len(self.graphs) >= self.phase_limit:
                # Upstream pointer changed beyond expected static phases: invalidate
                # stale graphs rather than reading a dangling pointer.
                self.graphs.clear()
                self.stats.recaptures += 1
                if self.stats.recaptures > self.max_recaptures:
                    self.stats.enabled = False
                    self.stats.disabled_reason = f"pointer_churn_exceeded_{self.max_recaptures}"
                    self.stats.active_phases = 0
                    self.stats.fallback_calls += 1
                    print(
                        f"[StepGraph:{self.name}] disabled after {self.stats.recaptures} recaptures "
                        f"(upstream pointer churn); falling back to Eager",
                        flush=True,
                    )
                    return eager()
                print(
                    f"[StepGraph:{self.name}] upstream pointer change detected; recapturing "
                    f"(recapture #{self.stats.recaptures})",
                    flush=True,
                )
            entry = self._capture(key, eager)
            self.graphs[key] = entry
            self.stats.captures += 1
            self.stats.active_phases = len(self.graphs)
            print(
                f"[StepGraph:{self.name}] captured phase {len(self.graphs)}/{self.phase_limit} "
                f"at replay {self.stats.replays}",
                flush=True,
            )
        if self.shadow or first_replay:
            result = self._shadow(entry, eager)
        else:
            result = self._replay(entry)
        self.stats.replays += 1
        return result


def _motion_command_or_none(env: Any) -> Any:
    cm = getattr(env, "command_manager", None)
    if cm is None:
        return None
    active = getattr(cm, "active_terms", ())
    if "motion" not in active:
        return None
    return cm.get_term("motion")


def _motion_data_ptrs(cmd: Any) -> tuple[int, ...]:
    md = getattr(cmd, "_motion_data", None)
    if md is None:
        return ()
    return (
        _tensor_ptr(md.joint_pos),
        _tensor_ptr(md.joint_vel),
        _tensor_ptr(md.body_pos_w),
        _tensor_ptr(md.body_quat_w),
        _tensor_ptr(md.body_lin_vel_w),
        _tensor_ptr(md.body_ang_vel_w),
    )


def _read_plan_body_ptrs(env: Any) -> tuple[int, ...]:
    rp = getattr(getattr(env, "scene", None), "read_plan", None)
    pkt = getattr(rp, "_packet", None) if rp is not None else None
    if not pkt:
        return ()
    return tuple(
        _tensor_ptr(pkt.get(k))
        for k in ("qpos", "qvel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
    )


class ReadBoundaryGraph:
    """Tier 2: Capture MJWarp kinematics/sensor refresh into fixed-address read_plan packets.

    In UniLab 1.5.10 + MJWarp, ``SceneTensorReadPlan.refresh()`` calls
    ``backend._publish_tensor_state_derived_views()`` which runs both
    ``_refresh_dynamic_sensors_from_committed_state()`` AND (when ``_tracked_body_state_dirty``)
    ``_refresh_tracked_body_state_device_only()`` — two redundant passes of
    ``kinematics + com_pos + com_vel + sensor_pos + sensor_vel`` (~100 Warp kernels) — and
    then allocates 4 fresh tensors via ``tensor_block[:, columns]``.

    This helper captures one single Warp CUDA Graph of those 5 MJWarp calls (matching
    ``MjwarpPushGraph._refresh_kinematics``), and publishes stationary views (direct
    ``sensordata`` slices when tracked body columns are identity, or fixed-address
    ``index_select`` buffers otherwise) into ``read_plan._packet``.

    When ``OfficialVelocityPush`` runs exclusively through ``MjwarpPushGraph`` (which
    already refreshes ``kinematics..sensor_vel`` inside its conditional CUDA graph), the
    post-push read refresh simply re-publishes those stationary views with zero extra
    eager kinematics kernels.
    """

    name = "read_boundary"
    # MJWarp com_pos/com_vel uses GPU wp.atomic_add across 30 robot bodies, giving
    # ~1e-6..5e-6 FP32 rounding jitter on body_lin_vel_w even between two identical
    # eager rp.refresh() calls on unchanged qpos/qvel. Non-linvel fields stay 0.0.
    shadow_tol = 1.0e-5

    def __init__(
        self,
        env: Any,
        capture_stream: torch.cuda.Stream,
        *,
        shadow: bool = False,
        warmup: int = DEFAULT_STEP_GRAPH_WARMUP,
    ) -> None:
        self.env = env
        self.device = torch.device(env.device)
        self.capture_stream = capture_stream
        self.shadow = bool(shadow)
        self.warmup = int(warmup)
        self.stats = StageStats(enabled=True)
        self._warp_graph: Any = None
        self._gather_graph: torch.cuda.CUDAGraph | None = None
        self._fixed_packet: dict[str, torch.Tensor] | None = None
        self._fixed_proxy: Any = None
        self._use_body_packet_buffers: bool = False
        self._body_packet_keys: tuple[str, ...] = ()
        self._identity_columns: bool = False
        self._tracked_slots: tuple[tuple[str, int, int, int], ...] = ()
        self._columns_tensor: torch.Tensor | None = None
        self._num_tracked: int = 0
        self._sensordata_ptr: int = 0
        self._qpos_ptr: int = 0
        self._qvel_ptr: int = 0
        self._post_push_eligible: bool = False
        self.shadow_max_rel_diff: float = 0.0
        self.eager_atomic_floor_abs: float | None = None
        self.non_linvel_max_abs_diff: float = 0.0

        reason = self._check_eligibility()
        if reason is not None:
            self.stats.enabled = False
            self.stats.disabled_reason = reason

    def _check_eligibility(self) -> str | None:
        scene = getattr(self.env, "scene", None)
        rp = getattr(scene, "read_plan", None) if scene is not None else None
        backend = getattr(self.env, "backend", None)
        if rp is None or backend is None:
            return "missing_read_plan_or_backend"
        if getattr(backend, "backend_type", None) != "mjwarp":
            return "non_mjwarp_backend"
        if getattr(rp, "_host_plan_value", None) is not None:
            return "host_plan_active"
        if getattr(rp, "_body_pair_contact_names", None):
            return "body_pair_contacts_active"
        if getattr(rp, "_packet_sensor_owners", None):
            return "named_sensors_in_packet"
        if any(getattr(rp, "_site_names", {}).values()):
            return "sites_active"
        if not getattr(rp, "_packet_body_blocks", False):
            return "no_packet_body_blocks"
        if not hasattr(backend, "_mujoco_warp") or not hasattr(backend, "_tracked_sensor_slots"):
            return "missing_mjwarp_internals"
        packet_names = tuple(getattr(rp, "_packet_names", ()))
        if set(packet_names) != {"body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"}:
            return f"unexpected_packet_names:{packet_names}"
        return None

    def _init_stationary_packet(self) -> None:
        backend = self.env.backend
        rp = self.env.scene.read_plan
        qpos = backend._stable_tensor_field_view("qpos")
        qvel = backend._stable_tensor_field_view("qvel")
        sens = backend._stable_tensor_field_view("sensordata")
        self._qpos_ptr = _tensor_ptr(qpos)
        self._qvel_ptr = _tensor_ptr(qvel)
        self._sensordata_ptr = _tensor_ptr(sens)

        body_packet_names = tuple(rp._packet_names)
        body_names = tuple(
            name.partition("/")[2] if "/" in name else name
            for name in rp._packet_body_axes[body_packet_names[0]]
        )
        if hasattr(backend, "_ordered_tracked_body_columns"):
            _, columns = backend._ordered_tracked_body_columns(body_names)
        else:
            tracked = tuple(backend._tracked_body_names or ())
            if tuple(body_names) == tracked:
                columns = slice(None)
            else:
                name_to_idx = {n: i for i, n in enumerate(tracked)}
                columns = torch.tensor(
                    [name_to_idx[n] for n in body_names], dtype=torch.long, device=self.device
                )
        num_tracked = len(backend._tracked_body_names or ())
        self._num_tracked = num_tracked
        if isinstance(columns, slice):
            self._identity_columns = columns == slice(None)
            self._columns_tensor = None
        else:
            col_list = columns.detach().cpu().tolist()
            self._identity_columns = col_list == list(range(num_tracked))
            self._columns_tensor = columns

        slots_meta = (
            ("body_pos_w", "track_pos_w", 3),
            ("body_quat_w", "track_quat_w", 4),
            ("body_lin_vel_w", "track_linvel_w", 3),
            ("body_ang_vel_w", "track_angvel_w", 3),
        )
        body_buffers = getattr(rp, "_body_packet_buffers", None)
        use_buffers = isinstance(body_buffers, dict)
        self._use_body_packet_buffers = use_buffers
        resolved_slots = []
        packet: dict[str, torch.Tensor] = {"qpos": qpos, "qvel": qvel}
        for pkt_key, prefix, dim in slots_meta:
            first, width = backend._tracked_sensor_slots[prefix]
            resolved_slots.append((pkt_key, int(first), int(width), int(dim)))
            out_width = len(body_names) * dim
            if use_buffers:
                # UniLab 1.7.0+ records read_plan._body_packet_buffers addresses in
                # scene.tensor_read_addresses during AutoresetGraph capture. Reuse those
                # exact carrier tensors so ReadBoundaryGraph never drifts storage addresses.
                carrier = body_buffers.get(pkt_key)
                if (
                    not isinstance(carrier, torch.Tensor)
                    or tuple(carrier.shape) != (backend._num_envs, out_width)
                    or carrier.dtype != torch.float32
                    or carrier.device != self.device
                ):
                    carrier = torch.empty(
                        (backend._num_envs, out_width), dtype=torch.float32, device=self.device
                    )
                    body_buffers[pkt_key] = carrier
                packet[pkt_key] = carrier
            elif self._identity_columns:
                packet[pkt_key] = sens[:, first : first + width]
            else:
                packet[pkt_key] = torch.empty(
                    (backend._num_envs, out_width), dtype=torch.float32, device=self.device
                )
        self._tracked_slots = tuple(resolved_slots)
        self._body_packet_keys = tuple(pkt_key for pkt_key, _, _, _ in resolved_slots)
        self._fixed_packet = packet
        self._fixed_proxy = MappingProxyType(packet)
        self._post_push_eligible = self._check_post_push_eligible()

    def _check_post_push_eligible(self) -> bool:
        em = getattr(self.env, "event_manager", None)
        if em is None:
            return False
        modes = set(getattr(em, "available_modes", ()))
        if "interval" in modes:
            return False
        step_names = list(em.active_terms.get("step", ()))
        if not step_names:
            return False
        for name in step_names:
            cfg = em.get_term_cfg(name)
            func = getattr(cfg, "func", None)
            if getattr(func, "_push_graph", None) is None:
                return False
        return True

    def _all_push_graphs_captured(self) -> bool:
        em = getattr(self.env, "event_manager", None)
        if em is None:
            return False
        for name in em.active_terms.get("step", ()):
            func = getattr(em.get_term_cfg(name), "func", None)
            pg = getattr(func, "_push_graph", None)
            if pg is None or getattr(pg, "_graph", None) is None:
                return False
        return True

    def _capture_warp_kinematics(self) -> None:
        import warp as wp

        backend = self.env.backend
        mjwarp = backend._mujoco_warp
        model, data = backend._device_model, backend._device_data
        torch_stream = torch.cuda.current_stream(self.device)
        wp_current = wp.stream_from_torch(torch_stream)
        wp_capture = wp.Stream(device=wp_current.device)
        torch.cuda.synchronize(self.device)
        with wp.ScopedStream(wp_capture, sync_enter=False), wp.ScopedCapture(
            stream=wp_capture
        ) as capture:
            mjwarp.kinematics(model, data)
            mjwarp.com_pos(model, data)
            mjwarp.com_vel(model, data)
            mjwarp.sensor_pos(model, data)
            mjwarp.sensor_vel(model, data)
        self._warp_graph = capture.graph
        self.stats.captures += 1
        self.stats.active_phases = 1

    def _capture_gather_if_needed(self) -> None:
        needs_copy = (not self._identity_columns) or self._use_body_packet_buffers
        if not needs_copy or self._gather_graph is not None:
            return
        assert self._fixed_packet is not None
        backend = self.env.backend
        sens = backend._stable_tensor_field_view("sensordata")
        cols = self._columns_tensor
        num_envs = backend._num_envs
        num_tracked = self._num_tracked
        identity = self._identity_columns

        def run_gather() -> None:
            assert self._fixed_packet is not None
            for pkt_key, first, width, dim in self._tracked_slots:
                raw_slice = sens[:, first : first + width]
                if identity:
                    self._fixed_packet[pkt_key].copy_(raw_slice)
                else:
                    assert cols is not None
                    block = raw_slice.reshape(num_envs, num_tracked, dim)
                    gathered = block.index_select(1, cols).reshape(num_envs, -1)
                    self._fixed_packet[pkt_key].copy_(gathered)

        graph = torch.cuda.CUDAGraph()
        current = torch.cuda.current_stream(self.device)
        self.capture_stream.wait_stream(current)
        with torch.cuda.stream(self.capture_stream):
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                run_gather()
            finally:
                graph.capture_end()
        current.wait_stream(self.capture_stream)
        self._gather_graph = graph

    def _pointers_valid(self) -> bool:
        backend = self.env.backend
        if not (
            _tensor_ptr(backend._stable_tensor_field_view("qpos")) == self._qpos_ptr
            and _tensor_ptr(backend._stable_tensor_field_view("qvel")) == self._qvel_ptr
            and _tensor_ptr(backend._stable_tensor_field_view("sensordata")) == self._sensordata_ptr
        ):
            return False
        if self._use_body_packet_buffers:
            rp = getattr(getattr(self.env, "scene", None), "read_plan", None)
            body_buffers = getattr(rp, "_body_packet_buffers", None)
            if not isinstance(body_buffers, dict) or self._fixed_packet is None:
                return False
            for pkt_key in self._body_packet_keys:
                if body_buffers.get(pkt_key) is not self._fixed_packet.get(pkt_key):
                    return False
        return True

    def _publish_stationary_packet(self) -> None:
        rp = self.env.scene.read_plan
        backend = self.env.backend
        if self._gather_graph is not None:
            self._gather_graph.replay()
        rp._packet = self._fixed_proxy
        rp._aggregate_body_views.clear()
        rp._refreshed = True
        rp._contact_reads_ready = True
        if not backend._host_cache_stale:
            backend._tracked_body_host_dirty = True
        backend._tracked_body_state_dirty = False
        backend._authored_sensor_state_dirty = False

    def is_packet_stationary(self) -> bool:
        if not self.stats.enabled or self._fixed_proxy is None:
            return False
        rp = getattr(getattr(self.env, "scene", None), "read_plan", None)
        return rp is not None and getattr(rp, "_packet", None) is self._fixed_proxy

    @property
    def post_push_fast_path_ready(self) -> bool:
        return (
            self.stats.enabled
            and self.warmup == 0
            and self._warp_graph is not None
            and self._post_push_eligible
            and self._all_push_graphs_captured()
            and not _in_nested_capture_or_reset(self.env)
        )

    def refresh_read_boundary(self) -> bool:
        """Execute post-physics read_plan refresh via captured Warp graph.

        Returns True when handled via the graphed stationary path, False when Eager ran.
        """
        if not self.stats.enabled or _in_nested_capture_or_reset(self.env):
            self.stats.fallback_calls += 1
            return False
        backend = self.env.backend
        if getattr(backend, "_contact_record_frozen", False) or getattr(
            backend, "_mocap_tensor_pending", False
        ):
            self.stats.fallback_calls += 1
            return False
        if self.warmup > 0:
            self.warmup -= 1
            self.stats.fallback_calls += 1
            return False

        import warp as wp

        if self._warp_graph is None:
            self._init_stationary_packet()
            self._capture_warp_kinematics()
            self._capture_gather_if_needed()
            print(
                f"[StepGraph:read_boundary] captured Warp kinematics graph "
                f"(identity_columns={self._identity_columns}, post_push_fast={self._post_push_eligible})",
                flush=True,
            )
            first_replay = True
        else:
            first_replay = False
            if not self._pointers_valid():
                self.stats.recaptures += 1
                if self.stats.recaptures > DEFAULT_MAX_RECAPTURES:
                    self.stats.enabled = False
                    self.stats.disabled_reason = "mjwarp_storage_pointer_changed"
                    self.stats.fallback_calls += 1
                    return False
                self._warp_graph = None
                self._gather_graph = None
                self._init_stationary_packet()
                self._capture_warp_kinematics()
                self._capture_gather_if_needed()
                first_replay = True

        if self.shadow or first_replay:
            self._shadow_refresh(run_kinematics=True)
        else:
            stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))
            wp.capture_launch(self._warp_graph, stream=stream)
            self._publish_stationary_packet()
        self.stats.replays += 1
        return True

    def refresh_after_push_graph(self) -> bool:
        """Re-publish stationary packet after PushGraph without redundant kinematics pass."""
        if not self.post_push_fast_path_ready or not self._pointers_valid():
            self.stats.fallback_calls += 1
            return False
        if self.shadow:
            self._shadow_refresh(run_kinematics=False)
        else:
            self._publish_stationary_packet()
        self.stats.replays += 1
        return True

    def _shadow_refresh(self, *, run_kinematics: bool) -> None:
        import warp as wp

        backend = self.env.backend
        rp = self.env.scene.read_plan
        sens = backend._stable_tensor_field_view("sensordata")
        pre_sens = sens.clone()
        pre_track_dirty = backend._tracked_body_state_dirty
        pre_auth_dirty = backend._authored_sensor_state_dirty

        # Eager reference via UniLab's read_plan.refresh()
        rp.refresh()
        ref_packet = {k: v.clone() for k, v in rp._packet.items()}

        # Measure eager-vs-eager MJWarp wp.atomic_add noise floor on unchanged state.
        if run_kinematics:
            sens.copy_(pre_sens)
            backend._tracked_body_state_dirty = pre_track_dirty
            backend._authored_sensor_state_dirty = pre_auth_dirty
            rp.invalidate()
            rp.refresh()
            eager_floor = _max_abs_diff(
                rp._packet["body_lin_vel_w"], ref_packet["body_lin_vel_w"]
            )
            self.eager_atomic_floor_abs = (
                eager_floor
                if self.eager_atomic_floor_abs is None
                else max(self.eager_atomic_floor_abs, eager_floor)
            )

        # Restore sensordata & flags, then run our graphed path
        sens.copy_(pre_sens)
        backend._tracked_body_state_dirty = pre_track_dirty
        backend._authored_sensor_state_dirty = pre_auth_dirty
        rp.invalidate()

        if run_kinematics:
            stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))
            wp.capture_launch(self._warp_graph, stream=stream)
        self._publish_stationary_packet()

        max_diff = 0.0
        max_rel = 0.0
        for key, ref_val in ref_packet.items():
            actual_val = rp._packet[key]
            diff = _max_abs_diff(actual_val, ref_val)
            max_diff = max(max_diff, diff)
            if key == "body_lin_vel_w":
                if not math.isfinite(diff):
                    raise AssertionError(
                        f"[read_boundary] non-finite shadow tensor on '{key}' "
                        f"(run_kinematics={run_kinematics}): max_abs_diff={diff}"
                    )
                if diff > 0.0:
                    denom = ref_val.abs().clamp_min(1.0)
                    rel = float(((actual_val - ref_val).abs() / denom).max().item())
                    max_rel = max(max_rel, rel)
                    if not torch.allclose(actual_val, ref_val, rtol=self.shadow_tol, atol=self.shadow_tol):
                        raise AssertionError(
                            f"[read_boundary] shadow mismatch on '{key}' (run_kinematics={run_kinematics}): "
                            f"max_abs_diff={diff}, max_rel_diff={rel} > tol={self.shadow_tol}"
                        )
            else:
                self.non_linvel_max_abs_diff = max(self.non_linvel_max_abs_diff, diff)
                if diff > 0.0:
                    raise AssertionError(
                        f"[read_boundary] shadow mismatch on '{key}' (run_kinematics={run_kinematics}): "
                        f"max_abs_diff={diff} > tol=0.0"
                    )
        self.stats.shadow_checked += 1
        self.stats.shadow_max_abs_diff = max(self.stats.shadow_max_abs_diff, max_diff)
        self.shadow_max_rel_diff = max(self.shadow_max_rel_diff, max_rel)


class TermGraph(_TorchStageGraph):
    """Tier 1: CUDA Graph for ``_compute_termination_and_reset_flags()``."""

    name = "termination"
    phase_limit = 2
    shadow_tol = 0.0

    def __init__(
        self,
        env: Any,
        capture_stream: torch.cuda.Stream,
        *,
        read_graph: ReadBoundaryGraph | None = None,
        shadow: bool = False,
        warmup: int = DEFAULT_STEP_GRAPH_WARMUP,
        max_recaptures: int = DEFAULT_MAX_RECAPTURES,
    ) -> None:
        self._read_graph = read_graph
        self._refresh_inside_graph = False
        super().__init__(
            env,
            capture_stream,
            shadow=shadow,
            warmup=warmup,
            max_recaptures=max_recaptures,
        )

    def _stage_ineligibility_reason(self) -> str | None:
        if getattr(self.env, "termination_manager", None) is None:
            return "missing_termination_manager"
        return None

    def _key(self, refresh_inside: bool) -> tuple[Any, ...]:
        env = self.env
        tm = env.termination_manager
        cmd = _motion_command_or_none(env)
        term_ptrs = tuple(_tensor_ptr(tm._term_dones[n]) for n in tm._term_names)
        cmd_ptrs = (
            (
                _tensor_ptr(cmd._body_pos_w),
                _tensor_ptr(cmd._robot_body_pos_w),
                _tensor_ptr(cmd._robot_body_quat_w),
                _tensor_ptr(cmd._robot_body_lin_vel_w),
                _tensor_ptr(cmd._robot_body_ang_vel_w),
                _tensor_ptr(cmd.body_pos_relative_w),
                _tensor_ptr(cmd.time_steps),
                _tensor_ptr(cmd.current_clip_end_frames),
                _tensor_ptr(getattr(cmd, "running_ref_root_height", None)),
                *_motion_data_ptrs(cmd),
            )
            if cmd is not None
            else ()
        )
        rp_ptrs = _read_plan_body_ptrs(env) if refresh_inside else ()
        return (
            bool(refresh_inside),
            bool(env._cfg.is_finite_horizon),
            _tensor_ptr(tm._truncated_buf),
            _tensor_ptr(tm._terminated_buf),
            _tensor_ptr(tm._dones_buf),
            term_ptrs,
            _tensor_ptr(env.reset_terminated),
            _tensor_ptr(env.reset_time_outs),
            _tensor_ptr(env.reset_buf),
            cmd_ptrs,
            rp_ptrs,
        )

    def _save_host_state(self) -> Any:
        cmd = _motion_command_or_none(self.env)
        if cmd is None:
            return None
        return (cmd._robot_cache_step, cmd._robot_joint_pos, cmd._robot_joint_vel)

    def _restore_host_state(self, saved: Any) -> None:
        if saved is None:
            return
        cmd = _motion_command_or_none(self.env)
        if cmd is not None:
            cmd._robot_cache_step, cmd._robot_joint_pos, cmd._robot_joint_vel = saved

    def _capture_meta(self, result: Any) -> dict[str, Any]:
        del result
        cmd = _motion_command_or_none(self.env)
        if cmd is None:
            return {}
        return {
            "refreshed": self._refresh_inside_graph,
            "robot_joint_pos": cmd._robot_joint_pos,
            "robot_joint_vel": cmd._robot_joint_vel,
        }

    def _apply_host_after_replay(self, entry: _CapturedEntry) -> Any:
        tm = self.env.termination_manager
        timing = getattr(tm, "last_step_timing_ms", None)
        if timing is not None:
            timing.clear()
        cmd = _motion_command_or_none(self.env)
        if cmd is not None and entry.meta.get("refreshed"):
            cmd._robot_cache_step = self.env.common_step_counter
            if entry.meta.get("robot_joint_pos") is not None:
                cmd._robot_joint_pos = entry.meta["robot_joint_pos"]
            if entry.meta.get("robot_joint_vel") is not None:
                cmd._robot_joint_vel = entry.meta["robot_joint_vel"]
        return None

    def _snapshot_mutable_tensors(self) -> list[tuple[str, torch.Tensor]]:
        env = self.env
        tm = env.termination_manager
        out: list[tuple[str, torch.Tensor]] = [
            ("tm._truncated_buf", tm._truncated_buf),
            ("tm._terminated_buf", tm._terminated_buf),
            ("tm._dones_buf", tm._dones_buf),
            ("env.reset_terminated", env.reset_terminated),
            ("env.reset_time_outs", env.reset_time_outs),
            ("env.reset_buf", env.reset_buf),
        ]
        for name in tm._term_names:
            out.append((f"tm._term_dones[{name}]", tm._term_dones[name]))
        cmd = _motion_command_or_none(env)
        if cmd is not None and self._refresh_inside_graph:
            out.extend(
                [
                    ("cmd._robot_body_pos_w", cmd._robot_body_pos_w),
                    ("cmd._robot_body_quat_w", cmd._robot_body_quat_w),
                    ("cmd._robot_body_lin_vel_w", cmd._robot_body_lin_vel_w),
                    ("cmd._robot_body_ang_vel_w", cmd._robot_body_ang_vel_w),
                ]
            )
            if isinstance(cmd._robot_joint_pos, torch.Tensor):
                out.append(("cmd._robot_joint_pos", cmd._robot_joint_pos))
            if isinstance(cmd._robot_joint_vel, torch.Tensor):
                out.append(("cmd._robot_joint_vel", cmd._robot_joint_vel))
        return out

    def compute(self, eager: Callable[[], Any]) -> Any:
        cmd = _motion_command_or_none(self.env)
        stationary = self._read_graph is not None and self._read_graph.is_packet_stationary()
        needs_refresh = cmd is not None and cmd._robot_cache_step != self.env.common_step_counter
        # When ReadBoundaryGraph is OFF, read_plan._packet["body_*"] allocates fresh tensors
        # every step. Copy them into fixed-address cmd._robot_body_* outside TermGraph so
        # standalone Tier 1 achieves zero recaptures and zero stale pointer reads.
        if needs_refresh and not stationary and self._can_run_graphed() and self.warmup == 0:
            cmd._refresh_robot_state()
            needs_refresh = False
        self._refresh_inside_graph = bool(needs_refresh and stationary)
        started = time.perf_counter()
        result = self.run(eager, self._refresh_inside_graph)
        tm = self.env.termination_manager
        timing = getattr(tm, "last_step_timing_ms", None)
        if timing is not None and self.stats.replays > 0 and self.warmup == 0 and self.stats.enabled:
            timing["update_state_termination_graph_ms"] = (time.perf_counter() - started) * 1000.0
        return result


class RewardGraph(_TorchStageGraph):
    """Tier 1: CUDA Graph for ``_compute_rewards()`` (14 active + 2 zero-weight terms)."""

    name = "reward"
    phase_limit = 2
    shadow_tol = 0.0

    def _stage_ineligibility_reason(self) -> str | None:
        rm = getattr(self.env, "reward_manager", None)
        if rm is None:
            return "missing_reward_manager"
        if not bool(getattr(rm, "_defer_finite_validation", False)):
            return "reward_manager_eager_validation"
        for name, cfg in zip(rm._term_names, rm._term_cfgs, strict=False):
            ramp = cfg.params.get("ramp_steps", 0) if isinstance(cfg.params, dict) else 0
            if ramp:
                return f"dynamic_ramp_steps:{name}"
        return None

    def _stateful_reward_tensors(self) -> list[tuple[str, torch.Tensor]]:
        rm = self.env.reward_manager
        out: list[tuple[str, torch.Tensor]] = []
        for name, cfg in zip(rm._term_names, rm._term_cfgs, strict=False):
            fn = cfg.func
            for attr in (
                "prev_residual",
                "prev2_residual",
                "_steps",
                "robot_history",
                "reference_history",
                "cursor",
                "steps",
                "last_error",
            ):
                val = getattr(fn, attr, None)
                if isinstance(val, torch.Tensor):
                    out.append((f"reward[{name}].{attr}", val))
        return out

    def _physics_reward_ptrs(self) -> tuple[int, ...]:
        rm = self.env.reward_manager
        ptrs: list[int] = []
        for cfg in rm._term_cfgs:
            fn = cfg.func
            phys = getattr(fn, "physics", None)
            if phys is not None:
                ptrs.append(_tensor_ptr(getattr(phys, "_acc_tensor", None)))
                ptrs.append(_tensor_ptr(getattr(phys, "_history_tensor", None)))
            for attr in (
                "limits",
                "body_ids",
                "offsets",
                "point_weights",
                "narrow_denom",
                "foot_body_ids",
                "ankle_body_ids",
                "_weight_scale_tensor",
            ):
                val = getattr(fn, attr, None)
                if isinstance(val, torch.Tensor):
                    ptrs.append(_tensor_ptr(val))
        return tuple(ptrs)

    def _key(self, dt: float) -> tuple[Any, ...]:
        env = self.env
        rm = env.reward_manager
        cmd = _motion_command_or_none(env)
        rp = getattr(getattr(env, "scene", None), "read_plan", None)
        pkt = getattr(rp, "_packet", None) if rp is not None else None
        qpos_ptr = _tensor_ptr(pkt.get("qpos")) if pkt else 0
        cmd_ptrs = (
            (
                _tensor_ptr(cmd._body_pos_w),
                _tensor_ptr(cmd.body_pos_relative_w),
                _tensor_ptr(cmd.body_quat_relative_w),
                _tensor_ptr(cmd._robot_body_pos_w),
                _tensor_ptr(cmd._robot_body_quat_w),
                _tensor_ptr(cmd._robot_body_lin_vel_w),
                _tensor_ptr(cmd._robot_body_ang_vel_w),
                *_motion_data_ptrs(cmd),
            )
            if cmd is not None
            else ()
        )
        stateful_ptrs = tuple(_tensor_ptr(t) for _, t in self._stateful_reward_tensors())
        return (
            float(dt),
            bool(rm._scale_by_dt),
            _tensor_ptr(rm._reward_buf),
            _tensor_ptr(rm._step_reward),
            _tensor_ptr(rm._finite_verdict),
            _tensor_ptr(rm._finite_valid),
            _tensor_ptr(getattr(env.action_manager, "_action", None)),
            _tensor_ptr(getattr(env.action_manager, "_prev_action", None)),
            _tensor_ptr(getattr(env, "_sonic_last_base_action", None)),
            qpos_ptr,
            cmd_ptrs,
            stateful_ptrs,
            self._physics_reward_ptrs(),
        )

    def _save_host_state(self) -> Any:
        cmd = _motion_command_or_none(self.env)
        return None if cmd is None else (cmd._robot_joint_pos, cmd._robot_joint_vel)

    def _restore_host_state(self, saved: Any) -> None:
        if saved is None:
            return
        cmd = _motion_command_or_none(self.env)
        if cmd is not None:
            cmd._robot_joint_pos, cmd._robot_joint_vel = saved

    def _capture_meta(self, result: Any) -> dict[str, Any]:
        del result
        cmd = _motion_command_or_none(self.env)
        return {
            "robot_joint_pos": None if cmd is None else cmd._robot_joint_pos,
            "robot_joint_vel": None if cmd is None else cmd._robot_joint_vel,
        }

    def _apply_host_after_replay(self, entry: _CapturedEntry) -> Any:
        rm = self.env.reward_manager
        timing = getattr(rm, "last_step_timing_ms", None)
        if timing is not None:
            timing.clear()
        cmd = _motion_command_or_none(self.env)
        if cmd is not None:
            if entry.meta.get("robot_joint_pos") is not None:
                cmd._robot_joint_pos = entry.meta["robot_joint_pos"]
            if entry.meta.get("robot_joint_vel") is not None:
                cmd._robot_joint_vel = entry.meta["robot_joint_vel"]
        return rm._reward_buf

    def _snapshot_mutable_tensors(self) -> list[tuple[str, torch.Tensor]]:
        rm = self.env.reward_manager
        out: list[tuple[str, torch.Tensor]] = [
            ("rm._reward_buf", rm._reward_buf),
            ("rm._step_reward", rm._step_reward),
            ("rm._finite_verdict", rm._finite_verdict),
            ("rm._finite_valid", rm._finite_valid),
        ]
        out.extend(self._stateful_reward_tensors())
        cmd = _motion_command_or_none(self.env)
        if cmd is not None and isinstance(cmd._robot_joint_pos, torch.Tensor):
            out.append(("cmd._robot_joint_pos", cmd._robot_joint_pos))
        return out

    def compute(self, eager: Callable[[], torch.Tensor]) -> torch.Tensor:
        started = time.perf_counter()
        result = self.run(eager, float(self.env.step_dt))
        rm = self.env.reward_manager
        timing = getattr(rm, "last_step_timing_ms", None)
        if timing is not None and self.stats.replays > 0 and self.warmup == 0 and self.stats.enabled:
            timing["update_state_reward_graph_ms"] = (time.perf_counter() - started) * 1000.0
        return result


class ActionGraph(_TorchStageGraph):
    """Tier 2: Fused CUDA Graph for normalized->physical mapping + ``apply_action``."""

    name = "action"
    phase_limit = 4  # Covers published_buffer_depth=2 ring slots plus working state
    shadow_tol = 0.0

    def __init__(
        self,
        env: Any,
        capture_stream: torch.cuda.Stream,
        *,
        shadow: bool = False,
        warmup: int = DEFAULT_STEP_GRAPH_WARMUP,
        max_recaptures: int = DEFAULT_MAX_RECAPTURES,
    ) -> None:
        super().__init__(
            env,
            capture_stream,
            shadow=shadow,
            warmup=warmup,
            max_recaptures=max_recaptures,
        )
        self.static_norm_actions = torch.zeros(
            (env.num_envs, 29), dtype=torch.float32, device=self.device
        )
        self.static_physical_actions = torch.zeros(
            (env.num_envs, 29), dtype=torch.float32, device=self.device
        )
        self.staged: bool = False

    def _stage_ineligibility_reason(self) -> str | None:
        am = getattr(self.env, "action_manager", None)
        if am is None:
            return "missing_action_manager"
        if getattr(am, "requires_substep_state_feedback", False):
            return "substep_state_feedback_active"
        if getattr(am, "uses_tensor_state_packet", False):
            return "action_uses_tensor_state_packet"
        if not bool(getattr(am, "_defer_finite_validation", False)):
            return "action_manager_eager_validation"
        if float(getattr(self.env, "_sonic_execution_noise_std", 0.0) or 0.0) > 0.0:
            return "execution_noise_active"
        for term in am._terms.values():
            ent = getattr(term, "_entity", None)
            enc = getattr(getattr(ent, "data", None), "encoder_bias_tensor", None)
            if isinstance(enc, torch.Tensor) and enc.device != torch.device(self.env.device):
                return "encoder_bias_on_host"
            if getattr(term, "_delay_buffer", None) is not None:
                return "action_delay_buffer_active"
        return None

    def can_stage(self) -> bool:
        if not self._can_run_graphed():
            return False
        if self.warmup > 0:
            self.warmup -= 1
            self.stats.fallback_calls += 1
            return False
        state = getattr(self.env, "state", None)
        if state is None or getattr(self.env, "_state", None) is None:
            self.stats.fallback_calls += 1
            return False
        obs = state.obs.get("obs") if isinstance(state.obs, dict) else None
        if not isinstance(obs, torch.Tensor) or obs.device != self.device:
            self.stats.fallback_calls += 1
            return False
        return True

    def _key(self, obs_tensor: torch.Tensor) -> tuple[Any, ...]:
        env = self.env
        am = env.action_manager
        term_ptrs: list[int] = []
        for term in am._terms.values():
            mc = getattr(term, "_motion_command", None)
            ent = getattr(term, "_entity", None)
            term_ptrs.extend(
                [
                    _tensor_ptr(getattr(term, "_raw_actions", None)),
                    _tensor_ptr(getattr(term, "_previous_raw_actions", None)),
                    _tensor_ptr(getattr(term, "_processed_actions", None)),
                    _tensor_ptr(getattr(term, "_tensor_motion_target", None)),
                    _tensor_ptr(getattr(term, "_offset", None)),
                    _tensor_ptr(getattr(term, "_scale", None)),
                    _tensor_ptr(getattr(mc, "joint_default_bias", None)),
                    _tensor_ptr(getattr(getattr(ent, "data", None), "encoder_bias_tensor", None)),
                ]
            )
        verdicts = getattr(env, "_verdicts", None)
        verdict_ptrs = (
            tuple(_tensor_ptr(f) for f in verdicts.device_flags())
            if verdicts is not None
            else ()
        )
        return (
            _tensor_ptr(obs_tensor),
            _tensor_ptr(self.static_norm_actions),
            _tensor_ptr(self.static_physical_actions),
            _tensor_ptr(getattr(env, "_sonic_last_base_action", None)),
            _tensor_ptr(getattr(env, "_sonic_reference_default", None)),
            _tensor_ptr(getattr(env, "_sonic_reference_scale", None)),
            _tensor_ptr(am._action),
            _tensor_ptr(am._prev_action),
            _tensor_ptr(am._prev_prev_action),
            _tensor_ptr(am._finite_bad_rows),
            _tensor_ptr(am._finite_verdict),
            _tensor_ptr(am._action_finite_valid),
            _tensor_ptr(getattr(env, "_action_finite_valid", None)),
            _tensor_ptr(getattr(env, "_control_finite_valid", None)),
            _tensor_ptr(getattr(env, "_finite_verdict", None)),
            _tensor_ptr(env._control),
            tuple(term_ptrs),
            verdict_ptrs,
        )

    def _save_host_state(self) -> Any:
        return int(self.env._sim_step_counter)

    def _restore_host_state(self, saved: Any) -> None:
        self.env._sim_step_counter = int(saved)

    def _capture_meta(self, result: Any) -> dict[str, Any]:
        del result
        return {"sim_substeps": int(self.env._cfg.sim_substeps)}

    def _apply_host_after_replay(self, entry: _CapturedEntry) -> Any:
        self.env._sim_step_counter += int(entry.meta["sim_substeps"])
        return self.env._control

    def _snapshot_mutable_tensors(self) -> list[tuple[str, torch.Tensor]]:
        env = self.env
        am = env.action_manager
        out: list[tuple[str, torch.Tensor]] = [
            ("static_physical_actions", self.static_physical_actions),
            ("env._control", env._control),
            ("am._action", am._action),
            ("am._prev_action", am._prev_action),
            ("am._prev_prev_action", am._prev_prev_action),
            ("am._finite_bad_rows", am._finite_bad_rows),
            ("am._finite_verdict", am._finite_verdict),
            ("am._action_finite_valid", am._action_finite_valid),
            ("env._action_finite_valid", env._action_finite_valid),
            ("env._control_finite_valid", env._control_finite_valid),
            ("env._finite_verdict", env._finite_verdict),
        ]
        last_base = getattr(env, "_sonic_last_base_action", None)
        if isinstance(last_base, torch.Tensor):
            out.append(("env._sonic_last_base_action", last_base))
        for name, term in am._terms.items():
            for attr in (
                "_raw_actions",
                "_previous_raw_actions",
                "_processed_actions",
                "_tensor_motion_target",
                "_action_finite_valid",
            ):
                val = getattr(term, attr, None)
                if isinstance(val, torch.Tensor):
                    out.append((f"action[{name}].{attr}", val))
        verdicts = getattr(env, "_verdicts", None)
        if verdicts is not None:
            for vname, flag in zip(verdicts.names, verdicts.device_flags(), strict=True):
                if isinstance(flag, torch.Tensor):
                    out.append((f"verdict[{vname}]", flag))
        return out

    def execute_staged(self, eager: Callable[[], torch.Tensor]) -> torch.Tensor:
        obs_tensor = self.env.state.obs["obs"]
        return self.run(eager, obs_tensor)


class CmdGraph(_TorchStageGraph):
    """Tier 2: CUDA Graph for ``_compute_commands()`` (handles 24-step refresh + ping-pong)."""

    name = "command"
    # 2 motion_data ping-pong phases x 2 refresh phases (normal step vs %24 refresh step)
    phase_limit = 4
    shadow_tol = 0.0

    def _stage_ineligibility_reason(self) -> str | None:
        cm = getattr(self.env, "command_manager", None)
        if cm is None:
            return "missing_command_manager"
        if tuple(getattr(cm, "active_terms", ())) != ("motion",):
            return "non_single_motion_command"
        if not bool(getattr(cm, "_defer_finite_validation", False)):
            return "command_manager_eager_validation"
        cmd = cm.get_term("motion")
        if getattr(cmd, "_reference_speed", None) is not None:
            return "reference_speed_active"
        if not bool(getattr(cmd.cfg.params, "truncate_on_clip_end", False)):
            return "clip_wrap_reset_active"
        sampler = getattr(cmd, "tensor_sampler", None)
        if sampler is None or not hasattr(sampler, "official") or not hasattr(sampler, "_official_steps"):
            return "non_official_motion_sampler"
        if getattr(sampler, "q_disagreement", None) is not None:
            return "q_disagreement_active"
        if getattr(sampler, "_exclusion_log", None) is not None and getattr(sampler.official, "keep", None) is None:
            return "exclusion_log_missing_keep_mask"
        if getattr(cmd, "_timer_lower_bound_s", 0.0) <= 10.0:
            return "resampling_timer_too_low"
        return None

    @staticmethod
    def _is_exclusion_log_step(cmd: Any) -> bool:
        """True only on the 1-in-24000 step where OfficialMotionSampler writes exclusion hits to disk."""
        sampler = getattr(cmd, "tensor_sampler", None)
        if sampler is None or getattr(sampler, "_exclusion_log", None) is None:
            return False
        return ((int(sampler._official_steps) + 1) % 24000) == 0

    def _extra_generators(self) -> tuple[torch.Generator, ...]:
        gen = getattr(getattr(self.env, "rng", None), "generator", None)
        if isinstance(gen, torch.Generator) and gen.device.type == "cuda":
            return (gen,)
        return ()

    def _can_run_graphed(self) -> bool:
        if not super()._can_run_graphed():
            return False
        cmd = self.env.command_manager.get_term("motion")
        if getattr(cmd, "_timer_lower_bound_s", 0.0) <= 10.0:
            self.stats.enabled = False
            self.stats.disabled_reason = "resampling_timer_exhausted"
            return False
        if getattr(cmd, "_tensor_storage_released", False):
            return False
        return True

    def _key(self, is_refresh_step: bool, dt_deferred: bool = False) -> tuple[Any, ...]:
        env = self.env
        cm = env.command_manager
        cmd = cm.get_term("motion")
        sampler = cmd.tensor_sampler
        off = sampler.official
        metric_ptrs = tuple(_tensor_ptr(cmd.metrics[k]) for k in sorted(cmd.metrics))
        return (
            bool(is_refresh_step),
            bool(dt_deferred),
            float(env.step_dt),
            _tensor_ptr(env._command_dt),
            _tensor_ptr(env.reset_buf),
            _tensor_ptr(env.termination_manager.terminated),
            _tensor_ptr(env._finite_verdict),
            _tensor_ptr(cm._finite_verdict),
            _tensor_ptr(cmd._command_finite_valid),
            _tensor_ptr(cmd.time_left),
            _tensor_ptr(cmd.command_counter),
            _tensor_ptr(cmd.time_steps),
            _tensor_ptr(cmd.current_clip_end_frames),
            _tensor_ptr(cmd._motion_features),
            _tensor_ptr(cmd._reset_motion_packet),
            _tensor_ptr(cmd._body_pos_w),
            _tensor_ptr(cmd._command),
            _tensor_ptr(cmd.running_ref_root_height),
            _tensor_ptr(cmd._robot_body_pos_w),
            _tensor_ptr(cmd._robot_body_quat_w),
            _tensor_ptr(cmd._robot_body_lin_vel_w),
            _tensor_ptr(cmd._robot_body_ang_vel_w),
            _tensor_ptr(cmd._robot_joint_pos),
            _tensor_ptr(cmd._robot_joint_vel),
            _tensor_ptr(cmd.body_pos_relative_w),
            _tensor_ptr(cmd.body_quat_relative_w),
            *_motion_data_ptrs(cmd),
            _tensor_ptr(cmd._motion_packet_scratch.joint_pos),
            _tensor_ptr(off.visits),
            _tensor_ptr(off.failures),
            _tensor_ptr(off.probabilities),
            _tensor_ptr(off._counts),
            _tensor_ptr(getattr(off, "keep", None)),
            _tensor_ptr(sampler.sampling_entropy),
            _tensor_ptr(sampler.sampling_top1_prob),
            _tensor_ptr(sampler.sampling_top1_bin),
            metric_ptrs,
        )

    def _save_host_state(self) -> Any:
        cmd = self.env.command_manager.get_term("motion")
        sampler = cmd.tensor_sampler
        return (
            int(sampler._official_steps),
            id(cmd._motion_data),
            id(cmd._motion_packet_scratch),
            cmd._motion_data,
            cmd._motion_packet_scratch,
            float(cmd._timer_lower_bound_s),
            cmd._tokenizer_rows,
            cmd._tokenizer_mask,
            bool(cmd._tokenizer_valid),
        )

    def _restore_host_state(self, saved: Any) -> None:
        cmd = self.env.command_manager.get_term("motion")
        sampler = cmd.tensor_sampler
        (
            sampler._official_steps,
            _,
            _,
            cmd._motion_data,
            cmd._motion_packet_scratch,
            cmd._timer_lower_bound_s,
            cmd._tokenizer_rows,
            cmd._tokenizer_mask,
            cmd._tokenizer_valid,
        ) = saved

    def _capture_meta(self, result: Any) -> dict[str, Any]:
        del result
        return {"step_dt": float(self.env.step_dt)}

    def _apply_host_after_replay(self, entry: _CapturedEntry) -> Any:
        env = self.env
        cm = env.command_manager
        cmd = cm.get_term("motion")
        sampler = cmd.tensor_sampler
        sampler._official_steps += 1
        cmd._motion_data, cmd._motion_packet_scratch = (
            cmd._motion_packet_scratch,
            cmd._motion_data,
        )
        # Mirror MotionCommand.compute()'s conservative timer lower-bound decrement.
        remaining = cmd._timer_lower_bound_s
        if remaining > 0.0:
            consumed = float(entry.meta["step_dt"]) * (1.0 + 1.0e-6)
            timer_upper = max(cmd._resampling_time_range[1], 0.0)
            consumed += _float32_half_ulp_upper_bound(consumed)
            consumed += _float32_half_ulp_upper_bound(timer_upper)
            cmd._timer_lower_bound_s = max(0.0, remaining - consumed)
        cmd._tokenizer_rows = None
        cmd._tokenizer_mask = None
        cmd._tokenizer_valid = False
        cm.last_step_timing_ms = {}
        return None

    def _snapshot_mutable_tensors(self) -> list[tuple[str, torch.Tensor]]:
        env = self.env
        cm = env.command_manager
        cmd = cm.get_term("motion")
        sampler = cmd.tensor_sampler
        off = sampler.official
        out: list[tuple[str, torch.Tensor]] = [
            ("env._command_dt", env._command_dt),
            ("env._finite_verdict", env._finite_verdict),
            ("cm._finite_verdict", cm._finite_verdict),
            ("cmd._command_finite_valid", cmd._command_finite_valid),
            ("cmd.time_left", cmd.time_left),
            ("cmd.command_counter", cmd.command_counter),
            ("cmd.time_steps", cmd.time_steps),
            ("cmd.current_clip_end_frames", cmd.current_clip_end_frames),
            ("cmd._body_pos_w", cmd._body_pos_w),
            ("cmd._command", cmd._command),
            ("cmd.running_ref_root_height", cmd.running_ref_root_height),
            ("cmd._reset_motion_packet", cmd._reset_motion_packet),
            ("off.visits", off.visits),
            ("off.failures", off.failures),
            ("off.probabilities", off.probabilities),
            ("off._counts", off._counts),
            ("sampler.sampling_entropy", sampler.sampling_entropy),
            ("sampler.sampling_top1_prob", sampler.sampling_top1_prob),
            ("sampler.sampling_top1_bin", sampler.sampling_top1_bin),
        ]
        for label_prefix, carrier in (
            ("motion_data", cmd._motion_data),
            ("motion_scratch", cmd._motion_packet_scratch),
        ):
            for fname in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
                out.append((f"{label_prefix}.{fname}", getattr(carrier, fname)))
        for k in sorted(cmd.metrics):
            out.append((f"cmd.metrics[{k}]", cmd.metrics[k]))
        return out

    def compute(self, eager: Callable[[], Any], *, dt_deferred: bool = False) -> Any:
        cmd = _motion_command_or_none(self.env)
        if cmd is None or not self._can_run_graphed() or self._is_exclusion_log_step(cmd):
            self.stats.fallback_calls += 1
            return eager()
        is_refresh = ((int(cmd.tensor_sampler._official_steps) + 1) % 24) == 0
        started = time.perf_counter()
        result = self.run(eager, is_refresh, dt_deferred)
        if self.stats.replays > 0 and self.warmup == 0 and self.stats.enabled:
            self.env.command_manager.last_step_timing_ms["update_state_command_graph_ms"] = (
                time.perf_counter() - started
            ) * 1000.0
        return result


class CmdPostGraph(_TorchStageGraph):
    """Tier 2: CUDA Graph for ``_post_compute_commands()`` (requires stationary read_plan)."""

    name = "cmd_post"
    phase_limit = 2
    shadow_tol = 0.0

    def __init__(
        self,
        env: Any,
        capture_stream: torch.cuda.Stream,
        *,
        read_graph: ReadBoundaryGraph | None = None,
        shadow: bool = False,
        warmup: int = DEFAULT_STEP_GRAPH_WARMUP,
        max_recaptures: int = DEFAULT_MAX_RECAPTURES,
    ) -> None:
        self._read_graph = read_graph
        super().__init__(
            env,
            capture_stream,
            shadow=shadow,
            warmup=warmup,
            max_recaptures=max_recaptures,
        )

    def _stage_ineligibility_reason(self) -> str | None:
        cm = getattr(self.env, "command_manager", None)
        if cm is None or tuple(getattr(cm, "active_terms", ())) != ("motion",):
            return "non_single_motion_command"
        if self._read_graph is None or not self._read_graph.stats.enabled:
            return "requires_stationary_read_graph"
        return None

    def _can_run_graphed(self) -> bool:
        if not super()._can_run_graphed():
            return False
        if self._read_graph is None or not self._read_graph.is_packet_stationary():
            return False
        return True

    def _key(self) -> tuple[Any, ...]:
        env = self.env
        cmd = env.command_manager.get_term("motion")
        return (
            *_read_plan_body_ptrs(env),
            *_motion_data_ptrs(cmd),
            _tensor_ptr(cmd._body_pos_w),
            _tensor_ptr(cmd._robot_body_pos_w),
            _tensor_ptr(cmd._robot_body_quat_w),
            _tensor_ptr(cmd._robot_body_lin_vel_w),
            _tensor_ptr(cmd._robot_body_ang_vel_w),
            _tensor_ptr(cmd.body_pos_relative_w),
            _tensor_ptr(cmd.body_quat_relative_w),
            _tensor_ptr(cmd.motion_anchor_pos_b),
            _tensor_ptr(cmd.motion_anchor_ori_b),
            _tensor_ptr(cmd.robot_body_pos_b),
            _tensor_ptr(cmd.robot_body_ori_b),
        )

    def _save_host_state(self) -> Any:
        cmd = self.env.command_manager.get_term("motion")
        return (cmd._robot_cache_step, cmd._robot_joint_pos, cmd._robot_joint_vel)

    def _restore_host_state(self, saved: Any) -> None:
        cmd = self.env.command_manager.get_term("motion")
        cmd._robot_cache_step, cmd._robot_joint_pos, cmd._robot_joint_vel = saved

    def _capture_meta(self, result: Any) -> dict[str, Any]:
        del result
        cmd = self.env.command_manager.get_term("motion")
        return {
            "robot_joint_pos": cmd._robot_joint_pos,
            "robot_joint_vel": cmd._robot_joint_vel,
        }

    def _apply_host_after_replay(self, entry: _CapturedEntry) -> Any:
        cmd = self.env.command_manager.get_term("motion")
        cmd._robot_cache_step = self.env.common_step_counter
        if entry.meta.get("robot_joint_pos") is not None:
            cmd._robot_joint_pos = entry.meta["robot_joint_pos"]
        if entry.meta.get("robot_joint_vel") is not None:
            cmd._robot_joint_vel = entry.meta["robot_joint_vel"]
        self.env.command_manager.last_post_compute_timing_ms.clear()
        return None

    def _snapshot_mutable_tensors(self) -> list[tuple[str, torch.Tensor]]:
        cmd = self.env.command_manager.get_term("motion")
        out: list[tuple[str, torch.Tensor]] = [
            ("cmd._robot_body_pos_w", cmd._robot_body_pos_w),
            ("cmd._robot_body_quat_w", cmd._robot_body_quat_w),
            ("cmd._robot_body_lin_vel_w", cmd._robot_body_lin_vel_w),
            ("cmd._robot_body_ang_vel_w", cmd._robot_body_ang_vel_w),
            ("cmd.body_pos_relative_w", cmd.body_pos_relative_w),
            ("cmd.body_quat_relative_w", cmd.body_quat_relative_w),
            ("cmd.motion_anchor_pos_b", cmd.motion_anchor_pos_b),
            ("cmd.motion_anchor_ori_b", cmd.motion_anchor_ori_b),
            ("cmd.robot_body_pos_b", cmd.robot_body_pos_b),
            ("cmd.robot_body_ori_b", cmd.robot_body_ori_b),
        ]
        if isinstance(cmd._robot_joint_pos, torch.Tensor):
            out.append(("cmd._robot_joint_pos", cmd._robot_joint_pos))
        if isinstance(cmd._robot_joint_vel, torch.Tensor):
            out.append(("cmd._robot_joint_vel", cmd._robot_joint_vel))
        return out

    def compute(self, eager: Callable[[], Any]) -> Any:
        return self.run(eager)


class StepGraphController:
    """Coordinator for all opt-in ``SonicTensorFlashSACEnv`` step CUDA graphs."""

    def __init__(self, env: Any, config: StepGraphConfig) -> None:
        self.env = env
        self.config = config
        self.ineligibility_reason = step_graph_ineligibility_reason(env)
        self.capture_stream: torch.cuda.Stream | None = None
        self.read_graph: ReadBoundaryGraph | None = None
        self.term_graph: TermGraph | None = None
        self.reward_graph: RewardGraph | None = None
        self.action_graph: ActionGraph | None = None
        self.cmd_graph: CmdGraph | None = None
        self.cmd_post_graph: CmdPostGraph | None = None
        self._command_dt_deferred: bool = False

        if self.ineligibility_reason is not None or not config.any_enabled:
            return

        self.capture_stream = torch.cuda.Stream(device=torch.device(env.device))
        read_warmup = max(1, config.warmup - 3) if config.read else config.warmup
        downstream_warmup = max(config.warmup, read_warmup + 2) if config.read else config.warmup
        common = dict(
            shadow=config.shadow,
            warmup=downstream_warmup,
            max_recaptures=config.max_recaptures,
        )
        if config.read:
            self.read_graph = ReadBoundaryGraph(
                env, self.capture_stream, shadow=config.shadow, warmup=read_warmup
            )
        if config.term:
            self.term_graph = TermGraph(
                env, self.capture_stream, read_graph=self.read_graph, **common
            )
        if config.reward:
            self.reward_graph = RewardGraph(env, self.capture_stream, **common)
        if config.action:
            self.action_graph = ActionGraph(env, self.capture_stream, **common)
        if config.command:
            self.cmd_graph = CmdGraph(env, self.capture_stream, **common)
            cmd_post_warmup = 3 if config.read else downstream_warmup
            self.cmd_post_graph = CmdPostGraph(
                env,
                self.capture_stream,
                read_graph=self.read_graph,
                shadow=config.shadow,
                warmup=cmd_post_warmup,
                max_recaptures=config.max_recaptures,
            )

    @property
    def active(self) -> bool:
        return self.ineligibility_reason is None and self.config.any_enabled

    def can_bypass_command_reset_scope(self) -> bool:
        """True when CmdGraph is active & warm, so empty ResetStateTransaction can be skipped."""
        cg = self.cmd_graph
        if cg is None or not cg._can_run_graphed() or cg.warmup != 0:
            return False
        cmd = _motion_command_or_none(self.env)
        if cmd is not None and cg._is_exclusion_log_step(cmd):
            return False
        return True

    def stats(self) -> dict[str, Any]:
        stages: dict[str, Any] = {}
        for key, obj in (
            ("read_boundary", self.read_graph),
            ("termination", self.term_graph),
            ("reward", self.reward_graph),
            ("action", self.action_graph),
            ("command", self.cmd_graph),
            ("cmd_post", self.cmd_post_graph),
        ):
            if obj is not None:
                entry = obj.stats.to_dict()
                if key == "read_boundary":
                    entry["shadow_max_rel_diff"] = obj.shadow_max_rel_diff
                    entry["non_linvel_max_abs_diff"] = obj.non_linvel_max_abs_diff
                    entry["eager_atomic_floor_abs"] = obj.eager_atomic_floor_abs
                stages[key] = entry
        total_recaptures = sum(s["recaptures"] for s in stages.values())
        max_shadow_diff = max((s["shadow_max_abs_diff"] for s in stages.values()), default=0.0)
        return {
            "config": {
                "master": self.config.master,
                "term": self.config.term,
                "reward": self.config.reward,
                "action": self.config.action,
                "command": self.config.command,
                "read": self.config.read,
                "skip_unused_tokenizer": bool(
                    getattr(self.env, "_sonic_skip_unused_tokenizer", self.config.skip_unused_tokenizer)
                ),
                "shadow": self.config.shadow,
                "warmup": self.config.warmup,
            },
            "ineligibility_reason": self.ineligibility_reason,
            "active": self.active,
            "total_recaptures": total_recaptures,
            "max_shadow_abs_diff": max_shadow_diff,
            "stages": stages,
        }

    def close(self) -> None:
        self.read_graph = None
        self.term_graph = None
        self.reward_graph = None
        self.action_graph = None
        self.cmd_graph = None
        self.cmd_post_graph = None
        self.capture_stream = None
