"""Zero-overhead UniLab TorchEnv Direct wrapper over FlashMimic & unisim MjwarpBackend.

Design goals:
  1. Subclass ``unilab.base.torch_env.TorchEnv`` (``unilab==1.7.0``) backed by a real
     ``unisim`` ``MjwarpBackend`` (``unisim-core==2.11.1``), exposing the standard
     UniLab contract (``step``, ``reset``, ``obs_groups``, ``obs_groups_spec``,
     ``num_envs``, ``device``, ``action_space``, ``observation_space``, ``state``,
     ``close``) and ``unilab.tasks`` registry entry points.
  2. Override ``step()`` and ``reset()`` to bypass default ``TorchEnv._step()``
     host-side overhead and CPU-GPU synchronization points (``PhaseTimer``,
     ``done.any()``, ``torch.nonzero(done)``, and per-step ``poll_finite_validation``
     ``.item()`` reads).
  3. Capture the entire policy step (action decode + 4x MJWarp physics + fused
     contacts/obs/rewards/critic + masked autoreset + scalar reward/terminated
     publication) into static-shape CUDA Graphs through ``unisim``'s public
     ``backend.torch_graph_capture_scope(...)`` while preserving dual-stream
     overlap with ``FlashSAC``.
  4. Isolate every remaining private ``unisim`` attribute access and ``TorchEnv``
     bypass in ``_UnisimMjwarpDirectAdapter`` with ``UPSTREAM-PROPOSAL-HOOK`` markers
     so future upstream public APIs can replace them in one place.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import warp as wp
from unilab.base import registry
from unilab.base.backend_factory import create_backend
from unilab.base.base import EnvCfg
from unilab.base.scene import SceneCfg
from unilab.base.torch_env import TorchEnv, TorchEnvState
from unisim.backend.base import SimBackend

from flashmimic.assets.scene import materialize_scene
from flashmimic.robots import G1, T800, RobotSpec, from_cfg

from .motion import load_store_tensor
from .sim import TrainingEngine, _require_mj_mjw_version, extract_drive, prepare_mjcf_xml

DIRECT_G1_TASK_NAME = "FlashMimicDirectG1Tracking"
DIRECT_T800_TASK_NAME = "FlashMimicDirectT800Tracking"
__unilab_registry_modules__ = ("flashmimic.engine.unilab_direct",)


@dataclass(frozen=True)
class UnisimMjwarpDirectHandles:
    """Native MuJoCo/MJWarp handles owned by an ``unisim`` ``MjwarpBackend``."""

    cpu_model: Any
    device_model: Any
    device_data: Any


class _UnisimMjwarpDirectAdapter:
    """Single isolated bridge for all ``unisim`` private hooks used by Direct mode.

    Every private attribute touched here is isolated for future upstream public APIs.
    """

    @staticmethod
    def native_handles(backend: SimBackend) -> UnisimMjwarpDirectHandles:
        # UPSTREAM-PROPOSAL-HOOK(unisim/backend/mjwarp/backend.py:717,733-734):
        # Replace private `_cpu_model` / `_device_model` / `_device_data` reads with
        # a public read-only `backend.mjwarp_native_handles()` accessor.
        missing = [
            attr for attr in ("_cpu_model", "_device_model", "_device_data") if not hasattr(backend, attr)
        ]
        if missing:
            raise TypeError(
                f"{type(backend).__name__} does not expose expected MjwarpBackend handles: {missing}"
            )
        return UnisimMjwarpDirectHandles(
            cpu_model=backend._cpu_model,
            device_model=backend._device_model,
            device_data=backend._device_data,
        )

    @staticmethod
    def ensure_per_world_model_fields(
        device_model: Any, num_envs: int, fields: tuple[str, ...]
    ) -> None:
        """Ensure requested MJWarp ``Model`` fields have leading dimension ``num_envs``.

        ``unisim-core==2.11.1`` expands ``body_mass``, ``body_inertia``, ``body_ipos``,
        ``geom_friction``, ``geom_size``, ``geom_rbound``, and ``geom_aabb`` via
        ``expand_model_fields`` (``unisim/backend/mjwarp/randomization.py:61-63``).
        Optional analytical-terrain fields (``geom_pos``, ``geom_quat``) are not yet
        expanded by ``unisim``; tile them on-device once on the cold path if requested.
        """
        # UPSTREAM-PROPOSAL-HOOK(unisim/backend/mjwarp/randomization.py:61-63):
        # Allow callers to pass extra per-world model fields at backend construction
        # instead of tiling `geom_pos` / `geom_quat` after `MjwarpBackend.__init__`.
        for name in fields:
            arr = getattr(device_model, name)
            if int(arr.shape[0]) == num_envs:
                continue
            if int(arr.shape[0]) != 1:
                raise RuntimeError(
                    f"MJWarp Model.{name} has unexpected batch dim {arr.shape[0]} (expected 1 or {num_envs})"
                )
            t = wp.to_torch(arr)
            tiled = t.expand(num_envs, *t.shape[1:]).contiguous()
            setattr(device_model, name, wp.from_torch(tiled, dtype=arr.dtype))

    @staticmethod
    def capture_scope(backend: SimBackend) -> Callable[..., Any]:
        """Return ``unisim``'s public ``torch_graph_capture_scope`` context manager."""
        scope = getattr(backend, "torch_graph_capture_scope", None)
        if not callable(scope):
            raise TypeError(
                f"{type(backend).__name__} does not support public torch_graph_capture_scope()"
            )
        return scope


def _materialize_prepared_mjcf(
    xml: str | Path,
    action_cfg: dict[str, Any],
    *,
    trim: bool = False,
    noslip: bool = False,
    terrain_box_slots: int = 0,
    spec: RobotSpec | None = None,
    cache_root: Path | None = None,
) -> tuple[Path, RobotSpec]:
    """Write a prepared single-file MJCF matching ``flashmimic.engine.sim.model()`` for ``unisim``."""
    xml_str, resolved_spec = prepare_mjcf_xml(
        xml,
        action_cfg,
        trim=trim,
        terrain_box_slots=terrain_box_slots,
        spec=spec,
    )
    if noslip:
        # Mirror sim.model(noslip=True) via XML <option> so MjwarpBackend compiles identically.
        from xml.etree import ElementTree as ET

        root = ET.fromstring(xml_str)
        opt = root.find("option")
        if opt is None:
            opt = ET.SubElement(root, "option")
        opt.set("noslip_iterations", "2")
        xml_str = ET.tostring(root, encoding="unicode")

    payload = xml_str.encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()[:20]
    base = cache_root or Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    out_dir = base / "flashmimic_direct" / digest
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "scene_prepared.xml"
    if not target.exists():
        with tempfile.NamedTemporaryFile(dir=out_dir, delete=False) as fh:
            tmp_path = Path(fh.name)
            fh.write(payload)
        tmp_path.replace(target)
    return target, resolved_spec


class _DirectStepGraphs:
    """Two-variant static CUDA Graph selector captured via ``backend.torch_graph_capture_scope``."""

    def __init__(self, env: "FlashMimicDirectEnv", capture_scope: Callable[..., Any]):
        self._sampler = env.world.sampler
        self.normal = env.world._capture(
            lambda: env._direct_step_body(False), capture_scope=capture_scope
        )
        self.refresh = env.world._capture(
            lambda: env._direct_step_body(True), capture_scope=capture_scope
        )

    def replay(self) -> None:
        graph = self.refresh if self._sampler.advance() else self.normal
        graph.replay()


class _StepGraphProxy:
    """Expose ``direct_env.step(direct_env.action_buffer)`` under a ``.replay()`` handle.

    Lets ``FlashSAC.advance(env.world, env.as_step_graph_proxy(), overlap=True)`` route
    every overlapped training step through ``FlashMimicDirectEnv.step()``.
    """

    def __init__(self, env: "FlashMimicDirectEnv"):
        self._env = env

    def replay(self) -> None:
        self._env.step(self._env.action_buffer)


@dataclass
class FlashMimicDirectEnvCfg(EnvCfg):
    """Configuration for ``FlashMimicDirectEnv``."""

    sim_dt: float = 0.005
    ctrl_dt: float = 0.02
    robot: str = "g1_29dof"
    run_config: dict[str, Any] | str | Path | None = None
    motion_ref: torch.Tensor | None = None
    motion_ends: np.ndarray | None = None
    motion_store_dir: str | None = None
    motion_manifest_path: str | None = None
    fast_env: bool = True
    terrain_pack: Any = None
    terrain_box_slots: int = 0
    trim: bool = False
    noslip: bool = False
    seed: int = 42
    mjwarp_nconmax: int | None = None
    mjwarp_njmax: int | None = None
    use_cuda_graph: bool = True
    publish_scalar_reward: bool = True
    finite_validation_mode: str = "deferred"
    finite_validation_interval: int = 1000
    sampler: Any = None
    pre_capture_check: Callable[[Any], None] | None = None


def _resolve_run_config(cfg: FlashMimicDirectEnvCfg) -> dict[str, Any]:
    raw = cfg.run_config
    if raw is None:
        from flashmimic.config import load_config

        name = "t800_default.yaml" if from_cfg(cfg.robot) is T800 else "g1_default.yaml"
        return load_config(name)
    if isinstance(raw, (str, Path)):
        path = Path(raw)
        if path.suffix.lower() in (".yaml", ".yml"):
            from flashmimic.config import load_config

            return load_config(path)
        doc = json.loads(path.read_text(encoding="utf-8"))
    elif isinstance(raw, dict):
        doc = deepcopy(raw)
    else:
        raise TypeError(f"Unsupported run_config type: {type(raw).__name__}")
    return deepcopy(doc["config"] if "config" in doc else doc)


def _resolve_motion_tensors(
    cfg: FlashMimicDirectEnvCfg,
    spec: RobotSpec,
    device: torch.device,
    *,
    run_cfg: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, np.ndarray]:
    from flashmimic.tasks.pinned_motion_table import (
        MOTION_TABLE_STORAGE_CPU_PINNED,
        normalize_motion_table_storage,
    )

    raw_storage = None
    if run_cfg is not None:
        mp_storage = (
            run_cfg.get("env", {})
            .get("commands", {})
            .get("motion", {})
            .get("params", {})
            .get("motion_table_storage")
        )
        fm_storage = (
            run_cfg.get("flashmimic", {}).get("motion_table_storage")
            if isinstance(run_cfg.get("flashmimic"), dict)
            else None
        )
        if mp_storage is not None and fm_storage is not None:
            if normalize_motion_table_storage(mp_storage) != normalize_motion_table_storage(fm_storage):
                raise ValueError(
                    f"Conflicting motion_table_storage: flashmimic={fm_storage!r} vs "
                    f"env.commands.motion.params={mp_storage!r}"
                )
        raw_storage = fm_storage if fm_storage is not None else mp_storage
    storage_mode = normalize_motion_table_storage(raw_storage)
    use_cpu_pinned = storage_mode == MOTION_TABLE_STORAGE_CPU_PINNED and device.type == "cuda"
    ref_device = torch.device("cpu") if use_cpu_pinned else device
    if cfg.motion_ref is not None and cfg.motion_ends is not None:
        raw_ref = cfg.motion_ref
        if raw_ref.device == ref_device and raw_ref.dtype == torch.float32 and raw_ref.is_contiguous():
            ref = raw_ref
        else:
            ref = raw_ref.to(device=ref_device, dtype=torch.float32).contiguous()
        ends = np.asarray(cfg.motion_ends, dtype=np.int64)
    elif cfg.motion_store_dir is not None and cfg.motion_manifest_path is not None:
        # Leave host tables unpinned here; Engine owns in-place cudaHostRegister(Mapped)
        # so no duplicate host allocation or double CUDA registration occurs.
        ref, ends = load_store_tensor(
            cfg.motion_store_dir, cfg.motion_manifest_path, spec=spec, device=ref_device
        )
    else:
        raise ValueError(
            "FlashMimicDirectEnvCfg requires either (motion_ref, motion_ends) "
            "or (motion_store_dir, motion_manifest_path)"
        )
    return ref, ends


class FlashMimicDirectEnv(TorchEnv):
    """Thin zero-overhead UniLab ``TorchEnv`` Direct wrapper over ``TrainingEngine``.

    Inherits ``unilab.base.torch_env.TorchEnv`` and binds zero-copy to an ``unisim``
    ``MjwarpBackend``. Overrides ``step()`` and ``reset()`` to execute the pre-captured
    whole-step CUDA Graph (recorded inside ``backend.torch_graph_capture_scope``) with
    zero CPU-GPU syncs and zero per-step host allocations.
    """

    def __init__(
        self,
        cfg: FlashMimicDirectEnvCfg,
        backend: SimBackend,
        num_envs: int,
        *,
        run_cfg: dict[str, Any],
        ref: torch.Tensor,
        ends: np.ndarray,
        spec: RobotSpec,
        device: torch.device | str = "cuda:0",
    ):
        _require_mj_mjw_version()
        super().__init__(cfg, backend, num_envs, device=device)
        self._bind_tensor_runtime()
        self.spec = spec
        self._run_cfg = deepcopy(run_cfg)
        self._run_cfg["algo"]["num_envs"] = int(num_envs)
        self._run_cfg["algo"]["seed"] = int(cfg.seed)
        self._use_cuda_graph = bool(cfg.use_cuda_graph)
        self._publish_scalar_reward = bool(cfg.publish_scalar_reward)

        handles = _UnisimMjwarpDirectAdapter.native_handles(backend)
        required_fields: list[str] = ["body_mass", "body_inertia", "body_ipos", "geom_friction"]
        if cfg.terrain_pack is not None:
            required_fields.extend(["geom_pos", "geom_quat", "geom_size", "geom_rbound", "geom_aabb"])
        _UnisimMjwarpDirectAdapter.ensure_per_world_model_fields(
            handles.device_model, int(num_envs), tuple(required_fields)
        )

        drive = extract_drive(handles.cpu_model, self._run_cfg["env"]["actions"]["joint_pos"], spec=spec)
        if ref.dtype == torch.float32 and ref.is_contiguous() and (ref.device.type == "cpu" or ref.device == self.device):
            target_ref = ref
        else:
            target_ref = ref.to(dtype=torch.float32).contiguous()
            if target_ref.device.type != "cpu" and target_ref.device != self.device:
                target_ref = target_ref.to(device=self.device)
        self.world = TrainingEngine(
            handles.cpu_model,
            drive,
            target_ref,
            np.asarray(ends, dtype=np.int64),
            self._run_cfg,
            fast_env=bool(cfg.fast_env),
            terrain_pack=cfg.terrain_pack,
            sampler=cfg.sampler,
            spec=spec,
            device_model=handles.device_model,
            device_data=handles.device_data,
            device=self.device,
        )
        self._units_ptr = int(self.world.units.data_ptr())
        self._obs_groups_spec = {"obs": int(self.world.obs_dim), "critic": int(self.world.critic_dim)}
        self._obs_groups = tuple(self._obs_groups_spec.keys())
        self._action_space = gym.spaces.Box(-1.0, 1.0, shape=(self.spec.dof,), dtype=np.float32)

        # Persistent fixed-address state buffers (0 allocations inside step / CUDA Graph).
        self._reward_buf = torch.zeros((num_envs,), dtype=torch.float32, device=self.device)
        self._terminated_buf = torch.zeros((num_envs,), dtype=torch.bool, device=self.device)
        self._not_timeout_buf = torch.ones((num_envs,), dtype=torch.bool, device=self.device)
        self._steps_buf = torch.zeros((num_envs,), dtype=torch.int64, device=self.device)
        self._obs_dict = {"obs": self.world.obs, "critic": self.world.critic}
        self._final_obs_dict = {
            "obs": self.world.terminal_obs,
            "critic": self.world.terminal_critic,
        }
        self._state = TorchEnvState(
            obs=self._obs_dict,
            reward=self._reward_buf,
            terminated=self._terminated_buf,
            truncated=self.world.timeout,
            info={"steps": self._steps_buf, "vec_rewards": self.world.channels},
            final_observation=self._final_obs_dict,
        )

        self._step_graphs: _DirectStepGraphs | None = None
        if cfg.pre_capture_check is not None:
            cfg.pre_capture_check(self.world)
        if (
            float(self._run_cfg.get("env", {}).get("control_delay_prob", 0.0)) > 0.0
            or self._run_cfg.get("env", {}).get("control_delay_ramp") is not None
        ) and getattr(self.world, "delay_prob_t", None) is None:
            raise RuntimeError(
                "Control-delay schedule is active, but world.delay_prob_t is None before CUDA graph capture."
            )
        if self._use_cuda_graph:
            self.capture_step_graphs()

    def capture_step_graphs(self) -> _DirectStepGraphs:
        """Capture static step CUDA graphs after verifying world buffers and sampler state."""
        if self.device.type != "cuda":
            raise ValueError(f"use_cuda_graph=True requires CUDA device, got {self.device}")
        capture_scope = _UnisimMjwarpDirectAdapter.capture_scope(self._backend)
        cur = torch.cuda.current_stream(self.device)
        if cur == torch.cuda.default_stream(self.device):
            cap_stream = torch.cuda.Stream(device=self.device)
            cap_stream.wait_stream(cur)
            with torch.cuda.stream(cap_stream), wp.ScopedStream(wp.stream_from_torch(cap_stream)):
                self._step_graphs = _DirectStepGraphs(self, capture_scope)
            cur.wait_stream(cap_stream)
            torch.cuda.synchronize(self.device)
        else:
            self._step_graphs = _DirectStepGraphs(self, capture_scope)
        self._use_cuda_graph = True
        self.reset()
        return self._step_graphs

    @property
    def obs_groups_spec(self) -> dict[str, int]:
        return dict(self._obs_groups_spec)

    @property
    def obs_groups(self) -> tuple[str, ...]:
        """UniLab-idiomatic ordered observation group names."""
        return self._obs_groups

    @property
    def action_space(self) -> gym.spaces.Box:
        return self._action_space

    @property
    def action_buffer(self) -> torch.Tensor:
        """Persistent device action carrier (``world.units``) for zero-copy policy writes."""
        return self.world.units

    @property
    def step_graphs(self) -> _DirectStepGraphs | None:
        return self._step_graphs

    def as_step_graph_proxy(self) -> _StepGraphProxy:
        """Return a ``.replay()`` handle forwarding through ``self.step(self.action_buffer)``."""
        return _StepGraphProxy(self)

    def _direct_step_body(self, refresh: bool) -> None:
        self.world._training_step(refresh)
        if self._publish_scalar_reward:
            torch.sum(self.world.channels, dim=1, out=self._reward_buf)
            torch.logical_not(self.world.timeout, out=self._not_timeout_buf)
            torch.logical_and(self.world.done, self._not_timeout_buf, out=self._terminated_buf)
            self._steps_buf.add_(1)
            self._steps_buf.masked_fill_(self.world.done, 0)

    def reset(
        self, env_ids: torch.Tensor | None = None
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        # UPSTREAM-PROPOSAL-HOOK(unilab/base/torch_env.py:437-445,889-951):
        # Direct reset bypasses TorchEnv._reset_done_envs host syncs (`done.any()` / `nonzero`).
        if env_ids is None:
            self.world.reset()
            self._reward_buf.zero_()
            self._terminated_buf.zero_()
            self._steps_buf.zero_()
            self.step_counter = 0
            return self._obs_dict, self._state.info

        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device).reshape(-1)
        if ids.numel() == 0:
            return self._obs_dict, self._state.info
        mask = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        mask[ids] = True
        c, f = self.world.sampler.sample(self.num_envs)
        self.world.clip.copy_(torch.where(mask, c, self.world.clip))
        self.world.frame.copy_(torch.where(mask, f, self.world.frame))
        self.world.flags[:, 0].copy_(mask.to(torch.int32))
        self.world.flags[:, 2].zero_()
        self.world.done.copy_(mask)
        self.world.timeout.masked_fill_(mask, False)
        self._terminated_buf.masked_fill_(mask, False)
        self._reward_buf.masked_fill_(mask, 0.0)
        self._steps_buf.masked_fill_(mask, 0)
        if self.world.terrain is not None:
            self.world.terrain.reset_slip_streak(mask)
            self.world.terrain.apply_for_clips(self.world.clip, mask)
        if self.world.fast_env:
            from . import fast_env

            self.world._fast_transition(2)
            self.world._reset_delay(mask)
            import mujoco_warp as mw

            mw.kinematics(self.world.m, self.world.d)
            if self.world.terrain is not None:
                self.world.terrain.update_height_scan(
                    self.world.q, self.world.obs, self.world.obs_rng,
                    seed=self.world.seed, training=int(self.world.train), initial=2, done=mask,
                    write_to_actor_obs=not self.world.actor_blind_terrain,
                )
            wp.launch(
                fast_env.fused_critic_2d,
                (self.world.n, 32),
                inputs=self.world._fe_critic_args + [self.spec.dof, self.world.contacts.num_support, 2],
            )
            if self.world.terrain is not None:
                self.world.terrain.write_critic_terrain(
                    self.world.q, self.world.obs, self.world.critic,
                    self.world.terminal_obs, self.world.terminal_critic, mask, 2,
                    copy_actor_height=not self.world.actor_blind_terrain,
                )
        else:
            import mujoco_warp as mw

            self.world.transition(2)
            self.world._reset_delay(mask)
            mw.kinematics(self.world.m, self.world.d)
            reset_critic = self.world.critic_state(mask)
            self.world.critic.copy_(torch.where(mask[:, None], reset_critic, self.world.critic))
        self.world.done.zero_()
        return self._obs_dict, self._state.info

    def step(self, actions: torch.Tensor) -> TorchEnvState:
        # UPSTREAM-PROPOSAL-HOOK(unilab/base/torch_env.py:447-585):
        # Override TorchEnv.step() directly to bypass _step()'s PhaseTimer syscalls,
        # done.any() / torch.nonzero() host syncs, per-step poll_finite_validation().item(),
        # and extra TorchEnvState allocations.
        if actions.data_ptr() != self._units_ptr:
            self.world.units.copy_(actions)
        if self._step_graphs is not None:
            self._step_graphs.replay()
        else:
            self._direct_step_body(self.world.sampler.advance())
        self.step_counter += 1
        return self._state

    def check(self) -> None:
        """Explicit caller-paced overflow and finite-state verification (no per-step sync)."""
        self.world.check()

    def apply_action(self, actions: torch.Tensor, state: TorchEnvState) -> torch.Tensor:
        """Satisfy ``TorchEnv`` ABC; direct mode decodes inside the fused step graph."""
        if actions.data_ptr() != self._units_ptr:
            self.world.units.copy_(actions)
        self.world._decode()
        self.world._apply_delay()
        return self.world.ctrl

    def update_state(self, state: TorchEnvState) -> TorchEnvState:
        """Satisfy ``TorchEnv`` ABC; direct mode updates ``state`` inside ``step()``."""
        return self._state

    def close(self) -> None:
        self._step_graphs = None
        if hasattr(self.world, "_ext_captures"):
            self.world._ext_captures.clear()
        if hasattr(self.world, "close"):
            self.world.close()
        super().close()


def make_direct_env(
    cfg: FlashMimicDirectEnvCfg,
    *,
    num_envs: int = 1,
    backend_type: str = "mjwarp",
) -> FlashMimicDirectEnv:
    """Construct a ``FlashMimicDirectEnv`` backed by ``unisim`` ``MjwarpBackend``."""
    if backend_type != "mjwarp":
        raise ValueError(f"FlashMimicDirectEnv supports backend_type='mjwarp', got {backend_type!r}")
    _require_mj_mjw_version()
    wp.init()

    run_cfg = _resolve_run_config(cfg)
    spec = from_cfg(cfg.robot or run_cfg)
    slots = int(cfg.terrain_box_slots)
    if cfg.terrain_pack is not None and slots == 0:
        slots = int(cfg.terrain_pack.num_slots)

    raw_xml = (
        Path(cfg.scene.model_file)
        if cfg.scene is not None and cfg.scene.model_file
        else materialize_scene(
            robot=spec.name,
            terrain_box_slots=0,  # prepare_mjcf_xml adds exact terrain slots below
        )
    )
    prepared_xml, spec = _materialize_prepared_mjcf(
        raw_xml,
        run_cfg["env"]["actions"]["joint_pos"],
        trim=cfg.trim,
        noslip=cfg.noslip,
        terrain_box_slots=slots,
        spec=spec,
    )
    scene_cfg = SceneCfg(model_file=str(prepared_xml))
    nconmax = (
        int(cfg.mjwarp_nconmax)
        if cfg.mjwarp_nconmax is not None
        else int(run_cfg["env"].get("mjwarp_nconmax", 96 if cfg.terrain_pack is not None else 64))
    )
    njmax = (
        int(cfg.mjwarp_njmax)
        if cfg.mjwarp_njmax is not None
        else int(run_cfg["env"].get("mjwarp_njmax", 384))
    )
    backend = create_backend(
        "mjwarp",
        scene_cfg,
        int(num_envs),
        float(cfg.sim_dt),
        mjwarp_nconmax=nconmax,
        mjwarp_njmax=njmax,
        mjwarp_validate_tensor_finite=False,
        mjwarp_defer_tensor_validation=True,
        mjwarp_overflow_check_interval=0,
        mjwarp_skip_intermediate_sensors=False,
    )
    try:
        device = torch.device("cuda", torch.cuda.current_device())
        ref, ends = _resolve_motion_tensors(cfg, spec, device, run_cfg=run_cfg)
        return FlashMimicDirectEnv(
            cfg,
            backend,
            int(num_envs),
            run_cfg=run_cfg,
            ref=ref,
            ends=ends,
            spec=spec,
            device=device,
        )
    except Exception:
        if hasattr(backend, "close"):
            backend.close()
        raise


def register_direct_tasks() -> None:
    """Idempotently register FlashMimic Direct tasks in ``unilab.base.registry``."""
    for name, robot_name in (
        (DIRECT_G1_TASK_NAME, G1.name),
        (DIRECT_T800_TASK_NAME, T800.name),
    ):
        if not registry.contains(name):
            registry.register_env_config(
                name,
                lambda r=robot_name: FlashMimicDirectEnvCfg(robot=r),
            )
            registry.register_env(name, make_direct_env, sim_backend="mjwarp")


register_direct_tasks()
