"""Opt-in GPU Native Replay Verification bridge for ``async_cpu_to``.

Connects ``SingleProcessFlashSACRunner`` (live MJWarp 4.1.0 + Full DR + 2043D CSH +
4-channel Vector-C51 + ``StepGraph`` / ``ObsGraph`` / Learner CUDA Graph) to
``AsyncCpuToPool`` and ``PriorRing`` with:

- ZERO GPU blocking on CPU TO workers;
- ZERO extra ``cudaStreamSynchronize`` calls (uses pinned async D2H/H2D + non-blocking
  ``cuda.Event.query()`` state machines for both snapshot harvesting and GPU-DR
  replay verification verdicts);
- ZERO CUDA Graph recaptures (all replay-slot state injections mutate fixed-address
  device buffers in place without changing tensor ``data_ptr()`` or circular-buffer
  host pointers);
- Lockstep batched contiguous replay lanes (``to_sl`` + ``pi_sl``) so every per-step
  staging op is a contiguous GPU copy with zero scatter kernels and minimal host time;
- 100% race-free 2-stream overlap (all ``PriorRing`` writes happen on ``env_stream``
  strictly after ``env_stream.wait_event(ev_learner_done)`` and before the next
  iteration's ``ev_act_ready``).
"""

from __future__ import annotations

import copy
from collections import deque
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import torch

from flashmimic.tasks.constants import TRACKED_BODY_ORDER

from .adapter import TaskStateSnapshot
from .config import AsyncCpuToConfig
from .g1_tracking_adapter import (
    G1ActionDecoderParams,
    REF_PACKET_WIDTH,
    SLICE_ACTIONS,
    SLICE_BASE_ANG_VEL,
    SLICE_GRAVITY_DIR,
    SLICE_JOINT_POS,
    SLICE_JOINT_VEL,
    SLICE_ROOT_ROTATION,
    SUPERMIMIC_GOAL_FRAMES,
    make_g1_policy_runner,
    make_g1_tracking_adapter,
)
from .pool import AsyncCpuToPool, WinningTrajectory
from .prior_ring import PriorRing

_ACTOR_HISTORY_SLICES: tuple[tuple[str, slice, int], ...] = (
    ("base_ang_vel", SLICE_BASE_ANG_VEL, 3),
    ("joint_pos", SLICE_JOINT_POS, 29),
    ("joint_vel", SLICE_JOINT_VEL, 29),
    ("actions", SLICE_ACTIONS, 29),
    ("gravity_dir", SLICE_GRAVITY_DIR, 3),
    ("root_rotation", SLICE_ROOT_ROTATION, 6),
)


def extract_cpu_policy_weights(learner: Any) -> dict[str, Any]:
    """Snapshot live ``learner.actor`` + ``obs_normalizer`` into lightweight CPU NumPy arrays."""
    actor_sd = {
        k: v.detach().to(device="cpu", dtype=torch.float32).numpy().copy()
        for k, v in learner.actor.state_dict().items()
    }
    payload: dict[str, Any] = {"actor": actor_sd}
    norm = getattr(learner, "obs_normalizer", None)
    if norm is not None and hasattr(norm, "_mean"):
        mean = norm._mean.detach().to(device="cpu", dtype=torch.float32).numpy().copy()
        if hasattr(norm, "_std"):
            std = norm._std.detach().to(device="cpu", dtype=torch.float32).numpy().copy()
        elif hasattr(norm, "_var"):
            std = np.sqrt(
                np.maximum(norm._var.detach().to(device="cpu", dtype=torch.float32).numpy(), 0.0)
            )
        else:
            std = np.ones_like(mean)
        payload["obs_mean"] = mean
        payload["obs_std"] = std
        payload["obs_eps"] = float(getattr(norm, "eps", 1e-2))
    return payload


class AsyncCpuToGpuBridge:
    """Zero-sync lockstep-batched GPU bridge for snapshotting, GPU-DR replay, and ``PriorRing``."""

    def __init__(
        self,
        *,
        cfg: AsyncCpuToConfig,
        env: Any,
        learner: Any,
        replay_buffer: Any,
        full_cfg: Mapping[str, Any],
        device: torch.device,
        batch_size: int,
        updates_per_step: int,
        replay_batch_transform: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]] | None = None,
        seed: int = 42,
    ) -> None:
        if not cfg.enabled:
            raise ValueError("AsyncCpuToGpuBridge requires cfg.enabled=True")
        self.cfg = cfg
        self.env = env
        self.learner = learner
        self.replay_buffer = replay_buffer
        self.device = torch.device(device)
        self._is_cuda = self.device.type == "cuda"
        self.batch_size = int(batch_size)
        self.updates_per_step = int(updates_per_step)
        self._replay_batch_transform = replay_batch_transform
        self.num_envs = int(env.num_envs)
        self.obs_dim = int(replay_buffer._obs_dim)
        self.action_dim = int(replay_buffer._action_dim)
        self.critic_dim = int(replay_buffer._critic_dim)
        self.vec_reward_dim = int(replay_buffer._vec_reward_dim)
        self.horizon = int(cfg.solver.horizon_steps)

        # 1. Allocate independent static GPU PriorRing
        self.prior_ring = PriorRing(
            capacity=cfg.prior_capacity,
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            critic_dim=self.critic_dim,
            n_step=int(replay_buffer.n_step),
            vec_reward_dim=self.vec_reward_dim,
            storage_dtype=replay_buffer._storage_dtype,
            device=self.device,
            seed=int(seed) + 91103,
        )

        # 2. Resolve env internals for zero-recapture in-place state reads/writes
        self._env_raw = getattr(env, "unwrapped", env)
        self._backend = getattr(self._env_raw, "backend", None) or getattr(env, "backend", None)
        self._command = self._env_raw.command_manager.get_term("motion")
        self._qpos_view: torch.Tensor = self._backend._stable_tensor_field_view("qpos")
        self._qvel_view: torch.Tensor = self._backend._stable_tensor_field_view("qvel")
        self._nq = int(self._qpos_view.shape[1])
        self._nv = int(self._qvel_view.shape[1])

        # 3. Partition contiguous replay slots (last R envs):
        #    [replay_start .. replay_start + L)       -> TO replay envs (contiguous view!)
        #    [replay_start + L .. replay_start + 2*L) -> paired Pi baseline envs (contiguous view!)
        max_replay = max(0, self.num_envs // 2)
        eff_slots = min(int(cfg.replay_env_slots), max_replay)
        if cfg.paired_gpu_baseline:
            eff_slots = (eff_slots // 2) * 2
        self.replay_env_slots = eff_slots
        self.paired_gpu_baseline = bool(cfg.paired_gpu_baseline and eff_slots >= 2)
        self.num_lanes = (eff_slots // 2) if self.paired_gpu_baseline else eff_slots
        self._replay_start_env = self.num_envs - self.replay_env_slots
        self._to_sl = slice(self._replay_start_env, self._replay_start_env + self.num_lanes)
        self._pi_sl = slice(
            self._replay_start_env + self.num_lanes,
            self._replay_start_env + self.replay_env_slots,
        )
        self._all_replay_sl = slice(self._replay_start_env, self.num_envs)

        # Pre-allocated (H, L, ...) contiguous staging buffers for lockstep batched replay!
        l_cap = max(self.num_lanes, 1)
        self._lane_actions = torch.zeros(
            (self.horizon, l_cap, self.action_dim), dtype=torch.float32, device=self.device
        )
        self._lane_active_mask = torch.zeros((l_cap, 1), dtype=torch.bool, device=self.device)
        self._gpu_to_alive = torch.zeros((l_cap,), dtype=torch.bool, device=self.device)
        self._gpu_to_surv = torch.zeros((l_cap,), dtype=torch.int32, device=self.device)
        self._gpu_to_ret = torch.zeros((l_cap,), dtype=torch.float32, device=self.device)
        self._gpu_pi_alive = torch.zeros((l_cap,), dtype=torch.bool, device=self.device)
        self._gpu_pi_surv = torch.zeros((l_cap,), dtype=torch.int32, device=self.device)
        self._gpu_pi_ret = torch.zeros((l_cap,), dtype=torch.float32, device=self.device)
        self._zeros_lane_f32 = torch.zeros((l_cap,), dtype=torch.float32, device=self.device)
        self._ones_replay_f32 = torch.ones(
            (max(self.replay_env_slots, 1),), dtype=torch.float32, device=self.device
        )
        self._main_dones_buf = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
        self._main_timeout_buf = torch.zeros(
            (self.num_envs,), dtype=torch.float32, device=self.device
        )
        env_origins = getattr(self._command, "_env_origins", None)
        self._has_nonzero_origins = bool(
            isinstance(env_origins, torch.Tensor) and float(env_origins.abs().max().item()) > 0.0
        )
        self._stage_dtype = self.prior_ring._storage_dtype

        # Single compact (4, l_cap) verdict buffer for 1-shot pinned D2H per batch
        self._gpu_verdict_pack = torch.zeros((4, l_cap), dtype=torch.float32, device=self.device)
        self._host_verdict_pack = torch.zeros(
            (4, l_cap), dtype=torch.float32, pin_memory=self._is_cuda
        )
        self._verdict_event: torch.cuda.Event | None = (
            torch.cuda.Event() if self._is_cuda else None
        )

        # Contiguous (H, L, ...) staging in PriorRing storage_dtype (FP16) for minimal bandwidth!
        self._stage_obs = torch.zeros(
            (self.horizon, l_cap, self.obs_dim), dtype=self._stage_dtype, device=self.device
        )
        self._stage_nobs = torch.zeros(
            (self.horizon, l_cap, self.obs_dim), dtype=self._stage_dtype, device=self.device
        )
        self._stage_act = torch.zeros(
            (self.horizon, l_cap, self.action_dim), dtype=self._stage_dtype, device=self.device
        )
        self._stage_rew = torch.zeros(
            (self.horizon, l_cap), dtype=torch.float32, device=self.device
        )
        self._stage_done = torch.zeros(
            (self.horizon, l_cap), dtype=torch.float32, device=self.device
        )
        self._stage_trunc = torch.zeros(
            (self.horizon, l_cap), dtype=torch.float32, device=self.device
        )
        self._stage_crit: torch.Tensor | None = (
            torch.zeros(
                (self.horizon, l_cap, self.critic_dim), dtype=self._stage_dtype, device=self.device
            )
            if self.critic_dim > 0
            else None
        )
        self._stage_ncrit: torch.Tensor | None = (
            torch.zeros(
                (self.horizon, l_cap, self.critic_dim), dtype=self._stage_dtype, device=self.device
            )
            if self.critic_dim > 0
            else None
        )
        self._stage_vec_rew: torch.Tensor | None = (
            torch.zeros(
                (self.horizon, l_cap, self.vec_reward_dim), dtype=torch.float32, device=self.device
            )
            if self.vec_reward_dim > 0
            else None
        )

        # Pinned H2D staging buffers for 1-shot batched lane injection (0 pageable H2D sync!)
        self._pin_inj_qpos = torch.zeros((l_cap, self._nq), dtype=torch.float32, pin_memory=self._is_cuda)
        self._pin_inj_qvel = torch.zeros((l_cap, self._nv), dtype=torch.float32, pin_memory=self._is_cuda)
        self._pin_inj_obs = torch.zeros((l_cap, self.obs_dim), dtype=torch.float32, pin_memory=self._is_cuda)
        self._pin_inj_act = torch.zeros(
            (self.horizon, l_cap, self.action_dim), dtype=torch.float32, pin_memory=self._is_cuda
        )
        self._pin_inj_frames = torch.zeros((l_cap,), dtype=torch.int64, pin_memory=self._is_cuda)
        self._pin_inj_ends = torch.zeros((l_cap,), dtype=torch.int64, pin_memory=self._is_cuda)
        self._dev_inj_qpos = torch.zeros((l_cap, self._nq), dtype=torch.float32, device=self.device)
        self._dev_inj_qvel = torch.zeros((l_cap, self._nv), dtype=torch.float32, device=self.device)
        self._dev_inj_obs = torch.zeros((l_cap, self.obs_dim), dtype=torch.float32, device=self.device)
        self._dev_inj_frames = torch.zeros((l_cap,), dtype=torch.int64, device=self.device)
        self._dev_inj_ends = torch.zeros((l_cap,), dtype=torch.int64, device=self.device)

        # Lockstep batch state machine: "idle" | "replaying" | "verdict_pending"
        self._batch_state = "idle"
        self._batch_step = 0
        self._batch_horizon = 0
        self._batch_active_count = 0
        self._batch_wins: list[WinningTrajectory] = []
        self._batch_clip_rem: list[int] = []
        self._pending_wins: deque[WinningTrajectory] = deque(
            maxlen=max(16, self.num_lanes * 2)
        )
        self._ring_order_cache: dict[tuple[int, int], torch.Tensor] = {}

        # 4. Monitored pre-failure snapshot history ring (first M non-replay envs)
        self._mon_count = min(int(cfg.monitored_envs), max(1, self._replay_start_env))
        self._mon_ring_len = int(cfg.pre_failure_lead_steps) + 2
        self._mon_cursor = 0
        self._mon_qpos = torch.zeros(
            (self._mon_ring_len, self._mon_count, self._nq), dtype=torch.float32, device=self.device
        )
        self._mon_qvel = torch.zeros(
            (self._mon_ring_len, self._mon_count, self._nv), dtype=torch.float32, device=self.device
        )
        self._mon_frame = torch.zeros(
            (self._mon_ring_len, self._mon_count), dtype=torch.int64, device=self.device
        )
        self._mon_clip_end = torch.zeros(
            (self._mon_ring_len, self._mon_count), dtype=torch.int64, device=self.device
        )
        self._mon_obs = torch.zeros(
            (self._mon_ring_len, self._mon_count, self.obs_dim),
            dtype=torch.float32,
            device=self.device,
        )
        self._mon_age = torch.zeros((self._mon_count,), dtype=torch.int32, device=self.device)
        self._mon_lead_t = torch.full(
            (self._mon_count,), int(cfg.pre_failure_lead_steps), dtype=torch.int32, device=self.device
        )
        self._mon_zeros_age = torch.zeros((self._mon_count,), dtype=torch.int32, device=self.device)
        self._mon_failed_flag = torch.zeros((self._mon_count,), dtype=torch.bool, device=self.device)
        self._mon_fail_slot = torch.zeros((self._mon_count,), dtype=torch.int64, device=self.device)

        # Pinned async D2H/H2D buffers for 0-sync snapshot harvesting (2-stage state machine)
        k_sub = int(cfg.max_submit_per_poll)
        self._pin_harv_rows = torch.zeros((k_sub,), dtype=torch.int64, pin_memory=self._is_cuda)
        self._pin_harv_slots = torch.zeros((k_sub,), dtype=torch.int64, pin_memory=self._is_cuda)
        self._dev_harv_rows = torch.zeros((k_sub,), dtype=torch.int64, device=self.device)
        self._dev_harv_slots = torch.zeros((k_sub,), dtype=torch.int64, device=self.device)
        self._host_failed_flag = torch.zeros(
            (self._mon_count,), dtype=torch.bool, pin_memory=self._is_cuda
        )
        self._host_fail_slot = torch.zeros(
            (self._mon_count,), dtype=torch.int64, pin_memory=self._is_cuda
        )
        self._host_snap_qpos = torch.zeros((k_sub, self._nq), dtype=torch.float32, pin_memory=self._is_cuda)
        self._host_snap_qvel = torch.zeros((k_sub, self._nv), dtype=torch.float32, pin_memory=self._is_cuda)
        self._host_snap_frame = torch.zeros((k_sub,), dtype=torch.int64, pin_memory=self._is_cuda)
        self._host_snap_end = torch.zeros((k_sub,), dtype=torch.int64, pin_memory=self._is_cuda)
        self._host_snap_obs = torch.zeros(
            (k_sub, self.obs_dim), dtype=torch.float32, pin_memory=self._is_cuda
        )
        # Self-contained reference-window slicing: pack (H + 12) frames (~30 KB) into each
        # snapshot so 16 spawned CPU workers need ZERO manifest/mmap/corpus RAM (critical for
        # 45+ GB BONES-129k on 200 GiB nodes) and ZERO disk I/O contention.
        motion_table = getattr(self._command, "_motion_features", None)
        body_names = tuple(getattr(self._command.cfg, "body_names", ()))
        if (
            isinstance(motion_table, torch.Tensor)
            and motion_table.ndim == 2
            and int(motion_table.shape[1]) == REF_PACKET_WIDTH
            and body_names == TRACKED_BODY_ORDER
        ):
            self._self_contained_ref = True
            self._ref_win_len = int(self.horizon) + int(SUPERMIMIC_GOAL_FRAMES) + 2
            self._motion_table_on_cpu = motion_table.device.type == "cpu"
            self._ref_win_offsets_np = np.arange(self._ref_win_len, dtype=np.int64)
            self._ref_win_offsets_gpu: torch.Tensor | None = (
                None
                if self._motion_table_on_cpu
                else torch.arange(self._ref_win_len, dtype=torch.int64, device=self.device)
            )
            self._host_snap_ref_packets: torch.Tensor | None = (
                None
                if self._motion_table_on_cpu
                else torch.zeros(
                    (k_sub, self._ref_win_len, REF_PACKET_WIDTH),
                    dtype=torch.float32,
                    pin_memory=self._is_cuda,
                )
            )
            self._ref_fps = int(getattr(self._command.motion, "fps", 50))
        else:
            self._self_contained_ref = False
            self._ref_win_len = 0
            self._motion_table_on_cpu = False
            self._ref_win_offsets_np = np.zeros((0,), dtype=np.int64)
            self._ref_win_offsets_gpu = None
            self._host_snap_ref_packets = None
            self._ref_fps = 50

        self._harvest_stage = "idle"  # "idle" | "flag_copy" | "snap_copy"
        self._harvest_count = 0
        self._harvest_iter = 0
        self._harvest_rows_list: list[int] = []
        self._harvest_event: torch.cuda.Event | None = (
            torch.cuda.Event() if self._is_cuda else None
        )

        # 5. Spawn pinned non-blocking CPU TO worker pool
        try:
            from omegaconf import DictConfig as _DictConfig, OmegaConf as _OmegaConf

            plain_cfg: Mapping[str, Any] = (
                _OmegaConf.to_container(full_cfg, resolve=True)
                if isinstance(full_cfg, _DictConfig)
                else full_cfg
            )
        except ImportError:  # pragma: no cover
            plain_cfg = full_cfg

        motion_params = plain_cfg["env"]["commands"]["motion"]["params"]
        manifest_path = None if self._self_contained_ref else str(motion_params["motion_file"])
        mmap_sidecar = None if self._self_contained_ref else motion_params.get("global_mmap_sidecar")
        scene_xml_path = str(self._backend.get_scene_model_file())
        decoder_params = G1ActionDecoderParams.from_config(plain_cfg)

        actor_cfg = plain_cfg["algo"]["algo_params"].get("actor_config") or {}
        actor_semantics = {
            "builder": str(actor_cfg.get("builder", "flashmimic.algorithms.actors:build_resrms_actor")),
            "kwargs": copy.deepcopy(dict(actor_cfg.get("kwargs") or {})),
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
        }
        init_weights = extract_cpu_policy_weights(learner)
        obs_eps = float(plain_cfg.get("algo", {}).get("obs_norm_eps", 1e-2))

        self.pool = AsyncCpuToPool(
            adapter_factory=make_g1_tracking_adapter,
            adapter_kwargs={
                "manifest_path": manifest_path,
                "mmap_sidecar": mmap_sidecar,
                "scene_xml_path": scene_xml_path,
                "decoder_params": decoder_params,
                "substeps": int(round(float(self._env_raw.cfg.ctrl_dt) / float(self._env_raw.cfg.sim_dt))),
                "termination_protocol": "supermimic",
                "cache_max_clips": 128,
            },
            policy_factory=make_g1_policy_runner,
            policy_kwargs={
                "actor_semantics": actor_semantics,
                "initial_weights": init_weights,
                "obs_norm_eps": obs_eps,
            },
            solver_cfg=cfg.solver,
            num_workers=cfg.num_workers,
            worker_cpu_ids=cfg.worker_cpu_ids,
            reserve_main_cpus=cfg.reserve_main_cpus,
            task_queue_capacity=cfg.task_queue_capacity,
            result_queue_capacity=cfg.result_queue_capacity,
            transient_payload_keys=("ref_packets",) if self._self_contained_ref else (),
            start_immediately=True,
        )

        # Telemetry counters
        self.snapshots_harvested = 0
        self.gpu_verifications_attempted = 0
        self.gpu_verifications_passed = 0
        self.gpu_verifications_failed = 0
        self.weight_syncs = 0
        self._last_prior_per_update = 0
        self._snap_seq = 0
        # Cached buffers for zero-alloc fused C51-PER priority protection on learner_stream
        self._per_protect_key: tuple[int, int, int, torch.dtype] | None = None
        self._per_protect_mask: torch.Tensor | None = None
        self._per_existing_buf: torch.Tensor | None = None
        self._per_protected_buf: torch.Tensor | None = None
        self._per_zero_buf: torch.Tensor | None = None

    def _ring_order_tensor(self, pointer: int, max_len: int) -> torch.Tensor:
        key = (int(pointer), int(max_len))
        t = self._ring_order_cache.get(key)
        if t is None:
            start = (int(pointer) + 1) % int(max_len)
            order = [(start + k) % int(max_len) for k in range(int(max_len))]
            t = torch.tensor(order, dtype=torch.long, device=self.device)
            self._ring_order_cache[key] = t
        return t

    # ------------------------------------------------------------------
    # Batched Zero-Recapture In-Place Replay Lane Injection (1x / H steps)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _launch_replay_batch(
        self,
        wins: list[WinningTrajectory],
        obs_t: torch.Tensor,
        prev_dones_t: torch.Tensor,
    ) -> None:
        """Inject ``k <= num_lanes`` CPU winners into contiguous replay slices in ONE batched call."""
        k = len(wins)
        max_h = 0
        self._batch_clip_rem = []
        self._pin_inj_act.zero_()
        has_all_obs = True
        for i, win in enumerate(wins):
            h_i = min(int(win.action_seq.shape[0]), self.horizon)
            max_h = max(max_h, h_i)
            self._pin_inj_act[:h_i, i].copy_(
                torch.from_numpy(np.ascontiguousarray(win.action_seq[:h_i], dtype=np.float32))
            )
            p = win.snapshot.state_payload
            self._pin_inj_qpos[i].copy_(
                torch.from_numpy(np.asarray(p["qpos"], dtype=np.float32).reshape(self._nq))
            )
            self._pin_inj_qvel[i].copy_(
                torch.from_numpy(np.asarray(p["qvel"], dtype=np.float32).reshape(self._nv))
            )
            gf = int(p.get("global_frame", 0))
            ge = int(p.get("clip_end_frame", gf + h_i))
            self._pin_inj_frames[i] = gf
            self._pin_inj_ends[i] = ge
            self._batch_clip_rem.append(max(1, ge - gf))
            if win.snapshot.obs is not None and win.snapshot.obs.size == self.obs_dim:
                self._pin_inj_obs[i].copy_(
                    torch.from_numpy(np.asarray(win.snapshot.obs, dtype=np.float32).reshape(self.obs_dim))
                )
            else:
                has_all_obs = False

        # Single async pinned H2D DMA burst (ZERO pageable sync!)
        self._lane_actions[:max_h, :k].copy_(
            self._pin_inj_act[:max_h, :k], non_blocking=self._is_cuda
        )
        self._dev_inj_qpos[:k].copy_(self._pin_inj_qpos[:k], non_blocking=self._is_cuda)
        self._dev_inj_qvel[:k].copy_(self._pin_inj_qvel[:k], non_blocking=self._is_cuda)
        self._dev_inj_frames[:k].copy_(self._pin_inj_frames[:k], non_blocking=self._is_cuda)
        self._dev_inj_ends[:k].copy_(self._pin_inj_ends[:k], non_blocking=self._is_cuda)
        if has_all_obs:
            self._dev_inj_obs[:k].copy_(self._pin_inj_obs[:k], non_blocking=self._is_cuda)

        # Contiguous slices for TO envs and optional paired Pi baseline envs
        to_k_sl = slice(self._replay_start_env, self._replay_start_env + k)
        target_slices = [to_k_sl]
        if self.paired_gpu_baseline:
            pi_k_sl = slice(
                self._replay_start_env + self.num_lanes,
                self._replay_start_env + self.num_lanes + k,
            )
            target_slices.append(pi_k_sl)

        cmd = self._command
        env_origins = getattr(cmd, "_env_origins", None)
        ep_len_buf = getattr(self._env_raw, "episode_length_buf", None)
        frames_k = self._dev_inj_frames[:k]
        ends_k = self._dev_inj_ends[:k]
        packet = cmd._motion_packet(frames_k)
        num_joints = int(cmd.motion.num_joints)
        num_bodies = len(cmd.cfg.body_names)
        joint_end = num_joints
        vel_end = num_joints * 2
        body_end = vel_end + num_bodies * 3
        quat_end = body_end + num_bodies * 4
        lin_end = quat_end + num_bodies * 3
        ang_end = lin_end + num_bodies * 3
        md = cmd._motion_data
        bp_k = packet[:, vel_end:body_end].view(k, num_bodies, 3)
        bq_k = packet[:, body_end:quat_end].view(k, num_bodies, 4)
        bl_k = packet[:, quat_end:lin_end].view(k, num_bodies, 3)
        ba_k = packet[:, lin_end:ang_end].view(k, num_bodies, 3)

        state_obs = self._env_raw.state.obs.get("obs") if self._env_raw.state is not None else None
        actor_hist = getattr(
            self._env_raw.observation_manager, "_group_obs_term_history_buffer", {}
        ).get("actor", {})
        am = getattr(self._env_raw, "action_manager", None)

        for sl in target_slices:
            self._qpos_view[sl].copy_(self._dev_inj_qpos[:k])
            if self._has_nonzero_origins and isinstance(env_origins, torch.Tensor):
                self._qpos_view[sl, :3].add_(env_origins[sl])
            self._qvel_view[sl].copy_(self._dev_inj_qvel[:k])
            if isinstance(ep_len_buf, torch.Tensor):
                ep_len_buf[sl].zero_()
            cmd.time_steps[sl].copy_(frames_k.to(cmd.time_steps.dtype))
            cmd.current_clip_end_frames[sl].copy_(ends_k.to(cmd.current_clip_end_frames.dtype))
            md.joint_pos[sl].copy_(packet[:, :joint_end])
            md.joint_vel[sl].copy_(packet[:, joint_end:vel_end])
            md.body_pos_w[sl].copy_(bp_k)
            md.body_quat_w[sl].copy_(bq_k)
            md.body_lin_vel_w[sl].copy_(bl_k)
            md.body_ang_vel_w[sl].copy_(ba_k)
            cmd._body_pos_w[sl].copy_(bp_k + cmd._env_origins[sl, None, :])
            cmd._command[sl].copy_(packet[:, :vel_end])
            cmd.running_ref_root_height[sl].copy_(cmd._body_pos_w[sl, cmd.anchor_body_idx, 2])
            if has_all_obs:
                obs_k = self._dev_inj_obs[:k]
                obs_t[sl].copy_(obs_k)
                if isinstance(state_obs, torch.Tensor) and state_obs is not obs_t:
                    state_obs[sl].copy_(obs_k)
                for term_name, t_sl, dim in _ACTOR_HISTORY_SLICES:
                    buf = actor_hist.get(term_name)
                    if buf is None or getattr(buf, "_buffer", None) is None or int(buf._max_len) != 10:
                        continue
                    # hist_k: (k, 10, dim) -> (10, k, dim) written directly into contiguous slice sl!
                    hist_k = obs_k[:, t_sl].view(k, 10, dim).transpose(0, 1)
                    ring_idx = self._ring_order_tensor(int(buf._pointer), 10)
                    buf._buffer[ring_idx, sl, :] = hist_k
                    if getattr(buf, "_num_pushes", None) is not None:
                        buf._num_pushes[sl].fill_(10)
                if am is not None:
                    act_hist_k = obs_k[:, SLICE_ACTIONS].view(k, 10, 29)
                    if isinstance(getattr(am, "_action", None), torch.Tensor):
                        am._action[sl].copy_(act_hist_k[:, -1, :])
                    if isinstance(getattr(am, "_prev_action", None), torch.Tensor):
                        am._prev_action[sl].copy_(act_hist_k[:, -2, :])
            prev_dones_t[sl].fill_(1.0)

        if hasattr(self._backend, "_host_cache_stale"):
            self._backend._host_cache_stale = True

        self._lane_active_mask.zero_()
        self._lane_active_mask[:k].fill_(True)
        self._gpu_to_alive.zero_()
        self._gpu_to_alive[:k].fill_(True)
        self._gpu_to_surv.zero_()
        self._gpu_to_ret.zero_()
        if self.paired_gpu_baseline:
            self._gpu_pi_alive.zero_()
            self._gpu_pi_alive[:k].fill_(True)
            self._gpu_pi_surv.zero_()
            self._gpu_pi_ret.zero_()

        self._batch_state = "replaying"
        self._batch_step = 0
        self._batch_horizon = max_h
        self._batch_active_count = k
        self._batch_wins = wins

    # ------------------------------------------------------------------
    # Per-Step Zero-Sync Hooks for SingleProcessFlashSACRunner
    # ------------------------------------------------------------------

    @torch.no_grad()
    def maybe_launch_replay_batch(
        self,
        *,
        iteration: int,
        obs_t: torch.Tensor,
        prev_dones_t: torch.Tensor,
    ) -> None:
        """Fast pre-infer check: launches a new replay batch ONLY when lanes are idle (0 ops 19/20 steps)."""
        warmup = int(self.cfg.warmup_steps)
        mixing_done = self.cfg.is_mixing_finished(iteration)
        if iteration < warmup or mixing_done:
            if self._pending_wins:
                self._pending_wins.clear()
            return

        # Low-frequency async policy weight sync (immediate sync at warmup exit so first solves
        # use the warmed-up policy; or early iter-250 sync when warmup_steps == 0).
        should_sync = (
            (warmup > 0 and iteration == warmup)
            or (iteration > 0 and iteration % self.cfg.weight_sync_interval == 0)
            or (warmup == 0 and iteration == 250 and self.cfg.weight_sync_interval > 250)
        )
        if should_sync:
            self.pool.try_update_policy_weights(extract_cpu_policy_weights(self.learner))
            self.weight_syncs += 1

        if self.num_lanes > 0 and self._batch_state == "idle":
            wins = self.pool.poll_winning_sequences(
                max_items=max(self.num_lanes * 2, self.cfg.result_queue_capacity)
            )
            for w in wins:
                if int(w.action_seq.shape[0]) >= 2:
                    self._pending_wins.append(w)

            if self._pending_wins:
                batch_wins: list[WinningTrajectory] = []
                while self._pending_wins and len(batch_wins) < self.num_lanes:
                    # Prefer freshest rescues so paired GPU baseline matches worker policy version
                    batch_wins.append(self._pending_wins.pop())
                if batch_wins:
                    self._launch_replay_batch(batch_wins, obs_t, prev_dones_t)

    @torch.no_grad()
    def record_monitored_pre_step(self, *, obs_t: torch.Tensor) -> None:
        """Record monitored pre-step states into GPU history ring (overlapped with learner_stream)."""
        m = self._mon_count
        c = self._mon_cursor
        self._mon_qpos[c].copy_(self._qpos_view[:m])
        if self._has_nonzero_origins:
            self._mon_qpos[c, :, :3].sub_(self._command._env_origins[:m])
        self._mon_qvel[c].copy_(self._qvel_view[:m])
        self._mon_frame[c].copy_(self._command.time_steps[:m])
        self._mon_clip_end[c].copy_(self._command.current_clip_end_frames[:m])
        self._mon_obs[c].copy_(obs_t[:m])

    @torch.no_grad()
    def before_infer_and_step(
        self,
        *,
        iteration: int,
        obs_t: torch.Tensor,
        prev_dones_t: torch.Tensor,
    ) -> None:
        """Combined pre-infer + monitor hook (for sequential/non-overlap paths)."""
        self.record_monitored_pre_step(obs_t=obs_t)
        self.maybe_launch_replay_batch(
            iteration=iteration, obs_t=obs_t, prev_dones_t=prev_dones_t
        )

    @torch.no_grad()
    def override_replay_actions(self, actions: torch.Tensor) -> None:
        """Overwrite contiguous TO replay slice in place (1 fused GPU op, 0 sync)."""
        if self._batch_state != "replaying":
            return
        step = self._batch_step
        to_view = actions[self._to_sl]
        torch.where(
            self._lane_active_mask[: self.num_lanes],
            self._lane_actions[step, : self.num_lanes],
            to_view,
            out=to_view,
        )

    @torch.no_grad()
    def after_env_step_before_main_push(
        self,
        *,
        obs_t: torch.Tensor,
        critic_t: torch.Tensor | None,
        actions: torch.Tensor,
        rewards_t: torch.Tensor,
        next_obs_t: torch.Tensor,
        next_critic_t: torch.Tensor | None,
        terminated_t: torch.Tensor,
        truncated_t: torch.Tensor,
        combined_dones_t: torch.Tensor,
        timeout_bootstrap_t: torch.Tensor,
        terminal_obs_t: torch.Tensor | None,
        terminal_critic_t: torch.Tensor | None,
        vec_rewards_t: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stage lockstep GPU-DR transitions via contiguous copies (0 scatter, 0 sync!)."""
        # 1. Update monitored early-failure tracker (pure GPU ops, 0 allocs)
        m = self._mon_count
        mon_term = terminated_t[:m] & (~truncated_t[:m])
        mon_done = combined_dones_t[:m] > 0.5
        eff_lead = torch.minimum(self._mon_age, self._mon_lead_t)
        fail_slot = torch.remainder(self._mon_cursor - eff_lead.long(), self._mon_ring_len)
        new_fail = mon_term & (~self._mon_failed_flag)
        self._mon_fail_slot.copy_(torch.where(new_fail, fail_slot, self._mon_fail_slot))
        self._mon_failed_flag.logical_or_(new_fail)
        self._mon_age.copy_(torch.where(mon_done, self._mon_zeros_age, self._mon_age + 1))
        self._mon_cursor = (self._mon_cursor + 1) % self._mon_ring_len

        if self._batch_state != "replaying":
            return combined_dones_t, timeout_bootstrap_t

        # 2. Contiguous slice copies into (H, L, ...) FP16 staging (skip step 0 since commit uses [1:to_s])
        step = self._batch_step
        l_n = self.num_lanes
        to_sl = self._to_sl

        to_rew = rewards_t[to_sl]
        to_done = combined_dones_t[to_sl]
        to_done_b = to_done > 0.5

        if step >= 1:
            self._stage_obs[step, :l_n].copy_(obs_t[to_sl])
            if terminal_obs_t is not None:
                self._stage_nobs[step, :l_n].copy_(
                    torch.where(to_done_b.unsqueeze(-1), terminal_obs_t[to_sl], next_obs_t[to_sl])
                )
            else:
                self._stage_nobs[step, :l_n].copy_(next_obs_t[to_sl])
            self._stage_act[step, :l_n].copy_(actions[to_sl])
            self._stage_rew[step, :l_n].copy_(to_rew)
            self._stage_done[step, :l_n].copy_(to_done)
            self._stage_trunc[step, :l_n].copy_(timeout_bootstrap_t[to_sl])
            if self._stage_crit is not None and critic_t is not None and next_critic_t is not None:
                self._stage_crit[step, :l_n].copy_(critic_t[to_sl])
                if terminal_critic_t is not None:
                    self._stage_ncrit[step, :l_n].copy_(
                        torch.where(
                            to_done_b.unsqueeze(-1),
                            terminal_critic_t[to_sl],
                            next_critic_t[to_sl],
                        )
                    )
                else:
                    self._stage_ncrit[step, :l_n].copy_(next_critic_t[to_sl])
            if self._stage_vec_rew is not None and vec_rewards_t is not None:
                self._stage_vec_rew[step, :l_n].copy_(vec_rewards_t[to_sl])

        zeros_l = self._zeros_lane_f32[:l_n]
        alive_to = self._gpu_to_alive[:l_n]
        self._gpu_to_ret[:l_n].add_(torch.where(alive_to, to_rew, zeros_l))
        self._gpu_to_surv[:l_n].add_(alive_to.to(torch.int32))
        self._gpu_to_alive[:l_n].copy_(alive_to & (~to_done_b))

        if self.paired_gpu_baseline:
            pi_sl = self._pi_sl
            pi_rew = rewards_t[pi_sl]
            pi_done_b = combined_dones_t[pi_sl] > 0.5
            alive_pi = self._gpu_pi_alive[:l_n]
            self._gpu_pi_ret[:l_n].add_(torch.where(alive_pi, pi_rew, zeros_l))
            self._gpu_pi_surv[:l_n].add_(alive_pi.to(torch.int32))
            self._gpu_pi_alive[:l_n].copy_(alive_pi & (~pi_done_b))

        self._batch_step += 1
        if self._batch_step < self._batch_horizon:
            return combined_dones_t, timeout_bootstrap_t

        # End of lockstep batch: 1-shot async pinned D2H verdict + contiguous boundary mark!
        self._batch_state = "verdict_pending"
        self._gpu_verdict_pack[0, :l_n].copy_(self._gpu_to_surv[:l_n].float())
        self._gpu_verdict_pack[1, :l_n].copy_(self._gpu_to_ret[:l_n])
        self._gpu_verdict_pack[2, :l_n].copy_(self._gpu_pi_surv[:l_n].float())
        self._gpu_verdict_pack[3, :l_n].copy_(self._gpu_pi_ret[:l_n])
        self._host_verdict_pack[:, :l_n].copy_(
            self._gpu_verdict_pack[:, :l_n], non_blocking=self._is_cuda
        )
        if self._verdict_event is not None and self._is_cuda:
            self._verdict_event.record(torch.cuda.current_stream(self.device))

        self._main_dones_buf.copy_(combined_dones_t)
        self._main_timeout_buf.copy_(timeout_bootstrap_t)
        rep_sl = self._all_replay_sl
        cur_d = self._main_dones_buf[rep_sl]
        cur_t = self._main_timeout_buf[rep_sl]
        ones_r = self._ones_replay_f32[: self.replay_env_slots]
        self._main_dones_buf[rep_sl].fill_(1.0)
        torch.where(cur_d < 0.5, ones_r, cur_t, out=self._main_timeout_buf[rep_sl])
        return self._main_dones_buf, self._main_timeout_buf

    @torch.no_grad()
    def commit_verified_trajectories(self, iteration: int = 0) -> None:
        """Commit GPU-DR verified trajectories to ``PriorRing`` AFTER ``ev_learner_done`` (0 ops 19/20 steps)."""
        if self._batch_state != "verdict_pending":
            return
        if self._verdict_event is None or self._verdict_event.query():
            if int(iteration) >= int(self.cfg.warmup_steps):
                verdict = self._host_verdict_pack
                k = self._batch_active_count
                for j in range(k):
                    to_s = int(round(float(verdict[0, j])))
                    to_r = float(verdict[1, j])
                    win = self._batch_wins[j]
                    if self.paired_gpu_baseline:
                        base_s = int(round(float(verdict[2, j])))
                        base_r = float(verdict[3, j])
                    else:
                        base_s = int(win.baseline_survival)
                        base_r = float(win.baseline_return)

                    self.gpu_verifications_attempted += 1
                    eff_min_steps = min(
                        int(self.cfg.min_verified_steps),
                        int(win.action_seq.shape[0]),
                        int(self._batch_horizon),
                        int(self._batch_clip_rem[j]),
                    )
                    passes_min = to_s >= eff_min_steps
                    beats_base = (to_s > base_s and to_r >= base_r) or (
                        to_s >= base_s and to_r > base_r + float(self.cfg.gpu_min_return_gain)
                    )
                    if passes_min and beats_base and to_s >= 2:
                        # Commit steps [1 : to_s]: 100% live GPU obs + 2043D CSH + 4-ch Vector-C51!
                        sl = slice(1, to_s)
                        self.prior_ring.add_trajectory(
                            self._stage_obs[sl, j],
                            self._stage_act[sl, j],
                            self._stage_rew[sl, j],
                            self._stage_nobs[sl, j],
                            self._stage_done[sl, j],
                            self._stage_trunc[sl, j],
                            critic=self._stage_crit[sl, j] if self._stage_crit is not None else None,
                            next_critic=self._stage_ncrit[sl, j] if self._stage_ncrit is not None else None,
                            vec_rewards=self._stage_vec_rew[sl, j] if self._stage_vec_rew is not None else None,
                            commit_iter=int(iteration),
                        )
                        self.gpu_verifications_passed += 1
                    else:
                        self.gpu_verifications_failed += 1

            self._batch_state = "idle"
            self._batch_step = 0
            self._batch_horizon = 0
            self._batch_active_count = 0
            self._batch_wins = []
            self._batch_clip_rem = []

    @torch.no_grad()
    def harvest_snapshots_async(self, iteration: int) -> None:
        """Zero-sync 2-stage async pinned D2H pre-failure harvester (runs on env_stream overlapped with learner)."""
        warmup = int(self.cfg.warmup_steps)
        if iteration < warmup:
            if iteration == warmup - 1:
                self._mon_failed_flag.zero_()
            return
        if self.cfg.is_mixing_finished(iteration):
            return
        cur_stream = torch.cuda.current_stream(self.device) if self._is_cuda else None
        if self._harvest_stage == "snap_copy":
            if self._harvest_event is None or self._harvest_event.query():
                count = self._harvest_count
                qpos_np = self._host_snap_qpos[:count].numpy()
                qvel_np = self._host_snap_qvel[:count].numpy()
                frame_np = self._host_snap_frame[:count].numpy()
                end_np = self._host_snap_end[:count].numpy()
                obs_np = self._host_snap_obs[:count].numpy()
                ref_np_all = (
                    self._host_snap_ref_packets[:count].numpy()
                    if (self._self_contained_ref and self._host_snap_ref_packets is not None)
                    else None
                )
                cpu_table = (
                    self._command._motion_features
                    if (self._self_contained_ref and self._motion_table_on_cpu)
                    else None
                )
                snapshots: list[TaskStateSnapshot] = []
                for k in range(count):
                    self._snap_seq += 1
                    gf = int(frame_np[k])
                    ge = int(end_np[k])
                    payload: dict[str, Any] = {
                        "global_frame": gf,
                        "clip_end_frame": ge,
                        "qpos": qpos_np[k].copy(),
                        "qvel": qvel_np[k].copy(),
                    }
                    if self._self_contained_ref:
                        valid_len = min(self._ref_win_len, max(1, ge - gf + 1))
                        if cpu_table is not None:
                            win_idx = np.minimum(gf + self._ref_win_offsets_np, ge)
                            ref_pkt = cpu_table.index_select(
                                0, torch.from_numpy(win_idx)
                            ).numpy().copy()
                        else:
                            assert ref_np_all is not None
                            ref_pkt = ref_np_all[k].copy()
                        payload["ref_packets"] = ref_pkt
                        payload["ref_valid_frames"] = int(valid_len)
                        payload["fps"] = int(self._ref_fps)
                    snapshots.append(
                        TaskStateSnapshot(
                            task_id=f"iter{self._harvest_iter:06d}_s{self._snap_seq:06d}",
                            state_payload=payload,
                            obs=obs_np[k].copy(),
                            metadata={
                                "iteration": int(self._harvest_iter),
                                "mon_env": int(self._harvest_rows_list[k]),
                            },
                        )
                    )
                self.snapshots_harvested += self.pool.try_submit_hard_tasks(snapshots)
                self._harvest_stage = "idle"
        elif self._harvest_stage == "flag_copy":
            if self._harvest_event is None or self._harvest_event.query():
                failed_rows = np.flatnonzero(self._host_failed_flag.numpy())
                if failed_rows.size > 0:
                    chosen = failed_rows[: self.cfg.max_submit_per_poll]
                    k = int(chosen.size)
                    slots_np = self._host_fail_slot.numpy()[chosen]
                    self._pin_harv_rows[:k].copy_(
                        torch.from_numpy(chosen.astype(np.int64, copy=False))
                    )
                    self._pin_harv_slots[:k].copy_(
                        torch.from_numpy(slots_np.astype(np.int64, copy=False))
                    )
                    self._dev_harv_rows[:k].copy_(
                        self._pin_harv_rows[:k], non_blocking=self._is_cuda
                    )
                    self._dev_harv_slots[:k].copy_(
                        self._pin_harv_slots[:k], non_blocking=self._is_cuda
                    )
                    rows_t = self._dev_harv_rows[:k]
                    slots_t = self._dev_harv_slots[:k]
                    self._host_snap_qpos[:k].copy_(
                        self._mon_qpos[slots_t, rows_t], non_blocking=self._is_cuda
                    )
                    self._host_snap_qvel[:k].copy_(
                        self._mon_qvel[slots_t, rows_t], non_blocking=self._is_cuda
                    )
                    start_f = self._mon_frame[slots_t, rows_t]
                    end_f = self._mon_clip_end[slots_t, rows_t]
                    self._host_snap_frame[:k].copy_(start_f, non_blocking=self._is_cuda)
                    self._host_snap_end[:k].copy_(end_f, non_blocking=self._is_cuda)
                    self._host_snap_obs[:k].copy_(
                        self._mon_obs[slots_t, rows_t], non_blocking=self._is_cuda
                    )
                    if (
                        self._self_contained_ref
                        and not self._motion_table_on_cpu
                        and self._ref_win_offsets_gpu is not None
                        and self._host_snap_ref_packets is not None
                    ):
                        win_frames = torch.minimum(
                            start_f[:, None] + self._ref_win_offsets_gpu[None, :],
                            end_f[:, None],
                        )
                        ref_pkts = self._command._motion_packet(win_frames.reshape(-1)).view(
                            k, self._ref_win_len, REF_PACKET_WIDTH
                        )
                        self._host_snap_ref_packets[:k].copy_(ref_pkts, non_blocking=self._is_cuda)
                    self._mon_failed_flag.zero_()
                    if self._harvest_event is not None and cur_stream is not None:
                        self._harvest_event.record(cur_stream)
                    self._harvest_count = k
                    self._harvest_iter = int(iteration)
                    self._harvest_rows_list = [int(r) for r in chosen]
                    self._harvest_stage = "snap_copy"
                else:
                    self._harvest_stage = "idle"
        elif iteration % self.cfg.snapshot_poll_interval == 0:
            self._host_failed_flag.copy_(self._mon_failed_flag, non_blocking=self._is_cuda)
            self._host_fail_slot.copy_(self._mon_fail_slot, non_blocking=self._is_cuda)
            if self._harvest_event is not None and cur_stream is not None:
                self._harvest_event.record(cur_stream)
            self._harvest_stage = "flag_copy"

    @torch.no_grad()
    def after_stream_join_commit_and_harvest(self, iteration: int) -> None:
        """Combined commit + harvest hook (for sequential/non-overlap paths)."""
        self.commit_verified_trajectories(iteration)
        self.harvest_snapshots_async(iteration)

    @torch.no_grad()
    def mix_prior_into_batch(
        self,
        target_batch: dict[str, torch.Tensor],
        *,
        iteration: int,
    ) -> int:
        """Mix RLPD fraction from static ``PriorRing`` into ``target_batch`` in place (0 recaptures)."""
        if int(iteration) < int(self.cfg.warmup_steps):
            self._last_prior_per_update = 0
            return 0
        ratio = self.cfg.prior_ratio_for_iteration(iteration)
        max_ratio = (
            self.cfg.max_prior_ratio
            if (self.cfg.prior_ratio_end is not None and self.cfg.prior_ratio_anneal_steps > 0)
            else None
        )
        mixed = self.prior_ring.mix_into_batch(
            target_batch,
            batch_size=self.batch_size,
            updates_per_step=self.updates_per_step,
            prior_ratio=ratio,
            min_prior_size=self.cfg.min_prior_size,
            max_prior_ratio=max_ratio,
            replay_batch_transform=self._replay_batch_transform,
            current_iter=int(iteration),
            max_transition_age_steps=int(self.cfg.max_transition_age_steps),
        )
        self._last_prior_per_update = mixed
        return mixed

    @torch.no_grad()
    def _ensure_per_protect_buffers(
        self,
        c51_per: Any,
        *,
        p: int,
        loss_dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        b = self.batch_size
        u = self.updates_per_step
        key = (u, b, p, loss_dtype)
        if self._per_protect_key != key or self._per_protect_mask is None:
            mask = torch.zeros((u, b), dtype=torch.bool, device=device)
            mask[:, b - p :] = True
            self._per_protect_mask = mask.reshape(u * b)
            self._per_existing_buf = torch.empty(
                (u * b,), dtype=c51_per.priorities.dtype, device=device
            )
            self._per_protected_buf = torch.empty((u * b,), dtype=loss_dtype, device=device)
            self._per_zero_buf = torch.zeros((u * b,), dtype=torch.float32, device=device)
            self._per_protect_key = key

    @torch.no_grad()
    def protect_c51_per_priorities(
        self,
        c51_per: Any,
        sample_losses: torch.Tensor,
    ) -> torch.Tensor:
        """Keep main-ring SIR-PER priorities unchanged on rows overwritten by ``PriorRing`` (2 kernels, 0 allocs)."""
        p = int(self._last_prior_per_update)
        if p <= 0 or c51_per is None:
            return sample_losses
        self._ensure_per_protect_buffers(
            c51_per, p=p, loss_dtype=sample_losses.dtype, device=sample_losses.device
        )
        assert self._per_existing_buf is not None and self._per_protected_buf is not None
        torch.index_select(c51_per.priorities, 0, c51_per.last_chosen_indices, out=self._per_existing_buf)
        torch.where(
            self._per_protect_mask,
            self._per_existing_buf.to(sample_losses.dtype)
            if self._per_existing_buf.dtype != sample_losses.dtype
            else self._per_existing_buf,
            sample_losses,
            out=self._per_protected_buf,
        )
        return self._per_protected_buf

    @torch.no_grad()
    def update_c51_per_priorities_protected(
        self,
        c51_per: Any,
        sample_losses: torch.Tensor,
    ) -> None:
        """Update main-ring SIR-PER priorities without latching ``_max_priority`` on ``PriorRing`` rows.

        Rows overwritten by ``PriorRing`` keep their existing main-ring priority untouched AND are
        excluded from ``batch_max``, so ``c51_per.cfg.max_priority_decay`` decays identically to
        the ``async_cpu_to.enabled=false`` baseline instead of latching on newly-pushed max rows.
        """
        if c51_per is None:
            return
        p = int(self._last_prior_per_update)
        if p <= 0:
            c51_per.update_priorities(c51_per.last_chosen_indices, sample_losses)
            return
        flat_idx = c51_per.last_chosen_indices.reshape(-1)
        flat_loss = sample_losses.detach().float().reshape(-1)
        self._ensure_per_protect_buffers(
            c51_per, p=p, loss_dtype=flat_loss.dtype, device=flat_loss.device
        )
        assert (
            self._per_protect_mask is not None
            and self._per_existing_buf is not None
            and self._per_protected_buf is not None
            and self._per_zero_buf is not None
        )
        safe_loss = torch.where(
            torch.isfinite(flat_loss),
            flat_loss,
            c51_per._max_priority.expand_as(flat_loss),
        )
        new_p = safe_loss.clamp(min=c51_per.cfg.eps, max=c51_per.cfg.max_priority_clip)
        torch.index_select(c51_per.priorities, 0, flat_idx, out=self._per_existing_buf)
        existing_f32 = (
            self._per_existing_buf
            if self._per_existing_buf.dtype == new_p.dtype
            else self._per_existing_buf.to(new_p.dtype)
        )
        torch.where(self._per_protect_mask, existing_f32, new_p, out=self._per_protected_buf)
        c51_per.priorities.index_copy_(
            0,
            flat_idx,
            self._per_protected_buf
            if self._per_protected_buf.dtype == c51_per.priorities.dtype
            else self._per_protected_buf.to(c51_per.priorities.dtype),
        )
        # Compute batch_max strictly over unmixed main-ring rows (prevents _max_priority latch).
        valid_p = torch.where(self._per_protect_mask, self._per_zero_buf, new_p)
        batch_max = valid_p.amax()
        if c51_per.cfg.max_priority_decay < 1.0:
            decayed = c51_per._max_priority * float(c51_per.cfg.max_priority_decay)
            torch.maximum(decayed, batch_max, out=c51_per._max_priority)
        else:
            torch.maximum(c51_per._max_priority, batch_max, out=c51_per._max_priority)
        c51_per._priority_updates += 1

    def manifest(self) -> dict[str, Any]:
        return {
            "config": self.cfg.manifest(),
            "replay_env_slots_active": int(self.replay_env_slots),
            "paired_gpu_baseline_active": bool(self.paired_gpu_baseline),
            "num_lanes": int(self.num_lanes),
            "monitored_envs_active": int(self._mon_count),
            "self_contained_ref_window": bool(self._self_contained_ref),
            "ref_window_frames": int(self._ref_win_len),
            "motion_table_on_cpu": bool(self._motion_table_on_cpu),
            "snapshots_harvested": int(self.snapshots_harvested),
            "gpu_verifications_attempted": int(self.gpu_verifications_attempted),
            "gpu_verifications_passed": int(self.gpu_verifications_passed),
            "gpu_verifications_failed": int(self.gpu_verifications_failed),
            "gpu_verification_rate": round(
                float(self.gpu_verifications_passed)
                / float(max(self.gpu_verifications_attempted, 1)),
                6,
            ),
            "weight_syncs": int(self.weight_syncs),
            "prior_ring": self.prior_ring.manifest(),
            "cpu_pool": self.pool.telemetry(),
        }

    def close(self) -> None:
        self.pool.close()
        self.prior_ring.close()


__all__ = [
    "AsyncCpuToGpuBridge",
    "extract_cpu_policy_weights",
]
