"""SONIC 的 TorchEnv motion owner；数据上传只在冷路径发生。"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import torch
from unilab.base.reset_selection import ResetSelection, is_reset_selection
from unilab.tasks.motion_tracking.common.manager_terms import (
    MotionCommand,
    MotionCommandCfg,
)
from unilab.tasks.motion_tracking.common.tensor_sampler import MotionSampler

from flashmimic.utils import atomic_json

from .actions import SONIC_POLICY_TO_JOINT
from .motion_base import SONIC_JOINT_ORDER, SonicMotionCommand, SonicMotionCommandParamsCfg
from .pinned_motion_table import (
    HostPinnedMotionHandle,
    MOTION_TABLE_STORAGE_CPU_PINNED,
    MOTION_TABLE_STORAGE_CUDA,
    gather_pinned_rows,
    normalize_motion_table_storage,
    register_cuda_mapped,
)

if TYPE_CHECKING:
    from unilab.managers.types import ManagerBasedRlEnv


CORE_FIELDS = (
    "joint_pos",
    "joint_vel",
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
)


@dataclass
class SonicTensorMotionParamsCfg(SonicMotionCommandParamsCfg):
    """沿用 manifest/分片语义，以明确的显存上界控制冷上传。"""

    tensor_table_max_bytes: int = 8 * 1024**3
    tensor_upload_chunk_frames: int = 65536
    # Explicit per-row clip identities for full-clip evaluation only. None
    # retains training sampling. The cohort must not depend on num_envs.
    evaluation_clip_indices: tuple[int, ...] | None = None
    official_failure_sampling: bool = False
    official_physics_randomization: bool = False
    # Optional per-episode reference playback speed s ~ U[lo, hi],
    # fixed for the episode. Only the reference time axis changes: the frame
    # position advances by s per control step, poses are interpolated between
    # neighbouring frames and reference velocities are multiplied by s (the
    # derivative of x(s t)). None keeps the original 1x playback. Always off
    # in full-clip evaluation (evaluation_clip_indices set).
    reference_speed_range: tuple[float, float] | None = None
    # Optional (training only): lag-relaxed reference clock. Needs reference_speed_range
    # [1.0, 1.0]. Each step s = 1 - 0.75*clip(lag/L, 0, 1), lag = reference-minus-robot anchor xy
    # along the reference heading (>0 when the robot is behind), L = this value in metres. The floor
    # 0.25 is the AdaMimic phase-residual lower bound (-0.75). Off in full-clip evaluation (1x clock).
    lag_phase_relax: float | None = None
    # Optional: with official_failure_sampling, replace failure-rate reset distribution by
    # return-based reset sampling. False keeps the standard failure sampler.
    return_sampling: bool = False
    # Optional: publish per-bin return-sampling weights for weighted replay (training only).
    return_replay_weights: bool = False
    # Optional (training only): mix fraction of the coverage-balanced bin distribution
    # (tasks/official_sampling.py coverage_balance) into the official failure sampler. Needs
    # official_failure_sampling without return_sampling. None keeps the official sampler.
    coverage_balanced_sampling: float | None = None
    # Optional (training only): add the reference pelvis tilt (gravity projected in the pelvis frame)
    # as a third coverage-balance axis (official_sampling.COVERAGE_TILT_EDGES_DEG). Needs coverage_balanced_sampling.
    # Reference-motion features only; actor observations are unchanged.
    coverage_balance_tilt: bool = False
    # Optional (training only): reweight the coverage-balanced distribution per cell by Q disagreement.
    q_disagreement_coverage: bool = False
    # Optional (training AND evaluation): spacing in seconds of the 10 SuperMimic actor-goal frames
    # (tasks/tensor_observations.py supermimic_goal). None keeps one control step (0.02 s, 0.2 s horizon);
    # 0.1 = the SONIC future_command spacing (1.0 s horizon). Goal dim and per-frame layout are unchanged.
    supermimic_goal_dt: float | None = None
    # Optional: skip allocating and uploading unused SMPL 76D side tables
    # (smpl_joints, smpl_root_quat_w) when neither training nor evaluation
    # consumes SMPL tokenizer inputs (~13.45 GiB saved on large corpora).
    load_smpl_tables: bool = True
    # Motion table residency (cuda default, or cpu_pinned for
    # Host Pinned Memory + UVA zero-copy GPU gather). Default cuda keeps the
    # GPU-resident path active.
    motion_table_storage: str = MOTION_TABLE_STORAGE_CUDA


@dataclass(kw_only=True)
class SonicTensorMotionCommandCfg(MotionCommandCfg):
    params: SonicTensorMotionParamsCfg

    def build(self, env: ManagerBasedRlEnv) -> SonicTensorMotionCommand:
        return SonicTensorMotionCommand(self, env)


def future_indices(
    frames: torch.Tensor, clip_ends: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    """在当前 clip 内截断未来索引，不越过相邻 clip。"""
    return torch.minimum(frames[:, None].long() + offsets, clip_ends[:, None].long())


class SonicEvaluationMotionSampler(MotionSampler):
    """固定评测 lane 的 clip 起点；局部 reset 不重抽样或改变其余 lane。"""

    # masked_autoreset: never read the reset mask on the host.
    fixed_shape: bool = False

    def __init__(self, *, evaluation_frames, evaluation_ends, **kwargs):
        super().__init__(**kwargs)
        self.evaluation_frames = evaluation_frames.to(device=self.device, dtype=torch.int32)
        self.evaluation_ends = evaluation_ends.to(device=self.device, dtype=torch.int32)
        if self.evaluation_frames.shape != (self.num_envs,) or self.evaluation_ends.shape != (
            self.num_envs,
        ):
            raise ValueError("evaluation requires one fixed clip per environment")

    def sample_frames(self, reset_mask, torch_rng):
        del torch_rng
        if (
            reset_mask.shape != (self.num_envs,)
            or reset_mask.dtype != torch.bool
            or reset_mask.device != self.device
        ):
            raise ValueError("SONIC evaluation reset mask has an invalid shape/device")
        started = time.perf_counter()
        if self.fixed_shape or bool(reset_mask.any()):
            self.diagnostics.record_reset_dispatch()
            self.current_frames.copy_(
                torch.where(reset_mask, self.evaluation_frames, self.current_frames)
            )
            self.current_clip_end_frames.copy_(
                torch.where(reset_mask, self.evaluation_ends, self.current_clip_end_frames)
            )
        self.last_reset_dispatch_ms = (time.perf_counter() - started) * 1000.0
        return self.current_frames


class SonicTensorMotionCommand(MotionCommand):
    cfg: SonicTensorMotionCommandCfg
    # Overrides reset, so the ResetSelection opt-in is redeclared here.
    supports_reset_selection: ClassVar[bool] = True
    # Optional per-episode reference speed scaling; None keeps 1x playback.
    _reference_speed: torch.Tensor | None = None
    _speed_reset_mask: torch.Tensor | None = None

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if hasattr(type(self.tensor_sampler), "fixed_shape"):
            self.tensor_sampler.fixed_shape = bool(getattr(env, "masked_autoreset", False))
        self._initialize_sonic_carrier()
        self._initialize_reference_speed()
        self._initialize_coverage_balance()
        if hasattr(self.tensor_sampler, "bind_env"):
            self.tensor_sampler.bind_env(env)

    def _make_tensor_sampler(self) -> None:
        if self.cfg.params.official_physics_randomization:
            raise NotImplementedError(
                "Official material randomization needs independent static/dynamic friction "
                "and restitution. MJWarp/MuJoCo geom_friction and solref cannot express "
                "that PhysX material contract; no approximate randomization is substituted."
            )
        clips = self.cfg.params.evaluation_clip_indices
        official = self.cfg.params.official_failure_sampling
        if clips is not None and official:
            raise ValueError("Official training sampling must be disabled in evaluation")
        if clips is None and not official:
            super()._make_tensor_sampler()
            return
        if not official and self.cfg.params.return_sampling:
            raise ValueError("return_sampling requires official_failure_sampling (training only)")
        if self.cfg.params.return_replay_weights and not (official and self.cfg.params.return_sampling):
            raise ValueError("return_replay_weights requires return_sampling (training only)")
        if official:
            from .official_sampling import OfficialMotionSampler

            params = self.cfg.params
            self.tensor_sampler = OfficialMotionSampler(
                mode=params.sampling_mode, num_envs=self.num_envs,
                num_frames=self.motion.num_frames,
                clip_offsets=self._clip_offsets_torch,
                clip_end_frames=self._clip_end_frames_torch,
                bin_count=1, adaptive_lambda=params.adaptive_lambda,
                adaptive_kernel_size=params.adaptive_kernel_size,
                adaptive_uniform_ratio=params.adaptive_uniform_ratio,
                adaptive_alpha=params.adaptive_alpha,
                start_ratio=params.sampling_start_ratio,
                initial_frames=torch.zeros(self.num_envs, dtype=torch.int32, device=self._device),
                initial_clip_end_frames=self._clip_end_frames_torch[:1].int().expand(self.num_envs).contiguous(),
                device=self._device,
            )
            self.time_steps = self.tensor_sampler.current_frames
            self.current_clip_end_frames = self.tensor_sampler.current_clip_end_frames
            return
        if (
            len(clips) != self.num_envs
            or len(set(clips)) != len(clips)
            or any(
                isinstance(index, bool)
                or not isinstance(index, int)
                or not 0 <= index < len(self.motion.clip_offsets)
                for index in clips
            )
        ):
            raise ValueError("evaluation_clip_indices must name one distinct valid clip per env")
        clip_ids = torch.tensor(clips, device=self._device)
        params = self.cfg.params
        self.tensor_sampler = SonicEvaluationMotionSampler(
            evaluation_frames=self._clip_offsets_torch[clip_ids],
            evaluation_ends=self._clip_end_frames_torch[clip_ids],
            mode=params.sampling_mode,
            num_envs=self.num_envs,
            num_frames=self.motion.num_frames,
            clip_offsets=self._clip_offsets_torch,
            clip_end_frames=self._clip_end_frames_torch,
            bin_count=int(self.motion.num_frames // self.motion.fps) + 1,
            adaptive_lambda=params.adaptive_lambda,
            adaptive_kernel_size=params.adaptive_kernel_size,
            adaptive_uniform_ratio=params.adaptive_uniform_ratio,
            adaptive_alpha=params.adaptive_alpha,
            start_ratio=params.sampling_start_ratio,
            initial_frames=torch.zeros(self.num_envs, dtype=torch.int32, device=self._device),
            initial_clip_end_frames=self._clip_end_frames_torch[:1]
            .to(dtype=torch.int32)
            .expand(self.num_envs)
            .contiguous(),
            device=self._device,
        )
        self.time_steps = self.tensor_sampler.current_frames
        self.current_clip_end_frames = self.tensor_sampler.current_clip_end_frames

    def _require_tensor_storage(self) -> None:
        if getattr(self, "_tensor_storage_released", False):
            raise RuntimeError("SONIC tensor motion command is closed")

    def release_tensor_storage(self) -> None:
        """Release task-owned storage even when a closed probe env is retained."""
        if getattr(self, "_tensor_storage_released", False):
            return
        self._tensor_storage_released = True
        self._release_pinned_motion_tables()
        for name, value in tuple(vars(self).items()):
            if isinstance(value, torch.Tensor):
                setattr(self, name, None)
        self._motion_features = None
        self._sonic_tables = {}
        self.tensor_sampler = None
        self._motion_data = None
        self._resample_motion = None
        self._tokenizer_valid = False
        self.metrics = {}
        motion = getattr(self, "motion", None)
        if motion is not None and hasattr(motion, "clear_cache"):
            motion.clear_cache()

    def _make_motion_loader(self, motion_file, body_indices):
        # 复用 manifest 冷路径；不继承旧 NumPy reset/step。
        return SonicMotionCommand._make_motion_loader(self, motion_file, body_indices)

    def _release_pinned_motion_tables(self) -> None:
        handle = getattr(self, "_motion_features_uva", None)
        if handle is not None:
            handle.unregister()
        self._motion_features_uva = None
        for table_handle in getattr(self, "_sonic_tables_uva", {}).values():
            if table_handle is not None:
                table_handle.unregister()
        self._sonic_tables_uva = {}

    def _gather_motion_rows(
        self,
        table: torch.Tensor,
        uva_handle: HostPinnedMotionHandle | None,
        frames: torch.Tensor,
    ) -> torch.Tensor:
        if uva_handle is not None:
            return gather_pinned_rows(table, uva_handle, frames, device=self._device)
        if table.device != self._device:
            return gather_pinned_rows(table, None, frames, device=self._device)
        return table.index_select(0, frames.to(device=self._device, dtype=torch.int64))

    def _make_motion_features(self, device: torch.device) -> torch.Tensor:
        self._require_tensor_storage()
        storage_mode = normalize_motion_table_storage(
            getattr(self.cfg.params, "motion_table_storage", MOTION_TABLE_STORAGE_CUDA)
        )
        load_smpl = getattr(self.cfg.params, "load_smpl_tables", True)
        if not isinstance(load_smpl, bool):
            raise ValueError(f"load_smpl_tables must be a bool, got {load_smpl!r}")
        if not load_smpl:
            self._has_smpl_reference = False
        shapes = {
            "joint_pos": (self.motion.num_joints,),
            "joint_vel": (self.motion.num_joints,),
            "body_pos_w": (self.motion.num_bodies, 3),
            "body_quat_w": (self.motion.num_bodies, 4),
            "body_lin_vel_w": (self.motion.num_bodies, 3),
            "body_ang_vel_w": (self.motion.num_bodies, 3),
        }
        widths = {name: int(np.prod(shape)) for name, shape in shapes.items()}
        extra = ("smpl_joints", "smpl_root_quat_w") if self._has_smpl_reference else ()
        core_width = sum(widths.values())
        needed = self.motion.num_frames * (core_width + (76 if extra else 0)) * 4
        limit = self.cfg.params.tensor_table_max_bytes
        chunk = self.cfg.params.tensor_upload_chunk_frames
        if limit <= 0 or chunk <= 0 or needed > limit:
            raise ValueError(
                f"SONIC tensor motion table needs {needed} bytes; limit={limit}, "
                f"chunk={chunk}. Select an explicit cohort or rank shard before allocation."
            )
        self.tensor_table_bytes = needed
        self.motion_table_storage = storage_mode
        self._motion_features_uva: HostPinnedMotionHandle | None = None
        self._sonic_tables_uva: dict[str, HostPinnedMotionHandle] = {}
        health_root = os.environ.get("FLASHMIMIC_ENV_HEALTH_ROOT")
        health_path = None
        if health_root:
            health_path = Path(health_root).resolve() / f"init-{os.getpid()}.json"
            health_path.parent.mkdir(parents=True, exist_ok=True)

        def publish(frames_done, phase):
            if health_path is not None:
                atomic_json(
                    health_path,
                    {
                        "schema": "sonic.env-init-health.v1",
                        "pid": os.getpid(),
                        "rank": int(os.environ.get("UNILAB_DP_RANK", os.environ.get("RANK", "0"))),
                        "world_size": int(
                            os.environ.get(
                                "UNILAB_DP_WORLD_SIZE", os.environ.get("WORLD_SIZE", "1")
                            )
                        ),
                        "phase": phase,
                        "frames_done": frames_done,
                        "num_frames": self.motion.num_frames,
                        "bytes_total": needed,
                        "bytes_uploaded": frames_done * (core_width + (76 if extra else 0)) * 4,
                        "updated_at": time.time(),
                    },
                )

        publish(0, "motion_upload")
        use_cpu_pinned = storage_mode == MOTION_TABLE_STORAGE_CPU_PINNED
        table_device = torch.device("cpu") if use_cpu_pinned else device
        table = torch.empty((self.motion.num_frames, core_width), dtype=torch.float32, device=table_device)
        self._sonic_tables = {
            name: torch.empty(
                (self.motion.num_frames, *((24, 3) if name == "smpl_joints" else (4,))),
                dtype=torch.float32,
                device=table_device,
            )
            for name in extra
        }
        self.core_slices = {}
        start = 0
        for name, width in widths.items():
            self.core_slices[name] = (slice(start, start + width), shapes[name])
            start += width
        # 有界 CPU staging。不会在 rollout/reset 中打开 NPZ 或把帧索引搬到 CPU。
        t_load0 = time.perf_counter()
        for start in range(0, self.motion.num_frames, chunk):
            end = min(start + chunk, self.motion.num_frames)
            fields = self.motion.gather_fields((*CORE_FIELDS, *extra), np.arange(start, end))
            if use_cpu_pinned:
                for name in CORE_FIELDS:
                    sl, _ = self.core_slices[name]
                    table[start:end, sl].copy_(torch.from_numpy(fields[name].reshape(end - start, -1)))
            else:
                host = np.concatenate(
                    [fields[name].reshape(end - start, -1) for name in CORE_FIELDS], 1
                )
                table[start:end].copy_(torch.from_numpy(host))
            for name in extra:
                self._sonic_tables[name][start:end].copy_(torch.from_numpy(fields[name]))
            publish(end, "motion_upload")
        load_s = time.perf_counter() - t_load0

        reg_s = 0.0
        if use_cpu_pinned:
            self.motion_table_gpu_bytes = 0
            self.motion_table_host_pinned_bytes = needed
            if device.type == "cuda":
                t_reg0 = time.perf_counter()
                try:
                    self._motion_features_uva = register_cuda_mapped(table, device=device)
                    for name, extra_table in self._sonic_tables.items():
                        self._sonic_tables_uva[name] = register_cuda_mapped(
                            extra_table, device=device
                        )
                except BaseException:
                    self._release_pinned_motion_tables()
                    raise
                reg_s = time.perf_counter() - t_reg0
        else:
            self.motion_table_gpu_bytes = needed
            self.motion_table_host_pinned_bytes = 0

        if use_cpu_pinned or not load_smpl:
            print(
                f"[MotionTable] storage={storage_mode} load_smpl_tables={load_smpl} "
                f"frames={self.motion.num_frames} core_width={core_width} smpl_cols={76 if extra else 0} "
                f"gpu_bytes={self.motion_table_gpu_bytes} host_pinned_bytes={self.motion_table_host_pinned_bytes} "
                f"load_s={load_s:.2f} reg_s={reg_s:.2f}",
                flush=True,
            )
        publish(self.motion.num_frames, "motion_ready")
        return table

    def _initialize_sonic_carrier(self) -> None:
        if tuple(self.robot.joint_names) != SONIC_JOINT_ORDER:
            raise ValueError("SONIC tensor command requires canonical entity joint order")
        params = self.cfg.params
        SonicMotionCommand._validate_encoder_sampling(params)
        self.policy_to_joint = torch.tensor(SONIC_POLICY_TO_JOINT, device=self._device)
        self.vr_body_indices = torch.tensor(
            [
                self.cfg.body_names.index(n)
                for n in ("left_wrist_yaw_link", "right_wrist_yaw_link", "torso_link")
            ],
            device=self._device,
        )
        self.future_offsets = torch.tensor(
            SonicMotionCommand._future_frame_offsets(
                params.num_future_frames, params.dt_future_ref_frames, self.motion.fps, name="G1"
            ),
            device=self._device,
        )
        self.smpl_future_offsets = torch.tensor(
            SonicMotionCommand._future_frame_offsets(
                params.smpl_num_future_frames,
                params.smpl_dt_future_ref_frames,
                self.motion.fps,
                name="SMPL",
            )
            if self._has_smpl_reference
            else np.zeros(10, dtype=np.int64),
            device=self._device,
        )
        probabilities = torch.tensor(params.encoder_sample_probs, device=self._device)
        if not self._has_smpl_reference:
            probabilities[2] = 0
        if probabilities.sum().item() <= 0:
            raise ValueError("SONIC data has no available encoder sampling mass")
        self._encoder_probabilities = probabilities / probabilities.sum()
        self._all_clips_have_smpl = bool(np.all(self.motion.clip_has_smpl))
        self._clip_has_smpl_torch = torch.tensor(
            self.motion.clip_has_smpl, dtype=torch.bool, device=self._device
        )
        self._encoder_probabilities_no_smpl = probabilities.clone()
        self._encoder_probabilities_no_smpl[2] = 0
        no_smpl_mass = self._encoder_probabilities_no_smpl.sum()
        if not self._all_clips_have_smpl and no_smpl_mass.item() <= 0:
            raise ValueError("SONIC clip has no available encoder sampling mass")
        if no_smpl_mass.item() > 0:
            self._encoder_probabilities_no_smpl /= no_smpl_mass
        self.encoder_index = torch.zeros((self.num_envs, 3), device=self._device)
        self.encoder_index[:, 0] = 1
        self.tokenizer_buffer = torch.zeros((self.num_envs, 1761), device=self._device)
        self._tokenizer_rows = None
        self._tokenizer_mask = None
        self._tokenizer_valid = False
        # 首次真实 reset 发布参考高度；构造期尚未绑定 motion/read phase。
        self.running_ref_root_height = torch.zeros(self.num_envs, device=self._device)
        self._sonic_default_joint_pos = self.robot.data.default_joint_pos(self._device).clone()
        self._sonic_default_joint_vel = self.robot.data.default_joint_vel(self._device).clone()

    def _initialize_reference_speed(self) -> None:
        bounds = self.cfg.params.reference_speed_range
        if bounds is None or self.cfg.params.evaluation_clip_indices is not None:
            return
        lo, hi = (float(v) for v in bounds)
        if not 0.0 < lo <= hi < 2.0:
            raise ValueError("reference_speed_range must satisfy 0 < lo <= hi < 2")
        if getattr(self._env, "masked_autoreset", False):
            raise NotImplementedError("reference_speed_range is implemented for the base env only")
        if getattr(self.tensor_sampler, "_frame_clip_ends", None) is None:
            raise RuntimeError("reference_speed_range needs MotionSampler._frame_clip_ends")
        relax = self.cfg.params.lag_phase_relax
        if relax is not None and not (isinstance(relax, (int, float)) and 0.0 < float(relax) <= 2.0 and lo == hi == 1.0):
            raise ValueError("lag_phase_relax needs reference_speed_range [1.0, 1.0] and 0 < L <= 2 m")
        self._reference_speed_bounds = (lo, hi)
        self._reference_frac = torch.zeros(self.num_envs, device=self._device)
        width = self._motion_features.shape[1]
        velocity = torch.zeros(width, dtype=torch.bool, device=self._device)
        for name in ("joint_vel", "body_lin_vel_w", "body_ang_vel_w"):
            velocity[self.core_slices[name][0]] = True
        self._reference_velocity_columns = velocity
        self._reference_quat_slice = self.core_slices["body_quat_w"][0]
        self._reference_zero_offset = torch.zeros(1, dtype=torch.long, device=self._device)
        # Set last: every hook keys on this tensor.
        self._reference_speed = torch.ones(self.num_envs, device=self._device)

    def _initialize_coverage_balance(self) -> None:
        mix = self.cfg.params.coverage_balanced_sampling
        tilt_on = getattr(self.cfg.params, "coverage_balance_tilt", False)
        if not isinstance(tilt_on, bool):
            raise ValueError("coverage_balance_tilt must be a bool")
        if self.cfg.params.evaluation_clip_indices is not None:
            return
        if tilt_on and mix is None:
            raise ValueError("coverage_balance_tilt needs coverage_balanced_sampling")
        qd_on = getattr(self.cfg.params, "q_disagreement_coverage", False)
        if not isinstance(qd_on, bool):
            raise ValueError("q_disagreement_coverage must be a bool")
        if qd_on and (mix is None or tilt_on):
            raise ValueError("q_disagreement_coverage needs coverage_balanced_sampling without coverage_balance_tilt")
        if mix is None:
            return
        if isinstance(mix, bool) or not isinstance(mix, (int, float)) or not 0.0 < float(mix) <= 1.0:
            raise ValueError("coverage_balanced_sampling must be a mix fraction in (0, 1]")
        if not self.cfg.params.official_failure_sampling or self.cfg.params.return_sampling:
            raise ValueError("coverage_balanced_sampling needs official_failure_sampling without return_sampling")
        from .official_sampling import coverage_balance, coverage_shares, coverage_tilt, coverage_tilt_shares

        dist = self.tensor_sampler.official
        if not torch.equal(dist.clip_offsets.to(self._clip_offsets_torch.device).long(), self._clip_offsets_torch.long()):
            raise RuntimeError("coverage balance: sampler and motion table frame order differ")
        names = list(self.cfg.params.body_names)
        a = names.index(self.cfg.params.anchor_body_name)
        pos, vel = self.core_slices["body_pos_w"][0], self.core_slices["body_lin_vel_w"][0]
        table = self._motion_features
        z_col = pos.start + 3 * a + 2
        v_start = vel.start + 3 * a
        qs = self.core_slices["body_quat_w"][0]
        q_start = qs.start + 4 * a
        if table.device == self._device:
            z = table[:, z_col]
            vxy = table[:, v_start: v_start + 2].norm(dim=1)
            tilt = coverage_tilt(table[:, q_start: q_start + 4]) if tilt_on else None
        else:
            # Compute norm and tilt on self._device in bounded chunks so CB 0.5 / CBT
            # match the GPU-resident path bit-for-bit without materializing the full table on GPU.
            n_frames = table.shape[0]
            cb_chunk = 1 << 22
            z = torch.empty(n_frames, dtype=torch.float32, device="cpu")
            vxy = torch.empty(n_frames, dtype=torch.float32, device="cpu")
            tilt = torch.empty(n_frames, dtype=torch.float32, device="cpu") if tilt_on else None
            for s in range(0, n_frames, cb_chunk):
                e = min(s + cb_chunk, n_frames)
                z[s:e].copy_(table[s:e, z_col])
                v_dev = table[s:e, v_start: v_start + 2].to(device=self._device, non_blocking=False)
                vxy[s:e].copy_(v_dev.norm(dim=1).cpu())
                if tilt is not None:
                    q_dev = table[s:e, q_start: q_start + 4].to(device=self._device, non_blocking=False)
                    tilt[s:e].copy_(coverage_tilt(q_dev).cpu())
        before = dist.probabilities.clone()
        p, zmean, vmax = coverage_balance(dist, z, vxy, anchor_tilt=tilt)
        dist.set_balance(p, float(mix))
        del z, vxy
        stats = {"mix": float(mix), "official": coverage_shares(before, zmean, vmax, dist.bin_lengths),
                 "balanced": coverage_shares(p, zmean, vmax, dist.bin_lengths),
                 "mixed": coverage_shares(dist.probabilities, zmean, vmax, dist.bin_lengths)}
        if tilt is not None:
            tmean = torch.zeros(len(dist.bin_lengths), dtype=torch.float64, device=dist.device)
            f = torch.arange(len(tilt), device=dist.device)
            clips = torch.searchsorted(dist.clip_offsets, f, right=True) - 1
            tmean.scatter_add_(0, dist.bin_offsets[clips] + (f - dist.clip_offsets[clips]) // dist.bin_size, tilt.to(dist.device).double())
            tmean = (tmean / dist.bin_lengths).float()
            stats["tilt"] = {k: coverage_tilt_shares(v, tmean, dist.bin_lengths) for k, v in
                             (("official", before), ("balanced", p), ("mixed", dist.probabilities))}
            del tilt, f, clips
        if qd_on:
            raise NotImplementedError("q_disagreement_coverage is not enabled in FlashMimic")
        self._coverage_balance_stats = stats
        print("[coverage_balance] " + json.dumps(stats), flush=True)

    def _velocity_scale(self, speed: torch.Tensor) -> torch.Tensor:
        one = torch.ones((), device=self._device)
        return torch.where(self._reference_velocity_columns[None, :], speed[:, None], one)

    def reference_packet(self, offsets: torch.Tensor, rows=None) -> torch.Tensor:
        """Reference rows at ``time_steps + offsets`` (frames at 1x), ``(rows*K, F)``.

        Without speed randomization this is exactly ``future_indices`` +
        ``_motion_packet``. With it, offset k maps to frame position
        ``time_steps + frac + s*k`` (clamped to the clip end), linearly
        interpolated (normalized lerp for quaternions) and velocity-scaled by s.
        """
        self._require_tensor_storage()
        selector = self._tensor_all_rows if rows is None else rows
        frames = self.time_steps[selector]
        ends = self.current_clip_end_frames[selector]
        if self._reference_speed is None:
            return self._motion_packet(future_indices(frames, ends, offsets).flatten())
        speed = self._reference_speed[selector]
        position = self._reference_frac[selector, None] + speed[:, None] * offsets[None, :].float()
        base = torch.floor(position)
        weight = position - base
        ends = ends[:, None].long()
        i0 = torch.minimum(frames[:, None].long() + base.long(), ends)
        i1 = torch.minimum(i0 + 1, ends)
        weight = torch.where(i0 >= ends, torch.zeros_like(weight), weight).reshape(-1, 1)
        uva = getattr(self, "_motion_features_uva", None)
        p0 = self._gather_motion_rows(self._motion_features, uva, i0.flatten())
        p1 = self._gather_motion_rows(self._motion_features, uva, i1.flatten())
        sl = self._reference_quat_slice
        q0 = p0[:, sl].reshape(p0.shape[0], -1, 4)
        q1 = p1[:, sl].reshape(p1.shape[0], -1, 4)
        q1 = torch.where(((q0 * q1).sum(-1, keepdim=True) < 0), -q1, q1)
        packet = torch.lerp(p0, p1, weight)
        quat = torch.lerp(q0, q1, weight[:, :, None])
        packet[:, sl] = torch.nn.functional.normalize(quat, dim=-1).reshape(packet.shape[0], -1)
        speed_rows = speed.repeat_interleave(offsets.numel())
        return packet * self._velocity_scale(speed_rows)

    def future_fields(self, *, smpl=False, rows=None) -> dict[str, torch.Tensor]:
        self._require_tensor_storage()
        selector = self._tensor_all_rows if rows is None else rows
        offsets = self.smpl_future_offsets if smpl else self.future_offsets
        indices = future_indices(
            self.time_steps[selector], self.current_clip_end_frames[selector], offsets
        )
        if self._reference_speed is None:
            packet = self._motion_packet(indices.flatten())
        else:
            packet = self.reference_packet(offsets, rows=rows)
            # SMPL side tables keep nearest-lower frames of the scaled positions.
            speed = self._reference_speed[selector]
            position = self._reference_frac[selector, None] + speed[:, None] * offsets[None, :].float()
            indices = torch.minimum(
                self.time_steps[selector, None].long() + torch.floor(position).long(),
                self.current_clip_end_frames[selector, None].long(),
            )
        result = {
            name: packet[:, sl].reshape(selector.numel(), 10, *shape)
            for name, (sl, shape) in self.core_slices.items()
        }
        if smpl:
            smpl_uvas = getattr(self, "_sonic_tables_uva", {})
            flat_smpl_idx = indices.flatten()
            for name, table in self._sonic_tables.items():
                gathered = self._gather_motion_rows(table, smpl_uvas.get(name), flat_smpl_idx)
                result[name] = gathered.reshape(selector.numel(), 10, *table.shape[1:])
        return result

    def reset(self, env_ids, *, publish_metrics=True):
        self._require_tensor_storage()
        if is_reset_selection(env_ids):
            return self._reset_selection(env_ids, publish_metrics=publish_metrics)
        rows = (
            self._tensor_all_rows
            if env_ids is None
            else (self._tensor_all_rows[env_ids] if isinstance(env_ids, slice) else env_ids.long())
        )
        result = super().reset(rows, publish_metrics=publish_metrics)
        self._sample_encoder_indices(rows)
        self.running_ref_root_height[rows] = self.anchor_pos_w[rows, 2]
        self._tokenizer_rows = rows
        self._tokenizer_mask = None
        self._tokenizer_valid = False
        return result

    def _reset_selection(self, selection: ResetSelection, *, publish_metrics: bool):
        """Fixed-shape reset: full-width sampling merged through the mask."""
        result = super().reset(selection, publish_metrics=publish_metrics)
        mask = selection.mask
        encoder = self._sample_encoder_rows(self._tensor_all_rows)
        self.encoder_index.copy_(torch.where(mask[:, None], encoder, self.encoder_index))
        self.running_ref_root_height.copy_(
            torch.where(mask, self.anchor_pos_w[:, 2], self.running_ref_root_height)
        )
        # The tokenizer recomputes full width and merges only the reset rows.
        self._tokenizer_rows = None
        self._tokenizer_mask = mask
        self._tokenizer_valid = False
        return result

    def _sample_encoder_rows(self, rows: torch.Tensor) -> torch.Tensor:
        """Sample encoder one-hots for ``rows`` without a host read."""
        generator = self._env.rng.generator
        count = rows.numel()
        if self._all_clips_have_smpl:
            choices = torch.multinomial(
                self._encoder_probabilities, count, True, generator=generator
            )
        else:
            clip_ids = torch.searchsorted(
                self._clip_offsets_torch, self.time_steps[rows].contiguous(), right=True
            ) - 1
            has_smpl = self._clip_has_smpl_torch[clip_ids]
            with_smpl = torch.multinomial(
                self._encoder_probabilities, count, True, generator=generator
            )
            without_smpl = torch.multinomial(
                self._encoder_probabilities_no_smpl, count, True, generator=generator
            )
            choices = torch.where(has_smpl, with_smpl, without_smpl)
        encoder = torch.nn.functional.one_hot(choices, 3).float()
        smpl = choices == 2
        encoder[:, 0] = torch.where(smpl, 1.0, encoder[:, 0])
        teleop = torch.rand(count, device=self._device, generator=generator)
        encoder[:, 1] = torch.where(
            smpl & (teleop < self.cfg.params.teleop_sample_prob_when_smpl), 1.0, encoder[:, 1]
        )
        return encoder

    def _sample_encoder_indices(self, rows: torch.Tensor) -> None:
        if rows.numel() == 0:
            return
        generator = self._env.rng.generator
        if self._all_clips_have_smpl:
            # 完全配对的 rank 保持旧采样路径，避免新增 nonzero 的设备同步。
            choices = torch.multinomial(
                self._encoder_probabilities, rows.numel(), True, generator=generator
            )
        else:
            # 按 rank-local clip 查询；不构造逐帧 bool 表，也支持评测 lane 重排。
            clip_ids = torch.searchsorted(
                self._clip_offsets_torch, self.time_steps[rows].contiguous(), right=True
            ) - 1
            has_smpl = self._clip_has_smpl_torch[clip_ids]
            choices = torch.empty(rows.numel(), dtype=torch.long, device=self._device)
            for mask, probabilities in (
                (has_smpl, self._encoder_probabilities),
                (~has_smpl, self._encoder_probabilities_no_smpl),
            ):
                positions = torch.nonzero(mask, as_tuple=True)[0]
                if positions.numel():
                    choices[positions] = torch.multinomial(
                        probabilities, positions.numel(), True, generator=generator
                    )
        self.encoder_index[rows] = torch.nn.functional.one_hot(choices, 3).float()
        smpl = choices == 2
        self.encoder_index[rows, 0] = torch.where(smpl, 1.0, self.encoder_index[rows, 0])
        teleop = torch.rand(rows.numel(), device=self._device, generator=generator)
        self.encoder_index[rows, 1] = torch.where(
            smpl & (teleop < self.cfg.params.teleop_sample_prob_when_smpl),
            1.0,
            self.encoder_index[rows, 1],
        )

    def _update_command(self) -> None:
        self._require_tensor_storage()
        super()._update_command()
        self.running_ref_root_height.lerp_(self.anchor_pos_w[:, 2], 0.1)
        self._tokenizer_rows = None
        self._tokenizer_mask = None
        self._tokenizer_valid = False

    def get_tokenizer_observations(self) -> torch.Tensor:
        self._require_tensor_storage()
        if not self._tokenizer_valid:
            raise RuntimeError("SONIC tokenizer must be computed by the observation manager first")
        return self.tokenizer_buffer

    def _motion_packet(self, frames) -> torch.Tensor:
        self._require_tensor_storage()
        # SONIC 同时读取每 lane 十帧 future reference，不复用上游 N 行 reset scratch。
        packet = self._gather_motion_rows(
            self._motion_features, getattr(self, "_motion_features_uva", None), frames
        )
        mask = self._speed_reset_mask
        if mask is not None:
            # First packet of a resample: draw the new episodes' speeds, then
            # scale the reset state's velocities (robot state and reference).
            self._speed_reset_mask = None
            lo, hi = self._reference_speed_bounds
            draw = torch.rand(
                self.num_envs, device=self._device, generator=self._env.rng.generator
            ) * (hi - lo) + lo
            self._reference_speed.copy_(torch.where(mask, draw, self._reference_speed))
            self._reference_frac.masked_fill_(mask, 0.0)
            packet = packet * self._velocity_scale(self._reference_speed)
        return packet

    def _resample_command(self, reset_mask, *, fixed_shape=False):
        if self._reference_speed is None:
            return super()._resample_command(reset_mask, fixed_shape=fixed_shape)
        self._speed_reset_mask = reset_mask
        try:
            return super()._resample_command(reset_mask, fixed_shape=fixed_shape)
        finally:
            self._speed_reset_mask = None

    def _refresh_motion_torch(self) -> None:
        if self._reference_speed is None:
            return super()._refresh_motion_torch()
        self._ingest_motion_packet_mask(
            self._tensor_all_reset_mask, self.reference_packet(self._reference_zero_offset)
        )

    def _step_tensor_sampler(self) -> torch.Tensor:
        if self._reference_speed is None:
            return super()._step_tensor_sampler()
        # MotionSampler.step_full with a per-env fractional advance of s frames.
        sampler = self.tensor_sampler
        active = ~self._env.reset_buf
        current = sampler.current_frames
        clip_ends = sampler._frame_clip_ends.index_select(0, current).to(current.dtype)
        relax = self.cfg.params.lag_phase_relax
        if relax is not None:
            delta = (self.anchor_pos_w - self.robot_anchor_pos_w)[:, :2]
            w, x, y, z = self.anchor_quat_w.unbind(-1)
            yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
            lag = delta[:, 0] * torch.cos(yaw) + delta[:, 1] * torch.sin(yaw)
            speed = 1.0 - 0.75 * torch.clamp(lag / float(relax), 0.0, 1.0)
            self._reference_speed.copy_(torch.where(active, speed, self._reference_speed))
        position = self._reference_frac + self._reference_speed
        advance = torch.floor(position)
        nxt = current + torch.where(active, advance.to(current.dtype), torch.zeros_like(current))
        done = (nxt > clip_ends) & active
        frames = torch.minimum(nxt, clip_ends)
        frac = torch.where(active, position - advance, self._reference_frac)
        self._reference_frac.copy_(torch.where(frames >= clip_ends, torch.zeros_like(frac), frac))
        current.copy_(frames)
        sampler.current_clip_end_frames.copy_(
            torch.where(active, clip_ends, sampler.current_clip_end_frames)
        )
        self.time_steps.copy_(frames)
        return done

    def compute(self, *args, **kwargs):
        self._require_tensor_storage()
        return super().compute(*args, **kwargs)

    def post_compute(self) -> None:
        self._require_tensor_storage()
        super().post_compute()


FlashMimicMotionParamsCfg = SonicTensorMotionParamsCfg
FlashMimicMotionCommandCfg = SonicTensorMotionCommandCfg
FlashMimicMotionCommand = SonicTensorMotionCommand
