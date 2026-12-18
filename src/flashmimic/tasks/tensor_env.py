"""官方 FlashSAC 的归一化动作边界，物理 SONIC MDP 保持 release 单位。"""

from __future__ import annotations

import contextlib
import json
import math
import os
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from unilab.envs.manager_based_rl_env import ManagerBasedRlEnv

from flashmimic.utils import atomic_json
from flashmimic.tasks.constants import support_feature_groups

from .actions import SONIC_ACTION_SCALE, SONIC_POLICY_TO_JOINT
from .device_checks import require
from .observations import SONIC_ACTOR_OBSERVATION_DIM, SONIC_CRITIC_OBSERVATION_DIM
from .tensor_actions import normalized_action_parameters
from .tensor_command import SonicTensorMotionCommand
from .tensor_observations import (
    SUPERMIMIC_ACTOR_LAYOUT,
    SUPERMIMIC_ACTOR_OBS_DIM,
    SUPERMIMIC_GOAL_DIM,
    SUPERMIMIC_REFERENCE_JOINT_SLICE,
    critic_goal_gravity_width_delta,
)

SONIC_NORMALIZED_ACTION_GAIN = 20.0
SONIC_FLASHSAC_OBSERVATION_DIM = SONIC_ACTOR_OBSERVATION_DIM + 1761
SONIC_REFERENCE_JOINT_SLICE = slice(
    SONIC_ACTOR_OBSERVATION_DIM + 3, SONIC_ACTOR_OBSERVATION_DIM + 32
)
# Both actor layouts (930D proprio and 1749D SuperMimic) start with base_ang_vel (10x3) then
# joint_pos (10x29, history oldest->newest) = q - default - default_bias in policy order
# (tensor_observations.sonic_joint_pos_rel). The newest frame is the current q the actor sees.
SONIC_ACTOR_JOINT_POS_SLICE = slice(30 + 290 - 29, 30 + 290)


class SonicTensorFlashSACEnv(ManagerBasedRlEnv):
    """Replay/Q 使用 ±1；历史保存 SONIC 命令，控制和 reward 沿用 ±20 裁剪。

    此映射不修改官方 actor 的概率分布。entropy/temperature 均在归一化
    动作坐标中计算，与旧 SONIC 的 ``20*tanh(raw/20)`` 配方不同。
    reference_residual 使用完整原始参考姿态加有界残差，不复现历史模态瓶颈。
    """

    def __init__(self, cfg, backend, num_envs):
        self._initialize_step_health(num_envs)
        super().__init__(cfg, backend, num_envs)
        # Critic may append trailing displacement-error terms (2D each) without changing actor dim.
        # Unit-test stubs mock the base env without an observation manager: no optional terms then.
        manager = getattr(self, "observation_manager", None)
        critic_names = list(manager.active_terms["critic"]) if manager is not None else []
        # Optional reward-group scalar channel (1D) must appear as the final critic column.
        group = int(bool(critic_names) and critic_names[-1] == "reward_group_global")
        names = critic_names[: len(critic_names) - group]
        # Contact-support terms follow displacement errors (before any optional reward-group channel).
        # Strip only the validated terminal term; misplaced support remains an error.
        support = 0
        if "body_support" in names:
            if names[-1] != "body_support":
                raise ValueError("Body-support critic term must follow displacement errors")
            term = manager.get_term_cfg("critic", "body_support")
            support = (
                support_feature_groups(term.params.get("include_log_force", False))
                * len(term.params["body_names"])
                * max(1, int(getattr(term, "history_length", 1)))
            )
            names = names[:-1]
        extra = [name for name in names if name.startswith("displacement_error")]
        if names[len(names) - len(extra):] != extra:
            raise ValueError("Displacement-error critic terms must be trailing")
        # Actor may use the 1749D pure-proprioceptive layout (no tokenizer); reference q slice follows layout.
        actor_names = list(manager.active_terms[cfg.policy_observation_group]) if manager is not None else []
        self._sonic_actor_term_names = actor_names
        self._sonic_uses_tokenizer_obs = bool(
            cfg.policy_observation_group == "tokenizer"
            or cfg.critic_observation_group == "tokenizer"
            or "tokenizer" in actor_names
            or "tokenizer" in critic_names
        )
        from .step_graph import _env_flag

        _skip_tok_opt_in = _env_flag(
            "FLASHMIMIC_SKIP_UNUSED_TOKENIZER",
            _env_flag("FLASHMIMIC_STEP_GRAPH", True),
        )
        self._sonic_skip_unused_tokenizer = bool(
            _skip_tok_opt_in and not self._sonic_uses_tokenizer_obs
        )
        self._sonic_actor_obs_dim = SONIC_FLASHSAC_OBSERVATION_DIM
        self._sonic_reference_slice = SONIC_REFERENCE_JOINT_SLICE
        if "goal" in actor_names:
            if actor_names != [name for name, _ in SUPERMIMIC_ACTOR_LAYOUT]:
                raise ValueError(f"SuperMimic actor layout mismatch: {actor_names}")
            self._sonic_actor_obs_dim = SUPERMIMIC_ACTOR_OBS_DIM
            self._sonic_reference_slice = SUPERMIMIC_REFERENCE_JOINT_SLICE
        expected = {
            "obs": self._sonic_actor_obs_dim,
            "critic": (
                SONIC_CRITIC_OBSERVATION_DIM + critic_goal_gravity_width_delta(names)
                + 2 * len(extra) + support + group
            ),
        }
        if self.obs_groups_spec != expected:
            raise ValueError(f"FlashSAC SONIC observation dimensions must be {expected}")
        if self.action_manager.total_action_dim != 29:
            raise ValueError("FlashSAC SONIC requires 29 release-order actions")
        if cfg.actions["joint_pos"].action_clip_value != SONIC_NORMALIZED_ACTION_GAIN:
            raise ValueError("FlashSAC action gain must equal the SONIC input clip ±20")
        self._sonic_last_base_action = torch.zeros(
            (num_envs, 29), dtype=torch.float32, device=self.device
        )
        self._sonic_vec_reward_matrix: torch.Tensor | None = None
        self._sonic_vec_reward_buf: torch.Tensor | None = None
        self._sonic_vec_reward_assignment: dict[str, list[str]] | None = None
        self._configure_normalized_action_mapping(cfg.actions["joint_pos"])
        self._sonic_episode_health = None
        self._publish_step_health()

    def _configure_normalized_action_mapping(self, action_cfg) -> None:
        mode, gain = normalized_action_parameters(action_cfg)
        self._sonic_normalized_action_mode = mode
        self._sonic_normalized_action_gain = gain
        gmax = getattr(action_cfg, "normalized_action_gain_max", None)
        self._sonic_normalized_action_gain_max = None if gmax is None else float(gmax)
        bound = getattr(action_cfg, "normalized_action_atanh_bound", None)
        self._sonic_normalized_action_atanh_bound = None if bound is None else float(bound)
        self._sonic_normalized_action_gain_max_gate = getattr(action_cfg, "normalized_action_gain_max_gate", None)
        self._sonic_gate_joint_slice = None
        if mode == "direct":
            return
        command = self.command_manager.get_term(getattr(action_cfg, "command_name", "motion"))
        if command.future_offsets[0] != 0:
            raise ValueError("reference residual requires the current reference frame")
        order = torch.tensor(SONIC_POLICY_TO_JOINT, device=self.device)
        default = command._sonic_default_joint_pos
        if (
            default.shape not in {(29,), (self.num_envs, 29)}
            or default.device != self.device
            or default.dtype != torch.float32
            or not bool(torch.isfinite(default).all())
        ):
            raise ValueError("reference residual requires finite float32 default joint positions")
        self._sonic_reference_default = default.index_select(-1, order)
        self._sonic_reference_scale = torch.tensor(
            SONIC_ACTION_SCALE.copy(), device=self.device, dtype=torch.float32
        )
        tau = getattr(action_cfg, "reference_velocity_feedforward", 0.0)
        if isinstance(tau, bool) or not isinstance(tau, (int, float)) or not 0.0 <= float(tau) <= 0.2:
            raise ValueError("reference_velocity_feedforward must be a time constant in [0, 0.2] s")
        self._sonic_reference_velocity_tau = float(tau)
        noise = float(getattr(action_cfg, "execution_noise_std", 0.0) or 0.0)
        if not math.isfinite(noise) or not 0.0 <= noise <= 5.0:
            raise ValueError("execution_noise_std must be finite and in [0, 5]")
        evaluating = getattr(command.cfg.params, "evaluation_clip_indices", None) is not None
        self._sonic_execution_noise_configured = noise
        self._sonic_execution_noise_std = 0.0 if evaluating else noise
        self._sonic_reference_velocity_scale = 1.0
        if self._sonic_reference_velocity_tau > 0.0:
            if getattr(self, "_sonic_reference_slice", None) == SONIC_REFERENCE_JOINT_SLICE:
                # Release tokenizer layout: q for 10 frames, then qdot for 10 frames; frame-0 qdot.
                self._sonic_reference_velocity_slice = slice(
                    SONIC_REFERENCE_JOINT_SLICE.start + 290, SONIC_REFERENCE_JOINT_SLICE.stop + 290
                )
            elif getattr(self, "_sonic_reference_slice", None) == SUPERMIMIC_REFERENCE_JOINT_SLICE:
                if getattr(command.cfg.params, "supermimic_goal_dt", None) not in (None, 0.02):
                    raise ValueError("reference_velocity_feedforward reads the t+1 goal frame; needs supermimic_goal_dt None")
                # SuperMimic goal: per future frame [dpos 3, rot6 6, lin vel 3, ang vel 3, q 29, 0.1*qd 29];
                # the first block is the next control frame (t+1). Its qdot is the reference velocity
                # over the coming control interval; undo the 0.1 goal scaling.
                start = SUPERMIMIC_ACTOR_OBS_DIM - SUPERMIMIC_GOAL_DIM + 44
                self._sonic_reference_velocity_slice = slice(start, start + 29)
                self._sonic_reference_velocity_scale = 10.0
            else:
                raise ValueError("reference velocity feedforward needs the tokenizer or SuperMimic actor layout")
        if self._sonic_normalized_action_gain_max_gate == "tracking_error":
            names = getattr(self, "_sonic_actor_term_names", [])
            if getattr(self, "_sonic_reference_slice", None) not in (
                SONIC_REFERENCE_JOINT_SLICE, SUPERMIMIC_REFERENCE_JOINT_SLICE
            ) or (names and names[:2] != ["base_ang_vel", "joint_pos"]):
                raise ValueError("tracking_error gate needs actor terms base_ang_vel, joint_pos first")
            self._sonic_gate_joint_slice = SONIC_ACTOR_JOINT_POS_SLICE

    def normalized_to_physical_action(self, actions: torch.Tensor) -> torch.Tensor:
        gain = getattr(self, "_sonic_normalized_action_gain", SONIC_NORMALIZED_ACTION_GAIN)
        if getattr(self, "_sonic_normalized_action_mode", "direct") == "direct":
            last_base = getattr(self, "_sonic_last_base_action", None)
            if isinstance(last_base, torch.Tensor):
                last_base.zero_()
            return actions * gain
        state = self.state
        if state is None:
            state = self.init_state()
        observations = state.obs.get("obs")
        if (
            not isinstance(observations, torch.Tensor)
            or observations.shape
            != (self.num_envs, getattr(self, "_sonic_actor_obs_dim", SONIC_FLASHSAC_OBSERVATION_DIM))
            or observations.device != self.device
            or observations.dtype != torch.float32
        ):
            raise ValueError("reference residual requires the raw 2691D actor observation")
        # 直接取 actor 本轮可见的当前 q；不绕过观测读取另一个 command 时钟。
        reference = observations[
            :, getattr(self, "_sonic_reference_slice", SONIC_REFERENCE_JOINT_SLICE)
        ]
        base = (reference - self._sonic_reference_default) / self._sonic_reference_scale
        tau = getattr(self, "_sonic_reference_velocity_tau", 0.0)
        if tau > 0.0:
            reference_velocity = observations[:, self._sonic_reference_velocity_slice] * getattr(
                self, "_sonic_reference_velocity_scale", 1.0
            )
            base_with_vff = base + tau * reference_velocity / self._sonic_reference_scale
        else:
            base_with_vff = base
        last_base = getattr(self, "_sonic_last_base_action", None)
        if (
            isinstance(last_base, torch.Tensor)
            and last_base.shape == base_with_vff.shape
            and last_base.device == base_with_vff.device
        ):
            last_base.copy_(base_with_vff)
        else:
            self._sonic_last_base_action = base_with_vff.detach().clone()
        physical = base_with_vff
        bound = getattr(self, "_sonic_normalized_action_atanh_bound", None)
        if bound is None:
            physical = physical + gain * actions
        else:
            residual = gain * torch.atanh(actions.clamp(-1.0 + 1e-6, 1.0 - 1e-6))
            physical = physical + residual.clamp(-bound, bound)
        gmax = getattr(self, "_sonic_normalized_action_gain_max", None)
        if gmax is not None:
            outer = (gmax - gain) * actions * actions.square()
            joint_slice = getattr(self, "_sonic_gate_joint_slice", None)
            if joint_slice is not None:
                # obs joint_pos is q - default (policy order), base is (q_ref - default)/scale: e in residual units.
                error = (observations[:, joint_slice] / self._sonic_reference_scale - base).abs()
                outer = outer * (error / gain).clamp(0.0, 1.0)
            physical = physical + outer
        noise = getattr(self, "_sonic_execution_noise_std", 0.0)
        if noise > 0.0:
            physical = physical + noise * torch.randn_like(physical)
        require(
            self,
            torch.isfinite(physical).all(),
            "sonic_reference_residual_finite",
            "reference residual physical actions contain NaN or Inf",
        )
        return physical

    def _initialize_step_health(self, num_envs: int) -> None:
        self._sonic_forward_calls = 0
        self._sonic_started_at = time.time()
        self._sonic_health_num_envs = num_envs
        self._sonic_health_path = None
        health_root = os.environ.get("FLASHMIMIC_ENV_HEALTH_ROOT")
        if health_root:
            self._sonic_health_rank = int(
                os.environ.get("UNILAB_DP_RANK", os.environ.get("RANK", "0"))
            )
            self._sonic_health_world_size = int(
                os.environ.get("UNILAB_DP_WORLD_SIZE", os.environ.get("WORLD_SIZE", "1"))
            )
            self._sonic_health_path = (
                Path(health_root).resolve()
                / f"env-{os.getpid()}-rank-{self._sonic_health_rank}.json"
            )
            self._sonic_health_path.parent.mkdir(parents=True, exist_ok=True)

    def _publish_step_health(self, *, close_completed=False, close_error=None) -> None:
        health_path = getattr(self, "_sonic_health_path", None)
        if health_path is None:
            return
        episode_health = getattr(self, "_sonic_episode_health", None)
        latest = episode_health.latest if episode_health is not None else None
        if latest is not None and latest["forward_calls"] != getattr(
            self, "_health_history_call", None
        ):
            history = health_path.parent / "episode-history"
            history.mkdir(exist_ok=True)
            with (history / health_path.with_suffix(".jsonl").name).open("a") as stream:
                stream.write(json.dumps({"updated_at": time.time(), **latest}) + "\n")
            self._health_history_call = latest["forward_calls"]
        atomic_json(
            health_path,
            {
                "schema": "sonic.env-step-health.v1",
                "pid": os.getpid(),
                "rank": self._sonic_health_rank,
                "world_size": self._sonic_health_world_size,
                "normalized_action_mode": getattr(self, "_sonic_normalized_action_mode", "direct"),
                "normalized_action_gain": getattr(
                    self, "_sonic_normalized_action_gain", SONIC_NORMALIZED_ACTION_GAIN
                ),
                "normalized_action_gain_max": getattr(self, "_sonic_normalized_action_gain_max", None),
                "normalized_action_atanh_bound": getattr(self, "_sonic_normalized_action_atanh_bound", None),
                "normalized_action_gain_max_gate": getattr(self, "_sonic_normalized_action_gain_max_gate", None),
                "execution_noise_std": getattr(self, "_sonic_execution_noise_configured", 0.0),
                "execution_noise_active": getattr(self, "_sonic_execution_noise_std", 0.0) > 0.0,
                "num_envs": self._sonic_health_num_envs,
                "forward_calls": self._sonic_forward_calls,
                "interactions": self._sonic_health_num_envs * self._sonic_forward_calls,
                "started_at": self._sonic_started_at,
                "updated_at": time.time(),
                "closed": getattr(self, "_sonic_closed", False),
                "close_completed": close_completed,
                "close_error": close_error,
                "cuda_close_memory": getattr(self, "_sonic_cuda_close_memory", None),
                "learning_health": (
                    self._sonic_episode_health.latest
                    if getattr(self, "_sonic_episode_health", None) is not None
                    else None
                ),
            },
        )

    @property
    def action_space(self) -> gym.spaces.Box:
        return gym.spaces.Box(-1.0, 1.0, shape=(29,), dtype=np.float32)

    def _get_step_graph(self):
        if not hasattr(self, "_sonic_step_graph"):
            from .step_graph import StepGraphConfig, StepGraphController

            cfg = StepGraphConfig.from_env()
            if cfg.any_enabled:
                self._sonic_step_graph = StepGraphController(self, cfg)
            else:
                self._sonic_step_graph = None
        return self._sonic_step_graph

    def step_graph_stats(self) -> dict | None:
        ctrl = getattr(self, "_sonic_step_graph", None)
        return None if ctrl is None else ctrl.stats()

    def enable_vector_reward_channels(
        self, channel_terms: dict[str, tuple[str, ...]] | None = None
    ) -> dict[str, list[str]]:
        """Enable 4-channel physical reward decomposition for Vector-C51 training.

        Projects ``reward_manager.step_rewards * scale`` onto 4 disjoint physical channels
        (``r_root``, ``r_body``, ``r_foot``, ``r_reg``) without modifying ``RewardGraph``
        or the total scalar reward buffer.
        """
        from flashmimic.algorithms.vector_c51 import (
            NUM_VECTOR_CHANNELS,
            build_reward_channel_matrix,
        )

        rm = getattr(self, "reward_manager", None)
        if rm is None:
            raise RuntimeError("enable_vector_reward_channels requires an initialized reward_manager")
        matrix, assignment = build_reward_channel_matrix(
            rm.step_reward_names,
            device=self.device,
            channel_terms=channel_terms,
        )
        self._sonic_vec_reward_matrix = matrix
        self._sonic_vec_reward_buf = torch.zeros(
            (self.num_envs, NUM_VECTOR_CHANNELS), dtype=torch.float32, device=self.device
        )
        self._sonic_vec_reward_assignment = assignment
        return assignment

    @torch.no_grad()
    def compute_vector_rewards(self) -> torch.Tensor:
        """Return latest ``(num_envs, 4)`` FP32 channel rewards from ``reward_manager.step_rewards``."""
        if self._sonic_vec_reward_matrix is None or self._sonic_vec_reward_buf is None:
            raise RuntimeError("compute_vector_rewards called before enable_vector_reward_channels()")
        from flashmimic.algorithms.vector_c51 import compute_vector_rewards_from_manager

        return compute_vector_rewards_from_manager(
            self.reward_manager,
            float(self.step_dt),
            self._sonic_vec_reward_matrix,
            out=self._sonic_vec_reward_buf,
        )

    def step(self, actions: torch.Tensor):
        if getattr(self, "_sonic_closed", False):
            raise RuntimeError("SONIC tensor FlashSAC environment is closed")
        if not isinstance(actions, torch.Tensor):
            raise TypeError("FlashSAC normalized actions must be torch.Tensor")
        if actions.shape != (self.num_envs, 29):
            raise ValueError("FlashSAC normalized actions must have shape (num_envs,29)")
        if actions.dtype != torch.float32 or not actions.is_contiguous():
            raise TypeError("FlashSAC normalized actions must be contiguous float32")
        if actions.device != self.device:
            raise ValueError("FlashSAC normalized actions must be on the environment device")
        ctrl = self._get_step_graph()
        ag = ctrl.action_graph if ctrl is not None and ctrl.active else None
        if ag is not None and ag.can_stage():
            ag.static_norm_actions.copy_(actions)
            ag.staged = True
            try:
                result = super().step(ag.static_physical_actions)
            finally:
                ag.staged = False
            self._sonic_forward_calls = getattr(self, "_sonic_forward_calls", 0) + 1
            if self._sonic_forward_calls % 100 == 0:
                self._publish_step_health()
            return result
        require(
            self,
            torch.isfinite(actions).all(),
            "sonic_normalized_action_finite",
            "FlashSAC normalized actions contain NaN or Inf",
        )
        require(
            self,
            (actions.abs() <= 1.0).all(),
            "sonic_normalized_action_range",
            "FlashSAC normalized actions exceed ±1",
        )
        physical = self.normalized_to_physical_action(actions)
        result = super().step(physical)
        self._sonic_forward_calls = getattr(self, "_sonic_forward_calls", 0) + 1
        if self._sonic_forward_calls % 100 == 0:
            self._publish_step_health()
        return result

    def _record_action_finite(self, actions: torch.Tensor) -> None:
        ctrl = getattr(self, "_sonic_step_graph", None)
        ag = ctrl.action_graph if ctrl is not None and ctrl.active else None
        if ag is not None and ag.staged:
            return
        super()._record_action_finite(actions)

    def apply_action(self, actions: torch.Tensor, state):
        ctrl = getattr(self, "_sonic_step_graph", None)
        ag = ctrl.action_graph if ctrl is not None and ctrl.active else None
        if ag is not None and ag.staged:
            base_record = super()._record_action_finite
            base_apply = super().apply_action

            def _eager_staged():
                require(
                    self,
                    torch.isfinite(ag.static_norm_actions).all(),
                    "sonic_normalized_action_finite",
                    "FlashSAC normalized actions contain NaN or Inf",
                )
                require(
                    self,
                    (ag.static_norm_actions.abs() <= 1.0).all(),
                    "sonic_normalized_action_range",
                    "FlashSAC normalized actions exceed ±1",
                )
                physical = self.normalized_to_physical_action(ag.static_norm_actions)
                ag.static_physical_actions.copy_(physical)
                base_record(ag.static_physical_actions)
                return base_apply(ag.static_physical_actions, state)

            return ag.execute_staged(_eager_staged)
        return super().apply_action(actions, state)

    def _compute_termination_and_reset_flags(self) -> None:
        ctrl = self._get_step_graph()
        tg = ctrl.term_graph if ctrl is not None and ctrl.active else None
        if tg is None or not tg.stats.enabled:
            return super()._compute_termination_and_reset_flags()
        return tg.compute(super()._compute_termination_and_reset_flags)

    def _compute_rewards(self):
        ctrl = self._get_step_graph()
        rg = ctrl.reward_graph if ctrl is not None and ctrl.active else None
        if rg is not None and rg.stats.enabled:
            return rg.compute(super()._compute_rewards)
        return super()._compute_rewards()

    def _apply_runtime_events(self) -> None:
        ctrl = self._get_step_graph()
        rg = ctrl.read_graph if ctrl is not None and ctrl.active else None
        if rg is not None and rg.post_push_fast_path_ready:
            self.event_manager.apply(mode="step", dt=self.step_dt)
            self.scene._invalidate_state_reads()
            if not rg.refresh_after_push_graph():
                self._refresh_tensor_reads_after_mutation()
            return
        super()._apply_runtime_events()

    def _prepare_command_update(self):
        ctrl = self._get_step_graph()
        if ctrl is not None and ctrl.active and ctrl.can_bypass_command_reset_scope():
            ctrl._command_dt_deferred = True
            self._reset_state._last_commit_had_writes = False
            return contextlib.nullcontext()
        if ctrl is not None:
            ctrl._command_dt_deferred = False
        return super()._prepare_command_update()

    def _compute_commands(self) -> None:
        ctrl = self._get_step_graph()
        deferred = bool(ctrl._command_dt_deferred) if ctrl is not None else False
        if ctrl is not None:
            ctrl._command_dt_deferred = False
        cg = ctrl.cmd_graph if ctrl is not None and ctrl.active else None
        base_compute = super()._compute_commands
        if cg is None or not cg.stats.enabled:
            if deferred:
                self._command_dt.fill_(self.step_dt)
                self._command_dt.masked_fill_(self.reset_buf, 0.0)
            return base_compute()
        if deferred:
            def _eager_cmd():
                self._command_dt.fill_(self.step_dt)
                self._command_dt.masked_fill_(self.reset_buf, 0.0)
                return base_compute()
            return cg.compute(_eager_cmd, dt_deferred=True)
        return cg.compute(base_compute, dt_deferred=False)

    def _post_compute_commands(self) -> None:
        ctrl = self._get_step_graph()
        cpg = ctrl.cmd_post_graph if ctrl is not None and ctrl.active else None
        if cpg is None or not cpg.stats.enabled:
            return super()._post_compute_commands()
        return cpg.compute(super()._post_compute_commands)

    def _compute_observations(self):
        eager = super()._compute_observations
        if not hasattr(self, "_sonic_obs_graph"):
            self._sonic_obs_graph = None
            from .step_graph import _env_flag

            if self.device.type == "cuda" and _env_flag("FLASHMIMIC_OBS_GRAPH", True):
                from .obs_graph import ObsGraph

                self._sonic_obs_graph = ObsGraph(
                    self.observation_manager,
                    self.command_manager.get_term("motion"),
                    self.device,
                    shadow=_env_flag("FLASHMIMIC_OBS_GRAPH_SHADOW", False),
                )
        graph = self._sonic_obs_graph
        return eager() if graph is None else graph.compute(eager)

    def update_state(self, state):
        ctrl = self._get_step_graph()
        rg = ctrl.read_graph if ctrl is not None and ctrl.active else None
        if rg is not None and rg.stats.enabled:
            timing = state.info.setdefault("timing", {})
            boundary_started = time.perf_counter()
            self.scene._invalidate_state_reads()
            with self.scene._scoped_state_reads():
                read_plan = self.scene.read_plan
                if read_plan is not None and not read_plan.ready:
                    if not rg.refresh_read_boundary():
                        read_plan.refresh()
                timing["update_state_read_boundary_ms"] = (
                    time.perf_counter() - boundary_started
                ) * 1000.0
                result = self._update_state_in_read_phase(state)
        else:
            result = super().update_state(state)
        health = getattr(self, "_sonic_episode_health", None)
        if health is not None:
            physical = self.action_manager.action.clamp(-20, 20)
            previous = self.action_manager.prev_action.clamp(-20, 20)
            health.update(
                result.reward,
                result.terminated,
                result.truncated,
                physical / SONIC_NORMALIZED_ACTION_GAIN,
                physical,
                previous,
                {
                    name: (
                        self.termination_manager.get_term(name)
                        if hasattr(self.termination_manager, "get_term")
                        else self.termination_manager._term_dones[name]
                    )
                    for name in self.termination_manager.active_terms
                },
            )
        return result

    def close(self) -> None:
        """Release motion owners before a retained builder probe outlives close."""
        if getattr(self, "_sonic_closed", False):
            return
        self._sonic_closed = True
        manager = getattr(self, "command_manager", None)
        commands = (
            [manager.get_term(name) for name in manager.active_terms] if manager is not None else []
        )
        close_completed = False
        close_error = None
        try:
            try:
                try:
                    diagnostics = getattr(self, "_sonic_diagnostics", None)
                    if diagnostics is not None:
                        try:
                            diagnostics.close()
                        except Exception as exc:
                            # UniRL随后仍须释放inference/replay IPC；监督器读取
                            # close_error并拒绝结算为成功，不把纯记录I/O异常吞掉。
                            close_error = f"CollectorDiagnostics {type(exc).__name__}: {exc}"
                finally:
                    self._sonic_obs_graph = None
                    step_graph = getattr(self, "_sonic_step_graph", None)
                    if step_graph is not None:
                        if step_graph.active:
                            print(
                                "[StepGraph:summary] " + json.dumps(step_graph.stats(), sort_keys=True),
                                flush=True,
                            )
                        step_graph.close()
                    self._sonic_step_graph = None
                    super().close()
            finally:
                for command in commands:
                    if isinstance(command, SonicTensorMotionCommand):
                        command.release_tensor_storage()
            # The learner keeps its closed dimension probe alive. Its allocator
            # cache cannot be reused by the spawned collector process. Return
            # only unused blocks here, after dropping all task table owners;
            # live learner/replay tensors remain allocated and untouched.
            if self.device.type == "cuda":
                with torch.cuda.device(self.device):
                    torch.cuda.synchronize(self.device)
                    self._sonic_cuda_close_memory = {
                        "allocated_before": torch.cuda.memory_allocated(self.device),
                        "reserved_before": torch.cuda.memory_reserved(self.device),
                    }
                    torch.cuda.empty_cache()
                    self._sonic_cuda_close_memory.update(
                        allocated_after=torch.cuda.memory_allocated(self.device),
                        reserved_after=torch.cuda.memory_reserved(self.device),
                    )
            close_completed = close_error is None
        except BaseException as exc:
            close_error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self._publish_step_health(close_completed=close_completed, close_error=close_error)


FlashMimicG1Env = SonicTensorFlashSACEnv
