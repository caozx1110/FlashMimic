"""Flat FlashSAC update cycle (contention-amortized UTD=2, PER-alpha curriculum, dual-channel EE).

No simulator calls or policy input assembly inside the learner. In concurrent
mode the sampled batch precedes the physics step, and the ring publish follows
both streams. No concurrent reads of a writing replay slot or updating actor.
"""

import math
import time

import torch

from flashmimic.robots import from_cfg


def make_learner(cfg, critic_dim, obs_dim=None, *, spec=None, device="cuda:0"):
    from flashmimic.algorithms.builder import (
        apply_configured_critic_expansion,
        apply_fastsac_paper_options,
        apply_fixed_reward_denominator,
    )
    from flashmimic.algorithms.flashsac_learner import SonicFlashSACLearner
    from flashmimic.algorithms.fast_learner_ops import install_fast_learner_ops
    from flashmimic.algorithms.fast_param_ops import install_fast_param_ops
    from flashmimic.algorithms.muon import apply_muon_optimizer
    from flashmimic.algorithms.straight_through import install_tanh_gradient, parse_tanh_gradient

    spec = from_cfg(cfg if spec is None else spec)
    algo = cfg["algo"]
    ap = algo["algo_params"]
    params = {**algo, **ap}
    keys = """gamma tau actor_lr critic_lr actor_hidden_dim critic_hidden_dim
        actor_num_blocks critic_num_blocks num_atoms critic_min_v critic_max_v
        temp_initial_value temp_target_sigma temp_target_entropy actor_bc_alpha
        actor_noise_zeta_mu actor_noise_zeta_max actor_config c51_per actor_ema_half_lives
        learning_rate_init learning_rate_peak learning_rate_end learning_rate_warmup_steps
        learning_rate_decay_steps lr_cosine_power critic_lr_scale temperature_lr temperature_lr_end min_log_temp
        normalize_reward normalized_g_max n_step obs_normalization amp_dtype use_compile
        compile_full_objectives compile_options compile_native_batch_norm
        compile_in_graph_batch_norm single_path_actor_next_obs use_learner_cuda_graph
        actor_update_every use_whole_cycle_cuda_graph actor_normalize_parameters
        critic_normalize_parameters critic_single_batch_bn crossq_joint_bn crossq_use_target_net""".split()
    eff_obs_dim = spec.actor_dim if obs_dim is None else int(obs_dim)
    learner = SonicFlashSACLearner(
        obs_dim=eff_obs_dim, action_dim=spec.dof, critic_obs_dim=critic_dim, device=device,
        use_amp=cfg["training"]["use_amp"], **{k: params[k] for k in keys if k in params},
    )
    learner.robot_spec = spec
    learner.explicit_target_entropy = ap.get("temp_target_entropy")
    apply_fixed_reward_denominator(learner, ap["reward_denominator_fixed"])
    apply_configured_critic_expansion(learner, algo)
    learner.configure_gamma_ramp(ap["gamma_ramp"])
    learner.configure_target_entropy_anneal(ap["temp_target_entropy_anneal"])
    opt_keys = (
        "optimizer_betas", "optimizer_weight_decay", "temperature_weight_decay",
        "actor_log_std_bounds", "q_aggregation", "critic_target_reduction",
    )
    apply_fastsac_paper_options(learner, **{k: ap.get(k) for k in opt_keys})
    apply_muon_optimizer(learner, ap.get("muon"))
    install_tanh_gradient(learner, parse_tanh_gradient(ap.get("tanh_gradient")))
    install_fast_param_ops(learner)
    install_fast_learner_ops(learner)
    return learner


class FlashSAC:
    def __init__(
        self,
        cfg,
        critic_dim=None,
        *,
        obs_dim=None,
        spec=None,
        direct_mirror=False,
        fused_add_step=False,
        fast_pipeline=False,
        env_steps_per_update=1,
        updates_per_env_step=1,
    ):
        from unilab.rl.runtime.offpolicy.warmup import OffPolicyWarmupContext

        from flashmimic.algorithms.c51_per import parse_c51_per_config
        from flashmimic.algorithms.inference import SingleProcessInferenceEngine
        from flashmimic.algorithms.replay import (
            InProcessDeviceReplayBuffer,
            build_replay_batch_transform,
        )

        self.spec = from_cfg(cfg if spec is None else spec)
        if critic_dim is None:
            sup = cfg["env"]["observations"]["critic"]["terms"]["body_support"]["params"]["body_names"]
            env_c = cfg.get("env") or {}
            fm_c = cfg.get("flashmimic") or {}
            extra_c = 1 if env_c.get("critic_time_left_scale", fm_c.get("critic_time_left_scale")) is not None else 0
            critic_dim = self.spec.critic_dim(len(sup)) + extra_c
        eff_obs_dim = self.spec.actor_dim if obs_dim is None else int(obs_dim)
        act_dim = self.spec.dof
        algo = cfg["algo"]
        ap = algo["algo_params"]
        self.n = n = algo["num_envs"]
        self.obs_dim = eff_obs_dim
        self.batch = algo["batch_size"]
        compact_replay = ap.get("compact_replay", cfg["training"].get("compact_replay", False))
        # Compact sampling needs a committed successor even for a one-step tail.
        self.learning_starts = algo["learning_starts"]
        if compact_replay:
            self.learning_starts = max(2, self.learning_starts)
        self.direct_mirror = bool(direct_mirror)
        self.fused_add_step = bool(fused_add_step)
        self.fast_pipeline = bool(fast_pipeline)
        self.env_steps_per_update = int(env_steps_per_update)
        self.updates_per_env_step = int(updates_per_env_step)
        if self.updates_per_env_step < 1:
            raise ValueError("updates_per_env_step must be >= 1")
        self._fast_explore = None
        self._ev_sample = torch.cuda.Event() if self.fast_pipeline else None
        self.learner = make_learner(cfg, critic_dim, obs_dim=self.obs_dim, spec=self.spec)
        self.ring = InProcessDeviceReplayBuffer(
            capacity=n * algo["replay_buffer_n"], num_envs=n, obs_dim=self.obs_dim, action_dim=act_dim,
            critic_dim=critic_dim, sample_count=self.batch, batch_size=self.batch, device="cuda:0",
            storage_dtype="float16", n_step=ap["n_step"], triton_pack=True, vec_reward_dim=4,
            decay_step=ap.get("decay_step", 0), min_weight=ap.get("replay_min_weight", 0.1),
            num_buckets=ap.get("replay_num_buckets", 2000), seed=algo["seed"],
            replay_batch_transform=build_replay_batch_transform(ap["replay_batch_transform"]),
            c51_per_cfg=parse_c51_per_config(ap["c51_per"]),
            compact_replay=compact_replay,
            clamp_finite_rewards_in_replay=bool(ap.get("clamp_finite_rewards_in_replay", False)),
        )
        self.kwargs = dict(
            updates_per_step=1, policy_frequency=1, target_frequency=1, policy_before_critic=False
        )
        self.learner.preallocate_c51_per_buffers(self.batch)
        self.learner.prepare_for_collection(
            OffPolicyWarmupContext(
                inference_observations=torch.zeros(n, self.obs_dim, device="cuda"),
                inference_dones=torch.zeros(n, device="cuda"),
                batch_size=self.batch, replay_batch=self.ring.warmup_batch(), **self.kwargs,
            )
        )
        self.infer = SingleProcessInferenceEngine(
            learner=self.learner, algo_type="flashsac", num_envs=n, obs_dim=self.obs_dim, action_dim=act_dim,
            obs_normalization=True, use_cudagraph=not self.fast_pipeline, use_amp=True,
        )
        self.worker = torch.cuda.Stream()
        self.updates = 0
        self.env_steps = 0
        self._wall_clock_progress: float | None = None
        self._wall_clock_total_updates: int | None = None

    def set_wall_clock_progress(
        self,
        progress: float | None,
        *,
        total_updates: int | None = None,
        refresh_tensors: bool = False,
    ) -> None:
        """Bind learner & PER schedules to normalized wall-clock progress in [0.0, 1.0]."""
        if progress is None:
            self._wall_clock_progress = None
            self.learner.set_wall_clock_progress(None)
            if self.ring.c51_per is not None:
                self.ring.c51_per._external_schedule_clock = False
            return
        p = min(1.0, max(0.0, float(progress)))
        self._wall_clock_progress = p
        if total_updates is not None:
            self._wall_clock_total_updates = int(total_updates)
        self.learner.set_wall_clock_progress(
            p, total_updates=self._wall_clock_total_updates, refresh_tensors=refresh_tensors
        )
        per = self.ring.c51_per
        if per is not None:
            per._external_schedule_clock = True
            if refresh_tensors and self._wall_clock_total_updates is not None:
                v_step = p * float(self._wall_clock_total_updates)
                per.update_beta_for_iteration(v_step)
                if hasattr(per, "update_alpha_for_iteration"):
                    per.update_alpha_for_iteration(v_step)

    def sync_ring_meta(self):
        self.ring.ptr[0], self.ring.size[0] = self.ring._ptr_int, self.ring._size_int

    def update(self, signal_event=None):
        step = self.updates + 1
        sched_step = (
            self._wall_clock_progress * float(self._wall_clock_total_updates)
            if (self._wall_clock_progress is not None and self._wall_clock_total_updates is not None)
            else step
        )
        ring = self.ring
        per = ring.c51_per
        # Always advance PER beta & alpha before DirectMirror sampling.
        if per is not None:
            per.update_beta_for_iteration(sched_step)
            if hasattr(per, "update_alpha_for_iteration"):
                per.update_alpha_for_iteration(sched_step)
        self.learner.update_gamma_for_iteration(sched_step)
        batch = None
        if getattr(self, "direct_mirror", False):
            static = getattr(self.learner, "_update_cycle_static_batch", None)
            if static is not None:
                batch = ring.try_sample_mirror_into_static(step, self.batch, static)
        if batch is None:
            batch = ring.sample_batch(step, self.batch)
            if per is not None:
                batch["c51_per_is_weights"] = per.last_is_weights
        if signal_event is not None:
            signal_event.record(torch.cuda.current_stream())
        self.learner.update_cycle(batch, **self.kwargs, read_metrics=False)
        if per is not None:
            losses = self.learner.last_critic_cycle_sample_losses()
            if losses is None:
                raise RuntimeError("missing C51 PER losses")
            per.update_priorities(per.last_chosen_indices, losses)
        self.learner.discard_deferred_cycle_metrics()
        # The runner owns this counter, not update_cycle.
        self.learner.update_count += 1
        self.updates = step
        if self.learner.update_count != step:
            raise RuntimeError("learner and collector update counts diverged")

    def _append(self, world, prev_obs, prev_critic):
        if getattr(self, "fused_add_step", False) and getattr(world, "fast_env", False):
            from .fast_learner import fused_ring_add_step

            fused_ring_add_step(self.ring, prev_obs, prev_critic, world)
            return
        self.ring.add_step(
            prev_obs, world.units, world.channels.sum(1), world.obs, world.done, world.timeout,
            critic=prev_critic, next_critic=world.critic, terminal_mask=world.done,
            terminal_next_obs=world.terminal_obs, terminal_next_critic=world.terminal_critic,
            vec_rewards=world.channels,
        )

    def advance(self, world, env_graph, overlap):
        # Data-dependent training rewards and privileged critic never enter inference.
        ready = self.ring._size_int >= self.learning_starts * self.n
        k = getattr(self, "env_steps_per_update", 1) if (ready and not overlap) else 1
        use_pre = getattr(self, "fused_add_step", False) and getattr(world, "fast_env", False)
        use_fp = getattr(self, "fast_pipeline", False)
        if use_fp and self._fast_explore is None:
            from .fast_learner import FastExploreGraph

            self._fast_explore = FastExploreGraph(self.learner, world.obs, world.done, world.units)
        for sub in range(k):
            if use_pre:
                prev_obs, prev_critic = world.prev_obs, world.prev_critic
            else:
                prev_obs, prev_critic = world.obs.clone(), world.critic.clone()
            if use_fp:
                self._fast_explore.step()
            else:
                world.units.copy_(self.infer.explore(world.obs, world.done))
            if ready and overlap:
                main = torch.cuda.current_stream()
                self.worker.wait_stream(main)
                with torch.cuda.stream(self.worker):
                    self.update(signal_event=self._ev_sample if (use_fp and use_pre) else None)
                env_graph.replay()
                if use_fp and use_pre:
                    from .fast_learner import fused_ring_add_step_data, fused_ring_commit

                    main.wait_event(self._ev_sample)
                    span = fused_ring_add_step_data(self.ring, prev_obs, prev_critic, world)
                    main.wait_stream(self.worker)
                    if self.ring.c51_per is not None:
                        self.ring.c51_per.sync_env_max_priority()
                    fused_ring_commit(self.ring, *span, sync_meta=False)
                    continue
                main.wait_stream(self.worker)
            else:
                env_graph.replay()
            if ready and sub == k - 1 and not overlap:
                self.update()
            if ready and (overlap or sub == k - 1) and self.ring.c51_per is not None:
                self.ring.c51_per.sync_env_max_priority()
            self._append(world, prev_obs, prev_critic)
        if ready:
            self.env_steps += k
        # Contention-amortized solo updates on main stream.
        if ready and getattr(self, "updates_per_env_step", 1) > 1:
            for _ in range(self.updates_per_env_step - 1):
                self.update()
            if self.ring.c51_per is not None:
                self.ring.c51_per.sync_env_max_priority()


def contention(env_step, learner_step, iterations=100, ratios=(1, 2), side_stream=None):
    """Pair read-only env controls with a disjoint warmed learner and fixed replay."""
    main = torch.cuda.current_stream()
    side = side_stream if side_stream is not None else torch.cuda.Stream()
    for _ in range(5):
        env_step()
        learner_step()
    torch.cuda.synchronize()

    def window(mode, ratio):
        marks = [
            [torch.cuda.Event(enable_timing=True) for _ in range(4)] for _ in range(iterations)
        ]
        start = time.perf_counter()
        for a, b, c, d in marks:
            a.record(main)
            if mode == "parallel":
                side.wait_event(a)
                with torch.cuda.stream(side):
                    c.record(side)
                    learner_step()
                    d.record(side)
            for _ in range(ratio):
                env_step()
            b.record(main)
            if mode == "parallel":
                main.wait_event(d)
            else:
                c.record(main)
                learner_step()
                d.record(main)
        main.synchronize()
        wall = (time.perf_counter() - start) * 1000 / iterations
        env = sum(a.elapsed_time(b) for a, b, _, _ in marks) / iterations
        learn = sum(c.elapsed_time(d) for _, _, c, d in marks) / iterations
        if not all(math.isfinite(x) and x > 0 for x in (env, learn, wall)):
            raise FloatingPointError("invalid event timing")
        return dict(env_ms=env, learner_ms=learn, wall_ms=wall)

    samples = {}
    for ratio in ratios:
        serial = window("stagger", ratio)
        parallel = window("parallel", ratio)
        ideal = max(serial["env_ms"], serial["learner_ms"])
        samples[ratio] = dict(
            serial=serial,
            parallel=parallel,
            ideal_ms=ideal,
            contention_tax_ms=parallel["wall_ms"] - ideal,
            overlap_saved_ms=serial["wall_ms"] - parallel["wall_ms"],
            extra_env_steps_per_update=ratio - 1,
        )
    return samples
