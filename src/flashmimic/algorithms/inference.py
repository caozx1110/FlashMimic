"""In-process zero-copy static CUDA-Graph Actor inference engine."""

from __future__ import annotations

from typing import Any, cast

import torch
import torch.nn as nn
from unilab.rl.algos.common.normalization import EmpiricalNormalization
from unilab.rl.runtime.offpolicy.warmup import capture_rng_state, restore_rng_state
from unilab.rl.runtime.offpolicy.worker import sample_offpolicy_actions


class SingleProcessInferenceEngine:
    """In-process zero-copy Actor inference sharing live ``learner.actor`` + ``obs_normalizer``.

    Captures ``obs_normalizer(static_obs, update=False) -> actor.get_mean_and_std`` into
    a static CUDA Graph and runs sync-free zeta-repeat exploration on device.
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
            use_cudagraph and self.device.type == "cuda" and self._sync_free_explore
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


__all__ = ["SingleProcessInferenceEngine"]
