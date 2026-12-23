"""Single-launch CUDA Graph wrappers for PER sampling, DirectMirror, and priority writeback."""

from __future__ import annotations

import torch


class UnifiedSampleMirrorGraph:
    """Single-launch CUDA Graph capturing PER candidate draw + Gumbel-TopK + DirectMirror + vec_rewards.

    Reads ``ring._ptr_int`` and ``ring._size_int`` via 1-element device scalars so it works
    at any fill level with zero host-side scalar plumbing or separate vec_rewards launches.
    """

    def __init__(self, ring, target: dict[str, torch.Tensor]) -> None:
        from flashmimic.algorithms.mirror import ReplayMirrorTransform
        from flashmimic.algorithms.n_step_triton import gather_three_step_mirror_direct_devptr

        mirror = ring._replay_batch_transform
        per = ring.c51_per
        if (
            per is None
            or not isinstance(mirror, ReplayMirrorTransform)
            or mirror.has_asymmetric_joint_bounds
            or ring.n_step != 3
            or ring.decay_step != 0
            or ring._critic_dim <= 0
            or ring._action_dim > 64
        ):
            raise ValueError("UnifiedSampleMirrorGraph requires G1 symmetric 3-step PER DirectMirror")
        self.ring = ring
        self.per = per
        self.mirror = mirror
        self.target = target
        self.device = ring._device
        if mirror._device != self.device:
            mirror._bind(self.device)
        self._gather_fn = gather_three_step_mirror_direct_devptr
        self._cap = int(ring.capacity)
        self._draw_count = int(per.candidate_count)
        self._batch = int(ring._sample_count)
        self._prob = float(mirror.probability)
        self._zero_i64 = torch.zeros(1, dtype=torch.int64, device=self.device)
        self._cap_i64 = torch.tensor([self._cap], dtype=torch.int64, device=self.device)
        self._rand_cand_i64 = torch.empty((self._draw_count,), dtype=torch.int64, device=self.device)
        self._rand_mirror = torch.empty((self._batch,), dtype=torch.float32, device=self.device)
        self._mirror_mask = torch.empty((self._batch,), dtype=torch.bool, device=self.device)
        self._ptr_dev = torch.zeros(1, dtype=torch.int64, device=self.device)
        self._size_dev = torch.ones(1, dtype=torch.int64, device=self.device)
        self._graph = self._capture()

    def _body(self) -> None:
        self._rand_cand_i64.random_(0, self._cap)
        size = self._size_dev.clamp_min(1)
        logical = torch.remainder(self._rand_cand_i64, size)
        base = torch.where(self._ptr_dev < self._cap_i64, self._zero_i64, self._ptr_dev - size)
        cand = torch.remainder(base + logical, self._cap)
        self.per._cand_in.copy_(cand.view_as(self.per._cand_in))
        self.per._u_buf.uniform_(1e-6, 1.0 - 1e-6)
        self.per._run_resample_body()
        self._rand_mirror.uniform_(0.0, 1.0)
        torch.lt(self._rand_mirror, self._prob, out=self._mirror_mask)
        self._gather_fn(
            self.ring._gpu_storage,
            self.per._last_chosen_indices,
            self._mirror_mask,
            self.mirror._tables,
            self.target,
            ptr_dev=self._ptr_dev,
            envs=self.ring.num_envs,
            rb=self.ring,
            scalars=self.ring._gpu_scalars,
            vec_rewards=self.ring._gpu_vec_rewards,
        )
        if "c51_per_is_weights" in self.target:
            self.target["c51_per_is_weights"].copy_(self.per._last_is_weights)

    def _capture(self) -> torch.cuda.CUDAGraph:
        cur_ptr = max(int(self.ring._ptr_int), int(self.ring.num_envs))
        cur_size = max(int(self.ring._size_int), int(self.ring.num_envs))
        self._ptr_dev.fill_(cur_ptr)
        self._size_dev.fill_(cur_size)
        stream = torch.cuda.Stream(device=self.device)
        cur = torch.cuda.current_stream(self.device)
        stream.wait_stream(cur)
        with torch.no_grad(), torch.cuda.stream(stream):
            for _ in range(3):
                self._body()
        cur.wait_stream(stream)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.stream(stream):
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                self._body()
            finally:
                graph.capture_end()
        cur.wait_stream(stream)
        torch.cuda.synchronize(self.device)
        self._ptr_dev.fill_(int(self.ring._ptr_int))
        self._size_dev.fill_(int(self.ring._size_int))
        return graph

    @torch.no_grad()
    def replay(self) -> None:
        self._ptr_dev.fill_(int(self.ring._ptr_int))
        self._size_dev.fill_(int(self.ring._size_int))
        self._graph.replay()


class UnifiedPriorityUpdateGraph:
    """Single-launch CUDA Graph binding PER priority writeback directly to learner sample-loss buffer."""

    def __init__(self, per, sample_losses_buf: torch.Tensor) -> None:
        self.per = per
        self.sample_losses_buf = sample_losses_buf
        self.device = per.device
        self._graph = self._capture()

    def _body(self) -> None:
        self.per._upd_idx_buf.copy_(self.per._last_chosen_indices)
        self.per._upd_loss_buf.copy_(self.sample_losses_buf.detach().float().reshape(-1))
        self.per._run_update_body()

    def _capture(self) -> torch.cuda.CUDAGraph:
        saved_p = self.per.priorities.clone()
        saved_mp = self.per._max_priority.clone()
        stream = torch.cuda.Stream(device=self.device)
        cur = torch.cuda.current_stream(self.device)
        stream.wait_stream(cur)
        with torch.no_grad(), torch.cuda.stream(stream):
            for _ in range(3):
                self._body()
        cur.wait_stream(stream)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.stream(stream):
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                self._body()
            finally:
                graph.capture_end()
        cur.wait_stream(stream)
        torch.cuda.synchronize(self.device)
        self.per.priorities.copy_(saved_p)
        self.per._max_priority.copy_(saved_mp)
        return graph

    @torch.no_grad()
    def replay(self) -> None:
        self._graph.replay()
        self.per._priority_updates += 1


def ensure_unified_graphs(agent) -> bool:
    """Lazily capture unified sample+mirror and priority-update graphs on a FlashSAC agent."""
    if not getattr(agent, "unified_learner_graph", False):
        return False
    if agent._unified_sample_graph is not None and agent._unified_prio_graph is not None:
        return True
    static = getattr(agent.learner, "_update_cycle_static_batch", None)
    losses = agent.learner.last_critic_cycle_sample_losses()
    if static is None or losses is None or agent.ring.c51_per is None:
        return False
    try:
        agent._unified_sample_graph = UnifiedSampleMirrorGraph(agent.ring, static)
        agent._unified_prio_graph = UnifiedPriorityUpdateGraph(agent.ring.c51_per, losses)
        return True
    except ValueError:
        agent.unified_learner_graph = False
        return False


def run_unified_update(agent, step: int, signal_event=None) -> bool:
    """Execute one FlashSAC learner update via unified sample/mirror and priority CUDA Graphs."""
    if not ensure_unified_graphs(agent):
        return False
    static = agent.learner._update_cycle_static_batch
    agent._unified_sample_graph.replay()
    if signal_event is not None:
        signal_event.record(torch.cuda.current_stream())
    agent.learner.update_cycle(static, **agent.kwargs, read_metrics=False)
    agent._unified_prio_graph.replay()
    agent.learner.discard_deferred_cycle_metrics()
    agent.learner.update_count += 1
    agent.updates = step
    if agent.learner.update_count != step:
        raise RuntimeError("learner and collector update counts diverged")
    return True
