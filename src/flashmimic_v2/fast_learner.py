"""S2/S3c Triton replay write and CUDA-graphed exploration (Stage 3C lean fusion)."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

if _HAS_TRITON:

    @triton.jit
    def _ring_add_step_kernel(
        storage_ptr, scalars_ptr, vec_rew_ptr, prev_obs_ptr, next_obs_ptr, term_obs_ptr,
        prev_critic_ptr, next_critic_ptr, term_critic_ptr, act_ptr, done_ptr, trunc_ptr,
        channels_ptr, start_ptr, CAP: tl.constexpr, SW: tl.constexpr, OBS: tl.constexpr,
        CRITIC: tl.constexpr, ACT: tl.constexpr, OBS_OFF: tl.constexpr, NOBS_OFF: tl.constexpr,
        ACT_OFF: tl.constexpr, CRITIC_OFF: tl.constexpr, NCRITIC_OFF: tl.constexpr,
        HAS_SCALARS: tl.constexpr, R_COL: tl.constexpr, D_COL: tl.constexpr,
        T_COL: tl.constexpr, BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        dst_idx = (start_ptr.to(tl.int64) + row) % CAP
        dst = storage_ptr + dst_idx * SW
        is_done, is_trunc = tl.load(done_ptr + row) > 0, tl.load(trunc_ptr + row) > 0
        c0, c1 = tl.load(channels_ptr + row * 4 + 0), tl.load(channels_ptr + row * 4 + 1)
        c2, c3 = tl.load(channels_ptr + row * 4 + 2), tl.load(channels_ptr + row * 4 + 3)
        rew, d_f, t_f = c0 + c1 + c2 + c3, is_done.to(tl.float32), is_trunc.to(tl.float32)
        tl.store(vec_rew_ptr + dst_idx * 4 + 0, c0)
        tl.store(vec_rew_ptr + dst_idx * 4 + 1, c1)
        tl.store(vec_rew_ptr + dst_idx * 4 + 2, c2)
        tl.store(vec_rew_ptr + dst_idx * 4 + 3, c3)
        if HAS_SCALARS:
            tl.store(scalars_ptr + dst_idx * 3 + 0, rew)
            tl.store(scalars_ptr + dst_idx * 3 + 1, d_f)
            tl.store(scalars_ptr + dst_idx * 3 + 2, t_f)
        else:
            tl.store(dst + R_COL, rew.to(dst.dtype.element_ty))
            tl.store(dst + D_COL, d_f.to(dst.dtype.element_ty))
            tl.store(dst + T_COL, t_f.to(dst.dtype.element_ty))
        offs_a = tl.arange(0, 64)
        am = offs_a < ACT
        tl.store(dst + ACT_OFF + offs_a, tl.load(act_ptr + row * ACT + offs_a, mask=am, other=0.0).to(dst.dtype.element_ty), mask=am)
        offs = tl.arange(0, BLOCK)
        no_src = tl.where(is_done, term_obs_ptr, next_obs_ptr)
        for base in tl.static_range(0, OBS, BLOCK):
            col = base + offs
            m = col < OBS
            tl.store(dst + OBS_OFF + col, tl.load(prev_obs_ptr + row * OBS + col, mask=m, other=0.0).to(dst.dtype.element_ty), mask=m)
            tl.store(dst + NOBS_OFF + col, tl.load(no_src + row * OBS + col, mask=m, other=0.0).to(dst.dtype.element_ty), mask=m)
        nc_src = tl.where(is_done, term_critic_ptr, next_critic_ptr)
        for base in tl.static_range(0, CRITIC, BLOCK):
            col = base + offs
            m = col < CRITIC
            tl.store(dst + CRITIC_OFF + col, tl.load(prev_critic_ptr + row * CRITIC + col, mask=m, other=0.0).to(dst.dtype.element_ty), mask=m)
            tl.store(dst + NCRITIC_OFF + col, tl.load(nc_src + row * CRITIC + col, mask=m, other=0.0).to(dst.dtype.element_ty), mask=m)


@torch.no_grad()
def fused_ring_add_step_data(ring, prev_obs, prev_critic, world) -> tuple[int, int]:
    n, start = int(prev_obs.shape[0]), ring._ptr_int
    has_scalars = ring._gpu_scalars is not None
    _ring_add_step_kernel[(n,)](
        ring._gpu_storage, ring._gpu_scalars if has_scalars else ring._gpu_storage,
        ring._gpu_vec_rewards, prev_obs, world.obs, world.terminal_obs,
        prev_critic, world.critic, world.terminal_critic, world.units,
        world.done.view(torch.uint8), world.timeout.view(torch.uint8), world.channels,
        start, ring.capacity, ring._storage_width, ring._obs_dim, ring._critic_dim,
        ring._action_dim, ring._obs_sl.start, ring._nobs_sl.start, ring._act_sl.start,
        ring._critic_sl.start, ring._ncritic_sl.start, has_scalars,
        ring._rew_col, ring._done_col, ring._trunc_col, 512, num_warps=8,
    )
    return start, start + n


@torch.no_grad()
def fused_ring_commit(ring, start: int, end: int, *, sync_meta: bool = True) -> None:
    if ring._c51_per is not None:
        ring._c51_per.initialize_ring_spans(start, end)
    ring._ptr_int = end
    ring._size_int = min(ring.capacity, ring._size_int + (end - start))
    if sync_meta:
        ring.ptr[0], ring.size[0] = ring._ptr_int, ring._size_int


@torch.no_grad()
def fused_ring_add_step(ring, prev_obs, prev_critic, world) -> None:
    start, end = fused_ring_add_step_data(ring, prev_obs, prev_critic, world)
    fused_ring_commit(ring, start, end, sync_meta=True)


class FastExploreGraph:
    """Single-launch CUDA-graphed correlated exploration writing directly to `world.units`."""

    def __init__(self, learner, obs: torch.Tensor, dones: torch.Tensor, out_units: torch.Tensor):
        self.learner, self.obs, self.dones, self.out_units = learner, obs, dones, out_units
        self.n, self.device = int(obs.shape[0]), obs.device
        mu = float(getattr(learner.actor, "noise_zeta_mu", 2.0))
        nmax = int(getattr(learner.actor, "noise_zeta_max", 16))
        probs = torch.arange(1, nmax + 1, device=self.device, dtype=torch.float32).pow(-mu)
        self._zeta_cdf = torch.cumsum(probs / probs.sum(), dim=0)
        self._zeta_cdf[-1] = 1.0
        self._noise = torch.zeros_like(out_units)
        self._repeat_count = torch.zeros(self.n, dtype=torch.int32, device=self.device)
        self._repeat_target = torch.zeros(self.n, dtype=torch.int32, device=self.device)
        self._zero_i32 = torch.zeros(1, dtype=torch.int32, device=self.device)
        self._graph = self._capture()

    def _body(self) -> None:
        actor_in = self.learner.obs_normalizer(self.obs, update=False)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            mean, std = self.learner.actor.get_mean_and_std(actor_in, training=False)
        mean, std = mean.float(), std.float()
        reinit = (
            (self.dones.reshape(-1) > 0.5)
            | (self._repeat_count <= 0)
            | (self._repeat_count >= self._repeat_target)
        )
        new_noise = torch.randn_like(mean)
        new_target = (
            torch.searchsorted(self._zeta_cdf, torch.rand(self.n, device=self.device)).to(
                torch.int32
            )
            + 1
        )
        torch.where(reinit.unsqueeze(-1), new_noise, self._noise, out=self._noise)
        torch.where(reinit, new_target, self._repeat_target, out=self._repeat_target)
        torch.where(reinit, self._zero_i32, self._repeat_count, out=self._repeat_count)
        torch.tanh(mean + std * self._noise, out=self.out_units)
        self._repeat_count.add_(1)

    def _capture(self) -> torch.cuda.CUDAGraph:
        self._compiled_body = torch.compile(
            self._body, dynamic=False, options={"triton.cudagraphs": False}
        )
        rng = torch.cuda.get_rng_state(self.device)
        stream, cur = torch.cuda.Stream(device=self.device), torch.cuda.current_stream(self.device)
        stream.wait_stream(cur)
        with torch.no_grad(), torch.cuda.stream(stream):
            for _ in range(3):
                self._compiled_body()
        cur.wait_stream(stream)
        torch.cuda.synchronize(self.device)
        self._noise.zero_()
        self._repeat_count.zero_()
        self._repeat_target.zero_()
        torch.cuda.set_rng_state(rng, self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.stream(stream):
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                self._compiled_body()
            finally:
                graph.capture_end()
        cur.wait_stream(stream)
        torch.cuda.synchronize(self.device)
        return graph

    @torch.no_grad()
    def step(self) -> None:
        self._graph.replay()
