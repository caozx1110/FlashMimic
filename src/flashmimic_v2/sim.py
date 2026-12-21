"""Direct MJWarp engine (Stage 3C fusion: S1 FastFlatEngine x 3B/3D DR & v2_dual/v2_dual_ee)."""

from importlib.metadata import version
from xml.etree import ElementTree as ET

import mujoco as mj
import mujoco_warp as mw
import numpy as np
import torch
import warp as wp

from . import mdp
from .motion import BODIES, ORDER, WIDTH

DEFAULT_FUTURE_OFFSETS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
MULTISCALE_1S_FUTURE_OFFSETS = (1, 2, 3, 5, 8, 12, 18, 26, 37, 50)
A1_OFFSETS = MULTISCALE_1S_FUTURE_OFFSETS
FINE_REWARD_MODES = {"off": 0, "v2_dual": 1, "v2_dual_ee": 2}


def resolve_future_offsets(raw=None):
    if raw is None:
        return DEFAULT_FUTURE_OFFSETS
    vals = tuple(int(x) for x in raw)
    if len(vals) != 10 or vals[0] < 1 or any(b <= a for a, b in zip(vals, vals[1:])):
        raise ValueError(f"invalid future_frame_offsets: {raw!r}")
    return vals


def layout(names):
    perm, sign = [], []

    def block(s, idx=None):
        base = len(perm)
        perm.extend(base + j for j in (range(len(s)) if idx is None else idx))
        sign.extend(s)

    policy = [names[j] for j in ORDER]
    flip = [
        policy.index(
            j.replace("left_", "right_") if j.startswith("left_") else j.replace("right_", "left_")
        )
        for j in policy
    ]
    axes = [-1 if "roll" in j or "yaw" in j else 1 for j in policy]
    polar, axial, rot = [1, -1, 1], [-1, 1, -1], [1, -1, -1, 1, 1, -1]
    block(axial * 10)
    for _ in range(30):
        block(axes, flip)
    block(polar * 10 + rot * 10)
    block(axes, flip)
    for _ in range(10):
        block(polar + rot + polar + axial)
        block(axes, flip)
        block(axes, flip)
    return perm, sign


def model(xml, action, trim=False, noslip=False):
    if mj.__version__ != "4.2.0" or version("mujoco-warp") != "4.2.0":
        raise RuntimeError("require MJ/MJW 4.2.0")
    tree = ET.parse(xml)
    for side in ("left", "right"):
        body = tree.find(f".//body[@name='{side}_ankle_roll_link']")
        for cls, count in (("foot", 4), ("foot_capsule", 7)):
            sole = body.findall(f"geom[@class='{cls}']")
            if len(sole) != count:
                raise ValueError(f"{side} sole layout {cls}")
            for geom in sole:
                geom.set("priority", "1")
    if trim:
        for side in ("left", "right"):
            name = side + "_linkage_brace_collision"
            (body,) = tree.findall(f".//geom[@name='{name}']/..")
            body.remove(body.find(f"geom[@name='{name}']"))
    m = mj.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode"))
    if noslip:
        m.opt.enableflags |= int(mj.mjtEnableBit.mjENBL_PRIMALNOSLIP)
        m.opt.noslip_iterations = 2
    names = [m.joint(int(j)).name for j in m.actuator_trnid[:, 0]]
    if (
        names != action["actuator_names"]
        or (m.nq, m.nv, m.nu) != (36, 35, 29)
        or m.opt.timestep != 0.005
        or m.opt.integrator != mj.mjtIntegrator.mjINT_IMPLICITFAST
    ):
        raise ValueError("plant")
    np.testing.assert_array_equal(m.actuator_trnid[:, 0], np.arange(1, 30))
    if (
        action["normalized_action_mode"],
        action["normalized_action_gain"],
        action.get("normalized_action_gain_max"),
        action["reference_velocity_feedforward"],
        action["action_clip_value"],
    ) != ("reference_residual", 2.25, 4.5, 0.0637, 20.0):
        raise ValueError("decoder")
    scale = [action["scale"][j] for j in names]
    drive = np.stack(
        (
            m.actuator_gainprm[:, 0],
            -m.actuator_biasprm[:, 2],
            *m.actuator_forcerange.T,
            m.dof_armature[6:],
            scale,
            m.key("stand").qpos[7:],
        )
    )
    return m, drive


class Engine:
    def __init__(
        self, m, drive, ref, ends, n, train=False, seed=7, njmax=384, future_offsets=None,
        friction_stratified=None, delay_prob=0.0, delay_prob_start=None, wrist_load_dr=None,
    ):
        self.n, self.train, self.seed = n, train, seed
        self.device = ref.device
        self.delay_prob = float(delay_prob)
        if not (0.0 <= self.delay_prob <= 1.0):
            raise ValueError(f"invalid delay_prob: {delay_prob!r}")
        if self.delay_prob > 0.0 and not train:
            raise ValueError("delay_prob requires train=True")
        self.delay_prob_start = (
            self.delay_prob if delay_prob_start is None else float(delay_prob_start)
        )
        if not (0.0 <= self.delay_prob_start <= 1.0):
            raise ValueError(f"invalid delay_prob_start: {delay_prob_start!r}")
        offsets = resolve_future_offsets(future_offsets)
        if offsets[0] != 1:
            raise ValueError("first future offset must be 1 for t+1 goal/VFF")
        if ref.shape != (int(ends[-1]), WIDTH) or not ref.is_contiguous():
            raise ValueError("reference")
        if not (np.diff(np.r_[0, ends]) >= 2).all():
            raise ValueError("short clip")
        self.ref = ref
        fields = ("body_mass", "body_inertia", "body_ipos", "geom_friction")
        self.m = mw.put_model(m, batch_sizes={k: n for k in fields} if train else None)
        self.m.kinematics_lanes = ()
        self.njmax = njmax
        self.d = mw.make_data(m, nworld=n, nconmax=64, njmax=njmax)

        def tensor(data, dtype=torch.float32):
            return torch.as_tensor(data, dtype=dtype, device=self.device)

        def zeros(cols, dtype=torch.float32):
            return torch.zeros(n, cols, device=self.device, dtype=dtype)

        self.q, self.v, self.pos, self.rot, self.ctrl = map(
            wp.to_torch, (self.d.qpos, self.d.qvel, self.d.xpos, self.d.xquat, self.d.ctrl)
        )
        self.default = tensor(drive[-1]).expand(n, -1).clone()
        self.wrist_load_extra = None
        if train:
            parts = [m.body(BODIES[j]).id for j in (7, 10, 13)]
            factor = zeros(3).uniform_(0.8, 2.5)
            wp.to_torch(self.m.body_mass)[:, parts] *= factor
            wp.to_torch(self.m.body_inertia)[:, parts] *= factor[:, :, None]
            if wrist_load_dr is not None:
                prob, max_kg = float(wrist_load_dr[0]), float(wrist_load_dr[1])
                if not (0.0 <= prob <= 1.0 and 0.0 <= max_kg <= 2.0):
                    raise ValueError(f"invalid wrist_load_dr: {wrist_load_dr!r}")
                if prob > 0.0 and max_kg > 0.0:
                    wrists = [m.body(BODIES[j]).id for j in (10, 13)]
                    mass = wp.to_torch(self.m.body_mass)
                    inertia = wp.to_torch(self.m.body_inertia)
                    has_load = (torch.rand((n, 1), device=self.device) < prob).float()
                    extra = has_load * zeros(2).uniform_(0.0, max_kg)
                    old_m = mass[:, wrists].clone()
                    ratio = (old_m + extra) / old_m
                    mass[:, wrists] = old_m + extra
                    inertia[:, wrists] *= ratio[:, :, None]
                    self.wrist_load_extra = extra
            wp.to_torch(self.m.body_ipos)[:, parts[0]] += zeros(3).uniform_(-1, 1) * tensor(
                [0.025, 0.05, 0.05]
            )
            self.default.add_(zeros(29).uniform_(-0.01, 0.01))
            friction = wp.to_torch(self.m.geom_friction)
            if friction_stratified is not None:
                n_low, lo_a, lo_b, hi_a, hi_b = friction_stratified
                n_low = int(n_low)
                if not (1 <= n_low < 64 and 0.1 <= lo_a <= lo_b <= hi_a <= hi_b <= 3.0):
                    raise ValueError(f"invalid friction_stratified: {friction_stratified!r}")
                low = torch.linspace(float(lo_a), float(lo_b), n_low, device=self.device)
                high = torch.linspace(float(hi_a), float(hi_b), 64 - n_low, device=self.device)
                buckets = torch.cat((low, high), dim=0)
            else:
                buckets = zeros(1).new_empty(64).uniform_(0.3, 1.6)
            friction[:, :, 0] = buckets[torch.randint(64, (n, 1), device=self.device)]
            mw.set_const(self.m, self.d)
        self.delay_prob_t = torch.tensor(self.delay_prob_start, dtype=torch.float32, device=self.device) if self.delay_prob > 0.0 else None
        self.delay_mask = torch.zeros((n, 1), dtype=torch.bool, device=self.device) if self.delay_prob > 0.0 else None
        self.prev_ctrl = self.default.clone() if self.delay_prob > 0.0 else None
        self.ids = tensor([m.body(b).id for b in BODIES], torch.int32)
        self.ends = tensor(ends, torch.int32)
        self.clip = torch.arange(n, device=self.device, dtype=torch.int32) % len(ends)
        self.frame = torch.cat((self.ends.new_zeros(1), self.ends[:-1]))[self.clip.long()]
        self.obs, self.mirror, self.units, self.act = zeros(1749), zeros(1749), zeros(29), zeros(29)
        self.score, self.flags, self.stats = zeros(4), zeros(3, torch.int32), zeros(4)
        self.health = zeros(3, torch.int32)[0]
        self._wp_health = wp.from_torch(self.health)
        perm, sign = layout([m.joint(i + 1).name for i in range(29)])
        order = tensor(ORDER, torch.int32)
        self.limits = tensor(m.jnt_range[1:])
        self.command_root = zeros(7)
        self.future_offsets = tensor(offsets, torch.int32)
        self.obs_rng = torch.zeros(n, dtype=torch.int32, device=self.device)
        self.residual_history = zeros(58)
        self.inputs = [
            ref, self.ends, self.clip, self.frame, self.ids, order,
            self.q, self.v, self.pos, self.rot, wp.to_torch(self.d.qacc_warmstart),
            self.default, self.act, self.units, self.residual_history,
            self.obs, self.mirror, tensor(perm, torch.int32), tensor(sign),
            self.stats, self.score, self.flags, self.limits, self.command_root,
            self.future_offsets, self.obs_rng,
        ]
        self.control = [
            self.obs, self.units, self.default, tensor(drive[-2]), order, self.act, self.ctrl,
        ]
        self.args = list(map(wp.from_torch, self.inputs))
        self.decoder = list(map(wp.from_torch, self.control))
        self.reset()

    def set_delay_prob(self, p: float) -> None:
        if self.delay_prob_t is not None:
            self.delay_prob_t.fill_(min(1.0, max(0.0, float(p))))

    def _apply_delay(self) -> None:
        if self.delay_prob > 0.0:
            applied = torch.where(self.delay_mask, self.prev_ctrl, self.ctrl)
            self.prev_ctrl.copy_(self.ctrl)
            self.ctrl.copy_(applied)

    def _reset_delay(self, mask=None):
        if self.delay_prob <= 0.0:
            return
        sample = torch.rand((self.n, 1), device=self.device) < self.delay_prob_t
        if mask is None:
            self.delay_mask.copy_(sample)
            self.prev_ctrl.copy_(self.default)
        else:
            m = mask[:, None]
            self.delay_mask.copy_(torch.where(m, sample, self.delay_mask))
            self.prev_ctrl.copy_(torch.where(m, self.default, self.prev_ctrl))

    def reset(self):
        self.clip.copy_(
            torch.arange(self.n, device=self.device, dtype=torch.int32) % len(self.ends)
        )
        self.frame.copy_(torch.cat((self.ends.new_zeros(1), self.ends[:-1]))[self.clip.long()])
        self.stats.zero_()
        self.flags.zero_()
        self.health.zero_()
        self.transition(1)
        self.ctrl.copy_(self.q[:, 7:])
        self._reset_delay(None)
        mw.kinematics(self.m, self.d)

    def transition(self, initial, skip_obs=0):
        wp.launch(
            mdp.transition,
            self.n,
            inputs=self.args + [int(self.train), initial, self.seed, int(skip_obs)],
        )

    def _substep(self):
        mw.step(self.m, self.d)
        if hasattr(self, "contacts"):
            self.contacts.observe(self.m, self.d)
        if getattr(self, "fast_env", False):
            from . import fast_env

            wp.launch(
                fast_env.check_health_substep,
                self.n,
                inputs=[
                    self.d.overflow, self.d.nacon, self.d.nefc,
                    self.d.naconmax, self.njmax, self._wp_health,
                ],
            )
            return
        self.health[0].bitwise_or_(wp.to_torch(self.d.overflow).amax())
        self.health[1].add_((wp.to_torch(self.d.nacon).amax() > self.d.naconmax).int())
        self.health[2].add_((wp.to_torch(self.d.nefc).amax() > self.njmax).int())

    def physics(self):
        for _ in range(4):
            self._substep()

    def step(self):
        wp.launch(mdp.decode, (self.n, 29), inputs=self.decoder)
        self._apply_delay()
        self.physics()
        mw.kinematics(self.m, self.d)
        self.transition(0)

    def capture(self, physics_only=False):
        return self._capture(self.physics if physics_only else self.step)

    def _capture(self, fn):
        for _ in range(3):
            fn()
        self.check()
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.current_stream()
        with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
            with wp.ScopedCapture(stream=wp.get_stream(), external=True, force_module_load=False):
                fn()
        self.reset()
        return graph

    def check(self):
        # Stage 3C Clause (e): distinguish soft MJWarp LS_ITERATIONS (1024) from hard overflow.
        h = self.health.tolist()
        hard = (h[0] & ~int(mw.OverflowType.LS_ITERATIONS)) if self.train else h[0]
        if hard or h[1] or h[2]:
            raise OverflowError(h)
        for t in (self.obs, self.score, self.q, self.v, self.units):
            if not torch.isfinite(t).all().item():
                raise FloatingPointError("nonfinite transition")


class ContactHistory:
    """Four substep peak net forces. Ground-only support and all-contact ankles."""

    def __init__(self, engine, m, names):
        if len(names) != 18 or [names[4], names[8]] != [BODIES[3], BODIES[6]]:
            raise ValueError("support order")
        self.ids = torch.tensor([m.body(k).id for k in names], device=engine.device)
        order = self.ids.tolist()
        lookup = [order.index(int(b)) if b in order else -1 for b in m.geom_bodyid]
        self.map = wp.array(lookup, dtype=wp.int32)
        self.floor = m.geom("floor").id
        total = engine.d.naconmax
        self.ids_force = wp.array(np.arange(total, dtype=np.int32), dtype=wp.int32)
        self.f = wp.zeros(total, dtype=wp.spatial_vector)
        self.peak = engine.q.new_zeros(engine.n, 20)
        self.net = engine.q.new_zeros(engine.n, 20, 3)
        self.args = [
            engine.d.nacon, engine.d.contact.worldid, engine.d.contact.geom,
            self.map, self.floor, self.f, wp.from_torch(self.net),
        ]

    def observe(self, m, d):
        self.net.zero_()
        mw.contact_force(m, d, self.ids_force, True, self.f)
        wp.launch(mdp.reduce_contacts, d.naconmax, inputs=self.args)
        torch.maximum(self.peak, self.net.norm(dim=-1), out=self.peak)


def rotation(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(*q.shape[:-1], 3, 3)


class TrainingGraphs:
    """Select the same two static step variants as the v161 command graph."""

    def __init__(self, engine):
        self.sampler = engine.sampler
        self.normal = engine._capture(lambda: engine._training_step(False))
        self.refresh = engine._capture(lambda: engine._training_step(True))

    def replay(self):
        graph = self.refresh if self.sampler.advance() else self.normal
        graph.replay()


class TrainingEngine(Engine):
    """Terminal observations are taken before the masked reset for timeout bootstrap."""

    def __init__(self, m, drive, ref, ends, cfg, fast_env=False):
        from .motion import PrototypeCriticalSampling, Sampling

        n = cfg["algo"]["num_envs"]
        env_cfg = cfg["env"]
        motion_params = env_cfg["commands"]["motion"]["params"]
        self.fast_env = bool(fast_env)
        super().__init__(
            m, drive, ref, ends, n, True, cfg["algo"]["seed"], env_cfg["mjwarp_njmax"],
            future_offsets=motion_params.get("future_frame_offsets"),
            friction_stratified=env_cfg.get("friction_stratified"),
            delay_prob=float(env_cfg.get("control_delay_prob", 0.0)),
            delay_prob_start=env_cfg.get("control_delay_prob_start"),
            wrist_load_dr=env_cfg.get("wrist_load_dr"),
        )
        self.train = 2
        raw_fine = env_cfg.get("fine_local_reward", False)
        self.fine_reward_mode = str(raw_fine) if raw_fine else "off"
        if self.fine_reward_mode not in FINE_REWARD_MODES:
            raise ValueError(f"invalid fine_local_reward mode: {raw_fine!r}")
        self.fine_mode_id = FINE_REWARD_MODES[self.fine_reward_mode]
        self.fine_local_reward = self.fine_mode_id > 0
        self.reg_scale = float(env_cfg.get("reward_reg_scale", 1.0))
        if not (0.5 <= self.reg_scale <= 3.0):
            raise ValueError(f"invalid reward_reg_scale: {self.reg_scale!r}")
        core_index = motion_params.get("source_core_index")
        if core_index:
            self.sampler = PrototypeCriticalSampling(
                ref, ends, core_index, n,
                core_sha256=motion_params.get("source_core_sha256"),
                schedule_mode=motion_params.get("source_schedule_mode", "v1"),
            )
        else:
            self.sampler = Sampling(ref, ends)
        terms = env_cfg["observations"]["critic"]["terms"]
        if self.fast_env:
            from . import fast_env as fe

            self.contacts = fe.FusedContactHistory(
                self, m, terms["body_support"]["params"]["body_names"]
            )
        else:
            self.contacts = ContactHistory(self, m, terms["body_support"]["params"]["body_names"])
        self.joints = self.control[4].long()
        self.bodies = self.ids.long()
        self.channels = self.q.new_zeros(n, 4)
        self.acc_weight = self.q.new_zeros(1)
        self.done = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.timeout = self.done.clone()
        self.delta = self.q.new_zeros(n, 25, 2)
        self.error = self.q.new_zeros(n, 2)
        self.hist = self.q.new_zeros(n, 10, 96)
        self.support = self.q.new_zeros(n, 4, 54)
        self.offset = self.q.new_zeros(1, 14, 3)
        self.offset[:, 7, 2] = 0.5
        self.narrow = self.q.new_tensor([0.1, 0.075, 0.075, 0.1, 0.1, 0.075, 0.075]).square()
        self.ankle = torch.tensor([4, 5, 10, 11], device=self.device)
        self.points = torch.tensor([7, 10, 13, 2, 5, 3, 6], device=self.device)
        self.distal = torch.tensor([3, 6, 10, 13], device=self.device)
        self.proximal = self.distal - 1
        self.feet = self.distal[:2]
        self.cv = wp.to_torch(self.d.cvel)
        self.com = wp.to_torch(self.d.subtree_com)
        self.ankle_before = self.q.new_zeros(n, 4)
        self.old_frame = torch.zeros(n, dtype=torch.int32, device=self.device)
        self.prev_obs = torch.zeros_like(self.obs)
        self.terminal_obs = torch.empty_like(self.obs)
        self.critic = self.q.new_zeros(n, 2043)
        self.prev_critic = torch.zeros_like(self.critic)
        self.terminal_critic = torch.empty_like(self.critic)
        if self.fast_env:
            self._init_fast_args()
        self.reset()

    def _init_fast_args(self):
        order = self.control[4]
        self._fe_obs_args = list(map(wp.from_torch, [
            self.ref, self.ends, self.clip, self.frame, order, self.q, self.v,
            self.default, self.act, self.obs, self.flags, self.future_offsets, self.obs_rng,
        ]))
        self._fe_rew_args = list(map(wp.from_torch, [
            self.ref, self.old_frame, self.ids, self.pos, self.rot, self.cv, self.com,
            self.q, self.v, self.ankle_before, self.contacts.peak, self.stats,
            self.score, self.limits, self.delta, self.error, self.acc_weight, self.channels,
        ]))
        self._fe_critic_args = list(map(wp.from_torch, [
            self.ref, self.frame, self.ids, self.contacts.ids_i32, order,
            self.q, self.v, self.pos, self.rot, self.default, self.act, self.contacts.peak,
            self.error, self.obs, self.critic, self.terminal_obs, self.terminal_critic,
            self.done.view(torch.uint8),
        ]))

    def _fast_transition(self, initial):
        from . import fast_env

        self.transition(initial, skip_obs=1)
        wp.launch(
            fast_env.build_obs_2d,
            (self.n, 32),
            inputs=self._fe_obs_args + [int(self.train), initial, self.seed],
        )

    def reset(self):
        if not hasattr(self, "sampler"):
            return super().reset()
        self.flags.zero_()
        self.stats.zero_()
        self.health.zero_()
        self.contacts.peak.zero_()
        self.contacts.net.zero_()
        self.done.zero_()
        self.timeout.zero_()
        self.error.zero_()
        self.sampler.reset()
        c, f = self.sampler.sample(self.n)
        self.clip.copy_(c)
        self.frame.copy_(f)
        if self.fast_env:
            from . import fast_env

            self._fast_transition(1)
            self.ctrl.copy_(self.q[:, 7:])
            self._reset_delay(None)
            mw.kinematics(self.m, self.d)
            wp.launch(fast_env.fused_critic_2d, (self.n, 32), inputs=self._fe_critic_args + [0])
            return
        self.transition(1)
        self.ctrl.copy_(self.q[:, 7:])
        self._reset_delay(None)
        mw.kinematics(self.m, self.d)
        first = self.critic_state(torch.ones_like(self.done))
        self.critic.copy_(first)

    def physics(self):
        for _ in range(3):
            self._substep()
        self.ankle_before.copy_(self.v[:, 6:].index_select(1, self.ankle))
        self._substep()

    def critic_state(self, reset):
        root = rotation(self.q[:, 3:7])
        ref = self.ref.index_select(0, self.frame)

        def local(v):
            return (v - self.q[:, None, :3]) @ root

        def ori(q):
            return (root[:, None].transpose(-1, -2) @ rotation(q))[..., :2].flatten(1)

        history = torch.cat((
            (self.v[:, :3, None] * root).sum(1), self.v[:, 3:6],
            (self.q[:, 7:] - self.default).index_select(1, self.joints),
            self.v[:, 6:].index_select(1, self.joints), self.act, -root[:, 2],
        ), dim=1)
        force = self.contacts.peak[:, :18].masked_fill(reset[:, None], 0.0)
        support = torch.cat((
            (force > 1.0).float(), self.pos.index_select(1, self.contacts.ids)[:, :, 2],
            torch.log1p(0.01 * force),
        ), dim=1)

        def roll(buf, x):
            nxt = torch.cat((buf[:, 1:], x[:, None]), dim=1)
            return torch.where(reset[:, None, None], x[:, None], nxt)

        self.hist.copy_(roll(self.hist, history))
        self.support.copy_(roll(self.support, support))
        terms = [x.flatten(1) for x in self.hist.split([3, 3, 29, 29, 29, 3], dim=-1)]
        return torch.cat([
            self.obs[:, 1019:], local(ref[:, None, :3]).flatten(1), ori(ref[:, None, 3:7]),
            local(self.pos.index_select(1, self.bodies)).flatten(1),
            ori(self.rot.index_select(1, self.bodies)), *terms,
            (self.error / 0.1).clamp(-5, 5), self.support.flatten(1),
        ], dim=1)

    def rewards(self, frame):
        ref = self.ref.index_select(0, frame)
        target = ref[:, :182].view(self.n, 14, 13)
        p = self.pos.index_select(1, self.bodies)
        q = self.rot.index_select(1, self.bodies)
        cv = self.cv.index_select(1, self.bodies)
        omega = cv[:, :, :3]
        vel = cv[:, :, 3:] + torch.linalg.cross(omega, p - self.com[:, 1:2])
        drift = p[:, 0] - ref[:, :3]
        fresh = (self.stats[:, 3] == 1)[:, None]
        self.error.copy_(torch.where(fresh, 0.0, drift[:, :2] - self.delta[:, 0]))
        self.delta.copy_(torch.where(
            fresh[:, :, None], drift[:, None, :2],
            torch.cat((self.delta[:, 1:], drift[:, None, :2]), dim=1),
        ))

        def kernel(d, s):
            return torch.exp(-d.square().sum(-1) / (s * s))

        def sq_angle(a, b):
            u, v = a[:, 1:], b[:, 1:]
            xyz = a[:, :1] * v - b[:, :1] * u - torch.linalg.cross(u, v)
            w = (a * b).sum(-1).abs().clamp_max(1.0)
            return (2.0 * torch.atan2(xyz.norm(dim=-1), w)).square()

        root_sq = sq_angle(q[:, 0], ref[:, 3:7])
        root_terms = dict(
            motion_global_root_pos=kernel(drift, 0.30),
            motion_global_root_ori=torch.exp(-root_sq / 0.16),
            motion_anchor_lin_vel_xy=kernel(vel[:, 0, :2] - ref[:, 7:9], 0.25),
            motion_anchor_displacement_xy=kernel(self.error, 0.2),
        )
        if self.fine_mode_id > 0:
            drift_sq = drift.square().sum(-1)
            drift_c = torch.sqrt(drift_sq + 1.0e-5) - 3.1622777e-3
            root_pos_f = 0.5 * torch.exp(-drift_c / 0.06) + 0.5 * torch.exp(-drift_sq / 0.0064)
            root_z_f = torch.exp(-drift[:, 2].square() / 0.001225)
            ang_c = torch.sqrt(root_sq + 2.5e-5) - 5.0e-3
            root_ori_f = 0.5 * torch.exp(-ang_c / 0.045) + 0.5 * torch.exp(-root_sq / 0.0036)
            w_rp, w_rz, w_ro = (1.2, 0.8, 1.0) if self.fine_mode_id == 2 else (1.0, 0.7, 1.3)
            root_terms["root_pos_fine"] = w_rp * root_pos_f
            root_terms["root_z_fine"] = w_rz * root_z_f
            root_terms["root_ori_fine"] = w_ro * root_ori_f

        mat_p = rotation(q)
        mat_t = rotation(target[:, :, 3:7])

        def local_points(x, mat):
            return (x - x[:, :1] + (mat @ self.offset.unsqueeze(-1)).squeeze(-1)) @ mat[:, 0]

        a = local_points(p, mat_p)
        b = local_points(target[:, :, :3], mat_t)
        err = (a - b).index_select(1, self.points).square().sum(-1)
        track = (0.3 * torch.exp(-err / 0.09) + 0.7 * torch.exp(-err / self.narrow)).mean(1)

        def direction(x):
            return x.index_select(1, self.distal) - x.index_select(1, self.proximal)

        limb = 0.5 + 0.5 * torch.nn.functional.cosine_similarity(
            direction(a), direction(b), dim=-1
        ).mean(1)

        def velocity(d, std):
            return torch.exp(-d.square().sum(-1).mean(1) / (std * std))

        body_terms = dict(
            motion_body_pos=self.score[:, 0],
            motion_body_ori=self.score[:, 1],
            tracking_vr_5point=2.0 * track,
            limb_segment_direction_cosine=limb,
            motion_body_lin_vel=velocity(vel - target[:, :, 7:10], 1.0),
            motion_body_ang_vel=velocity(omega - target[:, :, 10:13], 3.14),
        )
        if self.fine_mode_id > 0:
            rel_p = p[:, 1:] - p[:, :1]
            rel_t = target[:, 1:, :3] - target[:, :1, :3]
            d_wrel = (rel_p - rel_t).square().sum(-1)
            d_wrel_c = torch.sqrt(d_wrel + 4.0e-6) - 2.0e-3
            body_pos_wrel = (
                0.5 * torch.exp(-d_wrel_c / 0.020) + 0.5 * torch.exp(-d_wrel / 0.000625)
            ).mean(1)
            d_loc = (rel_p @ mat_p[:, 0] - rel_t @ mat_t[:, 0]).square().sum(-1)
            d_loc_c = torch.sqrt(d_loc + 4.0e-6) - 2.0e-3
            body_pos_loc = (
                0.5 * torch.exp(-d_loc_c / 0.020) + 0.5 * torch.exp(-d_loc / 0.000625)
            ).mean(1)
            ori_w = (3.0 - (mat_p[:, 1:] * mat_t[:, 1:]).sum(dim=(-2, -1))).clamp_min(0.0)
            ow_c = torch.sqrt(ori_w + 2.5e-5) - 5.0e-3
            body_ori_w = (0.5 * torch.exp(-ow_c / 0.050) + 0.5 * torch.exp(-ori_w / 0.0049)).mean(1)
            dq_err2 = (self.q[:, 7:] - ref[:, 182:211]).square()
            dq_c = torch.sqrt(dq_err2 + 2.5e-5) - 5.0e-3
            joint_pos_f = (
                0.35 * torch.exp(-dq_err2 / 0.0225) + 0.65 * torch.exp(-dq_c / 0.035)
            ).mean(1)
            joint_vel_f = torch.exp(-(self.v[:, 6:] - ref[:, 211:240]).square() / 2.25).mean(1)
            body_terms["body_pos_wrel_fine"] = 1.2 * body_pos_wrel
            body_terms["body_pos_loc_fine"] = 0.8 * body_pos_loc
            if self.fine_mode_id == 2:
                ee_idx = self.distal - 1
                d_ee = d_wrel.index_select(1, ee_idx)
                d_ee_c = d_wrel_c.index_select(1, ee_idx)
                ee_mid = (0.5 * torch.exp(-d_ee_c / 0.080) + 0.5 * torch.exp(-d_ee / 0.0025)).mean(1)
                body_terms["body_ori_w_fine"] = 1.2 * body_ori_w
                body_terms["ee_pos_wrel_mid"] = 1.2 * ee_mid
                body_terms["joint_pos_fine"] = 1.3 * joint_pos_f
                body_terms["joint_vel_fine"] = 0.3 * joint_vel_f
            else:
                body_terms["body_ori_w_fine"] = 1.0 * body_ori_w
                body_terms["joint_pos_fine"] = 1.5 * joint_pos_f
                body_terms["joint_vel_fine"] = 0.5 * joint_vel_f

        def huber(x):
            z = x.relu()
            return torch.where(z < 0.10, 5.0 * z.square(), z - 0.05)

        feet = target.index_select(1, self.feet)
        z = feet[:, :, 2]
        clear = huber(z - p.index_select(1, self.feet)[:, :, 2] - 0.02)
        lateral = huber((a - b).index_select(1, self.feet).norm(dim=-1) - 0.03)
        touch = (z > 0.15) * torch.log1p(self.contacts.peak[:, 18:] / 25.0)
        swing = ((z - 0.12) / 0.08).clamp(0, 1)
        weight = torch.sigmoid((ref[:, 2] - 0.55) / 0.04)
        loss = weight * (swing * (0.5 * (clear + lateral) + touch)).sum(1)
        after = self.v[:, 6:].index_select(1, self.ankle)
        acc = ((after - self.ankle_before) / 0.005).reshape(self.n, 2, 2)
        accel = (acc.square().sum(2) * kernel(feet[:, :, 7:10], 0.8)).sum(1)
        foot_terms = dict(
            upright_swing_foot_clearance_penalty=-2.5 * loss, feet_acc=-2.5e-6 * accel
        )
        lo, hi = self.limits.unbind(1)
        margin = 0.05 * (hi - lo)
        low = torch.minimum(lo + margin, torch.maximum(lo + 0.02, ref[:, 182:211] - 0.03))
        high = torch.maximum(hi - margin, torch.minimum(hi - 0.02, ref[:, 182:211] + 0.03))
        limit = ((low - self.q[:, 7:]).relu() + (self.q[:, 7:] - high).relu()).sum(1)
        regularizers = dict(
            action_rate_l2=self.reg_scale * self.score[:, 2],
            residual_action_acc_l2=self.reg_scale * self.acc_weight * self.score[:, 3],
            joint_limit=-10.0 * limit,
        )
        groups = (root_terms, body_terms, foot_terms, regularizers)
        for channel, group in enumerate(groups):
            first, *rest = group.values()
            self.channels[:, channel] = sum(rest, first)
        self.channels.mul_(0.02)
        return groups

    def capture(self, physics_only=False):
        if physics_only:
            return super().capture(True)
        return TrainingGraphs(self)

    def step(self):
        self._training_step(self.sampler.advance())

    def _training_step(self, refresh):
        if self.fast_env:
            from . import fast_env

            self.prev_obs.copy_(self.obs)
            self.prev_critic.copy_(self.critic)
            self.contacts.peak.zero_()
            self.old_frame.copy_(self.frame)
            self.command_root.copy_(self.q[:, :7])
            wp.launch(mdp.decode, (self.n, 29), inputs=self.decoder)
            self._apply_delay()
            self.physics()
            mw.kinematics(self.m, self.d)
            self._fast_transition(0)
            mw.com_pos(self.m, self.d)
            mw.com_vel(self.m, self.d)
            wp.launch(
                fast_env.fused_rewards_kernel,
                self.n,
                inputs=self._fe_rew_args + [self.fine_mode_id, self.reg_scale],
            )
            failed = self.flags[:, 0].bool()
            self.timeout.copy_(self.flags[:, 2].bool() & ~failed)
            self.done.copy_(failed | self.timeout)
            self.sampler.observe(self.old_frame, failed)
            if refresh:
                self.sampler.refresh()
            wp.launch(fast_env.fused_critic_2d, (self.n, 32), inputs=self._fe_critic_args + [1])
            c, f = self.sampler.sample(self.n)
            self.clip.copy_(torch.where(self.done, c, self.clip))
            self.frame.copy_(torch.where(self.done, f, self.frame))
            self._fast_transition(2)
            self._reset_delay(self.done)
            mw.kinematics(self.m, self.d)
            wp.launch(fast_env.fused_critic_2d, (self.n, 32), inputs=self._fe_critic_args + [2])
            return
        self.contacts.peak.zero_()
        old_frame = self.frame.clone()
        self.command_root.copy_(self.q[:, :7])
        super().step()
        mw.com_pos(self.m, self.d)
        mw.com_vel(self.m, self.d)
        self.rewards(old_frame)
        failed = self.flags[:, 0].bool()
        self.timeout.copy_(self.flags[:, 2].bool() & ~failed)
        self.done.copy_(failed | self.timeout)
        self.sampler.observe(old_frame, failed)
        if refresh:
            self.sampler.refresh()
        self.terminal_obs.copy_(self.obs)
        self.terminal_critic.copy_(self.critic_state(torch.zeros_like(self.done)))
        c, f = self.sampler.sample(self.n)
        self.clip.copy_(torch.where(self.done, c, self.clip))
        self.frame.copy_(torch.where(self.done, f, self.frame))
        self.transition(2)
        self._reset_delay(self.done)
        mw.kinematics(self.m, self.d)
        self.error.masked_fill_(self.done[:, None], 0.0)
        history = self.hist.clone()
        support = self.support.clone()
        reset_critic = self.critic_state(self.done)
        self.hist.copy_(torch.where(self.done[:, None, None], self.hist, history))
        self.support.copy_(torch.where(self.done[:, None, None], self.support, support))
        self.critic.copy_(torch.where(self.done[:, None], reset_critic, self.terminal_critic))

    def check(self):
        super().check()
        if not all(torch.isfinite(t).all().item() for t in (self.channels, self.critic)):
            raise FloatingPointError("training state")
