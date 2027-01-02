"""Direct MJWarp engine (fused FastFlatEngine with DR and dual-channel EE rewards)."""

from importlib.metadata import version
import os
from pathlib import Path
import re
import threading
from xml.etree import ElementTree as ET

import mujoco as mj
import mujoco_warp as mw
import numpy as np
import torch
import warp as wp

from flashmimic.config_schema import validate_gpu_ref_cache_frames
from flashmimic.robots import G1, REGISTERED_ROBOT_SPECS, T800, from_cfg

from . import mdp

DEFAULT_FUTURE_OFFSETS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
MULTISCALE_1S_FUTURE_OFFSETS = (1, 2, 3, 5, 8, 12, 18, 26, 37, 50)
FINE_REWARD_MODES = {"off": 0, "dual": 1, "dual_ee": 2}
MIN_MUJOCO_VERSION = (4, 1, 0)


def _parse_version_tuple(raw: str) -> tuple[int, int, int]:
    match = re.match(r"^\s*(\d+)\.(\d+)\.(\d+)", str(raw))
    if match is None:
        raise RuntimeError(f"cannot parse version string: {raw!r}")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def _require_mj_mjw_version(
    min_ver: tuple[int, int, int] = MIN_MUJOCO_VERSION,
    *,
    mj_version: str | None = None,
    mjw_version: str | None = None,
) -> None:
    mj_raw = mj.__version__ if mj_version is None else str(mj_version)
    mjw_raw = version("mujoco-warp") if mjw_version is None else str(mjw_version)
    mj_ver = _parse_version_tuple(mj_raw)
    mjw_ver = _parse_version_tuple(mjw_raw)
    if mj_ver < min_ver or mjw_ver < min_ver:
        req = ".".join(str(x) for x in min_ver)
        raise RuntimeError(f"require MJ/MJW >= {req} (got mujoco={mj_raw}, mujoco-warp={mjw_raw})")


def resolve_future_offsets(raw=None):
    if raw is None:
        return DEFAULT_FUTURE_OFFSETS
    vals = tuple(int(x) for x in raw)
    if len(vals) != 10 or vals[0] < 1 or any(b <= a for a, b in zip(vals, vals[1:])):
        raise ValueError(f"invalid future_frame_offsets: {raw!r}")
    return vals


def layout(names, spec=None):
    if spec is None:
        seq = tuple(names)
        spec = next((s for s in REGISTERED_ROBOT_SPECS if seq in (s.joints, s.policy)), G1)
    if tuple(names) not in (spec.joints, spec.policy):
        raise ValueError(f"joint names do not match RobotSpec {spec.name!r}")
    perm, sign = [], []

    def block(s, idx=None):
        base = len(perm)
        perm.extend(base + j for j in (range(len(s)) if idx is None else idx))
        sign.extend(s)

    flip, axes = list(spec.mirror_joint_perm), list(spec.mirror_joint_sign)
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


def _inline_mjcf_includes(root: ET.Element, base_dir: Path) -> None:
    i = 0
    while i < len(root):
        child = root[i]
        if child.tag == "include":
            rel = child.get("file")
            if not rel:
                raise ValueError("MJCF <include> missing file attribute")
            inc_path = (base_dir / rel).resolve()
            inc_root = ET.parse(inc_path).getroot()
            _inline_mjcf_includes(inc_root, inc_path.parent)
            root.remove(child)
            children = list(inc_root)
            for offset, sub in enumerate(children):
                root.insert(i + offset, sub)
            i += len(children)
        else:
            i += 1


def prepare_mjcf_xml(
    xml,
    action,
    trim=False,
    terrain_box_slots=0,
    spec=None,
    *,
    disable_sensors=False,
    prune_self_collision=False,
):
    """Apply FlashMimic sole contact priority and optional trim/terrain/opt-in MJCF slots."""
    from .mjcf_opt import append_terrain_box_slots, apply_mjcf_simplifications

    if (
        isinstance(terrain_box_slots, bool)
        or not isinstance(terrain_box_slots, int)
        or not (0 <= terrain_box_slots <= 12)
    ):
        raise ValueError(f"invalid terrain_box_slots: {terrain_box_slots!r}")
    spec = from_cfg(action if spec is None else spec)
    xml_path = Path(xml)
    tree = ET.parse(xml_path)
    _inline_mjcf_includes(tree.getroot(), xml_path.parent)
    if spec is G1:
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
    elif spec is T800:
        for body_name in spec.resolved_contact_foot_bodies:
            body = tree.find(f".//body[@name='{body_name}']")
            sole = [] if body is None else body.findall("geom")
            if len(sole) != 3:
                raise ValueError(f"{body_name} sole layout")
            for geom in sole:
                geom.set("priority", "1")
    apply_mjcf_simplifications(
        tree.getroot(),
        spec,
        disable_sensors=bool(disable_sensors),
        prune_self_collision=bool(prune_self_collision),
    )
    append_terrain_box_slots(tree.getroot(), terrain_box_slots)
    if action.get("actuator_profile") or action.get("foot_condim") is not None:
        from .hardware_dr import apply_xml_overrides

        apply_xml_overrides(tree, action)
    return ET.tostring(tree.getroot(), encoding="unicode"), spec


def extract_drive(m, action, spec=None):
    """Validate an already-compiled MjModel against the FlashMimic plant & decoder contract."""
    spec = from_cfg(action if spec is None else spec)
    dof = spec.dof
    names = [m.joint(int(j)).name for j in m.actuator_trnid[:, 0]]
    if (
        names != list(action["actuator_names"])
        or tuple(names) != spec.joints
        or (m.nq, m.nv, m.nu) != (7 + dof, 6 + dof, dof)
        or m.opt.timestep != 0.005
        or m.opt.integrator != mj.mjtIntegrator.mjINT_IMPLICITFAST
    ):
        raise ValueError("plant")
    np.testing.assert_array_equal(m.actuator_trnid[:, 0], np.arange(1, dof + 1))
    g0 = action.get("normalized_action_gain")
    gmax = action.get("normalized_action_gain_max")
    if (
        action["normalized_action_mode"] != "reference_residual"
        or g0 is None
        or isinstance(g0, bool)
        or not (0.5 <= float(g0) <= 4.5)
        or gmax is None
        or isinstance(gmax, bool)
        or not (float(g0) <= float(gmax) <= 20.0)
        or action["action_clip_value"] != 20.0
    ):
        raise ValueError("decoder")
    spec.resolve_vff(action["reference_velocity_feedforward"])
    scale = [action["scale"][j] for j in names]
    return np.stack((
        m.actuator_gainprm[:, 0], -m.actuator_biasprm[:, 2], *m.actuator_forcerange.T,
        m.dof_armature[6:], scale, m.key("stand").qpos[7:],
    ))


def model(
    xml,
    action,
    trim=False,
    noslip=False,
    terrain_box_slots=0,
    spec=None,
    *,
    disable_sensors=False,
    prune_self_collision=False,
):
    from .mjcf_opt import apply_mjmodel_options

    _require_mj_mjw_version()
    xml_str, spec = prepare_mjcf_xml(
        xml,
        action,
        trim=trim,
        terrain_box_slots=terrain_box_slots,
        spec=spec,
        disable_sensors=disable_sensors,
        prune_self_collision=prune_self_collision,
    )
    m = mj.MjModel.from_xml_string(xml_str)
    apply_mjmodel_options(m, disable_sensors=bool(disable_sensors), noslip=bool(noslip))
    return m, extract_drive(m, action, spec=spec)


_UNEXPANDED_ENV_RE = re.compile(r"\$\{[^}]+\}|\$[A-Za-z_][A-Za-z0-9_]*")


def _normalize_device_like(raw_dev) -> torch.device:
    if isinstance(raw_dev, torch.device):
        dev = raw_dev
    else:
        dev = torch.device(str(raw_dev))
    if dev.type == "cuda" and dev.index is None:
        idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
        dev = torch.device("cuda", idx)
    return dev


def _inspect_container_device(obj, probe_attrs: tuple[str, ...]) -> torch.device | None:
    """Extract the resident torch.device from a Warp/MuJoCo model or data container."""
    if obj is None:
        return None
    direct_dev = getattr(obj, "device", None)
    if direct_dev is not None and not callable(direct_dev):
        return _normalize_device_like(direct_dev)
    for attr in probe_attrs:
        val = getattr(obj, attr, None)
        if val is None:
            continue
        if isinstance(val, torch.Tensor):
            return _normalize_device_like(val.device)
        val_dev = getattr(val, "device", None)
        if val_dev is not None and not callable(val_dev):
            return _normalize_device_like(val_dev)
        try:
            return _normalize_device_like(wp.to_torch(val).device)
        except Exception:
            continue
    if hasattr(obj, "__dict__"):
        for val in vars(obj).values():
            if isinstance(val, torch.Tensor):
                return _normalize_device_like(val.device)
            val_dev = getattr(val, "device", None)
            if val_dev is not None and not callable(val_dev):
                try:
                    return _normalize_device_like(val_dev)
                except Exception:
                    continue
    return None


def _resolve_curriculum_sampler_args(motion_params: dict, fm_meta: dict) -> tuple[str, str | None, str] | None:
    """Resolve optional PrototypeCriticalSampling arguments; fall back to Sampling when unset."""
    core_index_raw = motion_params.get("source_core_index") or fm_meta.get("source_core_index")
    if not core_index_raw:
        return None
    expanded = os.path.expandvars(str(core_index_raw))
    if _UNEXPANDED_ENV_RE.search(expanded):
        raise ValueError(
            f"Unexpanded environment placeholder in source_core_index={core_index_raw!r}; "
            "export the referenced variable to a valid core index JSON path."
        )
    core_sha256 = motion_params.get("source_core_sha256") or fm_meta.get("source_core_sha256")
    schedule_mode = motion_params.get("source_schedule_mode") or fm_meta.get("source_schedule_mode")
    return expanded, (str(core_sha256) if core_sha256 else None), str(schedule_mode or "standard")


def _resolve_target_device(ref: torch.Tensor, device) -> torch.device:
    if device is None:
        return ref.device
    return _normalize_device_like(device)


class _GuardedCUDAGraph:
    """CUDA graph wrapper holding a strong Engine reference and blocking replay after close()."""

    def __init__(self, engine: "Engine", graph: torch.cuda.CUDAGraph) -> None:
        self._engine = engine
        self._graph = graph

    def replay(self) -> None:
        with self._engine._lock():
            self._engine._ensure_open()
            self._graph.replay()

    def __getattr__(self, name: str):
        return getattr(self._graph, name)


class Engine:
    def __init__(
        self, m, drive, ref, ends, n, train=False, seed=7, njmax=384, future_offsets=None,
        friction_stratified=None, delay_prob=0.0, delay_prob_start=None, wrist_load_dr=None,
        nconmax=64, terrain_pack=None, height_noise_max=0.0, blind_mode="none",
        actor_blind_terrain=False, spec=None, vff=None,
        device_model=None, device_data=None, device=None,
        hardware_dr=None, action_gain_max=4.5, action_gain_g0=2.25, gpu_ref_cache_frames: int = 0,
    ):
        self._lifecycle_lock = threading.RLock()
        self._ref_uva_handle = None
        self._wp_ref = None
        self.args = None
        self._closed = False
        self.spec = from_cfg(spec)
        dof = self.spec.dof
        if len(self.spec.bodies) != 14:
            raise ValueError("Engine requires 14 tracked bodies")
        target_device = _resolve_target_device(ref, device)
        if ref.device.type != "cpu" and ref.device != target_device:
            raise ValueError(
                f"reference tensor device {ref.device} does not match target device {target_device}"
            )
        if ref.device.type == "cpu" and target_device.type not in ("cpu", "cuda"):
            raise ValueError(
                f"unsupported target device {target_device} for CPU reference tensor"
            )
        use_uva = ref.device.type == "cpu" and target_device.type == "cuda"
        if use_uva and terrain_pack is not None:
            raise ValueError(
                "CPU-pinned UVA motion table is not supported with terrain_pack; "
                "place ref on the target CUDA device when terrain_pack is enabled"
            )
        self.n, self.train, self.seed, self.device = n, train, seed, target_device
        self.delay_prob = float(delay_prob)
        if not (0.0 <= self.delay_prob <= 1.0) or (self.delay_prob > 0.0 and not train):
            raise ValueError(f"invalid delay_prob: {delay_prob!r}")
        self.delay_prob_start = self.delay_prob if delay_prob_start is None else float(delay_prob_start)
        if not (0.0 <= self.delay_prob_start <= 1.0):
            raise ValueError(f"invalid delay_prob_start: {delay_prob_start!r}")
        if isinstance(action_gain_g0, bool) or not (0.5 <= float(action_gain_g0) <= 4.5):
            raise ValueError(f"invalid action_gain_g0: {action_gain_g0!r}")
        if isinstance(action_gain_max, bool) or not (float(action_gain_g0) <= float(action_gain_max) <= 20.0):
            raise ValueError(f"invalid action_gain_max: {action_gain_max!r}")
        self._gain_g0 = float(action_gain_g0)
        self._gain_outer = float(action_gain_max) - self._gain_g0
        hdr_cfg = None
        if hardware_dr is not None:
            from .hardware_dr import parse_hardware_dr_config

            hdr_cfg = parse_hardware_dr_config(hardware_dr)
            if hdr_cfg is not None and not train:
                raise ValueError("hardware_dr requires train=True")
        offsets = resolve_future_offsets(future_offsets)
        self._max_future = max(offsets)
        validate_gpu_ref_cache_frames(gpu_ref_cache_frames, self._max_future)
        self.gpu_ref_cache_frames = gpu_ref_cache_frames if use_uva else 0
        if offsets[0] != 1:
            raise ValueError("first future offset must be 1 for t+1 goal/VFF")
        if ref.shape != (int(ends[-1]), self.spec.ref_width) or not ref.is_contiguous():
            raise ValueError("reference")
        if not (np.diff(np.r_[0, ends]) >= 2).all():
            raise ValueError("short clip")
        if (device_model is None) != (device_data is None):
            raise ValueError("device_model and device_data must either both be provided or both be None")
        if device_model is not None:
            model_dev = _inspect_container_device(
                device_model,
                ("body_mass", "geom_pos", "qpos0", "jnt_range", "dof_armature", "body_pos"),
            )
            if model_dev is not None and model_dev != target_device:
                raise ValueError(
                    f"device_model device {model_dev} does not match target device {target_device}"
                )
        if device_data is not None:
            data_dev = _inspect_container_device(device_data, ("qpos", "qvel", "xpos", "xquat", "ctrl"))
            if data_dev is not None and data_dev != target_device:
                raise ValueError(
                    f"device_data device {data_dev} does not match target device {target_device}"
                )
        if train and wrist_load_dr is not None:
            prob, max_kg = float(wrist_load_dr[0]), float(wrist_load_dr[1])
            if not (0.0 <= prob <= 1.0 and 0.0 <= max_kg <= 2.0):
                raise ValueError(f"invalid wrist_load_dr: {wrist_load_dr!r}")
        if train and friction_stratified is not None:
            n_low, lo_a, lo_b, hi_a, hi_b = friction_stratified
            n_low = int(n_low)
            if not (1 <= n_low < 64 and 0.1 <= lo_a <= lo_b <= hi_a <= hi_b <= 3.0):
                raise ValueError(f"invalid friction_stratified: {friction_stratified!r}")
        if target_device.type == "cuda":
            if getattr(getattr(getattr(wp, "_src", None), "context", None), "runtime", None) is None:
                wp.init()
            wp_target = wp.device_from_torch(self.device)
            if wp.get_device() != wp_target:
                raise ValueError(
                    f"Warp active device {wp.get_device()} does not match target CUDA device {wp_target}"
                )
        self.ref = ref
        if use_uva:
            from flashmimic.tasks.pinned_motion_table import register_cuda_mapped

            self._ref_uva_handle = register_cuda_mapped(ref, device=self.device)
        try:
            if self._ref_uva_handle is not None:
                self._wp_ref = wp.array(
                    ptr=self._ref_uva_handle.data_ptr(),
                    dtype=wp.float32,
                    shape=tuple(ref.shape),
                    device=wp.device_from_torch(self.device),
                )
            else:
                self._wp_ref = wp.from_torch(ref)
            fields = list(("body_mass", "body_inertia", "body_ipos", "geom_friction") if train else ())
            if (
                train
                and wrist_load_dr is not None
                and float(wrist_load_dr[0]) > 0.0
                and float(wrist_load_dr[1]) > 0.0
            ):
                for k in ("body_subtreemass", "body_invweight0", "dof_invweight0", "actuator_acc0"):
                    if k not in fields:
                        fields.append(k)
                if int(m.ntendon) > 0 and "tendon_invweight0" not in fields:
                    fields.append("tendon_invweight0")
            if hdr_cfg is not None:
                from .hardware_dr import extra_model_batch_fields

                for k in extra_model_batch_fields(hdr_cfg):
                    if k not in fields:
                        fields.append(k)
            if terrain_pack is not None:
                for k in ("geom_pos", "geom_quat", "geom_size", "geom_rbound", "geom_aabb"):
                    if k not in fields:
                        fields.append(k)
            self.njmax = njmax
            self.nconmax = int(nconmax)
            if device_model is not None:
                self.m = device_model
                self.d = device_data
            else:
                self.m = mw.put_model(m, batch_sizes={k: n for k in fields} if fields else None)
                self.d = mw.make_data(m, nworld=n, nconmax=self.nconmax, njmax=njmax)
            if hasattr(self.m, "kinematics_lanes"):
                self.m.kinematics_lanes = ()

            def tensor(data, dtype=torch.float32):
                return torch.as_tensor(data, dtype=dtype, device=self.device)

            def zeros(cols, dtype=torch.float32):
                return torch.zeros(n, cols, device=self.device, dtype=dtype)

            self.q, self.v, self.pos, self.rot, self.ctrl = map(
                wp.to_torch, (self.d.qpos, self.d.qvel, self.d.xpos, self.d.xquat, self.d.ctrl)
            )
            if self.q.device != self.device:
                raise ValueError(
                    f"simulation data device {self.q.device} does not match target device {self.device}"
                )
            self.default = tensor(drive[-1]).expand(n, -1).clone()
            self.wrist_load_extra = None
            if train:
                parts = [m.body(name).id for name in self.spec.mass_bodies]
                factor = zeros(len(parts)).uniform_(0.8, 2.5)
                if self.spec is not G1:
                    factor[:, 0].uniform_(*self.spec.torso_scale)
                if (
                    hdr_cfg is not None
                    and hdr_cfg.torso_load_dr is not None
                    and hdr_cfg.torso_load_dr.replace_base_mass_scale
                ):
                    # Opt-in single-layer torso mass DR: keep torso_link at exact nominal
                    # XML mass here so hardware_dr.torso_load_dr applies the sole calibrated delta.
                    factor[:, 0] = 1.0
                wp.to_torch(self.m.body_mass)[:, parts] *= factor
                wp.to_torch(self.m.body_inertia)[:, parts] *= factor[:, :, None]
                if wrist_load_dr is not None:
                    prob, max_kg = float(wrist_load_dr[0]), float(wrist_load_dr[1])
                    if prob > 0.0 and max_kg > 0.0:
                        wrists = parts[1:]
                        mass = wp.to_torch(self.m.body_mass)
                        inertia = wp.to_torch(self.m.body_inertia)
                        has_load = (torch.rand((n, 1), device=self.device) < prob).float()
                        extra = has_load * zeros(2).uniform_(0.0, max_kg)
                        old_m = mass[:, wrists].clone()
                        ratio = (old_m + extra) / old_m
                        mass[:, wrists] = old_m + extra
                        inertia[:, wrists] *= ratio[:, :, None]
                        self.wrist_load_extra = extra
                ipos_scale = tensor([0.025, 0.05, 0.05])
                if (
                    hdr_cfg is not None
                    and hdr_cfg.torso_load_dr is not None
                    and hdr_cfg.torso_load_dr.replace_base_com_x
                ):
                    # Opt-in single-layer torso CoM-X DR: leave X at exact nominal XML body_ipos[0]
                    # (preserving Y/Z +/-0.05 m DR) so hardware_dr applies the sole calibrated X delta.
                    ipos_scale = tensor([0.0, 0.05, 0.05])
                wp.to_torch(self.m.body_ipos)[:, parts[0]] += zeros(3).uniform_(-1, 1) * ipos_scale
                self.default.add_(zeros(dof).uniform_(-0.01, 0.01))
                friction = wp.to_torch(self.m.geom_friction)
                if friction_stratified is not None:
                    n_low, lo_a, lo_b, hi_a, hi_b = friction_stratified
                    n_low = int(n_low)
                    low = torch.linspace(float(lo_a), float(lo_b), n_low, device=self.device)
                    high = torch.linspace(float(hi_a), float(hi_b), 64 - n_low, device=self.device)
                    buckets = torch.cat((low, high), dim=0)
                else:
                    buckets = zeros(1).new_empty(64).uniform_(0.3, 1.6)
                friction[:, :, 0] = buckets[torch.randint(64, (n, 1), device=self.device)]
                self.hardware_dr = None
                if hdr_cfg is not None:
                    from .hardware_dr import HardwareDRState

                    self.hardware_dr = HardwareDRState(hdr_cfg, m, self.m, n, dof, self.device, self.ctrl)
                    if self.hardware_dr.has_substep_delay:
                        if self.delay_prob > 0.0 and abs(self.delay_prob - self.hardware_dr.target_cov) > 1e-6:
                            raise ValueError("delay_prob conflicts with substep_delay_dr.target_cov")
                        self.delay_prob = self.hardware_dr.target_cov
                        self.delay_prob_start = self.hardware_dr.start_cov
                mw.set_const(self.m, self.d)
            else:
                self.hardware_dr = None
            if self.hardware_dr is not None and self.hardware_dr.has_substep_delay:
                self.delay_prob_t, self.delay_mask, self.prev_ctrl = self.hardware_dr.delay_cov_t, None, None
            else:
                self.delay_prob_t = torch.tensor(self.delay_prob_start, dtype=torch.float32, device=self.device) if self.delay_prob > 0.0 else None
                self.delay_mask = torch.zeros((n, 1), dtype=torch.bool, device=self.device) if self.delay_prob > 0.0 else None
                self.prev_ctrl = self.default.clone() if self.delay_prob > 0.0 else None
            self.ids = tensor([m.body(b).id for b in self.spec.bodies], torch.int32)
            self.ends = tensor(ends, torch.int32)
            self.clip = torch.arange(n, device=self.device, dtype=torch.int32) % len(ends)
            self.frame = torch.cat((self.ends.new_zeros(1), self.ends[:-1]))[self.clip.long()]
            self.actor_blind_terrain = bool(actor_blind_terrain)
            if terrain_pack is not None:
                from .terrain import TerrainAdapter, terrain_actor_obs_dim

                self.obs_dim = terrain_actor_obs_dim(self.spec, actor_blind_terrain=self.actor_blind_terrain)
            else:
                self.obs_dim = self.spec.actor_dim
            self.obs, self.mirror, self.units, self.act = (
                zeros(self.obs_dim), zeros(self.obs_dim), zeros(dof), zeros(dof)
            )
            self.terrain = None
            if terrain_pack is not None:
                self.terrain = TerrainAdapter(
                    self, m, terrain_pack, height_noise_max=height_noise_max, blind_mode=blind_mode
                )
            self.score, self.flags, self.stats = zeros(4), zeros(3, torch.int32), zeros(4)
            self.health = zeros(3, torch.int32)[0]
            self._wp_health = wp.from_torch(self.health)
            perm, sign = layout([m.joint(i + 1).name for i in range(dof)], spec=self.spec)
            order = tensor(self.spec.policy_to_joint, torch.int32)
            self.limits = tensor(m.jnt_range[1:])
            self.command_root = zeros(7)
            self.future_offsets = tensor(offsets, torch.int32)
            self.obs_rng = torch.zeros(n, dtype=torch.int32, device=self.device)
            self.residual_history = zeros(2 * dof)
            self._foot_idxs = tuple(self.spec.bodies.index(b) for b in self.spec.foot_bodies)
            self._wrist_idxs = tuple(self.spec.bodies.index(b) for b in self.spec.wrist_bodies)
            self._yaw_args = self.spec.yaw_limit if self.spec.yaw_limit is not None else (-1, 0.0, 0.0)
            self.vff = tensor(self.spec.resolve_vff(vff))
            self.inputs = [
                ref, self.ends, self.clip, self.frame, self.ids, order,
                self.q, self.v, self.pos, self.rot, wp.to_torch(self.d.qacc_warmstart),
                self.default, self.act, self.units, self.residual_history,
                self.obs, self.mirror, tensor(perm, torch.int32), tensor(sign),
                self.stats, self.score, self.flags, self.limits, self.command_root,
                self.future_offsets, self.obs_rng,
            ]
            self.control = [
                self.obs, self.units, self.default, tensor(drive[-2]), self.vff, order, self.act, self.ctrl,
            ]
            self.args = [self._wp_ref, *map(wp.from_torch, self.inputs[1:])]
            self.decoder = list(map(wp.from_torch, self.control))
            self.reset()
        except Exception:
            self.close()
            raise

    def _lock(self) -> threading.RLock:
        lock = getattr(self, "_lifecycle_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._lifecycle_lock = lock
        return lock

    def _ensure_open(self) -> None:
        if getattr(self, "_closed", False):
            raise RuntimeError("Engine has been closed and can no longer execute or replay graphs")

    def close(self) -> None:
        with self._lock():
            self._closed = True
            self._wp_ref = None
            self.args = None
            if hasattr(self, "_fe_obs_args"):
                self._fe_obs_args = None
            if hasattr(self, "_fe_rew_args"):
                self._fe_rew_args = None
            if hasattr(self, "_fe_critic_args"):
                self._fe_critic_args = None
            if hasattr(self, "_fe_gated_rew_args"):
                self._fe_gated_rew_args = None
            if hasattr(self, "_fe_dynamic_rew_args"):
                self._fe_dynamic_rew_args = None
            if getattr(self, "_ref_refresh_args", None) is not None:
                self._ref_refresh_args = None
                self.ref_win = self.ref_win_base = self.ref_win_clip = self.clip_starts = None
            handle = getattr(self, "_ref_uva_handle", None)
            if handle is not None:
                if (
                    getattr(self, "device", None) is not None
                    and self.device.type == "cuda"
                    and torch.cuda.is_available()
                    and torch.cuda.is_initialized()
                ):
                    torch.cuda.synchronize(self.device)
                handle.unregister()
                self._ref_uva_handle = None

    def _gather_ref(self, idx: torch.Tensor) -> torch.Tensor:
        with self._lock():
            self._ensure_open()
            if self._ref_uva_handle is None:
                return self.ref.index_select(0, idx)
            from flashmimic.tasks.pinned_motion_table import gather_pinned_rows

            return gather_pinned_rows(self.ref, self._ref_uva_handle, idx, device=self.device)

    def set_delay_prob(self, p: float) -> None:
        if self.delay_prob_t is not None:
            self.delay_prob_t.fill_(min(1.0, max(0.0, float(p))))

    def _apply_delay(self) -> None:
        if self.hardware_dr is not None and self.hardware_dr.has_substep_delay:
            self.hardware_dr.capture_issued(self.ctrl)
        elif self.delay_prob > 0.0:
            applied = torch.where(self.delay_mask, self.prev_ctrl, self.ctrl)
            self.prev_ctrl.copy_(self.ctrl)
            self.ctrl.copy_(applied)

    def _reset_delay(self, mask=None):
        if self.hardware_dr is not None and self.hardware_dr.has_substep_delay:
            self.hardware_dr.reset_delay(self.q[:, 7:], mask)
            return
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
        with self._lock():
            self._ensure_open()
            self.clip.copy_(
                torch.arange(self.n, device=self.device, dtype=torch.int32) % len(self.ends)
            )
            self.frame.copy_(torch.cat((self.ends.new_zeros(1), self.ends[:-1]))[self.clip.long()])
            self.stats.zero_()
            self.flags.zero_()
            self.health.zero_()
            if self.terrain is not None:
                self.terrain.apply_for_clips(self.clip, None)
            self.transition(1)
            self.ctrl.copy_(self.q[:, 7:])
            self._reset_delay(None)
            mw.kinematics(self.m, self.d)
            if self.terrain is not None:
                self.terrain.update_height_scan(
                    self.q, self.obs, self.obs_rng, seed=self.seed, training=int(self.train), initial=1,
                    write_to_actor_obs=not self.actor_blind_terrain,
                )

    def transition(self, initial, skip_obs=0):
        with self._lock():
            self._ensure_open()
            fl, fr, wl, wr = *self._foot_idxs, *self._wrist_idxs
            wp.launch(
                mdp.transition, self.n,
                inputs=self.args + [
                    self.spec.dof, float(self.spec.root_z_error), fl, fr, wl, wr,
                    int(self.train), initial, self.seed, int(skip_obs),
                    float(self._gain_g0), float(self._gain_outer),
                ],
            )
            if skip_obs == 0 and self.hardware_dr is not None:
                self.hardware_dr.on_after_obs(initial, getattr(self, "done", None) if initial == 2 else None)

    def _decode(self):
        with self._lock():
            self._ensure_open()
            yi, ylo, yhi = self._yaw_args
            wp.launch(
                mdp.decode, (self.n, self.spec.dof),
                inputs=self.decoder + [
                    self.spec.dof, int(yi), float(ylo), float(yhi),
                    float(self._gain_g0), float(self._gain_outer),
                ],
            )

    def _substep(self):
        if self.hardware_dr is not None and self.hardware_dr.has_substep_delay:
            self.hardware_dr.before_substep(self.ctrl)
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
        with self._lock():
            self._ensure_open()
            for _ in range(4):
                self._substep()

    def step(self):
        with self._lock():
            self._ensure_open()
            self._decode()
            self._apply_delay()
            self.physics()
            mw.kinematics(self.m, self.d)
            self.transition(0)
            if self.terrain is not None:
                if int(self.train) == 1:
                    self.terrain.apply_for_clips(self.clip, None)
                self.terrain.update_height_scan(
                    self.q, self.obs, self.obs_rng, seed=self.seed, training=int(self.train), initial=0,
                    write_to_actor_obs=not self.actor_blind_terrain,
                )

    def capture(self, physics_only=False, capture_scope=None):
        with self._lock():
            self._ensure_open()
            return self._capture(self.physics if physics_only else self.step, capture_scope=capture_scope)

    def _capture(self, fn, *, capture_scope=None):
        with self._lock():
            self._ensure_open()
            cur = torch.cuda.current_stream(self.device)
            created_stream = cur == torch.cuda.default_stream(self.device)
            cap_stream = torch.cuda.Stream(device=self.device) if created_stream else cur
            if created_stream:
                cap_stream.wait_stream(cur)
            wp_stream = wp.stream_from_torch(cap_stream)
            with torch.cuda.stream(cap_stream), wp.ScopedStream(wp_stream):
                for _ in range(3):
                    fn()
                self.check()
                graph = torch.cuda.CUDAGraph()
                ext_cap = None
                if capture_scope is not None:
                    with torch.cuda.graph(graph, stream=cap_stream, capture_error_mode="thread_local"):
                        with capture_scope(cap_stream, capture_error_mode="thread_local") as ext_cap:
                            fn()
                else:
                    with torch.cuda.graph(graph, stream=cap_stream, capture_error_mode="thread_local"):
                        with wp.ScopedCapture(stream=wp_stream, external=True, force_module_load=False):
                            fn()
            if created_stream:
                cur.wait_stream(cap_stream)
                torch.cuda.synchronize(self.device)
            if ext_cap is not None:
                # Keep Warp's external capture handle (and its deferred frees) alive alongside the graph.
                self._ext_captures = getattr(self, "_ext_captures", [])
                self._ext_captures.append(ext_cap)
            self.reset()
            return _GuardedCUDAGraph(self, graph)

    def check(self):
        # Distinguish soft MJWarp LS_ITERATIONS (1024) from hard overflow during training.
        h = self.health.tolist()
        hard = (h[0] & ~int(mw.OverflowType.LS_ITERATIONS)) if self.train else h[0]
        if hard or h[1] or h[2]:
            raise OverflowError(h)
        for t in (self.obs, self.score, self.q, self.v, self.units):
            if not torch.isfinite(t).all().item():
                raise FloatingPointError("nonfinite transition")


class ContactHistory:
    """Four substep peak net forces. Ground-only support and all-contact ankles."""

    def __init__(self, engine, m, names, terrain_geom_range=(-1, -1), spec=None):
        spec = engine.spec if spec is None else spec
        cf = spec.resolved_contact_foot_bodies
        if len(cf) != 2 or cf[0] not in names or cf[1] not in names:
            raise ValueError("support order")
        self.num_support = len(names)
        self.foot_l, self.foot_r = names.index(cf[0]), names.index(cf[1])
        self.ids = torch.tensor([m.body(k).id for k in names], device=engine.device)
        order = self.ids.tolist()
        lookup = [order.index(int(b)) if b in order else -1 for b in m.geom_bodyid]
        self.map = wp.array(lookup, dtype=wp.int32)
        self.floor = m.geom("floor").id
        self.terrain_start = int(terrain_geom_range[0])
        self.terrain_end = int(terrain_geom_range[1])
        total = engine.d.naconmax
        self.ids_force = wp.array(np.arange(total, dtype=np.int32), dtype=wp.int32)
        self.f = wp.zeros(total, dtype=wp.spatial_vector)
        self.peak = engine.q.new_zeros(engine.n, self.num_support + 2)
        self.net = engine.q.new_zeros(engine.n, self.num_support + 2, 3)
        self.args = [
            engine.d.nacon, engine.d.contact.worldid, engine.d.contact.geom,
            self.map, self.floor, self.terrain_start, self.terrain_end,
            self.f, wp.from_torch(self.net),
            self.num_support, self.foot_l, self.foot_r,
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
    """Static two-variant training step graphs with strong Engine lifetime ownership."""

    def __init__(self, engine, *, capture_scope=None):
        with engine._lock():
            engine._ensure_open()
            self._engine = engine
            self.sampler = engine.sampler
            cur = torch.cuda.current_stream(engine.device)
            if cur == torch.cuda.default_stream(engine.device):
                cap_stream = torch.cuda.Stream(device=engine.device)
                cap_stream.wait_stream(cur)
                with torch.cuda.stream(cap_stream), wp.ScopedStream(wp.stream_from_torch(cap_stream)):
                    self.normal = engine._capture(lambda: engine._training_step(False), capture_scope=capture_scope)
                    self.refresh = engine._capture(lambda: engine._training_step(True), capture_scope=capture_scope)
                cur.wait_stream(cap_stream)
                torch.cuda.synchronize(engine.device)
            else:
                self.normal = engine._capture(lambda: engine._training_step(False), capture_scope=capture_scope)
                self.refresh = engine._capture(lambda: engine._training_step(True), capture_scope=capture_scope)

    def replay(self):
        with self._engine._lock():
            self._engine._ensure_open()
            graph = self.refresh if self.sampler.advance() else self.normal
            graph.replay()


class TrainingEngine(Engine):
    """Terminal observations are taken before the masked reset for timeout bootstrap."""

    def __init__(
        self, m, drive, ref, ends, cfg, fast_env=False, terrain_pack=None, sampler=None, spec=None,
        device_model=None, device_data=None, device=None,
        hardware_dr=None, action_gain_max=None, action_gain_g0=None,
    ):
        from .motion import PrototypeCriticalSampling, Sampling

        spec = from_cfg(cfg if spec is None else spec)
        n, env_cfg = cfg["algo"]["num_envs"], cfg["env"]
        motion_params, action_cfg = env_cfg["commands"]["motion"]["params"], env_cfg["actions"]["joint_pos"]
        self.fast_env = bool(fast_env)
        nconmax = int(env_cfg.get("mjwarp_nconmax", 96 if terrain_pack is not None else 64))
        height_noise_max = float(env_cfg.get("height_noise_max", 0.01 if terrain_pack is not None else 0.0))
        actor_blind_terrain = bool(env_cfg.get("actor_blind_terrain", False))
        eff_hdr = hardware_dr if hardware_dr is not None else env_cfg.get("hardware_dr")
        eff_gmax = float(action_cfg.get("normalized_action_gain_max", 4.5)) if action_gain_max is None else float(action_gain_max)
        eff_g0 = float(action_cfg.get("normalized_action_gain", 2.25)) if action_gain_g0 is None else float(action_gain_g0)
        super().__init__(
            m, drive, ref, ends, n, True, cfg["algo"]["seed"], env_cfg["mjwarp_njmax"],
            future_offsets=motion_params.get("future_frame_offsets"),
            gpu_ref_cache_frames=(cfg.get("flashmimic") or {}).get("gpu_ref_cache_frames", 0),
            friction_stratified=env_cfg.get("friction_stratified"),
            delay_prob=float(env_cfg.get("control_delay_prob", 0.0)),
            delay_prob_start=env_cfg.get("control_delay_prob_start"),
            wrist_load_dr=env_cfg.get("wrist_load_dr"),
            nconmax=nconmax,
            terrain_pack=terrain_pack,
            height_noise_max=height_noise_max,
            actor_blind_terrain=actor_blind_terrain,
            spec=spec,
            vff=action_cfg.get("reference_velocity_feedforward"),
            device_model=device_model,
            device_data=device_data,
            device=device,
            hardware_dr=eff_hdr,
            action_gain_max=eff_gmax,
            action_gain_g0=eff_g0,
        )
        try:
            self.train = 2
            self.use_terrain_ground_z = bool(env_cfg.get("use_terrain_ground_z", terrain_pack is not None))
            if self.use_terrain_ground_z and self.terrain is None:
                raise ValueError("use_terrain_ground_z requires terrain_pack")
            self.terrain_termination = bool(env_cfg.get("terrain_termination", False))
            if self.terrain_termination and self.terrain is None:
                raise ValueError("terrain_termination requires terrain_pack")
            self.terrain_slip_force_n = float(env_cfg.get("terrain_slip_force_n", 20.0))
            self.terrain_slip_vel_mps = float(env_cfg.get("terrain_slip_vel_mps", 0.4))
            self.terrain_slip_streak_steps = int(env_cfg.get("terrain_slip_streak_steps", 3))
            self.terrain_dz_limit = float(env_cfg.get("terrain_dz_limit", 0.35))
            self.terrain_min_pelvis_height = float(env_cfg.get("terrain_min_pelvis_height", 0.30))
            self._ground_z_5pt = (
                self.terrain.ground_z_5pt if self.terrain is not None else self.q.new_zeros(n, 5)
            )
            raw_fine = env_cfg.get("fine_local_reward", False)
            self.fine_reward_mode = str(raw_fine) if raw_fine else "off"
            if self.fine_reward_mode not in FINE_REWARD_MODES:
                raise ValueError(f"invalid fine_local_reward mode: {raw_fine!r}")
            self.fine_mode_id = FINE_REWARD_MODES[self.fine_reward_mode]
            self.fine_local_reward = self.fine_mode_id > 0
            self.reg_scale = float(env_cfg.get("reward_reg_scale", 1.0))
            if not (0.5 <= self.reg_scale <= 3.0):
                raise ValueError(f"invalid reward_reg_scale: {self.reg_scale!r}")
            from .acceleration_gate import init_engine_acceleration_gate
            from .dynamic_physics import init_engine_dynamic_physics

            self.acc_gate_cfg, self._acc_gate_layout, self.acc_gate = init_engine_acceleration_gate(
                env_cfg, m, self.spec, n, self.device
            )
            self.acc_gate_enabled = self.acc_gate_cfg is not None
            if sampler is not None:
                self.sampler = sampler
            else:
                from .motion import load_clip_blacklist

                fm_meta = cfg.get("flashmimic") or {}
                excl = set(int(c) for c in (motion_params.get("exclude_clip_ids") or fm_meta.get("exclude_clip_ids") or ()))
                bl_path = motion_params.get("clip_blacklist_path") or fm_meta.get("clip_blacklist_path")
                if bl_path:
                    excl |= load_clip_blacklist(
                        bl_path,
                        expected_sha256=motion_params.get("clip_blacklist_sha256") or fm_meta.get("clip_blacklist_sha256"),
                    )
                excl_arg = excl if excl else None
                sampler_kw = {}
                for fm_k, kw_k in (
                    ("sampler_fail_prior", "fail_prior"),
                    ("sampler_visit_prior", "visit_prior"),
                    ("sampler_fail_mix", "fail_mix"),
                    ("sampler_base_rewind", "base_rewind"),
                    ("sampler_fail_decay", "fail_decay"),
                ):
                    if fm_meta.get(fm_k) is not None:
                        sampler_kw[kw_k] = fm_meta[fm_k]
                curriculum_args = _resolve_curriculum_sampler_args(motion_params, fm_meta)
                if curriculum_args is not None:
                    core_index, core_sha256, schedule_mode = curriculum_args
                    self.sampler = PrototypeCriticalSampling(
                        ref, ends, core_index,
                        n,
                        core_sha256=core_sha256,
                        schedule_mode=schedule_mode,
                        rewind=fm_meta.get("crit_rewind_range"),
                        excluded_clips=excl_arg,
                        device=self.device,
                        **sampler_kw,
                    )
                else:
                    self.sampler = Sampling(
                        ref, ends, excluded_clips=excl_arg, device=self.device, **sampler_kw
                    )
            init_engine_dynamic_physics(self, env_cfg, m)
            sup_names = env_cfg["observations"]["critic"]["terms"]["body_support"]["params"]["body_names"]
            terr_range = (self.terrain.geom_start, self.terrain.geom_end) if self.terrain is not None else (-1, -1)
            if self.fast_env:
                from . import fast_env as fe

                self.contacts = fe.FusedContactHistory(self, m, sup_names, terrain_geom_range=terr_range, spec=spec)
            else:
                self.contacts = ContactHistory(self, m, sup_names, terrain_geom_range=terr_range, spec=spec)
            dof = spec.dof
            if dof > 32 or self.contacts.num_support > 32:
                raise ValueError("fast_env 32-lane kernel requires dof <= 32 and num_support <= 32")
            roles = spec.body_role_indices
            head_idx, kl, kr, fl, fr, el, er, wl, wr = roles
            self.joints, self.bodies = self.control[5].long(), self.ids.long()
            self.channels, self.acc_weight = self.q.new_zeros(n, 4), self.q.new_zeros(1)
            self.done = torch.zeros(n, dtype=torch.bool, device=self.device)
            self.timeout, self.delta, self.error = self.done.clone(), self.q.new_zeros(n, 25, 2), self.q.new_zeros(n, 2)
            self.hist = self.q.new_zeros(n, 10, 9 + 3 * dof)
            self.support = self.q.new_zeros(n, 4, 3 * self.contacts.num_support)
            head_off = spec.head_spec[1]
            self.offset = self.q.new_zeros(1, 14, 3)
            self.offset[:, head_idx] = self.q.new_tensor(head_off)
            self._head_off_vec = wp.vec3(float(head_off[0]), float(head_off[1]), float(head_off[2]))
            self.upright_anchor_z = float(spec.upright_anchor_z)
            self.narrow = self.q.new_tensor([0.1, 0.075, 0.075, 0.1, 0.1, 0.075, 0.075]).square()
            self.ankle = torch.tensor(spec.ankle_joint_indices, device=self.device)
            self.ankle_i32 = self.ankle.to(torch.int32)
            self.body_roles = torch.tensor(roles, dtype=torch.int32, device=self.device)
            self.points = torch.tensor([head_idx, wl, wr, kl, kr, fl, fr], device=self.device)
            self.distal = torch.tensor([fl, fr, wl, wr], device=self.device)
            self.proximal = torch.tensor([kl, kr, el, er], device=self.device)
            self.feet = self.distal[:2]
            self.cv, self.com = wp.to_torch(self.d.cvel), wp.to_torch(self.d.subtree_com)
            self.ankle_before = self.q.new_zeros(n, 4)
            self.old_frame = torch.zeros(n, dtype=torch.int32, device=self.device)
            self.prev_obs, self.terminal_obs = torch.zeros_like(self.obs), torch.empty_like(self.obs)
            if self.terrain is not None:
                from .terrain import terrain_critic_obs_dim

                base_critic_dim = terrain_critic_obs_dim(
                    spec, self.contacts.num_support, num_slots=self.terrain.num_slots
                )
            else:
                base_critic_dim = spec.critic_dim(self.contacts.num_support)
            fm_meta_c = cfg.get("flashmimic") or {}
            raw_tl = env_cfg.get("critic_time_left_scale", fm_meta_c.get("critic_time_left_scale"))
            if raw_tl is not None:
                if isinstance(raw_tl, bool) or not isinstance(raw_tl, (int, float)) or float(raw_tl) <= 0.0:
                    raise ValueError(f"critic_time_left_scale must be > 0 or None, got {raw_tl!r}")
                self.critic_time_left_scale: float | None = float(raw_tl)
            else:
                self.critic_time_left_scale = None
            self._critic_base_dim = int(base_critic_dim)
            self.critic_dim = self._critic_base_dim + (1 if self.critic_time_left_scale is not None else 0)
            self.critic = self.q.new_zeros(n, self.critic_dim)
            self.prev_critic, self.terminal_critic = torch.zeros_like(self.critic), torch.empty_like(self.critic)
            if self.fast_env:
                self._init_fast_args()
            if self.hardware_dr is not None:
                self.hardware_dr.bind_training(self)
            self.reset()
        except Exception:
            self.close()
            raise

    def _init_ref_window(self):
        from . import fast_env

        width = self.gpu_ref_cache_frames
        self.ref_win = self.q.new_empty((self.n, width, self.ref.shape[1]), dtype=torch.float32)
        self.ref_win_base = self.frame.new_full((self.n,), -1)
        self.ref_win_clip = self.clip.new_full((self.n,), -1)
        self.clip_starts = torch.cat((self.ends.new_zeros(1), self.ends[:-1]))
        window = fast_env.RefWindow()
        window.frames = wp.from_torch(self.ref_win)
        window.base = wp.from_torch(self.ref_win_base)

        # The inline gate evaluates differences (k, k+1) over a configurable
        # interval. A precomputed extended gate only indexes its GPU vector.
        history, future = 2, self._max_future
        gate = self.acc_gate_cfg
        if gate is not None and self._precomputed_w_gate is None:
            history = max(history, gate.window_back)
            future = max(future, gate.window_fwd + 1)
        # A custom gate can exceed a legal small observation window. Keep
        # rewards on the original table in that case, without truncating it.
        self._cache_rewards = history + future + 2 <= width
        if not self._cache_rewards:
            history, future = 2, self._max_future

        # transition(0) advances frame by at most one before building obs.
        # Cover old_frame for rewards AND the advanced frame for obs/critic.
        # Both reset modes instead use the newly sampled frame for both ends.
        self._ref_refresh_args = [
            [self._wp_ref, wp.from_torch(self.ends), wp.from_torch(self.clip_starts),
             wp.from_torch(self.clip), wp.from_torch(start), wp.from_torch(self.frame),
             history, future, window, wp.from_torch(self.ref_win_clip)]
            for start in (self.old_frame, self.frame)
        ]
        return window

    def _init_fast_args(self):
        from . import fast_env

        self._cache_rewards = False
        self._ref_refresh_args = None
        table = self._wp_ref
        if self.gpu_ref_cache_frames:
            table = self._init_ref_window()
            self._fe_obs_kernel = fast_env.build_obs_2d_cached
            self._fe_critic_kernel = fast_env.fused_critic_2d_cached
        else:
            self._fe_obs_kernel = fast_env.build_obs_2d
            self._fe_critic_kernel = fast_env.fused_critic_2d
        order = self.control[5]
        self._fe_obs_args = [table, *map(wp.from_torch, [
            self.ends, self.clip, self.frame, order, self.q, self.v,
            self.default, self.act, self.obs, self.flags, self.future_offsets, self.obs_rng,
        ])]
        self._fe_rew_args = [table if self._cache_rewards else self._wp_ref, *map(wp.from_torch, [
            self.old_frame, self.ids, self.pos, self.rot, self.cv, self.com,
            self.q, self.v, self.ankle_before, self.contacts.peak, self.stats,
            self.score, self.limits, self.delta, self.error, self.acc_weight, self.channels,
            self._ground_z_5pt, self.ankle_i32, self.body_roles,
        ])]
        from .acceleration_gate import build_gated_reward_args
        from .dynamic_physics import build_dynamic_reward_args

        self._fe_gated_rew_args = build_gated_reward_args(
            self._fe_rew_args, self, self.acc_gate_cfg, self._acc_gate_layout
        )
        self._fe_dynamic_rew_args = build_dynamic_reward_args(self)
        self._fe_critic_args = [table, *map(wp.from_torch, [
            self.frame, self.ids, self.contacts.ids_i32, order,
            self.q, self.v, self.pos, self.rot, self.default, self.act, self.contacts.peak,
            self.error, self.obs, self.critic, self.terminal_obs, self.terminal_critic,
            self.done.view(torch.uint8),
        ])]
        self._fe_critic_time_left_args = (
            [
                *map(
                    wp.from_torch,
                    [
                        self.ends,
                        self.clip,
                        self.frame,
                        self.critic,
                        self.terminal_critic,
                        self.done.view(torch.uint8),
                    ],
                ),
                self._critic_base_dim,
                1.0 / self.critic_time_left_scale,
            ]
            if getattr(self, "critic_time_left_scale", None) is not None
            else None
        )

    def _fast_transition(self, initial):
        from . import fast_env

        self.transition(initial, skip_obs=1)
        if self._ref_refresh_args is not None:
            wp.launch(
                fast_env.refresh_gpu_ref_window, (self.n, 32),
                inputs=self._ref_refresh_args[initial != 0],
            )
        wp.launch(
            self._fe_obs_kernel, (self.n, 32),
            inputs=self._fe_obs_args + [self.spec.dof, int(self.train), initial, self.seed],
        )
        if self.hardware_dr is not None:
            self.hardware_dr.on_after_obs(initial, self.done if initial == 2 else None)

    def _fast_rewards(self):
        from . import fast_env

        if self._fe_dynamic_rew_args is not None:
            from .dynamic_physics import launch_dynamic_rewards

            launch_dynamic_rewards(self)
        elif self._fe_gated_rew_args is not None:
            kernel = (
                fast_env.fused_rewards_gated_cached if self._cache_rewards
                else fast_env.fused_rewards_gated_kernel
            )
            wp.launch(kernel, self.n, inputs=self._fe_gated_rew_args)
        else:
            kernel = fast_env.fused_rewards_cached if self._cache_rewards else fast_env.fused_rewards_kernel
            wp.launch(
                kernel, self.n,
                inputs=self._fe_rew_args + [
                    self.spec.dof, self.contacts.num_support, self.upright_anchor_z,
                    self._head_off_vec, self.fine_mode_id, self.reg_scale, int(self.use_terrain_ground_z),
                ],
            )

    def _fast_critic(self, mode):
        from . import fast_env

        wp.launch(
            self._fe_critic_kernel, (self.n, 32),
            inputs=self._fe_critic_args + [self.spec.dof, self.contacts.num_support, mode],
        )
        if getattr(self, "_fe_critic_time_left_args", None) is not None:
            wp.launch(
                fast_env.write_critic_time_left,
                self.n,
                inputs=self._fe_critic_time_left_args + [mode],
            )

    def reset(self):
        with self._lock():
            self._ensure_open()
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
            if self.hardware_dr is not None:
                self.hardware_dr.maybe_sample_settle(self.clip, self.frame, None)
            if self.physics_dr_ctrl is not None:
                self.physics_dr_ctrl.apply(self)
            if self.terrain is not None:
                self.terrain.reset_slip_streak(None)
                self.terrain.apply_for_clips(self.clip, None)
            if self.fast_env:
                self._fast_transition(1)
                self.ctrl.copy_(self.q[:, 7:])
                self._reset_delay(None)
                mw.kinematics(self.m, self.d)
                if self.terrain is not None:
                    self.terrain.update_height_scan(
                        self.q, self.obs, self.obs_rng, seed=self.seed, training=int(self.train), initial=1,
                        write_to_actor_obs=not self.actor_blind_terrain,
                    )
                self._fast_critic(0)
                if self.terrain is not None:
                    self.terrain.write_critic_terrain(
                        self.q, self.obs, self.critic, self.terminal_obs, self.terminal_critic, self.done, 0,
                        copy_actor_height=not self.actor_blind_terrain,
                    )
                return
            self.transition(1)
            self.ctrl.copy_(self.q[:, 7:])
            self._reset_delay(None)
            mw.kinematics(self.m, self.d)
            if self.terrain is not None:
                self.terrain.update_height_scan(
                    self.q, self.obs, self.obs_rng, seed=self.seed, training=int(self.train), initial=1,
                    write_to_actor_obs=not self.actor_blind_terrain,
                )
            first = self.critic_state(torch.ones_like(self.done))
            self.critic.copy_(first)

    def physics(self):
        with self._lock():
            self._ensure_open()
            for _ in range(3):
                self._substep()
            self.ankle_before.copy_(self.v[:, 6:].index_select(1, self.ankle))
            self._substep()

    def critic_state(self, reset):
        with self._lock():
            return self._critic_state_unlocked(reset)

    def _critic_state_unlocked(self, reset):
        self._ensure_open()
        root = rotation(self.q[:, 3:7])
        ref = self._gather_ref(self.frame)

        def local(v):
            return (v - self.q[:, None, :3]) @ root

        def ori(q):
            return (root[:, None].transpose(-1, -2) @ rotation(q))[..., :2].flatten(1)

        dof, ns = self.spec.dof, self.contacts.num_support
        history = torch.cat((
            (self.v[:, :3, None] * root).sum(1), self.v[:, 3:6],
            (self.q[:, 7:] - self.default).index_select(1, self.joints),
            self.v[:, 6:].index_select(1, self.joints), self.act, -root[:, 2],
        ), dim=1)
        force = self.contacts.peak[:, :ns].masked_fill(reset[:, None], 0.0)
        support = torch.cat((
            (force > 1.0).float(), self.pos.index_select(1, self.contacts.ids)[:, :, 2],
            torch.log1p(0.01 * force),
        ), dim=1)

        def roll(buf, x):
            nxt = torch.cat((buf[:, 1:], x[:, None]), dim=1)
            return torch.where(reset[:, None, None], x[:, None], nxt)

        self.hist.copy_(roll(self.hist, history))
        self.support.copy_(roll(self.support, support))
        terms = [x.flatten(1) for x in self.hist.split([3, 3, dof, dof, dof, 3], dim=-1)]
        parts = [
            self.obs[:, 120 + 31 * dof : self.spec.actor_dim], local(ref[:, None, :3]).flatten(1), ori(ref[:, None, 3:7]),
            local(self.pos.index_select(1, self.bodies)).flatten(1),
            ori(self.rot.index_select(1, self.bodies)), *terms,
            (self.error / 0.1).clamp(-5, 5), self.support.flatten(1),
        ]
        if self.terrain is not None:
            from .terrain import compute_critic_terrain_boxes_torch

            parts.append(self.terrain.height_scan)
            parts.append(
                compute_critic_terrain_boxes_torch(
                    self.q[:, :3],
                    self.q[:, 3:7],
                    self.terrain.env_box_pos,
                    self.terrain.env_box_quat,
                    self.terrain.env_box_half,
                    self.terrain.env_box_active,
                )
            )
        if self.critic_time_left_scale is not None:
            last = self.ends.index_select(0, self.clip.long()) - 1
            rem_s = 0.02 * (last - self.frame).clamp_min(0).float()
            parts.append(torch.exp(-rem_s / self.critic_time_left_scale).unsqueeze(-1))
        return torch.cat(parts, dim=1)

    def rewards(self, frame):
        with self._lock():
            return self._rewards_unlocked(frame)

    def _rewards_unlocked(self, frame):
        self._ensure_open()
        dof, ns = self.spec.dof, self.contacts.num_support
        ref = self._gather_ref(frame)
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
            dq_err2 = (self.q[:, 7:] - ref[:, 182 : 182 + dof]).square()
            dq_c = torch.sqrt(dq_err2 + 2.5e-5) - 5.0e-3
            joint_pos_f = (
                0.35 * torch.exp(-dq_err2 / 0.0225) + 0.65 * torch.exp(-dq_c / 0.035)
            ).mean(1)
            joint_vel_f = torch.exp(-(self.v[:, 6:] - ref[:, 182 + dof : 182 + 2 * dof]).square() / 2.25).mean(1)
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
        rob_z = p.index_select(1, self.feet)[:, :, 2]
        anchor_z = ref[:, 2]
        if self.use_terrain_ground_z and self.terrain is not None:
            self.terrain.update_ground_z_5pt(self._wp_ref, frame, self.ids, self.pos)
            gz = self._ground_z_5pt
            anchor_z = anchor_z - gz[:, 0]
            z = z - gz[:, 1:3]
            rob_z = rob_z - gz[:, 3:5]
        clear = huber(z - rob_z - 0.02)
        lateral = huber((a - b).index_select(1, self.feet).norm(dim=-1) - 0.03)
        touch = (z > 0.15) * torch.log1p(self.contacts.peak[:, ns:] / 25.0)
        swing = ((z - 0.12) / 0.08).clamp(0, 1)
        weight = torch.sigmoid((anchor_z - self.upright_anchor_z) / 0.04)
        loss = weight * (swing * (0.5 * (clear + lateral) + touch)).sum(1)
        after = self.v[:, 6:].index_select(1, self.ankle)
        acc = ((after - self.ankle_before) / 0.005).reshape(self.n, 2, 2)
        accel = (acc.square().sum(2) * kernel(feet[:, :, 7:10], 0.8)).sum(1)
        foot_terms = dict(
            upright_swing_foot_clearance_penalty=-2.5 * loss, feet_acc=-2.5e-6 * accel
        )
        lo, hi = self.limits.unbind(1)
        margin = 0.05 * (hi - lo)
        ref_q = ref[:, 182 : 182 + dof]
        low = torch.minimum(lo + margin, torch.maximum(lo + 0.02, ref_q - 0.03))
        high = torch.maximum(hi - margin, torch.minimum(hi - 0.02, ref_q + 0.03))
        limit = ((low - self.q[:, 7:]).relu() + (self.q[:, 7:] - high).relu()).sum(1)
        acc_term = self.reg_scale * self.acc_weight * self.score[:, 3]
        if self.acc_gate_cfg is not None:
            from .acceleration_gate import compute_ref_acc_gate_torch

            w_gate = compute_ref_acc_gate_torch(
                self.ref, self.ends, self.clip, frame, dof, self.acc_gate_cfg,
                gather_fn=self._gather_ref, spec=self.spec,
            )
            self.acc_gate.copy_(w_gate)
            acc_term = self.reg_scale * self.acc_weight * w_gate * self.score[:, 3]
        regularizers = dict(
            action_rate_l2=self.reg_scale * self.score[:, 2],
            residual_action_acc_l2=acc_term,
            joint_limit=-10.0 * limit,
        )
        if getattr(self, "_dynamic_rew_enabled", False):
            from .dynamic_physics import apply_dynamic_rewards_torch

            apply_dynamic_rewards_torch(self, frame, foot_terms, regularizers)
        groups = (root_terms, body_terms, foot_terms, regularizers)
        for channel, group in enumerate(groups):
            first, *rest = group.values()
            self.channels[:, channel] = sum(rest, first)
        self.channels.mul_(0.02)
        return groups

    def capture(self, physics_only=False, capture_scope=None):
        with self._lock():
            self._ensure_open()
            if physics_only:
                return super().capture(True, capture_scope=capture_scope)
            return TrainingGraphs(self, capture_scope=capture_scope)

    def step(self):
        with self._lock():
            self._ensure_open()
            self._training_step(self.sampler.advance())

    def _training_step(self, refresh):
        with self._lock():
            self._training_step_unlocked(refresh)

    def _training_step_unlocked(self, refresh):
        self._ensure_open()
        if self.fast_env:
            from . import fast_env

            self.prev_obs.copy_(self.obs)
            self.prev_critic.copy_(self.critic)
            self.contacts.peak.zero_()
            self.old_frame.copy_(self.frame)
            self.command_root.copy_(self.q[:, :7])
            self._decode()
            self._apply_delay()
            self.physics()
            mw.kinematics(self.m, self.d)
            if self.terrain_termination and self.terrain is not None:
                self.transition(0, skip_obs=1)
                mw.com_pos(self.m, self.d)
                mw.com_vel(self.m, self.d)
                self.terrain.apply_terrain_termination(
                    self._wp_ref, self.ends, self.clip, self.old_frame, self.frame, self.ids,
                    self.q, self.pos, self.cv, self.com, self.contacts.peak, self.flags,
                    slip_force_n=self.terrain_slip_force_n,
                    slip_vel_mps=self.terrain_slip_vel_mps,
                    slip_streak_steps=self.terrain_slip_streak_steps,
                    terrain_dz_limit=self.terrain_dz_limit,
                    min_pelvis_height=self.terrain_min_pelvis_height,
                )
                wp.launch(
                    fast_env.build_obs_2d,
                    (self.n, 32),
                    inputs=self._fe_obs_args + [self.spec.dof, int(self.train), 0, self.seed],
                )
                if self.hardware_dr is not None:
                    self.hardware_dr.on_after_obs(0, None)
                self.terrain.update_height_scan(
                    self.q, self.obs, self.obs_rng, seed=self.seed, training=int(self.train), initial=0,
                    write_to_actor_obs=not self.actor_blind_terrain,
                )
            else:
                self._fast_transition(0)
                if self.terrain is not None:
                    self.terrain.update_height_scan(
                        self.q, self.obs, self.obs_rng, seed=self.seed, training=int(self.train), initial=0,
                        write_to_actor_obs=not self.actor_blind_terrain,
                    )
                mw.com_pos(self.m, self.d)
                mw.com_vel(self.m, self.d)
            if self.use_terrain_ground_z and self.terrain is not None:
                self.terrain.update_ground_z_5pt(self._wp_ref, self.old_frame, self.ids, self.pos)
            self._fast_rewards()
            if self.hardware_dr is not None:
                self.hardware_dr.apply_post_reward(self.old_frame)
            failed = self.flags[:, 0].bool()
            self.timeout.copy_(self.flags[:, 2].bool() & ~failed)
            self.done.copy_(failed | self.timeout)
            if self.hardware_dr is not None and self.hardware_dr.settle_clip_start is not None:
                self.sampler.observe(
                    self.old_frame, failed, mask=self.clip < self.hardware_dr.settle_clip_start
                )
            else:
                self.sampler.observe(self.old_frame, failed)
            if refresh:
                self.sampler.refresh()
            self._fast_critic(1)
            if self.terrain is not None:
                self.terrain.write_critic_terrain(
                    self.q, self.obs, self.critic, self.terminal_obs, self.terminal_critic, self.done, 1,
                    copy_actor_height=not self.actor_blind_terrain,
                )
            c, f = self.sampler.sample(self.n)
            self.clip.copy_(torch.where(self.done, c, self.clip))
            self.frame.copy_(torch.where(self.done, f, self.frame))
            if self.hardware_dr is not None:
                self.hardware_dr.maybe_sample_settle(self.clip, self.frame, self.done)
            if self.physics_dr_ctrl is not None:
                self.physics_dr_ctrl.apply(self)
            if self.terrain is not None:
                self.terrain.reset_slip_streak(self.done)
                self.terrain.apply_for_clips(self.clip, self.done)
            self._fast_transition(2)
            self._reset_delay(self.done)
            mw.kinematics(self.m, self.d)
            if self.terrain is not None:
                self.terrain.update_height_scan(
                    self.q, self.obs, self.obs_rng,
                    seed=self.seed, training=int(self.train), initial=2, done=self.done,
                    write_to_actor_obs=not self.actor_blind_terrain,
                )
            self._fast_critic(2)
            if self.terrain is not None:
                self.terrain.write_critic_terrain(
                    self.q, self.obs, self.critic, self.terminal_obs, self.terminal_critic, self.done, 2,
                    copy_actor_height=not self.actor_blind_terrain,
                )
            return
        self.contacts.peak.zero_()
        old_frame = self.frame.clone()
        self.command_root.copy_(self.q[:, :7])
        if self.terrain_termination and self.terrain is not None:
            from . import fast_env

            self._decode()
            self._apply_delay()
            self.physics()
            mw.kinematics(self.m, self.d)
            self.transition(0, skip_obs=1)
            mw.com_pos(self.m, self.d)
            mw.com_vel(self.m, self.d)
            self.terrain.apply_terrain_termination(
                self._wp_ref, self.ends, self.clip, old_frame, self.frame, self.ids,
                self.q, self.pos, self.cv, self.com, self.contacts.peak, self.flags,
                slip_force_n=self.terrain_slip_force_n,
                slip_vel_mps=self.terrain_slip_vel_mps,
                slip_streak_steps=self.terrain_slip_streak_steps,
                terrain_dz_limit=self.terrain_dz_limit,
                min_pelvis_height=self.terrain_min_pelvis_height,
            )
            order = self.control[5]
            wp.launch(
                fast_env.build_obs_2d,
                (self.n, 32),
                inputs=[self._wp_ref, *map(wp.from_torch, [
                    self.ends, self.clip, self.frame, order, self.q, self.v,
                    self.default, self.act, self.obs, self.flags, self.future_offsets, self.obs_rng,
                ])] + [self.spec.dof, int(self.train), 0, self.seed],
            )
            if self.hardware_dr is not None:
                self.hardware_dr.on_after_obs(0, None)
            self.terrain.update_height_scan(
                self.q, self.obs, self.obs_rng, seed=self.seed, training=int(self.train), initial=0,
                write_to_actor_obs=not self.actor_blind_terrain,
            )
        else:
            super().step()
            mw.com_pos(self.m, self.d)
            mw.com_vel(self.m, self.d)
        self.rewards(old_frame)
        if self.hardware_dr is not None:
            self.hardware_dr.apply_post_reward(old_frame)
        failed = self.flags[:, 0].bool()
        self.timeout.copy_(self.flags[:, 2].bool() & ~failed)
        self.done.copy_(failed | self.timeout)
        if self.hardware_dr is not None and self.hardware_dr.settle_clip_start is not None:
            self.sampler.observe(
                old_frame, failed, mask=self.clip < self.hardware_dr.settle_clip_start
            )
        else:
            self.sampler.observe(old_frame, failed)
        if refresh:
            self.sampler.refresh()
        self.terminal_obs.copy_(self.obs)
        self.terminal_critic.copy_(self.critic_state(torch.zeros_like(self.done)))
        c, f = self.sampler.sample(self.n)
        self.clip.copy_(torch.where(self.done, c, self.clip))
        self.frame.copy_(torch.where(self.done, f, self.frame))
        if self.hardware_dr is not None:
            self.hardware_dr.maybe_sample_settle(self.clip, self.frame, self.done)
        if self.physics_dr_ctrl is not None:
            self.physics_dr_ctrl.apply(self)
        if self.terrain is not None:
            self.terrain.reset_slip_streak(self.done)
            self.terrain.apply_for_clips(self.clip, self.done)
        self.transition(2)
        self._reset_delay(self.done)
        mw.kinematics(self.m, self.d)
        if self.terrain is not None:
            self.terrain.update_height_scan(
                self.q, self.obs, self.obs_rng,
                seed=self.seed, training=int(self.train), initial=2, done=self.done,
                write_to_actor_obs=not self.actor_blind_terrain,
            )
        self.error.masked_fill_(self.done[:, None], 0.0)
        history = self.hist.clone()
        support = self.support.clone()
        reset_critic = self.critic_state(self.done)
        self.hist.copy_(torch.where(self.done[:, None, None], self.hist, history))
        self.support.copy_(torch.where(self.done[:, None, None], self.support, support))
        self.critic.copy_(torch.where(self.done[:, None], reset_critic, self.terminal_critic))

    def check(self):
        super().check()
        if not all(torch.isfinite(t).all().item() for t in (self.channels, self.critic, self.acc_gate)):
            raise FloatingPointError("training state")
