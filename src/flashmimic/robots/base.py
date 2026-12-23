"""Immutable robot morphology, policy ABI, and motion-store layout specification."""
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from numbers import Real


def mirror_symmetric_joint_bounds(
    joint_limits: Sequence[tuple[float, float]],
    mirror_joint_perm: Sequence[int],
    mirror_joint_sign: Sequence[int | float],
    *,
    atol: float = 1e-6,
) -> tuple[tuple[int, float, float], ...]:
    """Return ``(joint_idx, sym_lo, sym_hi)`` for every joint with mirror-asymmetric limits.

    Under left-right mirroring ``q'_k = sign[k] * q[perm[k]]``, angle ``q_j`` maps to
    counterpart ``p = perm[j]`` as ``sign[p] * q_j`` (with ``perm`` an involution and
    ``sign[p] == sign[j]``). Both original and mirrored poses remain within physical
    joint limits iff:
      - ``sign[p] < 0``: ``q_j in [max(lo_j, -hi_p), min(hi_j, -lo_p)]``
        (for a self-paired midline joint ``p == j`` with ``lo_j <= 0 <= hi_j``, this
        reduces to ``[-m_j, +m_j]`` where ``m_j = min(|lo_j|, |hi_j|)``);
      - ``sign[p] > 0``: ``q_j in [max(lo_j, lo_p), min(hi_j, hi_p)]``.

    Joints whose valid mirrored sub-range already covers ``[lo_j, hi_j]`` are omitted,
    so mirror-symmetric robots (e.g. G1) return ``()`` with zero runtime overhead.
    """
    n = len(joint_limits)
    if len(mirror_joint_perm) != n or len(mirror_joint_sign) != n:
        raise ValueError("joint_limits, mirror_joint_perm, and mirror_joint_sign must have equal length")
    asymmetric: list[tuple[int, float, float]] = []
    for j, (lo, hi) in enumerate(joint_limits):
        lo_f, hi_f = float(lo), float(hi)
        if not (isfinite(lo_f) and isfinite(hi_f)) or lo_f > hi_f:
            raise ValueError(f"Invalid joint_limits[{j}]={(lo, hi)!r}")
        pj = int(mirror_joint_perm[j])
        sj = float(mirror_joint_sign[j])
        plo, phi = float(joint_limits[pj][0]), float(joint_limits[pj][1])
        if sj < 0.0:
            sym_lo, sym_hi = max(lo_f, -phi), min(hi_f, -plo)
        else:
            sym_lo, sym_hi = max(lo_f, plo), min(hi_f, phi)
        if abs(sym_lo - lo_f) > atol or abs(sym_hi - hi_f) > atol:
            asymmetric.append((j, sym_lo, sym_hi))
    return tuple(asymmetric)


@dataclass(frozen=True)
class RobotSpec:
    name: str
    joints: tuple[str, ...]
    policy: tuple[str, ...]
    bodies: tuple[str, ...]
    scales: tuple[float, ...]
    mirror_joint_perm: tuple[int, ...]
    mirror_joint_sign: tuple[int, ...]
    upright_anchor_z: float
    mass_bodies: tuple[str, ...]
    torso_scale: tuple[float, float]
    kp: tuple[float, ...] = ()
    kd: tuple[float, ...] = ()
    efforts: tuple[float, ...] = ()
    yaw_limit: tuple[int, float, float] | None = None
    mirror_body_perm: tuple[int, ...] = (0, 4, 5, 6, 1, 2, 3, 7, 11, 12, 13, 8, 9, 10)
    root_z_error: float = 0.25  # Relative root height failure threshold in meters
    joint_limits: tuple[tuple[float, float], ...] = ()
    # Single-source semantic & physical metadata (eliminates G1->robot string shims and DoF guessing)
    foot_bodies: tuple[str, ...] = ()
    contact_foot_bodies: tuple[str, ...] = ()
    knee_bodies: tuple[str, ...] = ()
    wrist_bodies: tuple[str, ...] = ()
    proximal_bodies: tuple[str, ...] = ()
    ankle_joints: tuple[str, ...] = ()
    limb_segment_pairs: tuple[tuple[str, str], ...] = ()
    upper_body_joint_indices: tuple[int, ...] = ()
    head_spec: tuple[str, tuple[float, float, float]] | None = None
    nominal_height_m: float = 0.0
    total_mass_kg: float = 0.0

    def __post_init__(self):
        if len(set(self.joints)) != self.dof or sorted(self.policy) != sorted(self.joints):
            raise ValueError("Invalid policy ABI")
        num_bodies = len(self.bodies)
        if num_bodies == 0 or len(set(self.bodies)) != num_bodies:
            raise ValueError("Invalid tracked body or mirror layout")
        for perm, width in ((self.mirror_joint_perm, self.dof), (self.mirror_body_perm, num_bodies)):
            if sorted(perm) != list(range(width)) or any(perm[j] != i for i, j in enumerate(perm)):
                raise ValueError("Invalid mirror permutation")
        if len(self.mirror_joint_sign) != self.dof or any(
            s not in (-1, 1) for s in self.mirror_joint_sign
        ):
            raise ValueError("Invalid tracked body or mirror layout")
        if any(
            self.mirror_joint_sign[self.mirror_joint_perm[i]] != self.mirror_joint_sign[i]
            for i in range(self.dof)
        ):
            raise ValueError("Mirror joint signs must match across paired joints")
        for row in (self.scales, self.kp, self.kd, self.efforts):
            if row and (len(row) != self.dof or any(not isfinite(v) or v <= 0 for v in row)):
                raise ValueError("Invalid action parameters")
        if self.joint_limits:
            if len(self.joint_limits) != self.dof or any(
                len(lim) != 2 or not (isfinite(lim[0]) and isfinite(lim[1])) or lim[0] > lim[1]
                for lim in self.joint_limits
            ):
                raise ValueError("Invalid joint_limits")
        body_set = set(self.bodies)
        joint_set = set(self.joints)
        for field_name, names in (
            ("foot_bodies", self.foot_bodies),
            ("knee_bodies", self.knee_bodies),
            ("wrist_bodies", self.wrist_bodies),
            ("proximal_bodies", self.proximal_bodies),
        ):
            missing = [n for n in names if n not in body_set]
            if missing:
                raise ValueError(f"RobotSpec.{field_name} references unknown bodies: {missing}")
        if self.contact_foot_bodies and self.foot_bodies and len(self.contact_foot_bodies) != len(self.foot_bodies):
            raise ValueError("RobotSpec.contact_foot_bodies must match length of foot_bodies")
        if self.ankle_joints:
            missing_j = [n for n in self.ankle_joints if n not in joint_set]
            if missing_j:
                raise ValueError(f"RobotSpec.ankle_joints references unknown joints: {missing_j}")
        if self.limb_segment_pairs:
            for pair in self.limb_segment_pairs:
                if len(pair) != 2 or pair[0] not in body_set or pair[1] not in body_set:
                    raise ValueError(f"Invalid RobotSpec.limb_segment_pairs entry: {pair!r}")
        if self.upper_body_joint_indices:
            if len(set(self.upper_body_joint_indices)) != len(self.upper_body_joint_indices) or any(
                isinstance(idx, bool) or not isinstance(idx, int) or not (0 <= idx < self.dof)
                for idx in self.upper_body_joint_indices
            ):
                raise ValueError(f"Invalid RobotSpec.upper_body_joint_indices: {self.upper_body_joint_indices!r}")
        if self.head_spec is not None:
            if len(self.head_spec) != 2:
                raise ValueError(f"Invalid RobotSpec.head_spec: {self.head_spec!r}")
            head_body, head_offset = self.head_spec
            if head_body not in body_set:
                raise ValueError(f"RobotSpec.head_spec body {head_body!r} not in bodies")
            if len(head_offset) != 3 or any(
                isinstance(v, bool) or not isinstance(v, Real) or not isfinite(float(v))
                for v in head_offset
            ):
                raise ValueError(f"Invalid RobotSpec.head_spec offset: {head_offset!r}")
        for scalar_name, scalar_val in (
            ("nominal_height_m", self.nominal_height_m),
            ("total_mass_kg", self.total_mass_kg),
        ):
            if (
                isinstance(scalar_val, bool)
                or not isinstance(scalar_val, Real)
                or not isfinite(float(scalar_val))
                or float(scalar_val) < 0.0
            ):
                raise ValueError(f"Invalid RobotSpec.{scalar_name}: {scalar_val!r}")

    @property
    def tracked_bodies(self) -> tuple[str, ...]:
        """Alias for ``self.bodies`` (ordered tracked body names)."""
        return self.bodies

    @property
    def arm_action_indices(self) -> tuple[int, ...]:
        """Policy-order action indices gated as upper-body/arm joints."""
        return self.upper_body_joint_indices

    @property
    def resolved_contact_foot_bodies(self) -> tuple[str, ...]:
        """Contact-sensor foot body names (falls back to ``foot_bodies`` if identical)."""
        return self.contact_foot_bodies if self.contact_foot_bodies else self.foot_bodies

    @property
    def vr_point_spec(self) -> tuple[tuple[str, tuple[float, float, float]], ...]:
        """3-point VR keypoints: ``(head, left_wrist, right_wrist)`` with local offsets."""
        if self.head_spec is None or len(self.wrist_bodies) != 2:
            raise ValueError(f"RobotSpec {self.name!r} does not define head_spec and 2 wrist_bodies")
        head_body, head_off = self.head_spec
        zero = (0.0, 0.0, 0.0)
        return (
            (head_body, (float(head_off[0]), float(head_off[1]), float(head_off[2]))),
            (self.wrist_bodies[0], zero),
            (self.wrist_bodies[1], zero),
        )

    @property
    def wholebody_5point_spec(self) -> tuple[tuple[str, tuple[float, float, float]], ...]:
        """5-point whole-body keypoints: head + 2 wrists + 2 feet."""
        if len(self.foot_bodies) != 2:
            raise ValueError(f"RobotSpec {self.name!r} does not define 2 foot_bodies")
        zero = (0.0, 0.0, 0.0)
        return self.vr_point_spec + ((self.foot_bodies[0], zero), (self.foot_bodies[1], zero))

    @property
    def wholebody_7point_spec(self) -> tuple[tuple[str, tuple[float, float, float]], ...]:
        """7-point whole-body keypoints: head + 2 wrists + 2 knees + 2 feet."""
        if len(self.knee_bodies) != 2 or len(self.foot_bodies) != 2:
            raise ValueError(f"RobotSpec {self.name!r} does not define 2 knee_bodies and 2 foot_bodies")
        zero = (0.0, 0.0, 0.0)
        return (
            self.vr_point_spec
            + ((self.knee_bodies[0], zero), (self.knee_bodies[1], zero))
            + ((self.foot_bodies[0], zero), (self.foot_bodies[1], zero))
        )

    @property
    def wholebody_14body_spec(self) -> tuple[tuple[str, tuple[float, float, float]], ...]:
        """14-point whole-body keypoints: 7 distal keypoints + 7 proximal bodies."""
        if len(self.proximal_bodies) != 7:
            raise ValueError(f"RobotSpec {self.name!r} does not define 7 proximal_bodies")
        zero = (0.0, 0.0, 0.0)
        return self.wholebody_7point_spec + tuple((b, zero) for b in self.proximal_bodies)

    @property
    def mirror_symmetric_joint_bounds(self) -> tuple[tuple[int, float, float], ...]:
        """Policy-order ``(joint_idx, sym_lo, sym_hi)`` bounds for mirror-asymmetric joints."""
        if self.joint_limits:
            return mirror_symmetric_joint_bounds(
                self.joint_limits, self.mirror_joint_perm, self.mirror_joint_sign
            )
        if self.yaw_limit is not None:
            idx, lo, hi = self.yaw_limit
            sym_lo, sym_hi = max(float(lo), -float(hi)), min(float(hi), -float(lo))
            if abs(sym_lo - float(lo)) > 1e-6 or abs(sym_hi - float(hi)) > 1e-6:
                return ((int(idx), sym_lo, sym_hi),)
        return ()

    @property
    def dof(self):
        return len(self.joints)

    @property
    def policy_to_joint(self):
        return tuple(self.joints.index(n) for n in self.policy)

    @property
    def joint_to_policy(self):
        return tuple(self.policy.index(n) for n in self.joints)

    @property
    def actor_layout(self):
        h = 10 * self.dof
        return (("base_ang_vel", 30), ("joint_pos", h), ("joint_vel", h),
                ("actions", h), ("gravity_dir", 30), ("root_rotation", 60),
                ("reference_joint_pos", self.dof), ("goal", self.goal_dim))

    @property
    def actor_dim(self):
        return sum(width for _, width in self.actor_layout)

    @property
    def goal_dim(self):
        return 10 * (15 + 2 * self.dof)

    @property
    def reference_slice(self):
        end = self.actor_dim - self.goal_dim
        return slice(end - self.dof, end)

    @property
    def vr_bodies(self):
        if self.wrist_bodies and self.head_spec is not None:
            return (*self.wrist_bodies, self.head_spec[0])
        return tuple(self.bodies[i] for i in (10, 13, 7))

    @property
    def vff(self):
        return tuple(d / p for d, p in zip(self.kd, self.kp, strict=True))

    @property
    def ref_width(self) -> int:
        return 13 * len(self.bodies) + 2 * self.dof

    def critic_dim(self, num_support: int) -> int:
        return 377 + 50 * self.dof + 12 * int(num_support)

    @property
    def ankle_joint_indices(self) -> tuple[int, ...]:
        return tuple(self.joints.index(j) for j in self.ankle_joints)

    @property
    def body_role_indices(self) -> tuple[int, ...]:
        """Return ``(head, knee_l, knee_r, foot_l, foot_r, elbow_l, elbow_r, wrist_l, wrist_r)``."""
        if self.head_spec is None or len(self.limb_segment_pairs) != 4:
            raise ValueError(f"RobotSpec {self.name!r} lacks head_spec or 4 limb_segment_pairs")
        head_idx = self.bodies.index(self.head_spec[0])
        knees = tuple(self.bodies.index(b) for b in self.knee_bodies)
        feet = tuple(self.bodies.index(b) for b in self.foot_bodies)
        wrists = tuple(self.bodies.index(b) for b in self.wrist_bodies)
        prox = tuple(self.bodies.index(p) for p, _ in self.limb_segment_pairs)
        dist = tuple(self.bodies.index(d) for _, d in self.limb_segment_pairs)
        if any(p + 1 != d for p, d in zip(prox, dist, strict=True)):
            raise ValueError("limb_segment_pairs must be adjacent (proximal, distal) in bodies")
        return (head_idx, *knees, *feet, prox[2], prox[3], *wrists)

    def resolve_vff(self, value=None) -> tuple[float, ...]:
        if value is None:
            return self.vff if self.kp else (0.0637,) * self.dof
        if not self.kp and isinstance(value, Real) and not isinstance(value, bool):
            v = float(self.validate_vff(value))
            return (v,) * self.dof
        validated = self.validate_vff(value)
        return (float(validated),) * self.dof if isinstance(validated, float) else tuple(validated)

    def validate_vff(self, value):
        def valid(x):
            return isinstance(x, Real) and not isinstance(x, bool) and 0 <= x <= 0.2

        if valid(value) and (not self.kp or value == 0):
            return float(value)
        if isinstance(value, Sequence) and len(value) == self.dof and all(map(valid, value)):
            if not self.kp or all(abs(a - b) < 1e-8 for a, b in zip(value, self.vff, strict=True)):
                return tuple(map(float, value))
        raise ValueError("reference_velocity_feedforward must be in [0, 0.2] s and match robot kd/kp")
