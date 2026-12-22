"""Kinematic left-right replay mirror augmentation (reflection across y=0).

Applies signed permutations to actor/critic observations and robot actions so
that applying the mirror twice restores the original values bit-for-bit while
leaving rewards, dones, and truncation flags invariant. Supports RobotSpec
multi-robot layouts, analytical terrain observations, and row-wise masking for
joints with asymmetric physical limits.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence

import torch

from flashmimic.robots import G1, REGISTERED_ROBOT_SPECS, RobotSpec, robot_spec
from flashmimic.robots.base import mirror_symmetric_joint_bounds
from flashmimic.tasks.constants import support_feature_groups

VEC = (1.0, -1.0, 1.0)
PSEUDO = (-1.0, 1.0, -1.0)
# quat_to_rot6 outputs (R00, R01, R10, R11, R20, R21).
ROT6 = (1.0, -1.0, -1.0, 1.0, 1.0, -1.0)
WORLD_XY = (1.0, -1.0)
GOAL_FRAMES = 10


def counterpart(name: str) -> str:
    if name.endswith(("_L", "_R")):
        return name[:-1] + ("R" if name.endswith("_L") else "L")
    if name.startswith("left_"):
        return "right_" + name[5:]
    if name.startswith("right_"):
        return "left_" + name[6:]
    return name


def _resolve_joint_spec(names: Sequence[str], spec: RobotSpec | None = None) -> RobotSpec:
    names_tuple = tuple(names)
    if spec is not None:
        if len(names_tuple) != spec.dof or set(names_tuple) != set(spec.policy):
            raise ValueError(
                f"Joint names (len={len(names_tuple)}) do not match RobotSpec {spec.name!r} "
                f"(dof={spec.dof})"
            )
        return spec
    for candidate in REGISTERED_ROBOT_SPECS:
        if len(names_tuple) == candidate.dof and set(names_tuple) == set(candidate.policy):
            return candidate
    raise ValueError(
        f"Unknown joint layout for mirror augmentation (len={len(names_tuple)}); "
        "pass an explicit RobotSpec with mirror_joint_perm and mirror_joint_sign"
    )


def joint_mirror(
    names: Sequence[str], *, spec: RobotSpec | None = None
) -> tuple[list[int], list[float]]:
    """Return ``mirrored[i] = sign[i] * x[perm[i]]`` derived strictly from ``RobotSpec``."""
    resolved = _resolve_joint_spec(names, spec=spec)
    names_tuple = tuple(names)
    if names_tuple == resolved.policy:
        return list(resolved.mirror_joint_perm), [float(s) for s in resolved.mirror_joint_sign]
    pos_in_names = {n: i for i, n in enumerate(names_tuple)}
    policy_index = {n: i for i, n in enumerate(resolved.policy)}
    perm: list[int] = []
    sign: list[float] = []
    for n in names_tuple:
        p_idx = policy_index[n]
        other_name = resolved.policy[resolved.mirror_joint_perm[p_idx]]
        perm.append(pos_in_names[other_name])
        sign.append(float(resolved.mirror_joint_sign[p_idx]))
    return perm, sign


def body_mirror(names: Sequence[str], *, spec: RobotSpec | None = None) -> list[int]:
    """Return mirror body permutation for any configured body count (not hardcoded to 14)."""
    names_list = list(names)
    if not names_list:
        return []
    if len(set(names_list)) != len(names_list):
        raise ValueError("Mirror body_names must contain unique names")
    if (
        spec is not None
        and len(names_list) == len(spec.tracked_bodies)
        and set(names_list) == set(spec.tracked_bodies)
    ):
        if tuple(names_list) == spec.tracked_bodies:
            return list(spec.mirror_body_perm)
        pos_in_names = {n: i for i, n in enumerate(names_list)}
        spec_index = {n: i for i, n in enumerate(spec.tracked_bodies)}
        return [
            pos_in_names[spec.tracked_bodies[spec.mirror_body_perm[spec_index[n]]]]
            for n in names_list
        ]
    if spec is None:
        for candidate in REGISTERED_ROBOT_SPECS:
            if len(names_list) == len(candidate.tracked_bodies) and set(names_list) == set(
                candidate.tracked_bodies
            ):
                return body_mirror(names_list, spec=candidate)
    try:
        perm = [names_list.index(counterpart(n)) for n in names_list]
    except ValueError as exc:
        raise ValueError(
            f"Mirror body layout lacks left/right counterpart for {names_list!r}; pass explicit RobotSpec"
        ) from exc
    if any(perm[j] != i for i, j in enumerate(perm)):
        raise ValueError(f"Mirror body permutation is not an involution for {names_list!r}")
    return perm


class _Layout:
    def __init__(self) -> None:
        self.perm: list[int] = []
        self.sign: list[float] = []
        self.joint_pos_starts: list[int] = []

    def block(self, signs: Sequence[float]) -> None:
        start = len(self.perm)
        self.perm += range(start, start + len(signs))
        self.sign += signs

    def joints(
        self, perm: Sequence[int], sign: Sequence[float], *, is_joint_pos: bool = False
    ) -> None:
        start = len(self.perm)
        if is_joint_pos:
            self.joint_pos_starts.append(start)
        self.perm += [start + p for p in perm]
        self.sign += sign

    def bodies(
        self,
        names: Sequence[str],
        signs: Sequence[float],
        *,
        spec: RobotSpec | None = None,
    ) -> None:
        width, start = len(signs), len(self.perm)
        for other in body_mirror(names, spec=spec):
            self.perm += range(start + other * width, start + (other + 1) * width)
            self.sign += signs


def _func_name(func: str) -> str:
    return func.rsplit(".", 1)[-1].rsplit(":", 1)[-1]


def _build_mirror_layout(
    terms: Sequence[tuple[str, int]],
    *,
    joint_names: Sequence[str],
    body_names: Sequence[str],
    future_frames: int,
    support_body_names: Sequence[str] | None = None,
    support_include_log_force: bool = False,
    spec: RobotSpec | None = None,
    height_scan_grid: tuple[int, int] = (11, 11),
) -> tuple[list[int], list[float], list[int]]:
    """Build signed permutation plus start offsets of every joint-position frame in the vector."""
    jp, js = joint_mirror(joint_names, spec=spec)
    layout = _Layout()
    for func, history in terms:
        name = _func_name(func)
        for _ in range(max(1, int(history))):
            if name in ("sonic_base_ang_vel",):
                layout.block(PSEUDO)
            elif name in ("sonic_base_lin_vel", "sonic_projected_gravity", "motion_anchor_pos_b"):
                layout.block(VEC)
            elif name in ("sonic_joint_pos_rel", "supermimic_reference_joint_pos"):
                layout.joints(jp, js, is_joint_pos=True)
            elif name in ("sonic_joint_vel_rel", "sonic_last_action"):
                layout.joints(jp, js)
            elif name in ("supermimic_root_relative_rotation", "motion_anchor_ori_b"):
                layout.block(ROT6)
            elif name == "supermimic_goal":
                for _ in range(GOAL_FRAMES):
                    layout.block(VEC)
                    layout.block(ROT6)
                    layout.block(VEC)
                    layout.block(PSEUDO)
                    layout.joints(jp, js, is_joint_pos=True)
                    layout.joints(jp, js)
            elif name == "sonic_future_command":
                for _ in range(future_frames):
                    layout.joints(jp, js, is_joint_pos=True)
                for _ in range(future_frames):
                    layout.joints(jp, js)
            elif name == "robot_body_pos_b":
                layout.bodies(body_names, VEC, spec=spec)
            elif name == "robot_body_ori_b":
                layout.bodies(body_names, ROT6, spec=spec)
            elif name == "motion_anchor_displacement_error":
                layout.block(WORLD_XY)
            elif name == "robot_body_support":
                support_names = body_names if support_body_names is None else support_body_names
                for _ in range(support_feature_groups(support_include_log_force)):
                    layout.bodies(support_names, (1.0,), spec=spec)
            elif name in ("reward_group_sum", "supermimic_root_height"):
                layout.block((1.0,))
            elif name == "terrain_height_scan":
                from flashmimic.tasks.analytical_terrain import height_scan_mirror_perm

                nx, ny = height_scan_grid
                start = len(layout.perm)
                perm_h = height_scan_mirror_perm(nx, ny)
                layout.perm += [start + p for p in perm_h]
                layout.sign += [1.0] * len(perm_h)
            elif name == "terrain_boxes":
                from flashmimic.tasks.analytical_terrain import MAX_TERRAIN_BOXES

                for _ in range(MAX_TERRAIN_BOXES):
                    layout.block(VEC)
                    layout.block(ROT6)
                    layout.block((1.0, 1.0, 1.0, 1.0))
            else:
                raise ValueError(f"Replay mirror has no rule for observation term {func}")
    return layout.perm, layout.sign, layout.joint_pos_starts


def build_mirror(
    terms: Sequence[tuple[str, int]],
    *,
    joint_names: Sequence[str],
    body_names: Sequence[str],
    future_frames: int,
    support_body_names: Sequence[str] | None = None,
    support_include_log_force: bool = False,
    spec: RobotSpec | None = None,
    height_scan_grid: tuple[int, int] = (11, 11),
) -> tuple[list[int], list[float]]:
    """Build signed permutation for an observation group in frame-major history order."""
    perm, sign, _ = _build_mirror_layout(
        terms,
        joint_names=joint_names,
        body_names=body_names,
        future_frames=future_frames,
        support_body_names=support_body_names,
        support_include_log_force=support_include_log_force,
        spec=spec,
        height_scan_grid=height_scan_grid,
    )
    return perm, sign


def apply_mirror(x: torch.Tensor, perm: torch.Tensor, sign: torch.Tensor) -> torch.Tensor:
    return x.index_select(-1, perm) * sign.to(x.dtype)


class ReplayMirrorTransform:
    """Row-wise left-right mirror transform over replay batches with probability ``p``.

    Rewards, dones, and truncation flags are invariant. Uses an independent
    generator so training RNG streams are untouched.
    """

    MIRRORED = ("obs", "next_obs", "critic", "next_critic", "actions")
    UNCHANGED = ("rewards", "dones", "truncated", "row_extra")
    N_STEP_MIRRORED = {
        "nstep_next_obs": "actor",
        "nstep_next_critic": "critic",
        "nstep_mid_obs": "actor",
        "nstep_all_next_obs": "actor",
        "nstep_all_next_critic": "critic",
    }
    N_STEP_UNCHANGED = (
        "nstep_rewards",
        "nstep_vec_rewards",
        "nstep_active",
        "nstep_dones",
        "nstep_truncated",
        "nstep_step_dones",
        "nstep_step_truncated",
    )

    def __init__(
        self,
        *,
        probability: float,
        actor_terms: Sequence[Sequence],
        critic_terms: Sequence[Sequence],
        joint_names: Sequence[str],
        body_names: Sequence[str],
        future_frames: int,
        seed: int,
        support_body_names: Sequence[str] | None = None,
        support_include_log_force: bool = False,
        fused_cuda: bool = False,
        joint_limits: Sequence[tuple[float, float]] | None = None,
        spec: RobotSpec | None = None,
        height_scan_grid: Sequence[int] = (11, 11),
    ) -> None:
        if not 0.0 < float(probability) <= 1.0:
            raise ValueError("mirror probability must be in (0, 1]")
        self.probability = float(probability)
        self.seed = int(seed)
        self.fused_cuda = bool(fused_cuda)
        self._shadow_fused = (
            self.fused_cuda and os.environ.get("FLASHMIMIC_MIRROR_FUSE_SHADOW") == "1"
        )
        resolved_spec = _resolve_joint_spec(joint_names, spec=spec)
        hgrid = (int(height_scan_grid[0]), int(height_scan_grid[1]))
        kw = dict(
            joint_names=joint_names,
            body_names=body_names,
            future_frames=int(future_frames),
            spec=resolved_spec,
            height_scan_grid=hgrid,
        )
        actor_p, actor_s, actor_qpos_starts = _build_mirror_layout(
            [tuple(t) for t in actor_terms], **kw
        )
        critic_p, critic_s, critic_qpos_starts = _build_mirror_layout(
            [tuple(t) for t in critic_terms],
            support_body_names=support_body_names,
            support_include_log_force=support_include_log_force,
            **kw,
        )
        action_p, action_s = joint_mirror(joint_names, spec=resolved_spec)
        self._maps = {
            "actor": (actor_p, actor_s),
            "critic": (critic_p, critic_s),
            "action": (action_p, action_s),
        }
        if joint_limits is not None:
            asym_bounds = mirror_symmetric_joint_bounds(joint_limits, action_p, action_s)
        else:
            raw_bounds = resolved_spec.mirror_symmetric_joint_bounds
            if tuple(joint_names) == resolved_spec.policy:
                asym_bounds = raw_bounds
            else:
                pos_in_names = {n: i for i, n in enumerate(joint_names)}
                asym_bounds = tuple(
                    (pos_in_names[resolved_spec.policy[j]], lo, hi)
                    for j, lo, hi in raw_bounds
                )
        self._asymmetric_joint_bounds: tuple[tuple[int, float, float], ...] = asym_bounds
        self._sym_check_specs: dict[str, tuple[list[int], list[float], list[float], int]] = {}
        if asym_bounds:
            for table, starts, width in (
                ("actor", actor_qpos_starts, len(actor_p)),
                ("critic", critic_qpos_starts, len(critic_p)),
            ):
                if not starts or width == 0:
                    continue
                cols: list[int] = []
                lows: list[float] = []
                highs: list[float] = []
                for j_idx, sym_lo, sym_hi in asym_bounds:
                    for start in starts:
                        cols.append(start + j_idx)
                        lows.append(sym_lo)
                        highs.append(sym_hi)
                self._sym_check_specs[table] = (cols, lows, highs, width)
        self._device: torch.device | None = None
        self._tables: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._sym_checks: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = {}
        self._generator: torch.Generator | None = None
        self.calls = 0
        self.fused_fields = 0

    @property
    def has_asymmetric_joint_bounds(self) -> bool:
        return bool(getattr(self, "_sym_check_specs", None))

    def _bind(self, device: torch.device) -> None:
        self._tables = {
            k: (
                torch.tensor(p, dtype=torch.long, device=device),
                torch.tensor(s, dtype=torch.float32, device=device),
            )
            for k, (p, s) in self._maps.items()
        }
        self._sym_checks = {
            k: (
                torch.tensor(cols, dtype=torch.long, device=device),
                torch.tensor(lows, dtype=torch.float32, device=device),
                torch.tensor(highs, dtype=torch.float32, device=device),
                width,
            )
            for k, (cols, lows, highs, width) in getattr(self, "_sym_check_specs", {}).items()
        }
        self._generator = torch.Generator(device=device)
        self._generator.manual_seed(self.seed)
        self._device = device

    def filter_mirror_mask(
        self,
        batch: Mapping[str, torch.Tensor],
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Disable mirroring for any row where an asymmetric joint exits its symmetric sub-range."""
        checks = getattr(self, "_sym_checks", None)
        if not checks:
            return mask
        rows = mask.shape[0]
        valid = torch.ones((rows,), dtype=torch.bool, device=mask.device)
        field_tables = (
            ("obs", "actor"),
            ("next_obs", "actor"),
            ("critic", "critic"),
            ("next_critic", "critic"),
            *self.N_STEP_MIRRORED.items(),
        )
        for key, table in field_tables:
            if key not in batch or table not in checks:
                continue
            cols, lows, highs, width = checks[table]
            x = batch[key].reshape(rows, -1, width)
            vals = x.index_select(-1, cols).to(torch.float32)
            valid &= ((vals >= lows) & (vals <= highs)).all(dim=(1, 2))
        return mask & valid.reshape(mask.shape)

    def _masked_mirror(self, x, mask, perm, sign):
        if (
            self.fused_cuda
            and x.is_cuda
            and x.dtype in (torch.float32, torch.float16)
            and x.ndim == 2
            and x.numel()
            and not x.requires_grad
        ):
            from .mirror_cuda import masked_mirror

            result = masked_mirror(x, mask, perm, sign)
            self.fused_fields += 1
            if self._shadow_fused and self.calls == 0:
                blocks = x.reshape(x.shape[0], -1, perm.numel())
                eager = torch.where(mask[:, :, None], apply_mirror(blocks, perm, sign), blocks)
                int_view = torch.int16 if x.dtype == torch.float16 else torch.int32
                if not torch.equal(result.view(int_view), eager.reshape(x.shape).view(int_view)):
                    raise AssertionError(f"MirrorFuse mismatch for {tuple(x.shape)}")
            return result
        if x.shape[-1] == perm.numel():
            return torch.where(mask, apply_mirror(x, perm, sign), x)
        blocks = x.reshape(x.shape[0], x.shape[-1] // perm.numel(), perm.numel())
        return torch.where(mask[:, :, None], apply_mirror(blocks, perm, sign), blocks).reshape(
            x.shape
        )

    def __call__(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        unknown = (
            set(batch)
            - set(self.MIRRORED)
            - set(self.UNCHANGED)
            - set(self.N_STEP_MIRRORED)
            - set(self.N_STEP_UNCHANGED)
        )
        if unknown:
            raise ValueError(f"Replay mirror cannot transform replay fields {sorted(unknown)}")
        device = batch["obs"].device
        if self._device != device:
            self._bind(device)
        keys = {
            "obs": "actor",
            "next_obs": "actor",
            "critic": "critic",
            "next_critic": "critic",
            "actions": "action",
        }
        for key, table in keys.items():
            if batch[key].shape[-1] != self._tables[table][0].numel():
                raise ValueError(
                    f"Replay mirror layout {table} has {self._tables[table][0].numel()} columns, "
                    f"replay {key} has {batch[key].shape[-1]}"
                )
        rows = batch["obs"].shape[0]
        mask = torch.rand((rows, 1), device=device, generator=self._generator) < self.probability
        mask = self.filter_mirror_mask(batch, mask)
        out = dict(batch)
        for key, table in keys.items():
            perm, sign = self._tables[table]
            x = batch[key]
            out[key] = self._masked_mirror(x, mask, perm, sign)
        for key, table in self.N_STEP_MIRRORED.items():
            if key not in batch:
                continue
            perm, sign = self._tables[table]
            x = batch[key]
            width = perm.numel()
            if x.shape[-1] % width:
                raise ValueError(
                    f"n-step mirror field {key} has {x.shape[-1]} columns, not a multiple of {width}"
                )
            out[key] = self._masked_mirror(x.reshape(rows, x.shape[-1]), mask, perm, sign).reshape(
                x.shape
            )
        if self.calls == 0 and self.fused_fields:
            audit = ", 0 mismatches" if self._shadow_fused else ""
            print(f"[MirrorFuse] first batch: {self.fused_fields} fused fields{audit}", flush=True)
        self.calls += 1
        return out


def transform_spec(config: dict) -> dict:
    """Derive mirror transform config from a resolved run config."""
    observations = config["env"]["observations"]
    command = config["env"]["commands"]["motion"]["params"]

    def terms(group):
        return [
            (term["func"], term.get("history_length", 1))
            for term in observations[group]["terms"].values()
        ]

    support = observations["critic"]["terms"].get("body_support", {}).get("params", {})
    support_layout = (
        {"support_body_names": support["body_names"]} if "ground_geom_names" in support else {}
    )
    if support.get("include_log_force", False):
        support_layout["support_include_log_force"] = True
    return {
        "builder": "flashmimic.algorithms.mirror:ReplayMirrorTransform",
        "kwargs": {
            "probability": 0.5,
            "actor_terms": terms("actor"),
            "critic_terms": terms("critic"),
            "joint_names": list(robot_spec(command.get("robot", G1.name)).policy),
            "body_names": command["body_names"],
            "future_frames": int(command["num_future_frames"]),
            "seed": int(config["algo"]["seed"]) + 147000,
            **support_layout,
        },
    }
