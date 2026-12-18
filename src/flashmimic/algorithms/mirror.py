"""Kinematic left-right replay mirror augmentation (reflection across y=0).

Applies signed permutations to actor/critic observations and 29-DoF actions so
that applying the mirror twice restores the original values bit-for-bit while
leaving rewards, dones, and truncation flags invariant.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import torch

from flashmimic.tasks.constants import support_feature_groups

VEC = (1.0, -1.0, 1.0)
PSEUDO = (-1.0, 1.0, -1.0)
# quat_to_rot6 输出 (R00, R01, R10, R11, R20, R21)。
ROT6 = (1.0, -1.0, -1.0, 1.0, 1.0, -1.0)
WORLD_XY = (1.0, -1.0)
GOAL_FRAMES = 10


def counterpart(name: str) -> str:
    if name.startswith("left_"):
        return "right_" + name[5:]
    if name.startswith("right_"):
        return "left_" + name[6:]
    return name


def joint_mirror(names: Sequence[str]) -> tuple[list[int], list[float]]:
    """mirrored[i] = sign[i] * x[perm[i]]；roll/yaw 轴（x/z）翻转，pitch（y）不变。"""
    names = list(names)
    perm = [names.index(counterpart(n)) for n in names]
    sign = [-1.0 if ("roll" in n or "yaw" in n) else 1.0 for n in names]
    return perm, sign


class _Layout:
    def __init__(self) -> None:
        self.perm: list[int] = []
        self.sign: list[float] = []

    def block(self, signs: Sequence[float]) -> None:
        start = len(self.perm)
        self.perm += range(start, start + len(signs))
        self.sign += signs

    def joints(self, perm: Sequence[int], sign: Sequence[float]) -> None:
        start = len(self.perm)
        self.perm += [start + p for p in perm]
        self.sign += sign

    def bodies(self, names: Sequence[str], signs: Sequence[float]) -> None:
        names, width, start = list(names), len(signs), len(self.perm)
        for name in names:
            other = names.index(counterpart(name))
            self.perm += range(start + other * width, start + (other + 1) * width)
            self.sign += signs


def _func_name(func: str) -> str:
    return func.rsplit(".", 1)[-1].rsplit(":", 1)[-1]


def build_mirror(
    terms: Sequence[tuple[str, int]],
    *,
    joint_names: Sequence[str],
    body_names: Sequence[str],
    future_frames: int,
    support_body_names: Sequence[str] | None = None,
    support_include_log_force: bool = False,
) -> tuple[list[int], list[float]]:
    """按观测项 (func, history_length) 顺序拼出整组观测的带符号置换；历史按帧主序展开。"""
    jp, js = joint_mirror(joint_names)
    layout = _Layout()
    for func, history in terms:
        name = _func_name(func)
        for _ in range(max(1, int(history))):
            if name in ("sonic_base_ang_vel",):
                layout.block(PSEUDO)
            elif name in ("sonic_base_lin_vel", "sonic_projected_gravity", "motion_anchor_pos_b"):
                layout.block(VEC)
            elif name in (
                "sonic_joint_pos_rel",
                "sonic_joint_vel_rel",
                "sonic_last_action",
                "supermimic_reference_joint_pos",
            ):
                layout.joints(jp, js)
            elif name in ("supermimic_root_relative_rotation", "motion_anchor_ori_b"):
                layout.block(ROT6)
            elif name == "supermimic_goal":
                for _ in range(GOAL_FRAMES):
                    layout.block(VEC)
                    layout.block(ROT6)
                    layout.block(VEC)
                    layout.block(PSEUDO)
                    layout.joints(jp, js)
                    layout.joints(jp, js)
            elif name == "sonic_future_command":
                for _ in range(2 * future_frames):
                    layout.joints(jp, js)
            elif name == "robot_body_pos_b":
                layout.bodies(body_names, VEC)
            elif name == "robot_body_ori_b":
                layout.bodies(body_names, ROT6)
            elif name == "motion_anchor_displacement_error":
                layout.block(WORLD_XY)
            elif name == "robot_body_support":
                support_names = body_names if support_body_names is None else support_body_names
                for _ in range(support_feature_groups(support_include_log_force)):
                    layout.bodies(support_names, (1.0,))
            elif name in ("reward_group_sum", "supermimic_root_height"):
                # Mirror-invariant scalar terms (reward group sums and vertical root height).
                layout.block((1.0,))
            else:
                raise ValueError(f"Replay mirror has no rule for observation term {func}")
    return layout.perm, layout.sign


def apply_mirror(x: torch.Tensor, perm: torch.Tensor, sign: torch.Tensor) -> torch.Tensor:
    return x.index_select(-1, perm) * sign.to(x.dtype)


class ReplayMirrorTransform:
    """对每个更新批次按概率 p 逐行镜像 obs/next_obs/critic/next_critic/actions。

    奖励、done、truncated 不变。随机数用独立生成器，不扰动训练 RNG。
    """

    MIRRORED = ("obs", "next_obs", "critic", "next_critic", "actions")
    UNCHANGED = ("rewards", "dones", "truncated", "row_extra")  # row_extra: optional coverage cell column
    # Multi-step n-step replay fields (algorithms/n_step.py): same row mask as the one-step fields;
    # nstep_mid_obs holds (n-1) actor-obs blocks per row, each mirrored with the actor table.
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
    ) -> None:
        if not 0.0 < float(probability) <= 1.0:
            raise ValueError("mirror probability must be in (0, 1]")
        self.probability = float(probability)
        self.seed = int(seed)
        self.fused_cuda = bool(fused_cuda)
        self._shadow_fused = self.fused_cuda and os.environ.get("FLASHMIMIC_MIRROR_FUSE_SHADOW") == "1"
        kw = dict(joint_names=joint_names, body_names=body_names, future_frames=int(future_frames))
        self._maps = {
            "actor": build_mirror([tuple(t) for t in actor_terms], **kw),
            "critic": build_mirror(
                [tuple(t) for t in critic_terms],
                support_body_names=support_body_names,
                support_include_log_force=support_include_log_force,
                **kw,
            ),
            "action": joint_mirror(joint_names),
        }
        self._device: torch.device | None = None
        self._tables: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._generator: torch.Generator | None = None
        self.calls = 0
        self.fused_fields = 0

    def _bind(self, device: torch.device) -> None:
        self._tables = {
            k: (
                torch.tensor(p, dtype=torch.long, device=device),
                torch.tensor(s, dtype=torch.float32, device=device),
            )
            for k, (p, s) in self._maps.items()
        }
        self._generator = torch.Generator(device=device)
        self._generator.manual_seed(self.seed)
        self._device = device

    def _masked_mirror(self, x, mask, perm, sign):
        if (self.fused_cuda and x.is_cuda and x.dtype in (torch.float32, torch.float16)
                and x.ndim == 2 and x.numel() and not x.requires_grad):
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
        return torch.where(mask[:, :, None], apply_mirror(blocks, perm, sign), blocks).reshape(x.shape)

    def __call__(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        unknown = (set(batch) - set(self.MIRRORED) - set(self.UNCHANGED)
                   - set(self.N_STEP_MIRRORED) - set(self.N_STEP_UNCHANGED))
        if unknown:
            raise ValueError(f"Replay mirror cannot transform replay fields {sorted(unknown)}")
        device = batch["obs"].device
        if self._device != device:
            self._bind(device)
        keys = {"obs": "actor", "next_obs": "actor", "critic": "critic", "next_critic": "critic", "actions": "action"}
        for key, table in keys.items():
            if batch[key].shape[-1] != self._tables[table][0].numel():
                raise ValueError(
                    f"Replay mirror layout {table} has {self._tables[table][0].numel()} columns, "
                    f"replay {key} has {batch[key].shape[-1]}"
                )
        rows = batch["obs"].shape[0]
        mask = torch.rand((rows, 1), device=device, generator=self._generator) < self.probability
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
                raise ValueError(f"n-step mirror field {key} has {x.shape[-1]} columns, not a multiple of {width}")
            out[key] = self._masked_mirror(x.reshape(rows, x.shape[-1]), mask, perm, sign).reshape(x.shape)
        if self.calls == 0 and self.fused_fields:
            audit = ", 0 mismatches" if self._shadow_fused else ""
            print(f"[MirrorFuse] first batch: {self.fused_fields} fused fields{audit}", flush=True)
        self.calls += 1
        return out


def transform_spec(config: dict) -> dict:
    """从 S 的 resolved config 读取布局；不维护易漂移的第二份观测顺序。"""
    from flashmimic.tasks.actions import SONIC_POLICY_JOINT_ORDER

    observations = config['env']['observations']
    command = config['env']['commands']['motion']['params']
    def terms(group):
        return [(term['func'], term.get('history_length', 1)) for term in observations[group]['terms'].values()]
    support = observations['critic']['terms'].get('body_support', {}).get('params', {})
    support_layout = {'support_body_names': support['body_names']} if 'ground_geom_names' in support else {}
    if support.get('include_log_force', False):
        support_layout['support_include_log_force'] = True
    return {
        'builder': 'flashmimic.algorithms.mirror:ReplayMirrorTransform',
        'kwargs': {
            'probability': 0.5,
            'actor_terms': terms('actor'),
            'critic_terms': terms('critic'),
            'joint_names': list(SONIC_POLICY_JOINT_ORDER),
            'body_names': command['body_names'],
            'future_frames': int(command['num_future_frames']),
            'seed': int(config['algo']['seed']) + 147000,
            **support_layout,
        },
    }
