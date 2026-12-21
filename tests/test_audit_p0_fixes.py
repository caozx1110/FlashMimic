"""Comprehensive unit & physics-contract tests for Batch 1 P0 audit fixes."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from omegaconf import OmegaConf
import pytest
import torch
import torch.nn as nn
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DIR = REPO_ROOT / "deploy"
if str(DEPLOY_DIR) not in sys.path:
    sys.path.insert(0, str(DEPLOY_DIR))

from export_onnx import (
    _build_deploy_yaml,
    _export_onnx_static,
    _verify_onnx_parity,
)
from flashmimic_contract import (
    ACTOR_OBS_DIM,
    ActionDecoderConfig,
    FBM1_HEADER_STRUCT,
    FBM1_MAGIC,
    FBM1_RECORD_FLOATS,
    FBM1_VERSION,
    FlashMimicActionDecoder,
    G1_HW_TORQUE_LIMIT_SDK,
    SONIC_ACTION_DIM,
    SONIC_DEFAULT_JOINT_POS_SDK,
    SONIC_JOINT_LIMIT_HIGH_SDK,
    SONIC_JOINT_LIMIT_LOW_SDK,
    SUPERMIMIC_GOAL_DIM,
    read_motion_pack_bin,
    write_motion_pack_bin,
)
from flashmimic.algorithms.actor_ema import average_actor_states_swa
from flashmimic.algorithms.actors import build_resrms_actor
from flashmimic.algorithms.c51_per import gumbel_topk_resample
from flashmimic.algorithms.checkpoint import (
    export_actor_pack,
    load_actor_checkpoint,
)
from flashmimic.config import load_config
from flashmimic.evaluation.evaluator import evaluate_policy, run_evaluation_rollout
from flashmimic.evaluation.gmt_metrics import ANKLES, BODY_NAMES, PELVIS
from flashmimic.evaluation.protocols import (
    STRICT_TERMINATION_NAMES,
    configure_strict,
    materialize_friction_scene,
    strict_failure_terms,
)
from flashmimic.tasks.domain_randomization import ParitySlidingFriction
from flashmimic.tasks.step_graph import ReadBoundaryGraph, _max_abs_diff


# ---------------------------------------------------------------------------
# Fix 1: Public Evaluator (post-step alignment, unresolved clips, strict, macro/micro)
# ---------------------------------------------------------------------------

def _yaw_quat(angle_rad: float) -> torch.Tensor:
    return torch.tensor(
        [math.cos(0.5 * angle_rad), 0.0, 0.0, math.sin(0.5 * angle_rad)],
        dtype=torch.float32,
    )


class _SyntheticEvalEnv:
    """Deterministic post-step aligned synthetic env matching UniLab step ordering."""

    def __init__(
        self,
        ref_pos_seq: list[torch.Tensor],
        ref_quat_seq: list[torch.Tensor],
        sim_pos_seq: list[torch.Tensor],
        sim_quat_seq: list[torch.Tensor],
    ) -> None:
        self.device = torch.device("cpu")
        self.num_envs = len(ref_pos_seq)
        self._clip_lengths = np.asarray([p.shape[0] for p in ref_pos_seq], dtype=np.int64)
        self._clip_offsets = np.zeros(self.num_envs, dtype=np.int64)
        for i in range(1, self.num_envs):
            self._clip_offsets[i] = self._clip_offsets[i - 1] + self._clip_lengths[i - 1]

        self._ref_pos_table = torch.cat(ref_pos_seq, dim=0)
        self._ref_quat_table = torch.cat(ref_quat_seq, dim=0)
        self._sim_pos_table = torch.cat(sim_pos_seq, dim=0)
        self._sim_quat_table = torch.cat(sim_quat_seq, dim=0)
        self._autoreset = True
        self._step_idx = torch.zeros(self.num_envs, dtype=torch.int64)

        self.command = SimpleNamespace(
            cfg=SimpleNamespace(body_names=BODY_NAMES),
            anchor_body_idx=PELVIS,
            motion=SimpleNamespace(clip_lengths=self._clip_lengths),
            time_steps=torch.as_tensor(self._clip_offsets, dtype=torch.int64).clone(),
            body_pos_w=torch.zeros((self.num_envs, len(BODY_NAMES), 3), dtype=torch.float32),
            body_quat_w=torch.zeros((self.num_envs, len(BODY_NAMES), 4), dtype=torch.float32),
            robot_body_pos_w=torch.zeros((self.num_envs, len(BODY_NAMES), 3), dtype=torch.float32),
            robot_body_quat_w=torch.zeros((self.num_envs, len(BODY_NAMES), 4), dtype=torch.float32),
            joint_pos=torch.zeros((self.num_envs, 29), dtype=torch.float32),
            robot_joint_pos=torch.zeros((self.num_envs, 29), dtype=torch.float32),
        )
        self.state = None

    def set_autoreset(self, enabled: bool) -> None:
        self._autoreset = bool(enabled)

    def init_state(self) -> None:
        self._sync_command()
        self.state = SimpleNamespace(
            obs={"obs": torch.zeros((self.num_envs, 16), dtype=torch.float32)},
            reward=torch.ones(self.num_envs, dtype=torch.float32),
            terminated=torch.zeros(self.num_envs, dtype=torch.bool),
            truncated=torch.zeros(self.num_envs, dtype=torch.bool),
        )

    def seed(self, seed: int) -> None:
        del seed

    def _sync_command(self) -> None:
        offsets = torch.as_tensor(self._clip_offsets, dtype=torch.int64)
        ends = offsets + torch.as_tensor(self._clip_lengths, dtype=torch.int64) - 1
        idx = torch.minimum(offsets + self._step_idx, ends)
        self.command.time_steps = idx.clone()
        self.command.body_pos_w = self._ref_pos_table[idx].clone()
        self.command.body_quat_w = self._ref_quat_table[idx].clone()
        self.command.robot_body_pos_w = self._sim_pos_table[idx].clone()
        self.command.robot_body_quat_w = self._sim_quat_table[idx].clone()

    def reset(self, *, seed: int | None = None, env_ids: torch.Tensor | None = None) -> None:
        del seed
        if env_ids is None:
            self._step_idx.zero_()
        else:
            self._step_idx[env_ids] = 0
        self._sync_command()
        if self.state is None:
            self.init_state()

    def step(self, action: torch.Tensor):
        del action
        lengths = torch.as_tensor(self._clip_lengths, dtype=torch.int64)
        # Match UniLab order: motion_clip_end checks pre-advance time_steps >= clip_end,
        # then command advances active lanes to start + k.
        at_end_pre = self._step_idx >= (lengths - 1)
        self._step_idx = torch.where(at_end_pre, self._step_idx, self._step_idx + 1)
        self._sync_command()
        self.state = SimpleNamespace(
            obs={"obs": torch.zeros((self.num_envs, 16), dtype=torch.float32)},
            reward=torch.ones(self.num_envs, dtype=torch.float32),
            terminated=torch.zeros(self.num_envs, dtype=torch.bool),
            truncated=at_end_pre,
        )
        return self.state


def _make_base_clip(length: int, *, root_z: float = 0.80, vx: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    pos = torch.zeros((length, len(BODY_NAMES), 3), dtype=torch.float32)
    quat = torch.zeros((length, len(BODY_NAMES), 4), dtype=torch.float32)
    quat[..., 0] = 1.0
    # Spread bodies cleanly around pelvis height.
    for b in range(len(BODY_NAMES)):
        pos[:, b, 2] = root_z
    pos[:, ANKLES[0], 1] = 0.10
    pos[:, ANKLES[1], 1] = -0.10
    pos[:, ANKLES[0], 2] = 0.05
    pos[:, ANKLES[1], 2] = 0.05
    if vx != 0.0:
        t = torch.arange(length, dtype=torch.float32) * 0.02
        pos[:, :, 0] += (vx * t)[:, None]
    return pos, quat


def test_evaluator_four_synthetic_clips_alignment_strict_macro_micro_and_unresolved(tmp_path: Path) -> None:
    # Clip 0 (L=10): pure yaw 0.5 rad on pelvis at frame 3 -> fails strict anchor_ori (0.5^2=0.25>0.2), passes unified.
    r0_p, r0_q = _make_base_clip(10)
    s0_p, s0_q = r0_p.clone(), r0_q.clone()
    q_yaw = _yaw_quat(0.5)
    s0_q[3:, PELVIS] = q_yaw
    # Rotate non-pelvis body offsets by the same yaw so only pure yaw error exists.
    c, si = math.cos(0.5), math.sin(0.5)
    local0 = r0_p[3:] - r0_p[3:, PELVIS : PELVIS + 1]
    s0_p[3:, :, 0] = r0_p[3:, PELVIS : PELVIS + 1, 0] + c * local0[..., 0] - si * local0[..., 1]
    s0_p[3:, :, 1] = r0_p[3:, PELVIS : PELVIS + 1, 1] + si * local0[..., 0] + c * local0[..., 1]

    # Clip 1 (L=10): single foot shifted +0.21 m in X at frame 4 -> fails strict foot_pos_xyz (>0.20 m), passes unified.
    r1_p, r1_q = _make_base_clip(10)
    s1_p, s1_q = r1_p.clone(), r1_q.clone()
    s1_p[4, ANKLES[0], 0] += 0.21

    # Clip 2 (L=20): constant velocity 1.0 m/s with exact zero error (sim(k) == ref(k)) -> must give 0.0 mm error!
    r2_p, r2_q = _make_base_clip(20, vx=1.0)
    s2_p, s2_q = r2_p.clone(), r2_q.clone()

    # Clip 3 (L=8): perfect tracking through k=6, then pelvis drops 0.30 m on the LAST frame k=7 -> fails both!
    r3_p, r3_q = _make_base_clip(8)
    s3_p, s3_q = r3_p.clone(), r3_q.clone()
    s3_p[7, PELVIS, 2] -= 0.30

    env = _SyntheticEvalEnv([r0_p, r1_p, r2_p, r3_p], [r0_q, r1_q, r2_q, r3_q], [s0_p, s1_p, s2_p, s3_p], [s0_q, s1_q, s2_q, s3_q])

    def policy_fn(obs: torch.Tensor) -> torch.Tensor:
        return torch.zeros((obs.shape[0], 29), dtype=torch.float32)

    out_full = tmp_path / "strict_full"
    summary = run_evaluation_rollout(
        env=env,
        command=env.command,
        policy_fn=policy_fn,
        protocol="strict",
        selected_indices=[0, 1, 2, 3],
        motion_clip_indices=[0, 1, 2, 3],
        clip_names=["pure_yaw_0p5", "foot_0p21", "const_vel_1ms", "last_frame_fail"],
        output_dir=out_full,
        seed=7,
        max_steps=None,
    )

    assert summary["formal_complete"] is True
    disk_summary = json.loads((out_full / "summary.json").read_text(encoding="utf-8"))
    assert disk_summary == summary
    assert summary["unresolved_count"] == 0
    assert summary["resolved_count"] == 4
    # Unified passes Clips 0, 1, 2 (3/4 = 75%); Strict Native passes only Clip 2 (1/4 = 25%).
    assert summary["unified_success_count"] == 3
    assert summary["unified_success_pct"] == 75.0
    assert summary["native_success_count"] == 1
    assert summary["native_success_pct"] == 25.0
    assert summary["protocol_metadata"]["protocol"] == "strict"
    assert summary["protocol_metadata"]["obs_noise_enabled"] is False
    assert summary["protocol_metadata"]["sliding_friction"] == 1.0
    assert summary["protocol_metadata"]["active_terminations"] == list(STRICT_TERMINATION_NAMES)
    assert "gmt_metrics_macro" in summary and "gmt_metrics_micro" in summary
    # Clip 2 has 19 zero-error frames while Clip 3 has 7 frames -> frame-weighted micro < unweighted macro!
    assert summary["gmt_metrics_micro"]["mpjpe_g_mm"] < summary["gmt_metrics_macro"]["mpjpe_g_mm"]

    with (out_full / "per_clip.csv").open("r", encoding="utf-8") as stream:
        rows = {row["name"]: row for row in csv.DictReader(stream)}

    # Clip 0: pure yaw 0.5 rad
    assert int(rows["pure_yaw_0p5"]["unified_success"]) == 1
    assert int(rows["pure_yaw_0p5"]["native_success"]) == 0
    assert int(rows["pure_yaw_0p5"]["failed_strict"]) == 1
    assert int(rows["pure_yaw_0p5"]["native_fail_frame"]) == 3
    # Clip 1: single foot 0.21 m
    assert int(rows["foot_0p21"]["unified_success"]) == 1
    assert int(rows["foot_0p21"]["native_success"]) == 0
    assert int(rows["foot_0p21"]["failed_strict"]) == 1
    assert int(rows["foot_0p21"]["native_fail_frame"]) == 4
    # Clip 2: constant velocity 1 m/s zero-error -> exact 0.0 mm same-frame alignment (old 20ms lag gave 20 mm!)
    assert int(rows["const_vel_1ms"]["unified_success"]) == 1
    assert int(rows["const_vel_1ms"]["native_success"]) == 1
    assert float(rows["const_vel_1ms"]["mpjpe_g_mm"]) < 1e-6
    assert float(rows["const_vel_1ms"]["mpjpe_l_mm"]) < 1e-6
    assert float(rows["const_vel_1ms"]["evel_mm_per_frame"]) < 1e-6
    # Clip 3: last-frame fail at k=7
    assert int(rows["last_frame_fail"]["unified_success"]) == 0
    assert int(rows["last_frame_fail"]["native_success"]) == 0
    assert int(rows["last_frame_fail"]["failed_unified"]) == 1
    assert int(rows["last_frame_fail"]["fail_frame"]) == 7

    # Nat ⊆ Uni invariant on every clip
    for row in rows.values():
        assert int(row["native_success"]) <= int(row["unified_success"])

    # Truncated prefix run (max_steps=4): none of the 4 clips reach clip end or fail unified -> all unresolved!
    out_prefix = tmp_path / "strict_prefix"
    prefix_summary = run_evaluation_rollout(
        env=env,
        command=env.command,
        policy_fn=policy_fn,
        protocol="strict",
        selected_indices=[0, 1, 2, 3],
        motion_clip_indices=[0, 1, 2, 3],
        clip_names=["pure_yaw_0p5", "foot_0p21", "const_vel_1ms", "last_frame_fail"],
        output_dir=out_prefix,
        seed=7,
        max_steps=4,
    )
    assert prefix_summary["formal_complete"] is False
    assert prefix_summary["unresolved_count"] == 4
    assert "unified_success_pct" not in prefix_summary
    assert "native_success_pct" not in prefix_summary
    assert prefix_summary["prefix_debug_stats"]["unresolved_count"] == 4
    assert prefix_summary["prefix_debug_stats"]["completed_unified_count"] == 0
    with (out_prefix / "per_clip.csv").open("r", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            assert int(row["unresolved"]) == 1
            assert int(row["unified_success"]) == 0
            assert int(row["native_success"]) == 0

    # Refusal of max_steps <= 0
    for bad_steps in (0, -1, False):
        with pytest.raises(ValueError, match="max_steps"):
            run_evaluation_rollout(
                env=env,
                command=env.command,
                policy_fn=policy_fn,
                protocol="strict",
                selected_indices=[0],
                motion_clip_indices=[0],
                clip_names=["c0"],
                output_dir=tmp_path / "bad_steps",
                max_steps=bad_steps,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="max_steps"):
            evaluate_policy(
                checkpoint_path=tmp_path / "missing.pt",
                manifest_path=tmp_path / "missing.json",
                output_dir=tmp_path / "bad_eval",
                max_steps=bad_steps,  # type: ignore[arg-type]
            )


def test_evaluator_low_root_nat_subset_uni_and_configure_strict(tmp_path: Path) -> None:
    # Low-pelvis adaptive regime: ref_root_z = 0.40 < 0.50 -> strict adaptive height limit is 0.75 m
    # while unified limit is 0.25 m. At |Δz| = 0.30 m, strict alone passes (0.30 <= 0.75) but
    # unified fails (0.30 > 0.25); failed_native = failed_strict | failed_unified enforces Nat ⊆ Uni!
    ref_p, ref_q = _make_base_clip(6, root_z=0.40)
    sim_p, sim_q = ref_p.clone(), ref_q.clone()
    sim_p[3, PELVIS, 2] -= 0.30  # 0.25 < 0.30 <= 0.75

    terms = strict_failure_terms(
        sim_p[3:4],
        torch.eye(3).expand(1, len(BODY_NAMES), 3, 3),
        ref_p[3:4],
        torch.eye(3).expand(1, len(BODY_NAMES), 3, 3),
    )
    assert bool(terms["anchor_pos"].item()) is False  # 0.30 <= 0.75 adaptive low-root limit

    env = _SyntheticEvalEnv([ref_p], [ref_q], [sim_p], [sim_q])
    summary = run_evaluation_rollout(
        env=env,
        command=env.command,
        policy_fn=lambda obs: torch.zeros((obs.shape[0], 29), dtype=torch.float32),
        protocol="strict",
        selected_indices=[0],
        motion_clip_indices=[0],
        clip_names=["low_root_fall"],
        output_dir=tmp_path / "low_root",
    )
    assert summary["formal_complete"] is True
    disk_summary = json.loads((tmp_path / "low_root" / "summary.json").read_text(encoding="utf-8"))
    assert disk_summary == summary
    assert summary["unified_success_count"] == 0
    assert summary["native_success_count"] == 0  # Nat ⊆ Uni preserved even in adaptive 0.75m regime!

    # Verify configure_strict strips all noise, DR, reset perturbations, and action latency.
    cfg = OmegaConf.create(load_config("configs/flashmimic_w120.yaml"))
    record = configure_strict(cfg)
    assert record["obs_noise_enabled"] is False
    assert record["sliding_friction"] == 1.0
    assert cfg.env.observations.actor.enable_corruption is False
    for term in cfg.env.observations.actor.terms.values():
        assert term.noise is None
        assert term.delay_max_lag == 0
    assert cfg.env.actions.joint_pos.simulate_action_latency is False
    for rng_pair in cfg.env.commands.motion.params.pose_range.values():
        assert list(rng_pair) == [0.0, 0.0]
    for rng_pair in cfg.env.commands.motion.params.velocity_range.values():
        assert list(rng_pair) == [0.0, 0.0]
    assert list(cfg.env.commands.motion.params.joint_position_range) == [0.0, 0.0]
    assert all(v is None for v in cfg.env.events.values())
    assert set(cfg.env.terminations.keys()) == set(STRICT_TERMINATION_NAMES)


# ---------------------------------------------------------------------------
# Fix 2: SIR-PER alpha exponent continuity & monotonicity (no priority inversion)
# ---------------------------------------------------------------------------

def test_sir_per_alpha_exponent_continuity_and_no_priority_inversion() -> None:
    priorities = torch.logspace(-1.0, 2.5, steps=128, dtype=torch.float32)
    cand = torch.arange(128, dtype=torch.int64)
    gen = torch.Generator(device="cpu").manual_seed(2026)
    u_pre = torch.empty((1, 128), dtype=torch.float32).uniform_(1e-5, 1.0 - 1e-5, generator=gen)

    alpha = 0.6
    beta_t = torch.tensor(1.0, dtype=torch.float32)

    chosen_0, w_0, p_0 = gumbel_topk_resample(
        cand,
        priorities,
        sample_size=32,
        alpha=alpha,
        beta_tensor=beta_t,
        uniform_mix=0.0,
        u_precomputed=u_pre,
    )
    chosen_eps, w_eps, _ = gumbel_topk_resample(
        cand,
        priorities,
        sample_size=32,
        alpha=alpha,
        beta_tensor=beta_t,
        uniform_mix=1e-9,
        u_precomputed=u_pre,
    )
    assert torch.equal(chosen_0, chosen_eps)
    max_diff = float((w_eps - w_0).abs().max().item())
    assert max_diff < 1e-5, f"Discontinuity at u_mix->0+: max_abs={max_diff}"

    # At beta=1.0, w_i must scale as p_i^{-alpha} so q_i * w_i ~ p_i^alpha * p_i^{-alpha} == const
    # (no priority inversion where higher-priority samples get lower effective weight).
    eff = (p_0.double() ** alpha) * w_0.double()
    eff_rel_spread = float(((eff.max() - eff.min()) / eff.mean()).item())
    assert eff_rel_spread < 1e-5, f"Priority inversion / alpha mismatch at beta=1.0: spread={eff_rel_spread}"

    # At alpha=0.0 (uniform sampling), IS weights must be identically 1.0.
    _, w_alpha0, _ = gumbel_topk_resample(
        cand,
        priorities,
        sample_size=32,
        alpha=0.0,
        beta_tensor=beta_t,
        uniform_mix=0.0,
        u_precomputed=u_pre,
    )
    torch.testing.assert_close(w_alpha0, torch.ones_like(w_alpha0), atol=1e-6, rtol=0.0)


# ---------------------------------------------------------------------------
# Fix 3: MuJoCo Friction DR (all 11 sole geoms priority="1" & coherent env bucket)
# ---------------------------------------------------------------------------

def test_g1_xml_all_sole_geoms_have_priority_1_and_coherent_friction_dr() -> None:
    xml_path = REPO_ROOT / "src/flashmimic/assets/g1/g1_flashmimic.xml"
    root = ET.parse(xml_path).getroot()

    class_priority: dict[str, int] = {}
    for default_elem in root.iter("default"):
        cls = default_elem.get("class")
        if cls in ("foot", "foot_capsule"):
            geom_def = default_elem.find("geom")
            assert geom_def is not None, f"Missing <geom> inside <default class={cls!r}>"
            assert geom_def.get("priority") == "1", (
                f"<default class={cls!r}> must declare priority='1' to override priority=0 floor"
            )
            class_priority[cls] = int(geom_def.get("priority", "0"))
    assert class_priority == {"foot": 1, "foot_capsule": 1}

    sole_geoms = [
        g
        for g in root.iter("geom")
        if g.get("name") and g.get("class") in ("foot", "foot_capsule")
    ]
    left_sole = [g for g in sole_geoms if g.get("name", "").startswith("left_foot")]
    right_sole = [g for g in sole_geoms if g.get("name", "").startswith("right_foot")]
    assert len(left_sole) == 11, f"Expected 11 left sole geoms, found {len(left_sole)}"
    assert len(right_sole) == 11, f"Expected 11 right sole geoms, found {len(right_sole)}"
    for g in sole_geoms:
        eff_priority = int(g.get("priority", str(class_priority[g.attrib["class"]])))
        assert eff_priority == 1, f"Sole geom {g.get('name')} has effective priority {eff_priority} != 1"

    # Real MuJoCo contact-priority physics check: strip visual meshes (preserving all collision geoms
    # & defaults verbatim), add the default priority=0 friction=1.0 floor, lower sole friction to 0.35,
    # and verify every active sole-floor contact (including foot_capsule geoms) obeys mu == 0.35!
    tree_copy = ET.parse(xml_path).getroot()
    for asset in list(tree_copy.findall("asset")):
        for mesh in list(asset.findall("mesh")):
            asset.remove(mesh)
    for parent in tree_copy.iter():
        for child in list(parent):
            if child.tag == "geom" and child.get("class") == "visual":
                parent.remove(child)
    wb = tree_copy.find("worldbody")
    assert wb is not None
    ET.SubElement(wb, "geom", {"name": "floor", "type": "plane", "size": "0 0 0.05"})
    model = mujoco.MjModel.from_xml_string(ET.tostring(tree_copy, encoding="unicode"))
    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    assert int(model.geom_priority[floor_id]) == 0
    assert float(model.geom_friction[floor_id, 0]) == pytest.approx(1.0)
    sole_ids: set[int] = set()
    for g in sole_geoms:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g.attrib["name"])
        assert gid >= 0
        assert int(model.geom_priority[gid]) == 1
        model.geom_friction[gid, 0] = 0.35
        sole_ids.add(gid)
    data = mujoco.MjData(model)
    # Place pelvis slightly low so all coplanar sole spheres + capsules contact the floor cleanly.
    data.qpos[2] = 0.74
    data.qpos[3] = 1.0
    mujoco.mj_forward(model, data)
    capsule_contacts = 0
    for c_idx in range(data.ncon):
        con = data.contact[c_idx]
        g1, g2 = int(con.geom1), int(con.geom2)
        if floor_id in (g1, g2):
            other = g2 if g1 == floor_id else g1
            if other in sole_ids:
                assert float(con.friction[0]) == pytest.approx(0.35, abs=1e-6)
                other_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other) or ""
                if "_collision" in other_name:
                    capsule_contacts += 1
    assert capsule_contacts > 0, "Expected active foot_capsule contacts with floor at mu=0.35"

    # Verify ParitySlidingFriction samples one coherent bucket per environment broadcast across all geoms.
    num_envs = 16
    num_geoms = 22
    written: dict[str, torch.Tensor] = {}

    class _MockRobot:
        def bind_geom_friction_write(self, *, term_name: str):
            assert term_name == "flashmimic_friction_dr"
            defaults = torch.tensor([[0.6, 0.005, 0.0001]] * num_geoms, dtype=torch.float32)
            return list(range(num_geoms)), defaults

        def write_geom_friction_to_sim(self, values, *, geom_ids, env_ids, term_name: str):
            del geom_ids, env_ids, term_name
            written["values"] = values.clone()

    gen = torch.Generator(device="cpu").manual_seed(1234)
    mock_env = SimpleNamespace(
        num_envs=num_envs,
        device=torch.device("cpu"),
        scene={"robot": _MockRobot()},
        rng=SimpleNamespace(device=torch.device("cpu"), generator=gen),
    )
    cfg = SimpleNamespace(mode="startup", params={"sliding_range": [0.3, 1.6], "num_buckets": 64})
    term = ParitySlidingFriction(cfg, mock_env)
    term(mock_env)

    vals = written["values"]
    assert vals.shape == (num_envs, num_geoms, 3)
    # Every geom within each env shares the EXACT same sliding friction coefficient.
    per_env_first = vals[:, :1, 0].expand(num_envs, num_geoms)
    torch.testing.assert_close(vals[..., 0], per_env_first, atol=0.0, rtol=0.0)
    # Different envs sample across [0.3, 1.6].
    assert float(vals[..., 0].min()) >= 0.3 and float(vals[..., 0].max()) <= 1.6
    assert int(torch.unique(vals[:, 0, 0]).numel()) > 1
    # Torsional & rolling axes remain untouched.
    torch.testing.assert_close(vals[..., 1], torch.full((num_envs, num_geoms), 0.005))
    torch.testing.assert_close(vals[..., 2], torch.full((num_envs, num_geoms), 0.0001))


def test_materialize_friction_scene_accepts_explicit_friction(tmp_path: Path) -> None:
    mini_xml = tmp_path / "mini.xml"
    mini_xml.write_text(
        """<mujoco model="mini">
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" friction="0.6 0.005 0.0001"/>
    <body name="box" pos="0 0 0.5">
      <freejoint/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="box_col" type="sphere" size="0.1" priority="1" friction="0.6 0.005 0.0001"/>
    </body>
  </worldbody>
</mujoco>
""",
        encoding="utf-8",
    )
    out_xml = tmp_path / "mini_f1.xml"
    info = materialize_friction_scene(mini_xml, out_xml, friction=1.0)
    assert info["sliding_coefficient"] == 1.0
    assert out_xml.is_file()


# ---------------------------------------------------------------------------
# Fix 4: G1 Deploy Safety Chain (C++17 + Python contract + ONNX parity + Sim2Sim guard)
# ---------------------------------------------------------------------------

def test_cpp17_controller_core_and_motion_pack_audit_invariants(tmp_path: Path) -> None:
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("g++ not available on PATH")
    binary = tmp_path / "flashmimic_cpp_audit_test"
    cmd = [
        compiler,
        "-std=c++17",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{REPO_ROOT / 'deploy/unitree_rl_lab/include'}",
        str(REPO_ROOT / "deploy/unitree_rl_lab/tests/test_controller_core.cpp"),
        "-o",
        str(binary),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"C++17 compile failed:\n{res.stderr}"
    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"C++17 test failed:\n{run.stdout}\n{run.stderr}"
    assert "[PASS]" in run.stdout


def test_python_deploy_safety_defaults_disjoint_fault_and_onnx_all_outputs(tmp_path: Path) -> None:
    # 1. deploy.yaml default emits use_hw_88nm_hip_pitch_limit: True; opt-in flag flips it to False.
    run_doc = load_config("configs/flashmimic_w120.yaml")
    dec_cfg = ActionDecoderConfig.from_run_config(run_doc)
    yaml_default = _build_deploy_yaml(dec_cfg, run_doc)
    assert yaml_default["flashmimic_decoder"]["safety"]["use_hw_88nm_hip_pitch_limit"] is True
    yaml_139 = _build_deploy_yaml(dec_cfg, run_doc, hip_pitch_139nm=True)
    assert yaml_139["flashmimic_decoder"]["safety"]["use_hw_88nm_hip_pitch_limit"] is False

    # 2. ActionDecoderConfig defaults to 88 Nm hip-pitch limit; transient empty [pos] ∩ [tau] clamps
    #    to the safe position boundary with telemetry, while sustained empty intersections fault.
    assert ActionDecoderConfig().use_hw_88nm_hip_pitch_limit is True
    safe_dec = FlashMimicActionDecoder(
        ActionDecoderConfig(
            enable_joint_limit_clamp=True,
            joint_limit_margin_rad=0.02,
            enable_torque_guard=True,
            torque_guard_ratio=0.90,
        )
    )
    q_extreme = SONIC_DEFAULT_JOINT_POS_SDK.copy()
    q_extreme[5] = 0.24
    dq_extreme = np.zeros(29, dtype=np.float32)
    dq_extreme[5] = 50.0  # pushes q_tau_lo > joint_limit_high_sdk[5] - margin
    for step in range(1, safe_dec.cfg.max_consecutive_empty_intersection_steps + 1):
        res_empty = safe_dec.clamp_and_verify_target_sdk(
            q_extreme, current_joint_pos_sdk=q_extreme, current_joint_vel_sdk=dq_extreme
        )
        assert res_empty.ok is True
        assert res_empty.empty_intersection_clamped is True
        assert res_empty.empty_intersection_joints == (5,)
        assert res_empty.consecutive_empty_intersection_steps == step
    res_disjoint = safe_dec.clamp_and_verify_target_sdk(
        q_extreme, current_joint_pos_sdk=q_extreme, current_joint_vel_sdk=dq_extreme
    )
    assert res_disjoint.ok is False and res_disjoint.finite_ok is True and res_disjoint.fault_joint == 5
    with pytest.raises(ValueError, match="safety fault on joint 5"):
        safe_dec.decode(
            np.ones(29, dtype=np.float32),
            ref_joint_pos_policy=np.zeros(29, dtype=np.float32),
            current_joint_pos_sdk=q_extreme,
            current_joint_vel_sdk=dq_extreme,
        )

    # 3. Motion pack codec rejects 0-frame and NaN packs.
    zero_bin = tmp_path / "zero.bin"
    zero_bin.write_bytes(
        FBM1_HEADER_STRUCT.pack(
            FBM1_MAGIC, FBM1_VERSION, 0, SONIC_ACTION_DIM, SUPERMIMIC_GOAL_DIM,
            FBM1_RECORD_FLOATS, 50.0, 50, 0b11, 0, 0, 0, 0, 0, 0, 0
        )
    )
    with pytest.raises(ValueError, match="zero frames"):
        read_motion_pack_bin(zero_bin)
    with pytest.raises(ValueError, match="num_frames > 0"):
        write_motion_pack_bin(
            tmp_path / "empty.bin",
            q_ref_policy=np.zeros((0, 29), dtype=np.float32),
            dq_ref_policy=np.zeros((0, 29), dtype=np.float32),
            root_quat_ref_wxyz=np.zeros((0, 4), dtype=np.float32),
            goal_vec=np.zeros((0, 730), dtype=np.float32),
        )

    # 4. _verify_onnx_parity inspects ALL ONNX outputs (not only 'actions').
    class _DualOut(nn.Module):
        def __init__(self, secondary_bias: float) -> None:
            super().__init__()
            self.register_buffer("bias", torch.tensor(secondary_bias, dtype=torch.float32))

        def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            actions = torch.tanh(obs[:, :29])
            secondary = obs[:, :29] + self.bias
            return actions, secondary

    good_mod = _DualOut(0.0).eval()
    bad_mod = _DualOut(0.1).eval()  # matches 'actions' bit-for-bit, differs by 0.1 on 'secondary'!
    onnx_path = tmp_path / "dual.onnx"
    _export_onnx_static(
        good_mod,
        torch.zeros((1, ACTOR_OBS_DIM), dtype=torch.float32),
        onnx_path,
        input_names=["obs"],
        output_names=["actions", "secondary"],
        opset=17,
    )
    parity_fail = _verify_onnx_parity(bad_mod, onnx_path, num_samples=4, multi_output=True)
    assert parity_fail["max_abs_err"]["actions"] < 1e-6
    assert parity_fail["max_abs_err"]["secondary"] > 0.05
    assert parity_fail["gate1_random_pass"] is False

    # Non-finite secondary output must raise RuntimeError immediately.
    nan_mod = _DualOut(float("nan")).eval()
    with pytest.raises(RuntimeError, match="non-finite"):
        _verify_onnx_parity(nan_mod, onnx_path, num_samples=2, multi_output=True)

    # 5. sim2sim_mujoco safety-guard loader runs cleanly in an isolated zero-trust subprocess (no torch/unilab).
    dep_yaml = tmp_path / "deploy.yaml"
    dep_yaml.write_text(yaml.safe_dump(yaml_default, sort_keys=False), encoding="utf-8")
    probe = (
        f"import sys; from pathlib import Path; sys.path.insert(0, {str(DEPLOY_DIR)!r}); "
        "import sim2sim_mujoco as s; "
        f"p = Path({str(dep_yaml)!r}); "
        "raw_cfg, _, _, _ = s._load_decoder_from_deploy_yaml(p, enable_safety_guards=False); "
        "guard_cfg, _, _, _ = s._load_decoder_from_deploy_yaml(p, enable_safety_guards=True); "
        "mk_cfg = s.make_guarded_decoder_config(raw_cfg, deploy_yaml=p); "
        "assert raw_cfg.enable_joint_limit_clamp is False and raw_cfg.enable_torque_guard is False; "
        "assert guard_cfg.enable_joint_limit_clamp is True and guard_cfg.enable_torque_guard is True; "
        "assert guard_cfg.use_hw_88nm_hip_pitch_limit is True; "
        "assert mk_cfg.enable_joint_limit_clamp is True and mk_cfg.enable_torque_guard is True; "
        "assert mk_cfg.use_hw_88nm_hip_pitch_limit is True; "
        "print('SIM2SIM_GUARD_OK')"
    )
    sub = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert sub.returncode == 0, f"Zero-trust sim2sim_mujoco guard probe failed:\n{sub.stderr}"
    assert "SIM2SIM_GUARD_OK" in sub.stdout

    # 6. export_motion_pack cosine lead-in formula guarantees peak velocity <= 0.8 rad/s.
    max_dq = 2.2
    fps = 50.0
    lead_in_frames = max(50, math.ceil((math.pi * max_dq) / (2.0 * 0.8) * fps))
    peak_vel = (math.pi * max_dq) / (2.0 * (lead_in_frames / fps))
    assert lead_in_frames == 216
    assert peak_vel <= 0.8 + 1e-9

    assert SONIC_JOINT_LIMIT_LOW_SDK.shape == (29,) and SONIC_JOINT_LIMIT_HIGH_SDK.shape == (29,)
    assert G1_HW_TORQUE_LIMIT_SDK[0] == 88.0 and G1_HW_TORQUE_LIMIT_SDK[6] == 88.0


# ---------------------------------------------------------------------------
# Fix 5: SWA Hyperspherical Re-Projection, Checkpoint Labeling, StepGraph NaN
# ---------------------------------------------------------------------------

def test_swa_hyperspherical_reprojection_and_checkpoint_labels_and_obs_norm(tmp_path: Path) -> None:
    torch.manual_seed(11)
    a1 = build_resrms_actor(
        obs_dim=96, action_dim=12, device="cpu", goal_dim=32, hidden_dim=64, num_blocks=2, hyperspherical_norm=True
    )
    torch.manual_seed(29)
    a2 = build_resrms_actor(
        obs_dim=96, action_dim=12, device="cpu", goal_dim=32, hidden_dim=64, num_blocks=2, hyperspherical_norm=True
    )

    # Raw arithmetic average without re-projection shrinks UnitLinear row norms strictly < 1.0.
    unproj = average_actor_states_swa([a1.state_dict(), a2.state_dict()], reproject_hyperspherical=False)
    unproj_norms = torch.linalg.vector_norm(unproj["in_proj.w.weight"], ord=2, dim=-1)
    assert float(unproj_norms.mean()) < 0.85

    # Default SWA re-projects all UnitLinear rows back onto unit sphere (both without & with actor template).
    for swa_sd in (
        average_actor_states_swa([a1.state_dict(), a2.state_dict()]),
        average_actor_states_swa([a1.state_dict(), a2.state_dict()], actor=a1),
    ):
        unit_keys = [k for k in swa_sd if k.endswith(".w.weight")]
        assert len(unit_keys) > 0
        for key in unit_keys:
            norms = torch.linalg.vector_norm(swa_sd[key], ord=2, dim=-1)
            torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-5, rtol=0.0)

    # export_actor_pack must label raw actor "raw" (NEVER "ema") when EMA is absent,
    # and fail loudly when obs_normalization=True but obs_normalizer stats are missing.
    obs_norm_sd = {
        "_mean": torch.zeros(1, 96, dtype=torch.float32),
        "_std": torch.ones(1, 96, dtype=torch.float32),
        "count": torch.tensor(100, dtype=torch.int64),
    }
    semantics = {
        "builder": "flashmimic.algorithms.actors:build_resrms_actor",
        "kwargs": {"goal_dim": 32, "hidden_dim": 64, "num_blocks": 2, "hyperspherical_norm": True},
        "obs_dim": 96,
        "action_dim": 12,
    }
    raw_ckpt = tmp_path / "raw_learner.pt"
    torch.save(
        {
            "actor": a1.state_dict(),
            "critic": {},
            "obs_normalizer": obs_norm_sd,
            "actor_semantics": semantics,
            "update_count": 500,
        },
        raw_ckpt,
    )
    out_raw_pack = tmp_path / "exported_raw.pt"
    info = export_actor_pack(raw_ckpt, out_raw_pack)
    assert info["method"] == "raw"
    loaded_raw = load_actor_checkpoint(out_raw_pack, device="cpu")
    assert loaded_raw.metadata["method"] == "raw"

    # Missing obs_normalizer when obs_normalization=True must fail loudly in both load and export!
    missing_norm_ckpt = tmp_path / "missing_norm.pt"
    torch.save(
        {
            "actor": a1.state_dict(),
            "critic": {},
            "actor_semantics": semantics,
            "update_count": 500,
        },
        missing_norm_ckpt,
    )
    with pytest.raises(ValueError, match="obs_normalizer"):
        load_actor_checkpoint(missing_norm_ckpt, device="cpu")
    with pytest.raises(ValueError, match="obs_normalizer"):
        export_actor_pack(missing_norm_ckpt, tmp_path / "should_fail.pt")


def test_step_graph_single_sided_nan_rejection_and_read_boundary_recapture() -> None:
    # Single-sided NaN in either argument must return +inf so diff > tol NEVER silently passes!
    finite = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    with_nan = torch.tensor([1.0, float("nan"), 3.0], dtype=torch.float32)
    with_inf = torch.tensor([1.0, float("inf"), 3.0], dtype=torch.float32)

    assert math.isinf(_max_abs_diff(with_nan, finite)) and _max_abs_diff(with_nan, finite) > 0.0
    assert math.isinf(_max_abs_diff(finite, with_nan)) and _max_abs_diff(finite, with_nan) > 0.0
    assert math.isinf(_max_abs_diff(with_nan, with_nan))
    assert math.isinf(_max_abs_diff(with_inf, with_inf))
    assert _max_abs_diff(finite, finite) == 0.0

    # Verify ReadBoundaryGraph resets first_replay=True and invokes _shadow_refresh on recapture.
    num_envs = 2
    body_names = ("pelvis", "torso_link")
    qpos = torch.zeros((num_envs, 7), dtype=torch.float32)
    qvel = torch.zeros((num_envs, 6), dtype=torch.float32)
    sens = torch.zeros((num_envs, 26), dtype=torch.float32)
    buffers = {
        "body_pos_w": torch.empty((num_envs, 6), dtype=torch.float32),
        "body_quat_w": torch.empty((num_envs, 8), dtype=torch.float32),
        "body_lin_vel_w": torch.empty((num_envs, 6), dtype=torch.float32),
        "body_ang_vel_w": torch.empty((num_envs, 6), dtype=torch.float32),
    }

    class _MockBackend:
        backend_type = "mjwarp"

        def __init__(self) -> None:
            self._num_envs = num_envs
            self._mujoco_warp = object()
            self._tracked_body_names = body_names
            self._tracked_sensor_slots = {
                "track_pos_w": (0, 6),
                "track_quat_w": (6, 8),
                "track_linvel_w": (14, 6),
                "track_angvel_w": (20, 6),
            }
            self._host_cache_stale = False
            self._tracked_body_state_dirty = False
            self._authored_sensor_state_dirty = False
            self._contact_record_frozen = False
            self._mocap_tensor_pending = False
            self._sens = sens

        def _stable_tensor_field_view(self, name: str) -> torch.Tensor:
            return {"qpos": qpos, "qvel": qvel, "sensordata": self._sens}[name]

    backend = _MockBackend()
    rp = SimpleNamespace(
        _host_plan_value=None,
        _body_pair_contact_names=(),
        _packet_sensor_owners={},
        _site_names={},
        _packet_body_blocks=True,
        _packet_names=("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"),
        _packet_body_axes={
            k: tuple(f"robot/{b}" for b in body_names)
            for k in ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
        },
        _body_packet_buffers=buffers,
        _packet={},
        _aggregate_body_views={},
        _refreshed=False,
        _contact_reads_ready=False,
    )
    env = SimpleNamespace(
        device=torch.device("cpu"),
        backend=backend,
        scene=SimpleNamespace(read_plan=rp),
        event_manager=None,
    )
    graph = ReadBoundaryGraph(env, capture_stream=None, shadow=False, warmup=0)  # type: ignore[arg-type]
    shadow_calls: list[bool] = []
    capture_calls = 0

    def _fake_capture_warp() -> None:
        nonlocal capture_calls
        capture_calls += 1
        graph._warp_graph = object()
        graph.stats.captures += 1

    graph._capture_warp_kinematics = _fake_capture_warp  # type: ignore[method-assign]
    graph._capture_gather_if_needed = lambda: None  # type: ignore[method-assign]
    graph._shadow_refresh = lambda *, run_kinematics: shadow_calls.append(run_kinematics)  # type: ignore[method-assign]

    # First call captures & runs first-replay shadow verification.
    assert graph.refresh_read_boundary() is True
    assert capture_calls == 1 and len(shadow_calls) == 1

    # Simulate upstream pointer relocation -> must recapture AND run shadow verification again!
    backend._sens = torch.zeros((num_envs, 26), dtype=torch.float32)
    assert graph.refresh_read_boundary() is True
    assert graph.stats.recaptures == 1
    assert capture_calls == 2
    assert len(shadow_calls) == 2, "Recaptured ReadBoundaryGraph must run first-replay shadow verification!"
