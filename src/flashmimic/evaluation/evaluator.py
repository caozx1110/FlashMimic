"""Unified FlashMimic motion-tracking evaluation harness (Strict & SuperMimic + GMT metrics)."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict
from unilab.base.config_adapter import EnvConfigAdapter, create_env
from unilab.base.process_device import configure_backend_process_device
from unilab.utils.math import quat_apply_inverse

from flashmimic.algorithms.checkpoint import load_actor_checkpoint
from flashmimic.assets.scene import SCENE_URI_ALIASES, materialize_scene
from flashmimic.evaluation.cohorts import prepare_evaluation_cohorts
from flashmimic.evaluation.gmt_metrics import (
    BODY_NAMES,
    GMTAccumulator,
    quat_wxyz_to_mat,
    write_csv,
)
from flashmimic.evaluation.protocols import (
    configure_supermimic,
    disable_training_terms,
    materialize_friction_scene,
)
from flashmimic.registration import ensure_registered
from flashmimic.runtime import apply_runtime_config
from flashmimic.utils import atomic_json, sha256_file

GEOMETRY_METRICS = (
    "root_pos_m",
    "root_ori_rad",
    "body_global_m",
    "body_local_m",
    "joint_mae_rad",
    "feet_global_m",
    "wrists_global_m",
)


def _geometry_errors(ref_pos, ref_quat, ref_joint, command) -> torch.Tensor:
    actual_pos, actual_quat = command.robot_body_pos_w, command.robot_body_quat_w
    anchor = command.anchor_body_idx
    local_ref = quat_apply_inverse(ref_quat[:, anchor, None], ref_pos - ref_pos[:, anchor, None])
    local_actual = quat_apply_inverse(
        actual_quat[:, anchor, None], actual_pos - actual_pos[:, anchor, None]
    )
    dot = (ref_quat[:, anchor] * actual_quat[:, anchor]).sum(-1).abs()
    dot = dot / (ref_quat[:, anchor].norm(dim=-1) * actual_quat[:, anchor].norm(dim=-1)).clamp_min(1e-8)
    distance = (ref_pos - actual_pos).norm(dim=-1)
    names = list(command.cfg.body_names)
    feet = [names.index(n) for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
    wrists = [names.index(n) for n in ("left_wrist_yaw_link", "right_wrist_yaw_link")]
    return torch.stack(
        (
            distance[:, anchor],
            2 * dot.clamp(0.0, 1.0).acos(),
            distance.mean(1),
            (local_ref - local_actual).norm(dim=-1).mean(1),
            (ref_joint - command.robot_joint_pos).abs().mean(1),
            distance[:, feet].mean(1),
            distance[:, wrists].mean(1),
        ),
        dim=1,
    )


def evaluate_policy(
    *,
    checkpoint_path: Path | str,
    manifest_path: Path | str,
    output_dir: Path | str,
    config_path: Path | str | None = None,
    protocol: str = "supermimic",
    clip_indices: Sequence[int] | None = None,
    max_clips: int | None = None,
    max_steps: int | None = None,
    seed: int = 7,
    ema_half_life: float | None = None,
    mesh_dir: Path | str | None = None,
    materialize_selected: bool = False,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Evaluate a FlashMimic policy checkpoint on a motion manifest and compute GMT metrics.

    Supports both newly trained FlashMimic checkpoints and portable actor packs.
    """
    if protocol not in ("supermimic", "strict"):
        raise ValueError(f"Unsupported evaluation protocol {protocol!r}; expected 'supermimic' or 'strict'")

    apply_runtime_config(mode="eval", warn_mps=False)
    if mesh_dir is not None:
        os.environ["FLASHMIMIC_G1_MESH_DIR"] = str(Path(mesh_dir).expanduser().resolve())

    manifest_file = Path(manifest_path).expanduser().resolve(strict=True)
    manifest_doc = json.loads(manifest_file.read_text(encoding="utf-8"))
    clips_list = manifest_doc.get("clips") or []
    total_clips = len(clips_list)
    if total_clips == 0:
        raise ValueError(f"Manifest contains zero clips: {manifest_file}")

    if clip_indices is not None:
        selected_indices = [int(i) for i in clip_indices]
    else:
        limit = total_clips if max_clips is None else min(int(max_clips), total_clips)
        selected_indices = list(range(limit))

    if not selected_indices or len(set(selected_indices)) != len(selected_indices):
        raise ValueError("Evaluation requires non-empty distinct clip indices")
    if any(i < 0 or i >= total_clips for i in selected_indices):
        raise ValueError(f"clip_indices out of range [0, {total_clips})")

    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()

    torch.set_num_threads(2)
    torch.manual_seed(int(seed))
    ensure_registered()

    dev = torch.device(device)
    if dev.type == "cuda":
        configure_backend_process_device("mjwarp", str(dev))

    restored = load_actor_checkpoint(
        checkpoint_path,
        config_path=config_path,
        device=dev,
        ema_half_life=ema_half_life,
    )
    cfg = OmegaConf.create(restored.config)

    motion_manifest = manifest_file
    motion_clip_indices = selected_indices
    if materialize_selected:
        cohort_dir = out / "selected-clips"
        cohort = prepare_evaluation_cohorts(
            manifest_file,
            cohort_dir,
            batch_size=len(selected_indices),
            global_clip_indices=selected_indices,
        )
        batch = cohort["batches"][0]
        motion_manifest = cohort_dir / batch["manifest"]
        motion_clip_indices = list(batch["local_clip_indices"])

    n = len(selected_indices)
    with open_dict(cfg):
        disable_training_terms(cfg)
        cfg.algo.num_envs = n
        cfg.env.seed = int(seed)
        cfg.env.autoreset_cuda_graph = False
        cfg.env.commands.motion.params.motion_file = str(motion_manifest)
        cfg.env.commands.motion.params.motion_rank = 0
        cfg.env.commands.motion.params.motion_world_size = 1
        cfg.env.commands.motion.params.motion_shard_clips = False
        cfg.env.commands.motion.params.global_mmap_sidecar = None
        cfg.env.commands.motion.params.global_mmap_trusted_receipt = None
        cfg.env.commands.motion.params.evaluation_clip_indices = motion_clip_indices
        cfg.env.commands.motion.params.tokenizer_enable_corruption = False
        cfg.env.commands.motion.params.load_smpl_tables = False
        if protocol == "supermimic":
            configure_supermimic(cfg)

    OmegaConf.resolve(cfg)
    override = EnvConfigAdapter(cfg, root_dir=Path.cwd()).build_task_env_cfg_override()

    scene_file = str(override["scene"]["model_file"])
    if scene_file in SCENE_URI_ALIASES:
        scene_file = str(materialize_scene(cache_root=out / "scene-cache", mesh_dir=mesh_dir))
    if protocol == "supermimic":
        friction_scene = out / "scene-supermimic.xml"
        if friction_scene.exists():
            friction_scene.unlink()
        physics = materialize_friction_scene(scene_file, friction_scene)
        override["scene"]["model_file"] = physics["materialized"]["path"]
    else:
        override["scene"]["model_file"] = scene_file

    env = create_env(cfg, num_envs=n, env_cfg_override=override)
    try:
        env.set_autoreset(False)
        command = env.command_manager.get_term("motion")
        batch_seed = int(seed) * 100000
        if env.state is None:
            env.init_state()
        env.reset(seed=batch_seed)

        body_names = list(command.cfg.body_names)
        if tuple(body_names) != BODY_NAMES:
            body_perm = torch.tensor(
                [body_names.index(b) for b in BODY_NAMES], dtype=torch.long, device=env.device
            )
        else:
            body_perm = None

        def _ordered_bodies(pos: torch.Tensor, quat: torch.Tensor):
            if body_perm is not None:
                pos = pos.index_select(1, body_perm)
                quat = quat.index_select(1, body_perm)
            return pos, quat_wxyz_to_mat(quat)

        clip_ids_t = torch.arange(n, dtype=torch.long, device=env.device)
        gmt = GMTAccumulator(n, env.device)
        sim_p0, sim_R0 = _ordered_bodies(command.robot_body_pos_w, command.robot_body_quat_w)
        ref_p0, ref_R0 = _ordered_bodies(command.body_pos_w, command.body_quat_w)
        gmt.start(clip_ids_t, sim_p0, sim_R0, ref_p0, ref_R0)

        active = torch.ones(n, device=env.device, dtype=torch.bool)
        steps = torch.zeros(n, device=env.device, dtype=torch.int64)
        returns = torch.zeros(n, device=env.device, dtype=torch.float64)
        errors = torch.zeros((n, len(GEOMETRY_METRICS)), device=env.device, dtype=torch.float64)
        terminated = torch.zeros_like(active)
        truncated = torch.zeros_like(active)

        clip_lengths = command.motion.clip_lengths[motion_clip_indices]
        total_steps = int(clip_lengths.max()) + 1 if max_steps is None else int(max_steps)

        tick = -1
        for tick in range(total_steps):
            ref_pos = command.body_pos_w.clone()
            ref_quat = command.body_quat_w.clone()
            ref_joint = command.joint_pos.clone()

            action = restored.deterministic_action(env.state.obs["obs"])
            action = action.masked_fill(~active[:, None], 0.0)
            env.seed(batch_seed * 100000 + tick + 1)
            state = env.step(action.contiguous())

            # Update GMT metrics on active lanes against the pre-step reference frame.
            active_rows = active.nonzero(as_tuple=False).flatten()
            if active_rows.numel() > 0:
                sim_p, sim_R = _ordered_bodies(
                    command.robot_body_pos_w[active_rows], command.robot_body_quat_w[active_rows]
                )
                ref_p, ref_R = _ordered_bodies(ref_pos[active_rows], ref_quat[active_rows])
                gmt.update(active_rows, sim_p, sim_R, ref_p, ref_R)

            err = _geometry_errors(ref_pos, ref_quat, ref_joint, command)
            if not bool(torch.isfinite(err[active]).all() & torch.isfinite(state.reward[active]).all()):
                raise FloatingPointError("Non-finite geometry error or reward during evaluation")

            returns[active] += state.reward[active].double()
            errors[active] += err[active].double()
            steps[active] += 1

            ended = active & (state.terminated | state.truncated)
            terminated[ended] = state.terminated[ended]
            truncated[ended] = state.truncated[ended]
            active &= ~ended
            if not bool(active.any()):
                break

            done = state.terminated | state.truncated
            if bool(done.any()):
                env.reset(env_ids=done.nonzero(as_tuple=False).flatten())

        per_clip_gmt = gmt.per_clip()
        clip_names = [
            str(clips_list[idx].get("id", f"clip_{idx:06d}")) for idx in selected_indices
        ]
        native_success = (truncated & ~terminated).cpu().numpy()
        unified_success = ~per_clip_gmt["failed_unified"].astype(bool)

        write_csv(
            out / "per_clip.csv",
            clip_names,
            per_clip_gmt,
            extra={
                "clip_index": np.asarray(selected_indices, dtype=np.int64),
                "native_success": native_success.astype(np.int64),
                "unified_success": unified_success.astype(np.int64),
                "return": returns.cpu().numpy(),
            },
        )
        np.savez_compressed(
            out / "clips.npz",
            clip_indices=np.asarray(selected_indices, dtype=np.int64),
            clip_lengths=np.asarray(clip_lengths, dtype=np.int64),
            steps=steps.cpu().numpy(),
            returns=returns.cpu().numpy(),
            errors_sum=errors.cpu().numpy(),
            terminated=terminated.cpu().numpy(),
            truncated=truncated.cpu().numpy(),
            metric_names=np.asarray(GEOMETRY_METRICS),
        )

        geom_means = (errors / steps.clamp_min(1)[:, None]).mean(0).tolist()
        summary = {
            "schema": "flashmimic.evaluation.v1",
            "protocol": protocol,
            "checkpoint": restored.metadata,
            "manifest": str(manifest_file),
            "manifest_sha256": sha256_file(manifest_file),
            "num_clips": n,
            "clip_indices": selected_indices,
            "max_steps": max_steps,
            "control_steps": tick + 1,
            "elapsed_seconds": round(time.monotonic() - start, 3),
            "native_success_count": int(native_success.sum()),
            "native_success_pct": round(float(native_success.mean() * 100.0), 4),
            "unified_success_count": int(unified_success.sum()),
            "unified_success_pct": round(float(unified_success.mean() * 100.0), 4),
            "return_mean": round(float(returns.mean().item()), 6),
            "gmt_metrics": {
                "mpjpe_l_mm": round(float(per_clip_gmt["mpjpe_l_mm"].mean()), 4),
                "mpjpe_g_mm": round(float(per_clip_gmt["mpjpe_g_mm"].mean()), 4),
                "fm_mpjpe_mm": round(float(per_clip_gmt["fm_mpjpe_mm"].mean()), 4),
                "pck50_pct": round(float(per_clip_gmt["pck50_pct"].mean()), 4),
                "bodyori_deg": round(float(per_clip_gmt["bodyori_deg"].mean()), 4),
                "root_drift_mean_mm": round(float(per_clip_gmt["root_drift_mean_mm"].mean()), 4),
                "wrist_pos_mm": round(float(per_clip_gmt["wrist_pos_mm"].mean()), 4),
                "ankle_pos_mm": round(float(per_clip_gmt["ankle_pos_mm"].mean()), 4),
                "evel_mm_per_frame": round(float(per_clip_gmt["evel_mm_per_frame"].mean()), 4),
                "eacc_mm_per_frame2": round(float(per_clip_gmt["eacc_mm_per_frame2"].mean()), 4),
            },
            "geometry_clip_mean": dict(zip(GEOMETRY_METRICS, geom_means, strict=True)),
        }
        atomic_json(out / "summary.json", summary)
        return summary
    finally:
        env.close()


__all__ = ["GEOMETRY_METRICS", "evaluate_policy"]
