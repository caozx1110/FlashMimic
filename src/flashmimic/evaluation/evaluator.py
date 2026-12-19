"""Unified FlashMimic motion-tracking evaluation harness (Strict & SuperMimic + GMT metrics)."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Sequence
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
    STRICT_TERMINATION_NAMES,
    TERMINATION_NAMES,
    configure_strict,
    configure_supermimic,
    disable_training_terms,
    materialize_friction_scene,
    strict_failure_terms,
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


def _validate_max_steps(max_steps: int | None) -> int | None:
    if max_steps is None:
        return None
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps <= 0:
        raise ValueError(f"max_steps must be a positive integer when provided, got {max_steps!r}")
    return int(max_steps)


def run_evaluation_rollout(
    *,
    env: Any,
    command: Any,
    policy_fn: Callable[[torch.Tensor], torch.Tensor],
    protocol: str,
    selected_indices: Sequence[int],
    motion_clip_indices: Sequence[int],
    clip_names: Sequence[str],
    output_dir: Path | str,
    seed: int = 7,
    max_steps: int | None = None,
    protocol_metadata: dict[str, Any] | None = None,
    checkpoint_metadata: dict[str, Any] | None = None,
    manifest_file: Path | str | None = None,
    manifest_sha256: str | None = None,
    start_monotonic: float | None = None,
) -> dict[str, Any]:
    """Execute a post-step same-frame aligned evaluation rollout and write summary/CSV/NPZ.

    Alignment contract:
      - At reset (``k = 0``), ``gmt.start`` initializes finite-difference velocity/acceleration
        tracking using frame 0 poses.
      - On each step ``k = 1..L-1`` (``tick = k - 1``), ``env.step(action)`` advances physics
        to ``sim(k)`` and advances ``command.time_steps`` to ``start + k`` (``ref(k)``).
      - Post-step alignment ``command.time_steps == start + k`` is verified explicitly on all
        active lanes before calling ``gmt.update`` and strict failure checks.
      - Clips that fail unified tracking freeze immediately on their failure frame; clips that
        neither terminate nor reach clip end before ``max_steps`` are marked ``unresolved`` and
        never counted as ``unified_success`` or ``native_success``.
    """
    if protocol not in ("supermimic", "strict"):
        raise ValueError(f"Unsupported evaluation protocol {protocol!r}; expected 'supermimic' or 'strict'")
    validated_max_steps = _validate_max_steps(max_steps)

    selected = [int(i) for i in selected_indices]
    motion_indices = [int(i) for i in motion_clip_indices]
    names_list = [str(name) for name in clip_names]
    n = len(selected)
    if n == 0 or len(motion_indices) != n or len(names_list) != n:
        raise ValueError("selected_indices, motion_clip_indices, and clip_names must share non-empty length")

    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic() if start_monotonic is None else float(start_monotonic)

    env.set_autoreset(False)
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

    start_frames = command.time_steps.clone().to(device=env.device, dtype=torch.int64)
    clip_lengths_arr = np.asarray(command.motion.clip_lengths[motion_indices], dtype=np.int64)
    clip_lengths_t = torch.as_tensor(clip_lengths_arr, device=env.device, dtype=torch.int64)
    clip_ends = start_frames + (clip_lengths_t - 1).clamp_min(0)

    clip_ids_t = torch.arange(n, dtype=torch.long, device=env.device)
    gmt = GMTAccumulator(n, env.device)
    sim_p0, sim_R0 = _ordered_bodies(command.robot_body_pos_w, command.robot_body_quat_w)
    ref_p0, ref_R0 = _ordered_bodies(command.body_pos_w, command.body_quat_w)
    gmt.start(clip_ids_t, sim_p0, sim_R0, ref_p0, ref_R0)

    reached_end = clip_lengths_t <= 1
    active = ~reached_end
    steps = torch.zeros(n, device=env.device, dtype=torch.int64)
    returns = torch.zeros(n, device=env.device, dtype=torch.float64)
    errors = torch.zeros((n, len(GEOMETRY_METRICS)), device=env.device, dtype=torch.float64)
    terminated = torch.zeros(n, device=env.device, dtype=torch.bool)
    truncated = reached_end.clone()
    failed_strict = torch.zeros(n, device=env.device, dtype=torch.bool)
    failed_native = torch.zeros(n, device=env.device, dtype=torch.bool)
    native_fail_frame = torch.full((n,), -1, device=env.device, dtype=torch.int64)

    max_clip_transitions = int((clip_lengths_t - 1).clamp_min(0).max().item())
    total_steps = max_clip_transitions if validated_max_steps is None else validated_max_steps

    control_steps = 0
    for tick in range(total_steps):
        if not bool(active.any()):
            break
        k = tick + 1

        action = policy_fn(env.state.obs["obs"])
        action = action.masked_fill(~active[:, None], 0.0)
        env.seed(batch_seed * 100000 + k)
        state = env.step(action.contiguous())
        control_steps = k

        active_rows = active.nonzero(as_tuple=False).flatten()
        if active_rows.numel() > 0:
            expected_steps = start_frames[active_rows] + k
            actual_steps = command.time_steps[active_rows].to(device=env.device, dtype=torch.int64)
            if not bool(torch.equal(actual_steps, expected_steps)):
                raise RuntimeError(
                    f"Post-step temporal alignment mismatch at step k={k}: "
                    f"expected command.time_steps={expected_steps.tolist()}, got {actual_steps.tolist()}"
                )

            # Pair post-step robot poses sim(k) with post-step reference poses ref(k).
            ref_pos_post = command.body_pos_w
            ref_quat_post = command.body_quat_w
            ref_joint_post = command.joint_pos
            sim_p, sim_R = _ordered_bodies(
                command.robot_body_pos_w[active_rows], command.robot_body_quat_w[active_rows]
            )
            ref_p, ref_R = _ordered_bodies(ref_pos_post[active_rows], ref_quat_post[active_rows])
            failed_u_rows = gmt.update(active_rows, sim_p, sim_R, ref_p, ref_R)

            if protocol == "strict":
                rel_pos = getattr(command, "body_pos_relative_w", None)
                if rel_pos is not None:
                    rel_pos_rows = rel_pos[active_rows]
                    if body_perm is not None:
                        rel_pos_rows = rel_pos_rows.index_select(1, body_perm)
                else:
                    rel_pos_rows = None
                running_z = getattr(command, "running_ref_root_height", None)
                ref_root_z_rows = running_z[active_rows] if running_z is not None else None
                strict_terms = strict_failure_terms(
                    sim_p,
                    sim_R,
                    ref_p,
                    ref_R,
                    ref_body_pos_relative_w=rel_pos_rows,
                    ref_root_z=ref_root_z_rows,
                )
                failed_s_rows = (
                    strict_terms["anchor_pos"]
                    | strict_terms["anchor_ori"]
                    | strict_terms["ee_body_pos"]
                    | strict_terms["foot_pos_xyz"]
                )
            else:
                failed_s_rows = torch.zeros_like(failed_u_rows)

            failed_native_rows = failed_s_rows | failed_u_rows
            failed_strict[active_rows] |= failed_s_rows
            new_native = failed_native_rows & ~failed_native[active_rows]
            if bool(new_native.any()):
                native_fail_frame[active_rows[new_native]] = k
            failed_native[active_rows] |= failed_native_rows

            err = _geometry_errors(ref_pos_post, ref_quat_post, ref_joint_post, command)
            if not bool(torch.isfinite(err[active]).all() & torch.isfinite(state.reward[active]).all()):
                raise FloatingPointError("Non-finite geometry error or reward during evaluation")

            returns[active] += state.reward[active].double()
            errors[active] += err[active].double()
            steps[active] += 1

            at_clip_end_rows = actual_steps >= clip_ends[active_rows]
            reached_end[active_rows] |= at_clip_end_rows
            terminated[active_rows[failed_u_rows]] = True
            truncated[active_rows[at_clip_end_rows & ~failed_u_rows]] = True
            ended_rows = active_rows[failed_u_rows | at_clip_end_rows]
            active[ended_rows] = False

        if not bool(active.any()):
            break

        done = state.terminated | state.truncated
        if bool(done.any()):
            env.reset(env_ids=done.nonzero(as_tuple=False).flatten())

    per_clip_gmt = gmt.per_clip()
    failed_unified_np = per_clip_gmt["failed_unified"].astype(bool)
    failed_strict_np = failed_strict.cpu().numpy().astype(bool)
    failed_native_np = failed_strict_np | failed_unified_np
    reached_end_np = reached_end.cpu().numpy().astype(bool)
    unresolved_np = ~(reached_end_np | failed_unified_np)
    unified_success = reached_end_np & ~failed_unified_np
    native_success = reached_end_np & ~failed_native_np

    if bool((native_success & ~unified_success).any()):
        raise RuntimeError("Invariant violation: native_success must be a subset of unified_success")
    if bool((unresolved_np & (unified_success | native_success)).any()):
        raise RuntimeError("Invariant violation: unresolved clips must never be counted as success")

    formal_complete = not bool(unresolved_np.any())
    gmt_macro = gmt.macro_summary(per_clip_gmt)
    gmt_micro = gmt.micro_summary()

    write_csv(
        out / "per_clip.csv",
        names_list,
        per_clip_gmt,
        extra={
            "clip_index": np.asarray(selected, dtype=np.int64),
            "clip_length": clip_lengths_arr,
            "reached_end": reached_end_np.astype(np.int64),
            "unresolved": unresolved_np.astype(np.int64),
            "failed_strict": failed_strict_np.astype(np.int64),
            "failed_native": failed_native_np.astype(np.int64),
            "native_fail_frame": native_fail_frame.cpu().numpy(),
            "native_success": native_success.astype(np.int64),
            "unified_success": unified_success.astype(np.int64),
            "return": returns.cpu().numpy(),
        },
    )
    np.savez_compressed(
        out / "clips.npz",
        clip_indices=np.asarray(selected, dtype=np.int64),
        clip_lengths=clip_lengths_arr,
        steps=steps.cpu().numpy(),
        returns=returns.cpu().numpy(),
        errors_sum=errors.cpu().numpy(),
        terminated=terminated.cpu().numpy(),
        truncated=truncated.cpu().numpy(),
        reached_end=reached_end_np,
        unresolved=unresolved_np,
        failed_unified=failed_unified_np,
        failed_strict=failed_strict_np,
        failed_native=failed_native_np,
        native_fail_frame=native_fail_frame.cpu().numpy(),
        native_success=native_success,
        unified_success=unified_success,
        metric_names=np.asarray(GEOMETRY_METRICS),
    )

    geom_means = (errors / steps.clamp_min(1)[:, None]).mean(0).tolist()
    default_proto_meta = {
        "protocol": protocol,
        "active_terminations": list(
            STRICT_TERMINATION_NAMES if protocol == "strict" else TERMINATION_NAMES
        ),
        "native_failure_union": (
            "failed_strict | failed_unified" if protocol == "strict" else "failed_unified"
        ),
        "sliding_friction": 1.0,
        "obs_noise_enabled": False,
        "reset_perturbation_enabled": False,
        "action_latency_enabled": False,
        "alignment_clock": "post_step_same_frame_k_eq_1_to_L_minus_1",
    }
    proto_meta = dict(default_proto_meta)
    if protocol_metadata is not None:
        proto_meta.update(protocol_metadata)

    summary: dict[str, Any] = {
        "schema": "flashmimic.evaluation.v1",
        "protocol": protocol,
        "protocol_metadata": proto_meta,
        "checkpoint": dict(checkpoint_metadata or {}),
        "manifest": str(manifest_file) if manifest_file is not None else None,
        "manifest_sha256": manifest_sha256,
        "num_clips": n,
        "clip_indices": selected,
        "max_steps": validated_max_steps,
        "control_steps": control_steps,
        "total_evaluated_frames": int(gmt.frames.sum().item()),
        "formal_complete": formal_complete,
        "resolved_count": int((~unresolved_np).sum()),
        "unresolved_count": int(unresolved_np.sum()),
        "elapsed_seconds": round(time.monotonic() - start, 3),
        "return_mean": round(float(returns.mean().item()), 6),
        "gmt_metrics": gmt_macro,
        "gmt_metrics_macro": gmt_macro,
        "gmt_metrics_micro": gmt_micro,
        "geometry_clip_mean": dict(zip(GEOMETRY_METRICS, geom_means, strict=True)),
    }
    if formal_complete:
        summary["native_success_count"] = int(native_success.sum())
        summary["native_success_pct"] = round(float(native_success.mean() * 100.0), 4)
        summary["unified_success_count"] = int(unified_success.sum())
        summary["unified_success_pct"] = round(float(unified_success.mean() * 100.0), 4)
    else:
        summary["prefix_debug_stats"] = {
            "max_steps": validated_max_steps,
            "resolved_count": int((~unresolved_np).sum()),
            "unresolved_count": int(unresolved_np.sum()),
            "completed_unified_count": int(unified_success.sum()),
            "completed_native_count": int(native_success.sum()),
            "failed_unified_count": int(failed_unified_np.sum()),
            "failed_strict_count": int(failed_strict_np.sum()),
            "failed_native_count": int(failed_native_np.sum()),
        }

    atomic_json(out / "summary.json", summary)
    return summary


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
    validated_max_steps = _validate_max_steps(max_steps)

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
            protocol_record = configure_supermimic(cfg)
        else:
            protocol_record = configure_strict(cfg)

    OmegaConf.resolve(cfg)
    override = EnvConfigAdapter(cfg, root_dir=Path.cwd()).build_task_env_cfg_override()

    scene_file = str(override["scene"]["model_file"])
    if scene_file in SCENE_URI_ALIASES:
        scene_file = str(materialize_scene(cache_root=out / "scene-cache", mesh_dir=mesh_dir))
    friction_scene = out / f"scene-{protocol}.xml"
    if friction_scene.exists():
        friction_scene.unlink()
    physics = materialize_friction_scene(scene_file, friction_scene, friction=1.0)
    override["scene"]["model_file"] = physics["materialized"]["path"]

    # Keep only clip-end timeout inside env.step so command.time_steps always advances
    # cleanly to start + k before post-step same-frame GMT and strict failure evaluation.
    if isinstance(override.get("terminations"), dict) and "time_out" in override["terminations"]:
        override["terminations"] = {"time_out": override["terminations"]["time_out"]}

    protocol_metadata = {
        "protocol": protocol,
        "protocol_schema": protocol_record["schema"],
        "active_terminations": list(protocol_record["active_terminations"]),
        "native_failure_union": (
            "failed_strict | failed_unified" if protocol == "strict" else "failed_unified"
        ),
        "sliding_friction": float(physics["sliding_coefficient"]),
        "obs_noise_enabled": False,
        "reset_perturbation_enabled": False,
        "action_latency_enabled": False,
        "alignment_clock": "post_step_same_frame_k_eq_1_to_L_minus_1",
        "scene_sha256": physics["materialized"]["sha256"],
    }

    clip_names = [str(clips_list[idx].get("id", f"clip_{idx:06d}")) for idx in selected_indices]
    env = create_env(cfg, num_envs=n, env_cfg_override=override)
    try:
        command = env.command_manager.get_term("motion")
        return run_evaluation_rollout(
            env=env,
            command=command,
            policy_fn=restored.deterministic_action,
            protocol=protocol,
            selected_indices=selected_indices,
            motion_clip_indices=motion_clip_indices,
            clip_names=clip_names,
            output_dir=out,
            seed=seed,
            max_steps=validated_max_steps,
            protocol_metadata=protocol_metadata,
            checkpoint_metadata=restored.metadata,
            manifest_file=manifest_file,
            manifest_sha256=sha256_file(manifest_file),
            start_monotonic=start,
        )
    finally:
        env.close()


__all__ = ["GEOMETRY_METRICS", "evaluate_policy", "run_evaluation_rollout"]
