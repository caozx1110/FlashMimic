#!/usr/bin/env python3
"""Zero-trust independent native CPU MuJoCo Sim2Sim & CPU latency verifier (Gates 3 & 4).

HARD ZERO-TRUST INVARIANT:
  This script MUST NOT import ``torch``, ``unilab``, ``unisim``, ``mjwarp``,
  ``mujoco_warp``, or ``warp``. It uses ONLY native CPU ``mujoco``,
  ``onnxruntime``, ``numpy``, ``yaml``, and Python stdlib—mirroring the real
  C++/ONNXRuntime Unitree G1 deployment stack 1:1 via ``deploy/sim2sim_core.py``.

Executes:
  - Gate 3a: Full closed-loop native CPU MuJoCo rollout across all curated
    50 Hz FBM1 motion packs (dt=0.005 x 4 substeps = 50 Hz, canonical G1 training
    kp/kd/forcerange, onboard pelvis IMU t=0 yaw alignment, zero mocap).
  - Gate 3b: Arbitrary initial heading yaw invariance check (+73 deg world yaw).
  - Gate 3c: 3-direction instantaneous impulse push recovery (+X, -X, +Y).
  - Gate 4a: Single-threaded CPU ONNXRuntime inference latency benchmark (mean/P95/P99).
  - Gate 4b: End-to-end 50 Hz telemetry CSV export + ``analyze_real_g1_log.py`` verification.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import platform
import sys
import tempfile
import time
from typing import Any

import mujoco
import numpy as np
import onnxruntime as ort

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analyze_real_g1_log import analyze_telemetry, load_telemetry_csv  # noqa: E402
from flashmimic_contract import (  # noqa: E402
    ACTOR_OBS_DIM,
    ActionDecoderConfig,
)
from sim2sim_core import (  # noqa: E402
    FORBIDDEN_MODULES as _FORBIDDEN_MODULES,
    GRAVITY_Z_FAIL as GRAVITY_Z_FAIL,
    ROOT_Z_FAIL_M as ROOT_Z_FAIL_M,
    Sim2SimRolloutSession,
    assert_zero_trust_imports,
    build_native_scene_xml,
    create_ort_session as _create_ort_session,
    default_scene_xml as _core_default_scene_xml,
    load_decoder_from_deploy_yaml as _load_decoder_from_deploy_yaml,
    load_motion_clip,
    make_guarded_decoder_config,
    resolve_mesh_dir,
    sha256_file,
    verify_motion_pack_lookahead,
    verify_mujoco_model_contract as _verify_mujoco_model_contract,
    write_telemetry_csv as _write_telemetry_csv,
)

MIN_PUSH_RECOVERY_STEPS = 25  # 0.50 s at 50 Hz required after push delivery to score a push PASS

assert_zero_trust_imports()


def _default_scene_xml() -> Path:
    return _core_default_scene_xml(repo_root=REPO_ROOT, script_dir=SCRIPT_DIR)


def run_single_clip_sim2sim(
    model: mujoco.MjModel,
    ort_session: ort.InferenceSession,
    decoder_cfg: ActionDecoderConfig,
    def_sdk: np.ndarray,
    kp_sdk: np.ndarray,
    kd_sdk: np.ndarray,
    *,
    bin_path: Path,
    npz_path: Path,
    telemetry_csv_path: Path,
    label: str,
    init_yaw_offset_deg: float = 0.0,
    push_step: int | None = None,
    push_delta_vel_world: tuple[float, float, float] | None = None,
    substeps: int = 4,
) -> dict[str, Any]:
    """Run one complete closed-loop rollout in native CPU MuJoCo using shared ``Sim2SimRolloutSession``."""
    assert_zero_trust_imports()
    clip = load_motion_clip(bin_path=bin_path, npz_path=npz_path, name=label)
    session = Sim2SimRolloutSession(
        model,
        ort_session,
        decoder_cfg,
        def_sdk,
        kp_sdk,
        kd_sdk,
        substeps=substeps,
    )
    session.reset(clip, init_yaw_offset_deg=init_yaw_offset_deg)

    csv_rows: list[list[float]] = []
    max_root_z_err = 0.0
    max_grav_z_err = 0.0
    terminated = False
    safety_fault = False
    safety_clamped_steps = 0
    empty_intersection_clamped_steps = 0
    empty_intersection_joints_seen: set[int] = set()
    termination_reason = "completed"
    completed_steps = 0
    push_impulse_ns: float | None = None
    num_frames = clip.num_frames

    for step in range(num_frames):
        dv = push_delta_vel_world if (push_step is not None and step == push_step) else None
        res = session.step(push_delta_vel_world=dv, record_telemetry=True)
        if res.decoded is not None:
            if res.decoded.safety_clamped:
                safety_clamped_steps += 1
            if res.decoded.empty_intersection_clamped:
                empty_intersection_clamped_steps += 1
                empty_intersection_joints_seen.update(res.decoded.empty_intersection_joints)
        if res.telemetry_row is not None:
            csv_rows.append(res.telemetry_row)
        if res.push_impulse_ns is not None:
            push_impulse_ns = res.push_impulse_ns
        completed_steps = res.frame_after
        if res.safety_fault:
            terminated = True
            safety_fault = True
            termination_reason = res.termination_reason or "safety_guard_fault"
            break
        if res.root_z_err_m != float("inf"):
            max_root_z_err = max(max_root_z_err, res.root_z_err_m)
        if res.gravity_z_err != float("inf"):
            max_grav_z_err = max(max_grav_z_err, res.gravity_z_err)
        if res.terminated:
            terminated = True
            termination_reason = res.termination_reason or "terminated"
            break

    if csv_rows:
        _write_telemetry_csv(telemetry_csv_path, csv_rows)
        log_data = load_telemetry_csv(telemetry_csv_path)
        push_t = (push_step * session.ctrl_dt) if push_step is not None else None
        analysis = analyze_telemetry(log_data, push_time_s=push_t, label=label)
        telem_sha = sha256_file(telemetry_csv_path)
    else:
        analysis = {}
        telem_sha = None

    push_delivered = (
        push_step is not None
        and push_impulse_ns is not None
        and math.isfinite(float(push_impulse_ns))
        and float(push_impulse_ns) > 0.0
    )
    post_push_steps = max(0, completed_steps - int(push_step)) if (push_step is not None and push_delivered) else 0
    if push_step is None:
        push_test_status: str | None = None
        push_test_passed: bool | None = None
    elif not push_delivered:
        push_test_status = "incomplete_no_push_delivered"
        push_test_passed = False
    elif terminated or safety_fault or completed_steps < num_frames:
        push_test_status = "failed"
        push_test_passed = False
    elif post_push_steps < MIN_PUSH_RECOVERY_STEPS:
        push_test_status = "incomplete_insufficient_recovery_window"
        push_test_passed = False
    else:
        push_test_status = "passed"
        push_test_passed = True

    return {
        "label": label,
        "bin_file": bin_path.name,
        "init_yaw_offset_deg": init_yaw_offset_deg,
        "safety_guards_enabled": bool(decoder_cfg.enable_joint_limit_clamp or decoder_cfg.enable_torque_guard),
        "all_hardware_safety_guards_enabled": bool(
            decoder_cfg.enable_joint_limit_clamp and decoder_cfg.enable_torque_guard
        ),
        "use_hw_88nm_hip_pitch_limit": bool(decoder_cfg.use_hw_88nm_hip_pitch_limit),
        "bad_orientation_limit_rad": (
            0.0 if decoder_cfg.bad_orientation_limit_rad is None else float(decoder_cfg.bad_orientation_limit_rad)
        ),
        "push_step": push_step,
        "push_delivered": push_delivered,
        "post_push_steps": post_push_steps,
        "push_test_status": push_test_status,
        "push_test_passed": push_test_passed,
        "safety_clamped_steps": safety_clamped_steps,
        "empty_intersection_clamped_steps": empty_intersection_clamped_steps,
        "max_consecutive_empty_intersection_steps": int(
            session.decoder.max_consecutive_empty_intersection_steps_seen
        ),
        "empty_intersection_joints": sorted(empty_intersection_joints_seen),
        "safety_fault": safety_fault,
        "completed_steps": completed_steps,
        "total_steps": num_frames,
        "completed_full_clip": (not terminated) and (completed_steps == num_frames),
        "terminated": terminated,
        "termination_reason": termination_reason,
        "max_root_z_err_m": round(max_root_z_err, 4),
        "max_gravity_z_err": round(max_grav_z_err, 4),
        "push_impulse_ns": push_impulse_ns,
        "push_delta_vel_world": list(push_delta_vel_world) if push_delta_vel_world is not None else None,
        "telemetry_csv": str(telemetry_csv_path) if telem_sha is not None else None,
        "telemetry_csv_sha256": telem_sha,
        "analysis": analysis,
    }


def benchmark_single_thread_onnx_latency(
    onnx_path: Path,
    *,
    warmup: int = 100,
    iters: int = 2000,
) -> dict[str, Any]:
    """Gate 4a: Single-threaded CPU ONNXRuntime latency benchmark (mean/P50/P95/P99/max ms)."""
    assert_zero_trust_imports()
    sess = _create_ort_session(onnx_path)
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    rng = np.random.default_rng(514)
    sample = rng.standard_normal((1, ACTOR_OBS_DIM), dtype=np.float32)
    for _ in range(warmup):
        sess.run([out_name], {in_name: sample})

    times_ms = np.empty(iters, dtype=np.float64)
    for i in range(iters):
        t0 = time.perf_counter()
        sess.run([out_name], {in_name: sample})
        times_ms[i] = (time.perf_counter() - t0) * 1000.0

    p99 = float(np.percentile(times_ms, 99))
    return {
        "onnx_path": str(onnx_path),
        "onnx_sha256": sha256_file(onnx_path),
        "onnxruntime_version": ort.__version__,
        "providers": sess.get_providers(),
        "intra_op_num_threads": 1,
        "inter_op_num_threads": 1,
        "cpu_platform": platform.processor() or platform.machine(),
        "warmup_iters": warmup,
        "bench_iters": iters,
        "mean_ms": round(float(np.mean(times_ms)), 4),
        "std_ms": round(float(np.std(times_ms)), 4),
        "p50_ms": round(float(np.percentile(times_ms, 50)), 4),
        "p95_ms": round(float(np.percentile(times_ms, 95)), 4),
        "p99_ms": round(p99, 4),
        "max_ms": round(float(np.max(times_ms)), 4),
        "control_budget_ms": 20.0,
        "budget_headroom_x": round(20.0 / max(p99, 1e-6), 2),
        "gate4_latency_pass": p99 < 20.0,
    }


def _format_clip_summary(results: list[dict[str, Any]]) -> str:
    passed = sum(1 for r in results if r["completed_full_clip"] and not r["safety_fault"])
    fails = [
        f"{str(r['label']).removesuffix('_safety_guard')} ({r['termination_reason']})"
        for r in results
        if not (r["completed_full_clip"] and not r["safety_fault"])
    ]
    return f"{passed}/{len(results)} pass" + (f" [fail: {', '.join(fails)}]" if fails else "")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-dir", type=Path, required=True, help="Exported policy bundle dir (exported/policy.onnx + params/deploy.yaml)")
    parser.add_argument("--motion-dir", type=Path, required=True, help="Exported motion pack dir (manifest.json + *.bin + *.npz)")
    parser.add_argument(
        "--scene-xml",
        type=Path,
        default=_default_scene_xml(),
        help="Path to scene_flashmimic.xml (defaults to the bundled package asset)",
    )
    parser.add_argument(
        "--mesh-dir",
        type=str,
        default=None,
        help="Optional path to Unitree G1 29-DoF STL mesh directory (or set FLASHMIMIC_G1_MESH_DIR; runs mesh-free if omitted)",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for Sim2Sim telemetry & summary")
    parser.add_argument("--sliding-friction", type=float, default=1.0, help="Sliding friction coefficient (default: 1.0)")
    parser.add_argument("--push-dv", type=float, default=0.50, help="Instantaneous pelvis push delta-v in m/s (default: 0.50)")
    parser.add_argument(
        "--push-clip",
        type=str,
        default=None,
        help="Clip name for yaw-offset & 3-dir push tests (defaults to '01_walk_turn_steady', or first clip in manifest)",
    )
    parser.add_argument("--latency-iters", type=int, default=2000, help="Single-thread ONNX benchmark iterations")
    parser.add_argument(
        "--safety-guard-mode",
        choices=("both", "configured-only", "guarded-only", "raw-only"),
        default="both",
        help=(
            "Verify raw policy + exact configured deploy.yaml chain ('both', default), "
            "only the faithful deploy.yaml chain ('configured-only'), "
            "forced all-on safety regression profile ('guarded-only'), or unguarded raw policy ('raw-only')"
        ),
    )
    parser.add_argument(
        "--force-safety-regression",
        action="store_true",
        help=(
            "Force enable_joint_limit_clamp=True, enable_torque_guard=True, and "
            "use_hw_88nm_hip_pitch_limit=True in the regression check pass (reported separately from deploy.yaml)"
        ),
    )
    args = parser.parse_args(argv)

    if args.force_safety_regression and args.safety_guard_mode in ("configured-only", "raw-only"):
        parser.error(
            f"--force-safety-regression cannot be combined with "
            f"--safety-guard-mode {args.safety_guard_mode}; use 'both' or 'guarded-only'."
        )

    resolved_mesh_dir = resolve_mesh_dir(args.mesh_dir)

    assert_zero_trust_imports()
    policy_dir = args.policy_dir.resolve()
    motion_dir = args.motion_dir.resolve()
    out_dir = args.output_dir.resolve()
    telem_dir = out_dir / "telemetry"

    policy_onnx = policy_dir / "exported" / "policy.onnx"
    deploy_yaml = policy_dir / "params" / "deploy.yaml"

    try:
        manifest = json.loads((motion_dir / "manifest.json").read_text(encoding="utf-8"))
        configured_decoder_cfg, def_sdk, kp_sdk, kd_sdk = _load_decoder_from_deploy_yaml(deploy_yaml)
        raw_decoder_cfg, _, _, _ = _load_decoder_from_deploy_yaml(
            deploy_yaml, enable_safety_guards=False
        )
        force_regression = bool(args.force_safety_regression or args.safety_guard_mode == "guarded-only")
        if args.safety_guard_mode == "configured-only":
            decoder_cfg = configured_decoder_cfg
            executed_safety_cfg: ActionDecoderConfig | None = configured_decoder_cfg
        elif args.safety_guard_mode == "guarded-only":
            safety_check_cfg = make_guarded_decoder_config(
                configured_decoder_cfg,
                deploy_yaml=deploy_yaml,
                force_regression_guards=True,
            )
            decoder_cfg = safety_check_cfg
            executed_safety_cfg = safety_check_cfg
        elif args.safety_guard_mode == "both":
            safety_check_cfg = make_guarded_decoder_config(
                configured_decoder_cfg,
                deploy_yaml=deploy_yaml,
                force_regression_guards=force_regression,
            )
            decoder_cfg = raw_decoder_cfg
            executed_safety_cfg = safety_check_cfg
        else:  # raw-only
            decoder_cfg = raw_decoder_cfg
            executed_safety_cfg = None

        ort_session = _create_ort_session(policy_onnx)
        verified_future_offsets = verify_motion_pack_lookahead(
            policy_dir,
            manifest,
            ort_session=ort_session,
            motion_dir=motion_dir,
            policy_onnx=policy_onnx,
            deploy_yaml=deploy_yaml,
        )

        with tempfile.TemporaryDirectory(prefix="flashmimic_mj_") as tmp:
            expanded_xml = build_native_scene_xml(
                args.scene_xml,
                resolved_mesh_dir,
                Path(tmp) / "scene_native.xml",
                sliding_friction=args.sliding_friction,
            )
            model = mujoco.MjModel.from_xml_path(str(expanded_xml))

        mj_contract = _verify_mujoco_model_contract(model, kp_sdk, kd_sdk)

        clips_by_name = {entry["name"]: entry for entry in manifest["clips"]}
        if args.push_clip is not None:
            if args.push_clip not in clips_by_name:
                raise ValueError(
                    f"Requested --push-clip {args.push_clip!r} not found in manifest "
                    f"(available: {list(clips_by_name)})"
                )
            push_target_entry = clips_by_name[args.push_clip]
        elif "01_walk_turn_steady" in clips_by_name:
            push_target_entry = clips_by_name["01_walk_turn_steady"]
        else:
            push_target_entry = manifest["clips"][0]
            print(
                f"[sim2sim] Default push clip '01_walk_turn_steady' not in manifest; "
                f"using first clip {push_target_entry['name']!r} for yaw/push tests.",
                flush=True,
            )
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: Sim2Sim pre-rollout contract check failed: {exc}", file=sys.stderr)
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)
    telem_dir.mkdir(parents=True, exist_ok=True)

    # Gate 3a: Run all curated clips in native CPU MuJoCo
    clip_results: list[dict[str, Any]] = []
    for entry in manifest["clips"]:
        name = entry["name"]
        res = run_single_clip_sim2sim(
            model,
            ort_session,
            decoder_cfg,
            def_sdk,
            kp_sdk,
            kd_sdk,
            bin_path=motion_dir / entry["bin_file"],
            npz_path=motion_dir / entry["npz_file"],
            telemetry_csv_path=telem_dir / f"{name}.csv",
            label=name,
        )
        clip_results.append(res)
        tr = res["analysis"].get("tracking", {})
        se = res["analysis"].get("safety_envelope", {})
        sp = res["analysis"].get("spectral_psd", {})
        if tr and se and sp:
            print(
                f"[Gate3] {name:28s} pass={res['completed_full_clip']} "
                f"steps={res['completed_steps']:4d}/{res['total_steps']:4d} "
                f"qRMSE={tr['joint_pos_rmse_rad']:.4f}rad rpRMSE={tr['imu_rp_rmse_deg']:.2f}deg "
                f"tauSim12={se['peak_torque_pct_model12']:5.1f}% tauHW5={se['peak_torque_pct_g1_hw_88nm']:5.1f}% "
                f"dqMax={se['peak_joint_vel_rad_s']:5.2f} actAcc>10Hz={sp['action_acc']['gt_10hz_pct']:5.2f}% "
                f"reason={res['termination_reason']}",
                flush=True,
            )
        else:
            print(
                f"[Gate3] {name:28s} pass={res['completed_full_clip']} "
                f"steps={res['completed_steps']:4d}/{res['total_steps']:4d} "
                f"fault={res['safety_fault']} reason={res['termination_reason']}",
                flush=True,
            )

    # Gate 3b: Arbitrary initial heading yaw invariance (+73 deg) without mocap
    yaw_res = run_single_clip_sim2sim(
        model,
        ort_session,
        decoder_cfg,
        def_sdk,
        kp_sdk,
        kd_sdk,
        bin_path=motion_dir / push_target_entry["bin_file"],
        npz_path=motion_dir / push_target_entry["npz_file"],
        telemetry_csv_path=telem_dir / f"{push_target_entry['name']}_yaw73.csv",
        label=f"{push_target_entry['name']}_yaw73",
        init_yaw_offset_deg=73.0,
    )
    yaw_qrmse = yaw_res["analysis"].get("tracking", {}).get("joint_pos_rmse_rad")
    yaw_qrmse_s = f"{yaw_qrmse:.4f}rad" if yaw_qrmse is not None else "n/a"
    print(
        f"[Gate3-YawAlign+73deg] pass={yaw_res['completed_full_clip']} "
        f"steps={yaw_res['completed_steps']}/{yaw_res['total_steps']} "
        f"qRMSE={yaw_qrmse_s} reason={yaw_res['termination_reason']}",
        flush=True,
    )

    # Gate 3c: 3-direction external impulse push recovery (+X forward, -X backward, +Y lateral)
    dv = float(args.push_dv)
    push_specs = [
        ("push_forward_posX", (dv, 0.0, 0.0)),
        ("push_backward_negX", (-dv, 0.0, 0.0)),
        ("push_lateral_posY", (0.0, dv, 0.0)),
    ]
    push_results: list[dict[str, Any]] = []
    for pname, dvec in push_specs:
        pres = run_single_clip_sim2sim(
            model,
            ort_session,
            decoder_cfg,
            def_sdk,
            kp_sdk,
            kd_sdk,
            bin_path=motion_dir / push_target_entry["bin_file"],
            npz_path=motion_dir / push_target_entry["npz_file"],
            telemetry_csv_path=telem_dir / f"{push_target_entry['name']}_{pname}.csv",
            label=f"{push_target_entry['name']}_{pname}",
            push_step=100,  # t = 2.0 s
            push_delta_vel_world=dvec,
        )
        push_results.append(pres)
        pr = pres["analysis"].get("push_recovery", {})
        tau_s12 = pres["analysis"].get("safety_envelope", {}).get("peak_torque_pct_model12")
        tau_s12_s = f"{tau_s12:.1f}%" if tau_s12 is not None else "n/a"
        print(
            f"[Gate3-Push] {pname:20s} pass={pres['push_test_passed']} status={pres['push_test_status']} "
            f"impulse={pres['push_impulse_ns']}N*s t_recover={pr.get('t_recover_s')}s "
            f"peakTiltErr={pr.get('peak_rp_err_deg')}deg tauSim12={tau_s12_s}",
            flush=True,
        )

    # Gate 3d: Faithful deploy.yaml safety-chain verification (or opt-in forced regression profile)
    safety_guard_results: list[dict[str, Any]] = []
    if args.safety_guard_mode == "both":
        assert executed_safety_cfg is not None
        for entry in manifest["clips"]:
            name = entry["name"]
            sres = run_single_clip_sim2sim(
                model,
                ort_session,
                executed_safety_cfg,
                def_sdk,
                kp_sdk,
                kd_sdk,
                bin_path=motion_dir / entry["bin_file"],
                npz_path=motion_dir / entry["npz_file"],
                telemetry_csv_path=telem_dir / f"{name}_safety_guard.csv",
                label=f"{name}_safety_guard",
            )
            safety_guard_results.append(sres)
            print(
                f"[Gate3-SafetyGuard] {name:28s} pass={sres['completed_full_clip']} "
                f"steps={sres['completed_steps']:4d}/{sres['total_steps']:4d} "
                f"clamped={sres['safety_clamped_steps']} "
                f"empty_clamped={sres['empty_intersection_clamped_steps']} "
                f"fault={sres['safety_fault']} "
                f"reason={sres['termination_reason']}",
                flush=True,
            )
    elif args.safety_guard_mode in ("configured-only", "guarded-only"):
        safety_guard_results = list(clip_results)

    # Gate 4a: Single-thread CPU ONNX latency benchmark
    latency = benchmark_single_thread_onnx_latency(policy_onnx, iters=args.latency_iters)
    print(
        f"[Gate4-Latency] mean={latency['mean_ms']:.3f}ms p95={latency['p95_ms']:.3f}ms "
        f"p99={latency['p99_ms']:.3f}ms max={latency['max_ms']:.3f}ms (budget 20ms, "
        f"headroom {latency['budget_headroom_x']}x)",
        flush=True,
    )

    assert_zero_trust_imports()

    all_clips_passed = all(r["completed_full_clip"] for r in clip_results)
    all_pushes_passed = bool(push_results) and all(bool(r["push_test_passed"]) for r in push_results)
    if all_pushes_passed:
        gate3_push3dir_status = "passed"
    elif any(
        r["push_test_status"] in ("incomplete_no_push_delivered", "incomplete_insufficient_recovery_window")
        for r in push_results
    ):
        gate3_push3dir_status = "incomplete"
    else:
        gate3_push3dir_status = "failed"

    safety_pass_executed = executed_safety_cfg is not None and len(safety_guard_results) > 0
    clamp_torque_active = (
        executed_safety_cfg is not None
        and bool(executed_safety_cfg.enable_joint_limit_clamp and executed_safety_cfg.enable_torque_guard)
    )
    ori_guard_active = (
        executed_safety_cfg is not None
        and float(executed_safety_cfg.bad_orientation_limit_rad or 0.0) > 0.0
    )
    if args.safety_guard_mode == "raw-only":
        gate3_safety_guard_status = "unguarded_baseline"
        all_safety_guard_passed: bool | None = None
        safety_gate_ok = True
    elif not safety_pass_executed or not (clamp_torque_active or ori_guard_active):
        gate3_safety_guard_status = "failed_missing_guards"
        all_safety_guard_passed = False
        safety_gate_ok = False
    else:
        gate3_safety_guard_status = "executed" if clamp_torque_active else "configured_orientation_only"
        all_safety_guard_passed = all(
            r["completed_full_clip"] and not r["safety_fault"] for r in safety_guard_results
        )
        safety_gate_ok = bool(all_safety_guard_passed)
    if args.safety_guard_mode in ("both", "configured-only") and (
        not configured_decoder_cfg.enable_joint_limit_clamp or not configured_decoder_cfg.enable_torque_guard
    ):
        print(
            "[WARNING] deploy.yaml safety flags: "
            f"enable_joint_limit_clamp={configured_decoder_cfg.enable_joint_limit_clamp}, "
            f"enable_torque_guard={configured_decoder_cfg.enable_torque_guard}, "
            f"bad_orientation_limit_rad={configured_decoder_cfg.bad_orientation_limit_rad}",
            file=sys.stderr,
        )
    configured_safety_flags = {
        "enable_joint_limit_clamp": configured_decoder_cfg.enable_joint_limit_clamp,
        "enable_torque_guard": configured_decoder_cfg.enable_torque_guard,
        "use_hw_88nm_hip_pitch_limit": configured_decoder_cfg.use_hw_88nm_hip_pitch_limit,
        "bad_orientation_limit_rad": configured_decoder_cfg.bad_orientation_limit_rad,
    }
    primary_pass_flags = {
        "enable_joint_limit_clamp": decoder_cfg.enable_joint_limit_clamp,
        "enable_torque_guard": decoder_cfg.enable_torque_guard,
        "use_hw_88nm_hip_pitch_limit": decoder_cfg.use_hw_88nm_hip_pitch_limit,
        "bad_orientation_limit_rad": decoder_cfg.bad_orientation_limit_rad,
    }
    verified_safety_pass_profile: dict[str, Any] | None = (
        {
            "enable_joint_limit_clamp": executed_safety_cfg.enable_joint_limit_clamp,
            "enable_torque_guard": executed_safety_cfg.enable_torque_guard,
            "use_hw_88nm_hip_pitch_limit": executed_safety_cfg.use_hw_88nm_hip_pitch_limit,
            "bad_orientation_limit_rad": executed_safety_cfg.bad_orientation_limit_rad,
            "forced_regression_override": force_regression,
            "mode": args.safety_guard_mode,
        }
        if safety_pass_executed and executed_safety_cfg is not None
        else None
    )
    summary = {
        "schema": "flashmimic.sim2sim_verify.v1",
        "zero_trust_verified_no_forbidden_imports": True,
        "forbidden_modules_checked": list(_FORBIDDEN_MODULES),
        "mujoco_contract": mj_contract,
        "future_frame_offsets": verified_future_offsets,
        "sliding_friction": args.sliding_friction,
        "safety_guard_mode": args.safety_guard_mode,
        "configured_deploy_yaml_safety": configured_safety_flags,
        "primary_pass_safety_profile": primary_pass_flags,
        "verified_safety_pass_profile": verified_safety_pass_profile,
        "policy_onnx_sha256": sha256_file(policy_onnx),
        "deploy_yaml_sha256": sha256_file(deploy_yaml),
        "motion_manifest_sha256": sha256_file(motion_dir / "manifest.json"),
        "gate3_clips_all_pass": all_clips_passed,
        "gate3_yaw73_pass": yaw_res["completed_full_clip"],
        "gate3_push3dir_status": gate3_push3dir_status,
        "gate3_push3dir_all_pass": all_pushes_passed,
        "gate3_safety_guard_status": gate3_safety_guard_status,
        "gate3_safety_guard_all_pass": all_safety_guard_passed,
        "gate4_latency_pass": latency["gate4_latency_pass"],
        "clips": clip_results,
        "safety_guard_clips": safety_guard_results,
        "yaw_invariance_test": yaw_res,
        "push_recovery_tests": push_results,
        "latency_benchmark": latency,
    }
    summary_path = out_dir / "sim2sim_results.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    raw_summary = (
        _format_clip_summary(clip_results) if args.safety_guard_mode in ("both", "raw-only") else "skipped"
    )
    cfg_summary = (
        _format_clip_summary(safety_guard_results) if args.safety_guard_mode != "raw-only" else "skipped"
    )
    summary_cfg = executed_safety_cfg if executed_safety_cfg is not None else configured_decoder_cfg
    print(
        f"[Sim2Sim-Summary] raw={raw_summary} | configured={cfg_summary} "
        f"(status={gate3_safety_guard_status}, clamp={summary_cfg.enable_joint_limit_clamp}, "
        f"torque={summary_cfg.enable_torque_guard}, ori_rad={summary_cfg.bad_orientation_limit_rad}) | "
        f"yaw73={'PASS' if yaw_res['completed_full_clip'] else 'FAIL'} | "
        f"push3dir={gate3_push3dir_status} | "
        f"latency={latency['mean_ms']:.2f}ms/{latency['p99_ms']:.2f}ms(p99)",
        flush=True,
    )
    print(f"Wrote {summary_path}")
    return (
        0
        if (
            all_clips_passed
            and yaw_res["completed_full_clip"]
            and all_pushes_passed
            and safety_gate_ok
            and latency["gate4_latency_pass"]
        )
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
