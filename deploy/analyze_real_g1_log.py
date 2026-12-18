#!/usr/bin/env python3
"""Offline 50 Hz telemetry log analyzer for Unitree G1 FlashMimic (real hardware & MuJoCo Sim2Sim).

Consumes CSV logs emitted by ``State_FlashMimic`` (C++) or ``sim2sim_mujoco.py``
with columns:
  t, q_0..28, dq_0..28, q_ref_0..28, dq_ref_0..28, tau_est_0..28,
  imu_rpy_0..2, imu_gyro_0..2, action_0..28, infer_ms
(and optional ``ref_rpy_0..2`` if available, e.g. from Sim2Sim or paired motion pack).

Computes:
  - 29-joint position & velocity RMSE (rad / deg) and worst-joint breakdown
  - IMU roll/pitch RMSE (deg) & peak tilt (deg)
  - Peak motor torque utilization (% of SONIC model-12 & standard G1 88 Nm hip-pitch limits)
  - Joint limit margin (rad) & peak angular speed (rad/s)
  - External push recovery time t_recover (s) when a push timestamp is given
  - Hann-windowed FFT Power Spectral Density (PSD) band energy split (<5 Hz, 5-10 Hz, >10 Hz)
    for joint angular acceleration, normalized action acceleration, and estimated motor torque
    (directly supporting Paper Exp 4 high-frequency smoothness ablation).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from flashmimic_contract import (  # noqa: E402
    G1_HW_TORQUE_LIMIT_SDK,
    SONIC_JOINT_LIMIT_HIGH_SDK,
    SONIC_JOINT_LIMIT_LOW_SDK,
    SONIC_JOINT_ORDER,
    SONIC_TORQUE_LIMIT_SDK,
    quat_to_rpy_xyz,
    read_motion_pack_bin,
)


def load_telemetry_csv(csv_path: Path) -> dict[str, np.ndarray]:
    """Load 50 Hz FlashMimic telemetry CSV into typed float32/float64 arrays."""
    with csv_path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        rows = [row for row in reader if row]
    if not rows:
        raise ValueError(f"Telemetry CSV is empty: {csv_path}")

    col_idx = {name: i for i, name in enumerate(header)}
    mat = np.asarray([[float(v) for v in r] for r in rows], dtype=np.float64)

    def _slice(prefix: str, count: int) -> np.ndarray:
        cols = [col_idx[f"{prefix}_{i}"] for i in range(count)]
        return mat[:, cols].astype(np.float32)

    out: dict[str, np.ndarray] = {
        "t": mat[:, col_idx["t"]].astype(np.float64),
        "q": _slice("q", 29),
        "dq": _slice("dq", 29),
        "q_ref": _slice("q_ref", 29),
        "dq_ref": _slice("dq_ref", 29),
        "tau_est": _slice("tau_est", 29),
        "imu_rpy": _slice("imu_rpy", 3),
        "imu_gyro": _slice("imu_gyro", 3),
        "action": _slice("action", 29),
        "infer_ms": mat[:, col_idx["infer_ms"]].astype(np.float32),
    }
    if "ref_rpy_0" in col_idx:
        out["ref_rpy"] = _slice("ref_rpy", 3)
    return out


def compute_psd_band_fractions(
    signal: np.ndarray,
    fs_hz: float,
    *,
    low_hz: float = 5.0,
    high_hz: float = 10.0,
) -> dict[str, float]:
    """Compute Hann-windowed one-sided FFT PSD band energy fractions across channels.

    Args:
      signal: Array of shape ``(T, C)`` or ``(T,)``.
      fs_hz: Sampling frequency in Hz (50.0 Hz for FlashMimic).

    Returns:
      Dict with total power and fractional energy in ``<low_hz``, ``[low_hz, high_hz]``,
      and ``>high_hz`` (up to Nyquist ``fs_hz / 2``).
    """
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    n = arr.shape[0]
    if n < 8:
        return {
            "total_power": 0.0,
            "lt_5hz_ratio": 0.0,
            "band_5_10hz_ratio": 0.0,
            "gt_10hz_ratio": 0.0,
            "gt_10hz_pct": 0.0,
            "lt_5hz_pct": 0.0,
        }

    # Remove per-channel DC mean so static posture offset does not dominate <5 Hz energy.
    centered = arr - np.mean(arr, axis=0, keepdims=True)
    window = np.hanning(n)[:, None]
    win_norm = float(np.sum(window[:, 0] ** 2))
    spectrum = np.fft.rfft(centered * window, axis=0)
    psd = (np.abs(spectrum) ** 2) / (fs_hz * win_norm)
    if n % 2 == 0:
        psd[1:-1] *= 2.0
    else:
        psd[1:] *= 2.0
    psd_sum = np.sum(psd, axis=1)  # sum across channels
    freqs = np.fft.rfftfreq(n, d=1.0 / fs_hz)

    # Exclude exact DC bin (0 Hz) when integrating dynamic spectral energy.
    dyn = freqs > 0.0
    total = float(np.sum(psd_sum[dyn]))
    if total <= 1e-18:
        return {
            "total_power": 0.0,
            "lt_5hz_ratio": 0.0,
            "band_5_10hz_ratio": 0.0,
            "gt_10hz_ratio": 0.0,
            "gt_10hz_pct": 0.0,
            "lt_5hz_pct": 0.0,
        }

    e_low = float(np.sum(psd_sum[dyn & (freqs < low_hz)]))
    e_mid = float(np.sum(psd_sum[dyn & (freqs >= low_hz) & (freqs <= high_hz)]))
    e_high = float(np.sum(psd_sum[dyn & (freqs > high_hz)]))
    return {
        "total_power": total,
        "lt_5hz_ratio": e_low / total,
        "band_5_10hz_ratio": e_mid / total,
        "gt_10hz_ratio": e_high / total,
        "lt_5hz_pct": 100.0 * e_low / total,
        "band_5_10hz_pct": 100.0 * e_mid / total,
        "gt_10hz_pct": 100.0 * e_high / total,
    }


def estimate_push_recovery_time(
    t: np.ndarray,
    imu_rpy: np.ndarray,
    imu_gyro: np.ndarray,
    *,
    ref_rpy: np.ndarray | None,
    push_time_s: float,
    tilt_thresh_deg: float = 8.0,
    gyro_thresh_rad_s: float = 1.2,
    hold_duration_s: float = 0.20,
) -> dict[str, Any]:
    """Measure time after ``push_time_s`` until IMU roll/pitch error & gyro settle for ``hold_duration_s``."""
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.02
    hold_steps = max(1, int(round(hold_duration_s / dt)))

    if ref_rpy is not None:
        rp_err_deg = np.degrees(np.linalg.norm(imu_rpy[:, :2] - ref_rpy[:, :2], axis=-1))
    else:
        rp_err_deg = np.degrees(np.linalg.norm(imu_rpy[:, :2], axis=-1))
    gyro_norm = np.linalg.norm(imu_gyro, axis=-1)

    start_idx = int(np.searchsorted(t, push_time_s))
    if start_idx >= len(t):
        return {"push_time_s": push_time_s, "recovered": False, "t_recover_s": None}

    # Allow 1-2 frames after impulse for peak response to register.
    peak_window_end = min(len(t), start_idx + int(round(2.0 / dt)))
    peak_rp_deg = float(rp_err_deg[start_idx:peak_window_end].max())
    peak_gyro = float(gyro_norm[start_idx:peak_window_end].max())

    # Search after peak response (or at least 0.06 s post-push) for sustained settling.
    search_start = min(len(t) - 1, start_idx + max(3, int(np.argmax(rp_err_deg[start_idx:peak_window_end]))))
    settled = (rp_err_deg <= tilt_thresh_deg) & (gyro_norm <= gyro_thresh_rad_s)

    t_recover: float | None = None
    for idx in range(search_start, len(t) - hold_steps + 1):
        if bool(np.all(settled[idx : idx + hold_steps])):
            t_recover = float(t[idx] - t[start_idx])
            break

    return {
        "push_time_s": float(push_time_s),
        "recovered": t_recover is not None,
        "t_recover_s": round(t_recover, 3) if t_recover is not None else None,
        "peak_rp_err_deg": round(peak_rp_deg, 2),
        "peak_gyro_rad_s": round(peak_gyro, 3),
        "thresholds": {
            "tilt_deg": tilt_thresh_deg,
            "gyro_rad_s": gyro_thresh_rad_s,
            "hold_s": hold_duration_s,
        },
    }


def analyze_telemetry(
    log: dict[str, np.ndarray],
    *,
    motion_bin: Path | None = None,
    push_time_s: float | None = None,
    label: str = "log",
) -> dict[str, Any]:
    """Run complete tracking, safety-envelope, recovery, and FFT PSD analysis."""
    t = log["t"]
    n = len(t)
    dt = float(np.median(np.diff(t))) if n > 1 else 0.02
    fs_hz = 1.0 / dt if dt > 0.0 else 50.0

    q = log["q"]
    dq = log["dq"]
    q_ref = log["q_ref"]
    dq_ref = log["dq_ref"]
    tau_est = log["tau_est"]
    imu_rpy = log["imu_rpy"]
    imu_gyro = log["imu_gyro"]
    action = log["action"]
    infer_ms = log["infer_ms"]

    ref_rpy = log.get("ref_rpy")
    if ref_rpy is None and motion_bin is not None:
        pack = read_motion_pack_bin(motion_bin)
        idx = np.minimum(np.arange(n), pack.num_frames - 1)
        ref_rpy = quat_to_rpy_xyz(pack.root_quat_ref_wxyz[idx])

    # 1. Joint tracking accuracy (29-DoF SDK order)
    q_err = q - q_ref
    dq_err = dq - dq_ref
    q_rmse_per_joint = np.sqrt(np.mean(q_err**2, axis=0))
    q_rmse_all_rad = float(np.sqrt(np.mean(q_err**2)))
    dq_rmse_all_rad_s = float(np.sqrt(np.mean(dq_err**2)))
    worst_q_idx = int(np.argmax(q_rmse_per_joint))

    # 2. IMU roll/pitch tracking accuracy
    if ref_rpy is not None:
        roll_err_deg = np.degrees(imu_rpy[:, 0] - ref_rpy[:, 0])
        pitch_err_deg = np.degrees(imu_rpy[:, 1] - ref_rpy[:, 1])
        roll_rmse_deg = float(np.sqrt(np.mean(roll_err_deg**2)))
        pitch_rmse_deg = float(np.sqrt(np.mean(pitch_err_deg**2)))
        rp_rmse_deg = float(np.sqrt(np.mean(0.5 * (roll_err_deg**2 + pitch_err_deg**2))))
    else:
        roll_rmse_deg = float(np.sqrt(np.mean(np.degrees(imu_rpy[:, 0]) ** 2)))
        pitch_rmse_deg = float(np.sqrt(np.mean(np.degrees(imu_rpy[:, 1]) ** 2)))
        rp_rmse_deg = float(np.sqrt(np.mean(0.5 * np.degrees(imu_rpy[:, :2]) ** 2)))

    # 3. Hardware safety envelope (torque %, joint limits, joint velocity)
    tau_pct_mat_m12 = 100.0 * np.abs(tau_est) / SONIC_TORQUE_LIMIT_SDK[None, :]
    tau_pct_mat_hw = 100.0 * np.abs(tau_est) / G1_HW_TORQUE_LIMIT_SDK[None, :]
    peak_tau_abs = np.max(np.abs(tau_est), axis=0)
    tau_pct_model12 = np.max(tau_pct_mat_m12, axis=0)
    tau_pct_g1_hw = np.max(tau_pct_mat_hw, axis=0)
    p99_tau_pct_m12 = float(np.percentile(tau_pct_mat_m12, 99))
    p95_tau_pct_m12 = float(np.percentile(tau_pct_mat_m12, 95))
    p99_tau_pct_hw = float(np.percentile(tau_pct_mat_hw, 99))
    sat_frames_m12 = int(np.sum(np.any(tau_pct_mat_m12 >= 99.5, axis=1)))
    sat_frames_hw = int(np.sum(np.any(tau_pct_mat_hw >= 99.5, axis=1)))
    worst_tau_m12_idx = int(np.argmax(tau_pct_model12))
    worst_tau_hw_idx = int(np.argmax(tau_pct_g1_hw))

    joint_groups = {
        "hip": [0, 1, 2, 6, 7, 8],
        "knee": [3, 9],
        "ankle": [4, 5, 10, 11],
        "waist": [12, 13, 14],
        "arm": [15, 16, 17, 18, 22, 23, 24, 25],
        "wrist": [19, 20, 21, 26, 27, 28],
    }
    group_torque_pct_m12 = {
        g: {
            "peak_pct": round(float(np.max(tau_pct_mat_m12[:, idxs])), 2),
            "p99_pct": round(float(np.percentile(tau_pct_mat_m12[:, idxs], 99)), 2),
        }
        for g, idxs in joint_groups.items()
    }
    group_torque_pct_hw88 = {
        g: {
            "peak_pct": round(float(np.max(tau_pct_mat_hw[:, idxs])), 2),
            "p99_pct": round(float(np.percentile(tau_pct_mat_hw[:, idxs], 99)), 2),
        }
        for g, idxs in joint_groups.items()
    }

    low_margin = np.min(q - SONIC_JOINT_LIMIT_LOW_SDK[None, :], axis=0)
    high_margin = np.min(SONIC_JOINT_LIMIT_HIGH_SDK[None, :] - q, axis=0)
    min_limit_margin_per_joint = np.minimum(low_margin, high_margin)
    worst_lim_idx = int(np.argmin(min_limit_margin_per_joint))
    limit_violation_frames = int(np.sum(np.any((q < SONIC_JOINT_LIMIT_LOW_SDK) | (q > SONIC_JOINT_LIMIT_HIGH_SDK), axis=1)))

    peak_dq_per_joint = np.max(np.abs(dq), axis=0)
    worst_dq_idx = int(np.argmax(peak_dq_per_joint))

    # 4. FFT Power Spectral Density (Exp 4 high-frequency smoothness)
    # Joint angular acceleration: 2nd difference of q (and 1st difference of dq)
    q_acc = np.diff(q, n=2, axis=0) / (dt * dt) if n >= 3 else np.zeros((1, 29), dtype=np.float32)
    dq_acc = np.diff(dq, n=1, axis=0) / dt if n >= 2 else np.zeros((1, 29), dtype=np.float32)
    action_acc = np.diff(action, n=2, axis=0) / (dt * dt) if n >= 3 else np.zeros((1, 29), dtype=np.float32)

    psd_q_acc = compute_psd_band_fractions(q_acc, fs_hz)
    psd_dq_acc = compute_psd_band_fractions(dq_acc, fs_hz)
    psd_action_acc = compute_psd_band_fractions(action_acc, fs_hz)
    psd_torque = compute_psd_band_fractions(tau_est, fs_hz)

    # 5. Inference timing summary
    infer_summary = {
        "mean_ms": round(float(np.mean(infer_ms)), 4),
        "p95_ms": round(float(np.percentile(infer_ms, 95)), 4),
        "p99_ms": round(float(np.percentile(infer_ms, 99)), 4),
        "max_ms": round(float(np.max(infer_ms)), 4),
    }

    result: dict[str, Any] = {
        "label": label,
        "num_frames": n,
        "duration_s": round(float(t[-1] - t[0]) if n > 1 else 0.0, 3),
        "sample_hz": round(fs_hz, 2),
        "tracking": {
            "joint_pos_rmse_rad": round(q_rmse_all_rad, 5),
            "joint_pos_rmse_deg": round(math.degrees(q_rmse_all_rad), 3),
            "joint_pos_max_abs_err_rad": round(float(np.max(np.abs(q_err))), 4),
            "worst_joint_pos_rmse": {
                "joint": SONIC_JOINT_ORDER[worst_q_idx],
                "rmse_rad": round(float(q_rmse_per_joint[worst_q_idx]), 5),
            },
            "joint_vel_rmse_rad_s": round(dq_rmse_all_rad_s, 4),
            "imu_roll_rmse_deg": round(roll_rmse_deg, 3),
            "imu_pitch_rmse_deg": round(pitch_rmse_deg, 3),
            "imu_rp_rmse_deg": round(rp_rmse_deg, 3),
            "has_ref_rpy": ref_rpy is not None,
        },
        "safety_envelope": {
            "peak_torque_pct_model12": round(float(tau_pct_model12[worst_tau_m12_idx]), 2),
            "p99_torque_pct_model12": round(p99_tau_pct_m12, 2),
            "p95_torque_pct_model12": round(p95_tau_pct_m12, 2),
            "torque_sat_frames_model12": sat_frames_m12,
            "peak_torque_joint_model12": SONIC_JOINT_ORDER[worst_tau_m12_idx],
            "peak_torque_nm_model12": round(float(peak_tau_abs[worst_tau_m12_idx]), 2),
            "peak_torque_pct_g1_hw_88nm": round(float(tau_pct_g1_hw[worst_tau_hw_idx]), 2),
            "p99_torque_pct_g1_hw_88nm": round(p99_tau_pct_hw, 2),
            "torque_sat_frames_g1_hw_88nm": sat_frames_hw,
            "peak_torque_joint_g1_hw_88nm": SONIC_JOINT_ORDER[worst_tau_hw_idx],
            "group_torque_pct_model12": group_torque_pct_m12,
            "group_torque_pct_g1_hw_88nm": group_torque_pct_hw88,
            "peak_joint_vel_rad_s": round(float(peak_dq_per_joint[worst_dq_idx]), 3),
            "peak_joint_vel_joint": SONIC_JOINT_ORDER[worst_dq_idx],
            "min_joint_limit_margin_rad": round(float(min_limit_margin_per_joint[worst_lim_idx]), 4),
            "min_joint_limit_joint": SONIC_JOINT_ORDER[worst_lim_idx],
            "joint_limit_violation_frames": limit_violation_frames,
        },
        "spectral_psd": {
            "joint_q_acc": psd_q_acc,
            "joint_dq_acc": psd_dq_acc,
            "action_acc": psd_action_acc,
            "torque_est": psd_torque,
        },
        "inference_latency": infer_summary,
    }
    if push_time_s is not None:
        result["push_recovery"] = estimate_push_recovery_time(
            t, imu_rpy, imu_gyro, ref_rpy=ref_rpy, push_time_s=push_time_s
        )
    return result


def format_markdown_table(results: list[dict[str, Any]]) -> str:
    lines = [
        "| Log | Frames | Joint RMSE (rad / deg) | IMU R/P RMSE (deg) | Peak Torque M12 / HW88 (%) | Peak dq (rad/s) | Action Acc >10Hz (%) | Joint Acc >10Hz (%) | Torque >10Hz (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        tr = r["tracking"]
        se = r["safety_envelope"]
        sp = r["spectral_psd"]
        lines.append(
            f"| `{r['label']}` | {r['num_frames']} | "
            f"{tr['joint_pos_rmse_rad']:.4f} / {tr['joint_pos_rmse_deg']:.2f} | "
            f"{tr['imu_rp_rmse_deg']:.2f} | "
            f"{se['peak_torque_pct_model12']:.1f}% ({se['peak_torque_joint_model12']}) / "
            f"{se['peak_torque_pct_g1_hw_88nm']:.1f}% | "
            f"{se['peak_joint_vel_rad_s']:.2f} | "
            f"{sp['action_acc']['gt_10hz_pct']:.2f}% | "
            f"{sp['joint_q_acc']['gt_10hz_pct']:.2f}% | "
            f"{sp['torque_est']['gt_10hz_pct']:.2f}% |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path, help="One or more 50 Hz telemetry CSV log files")
    parser.add_argument("--motion-bin", type=Path, default=None, help="Optional FBM1 .bin for reference IMU RPY")
    parser.add_argument("--push-time", type=float, default=None, help="Optional disturbance time (s) for t_recover")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to save JSON report")
    parser.add_argument("--output-md", type=Path, default=None, help="Optional path to save Markdown summary table")
    args = parser.parse_args(argv)

    results = []
    for path in args.logs:
        log = load_telemetry_csv(path)
        res = analyze_telemetry(
            log,
            motion_bin=args.motion_bin,
            push_time_s=args.push_time,
            label=path.stem,
        )
        results.append(res)

    md = format_markdown_table(results)
    print(md)

    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md + "\n", encoding="utf-8")
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "flashmimic.telemetry_analysis.v1",
            "results": results,
        }
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
