"""Build a lightweight 3-clip 50 Hz Unitree G1 demo motion pack from public LAFAN1 G1 CSVs.

Downloads 3 small public clips (~7.5 MB total) from
``lvhaidong/LAFAN1_Retargeting_Dataset`` on Hugging Face, runs mesh-free MuJoCo FK
to 50 Hz, slices curated 10 s (500-frame) upright-start windows, and exports
ready-to-run FBM1 ``.bin`` + ``.npz`` + ``manifest.json`` packs matching the
published ``flashmimic-g1-default-ema`` 1.0 s multi-scale lookahead contract.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

from flashmimic.robots import G1
from flashmimic.utils import sha256_file

from .kinematics import (
    compute_fk_motion_fields,
    ensure_quat_continuity,
    load_csv_trajectory,
    load_kinematics_model,
    resample_joint_trajectory,
)

DEMO_HF_REPO = "lvhaidong/LAFAN1_Retargeting_Dataset"
DEFAULT_FUTURE_FRAME_OFFSETS: tuple[int, ...] = (1, 2, 3, 5, 8, 12, 18, 26, 37, 50)

# Curated 3-clip demo suite (walk/turn push anchor, whole-body dance, martial kick; ~7.5 MB total).
DEMO_CLIPS: tuple[tuple[str, str, int, str], ...] = (
    (
        "01_walk_turn_steady",
        "g1/walk1_subject5.csv",
        7,
        "Upright steady walking with smooth turn (Sim2Sim yaw & 3-dir push anchor)",
    ),
    (
        "02_dance_wholebody",
        "g1/dance2_subject3.csv",
        19,
        "Coordinated whole-body dance with gentle trunk tilt",
    ),
    (
        "03_martial_kick",
        "g1/fight1_subject2.csv",
        1,
        "Single-leg balance and dynamic martial high kick",
    ),
)


def _load_contract_module() -> Any:
    candidates = (
        Path(__file__).resolve().parents[3] / "deploy" / "flashmimic_contract.py",
        Path.cwd() / "deploy" / "flashmimic_contract.py",
        Path(__file__).resolve().parents[1] / "_bundled_deploy" / "flashmimic_contract.py",
    )
    contract_path = next((p for p in candidates if p.is_file()), None)
    if contract_path is None:
        raise FileNotFoundError(f"Could not locate flashmimic_contract.py in {[str(c) for c in candidates]}")
    spec = importlib.util.spec_from_file_location("_flashmimic_demo_contract", contract_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _resolve_demo_csv(
    repo_file: str,
    *,
    csv_dir: Path | None = None,
    cache_dir: Path | None = None,
) -> Path:
    if csv_dir is not None:
        base = csv_dir.expanduser().resolve(strict=True)
        for cand in (base / repo_file, base / Path(repo_file).name):
            if cand.is_file():
                return cand
        raise FileNotFoundError(f"Demo CSV {repo_file!r} not found under {base}")

    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(
        repo_id=DEMO_HF_REPO,
        filename=repo_file,
        repo_type="dataset",
        cache_dir=str(cache_dir) if cache_dir is not None else None,
    )
    return Path(downloaded)


def build_demo_motion_pack(
    output_dir: str | Path,
    *,
    window_frames: int = 500,
    csv_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Fetch 3 public LAFAN1 G1 CSVs and build a ready-to-run 50 Hz FBM1 demo motion pack."""
    if isinstance(window_frames, bool) or int(window_frames) < 10:
        raise ValueError(f"window_frames must be an integer >= 10, got {window_frames!r}")

    contract = _load_contract_module()
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    local_csv_dir = Path(csv_dir) if csv_dir is not None else None
    hf_cache_dir = Path(cache_dir) if cache_dir is not None else None
    offsets = list(DEFAULT_FUTURE_FRAME_OFFSETS)
    win = int(window_frames)
    fps = 50.0

    src_label = (
        f"local CSV directory {local_csv_dir.expanduser().resolve()}"
        if local_csv_dir is not None
        else f"Hugging Face dataset {DEMO_HF_REPO} (LAFAN1 G1 CSVs)"
    )
    print(f"[demo] Preparing {len(DEMO_CLIPS)}-clip 50 Hz G1 demo pack from {src_label}...", flush=True)

    model = load_kinematics_model(G1)
    pelvis_idx = G1.bodies.index("pelvis")
    joint_perm = np.asarray([G1.joints.index(name) for name in contract.SONIC_JOINT_ORDER], dtype=np.int64)

    entries: list[dict[str, Any]] = []
    for name, repo_file, seg_idx, description in DEMO_CLIPS:
        csv_path = _resolve_demo_csv(repo_file, csv_dir=local_csv_dir, cache_dir=hf_cache_dir)
        rp_30, rq_30, jp_30 = load_csv_trajectory(csv_path, G1, quat_order="xyzw")
        rp_50, rq_50, jp_50 = resample_joint_trajectory(
            rp_30, rq_30, jp_30, src_fps=30.0, dst_fps=fps, stride=1, grid="official"
        )
        fields = compute_fk_motion_fields(
            G1, rp_50, rq_50, jp_50, fps=fps, model=model, velocity_mode="official"
        )

        n_total = int(len(rp_50))
        a = seg_idx * win
        b = a + win
        if b > n_total:
            a = max(0, n_total - win)
            b = min(n_total, a + win)

        q_sdk = np.ascontiguousarray(fields["joint_pos"][a:b, joint_perm], dtype=np.float32)
        dq_sdk = np.ascontiguousarray(fields["joint_vel"][a:b, joint_perm], dtype=np.float32)
        q_pol = np.ascontiguousarray(q_sdk[:, contract.POLICY_TO_JOINT_ARR], dtype=np.float32)
        dq_pol = np.ascontiguousarray(dq_sdk[:, contract.POLICY_TO_JOINT_ARR], dtype=np.float32)
        root_pos = np.ascontiguousarray(fields["body_pos_w"][a:b, pelvis_idx, :], dtype=np.float32)
        root_quat = np.ascontiguousarray(
            ensure_quat_continuity(fields["body_quat_w"][a:b, pelvis_idx, :]), dtype=np.float32
        )
        root_lin_vel = np.ascontiguousarray(fields["body_lin_vel_w"][a:b, pelvis_idx, :], dtype=np.float32)
        root_ang_vel = np.ascontiguousarray(fields["body_ang_vel_w"][a:b, pelvis_idx, :], dtype=np.float32)

        goal_vec = contract.compute_supermimic_goal_sequence(
            root_pos,
            root_quat,
            root_lin_vel,
            root_ang_vel,
            q_pol,
            dq_pol,
            frame_step=1,
            future_frame_offsets=offsets,
        )
        max_delta = float(np.abs(q_sdk[0] - contract.SONIC_DEFAULT_JOINT_POS_SDK).max())
        lead_in = max(50, int(math.ceil((math.pi * max_delta) / (2.0 * 0.8) * fps)))

        npz_path = out_dir / f"{name}.npz"
        bin_path = out_dir / f"{name}.bin"
        np.savez_compressed(
            npz_path,
            q_ref_sdk=q_sdk,
            dq_ref_sdk=dq_sdk,
            q_ref_policy=q_pol,
            dq_ref_policy=dq_pol,
            root_pos_ref=root_pos,
            root_quat_ref=root_quat,
            root_lin_vel_ref=root_lin_vel,
            root_ang_vel_ref=root_ang_vel,
            goal_vec=goal_vec,
            future_frame_offsets=np.asarray(offsets, dtype=np.int32),
            control_dt=np.float32(1.0 / fps),
            fps=np.float32(fps),
            stand_q_sdk=contract.SONIC_DEFAULT_JOINT_POS_SDK,
            recommended_lead_in_frames=np.int32(lead_in),
            joint_order_sdk=np.asarray(contract.SONIC_JOINT_ORDER),
            joint_order_policy=np.asarray(contract.SONIC_POLICY_JOINT_ORDER),
        )
        contract.write_motion_pack_bin(
            bin_path,
            q_ref_policy=q_pol,
            dq_ref_policy=dq_pol,
            root_quat_ref_wxyz=root_quat,
            goal_vec=goal_vec,
            fps=fps,
            safe_lead_in_frames=lead_in,
            future_frame_offsets=offsets,
        )

        n_frames = int(q_sdk.shape[0])
        entries.append(
            {
                "name": name,
                "source_dataset": DEMO_HF_REPO,
                "source_file": repo_file,
                "segment_index": seg_idx,
                "description": description,
                "fps": fps,
                "num_frames": n_frames,
                "duration_s": round(n_frames / fps, 3),
                "npz_file": npz_path.name,
                "npz_sha256": sha256_file(npz_path),
                "bin_file": bin_path.name,
                "bin_sha256": sha256_file(bin_path),
            }
        )
        print(
            f"[demo] Exported {name:20s} ({n_frames} frames, {n_frames / fps:.1f}s) from {repo_file}",
            flush=True,
        )

    pack_manifest = {
        "schema": "flashmimic.motion_pack.v1",
        "source_dataset": DEMO_HF_REPO,
        "fps": fps,
        "control_dt": 0.02,
        "future_frame_offsets": offsets,
        "binary_format": {
            "magic": "FBM1",
            "version": 1,
            "header_bytes": 64,
            "record_floats": 792,
            "record_layout": "q_ref_policy[29], dq_ref_policy[29], root_quat_ref_wxyz[4], goal_vec[730]",
            "endianness": "little",
        },
        "joint_order_sdk": list(contract.SONIC_JOINT_ORDER),
        "joint_order_policy": list(contract.SONIC_POLICY_JOINT_ORDER),
        "clips": entries,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(pack_manifest, indent=2) + "\n", encoding="utf-8")

    out_display = str(output_dir)
    print(f"[demo] Ready: {manifest_path} ({len(entries)} clips, 50 Hz, 1.0 s multi-scale lookahead)", flush=True)
    print(
        f"[demo] Next steps:\n"
        f"  uv run flashmimic-sim2sim --policy-dir weights/downloaded/g1_default_ema "
        f"--motion-dir {out_display} --output-dir runs/sim2sim_demo\n"
        f"  uv run python deploy/sim2sim_viser.py --policy-dir weights/downloaded/g1_default_ema "
        f"--motion {out_display}/manifest.json --host 127.0.0.1 --port 8080",
        flush=True,
    )
    return {
        "schema": "flashmimic.demo_pack.v1",
        "source_dataset": DEMO_HF_REPO,
        "output_dir": str(out_dir),
        "manifest": str(manifest_path),
        "future_frame_offsets": offsets,
        "clips": len(entries),
        "total_frames": sum(int(e["num_frames"]) for e in entries),
    }
