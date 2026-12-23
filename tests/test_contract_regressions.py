"""End-to-end 0-GPU CPU regression tests for data integrity, mirror guards, eval, export, and CLI contracts."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CHECK_CONTRACT = REPO_ROOT / ".agents/skills/flashmimic/scripts/check_contract.py"
CHECK_EVAL = REPO_ROOT / ".agents/skills/flashmimic/scripts/check_eval.py"

from flashmimic.cli import export as cli_export  # noqa: E402
from flashmimic.cli import prepare_data as cli_prepare_data  # noqa: E402
from flashmimic.cli import train as cli_train  # noqa: E402
from flashmimic.config import load_config  # noqa: E402
from flashmimic.data.motion_store import SMPL_SHAPES  # noqa: E402
from flashmimic.data.robot_motions import ROBOT_FIELD_SHAPES  # noqa: E402
from flashmimic.robots import G1, T800  # noqa: E402
from flashmimic.engine.motion import load_store_tensor, pack_store  # noqa: E402
from flashmimic.engine.runner import (  # noqa: E402
    AssetSpec,
    TrainingRunner,
    _build_verified_sampler,
    _resolve_assets_motion,
    validate_training_config,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_headless_g1_xml(
    out_xml: Path,
    *,
    left_hip_pitch_kp: float | None = None,
    left_hip_pitch_gear: float | None = None,
    left_hip_pitch_forcelimited: str | None = None,
) -> Path:
    src_xml = REPO_ROOT / "src/flashmimic/assets/g1/g1_flashmimic.xml"
    loco_xml = REPO_ROOT / "src/flashmimic/assets/g1/locomotion_task.xml"
    root = ET.parse(src_xml).getroot()
    opt = root.find("option")
    if opt is not None:
        opt.set("timestep", "0.005")
        opt.set("integrator", "implicitfast")
    for asset in list(root.findall("asset")):
        for mesh in list(asset.findall("mesh")):
            asset.remove(mesh)
    for parent in root.iter():
        for child in list(parent):
            if child.tag == "geom" and child.get("class") == "visual":
                parent.remove(child)
    for pos in root.findall(".//actuator/position"):
        if pos.get("name") == "left_hip_pitch_joint":
            if left_hip_pitch_kp is not None:
                pos.set("kp", str(left_hip_pitch_kp))
            if left_hip_pitch_gear is not None:
                pos.set("gear", str(left_hip_pitch_gear))
            if left_hip_pitch_forcelimited is not None:
                pos.set("forcelimited", str(left_hip_pitch_forcelimited))
    wb = root.find("worldbody")
    assert wb is not None
    ET.SubElement(wb, "geom", {"name": "floor", "type": "plane", "size": "0 0 0.05"})
    loco_root = ET.parse(loco_xml).getroot()
    kf = loco_root.find("keyframe")
    if kf is not None:
        root.append(deepcopy(kf))
    out_xml.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")
    return out_xml


def _make_headless_t800_xml(out_xml: Path) -> Path:
    src_xml = REPO_ROOT / "src/flashmimic/assets/t800/t800_sonic.xml"
    root = ET.parse(src_xml).getroot()
    asset = root.find("asset")
    if asset is not None:
        for child in list(asset):
            if child.tag in ("include", "mesh"):
                asset.remove(child)
    for parent in root.iter():
        for child in list(parent):
            if child.tag == "geom" and child.get("class") == "visual":
                parent.remove(child)
    actuators = ET.SubElement(root, "actuator")
    for name, kp, kd, limit in zip(T800.joints, T800.kp, T800.kd, T800.efforts, strict=True):
        ET.SubElement(
            actuators,
            "position",
            name=name,
            joint=name,
            kp=str(kp),
            kv=str(kd),
            forcerange=f"{-limit} {limit}",
        )
    out_xml.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")
    return out_xml


def _build_prepared_motion_store(
    root_dir: Path,
    *,
    num_frames_per_clip: list[int],
    joint0_values: list[float],
    include_source_clip_id: bool = True,
    source_clip_ids: list[int] | None = None,
    clip_ids: list[str] | None = None,
) -> tuple[Path, Path]:
    """Create a valid ``unilab.sonic.motion`` store + contiguous mmap sidecar via ``flashmimic-prepare-data``."""
    store_dir = root_dir / "store"
    clips_dir = store_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    all_shapes = ROBOT_FIELD_SHAPES | SMPL_SHAPES
    clip_entries = []
    for idx, (n_frames, j0) in enumerate(zip(num_frames_per_clip, joint0_values, strict=True)):
        clip_path = clips_dir / f"{idx:06d}.npz"
        arrays: dict[str, np.ndarray] = {"fps": np.asarray(50, dtype=np.int32)}
        for name, tail in all_shapes.items():
            arr = np.zeros((n_frames, *tail), dtype=np.float32)
            if name in ("root_quat", "body_quat_w"):
                arr[..., 0] = 1.0
            elif name in ("root_pos", "body_pos_w"):
                arr[..., 2] = 0.793
            elif name == "joint_pos":
                arr[:, 0] = float(j0)
            arrays[name] = arr
        np.savez(clip_path, **arrays)
        entry: dict[str, object] = {
            "id": clip_ids[idx] if clip_ids is not None else f"clip_{idx}",
            "path": f"clips/{idx:06d}.npz",
            "num_frames": int(n_frames),
            "fps": 50,
            "sha256": _sha256_file(clip_path),
            "has_smpl": False,
        }
        if include_source_clip_id:
            entry["source_clip_id"] = int(source_clip_ids[idx] if source_clip_ids is not None else idx)
        clip_entries.append(entry)

    manifest = {
        "schema": "unilab.sonic.motion",
        "version": 1,
        "fps": 50,
        "joint_order": list(G1.joints),
        "body_order": list(G1.bodies),
        "fields": [
            {"name": name, "dtype": "float32", "shape": ["num_frames", *tail]}
            for name, tail in all_shapes.items()
        ],
        "clips": clip_entries,
    }
    manifest_path = store_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    mmap_dir = root_dir / "mmap"
    assert cli_prepare_data.main(["mmap", "--manifest", str(manifest_path), "--output", str(mmap_dir)]) == 0
    receipt_path = root_dir / "verify_receipt.json"
    assert (
        cli_prepare_data.main(
            [
                "verify",
                "--manifest",
                str(manifest_path),
                "--mmap",
                str(mmap_dir),
                "--receipt",
                str(receipt_path),
            ]
        )
        == 0
    )
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["mmap_bitwise_equal_to_store"] is True
    return manifest_path, mmap_dir


def test_store_manifest_binding_rejects_swapped_same_shape_store(tmp_path: Path) -> None:
    manifest_a, mmap_a = _build_prepared_motion_store(
        tmp_path / "corpus_a", num_frames_per_clip=[120], joint0_values=[0.25]
    )
    manifest_b, mmap_b = _build_prepared_motion_store(
        tmp_path / "corpus_b", num_frames_per_clip=[120], joint0_values=[0.50]
    )

    # Positive control: paired manifest A + mmap A succeeds with exact joint0 == 0.25.
    ref_a, ends_a = load_store_tensor(mmap_a, manifest_a, spec=G1, device="cpu")
    assert tuple(ref_a.shape) == (120, G1.ref_width)
    assert ends_a.tolist() == [120]
    assert float(ref_a[0, 182].item()) == pytest.approx(0.25)

    # Negative: same-shape 120-frame store B paired with manifest A MUST fail closed!
    with pytest.raises(ValueError, match="source_manifest.sha256 mismatch"):
        load_store_tensor(mmap_b, manifest_a, spec=G1, device="cpu")
    with pytest.raises(ValueError, match="source_manifest.sha256 mismatch"):
        pack_store(tmp_path / "bad.npy", mmap_b, manifest_a, spec=G1, create=True)

    # Also verify runner _resolve_assets_motion rejects the swapped store before world setup.
    cfg = load_config("configs/g1_default.yaml")
    resolved = validate_training_config(
        cfg, allow_uniform_fallback=True, require_runnable=True, verify_paths=False
    )
    bad_assets = AssetSpec(
        backend="native",
        motion_store_dir=mmap_b,
        motion_manifest_path=manifest_a,
        use_cuda_graph=False,
    )
    with pytest.raises(ValueError, match="source_manifest.sha256 mismatch"):
        _resolve_assets_motion(resolved, bad_assets, "cpu")

    # Negative: same-shape single-array replacement (copy of valid A with B's arrays/joint_pos.npy)
    # MUST fail closed on per-array SHA-256 BEFORE torch.empty allocates!
    tampered_a = tmp_path / "mmap_a_tampered"
    shutil.copytree(mmap_a, tampered_a)
    shutil.copyfile(mmap_b / "arrays" / "joint_pos.npy", tampered_a / "arrays" / "joint_pos.npy")
    empty_calls = 0
    real_torch_empty = torch.empty

    def _counting_empty(*args, **kwargs):
        nonlocal empty_calls
        empty_calls += 1
        return real_torch_empty(*args, **kwargs)

    orig_empty = torch.empty
    torch.empty = _counting_empty  # type: ignore[assignment]
    try:
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            load_store_tensor(tampered_a, manifest_a, spec=G1, device="cpu")
    finally:
        torch.empty = orig_empty  # type: ignore[assignment]
    assert empty_calls == 0
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pack_store(tmp_path / "bad_single_array.npy", tampered_a, manifest_a, spec=G1, create=True)
    bad_single_assets = AssetSpec(
        backend="native",
        motion_store_dir=tampered_a,
        motion_manifest_path=manifest_a,
        use_cuda_graph=False,
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _resolve_assets_motion(resolved, bad_single_assets, "cpu")

    # Negative: corrupted metadata frame_count or truncated array also fails closed.
    meta_b_path = mmap_b / "metadata.json"
    meta_b = json.loads(meta_b_path.read_text(encoding="utf-8"))
    meta_b["frame_count"] = 119
    meta_b_path.write_text(json.dumps(meta_b), encoding="utf-8")
    with pytest.raises(ValueError, match="frame_count"):
        load_store_tensor(mmap_b, manifest_b, spec=G1, device="cpu")


def test_prepare_data_verify_to_train_contract_and_order_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Prepared store with integer source_clip_id binds directly into PrototypeCriticalSampling.
    manifest_id, mmap_id = _build_prepared_motion_store(
        tmp_path / "with_ids",
        num_frames_per_clip=[60, 80],
        joint0_values=[0.1, 0.2],
        include_source_clip_id=True,
    )
    core_id = tmp_path / "core_ids.json"
    core_id.write_text(json.dumps({"eligible": [0, 1], "core": [0]}), encoding="utf-8")
    core_id_sha = _sha256_file(core_id)

    # CLI --validate-only accepts custom --core-index + --source-core-sha256 + --mmap-sidecar.
    rc = cli_train.main(
        [
            "--config",
            "configs/g1_default.yaml",
            "--motion-manifest",
            str(manifest_id),
            "--mmap-sidecar",
            str(mmap_id),
            "--core-index",
            str(core_id),
            "--source-core-sha256",
            core_id_sha,
            "--validate-only",
        ]
    )
    assert rc == 0

    # CLI rejects conflicting --motion-store-dir vs --mmap-sidecar.
    rc_conflict = cli_train.main(
        [
            "--config",
            "configs/g1_default.yaml",
            "--motion-store-dir",
            str(mmap_id),
            "--mmap-sidecar",
            str(tmp_path / "other"),
            "--allow-uniform-fallback",
            "--validate-only",
        ]
    )
    assert rc_conflict == 2

    # Verify CLI --mmap-sidecar and FLASHMIMIC_GLOBAL_MMAP_SIDECAR actually reach AssetSpec.motion_store_dir.
    captured_assets: list[AssetSpec] = []

    def _fake_run_training(resolved_cfg, *, assets=None, **kwargs):
        del resolved_cfg, kwargs
        assert assets is not None
        captured_assets.append(assets)
        return SimpleNamespace(
            clock=SimpleNamespace(to_dict=lambda: {"critic_updates": 0}),
            saved_artifacts={},
            warnings=(),
        )

    monkeypatch.setattr(cli_train, "run_training", _fake_run_training)
    rc_cli_mmap = cli_train.main(
        [
            "--config",
            "configs/g1_default.yaml",
            "--motion-manifest",
            str(manifest_id),
            "--mmap-sidecar",
            str(mmap_id),
            "--core-index",
            str(core_id),
            "--source-core-sha256",
            core_id_sha,
        ]
    )
    assert rc_cli_mmap == 0
    assert captured_assets[-1].motion_store_dir == mmap_id.resolve()

    # Now bind via _resolve_assets_motion + _build_verified_sampler end-to-end!
    cfg_bound = load_config(
        "configs/g1_default.yaml",
        motion_manifest=manifest_id,
        mmap_sidecar=mmap_id,
        core_index=core_id,
        source_core_sha256=core_id_sha,
    )
    resolved_bound = validate_training_config(cfg_bound, require_runnable=True, verify_paths=True)
    ref, ends, clip_ids = _resolve_assets_motion(resolved_bound, captured_assets[-1], "cpu")
    assert clip_ids == [0, 1]
    sampler, meta = _build_verified_sampler(
        resolved_bound, ref, ends, captured_assets[-1], corpus_clip_ids=clip_ids
    )
    assert type(sampler).__name__ == "PrototypeCriticalSampling"
    assert meta is not None and meta["core_positions"] == [0]

    # Env var FLASHMIMIC_GLOBAL_MMAP_SIDECAR also populates motion_store_dir.
    monkeypatch.setenv("FLASHMIMIC_GLOBAL_MMAP_SIDECAR", str(mmap_id))
    rc_env_mmap = cli_train.main(
        [
            "--config",
            "configs/g1_default.yaml",
            "--motion-manifest",
            str(manifest_id),
            "--core-index",
            str(core_id),
            "--source-core-sha256",
            core_id_sha,
        ]
    )
    assert rc_env_mmap == 0
    assert captured_assets[-1].motion_store_dir == mmap_id.resolve()

    # 2. String-only manifest (no source_clip_id): unverified monotonic [0, 1] AND standalone
    # self-derived --expected-eligible-sha256 MUST BOTH FAIL CLOSED!
    manifest_str, mmap_str = _build_prepared_motion_store(
        tmp_path / "str_only",
        num_frames_per_clip=[60, 80],
        joint0_values=[0.5, 0.25],
        include_source_clip_id=False,
        clip_ids=["B", "A"],
    )
    assets_unverified = AssetSpec(
        backend="native",
        motion_store_dir=mmap_str,
        motion_manifest_path=manifest_str,
        use_cuda_graph=False,
    )
    ref_s, ends_s, ids_s = _resolve_assets_motion(resolved_bound, assets_unverified, "cpu")
    assert ids_s is None
    with pytest.raises(ValueError, match="corpus-bound order proof"):
        _build_verified_sampler(resolved_bound, ref_s, ends_s, assets_unverified, corpus_clip_ids=ids_s)

    # Counterexample: reversed string-only B,A with ONLY self-derived core.eligible SHA MUST STILL BE REJECTED!
    elig_sha = hashlib.sha256(json.dumps([0, 1], separators=(",", ":")).encode()).hexdigest()
    assets_self_digest = AssetSpec(
        backend="native",
        motion_store_dir=mmap_str,
        motion_manifest_path=manifest_str,
        expected_eligible_sha256=elig_sha,
        use_cuda_graph=False,
    )
    with pytest.raises(ValueError, match="corpus-bound order proof"):
        _build_verified_sampler(
            resolved_bound, ref_s, ends_s, assets_self_digest, corpus_clip_ids=None
        )

    # Corpus-bound proof via manifest_sha256 inside core_index.json binds string-only manifest cleanly
    # (and mismatched manifest_sha256 fails closed).
    core_msha = tmp_path / "core_msha.json"
    core_msha.write_text(
        json.dumps({"eligible": [0, 1], "core": [0], "manifest_sha256": _sha256_file(manifest_str)}),
        encoding="utf-8",
    )
    cfg_msha = load_config(
        "configs/g1_default.yaml",
        core_index=core_msha,
        source_core_sha256=_sha256_file(core_msha),
    )
    res_msha = validate_training_config(cfg_msha, require_runnable=True, verify_paths=True)
    sampler_m, _ = _build_verified_sampler(
        res_msha, ref_s, ends_s, assets_unverified, corpus_clip_ids=None
    )
    assert type(sampler_m).__name__ == "PrototypeCriticalSampling"

    # String-only manifest + core.json containing matching string clip_ids also binds cleanly,
    # whereas swapped clip_ids fails closed!
    core_named = tmp_path / "core_named.json"
    core_named.write_text(
        json.dumps({"eligible": [0, 1], "core": [0], "clip_ids": ["B", "A"]}),
        encoding="utf-8",
    )
    cfg_named = load_config(
        "configs/g1_default.yaml",
        core_index=core_named,
        source_core_sha256=_sha256_file(core_named),
    )
    res_named = validate_training_config(cfg_named, require_runnable=True, verify_paths=True)
    sampler_n, _ = _build_verified_sampler(res_named, ref_s, ends_s, assets_unverified, corpus_clip_ids=None)
    assert type(sampler_n).__name__ == "PrototypeCriticalSampling"

    core_swapped = tmp_path / "core_swapped.json"
    core_swapped.write_text(
        json.dumps({"eligible": [0, 1], "core": [0], "clip_ids": ["A", "B"]}),
        encoding="utf-8",
    )
    cfg_swapped = load_config(
        "configs/g1_default.yaml",
        core_index=core_swapped,
        source_core_sha256=_sha256_file(core_swapped),
    )
    res_swapped = validate_training_config(cfg_swapped, require_runnable=True, verify_paths=True)
    with pytest.raises(ValueError, match="string order does not match"):
        _build_verified_sampler(res_swapped, ref_s, ends_s, assets_unverified, corpus_clip_ids=None)

    # 3. Dual-evidence conflict counterexample: manifest (B,1),(A,2) vs core eligible=[1,2], clip_ids=["A","B"]
    # MUST be rejected even though integer source_clip_ids match!
    manifest_dual_bad, mmap_dual_bad = _build_prepared_motion_store(
        tmp_path / "dual_conflict",
        num_frames_per_clip=[60, 60],
        joint0_values=[0.50, 0.25],
        include_source_clip_id=True,
        source_clip_ids=[1, 2],
        clip_ids=["B", "A"],
    )
    core_dual = tmp_path / "core_dual.json"
    core_dual.write_text(
        json.dumps({"eligible": [1, 2], "core": [1], "clip_ids": ["A", "B"]}),
        encoding="utf-8",
    )
    cfg_dual = load_config(
        "configs/g1_default.yaml",
        motion_manifest=manifest_dual_bad,
        mmap_sidecar=mmap_dual_bad,
        core_index=core_dual,
        source_core_sha256=_sha256_file(core_dual),
    )
    res_dual = validate_training_config(cfg_dual, require_runnable=True, verify_paths=True)
    assets_dual = AssetSpec(
        backend="native",
        motion_store_dir=mmap_dual_bad,
        motion_manifest_path=manifest_dual_bad,
        use_cuda_graph=False,
    )
    ref_db, ends_db, ids_db = _resolve_assets_motion(res_dual, assets_dual, "cpu")
    assert ids_db == [1, 2]
    with pytest.raises(ValueError, match="string order does not match"):
        _build_verified_sampler(res_dual, ref_db, ends_db, assets_dual, corpus_clip_ids=ids_db)

    # 4. Legal non-monotonic BA [2, 1] paired with matching [2, 1] core MUST pass preflight AND sampler binding!
    manifest_ba, mmap_ba = _build_prepared_motion_store(
        tmp_path / "legal_ba",
        num_frames_per_clip=[60, 60],
        joint0_values=[0.50, 0.25],
        include_source_clip_id=True,
        source_clip_ids=[2, 1],
        clip_ids=["B", "A"],
    )
    core_ba = tmp_path / "core_ba.json"
    core_ba.write_text(
        json.dumps({"eligible": [2, 1], "core": [2], "clip_ids": ["B", "A"]}),
        encoding="utf-8",
    )
    core_ba_sha = _sha256_file(core_ba)
    assert (
        cli_train.main(
            [
                "--config",
                "configs/g1_default.yaml",
                "--motion-manifest",
                str(manifest_ba),
                "--mmap-sidecar",
                str(mmap_ba),
                "--core-index",
                str(core_ba),
                "--source-core-sha256",
                core_ba_sha,
                "--validate-only",
            ]
        )
        == 0
    )
    cfg_ba = load_config(
        "configs/g1_default.yaml",
        motion_manifest=manifest_ba,
        mmap_sidecar=mmap_ba,
        core_index=core_ba,
        source_core_sha256=core_ba_sha,
    )
    res_ba = validate_training_config(cfg_ba, require_runnable=True, verify_paths=True)
    assets_ba = AssetSpec(
        backend="native",
        motion_store_dir=mmap_ba,
        motion_manifest_path=manifest_ba,
        use_cuda_graph=False,
    )
    ref_ba, ends_ba, ids_ba = _resolve_assets_motion(res_ba, assets_ba, "cpu")
    assert ids_ba == [2, 1]
    sampler_ba, meta_ba = _build_verified_sampler(
        res_ba, ref_ba, ends_ba, assets_ba, corpus_clip_ids=ids_ba
    )
    assert type(sampler_ba).__name__ == "PrototypeCriticalSampling"
    assert meta_ba is not None and meta_ba["core_positions"] == [0]


def test_missing_mirror_support_kwargs_rejected_across_all_validators_and_real_batch(
    tmp_path: Path,
) -> None:
    pytest.importorskip("unilab")
    from flashmimic.algorithms.replay import build_replay_batch_transform

    base_cfg = load_config("configs/g1_default.yaml")
    # Make a runnable full JSON with explicit support_body_names & support_include_log_force.
    full_json = tmp_path / "full_ok.json"
    full_json.write_text(json.dumps(base_cfg, indent=2), encoding="utf-8")

    # 1. Valid full JSON passes runner, CLI, check_contract.py, AND real 2-row ReplayMirrorTransform batch!
    resolved_ok = validate_training_config(
        deepcopy(base_cfg), allow_uniform_fallback=True, require_runnable=True, verify_paths=False
    )
    assert resolved_ok.is_runnable is True
    assert (
        cli_train.main(["--config", str(full_json), "--allow-uniform-fallback", "--validate-only"])
        == 0
    )
    cc_ok = subprocess.run(
        [
            sys.executable,
            str(CHECK_CONTRACT),
            "config",
            str(full_json),
            "--allow-uniform-fallback",
            "--require-runnable",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cc_ok.returncode == 0, cc_ok.stdout + cc_ok.stderr

    rbt_ok = deepcopy(base_cfg["algo"]["algo_params"]["replay_batch_transform"])
    rbt_ok["kwargs"]["fused_cuda"] = False
    tx_ok = build_replay_batch_transform(rbt_ok)
    assert tx_ok is not None
    batch_2 = {
        "obs": torch.zeros((2, G1.actor_dim), dtype=torch.float32),
        "next_obs": torch.zeros((2, G1.actor_dim), dtype=torch.float32),
        "critic": torch.zeros((2, G1.critic_dim(18)), dtype=torch.float32),
        "next_critic": torch.zeros((2, G1.critic_dim(18)), dtype=torch.float32),
        "actions": torch.zeros((2, G1.dof), dtype=torch.float32),
    }
    tx_ok(batch_2)  # Must succeed cleanly on real-shaped 2-row batch!

    # 2. Omitting support_include_log_force OR support_body_names must be rejected by ALL 3 validators!
    for omit_key in ("support_include_log_force", "support_body_names"):
        bad_cfg = deepcopy(base_cfg)
        bad_cfg["algo"]["algo_params"]["replay_batch_transform"]["kwargs"].pop(omit_key, None)
        bad_json = tmp_path / f"omit_{omit_key}.json"
        bad_json.write_text(json.dumps(bad_cfg, indent=2), encoding="utf-8")

        with pytest.raises(ValueError, match=omit_key):
            validate_training_config(
                deepcopy(bad_cfg), allow_uniform_fallback=True, require_runnable=True, verify_paths=False
            )

        rc_bad = cli_train.main(
            ["--config", str(bad_json), "--allow-uniform-fallback", "--validate-only"]
        )
        assert rc_bad == 2

        cc_bad = subprocess.run(
            [
                sys.executable,
                str(CHECK_CONTRACT),
                "config",
                str(bad_json),
                "--allow-uniform-fallback",
                "--require-runnable",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert cc_bad.returncode == 1, f"Expected check_contract.py exit 1 when omitting {omit_key}"
        assert omit_key in cc_bad.stdout

        # Also prove the runtime transform itself would disagree with the 2043D Critic width!
        rbt_bad = deepcopy(bad_cfg["algo"]["algo_params"]["replay_batch_transform"])
        rbt_bad["kwargs"]["fused_cuda"] = False
        tx_bad = build_replay_batch_transform(rbt_bad)
        assert tx_bad is not None
        assert len(tx_bad._maps["critic"][0]) != G1.critic_dim(18)


def test_cpu_evaluate_policy_cli_and_check_eval_end_to_end(tmp_path: Path) -> None:
    pytest.importorskip("unilab")
    pytest.importorskip("omegaconf")
    from flashmimic.algorithms.actors import build_resrms_actor
    from flashmimic.cli import evaluate as cli_evaluate
    from flashmimic.registration import DIRECT_G1_TASK_NAME, DIRECT_T800_TASK_NAME, ensure_registered
    from unilab.base import registry

    ensure_registered()
    g1_cfg = load_config("configs/g1_default.yaml")
    t800_cfg = load_config("configs/t800_default.yaml")
    assert g1_cfg["training"]["task_name"] == DIRECT_G1_TASK_NAME
    assert t800_cfg["training"]["task_name"] == DIRECT_T800_TASK_NAME
    assert registry.contains(DIRECT_G1_TASK_NAME)
    assert registry.contains(DIRECT_T800_TASK_NAME)
    assert "_target_" not in g1_cfg["env"]["actions"]["joint_pos"]
    assert "_target_" not in g1_cfg["env"]["commands"]["motion"]

    # Build headless G1 XML (no external STL meshes required) + FK standing clip.
    xml_path = _make_headless_g1_xml(tmp_path / "g1_headless.xml")
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    d.qpos[2] = 0.793
    d.qpos[3] = 1.0
    mujoco.mj_forward(m, d)
    body_ids = [m.body(b).id for b in G1.bodies]

    n_frames = 8
    clip_dir = tmp_path / "eval_store" / "clips"
    clip_dir.mkdir(parents=True, exist_ok=True)
    clip_npz = clip_dir / "000000.npz"
    bpos = np.tile(d.xpos[body_ids].astype(np.float32)[None], (n_frames, 1, 1))
    bquat = np.tile(d.xquat[body_ids].astype(np.float32)[None], (n_frames, 1, 1))
    bzeros = np.zeros((n_frames, len(G1.bodies), 3), dtype=np.float32)
    qpos = np.tile(d.qpos[7:].astype(np.float32)[None], (n_frames, 1))
    qvel = np.zeros((n_frames, G1.dof), dtype=np.float32)
    np.savez(
        clip_npz,
        fps=np.asarray(50, dtype=np.int32),
        body_pos_w=bpos,
        body_quat_w=bquat,
        body_lin_vel_w=bzeros,
        body_ang_vel_w=bzeros,
        joint_pos=qpos,
        joint_vel=qvel,
    )
    manifest_path = tmp_path / "eval_store" / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema": "unilab.sonic.motion",
                "version": 1,
                "fps": 50,
                "joint_order": list(G1.joints),
                "body_order": list(G1.bodies),
                "clips": [
                    {
                        "id": "stand_0",
                        "path": "clips/000000.npz",
                        "num_frames": n_frames,
                        "fps": 50,
                        "sha256": _sha256_file(clip_npz),
                        "has_smpl": False,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # Create a real portable EMA actor pack (small hidden_dim=64 for rapid CPU eval).
    g1_cfg["algo"]["algo_params"]["actor_config"]["kwargs"].update(hidden_dim=64, num_blocks=1)
    torch.manual_seed(7)
    actor = build_resrms_actor(
        obs_dim=G1.actor_dim,
        action_dim=G1.dof,
        device="cpu",
        goal_dim=G1.goal_dim,
        hidden_dim=64,
        num_blocks=1,
        hyperspherical_norm=True,
    ).eval()
    obs_norm_sd = {
        "_mean": torch.zeros((1, G1.actor_dim), dtype=torch.float32),
        "_std": torch.ones((1, G1.actor_dim), dtype=torch.float32),
        "count": torch.tensor(100, dtype=torch.int64),
    }
    ckpt_path = tmp_path / "actor_ema.pt"
    torch.save(
        {
            "schema": "flashmimic.actor-pack.v1",
            "variant": "g1_default",
            "seed": 7,
            "method": "ema",
            "weight_type": "ema",
            "update_count": 100,
            "actor_semantics": {
                "builder": "flashmimic.algorithms.actors:build_resrms_actor",
                "kwargs": {
                    "goal_dim": G1.goal_dim,
                    "hidden_dim": 64,
                    "num_blocks": 1,
                    "hyperspherical_norm": True,
                },
                "obs_dim": G1.actor_dim,
                "action_dim": G1.dof,
            },
            "actor": actor.state_dict(),
            "obs_normalizer": obs_norm_sd,
            "config": g1_cfg,
        },
        ckpt_path,
    )

    for proto in ("supermimic", "strict"):
        out_dir = tmp_path / f"eval_{proto}"
        rc = cli_evaluate.main(
            [
                "--checkpoint",
                str(ckpt_path),
                "--manifest",
                str(manifest_path),
                "--xml-path",
                str(xml_path),
                "--protocol",
                proto,
                "--device",
                "cpu",
                "--output-dir",
                str(out_dir),
            ]
        )
        assert rc == 0
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary["formal_complete"] is True
        assert summary["protocol_metadata"]["backend"] == "mujoco_cpu"
        eval_summary_path = out_dir / "eval_summary.json"
        assert eval_summary_path.is_file()

        # Verify eval_summary.json passes check_eval.py --require-pd-aligned directly!
        chk = subprocess.run(
            [sys.executable, str(CHECK_EVAL), str(eval_summary_path), "--require-pd-aligned"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert chk.returncode == 0, chk.stdout + chk.stderr
        assert json.loads(chk.stdout)["ok"] is True

    # Partial horizon (--max-steps 2): fails strict check_eval without --allow-unresolved, passes with it!
    out_part = tmp_path / "eval_partial"
    assert (
        cli_evaluate.main(
            [
                "--checkpoint",
                str(ckpt_path),
                "--manifest",
                str(manifest_path),
                "--xml-path",
                str(xml_path),
                "--protocol",
                "strict",
                "--max-steps",
                "2",
                "--device",
                "cpu",
                "--output-dir",
                str(out_part),
            ]
        )
        == 0
    )
    chk_fail = subprocess.run(
        [sys.executable, str(CHECK_EVAL), str(out_part / "eval_summary.json"), "--require-pd-aligned"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert chk_fail.returncode == 1
    chk_allow = subprocess.run(
        [
            sys.executable,
            str(CHECK_EVAL),
            str(out_part / "eval_summary.json"),
            "--require-pd-aligned",
            "--allow-unresolved",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert chk_allow.returncode == 0, chk_allow.stdout + chk_allow.stderr


def test_runner_actor_ema_and_swa_direct_flashmimic_export_gate1(tmp_path: Path) -> None:
    pytest.importorskip("unilab")
    from flashmimic.algorithms.flashsac_learner import SonicFlashSACLearner
    from flashmimic.algorithms.inference import SingleProcessInferenceEngine
    from flashmimic.algorithms.replay import InProcessDeviceReplayBuffer
    from flashmimic.engine.algo import FlashSAC
    from flashmimic.engine.motion import Sampling, WIDTH

    cfg = load_config("configs/g1_robust.yaml")
    cfg["algo"]["num_envs"] = 4
    cfg["algo"]["batch_size"] = 4
    cfg["algo"]["replay_buffer_n"] = 16
    cfg["algo"]["learning_starts"] = 1
    cfg["algo"]["algo_params"]["actor_config"]["kwargs"]["hidden_dim"] = 64
    cfg["algo"]["algo_params"]["actor_config"]["kwargs"]["num_blocks"] = 1
    cfg["training"]["log_dir"] = str(tmp_path / "local_should_be_stripped")
    cfg["env"]["commands"]["motion"]["params"]["motion_file"] = str(tmp_path / "secret_manifest.json")
    cfg["flashmimic"]["swa_clock"] = "updates"
    cfg["flashmimic"]["swa_update_steps"] = [1, 2]
    cfg["flashmimic"]["swa_include_final"] = True
    cfg["flashmimic"]["overlap_streams"] = False
    cfg["training"]["single_process_1g"]["overlap_streams"] = False

    resolved = validate_training_config(
        cfg,
        progress_clock="updates",
        allow_uniform_fallback=True,
        require_runnable=True,
        verify_paths=False,
    )

    torch.manual_seed(17)
    actor_cfg = cfg["algo"]["algo_params"]["actor_config"]
    learner = SonicFlashSACLearner(
        obs_dim=G1.actor_dim,
        action_dim=G1.dof,
        critic_obs_dim=16,
        device="cpu",
        use_amp=False,
        use_compile=False,
        obs_normalization=True,
        actor_config=actor_cfg,
        actor_ema_half_lives=[8000.0],
        critic_hidden_dim=64,
        critic_num_blocks=1,
    )
    ring = InProcessDeviceReplayBuffer(
        capacity=16,
        num_envs=4,
        obs_dim=G1.actor_dim,
        action_dim=G1.dof,
        critic_dim=16,
        sample_count=4,
        batch_size=4,
        device="cpu",
        storage_dtype="float32",
        n_step=1,
    )
    infer = SingleProcessInferenceEngine(
        learner=learner,
        algo_type="flashsac",
        num_envs=4,
        obs_dim=G1.actor_dim,
        action_dim=G1.dof,
        obs_normalization=True,
        use_cudagraph=False,
        use_amp=False,
    )
    # Seed 4 initial transitions so learning_starts=1 is met on step 1.
    ring.add_step(
        torch.zeros((4, G1.actor_dim)),
        torch.zeros((4, G1.dof)),
        torch.zeros(4),
        torch.zeros((4, G1.actor_dim)),
        torch.zeros(4),
        torch.zeros(4),
        critic=torch.zeros((4, 16)),
        next_critic=torch.zeros((4, 16)),
    )

    agent = object.__new__(FlashSAC)
    agent.n = 4
    agent.learning_starts = 1
    agent.env_steps_per_update = 1
    agent.updates_per_env_step = 2
    agent.fused_add_step = False
    agent.fast_pipeline = False
    agent.learner = learner
    agent.ring = ring
    agent.infer = infer
    agent.env_steps = 0
    agent.updates = 0

    def _cpu_step_update(signal_event=None) -> None:
        del signal_event
        agent.updates += 1
        learner.update_count = agent.updates

    agent.update = _cpu_step_update

    world = SimpleNamespace(
        sampler=Sampling(torch.zeros((80, WIDTH)), np.array([40, 80], dtype=np.int64)),
        obs=torch.zeros((4, G1.actor_dim)),
        critic=torch.zeros((4, 16)),
        units=torch.zeros((4, G1.dof)),
        channels=torch.zeros((4, 4)),
        done=torch.zeros(4, dtype=torch.bool),
        timeout=torch.zeros(4, dtype=torch.bool),
        terminal_obs=torch.zeros((4, G1.actor_dim)),
        terminal_critic=torch.zeros((4, 16)),
        acc_weight=torch.tensor(0.0),
        delay_prob_t=torch.tensor(0.0),
        set_delay_prob=lambda p: None,
        check=lambda: None,
    )
    graph = SimpleNamespace(replay=lambda: None)
    run_out = tmp_path / "run_out"
    res = TrainingRunner(
        resolved,
        world=world,
        graph=graph,
        agent=agent,
        prefill_to_learning_starts=False,
        sync_fn=lambda: None,
    ).run(max_updates=2, output_dir=run_out)

    # Verify sanitized config.json & embedded configs on BOTH actor_ema.pt and actor_swa.pt.
    cfg_json = json.loads((run_out / "config.json").read_text(encoding="utf-8"))
    assert cfg_json["config"]["training"]["log_dir"] is None
    assert cfg_json["config"]["env"]["commands"]["motion"]["params"]["motion_file"] is None
    assert "run_config" in res.saved_artifacts

    for ckpt_name in ("actor_ema.pt", "actor_swa.pt"):
        ckpt_file = run_out / ckpt_name
        assert ckpt_file.is_file()
        raw = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        assert raw["schema"] == "flashmimic.actor-pack.v1"
        assert raw["config"]["training"]["log_dir"] is None
        assert raw["config"]["env"]["commands"]["motion"]["params"]["motion_file"] is None

        # Direct README command: flashmimic-export with NO --run-config MUST exit 0 & pass Gate 1!
        bundle_dir = tmp_path / f"bundle_{ckpt_file.stem}"
        rc = cli_export.main(
            [
                "--checkpoint",
                str(ckpt_file),
                "--output-dir",
                str(bundle_dir),
                "--verify-samples",
                "8",
            ]
        )
        assert rc == 0
        report = json.loads((bundle_dir / "export_report.json").read_text(encoding="utf-8"))
        assert report["gate1_policy_random"]["gate1_random_pass"] is True
        assert report["gate1_decoder_random"]["gate1_random_pass"] is True
        assert report["future_frame_offsets"] == [1, 2, 3, 5, 8, 12, 18, 26, 37, 50]
        assert (bundle_dir / "exported/policy.onnx").is_file()
        assert (bundle_dir / "params/deploy.yaml").is_file()


def test_third_party_licenses_and_cli_help_zero_codenames() -> None:
    lic = (REPO_ROOT / "THIRD_PARTY_LICENSES.md").read_text(encoding="utf-8")
    assert "CC BY-NC-ND 4.0" in lic
    assert "Dedicated / Restricted Dataset License" in lic
    assert "LICENSE.md" in lic
    assert "src/flashmimic/assets/t800/LICENSE.txt" in lic
    assert "BSD 3-Clause" in lic
    # Unitree RL Lab must be Apache-2.0.
    unitree_idx = lic.index("unitree_rl_lab")
    assert "Apache-2.0" in lic[unitree_idx : unitree_idx + 250]

    # Verify CLI --help output has zero codenames.
    for mod in ("flashmimic.cli.export", "flashmimic.cli.sim2sim"):
        proc = subprocess.run(
            [sys.executable, "-m", mod, "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert ("model" + "-12") not in proc.stdout.lower()


def test_train_cli_malformed_yaml_returns_exit_2_without_traceback(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "invalid.yaml"
    bad_yaml.write_text("algo: [\n", encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "-m", "flashmimic.cli.train", "--config", str(bad_yaml), "--validate-only"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "ERROR: Invalid configuration" in proc.stderr
    assert "Traceback" not in proc.stderr


def test_mjwarp_direct_eval_env_constructs_and_steps_on_cpu(tmp_path: Path) -> None:
    pytest.importorskip("mujoco_warp")
    pytest.importorskip("warp")
    pytest.importorskip("omegaconf")
    from flashmimic.evaluation.evaluator import _MjwarpDirectEvalEnv
    from flashmimic.engine.motion import pack

    xml_path = _make_headless_g1_xml(tmp_path / "g1_mjwarp.xml")
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "stand"))
    mujoco.mj_forward(m, d)
    body_ids = [m.body(b).id for b in G1.bodies]
    n_frames = 6
    ref_np = pack(
        {
            "body_pos_w": np.tile(d.xpos[body_ids].astype(np.float32)[None], (n_frames, 1, 1)),
            "body_quat_w": np.tile(d.xquat[body_ids].astype(np.float32)[None], (n_frames, 1, 1)),
            "body_lin_vel_w": np.zeros((n_frames, len(G1.bodies), 3), dtype=np.float32),
            "body_ang_vel_w": np.zeros((n_frames, len(G1.bodies), 3), dtype=np.float32),
            "joint_pos": np.tile(d.qpos[7:].astype(np.float32)[None], (n_frames, 1)),
            "joint_vel": np.zeros((n_frames, G1.dof), dtype=np.float32),
        },
        spec=G1,
    )
    cfg = load_config("configs/g1_default.yaml")
    env = _MjwarpDirectEvalEnv(
        xml_path,
        ref_np,
        np.asarray([n_frames], dtype=np.int64),
        cfg,
        spec=G1,
        device=torch.device("cpu"),
    )
    try:
        env.init_state()
        assert env.state.obs["obs"].shape == (1, G1.actor_dim)
        assert bool(torch.isfinite(env.state.obs["obs"]).all())
        state = env.step(torch.zeros((1, G1.dof), dtype=torch.float32))
        assert state.obs["obs"].shape == (1, G1.actor_dim)
        assert bool(torch.isfinite(state.obs["obs"]).all())
        assert bool(torch.isfinite(env.command.robot_body_pos_w).all())
        assert bool(torch.isfinite(env.command.robot_body_quat_w).all())
        assert int(env.command.time_steps[0].item()) == 1
    finally:
        env.close()


def test_cpu_eval_env_post_step_fk_consistency_zero_lag(tmp_path: Path) -> None:
    pytest.importorskip("omegaconf")
    from flashmimic.evaluation.evaluator import _CpuMujocoEvalEnv
    from flashmimic.engine.motion import pack

    xml_path = _make_headless_g1_xml(tmp_path / "g1_fk.xml")
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "stand"))
    mujoco.mj_forward(m, d)
    body_ids = np.array([m.body(b).id for b in G1.bodies], dtype=np.int64)
    n_frames = 10
    ref_np = pack(
        {
            "body_pos_w": np.tile(d.xpos[body_ids].astype(np.float32)[None], (n_frames, 1, 1)),
            "body_quat_w": np.tile(d.xquat[body_ids].astype(np.float32)[None], (n_frames, 1, 1)),
            "body_lin_vel_w": np.zeros((n_frames, len(G1.bodies), 3), dtype=np.float32),
            "body_ang_vel_w": np.zeros((n_frames, len(G1.bodies), 3), dtype=np.float32),
            "joint_pos": np.tile(d.qpos[7:].astype(np.float32)[None], (n_frames, 1)),
            "joint_vel": np.zeros((n_frames, G1.dof), dtype=np.float32),
        },
        spec=G1,
    )
    cfg = load_config("configs/g1_default.yaml")
    env = _CpuMujocoEvalEnv(xml_path, ref_np, np.asarray([n_frames], dtype=np.int64), cfg, spec=G1)
    env.init_state()

    d_check = mujoco.MjData(m)
    torch.manual_seed(99)
    for _ in range(4):
        act = 0.5 * torch.randn((1, G1.dof), dtype=torch.float32).clamp(-1.0, 1.0)
        env.step(act)
        # Independently compute forward kinematics from the exact post-step qpos at t = 20*k ms.
        d_check.qpos[:] = env._datas[0].qpos
        mujoco.mj_kinematics(m, d_check)
        pos_diff = np.max(
            np.abs(env.command.robot_body_pos_w[0].numpy() - d_check.xpos[body_ids].astype(np.float32))
        )
        quat_diff = np.max(
            np.abs(env.command.robot_body_quat_w[0].numpy() - d_check.xquat[body_ids].astype(np.float32))
        )
        assert pos_diff < 1e-6, f"Detected post-step FK position lag: {pos_diff} m"
        assert quat_diff < 1e-6, f"Detected post-step FK quaternion lag: {quat_diff}"


def test_unaligned_pd_xml_rejected_and_honest_cohort_scope(tmp_path: Path) -> None:
    pytest.importorskip("unilab")
    pytest.importorskip("omegaconf")
    from flashmimic.algorithms.actors import build_resrms_actor
    from flashmimic.cli import evaluate as cli_evaluate

    good_xml = _make_headless_g1_xml(tmp_path / "g1_good_pd.xml")
    bad_xml = _make_headless_g1_xml(tmp_path / "g1_bad_pd.xml", left_hip_pitch_kp=9.9098)

    m = mujoco.MjModel.from_xml_path(str(good_xml))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "stand"))
    mujoco.mj_forward(m, d)
    body_ids = [m.body(b).id for b in G1.bodies]

    # Two-clip manifest so evaluating --max-clips 1 tests subset disclosure (full_corpus_survival == False).
    clip_dir = tmp_path / "store" / "clips"
    clip_dir.mkdir(parents=True, exist_ok=True)
    clips_meta = []
    for i in range(2):
        cp = clip_dir / f"{i:06d}.npz"
        np.savez(
            cp,
            fps=np.asarray(50, dtype=np.int32),
            body_pos_w=np.tile(d.xpos[body_ids].astype(np.float32)[None], (6, 1, 1)),
            body_quat_w=np.tile(d.xquat[body_ids].astype(np.float32)[None], (6, 1, 1)),
            body_lin_vel_w=np.zeros((6, len(G1.bodies), 3), dtype=np.float32),
            body_ang_vel_w=np.zeros((6, len(G1.bodies), 3), dtype=np.float32),
            joint_pos=np.tile(d.qpos[7:].astype(np.float32)[None], (6, 1)),
            joint_vel=np.zeros((6, G1.dof), dtype=np.float32),
        )
        clips_meta.append(
            {
                "id": f"clip_{i}",
                "path": f"clips/{i:06d}.npz",
                "num_frames": 6,
                "fps": 50,
                "sha256": _sha256_file(cp),
                "has_smpl": False,
            }
        )
    manifest_p = tmp_path / "store" / "manifest.json"
    manifest_p.write_text(
        json.dumps(
            {
                "schema": "unilab.sonic.motion",
                "version": 1,
                "fps": 50,
                "joint_order": list(G1.joints),
                "body_order": list(G1.bodies),
                "clips": clips_meta,
            }
        ),
        encoding="utf-8",
    )

    g1_cfg = load_config("configs/g1_default.yaml")
    g1_cfg["algo"]["algo_params"]["actor_config"]["kwargs"].update(hidden_dim=64, num_blocks=1)
    torch.manual_seed(11)
    actor = build_resrms_actor(
        obs_dim=G1.actor_dim,
        action_dim=G1.dof,
        device="cpu",
        goal_dim=G1.goal_dim,
        hidden_dim=64,
        num_blocks=1,
        hyperspherical_norm=True,
    ).eval()
    ckpt_p = tmp_path / "actor_ema.pt"
    torch.save(
        {
            "schema": "flashmimic.actor-pack.v1",
            "variant": "g1_default",
            "seed": 11,
            "method": "ema",
            "weight_type": "ema",
            "update_count": 10,
            "actor_semantics": {
                "builder": "flashmimic.algorithms.actors:build_resrms_actor",
                "kwargs": {
                    "goal_dim": G1.goal_dim,
                    "hidden_dim": 64,
                    "num_blocks": 1,
                    "hyperspherical_norm": True,
                },
                "obs_dim": G1.actor_dim,
                "action_dim": G1.dof,
            },
            "actor": actor.state_dict(),
            "obs_normalizer": {
                "_mean": torch.zeros((1, G1.actor_dim), dtype=torch.float32),
                "_std": torch.ones((1, G1.actor_dim), dtype=torch.float32),
                "count": torch.tensor(10, dtype=torch.int64),
            },
            "config": g1_cfg,
        },
        ckpt_p,
    )

    # 1. Tampered Kp=9.9098 XML -> pd_aligned MUST be False and check_eval --require-pd-aligned MUST exit 1!
    bad_out = tmp_path / "eval_bad_pd"
    assert (
        cli_evaluate.main(
            [
                "--checkpoint",
                str(ckpt_p),
                "--manifest",
                str(manifest_p),
                "--xml-path",
                str(bad_xml),
                "--max-clips",
                "1",
                "--protocol",
                "strict",
                "--device",
                "cpu",
                "--output-dir",
                str(bad_out),
            ]
        )
        == 0
    )
    bad_es = json.loads((bad_out / "eval_summary.json").read_text(encoding="utf-8"))
    assert bad_es["pd_aligned"] is False
    assert bad_es["actuator_alignment"]["pd_aligned"] is False
    assert any("left_hip_pitch_joint" in msg for msg in bad_es["actuator_alignment"]["mismatches"])
    assert bad_es["comparison_mode"] == "single_policy"
    assert bad_es["cohort_scope"]["full_corpus_survival"] is False
    assert bad_es["cohort_scope"]["common_paired_error"] is False
    chk_bad = subprocess.run(
        [sys.executable, str(CHECK_EVAL), str(bad_out / "eval_summary.json"), "--require-pd-aligned"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert chk_bad.returncode == 1
    assert "pd_aligned" in chk_bad.stdout

    # 2. Canonical XML on subset (--max-clips 1 of 2): pd_aligned=True, full_corpus_survival=False,
    # common_paired_error=False, comparison_mode="single_policy", check_eval --require-pd-aligned -> exit 0!
    good_out = tmp_path / "eval_good_subset"
    assert (
        cli_evaluate.main(
            [
                "--checkpoint",
                str(ckpt_p),
                "--manifest",
                str(manifest_p),
                "--xml-path",
                str(good_xml),
                "--max-clips",
                "1",
                "--protocol",
                "strict",
                "--device",
                "cpu",
                "--output-dir",
                str(good_out),
            ]
        )
        == 0
    )
    good_es = json.loads((good_out / "eval_summary.json").read_text(encoding="utf-8"))
    assert good_es["pd_aligned"] is True
    assert good_es["comparison_mode"] == "single_policy"
    assert good_es["cohort_scope"]["full_corpus_survival"] is False
    assert good_es["cohort_scope"]["common_paired_error"] is False
    chk_good = subprocess.run(
        [sys.executable, str(CHECK_EVAL), str(good_out / "eval_summary.json"), "--require-pd-aligned"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert chk_good.returncode == 0, chk_good.stdout + chk_good.stderr


def test_t800_cpu_evaluate_policy_both_protocols_and_zero_dead_config_funcs(
    tmp_path: Path,
) -> None:
    pytest.importorskip("unilab")
    pytest.importorskip("omegaconf")
    from flashmimic.algorithms.actors import build_resrms_actor
    from flashmimic.cli import evaluate as cli_evaluate

    # 1. Verify zero dead module paths in configs/base.yaml (observations & reward) and all 4 recipes!
    dead_prefixes = (
        "flashmimic.tasks.tensor_observations.",
        "flashmimic.tasks.tensor_terms.",
        "flashmimic.tasks.critic_support.",
    )
    base_doc = yaml.safe_load((REPO_ROOT / "configs/base.yaml").read_text(encoding="utf-8"))
    for grp in base_doc["env"]["observations"].values():
        for term in (grp.get("terms") or {}).values():
            fn = str(term.get("func") or "")
            assert not fn.startswith(dead_prefixes), f"Dead observation func path in base.yaml: {fn}"
    for rterm in base_doc["reward"].values():
        fn = str(rterm.get("func") or "")
        assert not fn.startswith(dead_prefixes), f"Dead reward func path in base.yaml: {fn}"
    for recipe in ("g1_default.yaml", "g1_robust.yaml", "g1_terrain.yaml", "t800_default.yaml"):
        rdoc = yaml.safe_load((REPO_ROOT / "configs" / recipe).read_text(encoding="utf-8"))
        for rk, rv in (rdoc.get("reward_overrides") or {}).items():
            fn = rv.get("func", "") if isinstance(rv, dict) else (rv if rk.endswith(".func") else "")
            assert not str(fn).startswith(dead_prefixes), f"Dead reward_override func in {recipe}: {fn}"

    # 2. Real T800 1545/25 EMA CPU evaluation across BOTH supermimic & strict!
    t800_xml = _make_headless_t800_xml(tmp_path / "t800_headless.xml")
    m = mujoco.MjModel.from_xml_path(str(t800_xml))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "stand"))
    mujoco.mj_forward(m, d)
    body_ids = [m.body(b).id for b in T800.bodies]

    n_frames = 6
    clip_dir = tmp_path / "t800_store" / "clips"
    clip_dir.mkdir(parents=True, exist_ok=True)
    clip_npz = clip_dir / "000000.npz"
    np.savez(
        clip_npz,
        fps=np.asarray(50, dtype=np.int32),
        body_pos_w=np.tile(d.xpos[body_ids].astype(np.float32)[None], (n_frames, 1, 1)),
        body_quat_w=np.tile(d.xquat[body_ids].astype(np.float32)[None], (n_frames, 1, 1)),
        body_lin_vel_w=np.zeros((n_frames, len(T800.bodies), 3), dtype=np.float32),
        body_ang_vel_w=np.zeros((n_frames, len(T800.bodies), 3), dtype=np.float32),
        joint_pos=np.tile(d.qpos[7 : 7 + T800.dof].astype(np.float32)[None], (n_frames, 1)),
        joint_vel=np.zeros((n_frames, T800.dof), dtype=np.float32),
    )
    manifest_p = tmp_path / "t800_store" / "manifest.json"
    manifest_p.write_text(
        json.dumps(
            {
                "schema": "unilab.sonic.motion",
                "version": 1,
                "fps": 50,
                "joint_order": list(T800.joints),
                "body_order": list(T800.bodies),
                "clips": [
                    {
                        "id": "t800_stand_0",
                        "path": "clips/000000.npz",
                        "num_frames": n_frames,
                        "fps": 50,
                        "sha256": _sha256_file(clip_npz),
                        "has_smpl": False,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    t800_cfg = load_config("configs/t800_default.yaml")
    t800_cfg["algo"]["algo_params"]["actor_config"]["kwargs"].update(hidden_dim=64, num_blocks=1)
    torch.manual_seed(23)
    actor = build_resrms_actor(
        obs_dim=T800.actor_dim,
        action_dim=T800.dof,
        device="cpu",
        goal_dim=T800.goal_dim,
        hidden_dim=64,
        num_blocks=1,
        hyperspherical_norm=True,
    ).eval()
    ckpt_p = tmp_path / "t800_actor_ema.pt"
    torch.save(
        {
            "schema": "flashmimic.actor-pack.v1",
            "variant": "t800_default",
            "seed": 23,
            "method": "ema",
            "weight_type": "ema",
            "update_count": 10,
            "actor_semantics": {
                "builder": "flashmimic.algorithms.actors:build_resrms_actor",
                "kwargs": {
                    "goal_dim": T800.goal_dim,
                    "hidden_dim": 64,
                    "num_blocks": 1,
                    "hyperspherical_norm": True,
                },
                "obs_dim": T800.actor_dim,
                "action_dim": T800.dof,
            },
            "actor": actor.state_dict(),
            "obs_normalizer": {
                "_mean": torch.zeros((1, T800.actor_dim), dtype=torch.float32),
                "_std": torch.ones((1, T800.actor_dim), dtype=torch.float32),
                "count": torch.tensor(10, dtype=torch.int64),
            },
            "config": t800_cfg,
        },
        ckpt_p,
    )

    for proto in ("supermimic", "strict"):
        out_dir = tmp_path / f"t800_eval_{proto}"
        rc = cli_evaluate.main(
            [
                "--checkpoint",
                str(ckpt_p),
                "--manifest",
                str(manifest_p),
                "--xml-path",
                str(t800_xml),
                "--protocol",
                proto,
                "--device",
                "cpu",
                "--output-dir",
                str(out_dir),
            ]
        )
        assert rc == 0
        es = json.loads((out_dir / "eval_summary.json").read_text(encoding="utf-8"))
        assert es["pd_aligned"] is True
        assert es["comparison_mode"] == "single_policy"
        assert es["cohort_scope"]["full_corpus_survival"] is True
        assert es["cohort_scope"]["common_paired_error"] is False
        chk = subprocess.run(
            [sys.executable, str(CHECK_EVAL), str(out_dir / "eval_summary.json"), "--require-pd-aligned"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert chk.returncode == 0, chk.stdout + chk.stderr


def test_sim2sim_rejects_mismatched_lookahead_and_default_scene_resolution(
    tmp_path: Path,
) -> None:
    # Run in a fresh zero-trust subprocess (no torch/unilab loaded) so sim2sim_mujoco's boundary holds.
    policy_dir = tmp_path / "policy"
    (policy_dir / "params").mkdir(parents=True)
    multiscale = [1, 2, 3, 5, 8, 12, 18, 26, 37, 50]
    (policy_dir / "params/deploy_meta.yaml").write_text(
        yaml.safe_dump({"control_contract": {"future_frame_offsets": multiscale}}),
        encoding="utf-8",
    )

    fake_wheel_pkg = tmp_path / "fake_site" / "flashmimic"
    (fake_wheel_pkg / "_bundled_deploy").mkdir(parents=True)
    (fake_wheel_pkg / "assets" / "g1").mkdir(parents=True)
    wheel_scene = fake_wheel_pkg / "assets" / "g1" / "scene_flashmimic.xml"
    wheel_scene.write_text("<mujoco/>", encoding="utf-8")

    probe = "\n".join(
        [
            "import sys",
            "from pathlib import Path",
            f"sys.path.insert(0, {str(REPO_ROOT / 'deploy')!r})",
            "import sim2sim_mujoco as s",
            f"pdir = Path({str(policy_dir)!r})",
            f"assert s.verify_motion_pack_lookahead(pdir, {{'future_frame_offsets': {multiscale!r}}}) == {multiscale!r}",
            "try:",
            "    s.verify_motion_pack_lookahead(pdir, {'future_frame_offsets': list(range(1, 11))})",
            "    raise AssertionError('Expected ValueError on mismatched lookahead')",
            "except ValueError as e:",
            "    assert '--run-config' in str(e)",
            "try:",
            "    s.verify_motion_pack_lookahead(pdir, {})",
            "    raise AssertionError('Expected ValueError on missing pack offsets')",
            "except ValueError:",
            "    pass",
            "src_scene = s._default_scene_xml()",
            "assert src_scene.is_file() and src_scene.name == 'scene_flashmimic.xml'",
            f"s.REPO_ROOT = Path({str(tmp_path / 'nonexistent_repo')!r})",
            f"s.SCRIPT_DIR = Path({str(fake_wheel_pkg / '_bundled_deploy')!r})",
            f"assert s._default_scene_xml() == Path({str(wheel_scene)!r})",
            "print('OK')",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "OK" in proc.stdout

    # Also verify check_eval rejects multi-variant 'single_policy' bypass!
    multi_sp = tmp_path / "multi_single_policy.json"
    multi_sp.write_text(
        json.dumps(
            {
                "same_frame_aligned": True,
                "comparison_mode": "single_policy",
                "pd_aligned": True,
                "actuator_alignment": {"profile": "g1_native_pd", "pd_aligned": True},
                "cohort_scope": {"full_corpus_survival": False, "common_paired_error": False},
                "rows": [
                    {
                        "variant": "model_a",
                        "protocol": "strict",
                        "seed": 1,
                        "weight_type": "ema",
                        "total_clips": 10,
                        "passed": 9,
                        "failed": 1,
                        "unresolved": 0,
                        "pass_rate": 90.0,
                        "mpjpe_l_mm": 10.0,
                    },
                    {
                        "variant": "model_b",
                        "protocol": "strict",
                        "seed": 1,
                        "weight_type": "ema",
                        "total_clips": 10,
                        "passed": 8,
                        "failed": 2,
                        "unresolved": 0,
                        "pass_rate": 80.0,
                        "mpjpe_l_mm": 12.0,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    chk_sp = subprocess.run(
        [sys.executable, str(CHECK_EVAL), str(multi_sp), "--require-pd-aligned"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert chk_sp.returncode == 1
    assert "cannot mix multiple variants" in chk_sp.stdout


# ---------------------------------------------------------------------------
# PD alignment, clip integrity, motion provenance, and Sim2Sim boundary checks
# ---------------------------------------------------------------------------


def test_pd_alignment_rejects_gear_and_forcelimited_false(tmp_path: Path) -> None:
    pytest.importorskip("unilab")
    pytest.importorskip("omegaconf")
    from flashmimic.algorithms.actors import build_resrms_actor
    from flashmimic.cli import evaluate as cli_evaluate

    good_xml = _make_headless_g1_xml(tmp_path / "g1_ok.xml")
    gear_xml = _make_headless_g1_xml(tmp_path / "g1_gear01.xml", left_hip_pitch_gear=0.1)
    unlim_xml = _make_headless_g1_xml(tmp_path / "g1_unlim.xml", left_hip_pitch_forcelimited="false")

    # Confirm actual controlled static torques on the compiled XMLs match physical expectations.
    def _static_tau(xml_p: Path, ctrl_val: float) -> float:
        mm = mujoco.MjModel.from_xml_path(str(xml_p))
        dd = mujoco.MjData(mm)
        dd.qpos[:3] = (0.0, 0.0, 2.0)
        dd.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
        dd.qpos[7:] = 0.0
        dd.qvel[:] = 0.0
        dd.ctrl[:] = ctrl_val
        mujoco.mj_forward(mm, dd)
        return float(dd.qfrc_actuator[6])

    assert _static_tau(good_xml, 0.1) == pytest.approx(9.9098, rel=1e-4)
    assert _static_tau(good_xml, 5.0) == pytest.approx(139.0, rel=1e-4)
    assert _static_tau(gear_xml, 0.1) == pytest.approx(0.99098, rel=1e-4)
    assert _static_tau(gear_xml, 5.0) == pytest.approx(13.9, rel=1e-4)
    assert _static_tau(unlim_xml, 5.0) == pytest.approx(495.49, rel=1e-4)

    # Build a valid 1-clip store + real G1 EMA checkpoint.
    m = mujoco.MjModel.from_xml_path(str(good_xml))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "stand"))
    mujoco.mj_forward(m, d)
    body_ids = [m.body(b).id for b in G1.bodies]

    clip_dir = tmp_path / "store" / "clips"
    clip_dir.mkdir(parents=True)
    cp = clip_dir / "000000.npz"
    np.savez(
        cp,
        fps=np.asarray(50, dtype=np.int32),
        body_pos_w=np.tile(d.xpos[body_ids].astype(np.float32)[None], (6, 1, 1)),
        body_quat_w=np.tile(d.xquat[body_ids].astype(np.float32)[None], (6, 1, 1)),
        body_lin_vel_w=np.zeros((6, len(G1.bodies), 3), dtype=np.float32),
        body_ang_vel_w=np.zeros((6, len(G1.bodies), 3), dtype=np.float32),
        joint_pos=np.tile(d.qpos[7:].astype(np.float32)[None], (6, 1)),
        joint_vel=np.zeros((6, G1.dof), dtype=np.float32),
    )
    manifest_p = tmp_path / "store" / "manifest.json"
    manifest_p.write_text(
        json.dumps(
            {
                "schema": "unilab.sonic.motion",
                "version": 1,
                "fps": 50,
                "joint_order": list(G1.joints),
                "body_order": list(G1.bodies),
                "clips": [
                    {
                        "id": "stand_0",
                        "path": "clips/000000.npz",
                        "num_frames": 6,
                        "fps": 50,
                        "sha256": _sha256_file(cp),
                        "has_smpl": False,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    g1_cfg = load_config("configs/g1_default.yaml")
    g1_cfg["algo"]["algo_params"]["actor_config"]["kwargs"].update(hidden_dim=64, num_blocks=1)
    torch.manual_seed(31)
    actor = build_resrms_actor(
        obs_dim=G1.actor_dim,
        action_dim=G1.dof,
        device="cpu",
        goal_dim=G1.goal_dim,
        hidden_dim=64,
        num_blocks=1,
        hyperspherical_norm=True,
    ).eval()
    ckpt_p = tmp_path / "actor_ema.pt"
    torch.save(
        {
            "schema": "flashmimic.actor-pack.v1",
            "variant": "g1_default",
            "seed": 31,
            "method": "ema",
            "weight_type": "ema",
            "update_count": 10,
            "actor_semantics": {
                "builder": "flashmimic.algorithms.actors:build_resrms_actor",
                "kwargs": {
                    "goal_dim": G1.goal_dim,
                    "hidden_dim": 64,
                    "num_blocks": 1,
                    "hyperspherical_norm": True,
                },
                "obs_dim": G1.actor_dim,
                "action_dim": G1.dof,
            },
            "actor": actor.state_dict(),
            "obs_normalizer": {
                "_mean": torch.zeros((1, G1.actor_dim), dtype=torch.float32),
                "_std": torch.ones((1, G1.actor_dim), dtype=torch.float32),
                "count": torch.tensor(10, dtype=torch.int64),
            },
            "config": g1_cfg,
        },
        ckpt_p,
    )

    # Normal XML passes pd_aligned=True & check_eval --require-pd-aligned exit 0.
    ok_out = tmp_path / "eval_ok"
    assert (
        cli_evaluate.main(
            [
                "--checkpoint", str(ckpt_p), "--manifest", str(manifest_p),
                "--xml-path", str(good_xml), "--protocol", "strict",
                "--device", "cpu", "--output-dir", str(ok_out),
            ]
        )
        == 0
    )
    ok_es = json.loads((ok_out / "eval_summary.json").read_text(encoding="utf-8"))
    assert ok_es["pd_aligned"] is True
    assert ok_es["actuator_alignment"]["mismatches"] == []
    assert (
        subprocess.run(
            [sys.executable, str(CHECK_EVAL), str(ok_out / "eval_summary.json"), "--require-pd-aligned"],
            capture_output=True, text=True, check=False,
        ).returncode
        == 0
    )

    # Both gear="0.1" AND forcelimited="false" MUST mark pd_aligned=False and fail check_eval --require-pd-aligned!
    for tag, bad_xml, expect_tok in (
        ("gear", gear_xml, "actuator_gear"),
        ("unlim", unlim_xml, "actuator_forcelimited"),
    ):
        out_dir = tmp_path / f"eval_{tag}"
        assert (
            cli_evaluate.main(
                [
                    "--checkpoint", str(ckpt_p), "--manifest", str(manifest_p),
                    "--xml-path", str(bad_xml), "--protocol", "strict",
                    "--device", "cpu", "--output-dir", str(out_dir),
                ]
            )
            == 0
        )
        es = json.loads((out_dir / "eval_summary.json").read_text(encoding="utf-8"))
        assert es["pd_aligned"] is False
        assert es["actuator_alignment"]["pd_aligned"] is False
        assert any(expect_tok in msg for msg in es["actuator_alignment"]["mismatches"])
        assert any("static qfrc_actuator" in msg for msg in es["actuator_alignment"]["mismatches"])
        chk = subprocess.run(
            [sys.executable, str(CHECK_EVAL), str(out_dir / "eval_summary.json"), "--require-pd-aligned"],
            capture_output=True, text=True, check=False,
        )
        assert chk.returncode == 1


def test_npz_eval_rejects_truncated_and_swapped_clips_and_flags_unverified(
    tmp_path: Path,
) -> None:
    pytest.importorskip("unilab")
    pytest.importorskip("omegaconf")
    from flashmimic.algorithms.actors import build_resrms_actor
    from flashmimic.cli import evaluate as cli_evaluate

    xml_path = _make_headless_g1_xml(tmp_path / "g1.xml")
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "stand"))
    mujoco.mj_forward(m, d)
    body_ids = [m.body(b).id for b in G1.bodies]

    def _write_clip(path: Path, n_frames: int, j0: float) -> None:
        qpos = np.tile(d.qpos[7:].astype(np.float32)[None], (n_frames, 1))
        qpos[:, 0] = float(j0)
        np.savez(
            path,
            fps=np.asarray(50, dtype=np.int32),
            body_pos_w=np.tile(d.xpos[body_ids].astype(np.float32)[None], (n_frames, 1, 1)),
            body_quat_w=np.tile(d.xquat[body_ids].astype(np.float32)[None], (n_frames, 1, 1)),
            body_lin_vel_w=np.zeros((n_frames, len(G1.bodies), 3), dtype=np.float32),
            body_ang_vel_w=np.zeros((n_frames, len(G1.bodies), 3), dtype=np.float32),
            joint_pos=qpos,
            joint_vel=np.zeros((n_frames, G1.dof), dtype=np.float32),
        )

    store_a = tmp_path / "store_a"
    (store_a / "clips").mkdir(parents=True)
    clip_a = store_a / "clips/000000.npz"
    _write_clip(clip_a, 120, 0.25)
    manifest_a = store_a / "manifest.json"
    manifest_a.write_text(
        json.dumps(
            {
                "schema": "unilab.sonic.motion",
                "version": 1,
                "fps": 50,
                "joint_order": list(G1.joints),
                "body_order": list(G1.bodies),
                "clips": [
                    {
                        "id": "A",
                        "path": "clips/000000.npz",
                        "num_frames": 120,
                        "fps": 50,
                        "sha256": _sha256_file(clip_a),
                        "has_smpl": False,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    g1_cfg = load_config("configs/g1_default.yaml")
    g1_cfg["algo"]["algo_params"]["actor_config"]["kwargs"].update(hidden_dim=64, num_blocks=1)
    torch.manual_seed(37)
    actor = build_resrms_actor(
        obs_dim=G1.actor_dim, action_dim=G1.dof, device="cpu",
        goal_dim=G1.goal_dim, hidden_dim=64, num_blocks=1, hyperspherical_norm=True,
    ).eval()
    ckpt_p = tmp_path / "actor_ema.pt"
    torch.save(
        {
            "schema": "flashmimic.actor-pack.v1",
            "variant": "g1_default", "seed": 37, "method": "ema", "weight_type": "ema", "update_count": 10,
            "actor_semantics": {
                "builder": "flashmimic.algorithms.actors:build_resrms_actor",
                "kwargs": {"goal_dim": G1.goal_dim, "hidden_dim": 64, "num_blocks": 1, "hyperspherical_norm": True},
                "obs_dim": G1.actor_dim, "action_dim": G1.dof,
            },
            "actor": actor.state_dict(),
            "obs_normalizer": {
                "_mean": torch.zeros((1, G1.actor_dim), dtype=torch.float32),
                "_std": torch.ones((1, G1.actor_dim), dtype=torch.float32),
                "count": torch.tensor(10, dtype=torch.int64),
            },
            "config": g1_cfg,
        },
        ckpt_p,
    )

    # 1. Intact 120-frame A passes with clip_integrity_verified=True.
    out_ok = tmp_path / "eval_ok"
    assert (
        cli_evaluate.main(
            [
                "--checkpoint", str(ckpt_p), "--manifest", str(manifest_a),
                "--xml-path", str(xml_path), "--protocol", "supermimic",
                "--device", "cpu", "--output-dir", str(out_ok),
            ]
        )
        == 0
    )
    es_ok = json.loads((out_ok / "eval_summary.json").read_text(encoding="utf-8"))
    assert es_ok["clip_integrity_verified"] is True
    assert (
        subprocess.run(
            [sys.executable, str(CHECK_EVAL), str(out_ok / "eval_summary.json"), "--require-pd-aligned"],
            capture_output=True, text=True, check=False,
        ).returncode
        == 0
    )

    # 2. Truncated 3-frame A.npz under untouched manifest A MUST fail closed (exit 2) with NO report written!
    store_trim = tmp_path / "store_trim3"
    shutil.copytree(store_a, store_trim)
    _write_clip(store_trim / "clips/000000.npz", 3, 0.25)
    out_trim = tmp_path / "eval_trim3"
    assert (
        cli_evaluate.main(
            [
                "--checkpoint", str(ckpt_p), "--manifest", str(store_trim / "manifest.json"),
                "--xml-path", str(xml_path), "--protocol", "supermimic",
                "--device", "cpu", "--output-dir", str(out_trim),
            ]
        )
        == 2
    )
    assert not (out_trim / "summary.json").exists()
    assert not (out_trim / "eval_summary.json").exists()

    # 3. Same-shape swapped B.npz (120 frames, j0=0.50) under untouched manifest A MUST fail closed (exit 2)!
    store_swap = tmp_path / "store_swapb"
    shutil.copytree(store_a, store_swap)
    _write_clip(store_swap / "clips/000000.npz", 120, 0.50)
    out_swap = tmp_path / "eval_swapb"
    assert (
        cli_evaluate.main(
            [
                "--checkpoint", str(ckpt_p), "--manifest", str(store_swap / "manifest.json"),
                "--xml-path", str(xml_path), "--protocol", "supermimic",
                "--device", "cpu", "--output-dir", str(out_swap),
            ]
        )
        == 2
    )
    assert not (out_swap / "summary.json").exists()
    assert not (out_swap / "eval_summary.json").exists()

    # 4. Minimal hand-written manifest omitting sha256 & num_frames marks clip_integrity_verified=False
    #    and strict check_eval rejects it!
    store_min = tmp_path / "store_minimal"
    (store_min / "clips").mkdir(parents=True)
    _write_clip(store_min / "clips/000000.npz", 5, 0.25)
    min_manifest = store_min / "manifest.json"
    min_manifest.write_text(
        json.dumps(
            {
                "joint_order": list(G1.joints),
                "body_order": list(G1.bodies),
                "clips": [{"id": "mini", "path": "clips/000000.npz"}],
            }
        ),
        encoding="utf-8",
    )
    out_min = tmp_path / "eval_minimal"
    assert (
        cli_evaluate.main(
            [
                "--checkpoint", str(ckpt_p), "--manifest", str(min_manifest),
                "--xml-path", str(xml_path), "--protocol", "supermimic",
                "--device", "cpu", "--output-dir", str(out_min),
            ]
        )
        == 0
    )
    es_min = json.loads((out_min / "eval_summary.json").read_text(encoding="utf-8"))
    assert es_min["clip_integrity_verified"] is False
    chk_min = subprocess.run(
        [sys.executable, str(CHECK_EVAL), str(out_min / "eval_summary.json"), "--require-pd-aligned"],
        capture_output=True, text=True, check=False,
    )
    assert chk_min.returncode == 1
    assert "clip_integrity_verified" in chk_min.stdout


def test_motion_canonical_paths_full_meta_receipt_and_zero_memmap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_a, mmap_a = _build_prepared_motion_store(
        tmp_path / "A", num_frames_per_clip=[120], joint0_values=[0.25], source_clip_ids=[1]
    )
    _, mmap_b = _build_prepared_motion_store(
        tmp_path / "B", num_frames_per_clip=[120], joint0_values=[0.50], source_clip_ids=[1]
    )
    # Write a real verify_receipt.json INSIDE mmap_a so copies carry it too.
    receipt_a = mmap_a / "verify_receipt.json"
    assert (
        cli_prepare_data.main(
            ["verify", "--manifest", str(manifest_a), "--mmap", str(mmap_a), "--receipt", str(receipt_a)]
        )
        == 0
    )
    rec_doc = json.loads(receipt_a.read_text(encoding="utf-8"))
    assert rec_doc["status"] == "ok"
    assert rec_doc["metadata_sha256"] == _sha256_file(mmap_a / "metadata.json")
    assert rec_doc["source_manifest_sha256"] == _sha256_file(manifest_a)

    # Positive control: valid A with verify_receipt.json loads cleanly with joint0 == 0.25.
    ref_ok, _ = load_store_tensor(mmap_a, manifest_a, spec=G1, device="cpu")
    assert float(ref_ok[0, 182].item()) == pytest.approx(0.25)

    def _assert_zero_memmap_and_empty(bad_store: Path, match_re: str) -> None:
        memmap_calls = 0
        empty_calls = 0
        real_np_load = np.load
        real_empty = torch.empty

        def _spy_load(*args, **kwargs):
            nonlocal memmap_calls
            if kwargs.get("mmap_mode") is not None:
                memmap_calls += 1
            return real_np_load(*args, **kwargs)

        def _spy_empty(*args, **kwargs):
            nonlocal empty_calls
            empty_calls += 1
            return real_empty(*args, **kwargs)

        monkeypatch.setattr(np, "load", _spy_load)
        monkeypatch.setattr(torch, "empty", _spy_empty)
        try:
            with pytest.raises(ValueError, match=match_re):
                load_store_tensor(bad_store, manifest_a, spec=G1, device="cpu")
        finally:
            monkeypatch.undo()
        assert memmap_calls == 0, f"Expected 0 memmap calls before failure, got {memmap_calls}"
        assert empty_calls == 0, f"Expected 0 torch.empty calls before failure, got {empty_calls}"

    # 1. Swap fields.joint_pos <-> fields.joint_vel inside metadata.json (all .npy untouched!) -> 0 memmap, 0 empty, CLI exit 2!
    swap_fields = tmp_path / "swap_fields"
    shutil.copytree(mmap_a, swap_fields)
    (swap_fields / "trusted-receipt.json").unlink()
    (swap_fields / "verify_receipt.json").unlink()
    meta_sf = json.loads((swap_fields / "metadata.json").read_text(encoding="utf-8"))
    meta_sf["fields"]["joint_pos"], meta_sf["fields"]["joint_vel"] = (
        meta_sf["fields"]["joint_vel"],
        meta_sf["fields"]["joint_pos"],
    )
    (swap_fields / "metadata.json").write_text(json.dumps(meta_sf, indent=2), encoding="utf-8")
    _assert_zero_memmap_and_empty(swap_fields, "must strictly equal 'arrays/joint_pos.npy'")
    assert (
        cli_train.main(
            [
                "--config", "configs/g1_default.yaml", "--backend", "native",
                "--motion-manifest", str(manifest_a), "--mmap-sidecar", str(swap_fields),
                "--allow-uniform-fallback", "--max-updates", "1",
            ]
        )
        == 2
    )

    # 2. Tamper schema / version / clip_count / clip_source_ids individually -> 0 memmap, 0 empty, CLI exit 2!
    for field_name, bad_val, match_tok in (
        ("schema", "bad.schema", "schema mismatch"),
        ("version", 2, "version mismatch"),
        ("clip_count", 99, "clip_count"),
        ("clip_source_ids", [2], "clip_source_ids"),
    ):
        bad_meta_dir = tmp_path / f"bad_{field_name}"
        shutil.copytree(mmap_a, bad_meta_dir)
        (bad_meta_dir / "trusted-receipt.json").unlink()
        (bad_meta_dir / "verify_receipt.json").unlink()
        md = json.loads((bad_meta_dir / "metadata.json").read_text(encoding="utf-8"))
        md[field_name] = bad_val
        (bad_meta_dir / "metadata.json").write_text(json.dumps(md, indent=2), encoding="utf-8")
        _assert_zero_memmap_and_empty(bad_meta_dir, match_tok)
        assert (
            cli_train.main(
                [
                    "--config", "configs/g1_default.yaml", "--backend", "native",
                    "--motion-manifest", str(manifest_a), "--mmap-sidecar", str(bad_meta_dir),
                    "--allow-uniform-fallback", "--max-updates", "1",
                ]
            )
            == 2
        )

    # 3. Replace BOTH arrays/joint_pos.npy AND its metadata SHA with B's values while keeping A's verify_receipt.json!
    forged_meta_dir = tmp_path / "forged_with_receipt"
    shutil.copytree(mmap_a, forged_meta_dir)
    (forged_meta_dir / "trusted-receipt.json").unlink()  # Force verify_receipt.json alone to catch it!
    shutil.copyfile(mmap_b / "arrays/joint_pos.npy", forged_meta_dir / "arrays/joint_pos.npy")
    meta_b = json.loads((mmap_b / "metadata.json").read_text(encoding="utf-8"))
    meta_f = json.loads((forged_meta_dir / "metadata.json").read_text(encoding="utf-8"))
    meta_f["fields"]["joint_pos"]["sha256"] = meta_b["fields"]["joint_pos"]["sha256"]
    (forged_meta_dir / "metadata.json").write_text(json.dumps(meta_f, indent=2), encoding="utf-8")
    _assert_zero_memmap_and_empty(forged_meta_dir, "verify_receipt.json.*mismatch")
    assert (
        cli_train.main(
            [
                "--config", "configs/g1_default.yaml", "--backend", "native",
                "--motion-manifest", str(manifest_a), "--mmap-sidecar", str(forged_meta_dir),
                "--allow-uniform-fallback", "--max-updates", "1",
            ]
        )
        == 2
    )

    # 4. Replace 5th consumed array (arrays/joint_pos.npy) -> MUST fail with ZERO memmap & ZERO torch.empty!
    replace_5th = tmp_path / "replace_5th"
    shutil.copytree(mmap_a, replace_5th)
    shutil.copyfile(mmap_b / "arrays/joint_pos.npy", replace_5th / "arrays/joint_pos.npy")
    _assert_zero_memmap_and_empty(replace_5th, "SHA-256 mismatch")


def test_rejects_ordinary_row_index_and_multikey_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flashmimic.engine.runner import _extract_manifest_clip_ids

    # 1. AB & BA stores without source_clip_id, having ONLY ordinary row number "index": 1, 2 -> MUST fail closed!
    core_p = tmp_path / "core_12.json"
    core_p.write_text(json.dumps({"eligible": [1, 2], "core": [1]}), encoding="utf-8")
    core_sha = _sha256_file(core_p)

    for tag, jvals, names in (("AB", [0.25, 0.50], ["A", "B"]), ("BA", [0.50, 0.25], ["B", "A"])):
        m_path, mm_dir = _build_prepared_motion_store(
            tmp_path / f"ord_{tag}",
            num_frames_per_clip=[60, 60],
            joint0_values=jvals,
            include_source_clip_id=False,
            clip_ids=names,
        )
        # Add ordinary row number "index": 1, 2 and rebuild mmap cleanly.
        doc = json.loads(m_path.read_text(encoding="utf-8"))
        for r_i, clip in enumerate(doc["clips"], start=1):
            clip["index"] = r_i
        m_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        mm_ord = tmp_path / f"ord_{tag}_mmap"
        assert cli_prepare_data.main(["mmap", "--manifest", str(m_path), "--output", str(mm_ord)]) == 0
        assert _extract_manifest_clip_ids(m_path) is None

        cfg = load_config(
            "configs/g1_default.yaml",
            motion_manifest=m_path,
            mmap_sidecar=mm_ord,
            core_index=core_p,
            source_core_sha256=core_sha,
        )
        res = validate_training_config(cfg, require_runnable=True, verify_paths=True)
        assets = AssetSpec(
            backend="native", motion_store_dir=mm_ord, motion_manifest_path=m_path, use_cuda_graph=False
        )
        ref, ends, ids = _resolve_assets_motion(res, assets, "cpu")
        assert ids is None
        with pytest.raises(ValueError, match="corpus-bound order proof"):
            _build_verified_sampler(res, ref, ends, assets, corpus_clip_ids=ids)
        assert (
            cli_train.main(
                [
                    "--config", "configs/g1_default.yaml", "--backend", "native",
                    "--motion-manifest", str(m_path), "--mmap-sidecar", str(mm_ord),
                    "--core-index", str(core_p), "--source-core-sha256", core_sha,
                    "--max-updates", "1",
                ]
            )
            == 2
        )

    # 2. Conflicting multi-key row (source_clip_id=[1,2] AND source_idx=[2,1]) -> rejected by BOTH prepare-data AND train!
    m_base, _ = _build_prepared_motion_store(
        tmp_path / "contra",
        num_frames_per_clip=[60, 60],
        joint0_values=[0.25, 0.50],
        include_source_clip_id=True,
        source_clip_ids=[1, 2],
        clip_ids=["A", "B"],
    )
    contra_doc = json.loads(m_base.read_text(encoding="utf-8"))
    contra_doc["clips"][0]["source_idx"] = 2
    contra_doc["clips"][1]["source_idx"] = 1
    m_base.write_text(json.dumps(contra_doc, indent=2) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Conflicting clip source IDs"):
        cli_prepare_data.main(["mmap", "--manifest", str(m_base), "--output", str(tmp_path / "contra_mmap")])
    with pytest.raises(ValueError, match="Conflicting clip source IDs"):
        _extract_manifest_clip_ids(m_base)

    # 3. Legal non-monotonic BA [2,1] with explicit source_clip_id=[2,1] and core=[1] maps to position [1],
    #    and env vars FLASHMIMIC_CORE_INDEX + FLASHMIMIC_SOURCE_CORE_SHA256 work end-to-end.
    m_ba, mm_ba = _build_prepared_motion_store(
        tmp_path / "legal_ba_p1d",
        num_frames_per_clip=[60, 60],
        joint0_values=[0.50, 0.25],
        include_source_clip_id=True,
        source_clip_ids=[2, 1],
        clip_ids=["B", "A"],
    )
    core_ba = tmp_path / "core_ba_p1d.json"
    core_ba.write_text(json.dumps({"eligible": [2, 1], "core": [1]}), encoding="utf-8")
    core_ba_sha = _sha256_file(core_ba)

    monkeypatch.setenv("FLASHMIMIC_CORE_INDEX", str(core_ba))
    monkeypatch.setenv("FLASHMIMIC_SOURCE_CORE_SHA256", core_ba_sha)
    assert cli_train.main(["--config", "configs/g1_default.yaml", "--validate-only"]) == 0
    monkeypatch.delenv("FLASHMIMIC_CORE_INDEX")
    monkeypatch.delenv("FLASHMIMIC_SOURCE_CORE_SHA256")
    assert (
        cli_train.main(["--config", "configs/g1_default.yaml", "--allow-uniform-fallback", "--validate-only"])
        == 0
    )

    cfg_ba = load_config(
        "configs/g1_default.yaml",
        motion_manifest=m_ba, mmap_sidecar=mm_ba, core_index=core_ba, source_core_sha256=core_ba_sha,
    )
    res_ba = validate_training_config(cfg_ba, require_runnable=True, verify_paths=True)
    assets_ba = AssetSpec(
        backend="native", motion_store_dir=mm_ba, motion_manifest_path=m_ba, use_cuda_graph=False
    )
    ref_ba, ends_ba, ids_ba = _resolve_assets_motion(res_ba, assets_ba, "cpu")
    assert ids_ba == [2, 1]
    _, meta_ba = _build_verified_sampler(res_ba, ref_ba, ends_ba, assets_ba, corpus_clip_ids=ids_ba)
    assert meta_ba is not None and meta_ba["core_positions"] == [1]


def test_sim2sim_blocks_single_bin_swap_and_onnx_yaml_conflict_zero_steps(
    tmp_path: Path,
) -> None:
    pytest.importorskip("unilab")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import struct

    from flashmimic.algorithms.actors import build_resrms_actor

    cfg = load_config("configs/g1_default.yaml")
    cfg["algo"]["algo_params"]["actor_config"]["kwargs"].update(hidden_dim=64, num_blocks=1)
    torch.manual_seed(41)
    actor = build_resrms_actor(
        obs_dim=G1.actor_dim, action_dim=G1.dof, device="cpu",
        goal_dim=G1.goal_dim, hidden_dim=64, num_blocks=1, hyperspherical_norm=True,
    ).eval()
    ckpt = tmp_path / "actor_ema.pt"
    torch.save(
        {
            "schema": "flashmimic.actor-pack.v1",
            "variant": "g1_default", "seed": 41, "method": "ema", "weight_type": "ema", "update_count": 10,
            "actor_semantics": {
                "builder": "flashmimic.algorithms.actors:build_resrms_actor",
                "kwargs": {"goal_dim": G1.goal_dim, "hidden_dim": 64, "num_blocks": 1, "hyperspherical_norm": True},
                "obs_dim": G1.actor_dim, "action_dim": G1.dof,
            },
            "actor": actor.state_dict(),
            "obs_normalizer": {
                "_mean": torch.zeros((1, G1.actor_dim), dtype=torch.float32),
                "_std": torch.ones((1, G1.actor_dim), dtype=torch.float32),
                "count": torch.tensor(10, dtype=torch.int64),
            },
            "config": cfg,
        },
        ckpt,
    )
    policy_dir = tmp_path / "policy_bundle"
    assert cli_export.main(["--checkpoint", str(ckpt), "--output-dir", str(policy_dir), "--verify-samples", "4"]) == 0

    def _make_pack(mdir: Path, offsets: list[int], goal_fill: float) -> None:
        mdir.mkdir(parents=True)
        T = 8
        header = struct.pack("<4sIIIIIf36s", b"FBM1", 1, T, 29, 730, 792, 50.0, b"\x00" * 36)
        rec = np.zeros((T, 792), dtype="<f4")
        rec[:, 58] = 1.0
        rec[:, 62:] = np.float32(goal_fill)
        bin_p = mdir / "01_walk_turn_steady.bin"
        bin_p.write_bytes(header + rec.tobytes())
        npz_p = mdir / "01_walk_turn_steady.npz"
        np.savez(
            npz_p,
            root_pos_ref=np.tile(np.array([[0.0, 0.0, 0.793]], dtype=np.float32), (T, 1)),
            root_quat_ref=np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (T, 1)),
            root_lin_vel_ref=np.zeros((T, 3), dtype=np.float32),
            root_ang_vel_ref=np.zeros((T, 3), dtype=np.float32),
            q_ref_sdk=np.zeros((T, 29), dtype=np.float32),
            dq_ref_sdk=np.zeros((T, 29), dtype=np.float32),
            goal_vec=np.full((T, 730), goal_fill, dtype=np.float32),
            future_frame_offsets=np.asarray(offsets, dtype=np.int32),
        )
        (mdir / "manifest.json").write_text(
            json.dumps(
                {
                    "schema": "flashmimic.motion_pack.v1",
                    "fps": 50.0,
                    "future_frame_offsets": offsets,
                    "clips": [
                        {
                            "name": "01_walk_turn_steady",
                            "num_frames": T,
                            "bin_file": bin_p.name,
                            "bin_sha256": _sha256_file(bin_p),
                            "npz_file": npz_p.name,
                            "npz_sha256": _sha256_file(npz_p),
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

    pack_ms = tmp_path / "pack_ms"
    _make_pack(pack_ms, [1, 2, 3, 5, 8, 12, 18, 26, 37, 50], 0.25)
    pack_legacy = tmp_path / "pack_legacy"
    _make_pack(pack_legacy, list(range(1, 11)), 0.75)

    # Case 1: Swap ONLY 01_walk_turn_steady.bin inside pack_ms with pack_legacy's .bin.
    pack_mix = tmp_path / "pack_mix"
    shutil.copytree(pack_ms, pack_mix)
    shutil.copyfile(pack_legacy / "01_walk_turn_steady.bin", pack_mix / "01_walk_turn_steady.bin")

    # Case 2: Keep original multiscale ONNX, tamper deploy_meta.yaml to [1..10], pair with pack_legacy.
    policy_tampered = tmp_path / "policy_tampered"
    shutil.copytree(policy_dir, policy_tampered)
    dm_p = policy_tampered / "params/deploy_meta.yaml"
    dm_doc = yaml.safe_load(dm_p.read_text(encoding="utf-8"))
    dm_doc["control_contract"]["future_frame_offsets"] = list(range(1, 11))
    dm_p.write_text(yaml.safe_dump(dm_doc, sort_keys=False), encoding="utf-8")

    xml_headless = _make_headless_g1_xml(tmp_path / "g1_headless.xml")
    dummy_meshes = tmp_path / "meshes"
    dummy_meshes.mkdir()

    for case_name, pdir, mdir, expect_err in (
        ("single_bin_swap", policy_dir, pack_mix, "bin_sha256 mismatch"),
        ("onnx_yaml_conflict", policy_tampered, pack_legacy, "Conflicting future_frame_offsets|disagrees"),
    ):
        out_dir = tmp_path / f"out_{case_name}"
        probe = "\n".join(
            [
                "import json, sys",
                "import mujoco",
                f"sys.path.insert(0, {str(REPO_ROOT / 'deploy')!r})",
                "import sim2sim_mujoco as s",
                "counts = {'rollouts': 0, 'mj_steps': 0}",
                "orig_rollout = s.run_single_clip_sim2sim",
                "orig_step = mujoco.mj_step",
                "def _spy_rollout(*a, **kw):",
                "    counts['rollouts'] += 1",
                "    return orig_rollout(*a, **kw)",
                "def _spy_step(*a, **kw):",
                "    counts['mj_steps'] += 1",
                "    return orig_step(*a, **kw)",
                "s.run_single_clip_sim2sim = _spy_rollout",
                "mujoco.mj_step = _spy_step",
                f"rc = s.main(['--policy-dir', {str(pdir)!r}, '--motion-dir', {str(mdir)!r}, "
                f"'--scene-xml', {str(xml_headless)!r}, '--mesh-dir', {str(dummy_meshes)!r}, "
                f"'--output-dir', {str(out_dir)!r}, '--safety-guard-mode', 'raw-only', '--latency-iters', '5'])",
                "print('RESULT=' + json.dumps({'rc': rc, **counts}))",
            ]
        )
        proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        line = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT=")][-1]
        res = json.loads(line.split("RESULT=", 1)[1])
        assert res["rc"] == 2
        assert res["rollouts"] == 0
        assert res["mj_steps"] == 0
        assert not (out_dir / "sim2sim_results.json").exists()
        assert any(tok in proc.stderr for tok in expect_err.split("|")), proc.stderr


def test_check_eval_rejects_contradictory_scope_and_counts(tmp_path: Path) -> None:
    base_subset = {
        "schema": "flashmimic.eval-summary.v1",
        "same_frame_aligned": True,
        "rate_unit": "percent",
        "comparison_mode": "single_policy",
        "pd_aligned": True,
        "actuator_alignment": {"profile": "g1_29dof_native_pd", "pd_aligned": True},
        "cohort_scope": {
            "full_corpus_survival": False,
            "common_paired_error": False,
            "evaluated_clips": 1,
            "manifest_total_clips": 2,
            "completed_clips": 0,
        },
        "rows": [
            {
                "variant": "g1_default",
                "protocol": "strict",
                "seed": 7,
                "weight_type": "ema",
                "same_frame_aligned": True,
                "total_clips": 1,
                "passed": 0,
                "failed": 1,
                "unresolved": 0,
                "pass_rate": 0.0,
                "mpjpe_l_mm": 171.7,
                "drift_mm": 136.9,
                "pd_aligned": True,
                "actuator_alignment": {"profile": "g1_29dof_native_pd", "pd_aligned": True},
                "cohort_scope": {
                    "full_corpus_survival": False,
                    "common_paired_error": False,
                    "evaluated_clips": 1,
                    "manifest_total_clips": 2,
                    "completed_clips": 0,
                },
            }
        ],
    }

    # Honest single-policy 1/2 subset passes.
    honest_p = tmp_path / "honest.json"
    honest_p.write_text(json.dumps(base_subset), encoding="utf-8")
    assert (
        subprocess.run(
            [sys.executable, str(CHECK_EVAL), str(honest_p), "--require-pd-aligned"],
            capture_output=True, text=True, check=False,
        ).returncode
        == 0
    )

    # 1. single_policy forging full_corpus_survival=True on 1/2 subset -> MUST exit 1!
    forge_fcs = deepcopy(base_subset)
    forge_fcs["cohort_scope"]["full_corpus_survival"] = True
    forge_fcs["rows"][0]["cohort_scope"]["full_corpus_survival"] = True
    p1 = tmp_path / "forge_fcs.json"
    p1.write_text(json.dumps(forge_fcs), encoding="utf-8")
    r1 = subprocess.run(
        [sys.executable, str(CHECK_EVAL), str(p1), "--require-pd-aligned"],
        capture_output=True, text=True, check=False,
    )
    assert r1.returncode == 1 and "subset coverage" in r1.stdout

    # 2. single_policy forging common_paired_error=True -> MUST exit 1!
    forge_cpe = deepcopy(base_subset)
    forge_cpe["cohort_scope"]["common_paired_error"] = True
    forge_cpe["rows"][0]["cohort_scope"]["common_paired_error"] = True
    p2 = tmp_path / "forge_cpe.json"
    p2.write_text(json.dumps(forge_cpe), encoding="utf-8")
    r2 = subprocess.run(
        [sys.executable, str(CHECK_EVAL), str(p2), "--require-pd-aligned"],
        capture_output=True, text=True, check=False,
    )
    assert r2.returncode == 1 and "common_paired_error=true" in r2.stdout

    # 3. ranking forging both True on 1/2 subset, 0 completed, 1 variant -> MUST exit 1!
    forge_rank = deepcopy(base_subset)
    forge_rank["comparison_mode"] = "ranking"
    forge_rank["cohort_scope"]["full_corpus_survival"] = True
    forge_rank["cohort_scope"]["common_paired_error"] = True
    forge_rank["rows"][0]["cohort_scope"]["full_corpus_survival"] = True
    forge_rank["rows"][0]["cohort_scope"]["common_paired_error"] = True
    p3 = tmp_path / "forge_rank.json"
    p3.write_text(json.dumps(forge_rank), encoding="utf-8")
    r3 = subprocess.run(
        [sys.executable, str(CHECK_EVAL), str(p3), "--require-pd-aligned"],
        capture_output=True, text=True, check=False,
    )
    assert r3.returncode == 1
    out3 = json.loads(r3.stdout)
    assert any("subset coverage" in e for e in out3["errors"])
    assert any("completed" in e for e in out3["errors"])
    assert any("at least 2 distinct variants" in e for e in out3["errors"])

    # 4. ranking with 2 variants, full 2/2 coverage, but 0 completed -> MUST STILL exit 1!
    zero_comp_rank = deepcopy(forge_rank)
    zero_comp_rank["cohort_scope"].update({"evaluated_clips": 2, "manifest_total_clips": 2, "completed_clips": 0})
    zero_comp_rank["rows"][0].update({"total_clips": 2, "passed": 0, "failed": 2})
    zero_comp_rank["rows"][0]["cohort_scope"].update(
        {"evaluated_clips": 2, "manifest_total_clips": 2, "completed_clips": 0}
    )
    row2 = deepcopy(zero_comp_rank["rows"][0])
    row2["variant"] = "baseline"
    zero_comp_rank["rows"].append(row2)
    p4 = tmp_path / "zero_comp_rank.json"
    p4.write_text(json.dumps(zero_comp_rank), encoding="utf-8")
    r4 = subprocess.run(
        [sys.executable, str(CHECK_EVAL), str(p4), "--require-pd-aligned"],
        capture_output=True, text=True, check=False,
    )
    assert r4.returncode == 1 and "completed" in r4.stdout
