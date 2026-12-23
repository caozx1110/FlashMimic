"""0-GPU CPU contract tests for CPU-pinned UVA single ownership, clip exclusion, T800 mmap, and stream capture."""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from flashmimic.cli import prepare_data as cli_prepare_data
from flashmimic.config import load_config
from flashmimic.data.motion_store import SMPL_SHAPES
from flashmimic.data.robot_motions import robot_field_shapes_for_spec
from flashmimic.engine import motion as motion_mod
from flashmimic.engine.runner import AssetSpec, _resolve_assets_motion, validate_training_config
from flashmimic.robots import G1, T800, RobotSpec
import flashmimic.tasks.pinned_motion_table as pmt


def _build_real_mmap_store(
    tmp_path: Path,
    *,
    spec: RobotSpec,
    clips: tuple[tuple[int, float], ...] = ((10, 0.25), (12, 0.75), (8, 0.50)),
) -> tuple[Path, Path]:
    store_dir = tmp_path / f"store_{spec.name}"
    clips_dir = store_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    all_shapes = robot_field_shapes_for_spec(spec) | SMPL_SHAPES
    clip_entries = []
    for idx, (n_frames, val) in enumerate(clips):
        clip_path = clips_dir / f"{idx:06d}.npz"
        arrays: dict[str, np.ndarray] = {"fps": np.asarray(50, dtype=np.int32)}
        for name, tail in all_shapes.items():
            arr = np.zeros((n_frames, *tail), dtype=np.float32)
            if name in ("root_quat", "body_quat_w"):
                arr[..., 0] = 1.0
            elif name in ("root_pos", "body_pos_w"):
                arr[..., 2] = 0.793
            elif name == "joint_pos":
                arr[:, 0] = val
            arrays[name] = arr
        np.savez(clip_path, **arrays)
        clip_entries.append(
            {
                "id": f"clip_{idx}",
                "path": f"clips/{idx:06d}.npz",
                "num_frames": n_frames,
                "fps": 50,
                "sha256": hashlib.sha256(clip_path.read_bytes()).hexdigest(),
                "has_smpl": False,
                "source_clip_id": idx,
            }
        )
    manifest_path = store_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema": "unilab.sonic.motion",
                "version": 1,
                "fps": 50,
                "joint_order": list(spec.joints),
                "body_order": list(spec.bodies),
                "fields": [
                    {"name": name, "dtype": "float32", "shape": ["num_frames", *tail]}
                    for name, tail in all_shapes.items()
                ],
                "clips": clip_entries,
            }
        ),
        encoding="utf-8",
    )
    mmap_dir = tmp_path / f"mmap_{spec.name}"
    receipt_path = tmp_path / f"receipt_{spec.name}.json"
    assert cli_prepare_data.main(["mmap", "--manifest", str(manifest_path), "--output", str(mmap_dir)]) == 0
    assert (
        cli_prepare_data.main(
            ["verify", "--manifest", str(manifest_path), "--mmap", str(mmap_dir), "--receipt", str(receipt_path)]
        )
        == 0
    )
    return manifest_path, mmap_dir


def test_normalize_motion_table_storage() -> None:
    assert pmt.normalize_motion_table_storage(None) == "cuda"
    assert pmt.normalize_motion_table_storage("CUDA") == "cuda"
    assert pmt.normalize_motion_table_storage(" cpu_pinned ") == "cpu_pinned"
    for bad in ("disk", "", 123, True):
        with pytest.raises(ValueError, match="motion_table_storage"):
            pmt.normalize_motion_table_storage(bad)  # type: ignore[arg-type]


def test_pinned_motion_table_validation_and_single_ownership_contract() -> None:
    # Input validation on CPU rejects non-contiguous and non-CUDA targets; empty tensor is a no-op handle.
    t = torch.arange(24, dtype=torch.float32).reshape(6, 4).contiguous()
    empty_handle = pmt.register_cuda_mapped(
        torch.empty((0, 4), dtype=torch.float32), device=torch.device("cuda:0")
    )
    assert empty_handle.registered is False
    assert empty_handle.owns_registration is False
    assert empty_handle.nbytes == 0
    with pytest.raises(ValueError, match="contiguous"):
        pmt.register_cuda_mapped(t.t(), device=torch.device("cuda:0"))
    with pytest.raises(ValueError, match="CUDA target device"):
        pmt.register_cuda_mapped(t, device=torch.device("cpu"))

    # CPU gather fallback parity (both allocated output and pre-allocated out buffer).
    idx = torch.tensor([5, 0, 3, 3], dtype=torch.int64)
    got = pmt.gather_pinned_rows(t, None, idx, device=torch.device("cpu"))
    torch.testing.assert_close(got, t.index_select(0, idx))
    out = torch.empty((4, 4), dtype=torch.float32)
    got_out = pmt.gather_pinned_rows(t, None, idx, device=torch.device("cpu"), out=out)
    assert got_out is out
    torch.testing.assert_close(out, t.index_select(0, idx))

    # HostPinnedMotionHandle owns_registration=False releases range cleanly without calling cudaHostUnregister.
    ptr = int(t.data_ptr())
    nbytes = int(t.numel() * t.element_size())
    tok = object()
    pmt._reserve_host_range(ptr, nbytes, tok)
    handle = pmt.HostPinnedMotionHandle(
        tensor=t,
        host_ptr=ptr,
        device_ptr=ptr,
        nbytes=nbytes,
        registered=True,
        device=torch.device("cuda:0"),
        owns_registration=False,
        owner_token=tok,
    )
    assert handle.registered is True
    assert handle.owns_registration is False
    assert handle.data_ptr() == ptr
    # Overlapping sub-view must be rejected while range is active.
    with pytest.raises(RuntimeError, match="overlaps an active CUDA-mapped registration"):
        pmt._reserve_host_range(int(t[2:5].data_ptr()), int(t[2:5].numel() * t.element_size()), object())
    handle.unregister()
    assert handle.registered is False
    with pytest.raises(RuntimeError, match="already been unregistered"):
        handle.data_ptr()
    # Range is released after unregister so re-reservation succeeds cleanly.
    tok2 = object()
    pmt._reserve_host_range(ptr, nbytes, tok2)
    pmt._release_host_range(ptr, tok2)

    # Verify register_cuda_mapped checks tensor.is_pinned() so already-pinned tensors never call cudaHostRegister.
    reg_src = inspect.getsource(pmt.register_cuda_mapped)
    assert "is_pinned()" in reg_src
    assert "owns_registration" in reg_src


def test_uva_resolvers_preserve_single_unpinned_cpu_allocation_zero_pin_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runner and Direct resolvers must never call pin_memory() or duplicate the host motion table."""
    manifest_path, mmap_dir = _build_real_mmap_store(tmp_path, spec=G1)

    cfg = load_config("configs/g1_rtx4090_24gb.yaml")
    cfg["flashmimic"]["exclude_clip_ids"] = []
    resolved = validate_training_config(cfg, allow_uniform_fallback=True, require_runnable=True)
    assert resolved.motion_table_storage == "cpu_pinned"

    def _forbid_pin_memory(self, *args, **kwargs):
        raise AssertionError("CPU-pinned UVA resolver must not call Tensor.pin_memory() (causes double registration)")

    monkeypatch.setattr(torch.Tensor, "pin_memory", _forbid_pin_memory)

    # 1. File-backed mmap load keeps a single unpinned contiguous CPU float32 buffer.
    ref_file, ends_file, _ = _resolve_assets_motion(
        resolved,
        AssetSpec(
            backend="native",
            motion_store_dir=mmap_dir,
            motion_manifest_path=manifest_path,
        ),
        "cuda:0",
    )
    assert ref_file.device.type == "cpu"
    assert ref_file.is_pinned() is False
    assert ref_file.is_contiguous() is True
    assert ref_file.dtype == torch.float32
    assert ends_file.tolist() == [10, 22, 30]

    # 2. In-memory motion_ref preserves the exact same data_ptr() (zero duplicate host buffer).
    orig_ptr = int(ref_file.data_ptr())
    ref_mem, ends_mem, _ = _resolve_assets_motion(
        resolved,
        AssetSpec(
            backend="native",
            motion_ref=ref_file,
            motion_ends=ends_file,
        ),
        "cuda:0",
    )
    assert ref_mem.device.type == "cpu"
    assert ref_mem.is_pinned() is False
    assert int(ref_mem.data_ptr()) == orig_ptr
    assert ends_mem.tolist() == [10, 22, 30]

    # 3. Direct env resolver preserves the exact same single-ownership invariant.
    pytest.importorskip("warp")
    pytest.importorskip("mujoco_warp")
    from flashmimic.engine import unilab_direct

    d_ref, d_ends = unilab_direct._resolve_motion_tensors(
        unilab_direct.FlashMimicDirectEnvCfg(
            run_config={"config": cfg},
            motion_ref=ref_file,
            motion_ends=ends_file,
        ),
        G1,
        torch.device("cuda:0"),
        run_cfg=cfg,
    )
    assert d_ref.device.type == "cpu"
    assert d_ref.is_pinned() is False
    assert int(d_ref.data_ptr()) == orig_ptr
    assert d_ends.tolist() == [10, 22, 30]
    assert ".pin_memory(" not in inspect.getsource(_resolve_assets_motion)
    assert ".pin_memory(" not in inspect.getsource(unilab_direct._resolve_motion_tensors)


def test_native_cuda_graph_capture_binds_dedicated_non_default_stream() -> None:
    """Verify native Engine._capture and TrainingGraphs establish a non-default CUDA stream aligned with Warp."""
    pytest.importorskip("warp")
    pytest.importorskip("mujoco_warp")
    from flashmimic.engine import sim

    cap_src = inspect.getsource(sim.Engine._capture)
    tg_src = inspect.getsource(sim.TrainingGraphs.__init__)
    assert "torch.cuda.Stream" in cap_src
    assert "wp_stream = wp.stream_from_torch(cap_stream)" in cap_src
    assert "wp.ScopedStream(wp_stream)" in cap_src
    assert "torch.cuda.Stream" in tg_src
    assert "wp.ScopedStream(wp.stream_from_torch" in tg_src
    assert "self._ref_uva_handle" in inspect.getsource(sim.Engine.close)


def test_load_store_tensor_exclude_clip_ids_and_t800_mmap_support(tmp_path: Path) -> None:
    manifest_g1, mmap_g1 = _build_real_mmap_store(tmp_path, spec=G1)

    ref_all, ends_all = motion_mod.load_store_tensor(mmap_g1, manifest_g1, spec=G1, device="cpu")
    assert ends_all.tolist() == [10, 22, 30]
    assert float(ref_all[10, 182].item()) == pytest.approx(0.75)

    ref_excl, ends_excl = motion_mod.load_store_tensor(
        mmap_g1, manifest_g1, spec=G1, device="cpu", exclude_clip_ids=[1]
    )
    assert ends_excl.tolist() == [10, 18]
    assert tuple(ref_excl.shape) == (18, G1.ref_width)
    assert float(ref_excl[0, 182].item()) == pytest.approx(0.25)
    assert float(ref_excl[10, 182].item()) == pytest.approx(0.50)

    with pytest.raises(ValueError, match="out of range"):
        motion_mod.load_store_tensor(mmap_g1, manifest_g1, spec=G1, device="cpu", exclude_clip_ids=[99])
    with pytest.raises(ValueError, match="removed every clip"):
        motion_mod.load_store_tensor(mmap_g1, manifest_g1, spec=G1, device="cpu", exclude_clip_ids=[0, 1, 2])

    # EngineAI T800 (25-DoF) mmap creation, verification, and load_store_tensor end-to-end.
    manifest_t800, mmap_t800 = _build_real_mmap_store(tmp_path, spec=T800, clips=((8, 0.35), (6, 0.65)))
    ref_t800, ends_t800 = motion_mod.load_store_tensor(mmap_t800, manifest_t800, spec=T800, device="cpu")
    assert ends_t800.tolist() == [8, 14]
    assert tuple(ref_t800.shape) == (14, T800.ref_width)
    assert float(ref_t800[0, 182].item()) == pytest.approx(0.35)
    assert float(ref_t800[8, 182].item()) == pytest.approx(0.65)
