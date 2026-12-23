"""0-GPU CPU unit tests for CPU-pinned UVA motion tables, clip exclusion, and runner cleanup."""

from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import sys
import types

import numpy as np
import pytest
import torch

from flashmimic.config import load_config
from flashmimic.data.motion_store import SMPL_SHAPES
from flashmimic.data.robot_motions import ROBOT_FIELD_SHAPES
from flashmimic.engine import motion as motion_mod
from flashmimic.engine.runner import (
    AssetSpec,
    TrainingRunner,
    build_native_world_factory,
    validate_training_config,
)
from flashmimic.robots import G1
import flashmimic.tasks.pinned_motion_table as pmt


def _make_fake_cudart(*, fail_unregister_times: int = 0, fail_get_devptr: bool = False):
    state = {"reg": 0, "unreg": 0, "fail_left": fail_unregister_times}

    class _FakeCudart:
        def cudaHostRegister(self, ptr, nbytes, flags):
            del ptr, nbytes, flags
            state["reg"] += 1
            return 0

        def cudaHostGetDevicePointer(self, dev_ptr_ref, host_ptr, flags):
            del flags
            if fail_get_devptr:
                return 700
            dev_ptr_ref._obj.value = host_ptr.value
            return 0

        def cudaHostUnregister(self, ptr):
            del ptr
            state["unreg"] += 1
            if state["fail_left"] > 0:
                state["fail_left"] -= 1
                return 701
            return 0

    return _FakeCudart(), state


def test_normalize_motion_table_storage() -> None:
    assert pmt.normalize_motion_table_storage(None) == "cuda"
    assert pmt.normalize_motion_table_storage("CUDA") == "cuda"
    assert pmt.normalize_motion_table_storage(" cpu_pinned ") == "cpu_pinned"
    for bad in ("disk", "", 123, True):
        with pytest.raises(ValueError, match="motion_table_storage"):
            pmt.normalize_motion_table_storage(bad)  # type: ignore[arg-type]


def test_pinned_table_exclusive_range_retry_and_gather_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_lib, calls = _make_fake_cudart(fail_unregister_times=1)
    monkeypatch.setattr(pmt, "_get_libcudart", lambda: fake_lib)
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setattr(torch.cuda, "init", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    t = torch.arange(24, dtype=torch.float32).reshape(6, 4).contiguous()
    handle = pmt.register_cuda_mapped(t, device=torch.device("cuda:0"))
    assert handle.registered is True
    assert handle.data_ptr() == int(t.data_ptr())
    assert calls["reg"] == 1

    # Overlapping sub-view must be rejected while handle is active.
    with pytest.raises(RuntimeError, match="overlaps an active CUDA-mapped registration"):
        pmt.register_cuda_mapped(t[2:5], device=torch.device("cuda:0"))

    # First unregister fails with simulated CUDA error 701 -> retained for retry, range still reserved.
    with pytest.raises(RuntimeError, match="CUDA error 701"):
        handle.unregister()
    assert handle.registered is True
    assert handle.unregister_error == 701

    # Retry succeeds and releases the reserved range so re-registration succeeds.
    remaining = pmt.retry_failed_unregistrations()
    assert remaining == 0
    assert handle.registered is False
    with pytest.raises(RuntimeError, match="already been unregistered"):
        handle.data_ptr()

    handle2 = pmt.register_cuda_mapped(t, device=torch.device("cuda:0"))
    handle2.unregister()
    assert handle2.registered is False

    # CPU gather fallback parity (both allocated output and pre-allocated out buffer).
    idx = torch.tensor([5, 0, 3, 3], dtype=torch.int64)
    got = pmt.gather_pinned_rows(t, None, idx, device=torch.device("cpu"))
    torch.testing.assert_close(got, t.index_select(0, idx))
    out = torch.empty((4, 4), dtype=torch.float32)
    got_out = pmt.gather_pinned_rows(t, None, idx, device=torch.device("cpu"), out=out)
    assert got_out is out
    torch.testing.assert_close(out, t.index_select(0, idx))


def test_register_cuda_mapped_rolls_back_on_get_device_pointer_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_lib, calls = _make_fake_cudart(fail_get_devptr=True)
    monkeypatch.setattr(pmt, "_get_libcudart", lambda: fake_lib)
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setattr(torch.cuda, "init", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    t = torch.zeros((4, 4), dtype=torch.float32)
    with pytest.raises(RuntimeError, match="cudaHostGetDevicePointer"):
        pmt.register_cuda_mapped(t, device=torch.device("cuda:0"))
    assert calls["reg"] == 1 and calls["unreg"] == 1


def test_load_store_tensor_exclude_clip_ids(tmp_path: Path) -> None:
    from flashmimic.cli import prepare_data as cli_prepare_data

    store_dir = tmp_path / "store"
    clips_dir = store_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    all_shapes = ROBOT_FIELD_SHAPES | SMPL_SHAPES
    clip_entries = []
    for idx, (n_frames, val) in enumerate(((10, 0.25), (12, 0.75), (8, 0.50))):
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
                "joint_order": list(G1.joints),
                "body_order": list(G1.bodies),
                "fields": [
                    {"name": name, "dtype": "float32", "shape": ["num_frames", *tail]}
                    for name, tail in all_shapes.items()
                ],
                "clips": clip_entries,
            }
        ),
        encoding="utf-8",
    )
    mmap_dir = tmp_path / "mmap"
    assert cli_prepare_data.main(["mmap", "--manifest", str(manifest_path), "--output", str(mmap_dir)]) == 0

    ref_all, ends_all = motion_mod.load_store_tensor(mmap_dir, manifest_path, spec=G1, device="cpu")
    assert ends_all.tolist() == [10, 22, 30]
    assert float(ref_all[10, 182].item()) == pytest.approx(0.75)

    ref_excl, ends_excl = motion_mod.load_store_tensor(
        mmap_dir, manifest_path, spec=G1, device="cpu", exclude_clip_ids=[1]
    )
    assert ends_excl.tolist() == [10, 18]
    assert tuple(ref_excl.shape) == (18, G1.ref_width)
    # Clip 1 is removed; clips 0 [0:10] and 2 [10:18] remain bit-exact.
    assert float(ref_excl[0, 182].item()) == pytest.approx(0.25)
    assert float(ref_excl[10, 182].item()) == pytest.approx(0.50)

    with pytest.raises(ValueError, match="out of range"):
        motion_mod.load_store_tensor(mmap_dir, manifest_path, spec=G1, device="cpu", exclude_clip_ids=[99])
    with pytest.raises(ValueError, match="removed every clip"):
        motion_mod.load_store_tensor(mmap_dir, manifest_path, spec=G1, device="cpu", exclude_clip_ids=[0, 1, 2])


def test_native_world_factory_cpu_pinned_and_world_close_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import flashmimic.engine as fm_engine

    cfg = load_config("configs/g1_rtx4090_24gb.yaml")
    resolved = validate_training_config(cfg, allow_uniform_fallback=True, require_runnable=True)
    assert resolved.motion_table_storage == "cpu_pinned"

    seen: dict[str, object] = {"closed": 0}
    fake_motion_mod = types.ModuleType("flashmimic.engine.motion")
    fake_motion_mod.load_store_tensor = lambda *a, **kw: (
        seen.__setitem__("load_device", kw.get("device"))
        or (torch.zeros((16, G1.ref_width), dtype=torch.float32), np.array([16], dtype=np.int64))
    )
    fake_motion_mod.load_clip_blacklist = lambda *a, **kw: set()
    fake_motion_mod.Sampling = motion_mod.Sampling
    fake_motion_mod.PrototypeCriticalSampling = motion_mod.PrototypeCriticalSampling
    fake_motion_mod.SourceBalancedCriticalSampling = motion_mod.SourceBalancedCriticalSampling
    fake_motion_mod.FlatTerrainMixedSampling = motion_mod.FlatTerrainMixedSampling

    class _ClosableEngine:
        def __init__(self, *a, **kw):
            self.sampler = kw.get("sampler")
            self.acc_weight = torch.zeros(1)
            self.delay_prob_t = torch.zeros(())
            seen["engine_device"] = kw.get("device")

        def capture(self):
            return types.SimpleNamespace(replay=lambda: None)

        def close(self):
            seen["closed"] = int(seen["closed"]) + 1

    fake_sim_mod = types.ModuleType("flashmimic.engine.sim")
    fake_sim_mod.model = lambda *a, **kw: (object(), object())
    fake_sim_mod.TrainingEngine = _ClosableEngine
    monkeypatch.setitem(sys.modules, "flashmimic.engine.motion", fake_motion_mod)
    monkeypatch.setattr(fm_engine, "motion", fake_motion_mod, raising=False)
    monkeypatch.setitem(sys.modules, "flashmimic.engine.sim", fake_sim_mod)
    monkeypatch.setattr(fm_engine, "sim", fake_sim_mod, raising=False)

    factory = build_native_world_factory(
        AssetSpec(
            backend="native",
            xml_path="g1.xml",
            motion_store_dir="store_dir",
            motion_manifest_path="manifest.json",
            use_cuda_graph=True,
        )
    )
    world, graph, cleanup = factory(resolved)
    assert world is not None and graph is not None and callable(cleanup)
    assert seen["load_device"] == "cpu"
    assert seen["engine_device"] == "cpu"
    cleanup()
    assert seen["closed"] == 1

    # Verify TrainingRunner invokes world.close cleanup even when agent_factory fails.
    with pytest.raises(RuntimeError, match="agent boom"):
        TrainingRunner(
            resolved,
            world_factory=factory,
            agent_factory=lambda *a: (_ for _ in ()).throw(RuntimeError("agent boom")),
            sync_fn=lambda: None,
        ).run(max_env_steps=1)
    assert seen["closed"] == 2

    # Verify _resolve_assets_motion keeps motion table on CPU and pins it when target is cuda:0 + cpu_pinned.
    from flashmimic.engine.runner import _resolve_assets_motion

    pinned_calls = {"n": 0}
    orig_pin = torch.Tensor.pin_memory

    def _fake_pin(self):
        pinned_calls["n"] += 1
        return self

    monkeypatch.setattr(torch.Tensor, "pin_memory", _fake_pin)
    try:
        ref_pinned, ends_pinned, _ = _resolve_assets_motion(
            resolved,
            AssetSpec(
                backend="native",
                motion_store_dir="store_dir",
                motion_manifest_path="manifest.json",
            ),
            "cuda:0",
        )
    finally:
        monkeypatch.setattr(torch.Tensor, "pin_memory", orig_pin)
    assert seen["load_device"] == "cpu"
    assert ref_pinned.device.type == "cpu"
    assert ends_pinned.tolist() == [16]
    assert pinned_calls["n"] == 1
