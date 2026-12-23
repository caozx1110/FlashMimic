"""CPU orchestration for motion-store preparation: NPZ archives, dev subsets, and portable mmaps.

Delegates interpolation, forward kinematics, and velocities to ``robot_motions`` and
``smpl_motions``. Publishes ``manifest.json`` only after all clips succeed and pass validation.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np


SMPL_SHAPES = {
    "smpl_joints": (24, 3),
    "smpl_pose": (72,),
    "smpl_transl": (3,),
    "smpl_root_quat_w": (4,),
}
_worker = None


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def identity(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha(path)}


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def stat_identity(path):
    stat = Path(path).stat()
    return {
        name: getattr(stat, name)
        for name in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    }


def package_provenance() -> dict[str, object]:
    """Return wheel-safe FlashMimic package metadata and SHA-256 digests of the real data modules."""
    import flashmimic

    try:
        pkg_version = importlib.metadata.version("flashmimic")
    except importlib.metadata.PackageNotFoundError:
        pkg_version = getattr(flashmimic, "__version__", "unknown")

    direct_url: dict[str, object] | None = None
    try:
        dist = importlib.metadata.distribution("flashmimic")
        raw_du = dist.read_text("direct_url.json")
        if raw_du:
            parsed_du = json.loads(raw_du)
            if isinstance(parsed_du, dict):
                direct_url = parsed_du
    except (importlib.metadata.PackageNotFoundError, OSError, json.JSONDecodeError):
        direct_url = None

    data_dir = Path(__file__).resolve().parent
    module_names = ("motion_store.py", "robot_motions.py", "smpl_motions.py")
    source_files = {name: sha(data_dir / name) for name in module_names if (data_dir / name).is_file()}
    if len(source_files) != len(module_names):
        missing = sorted(set(module_names) - set(source_files))
        raise FileNotFoundError(f"Missing required data module(s) in {data_dir}: {missing}")
    return {
        "package": "flashmimic",
        "version": pkg_version,
        "materializer": "flashmimic.data.motion_store",
        "direct_url": direct_url,
        "source_files": source_files,
    }


def validate_manifest(manifest):
    from flashmimic.robots import REGISTERED_ROBOT_SPECS
    from .robot_motions import robot_field_shapes_for_spec

    matched_spec = None
    j_order = manifest.get("joint_order")
    b_order = manifest.get("body_order")
    for spec in REGISTERED_ROBOT_SPECS:
        if j_order == list(spec.joints) and b_order == list(spec.bodies):
            matched_spec = spec
            break
    if matched_spec is None:
        raise ValueError(
            "Invalid motion-store joint_order / body_order; expected a registered RobotSpec "
            f"({', '.join(s.name for s in REGISTERED_ROBOT_SPECS)})"
        )

    expected = robot_field_shapes_for_spec(matched_spec) | SMPL_SHAPES
    fields = manifest.get("fields", [])
    if (
        manifest.get("schema") != "unilab.sonic.motion"
        or type(manifest.get("version")) is not int
        or manifest["version"] != 1
        or len(fields) != len(expected)
        or {f.get("name") for f in fields} != set(expected)
        or any(
            f.get("dtype") != "float32" or f.get("shape") != ["num_frames", *expected[f["name"]]]
            for f in fields
        )
    ):
        raise ValueError("Invalid official-store schema, names or fields")
    clips = manifest.get("clips", [])
    if not clips or len({c.get("id") for c in clips}) != len(clips):
        raise ValueError("Empty or duplicate clip IDs")
    explicit_source_id_keys = ("source_clip_id", "clip_id", "source_idx")
    has_source_clip_ids = any("source_clip_id" in clip for clip in clips)
    seen_source_ids: set[int] = set()
    for clip in clips:
        relative = Path(clip["path"])
        digest = clip.get("sha256", "")
        if (
            not isinstance(clip.get("id"), str)
            or not clip["id"]
            or relative.is_absolute()
            or ".." in relative.parts
            or type(clip.get("num_frames")) is not int
            or clip["num_frames"] < 3
            or type(clip.get("fps")) is not int
            or clip["fps"] != 50
            or type(clip.get("has_smpl")) is not bool
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError("Invalid clip path, frames, fps, has_smpl or SHA")
        present_src_ids: dict[str, int] = {}
        for skey in explicit_source_id_keys:
            if skey in clip:
                sval = clip[skey]
                if type(sval) is not int or sval < 0:
                    raise ValueError(f"Invalid clip {skey}: {sval!r}")
                present_src_ids[skey] = sval
        if len(set(present_src_ids.values())) > 1:
            raise ValueError(
                f"Conflicting clip source IDs in manifest row {clip.get('id')!r}: {present_src_ids}"
            )
        if has_source_clip_ids:
            src_id = clip.get("source_clip_id")
            if type(src_id) is not int or src_id < 0 or src_id in seen_source_ids:
                raise ValueError("Invalid or duplicate clip source_clip_id")
            seen_source_ids.add(src_id)
    return expected


def validate_clip_archive(path, clip, shapes):
    if sha(path) != clip["sha256"]:
        raise ValueError("Clip SHA mismatch")
    with np.load(path, allow_pickle=False) as raw:
        if (
            raw["fps"].shape != ()
            or raw["fps"].dtype != np.int32
            or raw["fps"].item() != clip["fps"]
        ):
            raise ValueError("NPZ fps differs from clip metadata")
        for key, tail in shapes.items():
            value = raw[key]
            if (
                value.shape != (clip["num_frames"], *tail)
                or value.dtype != np.float32
                or not np.isfinite(value).all()
            ):
                raise ValueError(f"NPZ field {key} differs from clip metadata")


def validate_selection(selection, official_root):
    """Read upstream filter defaults from pinned source and call the upstream filter directly."""
    import importlib
    from .robot_motions import OFFICIAL_COMMIT

    records = selection["records"]
    engineering = selection.get("engineering_only") is True
    if (
        selection.get("official_commit") != OFFICIAL_COMMIT
        or len(records) != selection.get("count")
        or len({r["source_relative_path"] for r in records}) != len(records)
        or len({r["id"] for r in records}) != len(records)
        or any(r["id"] != Path(r["source_relative_path"]).stem for r in records)
        or (not engineering and len(records) != 129785)
    ):
        raise ValueError("Invalid selection identity, cardinality or official commit")

    source = Path(official_root) / "gear_sonic/data_process/filter_and_copy_bones_data.py"
    module = importlib.import_module("gear_sonic.data_process.filter_and_copy_bones_data")
    if Path(module.__file__).resolve() != source.resolve():
        raise ValueError("Wrong official filter import source")
    defaults = []
    for node in ast.walk(ast.parse(source.read_text())):
        if (
            isinstance(node, ast.Call)
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "--filter-keywords"
        ):
            defaults = ast.literal_eval(next(k.value for k in node.keywords if k.arg == "default"))
    if not defaults:
        raise ValueError("Official filter defaults unavailable")
    root = Path(selection["robot_root"])
    kept = set()
    for path in root.rglob("*.pkl"):
        if path.name == "metadata.pkl":
            continue
        if not module.should_filter_out(f"{path.parent.name}/{path.name}", defaults):
            kept.add(path.relative_to(root).as_posix())
    if len(kept) != 129785:
        raise ValueError(f"Official filter retained {len(kept)}, expected129785")
    selected = {r["source_relative_path"] for r in selection["records"]}
    if (not engineering and selected != kept) or not selected.issubset(kept):
        raise ValueError("Selection differs from actual official filtering")
    return {
        "script": identity(source),
        "keywords": defaults,
        "retained": len(kept),
        "engineering_only": engineering,
    }


def bounded_results(pool, records, window):
    """Maintain a bounded in-flight window so a failing clip aborts submission promptly."""
    source = iter(enumerate(records))
    pending = {}

    def submit():
        try:
            task = next(source)
        except StopIteration:
            return False
        pending[pool.submit(build_clip, task)] = task[0]
        return True

    for _ in range(window):
        if not submit():
            break
    try:
        while pending:
            done, _ = concurrent.futures.wait(
                pending, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in done:
                index = pending.pop(future)
                yield index, future.result()
                submit()
    finally:
        for future in pending:
            future.cancel()


def worker_init(official_root, asset_root, csv_root, output):
    import torch
    from .robot_motions import OfficialRobotAdapter

    global _worker
    torch.set_num_threads(1)
    _worker = (
        OfficialRobotAdapter(official_root, asset_root=asset_root),
        Path(csv_root),
        Path(output),
    )


def build_clip(task):
    from .robot_motions import ROBOT_FIELD_SHAPES
    from .smpl_motions import load_official_smpl

    index, record = task
    adapter, csv_root, output = _worker
    relative = Path(record["source_relative_path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Source path escapes CSV root")
    csv_path = csv_root / relative.with_suffix(".csv")
    smpl_path = record["smpl_path"]
    inputs = {"csv": identity(csv_path), "smpl": identity(smpl_path) if smpl_path else None}
    receipt_path = output / "records" / f"{index:06d}.json"
    clip_path = output / "clips" / f"{index:06d}.npz"
    if receipt_path.exists():
        old = json.loads(receipt_path.read_text())
        if (
            old["inputs"] != inputs
            or old["clip"]["id"] != record["id"]
            or old.get("index") != index
            or old["clip"].get("path") != f"clips/{index:06d}.npz"
            or old["clip"].get("fps") != 50
            or old["clip"].get("has_smpl") is not record["has_smpl"]
            or type(old["clip"].get("num_frames")) is not int
        ):
            raise ValueError(f"Existing clip/input identity changed at {index}")
        validate_clip_archive(clip_path, old["clip"], ROBOT_FIELD_SHAPES | SMPL_SHAPES)
        return old["clip"]
    _, fields = adapter.convert_csv(csv_path)
    count = len(fields["root_pos"])
    smpl, has_smpl = load_official_smpl(smpl_path, count, adapter.humanoid)
    if has_smpl is not record["has_smpl"] or set(smpl) != set(SMPL_SHAPES):
        raise ValueError(f"SMPL pairing/fields mismatch at {index}")
    for name, tail in SMPL_SHAPES.items():
        value = smpl[name]
        if (
            value.shape != (count, *tail)
            or value.dtype != np.float32
            or not np.isfinite(value).all()
        ):
            raise ValueError(f"Invalid SMPL field {name} at {index}")
    fields.update(smpl)
    temporary = clip_path.with_suffix(f".tmp-{os.getpid()}")
    with temporary.open("wb") as stream:
        np.savez(stream, fps=np.asarray(50, dtype=np.int32), **fields)
    temporary.replace(clip_path)
    clip = {
        "id": record["id"],
        "source_clip_id": int(index),
        "path": f"clips/{index:06d}.npz",
        "num_frames": count,
        "fps": 50,
        "sha256": sha(clip_path),
        "has_smpl": has_smpl,
    }
    write_json(receipt_path, {"index": index, "inputs": inputs, "clip": clip})
    return clip


def build(args):
    from .robot_motions import OfficialRobotAdapter, ROBOT_FIELD_SHAPES, TRACKED_BODIES

    selection_path = Path(args.selection).resolve()
    selection = json.loads(selection_path.read_text())
    records = selection["records"]
    if len(records) != selection["count"] or len({r["id"] for r in records}) != len(records):
        raise ValueError("Selection count/duplicate IDs mismatch")
    output = Path(args.output).resolve()
    adapter = OfficialRobotAdapter(args.official_root, asset_root=args.asset_root)
    selection_audit = validate_selection(selection, args.official_root)
    prov = package_provenance()
    contract = {
        "schema": "sonic.official-store-build.v1",
        "selection": identity(selection_path),
        "csv_root": str(Path(args.csv_root).resolve()),
        "package_provenance": prov,
        "source_files": prov["source_files"],
        "official": adapter.provenance(),
        "selection_audit": selection_audit,
        "count": len(records),
        "workers": args.workers,
    }
    if output.exists():
        if not args.resume or json.loads((output / "build-contract.json").read_text()) != contract:
            raise ValueError("Output exists; --resume requires identical bound build contract")
        if (output / "manifest.json").exists():
            raise ValueError("Completed store exists; do not rebuild")
    else:
        (output / "clips").mkdir(parents=True)
        (output / "records").mkdir()
        write_json(output / "build-contract.json", contract)
    fields = ROBOT_FIELD_SHAPES | SMPL_SHAPES
    started = time.time()
    completed = {}
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=worker_init,
        initargs=(args.official_root, args.asset_root, args.csv_root, str(output)),
    ) as pool:
        for index, clip in bounded_results(pool, records, window=args.workers * 4):
            completed[index] = clip
            if len(completed) % 128 == 0 or len(completed) == len(records):
                progress = {
                    "completed": len(completed),
                    "total": len(records),
                    "frames": sum(c["num_frames"] for c in completed.values()),
                    "wall_seconds": time.time() - started,
                    "at": time.time(),
                }
                write_json(output / "progress.json", progress)
                print(json.dumps(progress), flush=True)
    clips = [completed[i] for i in range(len(records))]
    manifest = {
        "schema": "unilab.sonic.motion",
        "version": 1,
        "joint_order": list(adapter.joint_names),
        "body_order": list(TRACKED_BODIES),
        "fields": [
            {"name": key, "dtype": "float32", "shape": ["num_frames", *tail]}
            for key, tail in fields.items()
        ],
        "clips": clips,
        "metadata": {
            "materializer": "flashmimic.data.motion_store",
            "build_contract": identity(output / "build-contract.json"),
            "official_commit": selection["official_commit"],
            "source_count": len(clips),
            "unpaired_smpl": sum(not c["has_smpl"] for c in clips),
        },
    }
    validate_manifest(manifest)
    write_json(output / "manifest.json", manifest)
    write_json(
        output / "completion.json",
        {
            "manifest": identity(output / "manifest.json"),
            "clips": len(clips),
            "frames": sum(c["num_frames"] for c in clips),
            "wall_seconds": time.time() - started,
            "gpu_hours": 0,
        },
    )


def mmap(args):
    manifest_path = Path(args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text())
    validate_manifest(manifest)
    output = Path(args.output).resolve()
    (output / "arrays").mkdir(parents=True, exist_ok=False)
    count = sum(c["num_frames"] for c in manifest["clips"])
    arrays = {
        field["name"]: np.lib.format.open_memmap(
            output / "arrays" / f"{field['name']}.npy",
            mode="w+",
            dtype=np.float32,
            shape=(count, *field["shape"][1:]),
        )
        for field in manifest["fields"]
    }
    offset = 0
    started = time.time()
    for i, clip in enumerate(manifest["clips"]):
        source = manifest_path.parent / clip["path"]
        if sha(source) != clip["sha256"]:
            raise ValueError(f"Clip SHA mismatch at {i}")
        frames = clip["num_frames"]
        with np.load(source, allow_pickle=False) as raw:
            if (
                raw["fps"].shape != ()
                or raw["fps"].dtype != np.int32
                or raw["fps"].item() != clip["fps"]
            ):
                raise ValueError(f"Clip FPS mismatch at {i}")
            for key, target in arrays.items():
                value = raw[key]
                if (
                    value.dtype != np.float32
                    or value.shape != target[offset : offset + frames].shape
                    or not np.isfinite(value).all()
                ):
                    raise ValueError(f"Bad array {key} at {i}")
                target[offset : offset + frames] = value
        offset += frames
        if (i + 1) % 2048 == 0:
            print(
                json.dumps(
                    {"clips": i + 1, "frames": offset, "wall_seconds": time.time() - started}
                ),
                flush=True,
            )
    entries, stats = {}, {}
    for key, array in arrays.items():
        array.flush()
        path = output / "arrays" / f"{key}.npy"
        entries[key] = {
            "path": f"arrays/{key}.npy",
            "sha256": sha(path),
            "shape": list(array.shape),
            "dtype": "float32",
            "order": "C",
        }
        stats[key] = stat_identity(path)
    metadata = {
        "schema": "unilab.sonic.global_mmap_store",
        "version": 1,
        "source_manifest": {
            "schema": manifest["schema"],
            "version": manifest["version"],
            "sha256": sha(manifest_path),
        },
        "clip_count": len(manifest["clips"]),
        "frame_count": count,
        "effective_joint_order": manifest["joint_order"],
        "effective_body_order": manifest["body_order"],
        "fields": entries,
    }
    if all(type(c.get("source_clip_id")) is int for c in manifest["clips"]):
        metadata["clip_source_ids"] = [int(c["source_clip_id"]) for c in manifest["clips"]]
    write_json(output / "metadata.json", metadata)
    write_json(
        output / "trusted-receipt.json",
        {
            "schema": "unilab.sonic.global_mmap_trusted_receipt",
            "version": 1,
            "source_manifest_sha256": sha(manifest_path),
            "sidecar_metadata_sha256": sha(output / "metadata.json"),
            "field_sha256": {k: v["sha256"] for k, v in entries.items()},
            "field_stat": stats,
            "validation": "Every source NPZ SHA, field shape/dtype/finiteness checked before exact copy; all persisted mmap arrays SHA256 computed on this host.",
        },
    )


def subset(args):
    import copy
    import shutil

    full_path, parent_path = Path(args.manifest).resolve(), Path(args.parent).resolve()
    full, parent = json.loads(full_path.read_text()), json.loads(parent_path.read_text())
    validate_manifest(full)
    parent_ids = [clip["id"] for clip in parent["clips"]]
    if len(set(parent_ids)) != len(parent_ids):
        raise ValueError("Duplicate parent development IDs")
    index = {clip["id"]: i for i, clip in enumerate(full["clips"])}
    selected = [index[clip["id"]] for clip in parent["clips"] if clip["id"] in index]
    if len(parent["clips"]) != 1024 or len(full["clips"]) != 129785 or len(selected) != 1013:
        raise ValueError("Expected original1024 / official129785 / exact intersection1013")
    output = Path(args.output).resolve()
    (output / "clips").mkdir(parents=True, exist_ok=False)
    dev = copy.deepcopy(full)
    dev["clips"] = []
    for j, i in enumerate(selected):
        clip = copy.deepcopy(full["clips"][i])
        source = full_path.parent / clip["path"]
        if sha(source) != clip["sha256"]:
            raise ValueError("Source clip SHA mismatch")
        relative = f"clips/{j:06d}.npz"
        shutil.copyfile(source, output / relative)
        if sha(output / relative) != clip["sha256"]:
            raise ValueError("Copied clip SHA mismatch")
        clip["path"] = relative
        dev["clips"].append(clip)
    dev["metadata"] = {
        "materializer": "original-development/new-official intersection",
        "source_count": 1013,
        "parent_development_manifest": identity(parent_path),
        "source_manifest": identity(full_path),
    }
    dev["goal_subset"] = {"global_clip_indices": selected, "source_manifest": identity(full_path)}
    write_json(output / "manifest.json", dev)
    write_json(
        output / "cohort.json",
        {
            "schema": "sonic.official-development-intersection.v1",
            "authorization": args.authorization,
            "count": 1013,
            "parent_development_manifest": identity(parent_path),
            "full_manifest": identity(full_path),
            "development_manifest": identity(output / "manifest.json"),
            "clip_ids": [c["id"] for c in dev["clips"]],
            "new_full_indices": selected,
        },
    )


def verify(args):
    """Independently verify per-clip SHA-256 digests, array values, and optional mmap sidecar."""
    manifest_path = Path(args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text())
    shapes = validate_manifest(manifest)
    count = sum(c["num_frames"] for c in manifest["clips"])
    arrays = {}
    sidecar_identity = None
    if args.mmap:
        sidecar = Path(args.mmap).resolve()
        metadata_path = sidecar / "metadata.json"
        metadata = json.loads(metadata_path.read_text())
        if (
            metadata.get("schema") != "unilab.sonic.global_mmap_store"
            or metadata.get("version") != 1
            or metadata.get("source_manifest", {}).get("sha256") != sha(manifest_path)
            or metadata.get("clip_count") != len(manifest["clips"])
            or metadata.get("frame_count") != count
            or metadata.get("effective_joint_order") != manifest["joint_order"]
            or metadata.get("effective_body_order") != manifest["body_order"]
            or set(metadata.get("fields", {})) != set(shapes)
        ):
            raise ValueError("mmap metadata identity mismatch")
        if "clip_source_ids" in metadata:
            manifest_src_ids = [
                c.get("source_clip_id") for c in manifest["clips"] if "source_clip_id" in c
            ]
            if (
                len(manifest_src_ids) != len(manifest["clips"])
                or metadata["clip_source_ids"] != manifest_src_ids
            ):
                raise ValueError("mmap clip_source_ids mismatch with manifest")
        for key, tail in shapes.items():
            entry = metadata["fields"][key]
            expected_rel = f"arrays/{key}.npy"
            if entry.get("path") != expected_rel:
                raise ValueError(
                    f"mmap array path for {key!r} must equal {expected_rel!r}, got {entry.get('path')!r}"
                )
            path = sidecar / expected_rel
            if sha(path) != entry["sha256"]:
                raise ValueError(f"Persisted mmap SHA mismatch: {key}")
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            if (
                array.shape != (count, *tail)
                or array.dtype != np.float32
                or not array.flags.c_contiguous
                or entry["shape"] != list(array.shape)
                or entry["dtype"] != "float32"
                or entry["order"] != "C"
            ):
                raise ValueError(f"Persisted mmap ABI mismatch: {key}")
            arrays[key] = array
        sidecar_identity = identity(metadata_path)
    started, offset = time.time(), 0
    for i, clip in enumerate(manifest["clips"]):
        source = manifest_path.parent / clip["path"]
        validate_clip_archive(source, clip, shapes)
        if arrays:
            with np.load(source, allow_pickle=False) as raw:
                for key, array in arrays.items():
                    if not np.array_equal(
                        raw[key].view(np.uint32),
                        array[offset : offset + clip["num_frames"]].view(np.uint32),
                    ):
                        raise ValueError(f"Persisted mmap differs from NPZ: {i}/{key}")
        offset += clip["num_frames"]
        if (i + 1) % 4096 == 0:
            print(
                json.dumps({"verified_clips": i + 1, "wall_seconds": time.time() - started}),
                flush=True,
            )
    manifest_id = identity(manifest_path)
    result = {
        "schema": "sonic.official-store-readback.v1",
        "status": "ok",
        "manifest": manifest_id,
        "source_manifest_sha256": manifest_id["sha256"],
        "mmap_metadata": sidecar_identity,
        "metadata_sha256": sidecar_identity["sha256"] if sidecar_identity is not None else None,
        "clips": len(manifest["clips"]),
        "frames": offset,
        "fields": list(shapes),
        "unpaired_smpl": sum(not c["has_smpl"] for c in manifest["clips"]),
        "all_clip_sha_verified": True,
        "all_fields_finite": True,
        "mmap_bitwise_equal_to_store": bool(arrays),
        "wall_seconds": time.time() - started,
        "at": time.time(),
        "gpu_hours": 0,
    }
    write_json(args.receipt, result)
    print(json.dumps(result), flush=True)


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("build")
    for key in ("selection", "official-root", "asset-root", "csv-root", "output"):
        generate.add_argument("--" + key, required=True)
    generate.add_argument("--workers", type=int, default=8)
    generate.add_argument("--resume", action="store_true")
    generate.set_defaults(run=build)
    memory = sub.add_parser("mmap")
    memory.add_argument("--manifest", required=True)
    memory.add_argument("--output", required=True)
    memory.set_defaults(run=mmap)
    dev = sub.add_parser("subset")
    for key in ("manifest", "parent", "output", "authorization"):
        dev.add_argument("--" + key, required=True)
    dev.set_defaults(run=subset)
    check = sub.add_parser("verify")
    check.add_argument("--manifest", required=True)
    check.add_argument("--mmap")
    check.add_argument("--receipt", required=True)
    check.set_defaults(run=verify)
    args = parser.parse_args(argv)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if getattr(args, "workers", 1) < 1:
        parser.error("workers must be positive")
    if args.command == "verify":
        args.run(args)
    else:
        import fcntl

        output = Path(args.output).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.with_name(output.name + ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            args.run(args)


if __name__ == "__main__":
    main()
