"""Prepare complete-clip evaluation batches without copying motion contents."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import copy
import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any

from flashmimic.utils import atomic_json


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_stat(path: Path) -> dict[str, int]:
    value = path.lstat()
    if not stat.S_ISREG(value.st_mode):
        raise ValueError(f"Expected a regular file, got {path}")
    return {
        "device": value.st_dev,
        "inode": value.st_ino,
        "size": value.st_size,
        "mtime_ns": value.st_mtime_ns,
    }


def _validate_manifest_clips(manifest_path: Path, document: Any) -> tuple[list[Path], int]:
    """Validate motion manifest clip paths and frame counts before hardlinking."""
    if not isinstance(document, dict):
        raise ValueError(f"Manifest must be a JSON object: {manifest_path}")
    clips = document.get("clips")
    if not isinstance(clips, list) or not clips:
        raise ValueError(f"Manifest must contain a non-empty 'clips' list: {manifest_path}")
    manifest_dir = manifest_path.parent
    clip_paths: list[Path] = []
    total_frames = 0
    for idx, clip in enumerate(clips):
        if not isinstance(clip, dict):
            raise ValueError(f"Manifest clip[{idx}] must be an object")
        rel = clip.get("path")
        if not isinstance(rel, str) or not rel:
            raise ValueError(f"Manifest clip[{idx}] missing non-empty 'path'")
        rel_path = Path(rel)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            raise ValueError(f"Manifest clip[{idx}] path escapes manifest directory: {rel!r}")
        full_path = (manifest_dir / rel_path).resolve(strict=True)
        if not full_path.is_file():
            raise FileNotFoundError(f"Manifest clip[{idx}] not found: {full_path}")
        num_frames = clip.get("num_frames")
        if isinstance(num_frames, bool) or not isinstance(num_frames, int) or num_frames < 2:
            raise ValueError(f"Manifest clip[{idx}] has invalid num_frames: {num_frames!r}")
        clip_paths.append(full_path)
        total_frames += int(num_frames)
    return clip_paths, total_frames


def prepare_evaluation_cohorts(
    manifest: str | Path,
    output: str | Path,
    *,
    batch_size: int = 512,
    global_clip_indices: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Hardlink whole clips in source order or an explicit frozen index order.

    The final ``cohorts.json`` is written only after all batches are complete.
    A failed preparation leaves its exclusive output for inspection; it cannot
    be resumed or silently reused. Hardlinks share source storage and are not
    immutable snapshots. NPZ contents are deliberately not rehashed here.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    output_path = Path(output)
    if os.path.lexists(output_path):
        raise FileExistsError(f"Evaluation cohort output already exists: {output_path}")
    output_path = output_path.resolve()
    source_path = Path(manifest).resolve(strict=True)
    source_bytes = source_path.read_bytes()
    source_sha256 = _sha256(source_bytes)
    source_stat = _file_stat(source_path)
    document = json.loads(source_bytes)
    clip_paths, global_num_frames = _validate_manifest_clips(source_path, document)
    if source_path.read_bytes() != source_bytes:
        raise RuntimeError("Source manifest changed during validation")
    clips = document["clips"]
    selected = list(range(len(clips))) if global_clip_indices is None else list(global_clip_indices)
    if not selected or any(
        isinstance(index, bool) or not isinstance(index, int) or index < 0 or index >= len(clips)
        for index in selected
    ):
        raise ValueError("global_clip_indices must contain valid nonempty integer indices")
    if len(set(selected)) != len(selected):
        raise ValueError("global_clip_indices must not contain duplicates")

    sources = {}
    for index in selected:
        clip = clips[index]
        declared_sha256 = clip.get("sha256")
        if declared_sha256 is not None and (
            not isinstance(declared_sha256, str)
            or len(declared_sha256) != 64
            or any(char not in "0123456789abcdefABCDEF" for char in declared_sha256)
        ):
            raise ValueError(f"Clip {index} has an invalid declared sha256")
        path = clip_paths[index]
        sources[index] = (path, _file_stat(path))

    output_path.mkdir(parents=True, exist_ok=False)
    destination_device = output_path.stat().st_dev
    if any(value[1]["device"] != destination_device for value in sources.values()):
        raise ValueError("Evaluation cohorts require source and output on the same filesystem")
    ordered_bytes = json.dumps(selected, separators=(",", ":")).encode("ascii")
    source_identity = {
        "path": str(source_path),
        "sha256": source_sha256,
        "file": source_stat,
        "num_clips": len(clips),
        "num_frames": global_num_frames,
    }
    result = {
        "schema": "sonic.evaluation-cohorts.v1",
        "source_manifest": source_identity,
        "batch_size": batch_size,
        "selection": "full_manifest_order" if global_clip_indices is None else "explicit_order",
        "ordered_global_clip_indices": selected,
        "ordered_global_clip_indices_sha256": _sha256(ordered_bytes),
        "num_clips": len(selected),
        "num_frames": sum(clips[index]["num_frames"] for index in selected),
        "content_identity": {
            "method": "same-inode hardlinks and source manifest declared sha256",
            "npz_contents_rehashed": False,
            "hardlinks_share_source_storage": True,
        },
        "batches": [],
    }
    bound_links = []
    manifest_fields = {key: value for key, value in document.items() if key != "clips"}
    for start in range(0, len(selected), batch_size):
        batch_index = start // batch_size
        indices = selected[start : start + batch_size]
        directory = output_path / f"batch-{batch_index:06d}"
        (directory / "clips").mkdir(parents=True)
        cohort = copy.deepcopy(manifest_fields)
        cohort["clips"] = []
        records = []
        for local_index, global_index in enumerate(indices):
            original = clips[global_index]
            source, identity = sources[global_index]
            if _file_stat(source) != identity:
                raise RuntimeError(f"Source clip changed during preparation: {source}")
            relative_link = f"clips/{local_index:06d}.npz"
            link = directory / relative_link
            os.link(source, link, follow_symlinks=False)
            link_identity = _file_stat(link)
            if link_identity != identity or _file_stat(source) != identity:
                raise RuntimeError(f"Hardlink identity differs from source clip: {source}")
            clip = copy.deepcopy(original)
            clip["path"] = relative_link
            cohort["clips"].append(clip)
            records.append(
                {
                    "local_clip_index": local_index,
                    "global_clip_index": global_index,
                    "id": original.get("id"),
                    "num_frames": original["num_frames"],
                    "declared_sha256": original.get("sha256"),
                    "source_path": str(source),
                    "source_relative_path": original["path"],
                    "link_path": relative_link,
                    "source_file": identity,
                    "link_file": link_identity,
                }
            )
            bound_links.append((source, link, identity))
        manifest_path = directory / "manifest.json"
        mapping_path = directory / "mapping.json"
        atomic_json(manifest_path, cohort)
        atomic_json(
            mapping_path,
            {
                "schema": "sonic.evaluation-cohort-mapping.v1",
                "source_manifest_sha256": source_sha256,
                "batch_index": batch_index,
                "clips": records,
            },
        )
        result["batches"].append(
            {
                "batch_index": batch_index,
                "manifest": str(manifest_path.relative_to(output_path)),
                "manifest_sha256": _sha256(manifest_path.read_bytes()),
                "mapping": str(mapping_path.relative_to(output_path)),
                "mapping_sha256": _sha256(mapping_path.read_bytes()),
                "global_clip_indices": indices,
                "local_clip_indices": list(range(len(indices))),
                "num_clips": len(indices),
                "num_frames": sum(clips[index]["num_frames"] for index in indices),
            }
        )
    covered = [index for batch in result["batches"] for index in batch["global_clip_indices"]]
    if covered != selected or len(set(covered)) != len(selected):
        raise RuntimeError("Evaluation cohorts do not cover each selected global index once")
    if source_path.read_bytes() != source_bytes or _file_stat(source_path) != source_stat:
        raise RuntimeError("Source manifest changed during preparation")
    for source, link, identity in bound_links:
        if _file_stat(source) != identity or _file_stat(link) != identity:
            raise RuntimeError(f"Source or hardlink changed during preparation: {source}")
    result["batch_count"] = len(result["batches"])
    atomic_json(output_path / "cohorts.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--global-clip-indices", type=int, nargs="+")
    args = parser.parse_args()
    result = prepare_evaluation_cohorts(
        args.manifest,
        args.output,
        batch_size=args.batch_size,
        global_clip_indices=args.global_clip_indices,
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
