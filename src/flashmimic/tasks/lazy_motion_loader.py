"""Bounded lazy NPZ motion loader owned by the Manager-Based SONIC task.

The manifest and every name-to-column mapping are resolved during loader
construction.  Frame gathers operate on a rank-local global-frame space and
touch assets only through an explicit bounded clip-cache miss path; they never
reparse JSON or inspect backend metadata.
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any, Literal, cast

import numpy as np
import torch

from unilab.assets.hub import resolve_motion_files
from unilab.tasks.motion_tracking.common.motion_loader import MotionData

from .motion_base import (
    SONIC_MOTION_SCHEMA,
    SONIC_MOTION_VERSION,
    SonicMotionManifestError,
    _clip_has_smpl,
    _name_order,
    _order_permutation,
    _positive_fps,
    _positive_int,
    _resolve_clip_path,
    _validate_required_fields,
)

_REQUIRED_FIELDS = (
    "joint_pos",
    "joint_vel",
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
)
_OPTIONAL_FIELDS = ("smpl_joints", "smpl_root_quat_w")
_JOINT_FIELDS = frozenset(("joint_pos", "joint_vel"))
_BODY_FIELDS = frozenset(("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"))

# The automatic policy follows the per-rank active working set up to a fixed
# ceiling.  It therefore grows for a small rollout (where keeping one clip per
# environment is useful), but never allocates cache entries proportional to an
# arbitrarily large environment count.  128 is deliberately above the 100-clip
# benchmark subset while keeping the full-corpus resident set bounded.
DEFAULT_AUTO_CACHE_SIZE = 128
DEFAULT_CACHE_MAX_BYTES = 512 * 1024 * 1024
CacheSize = int | Literal["auto"]
_GLOBAL_MMAP_SCHEMA = "unilab.sonic.global_mmap_store"
_GLOBAL_MMAP_VERSION = 1


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class LazyMotionFieldSpec:
    """Shape/dtype surface used by ``MotionCommand`` without materialization."""

    shape: tuple[int, ...]
    dtype: np.dtype[Any]


@dataclass
class LazySonicMotionData(MotionData):
    """Motion batch with optional task-owned SMPL reference fields."""

    smpl_joints: np.ndarray | None = None
    smpl_root_quat_w: np.ndarray | None = None


@dataclass(frozen=True)
class _LazyManifest:
    path: Path
    joint_order: tuple[str, ...]
    body_order: tuple[str, ...]
    declared_fields: frozenset[str]
    clip_paths: tuple[str, ...]
    clip_lengths: tuple[int, ...]
    clip_has_smpl: tuple[bool, ...]
    source_clip_indices: tuple[int, ...]
    global_num_frames: int
    global_clip_offsets: tuple[int, ...]
    fps: int


@dataclass(frozen=True)
class _DecodedClip:
    arrays: dict[str, np.ndarray]
    nbytes: int


def _relative_clip_path(value: Any, *, location: str) -> str:
    """Validate every manifest path without stat'ing clips owned by other ranks."""

    if not isinstance(value, str) or not value or "\x00" in value:
        raise SonicMotionManifestError(f"{location} must be a non-empty relative path")
    windows_path = PureWindowsPath(value)
    if Path(value).is_absolute() or windows_path.is_absolute() or windows_path.drive:
        raise SonicMotionManifestError(f"{location} must be relative")
    if any(part == ".." for part in windows_path.parts):
        raise SonicMotionManifestError(f"{location} must not contain parent traversal")
    return value


def _validate_shard_args(rank: int, world_size: int, shard_clips: bool) -> None:
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
        raise ValueError(f"rank must be a non-negative integer, got {rank!r}")
    if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size < 1:
        raise ValueError(f"world_size must be a positive integer, got {world_size!r}")
    if rank >= world_size:
        raise ValueError(f"rank={rank} must be less than world_size={world_size}")
    if not isinstance(shard_clips, bool):
        raise TypeError("shard_clips must be bool")


def _validate_optional_field_specs(
    raw_fields: list[Any],
    *,
    num_joints: int,
    num_bodies: int,
) -> frozenset[str]:
    """Return supported declared fields after cold schema validation."""

    _validate_required_fields(raw_fields, num_joints=num_joints, num_bodies=num_bodies)
    by_name = {
        cast(dict[str, Any], item)["name"]: cast(dict[str, Any], item) for item in raw_fields
    }
    expected_optional_shapes = {
        "smpl_joints": ("num_frames", 24, 3),
        "smpl_root_quat_w": ("num_frames", 4),
    }
    for name, expected_shape in expected_optional_shapes.items():
        raw = by_name.get(name)
        if raw is None:
            continue
        if raw.get("dtype") != "float32":
            raise SonicMotionManifestError(f"manifest field {name!r} must use dtype 'float32'")
        shape = raw.get("shape")
        if not isinstance(shape, list) or tuple(shape) != expected_shape:
            raise SonicMotionManifestError(
                f"manifest field {name!r} has shape {shape!r}, expected {list(expected_shape)!r}"
            )
    return frozenset(name for name in (*_REQUIRED_FIELDS, *_OPTIONAL_FIELDS) if name in by_name)


def _load_lazy_manifest(
    manifest_file: str,
    *,
    rank: int,
    world_size: int,
    shard_clips: bool,
) -> _LazyManifest:
    """Parse and shard a SONIC v1 manifest exactly once on the cold path."""

    _validate_shard_args(rank, world_size, shard_clips)
    resolved = cast(str, resolve_motion_files(manifest_file))
    manifest_path = Path(resolved).resolve()
    try:
        with manifest_path.open("r", encoding="utf-8") as stream:
            raw = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise SonicMotionManifestError(
            f"could not read SONIC manifest {manifest_path}: {exc}"
        ) from exc
    if not isinstance(raw, dict):
        raise SonicMotionManifestError("SONIC manifest root must be an object")
    if raw.get("schema") != SONIC_MOTION_SCHEMA:
        raise SonicMotionManifestError(
            f"manifest.schema must be {SONIC_MOTION_SCHEMA!r}, got {raw.get('schema')!r}"
        )
    version = raw.get("version")
    if isinstance(version, bool) or not isinstance(version, int) or version != SONIC_MOTION_VERSION:
        raise SonicMotionManifestError(
            f"manifest.version must be {SONIC_MOTION_VERSION}, got {version!r}"
        )

    joint_order = _name_order(raw.get("joint_order"), location="manifest.joint_order")
    body_order = _name_order(raw.get("body_order"), location="manifest.body_order")
    raw_fields = raw.get("fields")
    if not isinstance(raw_fields, list):
        raise SonicMotionManifestError("manifest.fields must be a list")
    declared_fields = _validate_optional_field_specs(
        raw_fields,
        num_joints=len(joint_order),
        num_bodies=len(body_order),
    )

    raw_clips = raw.get("clips")
    if not isinstance(raw_clips, list) or not raw_clips:
        raise SonicMotionManifestError("manifest.clips must be a non-empty list")
    clip_paths: list[str] = []
    clip_lengths: list[int] = []
    clip_has_smpl: list[bool] = []
    clip_fps: list[int] = []
    for index, clip in enumerate(raw_clips):
        location = f"manifest.clips[{index}]"
        if not isinstance(clip, dict):
            raise SonicMotionManifestError(f"{location} must be an object")
        clip_has_smpl.append(_clip_has_smpl(clip, declared_fields, location=location))
        if "joint_order" in clip:
            order = _name_order(clip["joint_order"], location=f"{location}.joint_order")
            if order != joint_order:
                raise SonicMotionManifestError(f"{location}.joint_order differs from manifest")
        if "body_order" in clip:
            order = _name_order(clip["body_order"], location=f"{location}.body_order")
            if order != body_order:
                raise SonicMotionManifestError(f"{location}.body_order differs from manifest")
        clip_paths.append(_relative_clip_path(clip.get("path"), location=f"{location}.path"))
        clip_lengths.append(
            _positive_int(clip.get("num_frames"), location=f"{location}.num_frames")
        )
        clip_fps.append(_positive_fps(clip.get("fps"), location=f"{location}.fps"))
    if len(set(clip_fps)) != 1:
        raise SonicMotionManifestError("manifest clips must use one frame rate")

    global_offsets: list[int] = []
    global_num_frames = 0
    for length in clip_lengths:
        global_offsets.append(global_num_frames)
        global_num_frames += length
    if global_num_frames > np.iinfo(np.int64).max:
        raise SonicMotionManifestError("global SONIC frame count exceeds int64 mmap indices")

    if shard_clips and world_size > 1:
        selected = tuple(range(rank, len(raw_clips), world_size))
        if not selected:
            raise ValueError(
                "SONIC clip sharding requires at least one clip per rank; "
                f"got {len(raw_clips)} clips for rank={rank}, world_size={world_size}"
            )
    else:
        selected = tuple(range(len(raw_clips)))
    resolved_paths = tuple(
        _resolve_clip_path(
            manifest_path,
            clip_paths[index],
            location=f"manifest.clips[{index}].path",
        )
        for index in selected
    )
    return _LazyManifest(
        path=manifest_path,
        joint_order=joint_order,
        body_order=body_order,
        declared_fields=declared_fields,
        clip_paths=resolved_paths,
        clip_lengths=tuple(clip_lengths[index] for index in selected),
        clip_has_smpl=tuple(clip_has_smpl[index] for index in selected),
        source_clip_indices=selected,
        global_num_frames=global_num_frames,
        global_clip_offsets=tuple(global_offsets[index] for index in selected),
        fps=clip_fps[0],
    )


def _normalize_optional_fields(
    value: Sequence[str] | None,
    *,
    declared_fields: frozenset[str],
) -> tuple[str, ...]:
    if value is None:
        return tuple(name for name in _OPTIONAL_FIELDS if name in declared_fields)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("optional_fields must be a sequence of field names or None")
    names = tuple(value)
    if len(set(names)) != len(names):
        raise ValueError("optional_fields contains duplicate names")
    unsupported = sorted(set(names).difference(_OPTIONAL_FIELDS))
    if unsupported:
        raise ValueError(f"unsupported optional SONIC motion fields: {unsupported}")
    missing = sorted(set(names).difference(declared_fields))
    if missing:
        raise SonicMotionManifestError(f"manifest does not declare optional fields {missing}")
    return tuple(name for name in _OPTIONAL_FIELDS if name in names)


class BoundedLazySonicMotionLoader:
    """MotionCommand-compatible lazy loader with a clip-count-bounded LRU.

    ``global_indices`` are relative to this loader's clip sequence.  With clip
    sharding enabled, that is the rank-local sequence formed by the rank's
    round-robin clip subset; no distributed runtime or IPC is created here.
    """

    def clip_offsets_torch(self, device: str | torch.device) -> torch.Tensor:
        """在冷路径复制 rank-local clip 起点，避免暴露只读 NumPy 索引的别名。"""
        return torch.from_numpy(self.clip_offsets.copy()).to(device=device, dtype=torch.int64)

    def clip_end_frames_torch(self, device: str | torch.device) -> torch.Tensor:
        """返回与当前分片 frame space 一致的闭区间末帧。"""
        return torch.from_numpy(self.clip_end_frames.copy()).to(device=device, dtype=torch.int64)

    def __init__(
        self,
        manifest_file: str,
        *,
        expected_joint_order: Sequence[str],
        expected_body_order: Sequence[str],
        cache_size: CacheSize = "auto",
        cache_max_size: int = DEFAULT_AUTO_CACHE_SIZE,
        cache_max_bytes: int = DEFAULT_CACHE_MAX_BYTES,
        optional_fields: Sequence[str] | None = (),
        num_envs: int | None = None,
        rank: int = 0,
        world_size: int = 1,
        shard_clips: bool = False,
        global_mmap_sidecar: str | Path | None = None,
        global_mmap_trusted_receipt: str | Path | None = None,
    ) -> None:
        if cache_size != "auto" and (
            isinstance(cache_size, bool) or not isinstance(cache_size, int) or cache_size < 0
        ):
            raise ValueError(
                f"cache_size must be 'auto' or a non-negative integer, got {cache_size!r}"
            )
        if (
            isinstance(cache_max_size, bool)
            or not isinstance(cache_max_size, int)
            or cache_max_size < 1
        ):
            raise ValueError(f"cache_max_size must be a positive integer, got {cache_max_size!r}")
        if (
            isinstance(cache_max_bytes, bool)
            or not isinstance(cache_max_bytes, int)
            or cache_max_bytes < 1
        ):
            raise ValueError(f"cache_max_bytes must be a positive integer, got {cache_max_bytes!r}")
        if num_envs is not None and (
            isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs < 1
        ):
            raise ValueError(f"num_envs must be a positive integer or None, got {num_envs!r}")
        manifest = _load_lazy_manifest(
            manifest_file,
            rank=rank,
            world_size=world_size,
            shard_clips=shard_clips,
        )
        self._joint_permutation = _order_permutation(
            manifest.joint_order,
            expected_joint_order,
            field="joint_order",
        )
        self._body_permutation = _order_permutation(
            manifest.body_order,
            expected_body_order,
            field="body_order",
        )
        _normalize_optional_fields(
            optional_fields,
            declared_fields=manifest.declared_fields,
        )

        self.manifest_path = manifest.path
        self.motion_files = manifest.clip_paths
        self.source_clip_indices = manifest.source_clip_indices
        self.clip_has_smpl = np.asarray(manifest.clip_has_smpl, dtype=np.bool_)
        self.clip_has_smpl.setflags(write=False)
        self.joint_order = tuple(expected_joint_order)
        self.body_order = tuple(expected_body_order)
        self.fps = manifest.fps
        self.num_joints = len(self.joint_order)
        self.num_bodies = len(self.body_order)
        num_frames = sum(manifest.clip_lengths)
        if num_frames > np.iinfo(np.int32).max:
            raise SonicMotionManifestError(
                "rank-local SONIC frame count exceeds the int32 manager index contract"
            )
        self.clip_lengths = np.asarray(manifest.clip_lengths, dtype=np.int32)
        self.num_clips = int(self.clip_lengths.size)
        self.clip_offsets = np.zeros(self.num_clips, dtype=np.int32)
        if self.num_clips > 1:
            self.clip_offsets[1:] = np.cumsum(self.clip_lengths[:-1], dtype=np.int32)
        # Explicit task-owned spelling consumed by the SONIC observation owner.
        # It is the same immutable array, not a second offsets allocation.
        self.clip_starts = self.clip_offsets
        self.clip_end_frames = self.clip_offsets + self.clip_lengths - 1
        self.num_frames = num_frames
        self.global_num_frames = manifest.global_num_frames
        global_clip_offsets = np.asarray(manifest.global_clip_offsets, dtype=np.int64)
        mmap_frame_offsets = global_clip_offsets - self.clip_offsets
        mmap_frame_offsets.setflags(write=False)
        self._global_mmap_frame_offsets = mmap_frame_offsets if np.any(mmap_frame_offsets) else None
        for array in (self.clip_lengths, self.clip_offsets, self.clip_end_frames):
            array.setflags(write=False)

        # Capabilities come from the manifest, not from the caller's optional
        # preselection.  Observation owners discover SMPL columns here and
        # explicitly gather them only when their terms need those references.
        self.available_fields = manifest.declared_fields
        # The constructor option remains validation-only compatibility input;
        # it never hides manifest-declared fields or expands the default six-
        # field MotionData gather.
        self._field_shapes: dict[str, tuple[int, ...]] = {
            "joint_pos": (self.num_joints,),
            "joint_vel": (self.num_joints,),
            "body_pos_w": (self.num_bodies, 3),
            "body_quat_w": (self.num_bodies, 4),
            "body_lin_vel_w": (self.num_bodies, 3),
            "body_ang_vel_w": (self.num_bodies, 3),
            "smpl_joints": (24, 3),
            "smpl_root_quat_w": (4,),
        }
        self._global_mmap_arrays: dict[str, np.ndarray] = {}
        if global_mmap_sidecar is not None and global_mmap_sidecar != "":
            self._global_mmap_arrays = self._load_global_mmap(
                global_mmap_sidecar, trusted_receipt=global_mmap_trusted_receipt
            )
        elif global_mmap_trusted_receipt not in (None, ""):
            raise ValueError("global_mmap_trusted_receipt requires global_mmap_sidecar")
        dtype = np.dtype(np.float32)
        self.joint_pos = LazyMotionFieldSpec((self.num_frames, self.num_joints), dtype)
        self.joint_vel = LazyMotionFieldSpec((self.num_frames, self.num_joints), dtype)
        self.body_pos_w = LazyMotionFieldSpec((self.num_frames, self.num_bodies, 3), dtype)
        self.body_quat_w = LazyMotionFieldSpec((self.num_frames, self.num_bodies, 4), dtype)
        self.body_lin_vel_w = LazyMotionFieldSpec((self.num_frames, self.num_bodies, 3), dtype)
        self.body_ang_vel_w = LazyMotionFieldSpec((self.num_frames, self.num_bodies, 3), dtype)

        if cache_size == "auto":
            # A gather can touch at most one current clip per environment.
            # Bound that working-set estimate by the owner-level ceiling and
            # by the number of clips available on this rank.
            active_envs = DEFAULT_AUTO_CACHE_SIZE if num_envs is None else num_envs
            self.cache_size = min(
                self.num_clips,
                cache_max_size,
                max(1, active_envs),
            )
        else:
            if cache_size > cache_max_size:
                raise ValueError(
                    f"cache_size={cache_size} exceeds cache_max_size={cache_max_size}; "
                    "raise cache_max_size explicitly to opt into a larger resident set"
                )
            self.cache_size = cache_size
        self.cache_max_size = cache_max_size
        self.cache_max_bytes = cache_max_bytes
        self.requested_cache_size = cache_size
        self._cache: OrderedDict[int, _DecodedClip] = OrderedDict()
        self._loaded_clip_count = 0
        self._cached_bytes = 0
        self._peak_cached_bytes = 0
        self._peak_cached_clip_count = 0
        self._grouped_gather_workspaces: dict[
            tuple[bool, int, tuple[str, ...]], dict[str, np.ndarray]
        ] = {}
        # The full rollout and row-scoped reset paths have separate buffers:
        # a partial reset may refresh a small subset while the current full
        # reference still aliases its published workspace. The first full
        # gather prepares both buffers at full capacity, keeping later resets
        # allocation-free without retaining one buffer per reset-row count.
        self._sonic_future_reference_full_workspace: dict[str, np.ndarray] | None = None
        self._sonic_future_reference_partial_workspace: dict[str, np.ndarray] | None = None
        self._sonic_future_reference_partial_capacity = 0

    @property
    def cached_clip_count(self) -> int:
        return len(self._cache)

    @property
    def loaded_clip_count(self) -> int:
        return self._loaded_clip_count

    @property
    def cached_clip_indices(self) -> tuple[int, ...]:
        """Cached rank-local clip indices in oldest-to-newest LRU order."""

        return tuple(self._cache)

    @property
    def cached_bytes(self) -> int:
        return self._cached_bytes

    @property
    def peak_cached_bytes(self) -> int:
        return self._peak_cached_bytes

    @property
    def peak_cached_clip_count(self) -> int:
        return self._peak_cached_clip_count

    def clear_cache(self) -> None:
        self._cache.clear()
        self._cached_bytes = 0

    def get_clip_indices(self, frame_idx: np.ndarray) -> np.ndarray:
        indices = self._normalize_global_indices(frame_idx)
        return np.asarray(
            np.searchsorted(self.clip_offsets, indices, side="right") - 1,
            dtype=np.int32,
        )

    def make_motion_data_buffer(self, num_frames: int) -> LazySonicMotionData:
        if isinstance(num_frames, bool) or not isinstance(num_frames, int) or num_frames < 0:
            raise ValueError(f"num_frames must be a non-negative integer, got {num_frames!r}")
        return LazySonicMotionData(
            joint_pos=np.empty((num_frames, self.num_joints), dtype=np.float32),
            joint_vel=np.empty((num_frames, self.num_joints), dtype=np.float32),
            body_pos_w=np.empty((num_frames, self.num_bodies, 3), dtype=np.float32),
            body_quat_w=np.empty((num_frames, self.num_bodies, 4), dtype=np.float32),
            body_lin_vel_w=np.empty((num_frames, self.num_bodies, 3), dtype=np.float32),
            body_ang_vel_w=np.empty((num_frames, self.num_bodies, 3), dtype=np.float32),
        )

    def get_motion_at_frame(
        self,
        frame_idx: np.ndarray,
        out: MotionData | None = None,
    ) -> MotionData:
        indices = self._normalize_global_indices(frame_idx)
        if out is None:
            out = self.make_motion_data_buffer(int(indices.size))
        # The manager refreshes the current frame into a persistent
        # ``MotionData`` buffer on every step.  Point the gatherer directly at
        # those arrays instead of first allocating a temporary result for each
        # field and copying it a second time.  The mapping itself is a tiny
        # fixed-size view and does not own any rollout-sized storage.
        targets = {
            "joint_pos": out.joint_pos,
            "joint_vel": out.joint_vel,
            "body_pos_w": out.body_pos_w,
            "body_quat_w": out.body_quat_w,
            "body_lin_vel_w": out.body_lin_vel_w,
            "body_ang_vel_w": out.body_ang_vel_w,
        }
        self._gather_fields_into(_REQUIRED_FIELDS, indices, targets)
        return out

    def gather_fields(
        self,
        fields: Sequence[str],
        global_indices: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Gather requested manifest fields from the rank-local frame space."""

        if isinstance(fields, (str, bytes)) or not isinstance(fields, Sequence):
            raise TypeError("fields must be a sequence of field names")
        names = tuple(fields)
        if len(set(names)) != len(names):
            raise ValueError("fields contains duplicate names")
        unavailable = sorted(set(names).difference(self.available_fields))
        if unavailable:
            raise KeyError(f"SONIC motion fields are not available: {unavailable}")
        indices = self._normalize_global_indices(global_indices)
        results = {
            name: np.empty((indices.size, *self._field_shapes[name]), dtype=np.float32)
            for name in names
        }
        self._gather_fields_into(names, indices, results)
        return results

    def gather_fields_grouped(
        self,
        requests: Sequence[tuple[Sequence[str], np.ndarray]],
        *,
        full: bool = True,
    ) -> tuple[dict[str, np.ndarray], ...]:
        """Gather several frame requests while reusing duplicate index groups.

        SONIC's future and SMPL terms often ask for the same frame matrix with
        different fields.  This method merges such requests into one clip
        traversal and keeps a loader-owned output workspace, avoiding repeated
        ``np.unique``/clip-cache lookups and per-step result allocations. Full
        steps and partial resets have separate full-capacity workspaces,
        preventing both alias corruption and one retained allocation per
        reset-row count.
        Returned arrays remain valid until the next grouped gather of the same
        kind; callers should consume them within one observation lifecycle.
        """

        if not isinstance(full, bool):
            raise TypeError("grouped gather 'full' flag must be bool")
        if isinstance(requests, (str, bytes)) or not isinstance(requests, Sequence):
            raise TypeError("requests must be a sequence of (fields, frame_indices) pairs")
        normalized: list[tuple[tuple[str, ...], np.ndarray]] = []
        for request in requests:
            if not isinstance(request, Sequence) or len(request) != 2:
                raise TypeError("each grouped request must contain fields and frame_indices")
            fields, frame_indices = request
            if isinstance(fields, (str, bytes)) or not isinstance(fields, Sequence):
                raise TypeError("grouped request fields must be a sequence of field names")
            names = tuple(fields)
            if len(set(names)) != len(names):
                raise ValueError("fields contains duplicate names")
            unavailable = sorted(set(names).difference(self.available_fields))
            if unavailable:
                raise KeyError(f"SONIC motion fields are not available: {unavailable}")
            normalized.append((names, self._normalize_global_indices(frame_indices)))

        # Keep this list-based rather than hashing full frame vectors: a normal
        # SONIC call has only three requests, while equality remains exact and
        # avoids allocating a bytes key proportional to rollout size.
        groups: list[dict[str, object]] = []
        request_group: list[int] = []
        for names, indices in normalized:
            group_index = next(
                (
                    index
                    for index, group in enumerate(groups)
                    if np.array_equal(indices, cast(np.ndarray, group["indices"]))
                ),
                None,
            )
            if group_index is None:
                group_index = len(groups)
                groups.append({"indices": indices, "names": list(names), "requests": []})
            else:
                merged_names = cast(list[str], groups[group_index]["names"])
                for name in names:
                    if name not in merged_names:
                        merged_names.append(name)
            cast(list[int], groups[group_index]["requests"]).append(len(request_group))
            request_group.append(group_index)

        merged_results: list[dict[str, np.ndarray]] = []
        for group_index, group in enumerate(groups):
            indices = cast(np.ndarray, group["indices"])
            names = tuple(cast(list[str], group["names"]))
            workspace_key = (full, group_index, names)
            workspace = self._grouped_gather_workspaces.get(workspace_key)
            if workspace is None or any(
                values.shape[0] < indices.size for values in workspace.values()
            ):
                workspace = {
                    name: np.empty((indices.size, *self._field_shapes[name]), dtype=np.float32)
                    for name in names
                }
                self._grouped_gather_workspaces[workspace_key] = workspace
            if full:
                partial_key = (False, group_index, names)
                partial = self._grouped_gather_workspaces.get(partial_key)
                capacity = int(indices.size)
                if partial is None or any(
                    values.shape[0] < capacity for values in partial.values()
                ):
                    self._grouped_gather_workspaces[partial_key] = {
                        name: np.empty((capacity, *self._field_shapes[name]), dtype=np.float32)
                        for name in names
                    }
            view = (
                workspace
                if all(values.shape[0] == indices.size for values in workspace.values())
                else {name: values[: indices.size] for name, values in workspace.items()}
            )
            self._gather_fields_into(names, indices, view)
            merged_results.append(view)

        outputs: list[dict[str, np.ndarray]] = []
        for (names, _), group_index in zip(normalized, request_group, strict=True):
            merged = merged_results[group_index]
            outputs.append({name: merged[name] for name in names})
        return tuple(outputs)

    def gather_sonic_future_reference(
        self,
        frame_indices: np.ndarray,
        *,
        joint_permutation: np.ndarray,
        full: bool = False,
    ) -> dict[str, np.ndarray] | None:
        """Gather the fixed SONIC future window from a validated global mmap.

        This task-owned fast path is intentionally separate from
        :meth:`gather_fields_grouped`: the latter preserves the generic field
        ownership/alias contract, while this method writes the four release
        fields directly into their ``(N, 10, ...)`` layout.  Returning ``None``
        for clip-backed loaders keeps the normal lazy gather path unchanged.
        Returned arrays alias an owner workspace and remain valid until the
        next gather of the same kind (full or partial).
        """

        if not self._global_mmap_arrays:
            return None
        if not isinstance(full, bool):
            raise TypeError("SONIC fused future gather 'full' flag must be bool")
        if self.num_joints != 29 or self.num_bodies != 14:
            raise ValueError(
                "SONIC fused future gather requires the release 29-joint/14-body layout"
            )
        indices = np.asarray(frame_indices)
        if indices.ndim != 2 or not np.issubdtype(indices.dtype, np.integer):
            raise TypeError("SONIC future frame indices must be a two-dimensional integer array")
        if indices.shape[1] != 10:
            raise ValueError("SONIC future frame indices must contain exactly 10 frames")
        raw_permutation = np.asarray(joint_permutation)
        if not np.issubdtype(raw_permutation.dtype, np.integer):
            raise TypeError("SONIC joint permutation must use an integer dtype")
        if raw_permutation.shape != (self.num_joints,):
            raise ValueError(
                f"SONIC joint permutation must have shape {(self.num_joints,)}, got {raw_permutation.shape}"
            )
        int32_info = np.iinfo(np.int32)
        if np.any(raw_permutation < int32_info.min) or np.any(raw_permutation > int32_info.max):
            raise ValueError("SONIC joint permutation does not fit int32")
        permutation = raw_permutation.astype(np.int32, copy=False)
        if np.any(permutation < 0) or np.any(permutation >= self.num_joints):
            raise ValueError("SONIC joint permutation contains an out-of-range column")
        # Keep the loader's public bounds semantics for direct callers, then
        # hand a contiguous matrix to the Numba kernel.
        normalized = self._normalize_global_indices(indices.reshape(-1))
        normalized = self._global_mmap_indices(normalized).reshape(indices.shape)
        rows = int(indices.shape[0])
        if full:
            output = self._sonic_future_reference_full_workspace
            if output is None or output["joint_pos"].shape[0] != rows:
                output = self._allocate_sonic_future_reference_workspace(rows)
                self._sonic_future_reference_full_workspace = output
            if self._sonic_future_reference_partial_capacity < rows:
                self._sonic_future_reference_partial_workspace = (
                    self._allocate_sonic_future_reference_workspace(rows)
                )
                self._sonic_future_reference_partial_capacity = rows
            output_view = output
        else:
            output = self._sonic_future_reference_partial_workspace
            if output is None or self._sonic_future_reference_partial_capacity < rows:
                output = self._allocate_sonic_future_reference_workspace(rows)
                self._sonic_future_reference_partial_workspace = output
                self._sonic_future_reference_partial_capacity = rows
            output_view = {name: value[:rows] for name, value in output.items()}
        idx = np.ascontiguousarray(normalized)
        perm = np.ascontiguousarray(permutation)
        output_view["joint_pos"][:] = self._global_mmap_arrays["joint_pos"][idx][:, :, perm]
        output_view["joint_vel"][:] = self._global_mmap_arrays["joint_vel"][idx][:, :, perm]
        output_view["body_pos"][:] = self._global_mmap_arrays["body_pos_w"][idx]
        output_view["body_quat"][:] = self._global_mmap_arrays["body_quat_w"][idx]
        return output_view

    def _allocate_sonic_future_reference_workspace(self, rows: int) -> dict[str, np.ndarray]:
        """Allocate one fixed-layout future workspace for ``rows`` environments."""

        output = {
            "joint_pos": np.empty((rows, 10, self.num_joints), dtype=np.float32),
            "joint_vel": np.empty((rows, 10, self.num_joints), dtype=np.float32),
            "body_pos": np.empty((rows, 10, self.num_bodies, 3), dtype=np.float32),
            "body_quat": np.empty((rows, 10, self.num_bodies, 4), dtype=np.float32),
        }
        return output

    def _gather_fields_into(
        self,
        names: tuple[str, ...],
        indices: np.ndarray,
        results: dict[str, np.ndarray],
    ) -> None:
        """Fill preallocated field arrays for one normalized index vector."""

        if indices.size == 0 or not names:
            return
        if self._global_mmap_arrays:
            mmap_indices = self._global_mmap_indices(indices)
            for name in names:
                np.take(self._global_mmap_arrays[name], mmap_indices, axis=0, out=results[name])
            return
        clip_indices = np.asarray(
            np.searchsorted(self.clip_offsets, indices, side="right") - 1,
            dtype=np.int32,
        )
        # Sort rows once and walk contiguous clip runs.  The former
        # ``flatnonzero(clip_indices == clip_index)`` loop rescanned the full
        # rollout for every active clip (O(num_rows * num_clips)); a stable
        # ordering preserves duplicate-frame output order while reducing this
        # to one sort plus linear run traversal.
        order = np.argsort(clip_indices, kind="stable")
        sorted_clips = clip_indices[order]
        boundaries = np.flatnonzero(np.diff(sorted_clips)) + 1
        starts = np.concatenate((np.asarray([0], dtype=np.intp), boundaries))
        ends = np.concatenate((boundaries, np.asarray([indices.size], dtype=np.intp)))
        for start, end in zip(starts, ends, strict=True):
            rows = order[start:end]
            clip_index = int(sorted_clips[start])
            local_indices = indices[rows] - self.clip_offsets[clip_index]
            clip = self._get_clip(clip_index, names)
            for name in names:
                results[name][rows] = clip.arrays[name][local_indices]

    def _global_mmap_indices(self, indices: np.ndarray) -> np.ndarray:
        """Map normalized rank-local frames using only per-clip offset deltas."""
        offsets = getattr(self, "_global_mmap_frame_offsets", None)
        if offsets is None:
            return indices
        clip_indices = np.searchsorted(self.clip_offsets, indices, side="right") - 1
        return indices + offsets[clip_indices]

    def _normalize_global_indices(self, value: np.ndarray) -> np.ndarray:
        raw = np.asarray(value)
        if raw.ndim != 1 or not np.issubdtype(raw.dtype, np.integer):
            raise TypeError("global frame indices must be a one-dimensional integer array")
        # Preserve int32 owner workspaces on the hot gather path.  The loader
        # only requires an integer index array; widening here would immediately
        # erase the command's overflow-checked fast-path allocation savings.
        indices = (
            raw
            if raw.dtype in (np.dtype(np.int32), np.dtype(np.int64))
            else raw.astype(np.int64, copy=False)
        )
        if np.any(indices < 0):
            indices = np.where(indices < 0, indices + self.num_frames, indices)
        if np.any((indices < 0) | (indices >= self.num_frames)):
            raise IndexError("SONIC global frame index out of bounds")
        return indices

    def _get_clip(self, clip_index: int, fields: tuple[str, ...]) -> _DecodedClip:
        cached = self._cache.get(clip_index)
        if cached is not None:
            missing = tuple(name for name in fields if name not in cached.arrays)
            if missing:
                decoded = self._decode_clip(clip_index, missing)
                merged = _DecodedClip(
                    arrays={**cached.arrays, **decoded.arrays},
                    nbytes=cached.nbytes + decoded.nbytes,
                )
                # The merged field set is needed for this gather, but may not
                # fit the byte budget.  Keep the old entry in that case so the
                # resident cache remains bounded; ``merged`` is a transient
                # miss result and is released after the caller's gather.
                total_without_clip = self._cached_bytes - cached.nbytes
                if (
                    merged.nbytes <= self.cache_max_bytes
                    and total_without_clip + merged.nbytes <= self.cache_max_bytes
                ):
                    cached = merged
                    self._cache[clip_index] = cached
                    self._cached_bytes += decoded.nbytes
                    self._peak_cached_bytes = max(self._peak_cached_bytes, self._cached_bytes)
                else:
                    # Retain the smaller old entry.  The merged result is
                    # returned only for this gather and is not published.
                    cached = merged
            if clip_index in self._cache:
                self._cache.move_to_end(clip_index)
            return cached
        decoded = self._decode_clip(clip_index, fields)
        self._loaded_clip_count += 1
        if self.cache_size == 0 or decoded.nbytes > self.cache_max_bytes:
            return decoded
        while self._cache and (
            len(self._cache) >= self.cache_size
            or self._cached_bytes + decoded.nbytes > self.cache_max_bytes
        ):
            _, evicted = self._cache.popitem(last=False)
            self._cached_bytes -= evicted.nbytes
        self._cache[clip_index] = decoded
        self._cached_bytes += decoded.nbytes
        self._peak_cached_clip_count = max(self._peak_cached_clip_count, len(self._cache))
        self._peak_cached_bytes = max(self._peak_cached_bytes, self._cached_bytes)
        return decoded

    def _decode_clip(self, clip_index: int, fields: tuple[str, ...]) -> _DecodedClip:
        path = self.motion_files[clip_index]
        frame_count = int(self.clip_lengths[clip_index])
        arrays: dict[str, np.ndarray] = {}
        with np.load(path, allow_pickle=False) as archive:
            missing = sorted(set(fields).difference(archive.files))
            if missing:
                raise SonicMotionManifestError(f"clip {path!r} is missing fields {missing}")
            if "fps" not in archive.files:
                raise SonicMotionManifestError(f"clip {path!r} is missing scalar fps metadata")
            clip_fps = np.asarray(archive["fps"])
            if clip_fps.ndim != 0 or int(clip_fps) != self.fps:
                raise SonicMotionManifestError(
                    f"clip {path!r} fps metadata differs from manifest fps={self.fps}"
                )
            for name in fields:
                source = np.asarray(archive[name])
                expected_shape = (frame_count, *self._source_field_shape(name))
                if source.shape != expected_shape:
                    raise SonicMotionManifestError(
                        f"clip {path!r} field {name!r} has shape {source.shape}, "
                        f"expected {expected_shape}"
                    )
                if source.dtype != np.dtype(np.float32):
                    raise SonicMotionManifestError(
                        f"clip {path!r} field {name!r} has dtype {source.dtype}, expected float32"
                    )
                if name in _JOINT_FIELDS and self._joint_permutation is not None:
                    source = source[:, self._joint_permutation]
                elif name in _BODY_FIELDS and self._body_permutation is not None:
                    source = source[:, self._body_permutation]
                if not source.flags.c_contiguous:
                    source = np.ascontiguousarray(source)
                source.setflags(write=False)
                arrays[name] = source
        return _DecodedClip(arrays, sum(array.nbytes for array in arrays.values()))

    def _source_field_shape(self, name: str) -> tuple[int, ...]:
        if name in _JOINT_FIELDS:
            return (len(self.joint_order),)
        if name == "body_quat_w":
            return (len(self.body_order), 4)
        if name in _BODY_FIELDS:
            return (len(self.body_order), 3)
        return self._field_shapes[name]

    @staticmethod
    def _resolve_global_metadata(sidecar: str | Path) -> Path:
        path = Path(sidecar).expanduser()
        metadata = path / "metadata.json" if path.is_dir() else path
        if not metadata.is_file():
            raise SonicMotionManifestError(f"global mmap metadata does not exist: {metadata}")
        return metadata.resolve()

    def _load_global_mmap(
        self, sidecar: str | Path, *, trusted_receipt: str | Path | None
    ) -> dict[str, np.ndarray]:
        """Validate and open read-only global NPY fields on the cold path."""

        metadata_path = self._resolve_global_metadata(sidecar)
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SonicMotionManifestError(f"could not read global mmap metadata: {exc}") from exc
        if not isinstance(metadata, dict) or metadata.get("schema") != _GLOBAL_MMAP_SCHEMA:
            raise SonicMotionManifestError("unsupported global mmap metadata schema")
        if metadata.get("version") != _GLOBAL_MMAP_VERSION:
            raise SonicMotionManifestError("unsupported global mmap metadata version")
        source = metadata.get("source_manifest")
        if not isinstance(source, dict) or source.get("schema") != SONIC_MOTION_SCHEMA:
            raise SonicMotionManifestError("global mmap source_manifest metadata is invalid")
        expected_sha = source.get("sha256")
        if not isinstance(expected_sha, str) or _sha256_file(self.manifest_path) != expected_sha:
            raise SonicMotionManifestError("global mmap source manifest digest differs")
        if metadata.get("frame_count") != self.global_num_frames:
            raise SonicMotionManifestError("global mmap frame_count differs from manifest")
        if tuple(metadata.get("effective_joint_order", ())) != self.joint_order:
            raise SonicMotionManifestError("global mmap effective_joint_order differs from loader")
        if tuple(metadata.get("effective_body_order", ())) != self.body_order:
            raise SonicMotionManifestError("global mmap effective_body_order differs from loader")
        if trusted_receipt is not None and trusted_receipt != "":
            try:
                receipt = json.loads(Path(trusted_receipt).expanduser().read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise SonicMotionManifestError(
                    f"could not read global mmap trusted receipt: {exc}"
                ) from exc
            if (
                not isinstance(receipt, dict)
                or receipt.get("schema") != "unilab.sonic.global_mmap_trusted_receipt"
            ):
                raise SonicMotionManifestError("global mmap trusted receipt schema is invalid")
            if receipt.get("source_manifest_sha256") != expected_sha:
                raise SonicMotionManifestError("global mmap trusted receipt source digest differs")
        entries = metadata.get("fields")
        if not isinstance(entries, dict):
            raise SonicMotionManifestError("global mmap fields metadata is invalid")
        arrays: dict[str, np.ndarray] = {}
        for name in self.available_fields:
            entry = entries.get(name)
            if not isinstance(entry, dict):
                raise SonicMotionManifestError(f"global mmap is missing field {name!r}")
            value = entry.get("path")
            relative = Path(value) if isinstance(value, str) else Path("")
            if not isinstance(value, str) or relative.is_absolute() or ".." in relative.parts:
                raise SonicMotionManifestError(f"global mmap field {name!r} path is invalid")
            try:
                array = np.load(metadata_path.parent / relative, mmap_mode="r", allow_pickle=False)
            except (OSError, ValueError) as exc:
                raise SonicMotionManifestError(f"could not mmap field {name!r}: {exc}") from exc
            expected_shape = (self.global_num_frames, *self._field_shapes[name])
            if tuple(array.shape) != expected_shape or np.dtype(array.dtype) != np.dtype(
                np.float32
            ):
                raise SonicMotionManifestError(f"global mmap field {name!r} shape/dtype mismatch")
            if not array.flags.c_contiguous or array.flags.writeable:
                raise SonicMotionManifestError(
                    f"global mmap field {name!r} must be readonly C-order"
                )
            arrays[name] = array
        return arrays


__all__ = [
    "BoundedLazySonicMotionLoader",
    "LazyMotionFieldSpec",
    "LazySonicMotionData",
]
