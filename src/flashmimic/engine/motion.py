"""One row per control frame. Exclusive clip ends. MuJoCo wxyz everywhere."""

from collections.abc import Mapping, Sequence
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from flashmimic.engine.schedule import eval_sampler_probs
from flashmimic.robots import G1, RobotSpec

BODIES = list(G1.bodies)
ORDER = list(G1.policy_to_joint)
# 14 x (xyz wxyz v omega), q, dq (G1 29-DoF default)
WIDTH = G1.ref_width

EXPLICIT_MANIFEST_SOURCE_ID_KEYS: tuple[str, ...] = ("source_clip_id", "clip_id", "source_idx")


def extract_manifest_source_ids(
    clips: Sequence[Mapping[str, object]],
    *,
    path_label: str = "<manifest>",
) -> list[int] | None:
    """Extract explicit integer source clip IDs from manifest clip rows.

    Accepts ``source_clip_id``, ``clip_id`` (integer), and ``source_idx`` identically across
    store verification, core-index building, and training runtime. Rejects contradictory,
    partial, duplicate, boolean, or negative values fail-closed.
    """
    if not clips:
        return None
    out: list[int] = []
    missing_rows: list[int] = []
    for row_idx, c in enumerate(clips):
        if not isinstance(c, Mapping):
            return None
        present: dict[str, int] = {}
        for key in EXPLICIT_MANIFEST_SOURCE_ID_KEYS:
            if key in c and c[key] is not None:
                raw_val = c[key]
                if isinstance(raw_val, bool) or not isinstance(raw_val, int) or raw_val < 0:
                    raise ValueError(
                        f"Manifest clip[{row_idx}].{key} must be a non-negative integer, "
                        f"got {raw_val!r}: {path_label}"
                    )
                present[key] = int(raw_val)
        if not present:
            missing_rows.append(row_idx)
            continue
        if len(set(present.values())) > 1:
            raise ValueError(
                f"Conflicting clip source IDs in manifest {path_label} row {row_idx}: {present}"
            )
        out.append(next(iter(present.values())))
    if not out:
        return None
    if missing_rows:
        raise ValueError(
            f"Manifest {path_label} has partial explicit clip source IDs "
            f"(missing on rows {missing_rows[:6]}...)"
        )
    if len(set(out)) != len(out):
        raise ValueError(f"Manifest {path_label} contains duplicate explicit clip source IDs")
    return out


def pack(fields, spec: RobotSpec = G1):
    body = np.concatenate(
        [fields["body_" + k + "_w"] for k in ("pos", "quat", "lin_vel", "ang_vel")], axis=-1
    )
    nb, dof = len(spec.bodies), spec.dof
    if body.shape[1:] != (nb, 13) or fields["joint_pos"].shape[-1] != dof or fields["joint_vel"].shape[-1] != dof:
        raise ValueError((body.shape, fields["joint_pos"].shape, dof))
    return np.concatenate(
        (body.reshape(len(body), 13 * nb), fields["joint_pos"], fields["joint_vel"]), axis=-1
    )


def _strict_int(val: object, *, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{label} must be a strict int (not bool/float), got {val!r} ({type(val).__name__})")
    return int(val)


def resolve_clip_blacklist(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
    manifest_clip_names: Sequence[str] | None = None,
    manifest_source_ids: Sequence[int] | None = None,
    eligible_source_ids: Sequence[int] | None = None,
    num_clips: int | None = None,
    require_manifest_names: bool = False,
) -> tuple[set[int], str]:
    """Load clip exclusions (0-based row positions) from JSON or JSONL with optional SHA & name checks."""
    p = Path(path)
    raw = p.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and actual_sha != expected_sha256.strip().lower():
        raise ValueError(f"clip blacklist sha256 mismatch: {p}")
    text = raw.decode("utf-8").strip()
    if not text:
        return set(), actual_sha

    n_clips = len(manifest_clip_names) if manifest_clip_names is not None else (int(num_clips) if num_clips is not None else None)
    if manifest_clip_names is not None and num_clips is not None and len(manifest_clip_names) != int(num_clips):
        raise ValueError(f"manifest_clip_names length ({len(manifest_clip_names)}) != num_clips ({num_clips})")

    name_to_pos: dict[str, int] | None = None
    if manifest_clip_names is not None:
        name_to_pos = {}
        for idx, nm in enumerate(manifest_clip_names):
            if not isinstance(nm, str) or not nm:
                raise ValueError(f"Blacklist {p}: missing or invalid manifest clip name at row {idx}: {nm!r}")
            if nm in name_to_pos:
                raise ValueError(f"Blacklist {p}: duplicate manifest clip name {nm!r}")
            name_to_pos[nm] = idx
    src_to_pos = {int(sid): idx for idx, sid in enumerate(manifest_source_ids)} if manifest_source_ids is not None else None

    def _bounds(indices: set[int]) -> set[int]:
        if n_clips is not None and any(i < 0 or i >= n_clips for i in indices):
            raise ValueError(f"Blacklist indices out of range [0, {n_clips}) for {p}")
        return indices

    def _verify_pairs(pairs: list[tuple[int, str]], declared_total: object = None) -> set[int]:
        if manifest_clip_names is None or name_to_pos is None:
            if require_manifest_names:
                raise ValueError(f"Blacklist {p} declares positional clip names and requires manifest_clip_names")
            return _bounds({pos for pos, _ in pairs})
        is_full = type(declared_total) is int and len(manifest_clip_names) == int(declared_total)
        if not is_full and not any(nm in name_to_pos for _, nm in pairs):
            return set()  # Already-clean subset (e.g. actor train split): zero name overlap -> 0 drops.
        out_idx: set[int] = set()
        for pos, nm in pairs:
            if pos < 0 or pos >= len(manifest_clip_names) or str(manifest_clip_names[pos]) != nm:
                actual = manifest_clip_names[pos] if 0 <= pos < len(manifest_clip_names) else "<out-of-range>"
                raise ValueError(
                    f"Blacklist {p} positional/name binding mismatch at row {pos}: "
                    f"manifest has {actual!r}, blacklist expects {nm!r}"
                )
            out_idx.add(pos)
        return out_idx

    _POS_LIST_KEYS = ("excluded_clips", "clip_indices", "clips")
    _ROW_KEYS = ("clip_idx", "idx", "index", "source_clip_id", "id", "clip_id")
    parsed: object = None
    as_rows = False
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        as_rows = True
    if not as_rows and isinstance(parsed, dict):
        if not any(k in parsed for k in (*_POS_LIST_KEYS, "clip_ids", "clip_names", "source_clip_ids")) and any(k in parsed for k in _ROW_KEYS):
            as_rows = True
    elif not as_rows and type(parsed) is int:
        as_rows = True

    if as_rows:
        rows = [parsed] if parsed is not None else [json.loads(ln.strip()) for ln in text.splitlines() if ln.strip()]
        out: set[int] = set()
        pairs: list[tuple[int, str]] = []
        for row in rows:
            if type(row) is int:
                out.add(int(row))
                continue
            if not isinstance(row, dict):
                raise ValueError(f"Unsupported blacklist row in {p}: {row!r}")
            r_pos = next((_strict_int(row[k], label=f"blacklist {k}") for k in ("clip_idx", "idx", "index") if row.get(k) is not None), None)
            r_nm = next((row[k] for k in ("id", "clip_id") if isinstance(row.get(k), str) and row.get(k)), None)
            if r_pos is not None and r_nm is not None:
                pairs.append((r_pos, r_nm))
            elif r_pos is not None:
                out.add(r_pos)
            elif row.get("source_clip_id") is not None:
                if src_to_pos is None:
                    raise ValueError(f"Blacklist {p} declares source_clip_id without manifest_source_ids")
                sid = _strict_int(row["source_clip_id"], label="blacklist source_clip_id")
                if sid in src_to_pos:
                    out.add(src_to_pos[sid])
            elif r_nm is not None:
                if name_to_pos is None:
                    raise ValueError(f"Blacklist {p} declares clip names without manifest_clip_names")
                if r_nm in name_to_pos:
                    out.add(name_to_pos[r_nm])
            elif type(row.get("id")) is int:
                out.add(int(row["id"]))
            else:
                raise ValueError(f"Unsupported blacklist record in {p}: {row!r}")
        if pairs:
            out |= _verify_pairs(pairs)
        return _bounds(out), actual_sha

    if isinstance(parsed, list):
        if not parsed:
            return set(), actual_sha
        if all(isinstance(x, str) for x in parsed):
            if name_to_pos is None:
                raise ValueError(f"Name-only blacklist {p} requires manifest_clip_names")
            return {name_to_pos[x] for x in parsed if x in name_to_pos}, actual_sha
        return _bounds({_strict_int(x, label="blacklist entry") for x in parsed}), actual_sha

    if not isinstance(parsed, dict):
        raise ValueError(f"Unsupported blacklist JSON payload in {p}")

    pos_key = next((k for k in _POS_LIST_KEYS if k in parsed), None)
    raw_names = parsed.get("clip_ids") if "clip_ids" in parsed else parsed.get("clip_names")
    raw_src = parsed.get("source_clip_ids")
    if pos_key is None and raw_names is None and raw_src is None:
        raise ValueError(f"Unrecognized blacklist JSON object keys in {p}: {sorted(parsed.keys())}")

    has_names = isinstance(raw_names, list) and len(raw_names) > 0
    if has_names and any(not isinstance(x, str) or not x for x in raw_names):
        raise ValueError(f"Blacklist {p} 'clip_ids' must contain non-empty strings")
    pos_list = [_strict_int(x, label="blacklist entry") for x in parsed[pos_key]] if pos_key is not None else []

    if pos_key is not None and has_names:
        if len(pos_list) != len(raw_names):
            raise ValueError(f"Blacklist {p} length mismatch: {pos_key} ({len(pos_list)}) vs clip_ids ({len(raw_names)})")
        raw_src_list = (
            [_strict_int(x, label="blacklist source_clip_id") for x in raw_src]
            if isinstance(raw_src, list) and len(raw_src) == len(raw_names)
            else None
        )
        total_src = parsed.get("total_source_clips")
        total_pack = parsed.get("total_clips", parsed.get("total_packed_clips"))
        if (
            manifest_clip_names is not None
            and raw_src_list is not None
            and type(total_src) is int
            and len(manifest_clip_names) == int(total_src)
            and total_pack != total_src
        ):
            return _verify_pairs(list(zip(raw_src_list, raw_names, strict=True)), total_src), actual_sha
        if eligible_source_ids is not None and raw_src_list is not None:
            for pos, expected_sid in zip(pos_list, raw_src_list, strict=True):
                actual_sid = int(eligible_source_ids[pos]) if 0 <= pos < len(eligible_source_ids) else None
                if actual_sid != expected_sid:
                    raise ValueError(
                        f"Blacklist {p} eligible/source_clip_id mismatch at packed row {pos}: "
                        f"eligible maps to source row {actual_sid!r}, blacklist expects {expected_sid!r}"
                    )
        return _verify_pairs(list(zip(pos_list, raw_names, strict=True)), total_pack), actual_sha
    if has_names:
        if name_to_pos is None:
            raise ValueError(f"Name-only blacklist {p} requires manifest_clip_names")
        return {name_to_pos[nm] for nm in raw_names if nm in name_to_pos}, actual_sha
    if pos_key is None and isinstance(raw_src, list):
        if src_to_pos is None:
            raise ValueError(f"Source-ID blacklist {p} requires manifest_source_ids")
        return {src_to_pos[s] for s in (_strict_int(x, label="blacklist source_clip_id") for x in raw_src) if s in src_to_pos}, actual_sha
    return _bounds(set(pos_list)), actual_sha


def load_clip_blacklist(
    path,
    *,
    expected_sha256: str | None = None,
    manifest_clip_names: Sequence[str] | None = None,
    manifest_source_ids: Sequence[int] | None = None,
    num_clips: int | None = None,
) -> set[int]:
    """Load training-only excluded clip indices from a JSONL or JSON blacklist file."""
    excluded, _ = resolve_clip_blacklist(
        path,
        expected_sha256=expected_sha256,
        manifest_clip_names=manifest_clip_names,
        manifest_source_ids=manifest_source_ids,
        num_clips=num_clips,
    )
    return excluded


_STORE_KEYS = (
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
    "joint_pos",
    "joint_vel",
)


def _sha256_file_stream(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_sha256_hex(val: object) -> bool:
    return (
        isinstance(val, str)
        and len(val.strip()) == 64
        and all(c in "0123456789abcdef" for c in val.strip().lower())
    )


def _read_npy_header(path: Path) -> tuple[tuple[int, ...], bool, np.dtype]:
    """Read shape, fortran_order, and dtype from an .npy header via pure file I/O (zero memmap)."""
    with path.open("rb") as fh:
        version = np.lib.format.read_magic(fh)
        if version == (1, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(fh)
        elif version == (2, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(fh)
        else:
            shape, fortran_order, dtype = np.lib.format._read_array_header(fh, version)
    return tuple(int(x) for x in shape), bool(fortran_order), np.dtype(dtype)


def _validate_store_manifest_binding(
    store: Path,
    manifest: Path,
    spec: RobotSpec,
    *,
    receipt_path: Path | str | None = None,
    verify_sha: bool = False,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Verify mmap store metadata, canonical paths, and O(1) .npy headers (full SHA opt-in via verify_sha=True)."""
    del receipt_path  # Sidecar receipts are no longer enforced at training/eval launch.
    meta_path = store / "metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Motion store metadata.json not found: {meta_path}")
    if not manifest.is_file():
        raise FileNotFoundError(f"Motion manifest.json not found: {manifest}")

    manifest_raw = manifest.read_bytes()
    manifest_sha = hashlib.sha256(manifest_raw).hexdigest()
    manifest_doc = json.loads(manifest_raw.decode("utf-8"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    if not isinstance(meta, dict):
        raise ValueError(f"Motion store metadata.json must be a JSON object: {meta_path}")
    if meta.get("schema") != "unilab.sonic.global_mmap_store" or type(meta.get("version")) is not int or meta.get("version") != 1:
        raise ValueError(f"Motion store metadata schema/version mismatch for {meta_path}")
    if (
        tuple(meta.get("effective_body_order", ())) != spec.bodies
        or tuple(meta.get("effective_joint_order", ())) != spec.joints
    ):
        raise ValueError(f"store order mismatch for {spec.name}")

    src_manifest = meta.get("source_manifest")
    meta_sha = src_manifest.get("sha256") if isinstance(src_manifest, dict) else None
    if not _is_sha256_hex(meta_sha):
        raise ValueError(f"Motion store metadata missing valid source_manifest.sha256: {meta_path}")
    if str(meta_sha).strip().lower() != manifest_sha:
        raise ValueError(
            f"Motion store source_manifest.sha256 mismatch for {store}: "
            f"store expects {str(meta_sha).strip().lower()}, manifest {manifest} has {manifest_sha}"
        )

    clips = manifest_doc.get("clips") if isinstance(manifest_doc, dict) else None
    if not isinstance(clips, list) or not clips:
        raise ValueError(f"Motion manifest has no clips: {manifest}")
    clip_lengths = [int(c["num_frames"]) for c in clips]
    if any(length <= 0 for length in clip_lengths):
        raise ValueError(f"Motion manifest contains non-positive clip length: {manifest}")
    ends = np.cumsum(clip_lengths, dtype=np.int64)
    total = int(ends[-1])

    if "clip_count" in meta and meta["clip_count"] is not None:
        if type(meta["clip_count"]) is not int or meta["clip_count"] != len(clips):
            raise ValueError(f"Motion store clip_count ({meta['clip_count']!r}) != manifest clip count ({len(clips)})")
    if type(meta.get("frame_count")) is not int or meta["frame_count"] != total:
        raise ValueError(f"Motion store frame_count ({meta.get('frame_count')!r}) != manifest total frames ({total})")
    if "clip_lengths" in meta and (not isinstance(meta["clip_lengths"], list) or meta["clip_lengths"] != clip_lengths):
        raise ValueError(f"Motion store clip_lengths disagrees with manifest: {meta_path}")

    manifest_src_ids = extract_manifest_source_ids(clips, path_label=str(manifest))
    if "clip_source_ids" in meta:
        meta_src_ids = meta["clip_source_ids"]
        if (
            not isinstance(meta_src_ids, list)
            or any(type(x) is not int for x in meta_src_ids)
            or manifest_src_ids is None
            or meta_src_ids != manifest_src_ids
        ):
            raise ValueError("Motion store clip_source_ids disagrees with manifest source ID sequence")
    elif manifest_src_ids is not None:
        raise ValueError(f"Motion store metadata missing clip_source_ids: {meta_path}")

    nb, dof = len(spec.bodies), spec.dof
    expected_shapes = {
        "body_pos_w": (total, nb, 3),
        "body_quat_w": (total, nb, 4),
        "body_lin_vel_w": (total, nb, 3),
        "body_ang_vel_w": (total, nb, 3),
        "joint_pos": (total, dof),
        "joint_vel": (total, dof),
    }
    meta_fields = meta.get("fields")
    if not isinstance(meta_fields, dict):
        raise ValueError(f"Motion store metadata missing 'fields' mapping: {meta_path}")

    arrays: dict[str, np.ndarray] = {}
    for k in _STORE_KEYS:
        entry = meta_fields.get(k)
        if not isinstance(entry, dict):
            raise ValueError(f"Motion store metadata missing field entry for {k!r}: {meta_path}")
        expected_rel = f"arrays/{k}.npy"
        if entry.get("path") != expected_rel:
            raise ValueError(f"Motion store field {k!r} path must equal {expected_rel!r}, got {entry.get('path')!r}")
        if entry.get("dtype") != "float32" or entry.get("order") != "C" or tuple(entry.get("shape") or ()) != expected_shapes[k]:
            raise ValueError(f"Motion store metadata ABI mismatch for {k!r}: {entry!r}")
        arr_path = store / expected_rel
        if not arr_path.is_file():
            raise FileNotFoundError(f"Motion store array missing: {arr_path}")
        hdr_shape, fortran_order, hdr_dtype = _read_npy_header(arr_path)
        if hdr_dtype != np.float32 or fortran_order or hdr_shape != expected_shapes[k]:
            raise ValueError(
                f"Motion store array {k!r} header mismatch: ({hdr_shape}, {hdr_dtype}, F={fortran_order}) "
                f"vs expected ({expected_shapes[k]}, float32, C)"
            )
        if verify_sha:
            exp_sha = entry.get("sha256")
            if not _is_sha256_hex(exp_sha):
                raise ValueError(f"Motion store metadata missing valid sha256 for {k!r}: {meta_path}")
            act_sha = _sha256_file_stream(arr_path)
            if act_sha != str(exp_sha).strip().lower():
                raise ValueError(f"Motion store array {k!r} SHA-256 mismatch for {arr_path}")
        arrays[k] = np.load(arr_path, mmap_mode="r", allow_pickle=False)
    return ends, arrays


DIRECT_NPZ_MAX_CLIPS = 5000


def load_npz_manifest_tensor(
    manifest_path,
    *,
    spec: RobotSpec = G1,
    device="cpu",
    max_clips: int = DIRECT_NPZ_MAX_CLIPS,
    exclude_clip_ids: Sequence[int] | None = None,
    tail_ref: np.ndarray | None = None,
    tail_lengths: Sequence[int] | None = None,
):
    """Load small custom ``.npz`` motion stores directly from ``manifest.json`` without building an mmap sidecar."""
    import torch

    m_path = Path(manifest_path).expanduser().resolve()
    if not m_path.is_file():
        raise FileNotFoundError(f"Motion manifest.json not found: {m_path}")
    doc = json.loads(m_path.read_text(encoding="utf-8"))
    if tuple(doc.get("body_order", ())) != spec.bodies or tuple(doc.get("joint_order", ())) != spec.joints:
        raise ValueError(f"Motion manifest body/joint order mismatch for {spec.name}: {m_path}")
    clips = doc.get("clips")
    if not isinstance(clips, list) or not clips:
        raise ValueError(f"Motion manifest has no clips: {m_path}")
    if len(clips) > int(max_clips):
        raise ValueError(
            f"Motion manifest has {len(clips)} clips (> {max_clips}); materialize an mmap sidecar first via "
            f"`flashmimic-prepare-data mmap --manifest {m_path} --output <mmap_dir>` and pass --mmap-sidecar."
        )
    excl = {int(c) for c in (exclude_clip_ids or ())}
    kept = [c for i, c in enumerate(clips) if i not in excl]
    if not kept:
        raise ValueError("exclude_clip_ids removed every clip from motion manifest")
    chunks: list[np.ndarray] = []
    lengths: list[int] = []
    for clip in kept:
        rel = Path(clip["path"])
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"Clip path escapes manifest directory: {clip['path']!r}")
        cpath = m_path.parent / rel
        if not cpath.is_file():
            raise FileNotFoundError(f"Clip archive missing: {cpath} (pass --mmap-sidecar if using an mmap-only store)")
        with np.load(cpath, allow_pickle=False) as raw:
            packed = pack({k: np.asarray(raw[k], dtype=np.float32) for k in _STORE_KEYS}, spec=spec)
        chunks.append(np.ascontiguousarray(packed, dtype=np.float32))
        lengths.append(int(packed.shape[0]))
    if (tail_ref is None) != (tail_lengths is None):
        raise ValueError("tail_ref and tail_lengths must both be provided or both be None")
    if tail_ref is not None and tail_lengths is not None:
        t_arr = np.ascontiguousarray(tail_ref, dtype=np.float32)
        t_lens = [int(x) for x in tail_lengths]
        if t_arr.ndim != 2 or t_arr.shape[1] != spec.ref_width or sum(t_lens) != int(t_arr.shape[0]):
            raise ValueError("tail_ref shape does not match spec.ref_width / tail_lengths")
        chunks.append(t_arr)
        lengths.extend(t_lens)
    ends = np.cumsum(lengths, dtype=np.int64)
    out = torch.from_numpy(np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)).to(device=device)
    return out, ends


def load_store_tensor(
    store_dir,
    manifest_path,
    *,
    spec: RobotSpec = G1,
    device="cpu",
    chunk_frames: int = 262144,
    receipt_path: Path | str | None = None,
    exclude_clip_ids: Sequence[int] | None = None,
    verify_sha: bool = False,
    tail_ref: np.ndarray | None = None,
    tail_lengths: Sequence[int] | None = None,
):
    """Stream a RobotSpec mmap store directly into a contiguous float32 tensor without writing an extra .npy copy."""
    import torch

    if (tail_ref is None) != (tail_lengths is None):
        raise ValueError("tail_ref and tail_lengths must both be provided or both be None")
    tail_arr: np.ndarray | None = None
    tail_lens_arr: np.ndarray | None = None
    n_tail = 0
    if tail_ref is not None and tail_lengths is not None:
        tail_arr = np.ascontiguousarray(tail_ref, dtype=np.float32)
        tail_lens_arr = np.asarray([int(x) for x in tail_lengths], dtype=np.int64)
        n_tail = int(tail_arr.shape[0])
        if tail_arr.ndim != 2 or tail_arr.shape[1] != spec.ref_width or int(tail_lens_arr.sum()) != n_tail:
            raise ValueError("tail_ref shape does not match spec.ref_width / tail_lengths")

    store, manifest = Path(store_dir), Path(manifest_path)
    ends, arrays = _validate_store_manifest_binding(
        store, manifest, spec, receipt_path=receipt_path, verify_sha=verify_sha
    )
    if exclude_clip_ids:
        lengths = np.diff(np.r_[0, ends]).astype(np.int64)
        for c in exclude_clip_ids:
            if isinstance(c, bool) or not isinstance(c, (int, np.integer)):
                raise TypeError(f"exclude_clip_ids entries must be strict ints, got {c!r} ({type(c).__name__})")
        excl = sorted({int(c) for c in exclude_clip_ids})
        if any(c < 0 or c >= len(lengths) for c in excl):
            raise ValueError(f"exclude_clip_ids out of range [0, {len(lengths)}): {excl}")
        keep = np.delete(np.arange(len(lengths), dtype=np.int64), excl)
        if len(keep) == 0:
            raise ValueError("exclude_clip_ids removed every clip from motion store")
        ends = np.cumsum(lengths[keep], dtype=np.int64)
        shifts = (lengths.cumsum()[keep] - ends).astype(np.int64)
        total = int(ends[-1])
        out = torch.empty((total + n_tail, spec.ref_width), dtype=torch.float32, device=device)
        start = 0
        for i in np.r_[np.flatnonzero(np.diff(shifts)), len(ends) - 1]:
            shift = int(shifts[i])
            end_i = int(ends[i])
            for a in range(start, end_i, int(chunk_frames)):
                b = min(a + int(chunk_frames), end_i)
                chunk = pack({k: v[a + shift : b + shift] for k, v in arrays.items()}, spec=spec).astype(
                    np.float32, copy=False
                )
                out[a:b].copy_(torch.from_numpy(np.ascontiguousarray(chunk)), non_blocking=False)
            start = end_i
        if tail_arr is not None and tail_lens_arr is not None:
            out[total:].copy_(torch.from_numpy(tail_arr), non_blocking=False)
            ends = np.concatenate((ends, total + np.cumsum(tail_lens_arr, dtype=np.int64)))
        return out, ends
    total = int(ends[-1])
    out = torch.empty((total + n_tail, spec.ref_width), dtype=torch.float32, device=device)
    for a in range(0, total, int(chunk_frames)):
        b = min(a + int(chunk_frames), total)
        chunk = pack({k: v[a:b] for k, v in arrays.items()}, spec=spec).astype(np.float32, copy=False)
        out[a:b].copy_(torch.from_numpy(np.ascontiguousarray(chunk)), non_blocking=False)
    if tail_arr is not None and tail_lens_arr is not None:
        out[total:].copy_(torch.from_numpy(tail_arr), non_blocking=False)
        ends = np.concatenate((ends, total + np.cumsum(tail_lens_arr, dtype=np.int64)))
    return out, ends


def pack_store(path, store_dir, manifest_path, *, spec: RobotSpec = G1, create=False, receipt_path: Path | str | None = None):
    """Pack or load a flat float32 motion array from a RobotSpec mmap store + manifest."""
    store, manifest, path = Path(store_dir), Path(manifest_path), Path(path)
    ends, arrays = _validate_store_manifest_binding(store, manifest, spec, receipt_path=receipt_path)
    if create:
        tmp = path.with_suffix(".partial.npy")
        if path.exists() or tmp.exists():
            raise FileExistsError(path)
        out = np.lib.format.open_memmap(tmp, "w+", np.float32, (int(ends[-1]), spec.ref_width))
        for a in range(0, int(ends[-1]), 65536):
            b = min(a + 65536, int(ends[-1]))
            out[a:b] = pack({k: v[a:b] for k, v in arrays.items()}, spec=spec)
        out.flush()
        del out
        tmp.rename(path)
    data = np.load(path, mmap_mode="r")
    if data.shape != (int(ends[-1]), spec.ref_width) or data.dtype != np.float32:
        raise ValueError(f"packed layout {data.shape}")
    return data, ends


class Sampling:
    """50-frame failure bins, mixed 1:1 with inverse sqrt coverage, 24-step refresh."""

    def __init__(
        self,
        ref,
        ends,
        fail_mix=0.5,
        excluded_clips=None,
        clip_balance_weights=None,
        device=None,
        fail_prior=1.0,
        visit_prior=1.0,
        base_rewind=200,
        fail_decay=1.0,
    ):
        import torch

        self.fail_mix = float(fail_mix)
        if not (0.0 <= self.fail_mix <= 1.0):
            raise ValueError(f"invalid fail_mix: {fail_mix!r}")
        if (
            isinstance(fail_prior, bool)
            or not isinstance(fail_prior, (int, float))
            or not math.isfinite(float(fail_prior))
            or float(fail_prior) <= 0.0
        ):
            raise ValueError(f"invalid fail_prior: {fail_prior!r}")
        if (
            isinstance(visit_prior, bool)
            or not isinstance(visit_prior, (int, float))
            or not math.isfinite(float(visit_prior))
            or float(visit_prior) <= 0.0
        ):
            raise ValueError(f"invalid visit_prior: {visit_prior!r}")
        if isinstance(base_rewind, bool) or not isinstance(base_rewind, int) or base_rewind < 1:
            raise ValueError(f"invalid base_rewind: {base_rewind!r}")
        if (
            isinstance(fail_decay, bool)
            or not isinstance(fail_decay, (int, float))
            or not math.isfinite(float(fail_decay))
            or not (0.0 < float(fail_decay) <= 1.0)
        ):
            raise ValueError(f"invalid fail_decay: {fail_decay!r}")
        self.fail_prior = float(fail_prior)
        self.visit_prior = float(visit_prior)
        self.base_rewind = int(base_rewind)
        self.fail_decay = float(fail_decay)
        self._exc_schedule: tuple[torch.Tensor, torch.Tensor, float, float, float, float] | None = None
        self._exc_last_alpha: float | None = None

        lengths = np.diff(np.r_[0, ends])
        count = (lengths + 49) // 50
        ids = np.repeat(np.arange(len(ends)), count)
        self.device = torch.device(ref.device if device is None else device)

        def tensor(x):
            return torch.as_tensor(x, device=self.device)

        self.base = tensor(np.r_[0, ends[:-1]])
        self.offset = tensor(count.cumsum() - count)
        self.ids = tensor(ids)
        self.begin = (torch.arange(len(ids), device=self.device) - self.offset[self.ids]) * 50
        self.sizes = (tensor(lengths)[self.ids] - self.begin).clamp_max(50)
        self.weights = self.sizes.double() / tensor(count[ids])
        self.fail = torch.ones(len(ids), device=self.device)
        self.visit = torch.ones_like(self.fail)
        if clip_balance_weights is not None:
            cbw = np.asarray(clip_balance_weights, dtype=np.float64)
            if cbw.shape != (len(ends),) or np.any(cbw < 0.0) or not np.isfinite(cbw).all():
                raise ValueError("invalid clip_balance_weights")
            weight = tensor(cbw)[self.ids] * self.weights
        else:
            height = self.fail.double().zero_()
            speed = self.fail.clone().zero_()
            for a in range(0, len(ref), 1 << 20):
                piece = ref[a : a + (1 << 20)]
                if piece.device != self.device:
                    piece = piece.to(self.device)
                f = torch.arange(a, a + len(piece), device=self.device)
                idx = self.bin(f)
                height.scatter_add_(0, idx, piece[:, 2].double())
                speed.scatter_reduce_(0, idx, piece[:, 7:9].norm(dim=1), "amax")
            z = (height / self.sizes).float()
            cell = (z / 0.1).floor().clamp(0, 10).long() * 11 + (speed / 0.5).floor().clamp(
                0, 10
            ).long()
            mass = height.new_zeros(121).scatter_add_(0, cell, self.sizes.double())
            weight = self.sizes / mass[cell].sqrt()
        self.num_total_clips = len(ends)
        self.excluded_clip_set: frozenset[int] = frozenset()
        self.num_excluded_clips = 0
        self.num_active_clips = len(ends)
        self._last_valid_bin: int | None = None
        self._clip_excluded = None
        if excluded_clips is not None:
            excl_set: set[int] = set()
            for c in excluded_clips:
                if isinstance(c, bool) or not isinstance(c, (int, np.integer)):
                    raise TypeError(f"excluded_clips entries must be strict ints (not bool/float), got {c!r}")
                excl_set.add(int(c))
            if excl_set:
                if any(c < 0 or c >= len(ends) for c in excl_set):
                    raise ValueError(f"excluded_clips out of range [0, {len(ends)})")
                self.excluded_clip_set = frozenset(excl_set)
                self.num_excluded_clips = len(excl_set)
                self.num_active_clips = len(ends) - len(excl_set)
                clip_excl = np.zeros(len(ends), dtype=bool)
                clip_excl[list(excl_set)] = True
                self._clip_excluded = torch.as_tensor(
                    clip_excl, dtype=torch.bool, device=self.device
                )
                excl_mask = torch.as_tensor(
                    np.isin(ids, list(excl_set)), dtype=torch.bool, device=self.device
                )
                self.weights = torch.where(excl_mask, torch.zeros_like(self.weights), self.weights)
                weight = torch.where(excl_mask, torch.zeros_like(weight), weight)
                valid_bins = torch.nonzero(~excl_mask, as_tuple=False).reshape(-1)
                if valid_bins.numel() == 0:
                    raise ValueError("all clips excluded from Sampling")
                self._last_valid_bin = int(valid_bins[-1].item())
        total_w = float(weight.sum().item())
        if total_w <= 0.0:
            raise ValueError("all clips excluded from Sampling")
        self.balance = weight / total_w
        self.cdf = torch.empty_like(self.fail)
        self.reset()

    def reset(self):
        self.steps = 0
        self.fail.fill_(self.fail_prior)
        self.visit.fill_(self.visit_prior)
        if self._exc_schedule is not None:
            self._exc_last_alpha = None
            self._update_excitation_balance(0.0)
        self.refresh()

    def install_excitation_schedule(
        self,
        *,
        bal_2d,
        bal_3d,
        start_blend: float,
        end_blend: float,
        start_frac: float,
        end_frac: float,
    ) -> None:
        """Install CUDA-graph-safe two-stage 3D->2D excitation blend schedule."""
        self._exc_schedule = (
            bal_2d.to(dtype=self.balance.dtype, device=self.device).clone(),
            bal_3d.to(dtype=self.balance.dtype, device=self.device).clone(),
            float(start_blend),
            float(end_blend),
            float(start_frac),
            float(end_frac),
        )
        self._exc_last_alpha = float(start_blend)

    def _update_excitation_balance(self, frac: float) -> None:
        if self._exc_schedule is None:
            return
        import torch

        bal_2d, bal_3d, a0, a1, f0, f1 = self._exc_schedule
        f = min(1.0, max(0.0, float(frac)))
        if f <= f0:
            alpha = a0
        elif f >= f1 or f1 <= f0:
            alpha = a1
        else:
            alpha = a0 + (a1 - a0) * (f - f0) / (f1 - f0)
        if (
            self._exc_last_alpha is not None
            and abs(alpha - self._exc_last_alpha) < 1e-3
            and alpha not in (a0, a1)
        ):
            return
        self._exc_last_alpha = alpha
        torch.lerp(bal_3d, bal_2d, alpha, out=self.balance)

    def set_schedule(self, frac: float) -> None:
        self._update_excitation_balance(float(frac))

    def advance(self):
        # Host-side graph selection counts environment steps, including replay prefill.
        self.steps += 1
        return self.steps % 24 == 0

    def bin(self, frame):
        import torch

        c = torch.searchsorted(self.base, frame.long(), right=True) - 1
        return self.offset[c] + (frame - self.base[c]) // 50

    def _observe_mask(self, frame, mask=None):
        if self._clip_excluded is None:
            return mask
        import torch

        c = (torch.searchsorted(self.base, frame.long(), right=True) - 1).clamp(
            0, len(self.base) - 1
        )
        active = ~self._clip_excluded[c]
        return active if mask is None else (mask & active)

    def observe(self, frame, failed, mask=None):
        eff_mask = self._observe_mask(frame, mask)
        b = self.bin(frame)
        if eff_mask is None:
            self.visit.scatter_add_(0, b, 1.0 / self.sizes[b])
            self.fail.scatter_add_(0, b, failed.float())
        else:
            m = eff_mask.float()
            self.visit.scatter_add_(0, b, m / self.sizes[b])
            self.fail.scatter_add_(0, b, (failed & eff_mask).float())

    def refresh(self):
        import torch

        if self.fail_decay < 1.0:
            d = self.fail_decay
            self.fail.sub_(self.fail_prior).mul_(d).add_(self.fail_prior)
            self.visit.sub_(self.visit_prior).mul_(d).add_(self.visit_prior)
        rate = (self.fail / self.visit).double()
        rate = torch.minimum(rate, rate.mean() * 200.0)
        w = (0.9 * rate / rate.sum() + 0.1 / len(rate)) * self.weights
        fm = self.fail_mix
        self.cdf.copy_((fm * (w / w.sum()) + (1.0 - fm) * self.balance).cumsum(0))
        if self._last_valid_bin is not None:
            self.cdf[self._last_valid_bin :] = 1.0

    def sample(self, n):
        import torch

        def draw():
            return torch.rand(n, device=self.device)

        max_bin = self._last_valid_bin if self._last_valid_bin is not None else len(self.cdf) - 1
        b = torch.searchsorted(self.cdf, draw(), right=True).clamp_max(max_bin)
        clip = self.ids[b]
        local = (
            self.begin[b]
            + (draw() * self.sizes[b]).long()
            - torch.randint(self.base_rewind, (n,), device=self.device)
        )
        return clip.int(), (self.base[clip] + local.clamp_min(0)).int()


def critical_rewind_range(value: Sequence[int] | None) -> tuple[int, int]:
    """Inclusive prototype rewind window in frames."""
    if value is None:
        return 15, 75
    if (
        not isinstance(value, Sequence) or len(value) != 2
        or any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) for n in value)
        or not 1 <= value[0] <= value[1]
    ):
        raise ValueError("flashmimic.crit_rewind_range must be [min_frames, max_frames] with 1 <= min <= max")
    return int(value[0]), int(value[1])


class PrototypeCriticalSampling(Sampling):
    """Annealed prototype warmup + failure-critical-point rewind layered on coverage-balanced bins.

    Robot-agnostic, zero reward/termination edits, static-shape CUDA-graph safe, C51-PER compatible.
    """

    def __init__(
        self,
        ref,
        ends,
        core_index,
        num_envs,
        *,
        core_sha256=None,
        rewind=None,
        schedule_mode="standard",
        excluded_clips=None,
        device=None,
        fail_mix=None,
        fail_prior=1.0,
        visit_prior=1.0,
        base_rewind=200,
        fail_decay=1.0,
    ):
        import torch

        self.num_envs = int(num_envs)
        self.schedule_mode = str(schedule_mode)
        eval_sampler_probs(self.schedule_mode, 0.0)  # Validate before loading assets.
        self.rewind_min, self.rewind_max = critical_rewind_range(rewind)
        path = Path(core_index)
        raw_bytes = path.read_bytes()
        if core_sha256 is not None and hashlib.sha256(raw_bytes).hexdigest() != core_sha256:
            raise ValueError("core index sha256 mismatch")
        doc = json.loads(raw_bytes)
        eligible = doc["eligible"]
        core = doc["core"]
        excl_set: set[int] = set()
        for c in (excluded_clips or ()):
            if isinstance(c, bool) or not isinstance(c, (int, np.integer)):
                raise TypeError(f"excluded_clips entries must be strict ints (not bool/float), got {c!r}")
            excl_set.add(int(c))
        tail_ok = len(ends) >= len(eligible) and all(c in excl_set for c in range(len(eligible), len(ends)))
        if not tail_ok or len(core) != len(set(core)) or len(core) == 0:
            raise ValueError("invalid prototype coreset")
        pos = {int(src_id): idx for idx, src_id in enumerate(eligible)}
        if len(pos) != len(eligible) or not all(int(c) in pos for c in core):
            raise ValueError("core clips outside eligible corpus")
        self._core_list = [pos[int(c)] for c in core if pos[int(c)] not in excl_set]
        if not self._core_list:
            raise ValueError("all core clips excluded")
        self._lengths_arr = np.diff(np.r_[0, ends])
        eff_fail_mix = (
            float(fail_mix)
            if fail_mix is not None
            else (0.65 if self.schedule_mode in ("hard_tail", "fast_10m_v2", "sprint_air_10m") else 0.5)
        )
        super().__init__(
            ref,
            ends,
            fail_mix=eff_fail_mix,
            excluded_clips=excl_set,
            device=device,
            fail_prior=fail_prior,
            visit_prior=visit_prior,
            base_rewind=base_rewind,
            fail_decay=fail_decay,
        )
        self.core_clips = torch.as_tensor(self._core_list, dtype=torch.long, device=self.device)
        self.clip_lengths = torch.as_tensor(self._lengths_arr, dtype=torch.long, device=self.device)
        self.critical = torch.full((self.num_envs,), -1, dtype=torch.int32, device=self.device)
        self.p_core = torch.ones((), dtype=torch.float32, device=self.device)
        self.p_crit = torch.zeros((), dtype=torch.float32, device=self.device)

    def reset(self):
        super().reset()
        if hasattr(self, "critical"):
            self.critical.fill_(-1)
            self.p_core.fill_(1.0)
            self.p_crit.fill_(0.0)

    def set_schedule(self, frac):
        f = float(frac)
        self._update_excitation_balance(f)
        pc, pr = eval_sampler_probs(self.schedule_mode, f)
        self.p_core.fill_(pc)
        self.p_crit.fill_(pr)

    def observe(self, frame, failed, mask=None):
        import torch

        eff_mask = self._observe_mask(frame, mask)
        b = self.bin(frame)
        if eff_mask is None:
            self.visit.scatter_add_(0, b, 1.0 / self.sizes[b])
            self.fail.scatter_add_(0, b, failed.float())
            hit = failed
        else:
            m = eff_mask.float()
            self.visit.scatter_add_(0, b, m / self.sizes[b])
            hit = failed & eff_mask
            self.fail.scatter_add_(0, b, hit.float())
        self.critical.copy_(torch.where(hit, frame.int(), self.critical))

    def sample(self, n):
        import torch

        c_base, f_base = super().sample(n)
        idx = torch.randint(len(self.core_clips), (n,), device=self.device)
        c_core = self.core_clips[idx]
        span = (self.clip_lengths[c_core] - 1).clamp_min(1)
        f_core = self.base[c_core] + (torch.rand(n, device=self.device) * span).long()

        src_env = torch.randint(self.num_envs, (n,), device=self.device)
        last = self.critical[src_env].long()
        has_crit = last >= 0
        safe_last = last.clamp_min(0)
        c_crit = (torch.searchsorted(self.base, safe_last, right=True) - 1).clamp(
            0, len(self.base) - 1
        )
        crit_ok = (
            has_crit if self._clip_excluded is None else (has_crit & ~self._clip_excluded[c_crit])
        )
        rewind = torch.randint(self.rewind_min, self.rewind_max + 1, (n,), device=self.device)
        f_crit = torch.maximum(safe_last - rewind, self.base[c_crit])

        use_core = torch.rand(n, device=self.device) < self.p_core
        c_mix = torch.where(use_core, c_core, c_base.long())
        f_mix = torch.where(use_core, f_core, f_base.long())
        use_crit = (~use_core) & crit_ok & (torch.rand(n, device=self.device) < self.p_crit)
        c_out = torch.where(use_crit, c_crit, c_mix)
        f_out = torch.where(use_crit, f_crit, f_mix)
        return c_out.int(), f_out.int()


class SourceBalancedCriticalSampling(Sampling):
    """Family-balanced failure + critical-point rewind sampler for paired terrain corpora."""

    def __init__(
        self,
        ref,
        ends,
        num_envs,
        *,
        family_ids=None,
        family_weights=None,
        fail_mix=0.65,
        rewind=(15, 75),
        p_crit=0.25,
        device=None,
    ):
        import torch

        self.num_envs = int(num_envs)
        self.rewind_min, self.rewind_max = int(rewind[0]), int(rewind[1])
        clip_bal = None
        if family_ids is not None:
            fids = np.asarray(family_ids, dtype=np.int64)
            if fids.shape != (len(ends),):
                raise ValueError("family_ids shape mismatch")
            lengths = np.diff(np.r_[0, ends]).astype(np.float64)
            unique_fams = sorted(int(x) for x in np.unique(fids))
            clip_bal = np.zeros(len(ends), dtype=np.float64)
            for fam in unique_fams:
                m = fids == fam
                target_mass = (
                    float(family_weights[fam])
                    if family_weights is not None and fam in family_weights
                    else 1.0 / len(unique_fams)
                )
                clip_bal[m] = target_mass / max(float(lengths[m].sum()), 1.0)
        super().__init__(ref, ends, fail_mix=fail_mix, clip_balance_weights=clip_bal, device=device)
        self.critical = torch.full((self.num_envs,), -1, dtype=torch.int32, device=self.device)
        self.p_crit_val = float(p_crit)
        self.p_crit = torch.tensor(self.p_crit_val, dtype=torch.float32, device=self.device)

    def reset(self):
        super().reset()
        if hasattr(self, "critical"):
            self.critical.fill_(-1)
            self.p_crit.fill_(self.p_crit_val)

    def observe(self, frame, failed, mask=None):
        import torch

        eff_mask = self._observe_mask(frame, mask)
        b = self.bin(frame)
        if eff_mask is None:
            self.visit.scatter_add_(0, b, 1.0 / self.sizes[b])
            self.fail.scatter_add_(0, b, failed.float())
            hit = failed
        else:
            m = eff_mask.float()
            self.visit.scatter_add_(0, b, m / self.sizes[b])
            hit = failed & eff_mask
            self.fail.scatter_add_(0, b, hit.float())
        self.critical.copy_(torch.where(hit, frame.int(), self.critical))

    def sample(self, n):
        import torch

        c_base, f_base = super().sample(n)
        src_env = torch.randint(self.num_envs, (n,), device=self.device)
        last = self.critical[src_env].long()
        has_crit = last >= 0
        safe_last = last.clamp_min(0)
        c_crit = (torch.searchsorted(self.base, safe_last, right=True) - 1).clamp(
            0, len(self.base) - 1
        )
        crit_ok = (
            has_crit if self._clip_excluded is None else (has_crit & ~self._clip_excluded[c_crit])
        )
        rewind = torch.randint(self.rewind_min, self.rewind_max + 1, (n,), device=self.device)
        f_crit = torch.maximum(safe_last - rewind, self.base[c_crit])
        use_crit = crit_ok & (torch.rand(n, device=self.device) < self.p_crit)
        return (
            torch.where(use_crit, c_crit, c_base.long()).int(),
            torch.where(use_crit, f_crit, f_base.long()).int(),
        )


class FlatTerrainMixedSampling:
    """CUDA-graph-safe stratified mixer combining full flat and paired terrain samplers.

    Supports either a single-ramp interface (``terrain_prob_start``,
    ``terrain_prob_end``, ``terrain_ramp_frac``) or a general piecewise-linear
    knot schedule ``terrain_prob_knots`` of strictly increasing ``(frac, prob)``
    pairs (e.g., mid-training terrain plateau followed by tail flat-polishing
    anneal). All schedule updates mutate the scalar GPU tensor ``p_terrain``
    in-place to remain 100% static-shape CUDA-graph safe.
    """

    def __init__(
        self,
        flat_sampler,
        terrain_sampler,
        *,
        flat_clip_count: int,
        flat_total_frames: int,
        terrain_prob_start: float = 0.5,
        terrain_prob_end: float | None = None,
        terrain_ramp_frac: tuple[float, float] | None = None,
        terrain_prob_knots: Sequence[tuple[float, float]] | None = None,
    ):
        import torch

        self.flat_sampler = flat_sampler
        self.terrain_sampler = terrain_sampler
        self.flat_clip_count = int(flat_clip_count)
        self.flat_total_frames = int(flat_total_frames)
        self.device = flat_sampler.device

        if terrain_prob_knots is not None:
            if terrain_ramp_frac is not None:
                raise ValueError("specify either terrain_prob_knots or terrain_ramp_frac, not both")
            knots = tuple((float(f), float(p)) for f, p in terrain_prob_knots)
            if not knots:
                raise ValueError("terrain_prob_knots must be non-empty")
            prev_f = -1.0
            for f, p in knots:
                if not (math.isfinite(f) and 0.0 <= f <= 1.0):
                    raise ValueError(f"invalid knot frac: {f!r}")
                if not (math.isfinite(p) and 0.0 <= p <= 1.0):
                    raise ValueError(f"invalid knot prob: {p!r}")
                if f <= prev_f:
                    raise ValueError("terrain_prob_knots fractions must be strictly increasing")
                prev_f = f
            self.prob_knots: tuple[tuple[float, float], ...] | None = knots
            self.ramp_frac = None
            self.p_start = self.eval_terrain_prob(0.0)
            self.p_end = self.eval_terrain_prob(1.0)
        else:
            self.prob_knots = None
            self.p_start = float(terrain_prob_start)
            self.p_end = self.p_start if terrain_prob_end is None else float(terrain_prob_end)
            self.ramp_frac = None if terrain_ramp_frac is None else (
                float(terrain_ramp_frac[0]), float(terrain_ramp_frac[1])
            )
            if not (
                math.isfinite(self.p_start)
                and math.isfinite(self.p_end)
                and 0.0 <= self.p_start <= 1.0
                and 0.0 <= self.p_end <= 1.0
            ):
                raise ValueError("terrain_prob must be finite and in [0, 1]")
            if self.ramp_frac is not None:
                a, b = self.ramp_frac
                if not (math.isfinite(a) and math.isfinite(b) and 0.0 <= a <= b <= 1.0):
                    raise ValueError(f"invalid terrain_ramp_frac: {self.ramp_frac!r}")

        self.p_terrain = torch.tensor(self.p_start, dtype=torch.float32, device=self.device)
        self.steps = 0

    def eval_terrain_prob(self, frac: float) -> float:
        if not math.isfinite(frac):
            raise ValueError(f"non-finite schedule frac: {frac!r}")
        f = min(1.0, max(0.0, float(frac)))
        if self.prob_knots is not None:
            if f <= self.prob_knots[0][0]:
                return self.prob_knots[0][1]
            if f >= self.prob_knots[-1][0]:
                return self.prob_knots[-1][1]
            for (f0, p0), (f1, p1) in zip(self.prob_knots[:-1], self.prob_knots[1:]):
                if f <= f1:
                    return p0 + (p1 - p0) * (f - f0) / (f1 - f0)
            return self.prob_knots[-1][1]
        if self.ramp_frac is None:
            return self.p_end
        a, b = self.ramp_frac
        if f <= a:
            return self.p_start
        if f >= b:
            return self.p_end
        return self.p_start + (self.p_end - self.p_start) * (f - a) / max(b - a, 1e-9)

    def reset(self):
        self.steps = 0
        self.flat_sampler.reset()
        self.terrain_sampler.reset()
        self.p_terrain.fill_(self.p_start)

    def advance(self):
        self.steps += 1
        self.flat_sampler.steps = self.steps
        self.terrain_sampler.steps = self.steps
        return self.steps % 24 == 0

    def set_schedule(self, frac: float):
        if not math.isfinite(frac):
            raise ValueError(f"non-finite schedule frac: {frac!r}")
        f = min(1.0, max(0.0, float(frac)))
        if hasattr(self.flat_sampler, "set_schedule"):
            self.flat_sampler.set_schedule(f)
        self.p_terrain.fill_(self.eval_terrain_prob(f))

    def observe(self, frame, failed, mask=None):
        is_terr = frame >= self.flat_total_frames
        flat_frame = frame.clamp_max(self.flat_total_frames - 1)
        terr_frame = (frame - self.flat_total_frames).clamp_min(0)
        flat_mask = ~is_terr if mask is None else (~is_terr & mask)
        terr_mask = is_terr if mask is None else (is_terr & mask)
        self.flat_sampler.observe(flat_frame, failed, mask=flat_mask)
        self.terrain_sampler.observe(terr_frame, failed, mask=terr_mask)

    def refresh(self):
        self.flat_sampler.refresh()
        self.terrain_sampler.refresh()

    def sample(self, n):
        import torch

        cf, ff = self.flat_sampler.sample(n)
        ct, ft = self.terrain_sampler.sample(n)
        ct = ct + self.flat_clip_count
        ft = ft + self.flat_total_frames
        use_terr = torch.rand(n, device=self.device) < self.p_terrain
        return torch.where(use_terr, ct, cf).int(), torch.where(use_terr, ft, ff).int()
