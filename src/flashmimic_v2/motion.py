"""One row per control frame. Exclusive clip ends. MuJoCo wxyz everywhere."""

from collections.abc import Sequence
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from flashmimic.robots import G1, RobotSpec

BODIES = list(G1.bodies)
ORDER = list(G1.policy_to_joint)
# 14 x (xyz wxyz v omega), q, dq (G1 29-DoF default)
WIDTH = G1.ref_width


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


def load_clip_blacklist(path, *, expected_sha256: str | None = None) -> set[int]:
    """Load training-only excluded clip indices from a JSONL or JSON blacklist file."""
    p = Path(path)
    raw = p.read_bytes()
    if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(f"clip blacklist sha256 mismatch: {p}")
    text = raw.decode("utf-8").strip()
    if not text:
        return set()
    if p.suffix == ".jsonl":
        out: set[int] = set()
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if isinstance(row, int):
                out.add(int(row))
            elif "clip_idx" in row:
                out.add(int(row["clip_idx"]))
            elif "idx" in row:
                out.add(int(row["idx"]))
            elif "index" in row:
                out.add(int(row["index"]))
            elif "id" in row and isinstance(row["id"], int):
                out.add(int(row["id"]))
            else:
                raise ValueError(f"blacklist entry missing clip_idx/idx/index: {row!r}")
        return out
    doc = json.loads(text)
    items = doc.get("excluded_clips", doc.get("clip_indices", [])) if isinstance(doc, dict) else doc
    return {int(x) for x in items}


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


def _verify_sidecar_receipts(
    store: Path,
    *,
    manifest_sha: str,
    meta_sha: str,
    meta_fields: dict[str, dict],
    receipt_path: Path | str | None = None,
) -> None:
    """Bind trusted-receipt.json and verify_receipt.json (when present) to manifest.json and metadata.json."""
    trusted_path = store / "trusted-receipt.json"
    if trusted_path.is_file():
        tr = json.loads(trusted_path.read_text(encoding="utf-8"))
        if not isinstance(tr, dict):
            raise ValueError(f"Invalid trusted-receipt.json (expected object): {trusted_path}")
        if tr.get("schema") != "unilab.sonic.global_mmap_trusted_receipt" or type(tr.get("version")) is not int or tr.get("version") != 1:
            raise ValueError(f"Invalid trusted-receipt.json schema/version: {trusted_path}")
        tr_msha = tr.get("source_manifest_sha256")
        tr_meta_sha = tr.get("sidecar_metadata_sha256")
        if not _is_sha256_hex(tr_msha) or str(tr_msha).strip().lower() != manifest_sha:
            raise ValueError(
                f"trusted-receipt.json source_manifest_sha256 mismatch for {trusted_path}: "
                f"expected {manifest_sha}, got {tr_msha!r}"
            )
        if not _is_sha256_hex(tr_meta_sha) or str(tr_meta_sha).strip().lower() != meta_sha:
            raise ValueError(
                f"trusted-receipt.json sidecar_metadata_sha256 mismatch for {trusted_path}: "
                f"expected {meta_sha}, got {tr_meta_sha!r}"
            )
        tr_fields = tr.get("field_sha256")
        if not isinstance(tr_fields, dict):
            raise ValueError(f"trusted-receipt.json missing field_sha256 mapping: {trusted_path}")
        for k in _STORE_KEYS:
            fsha = tr_fields.get(k)
            msha = meta_fields[k]["sha256"].strip().lower()
            if not _is_sha256_hex(fsha) or str(fsha).strip().lower() != msha:
                raise ValueError(
                    f"trusted-receipt.json field_sha256[{k!r}] mismatch for {trusted_path}: "
                    f"receipt has {fsha!r}, metadata has {msha}"
                )

    receipt_candidates: list[Path] = []
    default_verify_receipt = store / "verify_receipt.json"
    if default_verify_receipt.is_file():
        receipt_candidates.append(default_verify_receipt)
    if receipt_path is not None:
        explicit_rp = Path(receipt_path).expanduser().resolve()
        if not explicit_rp.is_file():
            raise FileNotFoundError(f"Explicit verify_receipt.json not found: {explicit_rp}")
        if explicit_rp not in receipt_candidates:
            receipt_candidates.append(explicit_rp)

    for rp in receipt_candidates:
        rec = json.loads(rp.read_text(encoding="utf-8"))
        if not isinstance(rec, dict):
            raise ValueError(f"Invalid verify_receipt.json (expected object): {rp}")
        if rec.get("schema") != "sonic.official-store-readback.v1":
            raise ValueError(f"Invalid verify_receipt.json schema: {rp}")
        if "status" in rec and rec["status"] != "ok":
            raise ValueError(f"verify_receipt.json status is not 'ok' ({rec['status']!r}): {rp}")
        if (
            rec.get("all_clip_sha_verified") is not True
            or rec.get("all_fields_finite") is not True
            or rec.get("mmap_bitwise_equal_to_store") is not True
        ):
            raise ValueError(f"verify_receipt.json does not attest full bitwise verification: {rp}")

        rec_manifest = rec.get("manifest")
        rec_msha_nested = rec_manifest.get("sha256") if isinstance(rec_manifest, dict) else None
        rec_msha_top = rec.get("source_manifest_sha256")
        if rec_msha_nested is None and rec_msha_top is None:
            raise ValueError(f"verify_receipt.json missing manifest SHA-256: {rp}")
        for label, cand in (("manifest.sha256", rec_msha_nested), ("source_manifest_sha256", rec_msha_top)):
            if cand is not None and (not _is_sha256_hex(cand) or str(cand).strip().lower() != manifest_sha):
                raise ValueError(
                    f"verify_receipt.json {label} mismatch for {rp}: expected {manifest_sha}, got {cand!r}"
                )

        rec_meta = rec.get("mmap_metadata")
        rec_meta_nested = rec_meta.get("sha256") if isinstance(rec_meta, dict) else None
        rec_meta_top = rec.get("metadata_sha256")
        if rec_meta_nested is None and rec_meta_top is None:
            raise ValueError(f"verify_receipt.json missing metadata SHA-256: {rp}")
        for label, cand in (("mmap_metadata.sha256", rec_meta_nested), ("metadata_sha256", rec_meta_top)):
            if cand is not None and (not _is_sha256_hex(cand) or str(cand).strip().lower() != meta_sha):
                raise ValueError(
                    f"verify_receipt.json {label} mismatch for {rp}: expected {meta_sha}, got {cand!r}"
                )


def _validate_store_manifest_binding(
    store: Path,
    manifest: Path,
    spec: RobotSpec,
    *,
    receipt_path: Path | str | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Verify full mmap store metadata, receipts, canonical paths, headers, and SHA-256 BEFORE any memmap or allocation."""
    meta_path = store / "metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Motion store metadata.json not found: {meta_path}")
    if not manifest.is_file():
        raise FileNotFoundError(f"Motion manifest.json not found: {manifest}")

    manifest_raw = manifest.read_bytes()
    manifest_sha = hashlib.sha256(manifest_raw).hexdigest()
    manifest_doc = json.loads(manifest_raw.decode("utf-8"))
    meta_raw = meta_path.read_bytes()
    meta_sha_actual = hashlib.sha256(meta_raw).hexdigest()
    meta = json.loads(meta_raw.decode("utf-8"))

    if not isinstance(meta, dict):
        raise ValueError(f"Motion store metadata.json must be a JSON object: {meta_path}")
    if meta.get("schema") != "unilab.sonic.global_mmap_store":
        raise ValueError(
            f"Motion store metadata schema mismatch for {meta_path}: "
            f"expected 'unilab.sonic.global_mmap_store', got {meta.get('schema')!r}"
        )
    if type(meta.get("version")) is not int or meta.get("version") != 1:
        raise ValueError(
            f"Motion store metadata version mismatch for {meta_path}: expected 1, got {meta.get('version')!r}"
        )
    if "schema_version" in meta and (
        type(meta["schema_version"]) is not int or meta["schema_version"] != 1
    ):
        raise ValueError(
            f"Motion store metadata schema_version mismatch for {meta_path}: got {meta['schema_version']!r}"
        )

    if (
        tuple(meta.get("effective_body_order", ())) != spec.bodies
        or tuple(meta.get("effective_joint_order", ())) != spec.joints
    ):
        raise ValueError(f"store order mismatch for {spec.name}")

    src_manifest = meta.get("source_manifest")
    meta_sha = src_manifest.get("sha256") if isinstance(src_manifest, dict) else None
    if not _is_sha256_hex(meta_sha):
        raise ValueError(
            f"Motion store metadata missing valid source_manifest.sha256: {meta_path}"
        )
    if str(meta_sha).strip().lower() != manifest_sha:
        raise ValueError(
            f"Motion store source_manifest.sha256 mismatch for {store}: "
            f"store expects {str(meta_sha).strip().lower()}, manifest {manifest} has {manifest_sha}"
        )
    if isinstance(src_manifest, dict):
        if "schema" in src_manifest and "schema" in manifest_doc and src_manifest["schema"] != manifest_doc["schema"]:
            raise ValueError(
                f"Motion store source_manifest.schema ({src_manifest['schema']!r}) != "
                f"manifest schema ({manifest_doc['schema']!r})"
            )
        if "version" in src_manifest and "version" in manifest_doc and src_manifest["version"] != manifest_doc["version"]:
            raise ValueError(
                f"Motion store source_manifest.version ({src_manifest['version']!r}) != "
                f"manifest version ({manifest_doc['version']!r})"
            )

    clips = manifest_doc.get("clips") if isinstance(manifest_doc, dict) else None
    if not isinstance(clips, list) or not clips:
        raise ValueError(f"Motion manifest has no clips: {manifest}")
    clip_lengths = [int(c["num_frames"]) for c in clips]
    if any(length <= 0 for length in clip_lengths):
        raise ValueError(f"Motion manifest contains non-positive clip length: {manifest}")
    ends = np.cumsum(clip_lengths, dtype=np.int64)
    total = int(ends[-1])
    if total <= 0:
        raise ValueError(f"Motion manifest has non-positive total frames ({total}): {manifest}")

    meta_clip_count = meta.get("clip_count")
    if type(meta_clip_count) is not int or meta_clip_count != len(clips):
        raise ValueError(
            f"Motion store clip_count ({meta_clip_count!r}) != manifest clip count ({len(clips)})"
        )

    meta_frames = meta.get("frame_count")
    if type(meta_frames) is not int or meta_frames != total:
        raise ValueError(
            f"Motion store frame_count ({meta_frames!r}) != manifest total frames ({total})"
        )
    if "total_frames" in meta and (type(meta["total_frames"]) is not int or meta["total_frames"] != total):
        raise ValueError(
            f"Motion store total_frames ({meta['total_frames']!r}) != manifest total frames ({total})"
        )
    if "clip_lengths" in meta:
        if not isinstance(meta["clip_lengths"], list) or meta["clip_lengths"] != clip_lengths:
            raise ValueError(f"Motion store clip_lengths disagrees with manifest: {meta_path}")
    if "clip_offsets" in meta:
        expected_offsets = [0, *(int(x) for x in ends[:-1])]
        if not isinstance(meta["clip_offsets"], list) or meta["clip_offsets"] != expected_offsets:
            raise ValueError(f"Motion store clip_offsets disagrees with manifest: {meta_path}")

    manifest_src_ids = [
        int(c["source_clip_id"])
        for c in clips
        if isinstance(c, dict) and type(c.get("source_clip_id")) is int
    ]
    all_have_src_ids = len(manifest_src_ids) == len(clips)
    if "clip_source_ids" in meta:
        meta_src_ids = meta["clip_source_ids"]
        if (
            not isinstance(meta_src_ids, list)
            or any(type(x) is not int for x in meta_src_ids)
            or not all_have_src_ids
            or meta_src_ids != manifest_src_ids
        ):
            raise ValueError(
                f"Motion store clip_source_ids ({meta_src_ids!r}) disagrees with manifest source_clip_id sequence"
            )
    elif all_have_src_ids:
        raise ValueError(
            f"Motion store metadata missing clip_source_ids required to match manifest source_clip_id sequence: {meta_path}"
        )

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
        raise ValueError(f"Motion store metadata missing required 'fields' mapping: {meta_path}")

    # Phase 1: Pure-I/O metadata, canonical path, receipt, header & SHA-256 verification across ALL 6 fields.
    # Zero np.load / np.memmap calls occur until EVERY check succeeds.
    verified_entries: dict[str, dict] = {}
    canonical_paths: dict[str, Path] = {}
    for k in _STORE_KEYS:
        entry = meta_fields.get(k)
        if not isinstance(entry, dict):
            raise ValueError(f"Motion store metadata missing field entry for {k!r}: {meta_path}")
        expected_rel = f"arrays/{k}.npy"
        raw_rel = entry.get("path")
        if not isinstance(raw_rel, str) or raw_rel != expected_rel:
            raise ValueError(
                f"Motion store metadata field {k!r} path must strictly equal {expected_rel!r}, got {raw_rel!r}"
            )
        expected_sha = entry.get("sha256")
        if not _is_sha256_hex(expected_sha):
            raise ValueError(
                f"Motion store metadata missing valid 64-hex sha256 for field {k!r}: {meta_path}"
            )
        if entry.get("dtype") != "float32":
            raise ValueError(
                f"Motion store metadata field {k!r} dtype must be 'float32', got {entry.get('dtype')!r}"
            )
        if entry.get("order") != "C":
            raise ValueError(
                f"Motion store metadata field {k!r} order must be 'C', got {entry.get('order')!r}"
            )
        if "shape" not in entry or not isinstance(entry["shape"], list) or tuple(entry["shape"]) != expected_shapes[k]:
            raise ValueError(
                f"Motion store metadata field {k!r} shape {entry.get('shape')!r} != expected {list(expected_shapes[k])}"
            )
        verified_entries[k] = entry
        canonical_paths[k] = store / expected_rel

    _verify_sidecar_receipts(
        store,
        manifest_sha=manifest_sha,
        meta_sha=meta_sha_actual,
        meta_fields=verified_entries,
        receipt_path=receipt_path,
    )

    for k in _STORE_KEYS:
        arr_path = canonical_paths[k]
        if not arr_path.is_file():
            raise FileNotFoundError(f"Motion store array missing: {arr_path}")
        hdr_shape, fortran_order, hdr_dtype = _read_npy_header(arr_path)
        if hdr_dtype != np.float32:
            raise ValueError(f"Motion store array {k!r} dtype {hdr_dtype} != float32: {arr_path}")
        if fortran_order:
            raise ValueError(f"Motion store array {k!r} must be C-contiguous: {arr_path}")
        if hdr_shape != expected_shapes[k]:
            raise ValueError(
                f"Motion store array {k!r} shape {hdr_shape} != expected {expected_shapes[k]}"
            )
        expected_sha = verified_entries[k]["sha256"].strip().lower()
        actual_sha = _sha256_file_stream(arr_path)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Motion store array {k!r} SHA-256 mismatch for {arr_path}: "
                f"metadata expects {expected_sha}, got {actual_sha}"
            )

    # Phase 2: All metadata, receipts, headers, and SHA-256 digests verified; now open read-only memmaps.
    arrays: dict[str, np.ndarray] = {}
    for k in _STORE_KEYS:
        arr_path = canonical_paths[k]
        arr = np.load(arr_path, mmap_mode="r", allow_pickle=False)
        if arr.dtype != np.float32 or not arr.flags.c_contiguous or tuple(arr.shape) != expected_shapes[k]:
            raise ValueError(f"Motion store array {k!r} ABI mismatch on open: {arr_path}")
        arrays[k] = arr
    return ends, arrays


def load_store_tensor(
    store_dir,
    manifest_path,
    *,
    spec: RobotSpec = G1,
    device="cpu",
    chunk_frames: int = 262144,
    receipt_path: Path | str | None = None,
):
    """Stream a RobotSpec mmap store directly into a contiguous float32 tensor without writing an extra .npy copy."""
    import torch

    store, manifest = Path(store_dir), Path(manifest_path)
    ends, arrays = _validate_store_manifest_binding(store, manifest, spec, receipt_path=receipt_path)
    total = int(ends[-1])
    out = torch.empty((total, spec.ref_width), dtype=torch.float32, device=device)
    for a in range(0, total, int(chunk_frames)):
        b = min(a + int(chunk_frames), total)
        chunk = pack({k: v[a:b] for k, v in arrays.items()}, spec=spec).astype(np.float32, copy=False)
        out[a:b].copy_(torch.from_numpy(np.ascontiguousarray(chunk)), non_blocking=False)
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


def sources(seed, native):
    receipt = json.loads((seed / "receipt.json").read_text())
    manifest = native / "data-official-store-v1/manifest.json"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != receipt["source_manifest_sha256"]:
        raise ValueError("manifest")
    store = native / "data-official-mmap-v1"
    meta = json.loads((store / "metadata.json").read_text())
    if meta["effective_body_order"] != BODIES or meta["effective_joint_order"] != json.loads(
        (seed / "joint_names.json").read_text()
    ):
        raise ValueError("order")
    lengths = np.array([x["num_frames"] for x in json.loads(manifest.read_text())["clips"]])
    ids = np.array(json.loads((seed / "source_clip_index.json").read_text()))
    ends = np.load(seed / "motion_ends.npy")
    np.testing.assert_array_equal(
        np.delete(np.arange(len(lengths)), receipt["excluded_clips"]), ids
    )
    np.testing.assert_array_equal(ends, lengths[ids].cumsum())
    if len(ends) != 129780 or receipt["fps"] != 50 or ends[-1] != 47521707:
        raise ValueError("BONES identity")
    shifts = (lengths.cumsum()[ids] - ends).astype(np.int64)
    arrays = {
        k: np.load(store / "arrays" / (k + ".npy"), mmap_mode="r")
        for k in (
            "body_pos_w",
            "body_quat_w",
            "body_lin_vel_w",
            "body_ang_vel_w",
            "joint_pos",
            "joint_vel",
        )
    }
    return arrays, ends, shifts


def bones(path, seed, native, create=False):
    arrays, ends, shifts = sources(Path(seed), Path(native))
    path = Path(path)
    if create:
        tmp = path.with_suffix(".partial.npy")
        if path.exists() or tmp.exists():
            raise FileExistsError(path)
        out = np.lib.format.open_memmap(tmp, "w+", np.float32, (int(ends[-1]), WIDTH))
        start = 0
        for i in np.r_[np.flatnonzero(np.diff(shifts)), len(ends) - 1]:
            shift = shifts[i]
            for a in range(start, int(ends[i]), 65536):
                b = min(a + 65536, ends[i])
                out[a:b] = pack({k: v[a + shift : b + shift] for k, v in arrays.items()})
            start = int(ends[i])
        out.flush()
        del out
        tmp.rename(path)
    data = np.load(path, mmap_mode="r")
    if data.shape != (ends[-1], WIDTH) or data.dtype != np.float32:
        raise ValueError("packed layout")
    idx = np.unique(
        np.r_[
            0,
            ends[-1] - 1,
            ends[np.flatnonzero(np.diff(shifts))],
            np.random.default_rng(555).integers(ends[-1], size=128),
        ]
    )
    raw = idx + shifts[np.searchsorted(ends, idx, side="right")]
    expect = pack({k: v[raw] for k, v in arrays.items()})
    np.testing.assert_array_equal(data[idx].view("u4"), expect.view("u4"))
    for key, sl in zip(
        ("root_pos_w", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w", "joint_pos", "joint_vel"),
        (slice(3), slice(3, 7), slice(7, 10), slice(10, 13), slice(182, 211), slice(211, 240)),
        strict=True,
    ):
        source = np.load(Path(seed) / (key + ".npy"), mmap_mode="r")
        np.testing.assert_array_equal(data[idx, sl].view("u4"), source[idx].view("u4"))
    return data, ends


class Sampling:
    """50-frame failure bins, mixed 1:1 with inverse sqrt coverage, 24-step refresh."""

    def __init__(self, ref, ends, fail_mix=0.5, excluded_clips=None, clip_balance_weights=None):
        import torch

        self.fail_mix = float(fail_mix)
        if not (0.0 <= self.fail_mix <= 1.0):
            raise ValueError(f"invalid fail_mix: {fail_mix!r}")

        lengths = np.diff(np.r_[0, ends])
        count = (lengths + 49) // 50
        ids = np.repeat(np.arange(len(ends)), count)
        self.device = ref.device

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
        if excluded_clips is not None:
            excl_set = set(int(c) for c in excluded_clips)
            if excl_set:
                excl_mask = torch.as_tensor(
                    np.isin(ids, list(excl_set)), dtype=torch.bool, device=self.device
                )
                self.weights = torch.where(excl_mask, torch.zeros_like(self.weights), self.weights)
                weight = torch.where(excl_mask, torch.zeros_like(weight), weight)
        total_w = float(weight.sum().item())
        if total_w <= 0.0:
            raise ValueError("all clips excluded from Sampling")
        self.balance = weight / total_w
        self.cdf = torch.empty_like(self.fail)
        self.reset()

    def reset(self):
        self.steps = 0
        self.fail.fill_(1.0)
        self.visit.fill_(1.0)
        self.refresh()

    def advance(self):
        # Host-side graph selection counts environment steps, including replay prefill.
        self.steps += 1
        return self.steps % 24 == 0

    def bin(self, frame):
        import torch

        c = torch.searchsorted(self.base, frame.long(), right=True) - 1
        return self.offset[c] + (frame - self.base[c]) // 50

    def observe(self, frame, failed, mask=None):
        b = self.bin(frame)
        if mask is None:
            self.visit.scatter_add_(0, b, 1.0 / self.sizes[b])
            self.fail.scatter_add_(0, b, failed.float())
        else:
            m = mask.float()
            self.visit.scatter_add_(0, b, m / self.sizes[b])
            self.fail.scatter_add_(0, b, (failed & mask).float())

    def refresh(self):
        import torch

        rate = (self.fail / self.visit).double()
        rate = torch.minimum(rate, rate.mean() * 200.0)
        w = (0.9 * rate / rate.sum() + 0.1 / len(rate)) * self.weights
        fm = self.fail_mix
        self.cdf.copy_((fm * (w / w.sum()) + (1.0 - fm) * self.balance).cumsum(0))

    def sample(self, n):
        import torch

        def draw():
            return torch.rand(n, device=self.device)

        b = torch.searchsorted(self.cdf, draw(), right=True).clamp_max(len(self.cdf) - 1)
        clip = self.ids[b]
        local = (
            self.begin[b]
            + (draw() * self.sizes[b]).long()
            - torch.randint(200, (n,), device=self.device)
        )
        return clip.int(), (self.base[clip] + local.clamp_min(0)).int()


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
        rewind=(15, 75),
        schedule_mode="v1",
        excluded_clips=None,
    ):
        import torch

        self.num_envs = int(num_envs)
        self.schedule_mode = str(schedule_mode)
        if self.schedule_mode not in ("v1", "v2", "v3"):
            raise ValueError(f"invalid schedule_mode: {schedule_mode!r}")
        self.rewind_min, self.rewind_max = int(rewind[0]), int(rewind[1])
        if not (1 <= self.rewind_min <= self.rewind_max):
            raise ValueError("invalid rewind window")
        path = Path(core_index)
        raw_bytes = path.read_bytes()
        if core_sha256 is not None and hashlib.sha256(raw_bytes).hexdigest() != core_sha256:
            raise ValueError("core index sha256 mismatch")
        doc = json.loads(raw_bytes)
        eligible = doc["eligible"]
        core = doc["core"]
        if len(eligible) != len(ends) or len(core) != len(set(core)) or len(core) == 0:
            raise ValueError("invalid prototype coreset")
        pos = {int(src_id): idx for idx, src_id in enumerate(eligible)}
        if len(pos) != len(eligible) or not all(int(c) in pos for c in core):
            raise ValueError("core clips outside eligible corpus")
        excl_set = set(int(c) for c in (excluded_clips or ()))
        self._core_list = [pos[int(c)] for c in core if pos[int(c)] not in excl_set]
        if not self._core_list:
            raise ValueError("all core clips excluded")
        self._lengths_arr = np.diff(np.r_[0, ends])
        super().__init__(
            ref, ends, fail_mix=0.65 if self.schedule_mode == "v3" else 0.5, excluded_clips=excl_set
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
        f = min(1.0, max(0.0, float(frac)))
        if self.schedule_mode == "v3":
            if f <= 0.06:
                pc, pr = 1.0, 0.0
            elif f <= 0.22:
                t = (f - 0.06) / 0.16
                pc, pr = 1.0 - t, 0.40 * t
            elif f <= 0.72:
                pc, pr = 0.0, 0.40 - 0.22 * (f - 0.22) / 0.50
            else:
                pc, pr = 0.0, 0.18
        elif self.schedule_mode == "v2":
            if f <= 0.06:
                pc, pr = 1.0, 0.0
            elif f <= 0.22:
                t = (f - 0.06) / 0.16
                pc, pr = 1.0 - t, 0.40 * t
            elif f <= 0.70:
                pc, pr = 0.0, 0.40 - 0.32 * (f - 0.22) / 0.48
            else:
                pc, pr = 0.0, 0.08
        else:
            if f <= 0.10:
                pc, pr = 1.0, 0.0
            elif f <= 0.30:
                pc, pr = 1.0 - (f - 0.10) / 0.20, 0.50
            elif f <= 0.80:
                pc, pr = 0.0, 0.50 - 0.40 * (f - 0.30) / 0.50
            else:
                pc, pr = 0.0, 0.10
        self.p_core.fill_(pc)
        self.p_crit.fill_(pr)

    def observe(self, frame, failed, mask=None):
        import torch

        super().observe(frame, failed, mask=mask)
        hit = failed if mask is None else (failed & mask)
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
        rewind = torch.randint(self.rewind_min, self.rewind_max + 1, (n,), device=self.device)
        f_crit = torch.maximum(safe_last - rewind, self.base[c_crit])

        use_core = torch.rand(n, device=self.device) < self.p_core
        c_mix = torch.where(use_core, c_core, c_base.long())
        f_mix = torch.where(use_core, f_core, f_base.long())
        use_crit = (~use_core) & has_crit & (torch.rand(n, device=self.device) < self.p_crit)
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
        super().__init__(ref, ends, fail_mix=fail_mix, clip_balance_weights=clip_bal)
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

        super().observe(frame, failed, mask=mask)
        hit = failed if mask is None else (failed & mask)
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
        rewind = torch.randint(self.rewind_min, self.rewind_max + 1, (n,), device=self.device)
        f_crit = torch.maximum(safe_last - rewind, self.base[c_crit])
        use_crit = has_crit & (torch.rand(n, device=self.device) < self.p_crit)
        return (
            torch.where(use_crit, c_crit, c_base.long()).int(),
            torch.where(use_crit, f_crit, f_base.long()).int(),
        )


class FlatTerrainMixedSampling:
    """CUDA-graph-safe stratified mixer combining full BONES-129k flat + paired terrain samplers.

    Supports either the legacy single-ramp interface (``terrain_prob_start``,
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

    def observe(self, frame, failed):
        is_terr = frame >= self.flat_total_frames
        flat_frame = frame.clamp_max(self.flat_total_frames - 1)
        terr_frame = (frame - self.flat_total_frames).clamp_min(0)
        self.flat_sampler.observe(flat_frame, failed, mask=~is_terr)
        self.terrain_sampler.observe(terr_frame, failed, mask=is_terr)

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
