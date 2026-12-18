"""Shared filesystem, hashing, and runtime capability helpers."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def atomic_json(path: Path | str, payload: Any) -> Path:
    """Atomically write a JSON file via temp-file + replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        tmp_path.replace(target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def sha256_file(path: Path | str) -> str:
    """Compute SHA-256 hex digest of a file using streaming 1 MiB chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_physics_step_contract() -> None:
    """Verify ``unisim-core`` exposes physics-step tensor and geom-contact interfaces."""
    from unisim.backend.base import SimBackend

    required = ("bind_physics_step_tensor_data", "get_geom_contact_masks")
    missing = [name for name in required if not callable(getattr(SimBackend, name, None))]
    if missing:
        raise RuntimeError(
            "FlashMimic requires unisim SimBackend method(s): "
            + ", ".join(missing)
            + ". Install the pinned official PyPI unilab==1.7.0 and unisim-core==2.11.1 "
            "dependencies documented in docs/INSTALLATION.md."
        )
