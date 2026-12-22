"""Download and SHA-256 verify pretrained FlashMimic weights from ``weights/manifest.json``."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

from flashmimic.utils import sha256_file


def _default_manifest() -> Path:
    candidates = (
        Path(__file__).resolve().parents[3] / "weights" / "manifest.json",
        Path.cwd() / "weights" / "manifest.json",
        Path(__file__).resolve().parents[1] / "_bundled_weights" / "manifest.json",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[-1]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="flashmimic-download-weights",
        description="Download and SHA-256 verify pretrained FlashMimic checkpoints & ONNX bundles.",
    )
    p.add_argument("--manifest", type=Path, default=_default_manifest(), help="Path to weights/manifest.json")
    p.add_argument("--output-dir", type=Path, default=Path("weights/downloaded"), help="Destination directory")
    p.add_argument("--model", type=str, default=None, help="Optional specific model ID (default: all)")
    p.add_argument("--list", action="store_true", help="List available models in manifest and exit")
    args = p.parse_args(argv)

    doc = json.loads(args.manifest.read_text(encoding="utf-8"))
    models = doc.get("models", [])
    if args.list:
        for entry in models:
            print(f"{entry['id']:28s}  {entry.get('description', '')}")
        return 0

    selected = [m for m in models if args.model is None or m["id"] == args.model]
    if not selected:
        print(f"ERROR: Model {args.model!r} not found in {args.manifest}", file=sys.stderr)
        return 2

    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    for entry in selected:
        for artifact in entry.get("artifacts", []):
            url = artifact.get("url", "")
            fname = artifact["filename"]
            expected_sha = artifact["sha256"]
            dest = out_dir / fname
            if dest.is_file() and sha256_file(dest) == expected_sha:
                print(f"[OK cached] {dest}")
                continue
            if not url or "TBD" in url or "releases/download/v0.1.0" in url and artifact.get("status") == "staged_pre_release":
                print(
                    f"[PENDING PUBLIC RELEASE] {fname} (sha256={expected_sha[:16]}...): "
                    f"URL placeholder {url!r} will be populated when public release artifacts are uploaded.",
                    file=sys.stderr,
                )
                continue
            print(f"[Downloading] {url} -> {dest}")
            urllib.request.urlretrieve(url, dest)
            actual_sha = sha256_file(dest)
            if actual_sha != expected_sha:
                dest.unlink(missing_ok=True)
                raise RuntimeError(
                    f"SHA-256 mismatch for {fname}: expected {expected_sha}, got {actual_sha}"
                )
            print(f"[Verified] {dest} (sha256={actual_sha[:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
