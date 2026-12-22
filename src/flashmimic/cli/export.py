"""ONNX & Unitree G1 deployment bundle exporter CLI: ``flashmimic-export``."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def _load_deploy_script(filename: str):
    candidates = (
        Path(__file__).resolve().parents[3] / "deploy",
        Path.cwd() / "deploy",
        Path(__file__).resolve().parents[1] / "_bundled_deploy",
    )
    deploy_dir = next((d for d in candidates if (d / filename).is_file()), None)
    if deploy_dir is None:
        raise FileNotFoundError(
            f"Could not locate deploy script {filename!r} in {[str(c) for c in candidates]}"
        )
    script_path = deploy_dir / filename
    if str(deploy_dir) not in sys.path:
        sys.path.insert(0, str(deploy_dir))
    spec = importlib.util.spec_from_file_location(f"_flashmimic_deploy_{script_path.stem}", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv: list[str] | None = None) -> int:
    mod = _load_deploy_script("export_onnx.py")
    return int(mod.main(argv))


if __name__ == "__main__":
    raise SystemExit(main())
