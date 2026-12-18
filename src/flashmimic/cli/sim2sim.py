"""Standalone CPU MuJoCo Sim2Sim verifier CLI: ``flashmimic-sim2sim``."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    # Keep zero-trust import boundary: do not import torch/unilab/unisim here.
    deploy_dir = Path(__file__).resolve().parents[3] / "deploy"
    if not deploy_dir.is_dir():
        deploy_dir = Path.cwd() / "deploy"
    script_path = deploy_dir / "sim2sim_mujoco.py"
    if not script_path.is_file():
        raise FileNotFoundError(f"Could not locate {script_path}")
    if str(deploy_dir) not in sys.path:
        sys.path.insert(0, str(deploy_dir))
    spec = importlib.util.spec_from_file_location("_flashmimic_sim2sim", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return int(mod.main(argv))


if __name__ == "__main__":
    raise SystemExit(main())
