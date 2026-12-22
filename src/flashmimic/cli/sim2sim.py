"""Standalone CPU MuJoCo Sim2Sim verifier CLI: ``flashmimic-sim2sim``."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    # Keep zero-trust import boundary: do not import torch/unilab/unisim here.
    candidates = (
        Path(__file__).resolve().parents[3] / "deploy",
        Path.cwd() / "deploy",
        Path(__file__).resolve().parents[1] / "_bundled_deploy",
    )
    deploy_dir = next((d for d in candidates if (d / "sim2sim_mujoco.py").is_file()), None)
    if deploy_dir is None:
        raise FileNotFoundError(
            f"Could not locate 'sim2sim_mujoco.py' in {[str(c) for c in candidates]}"
        )
    script_path = deploy_dir / "sim2sim_mujoco.py"
    if str(deploy_dir) not in sys.path:
        sys.path.insert(0, str(deploy_dir))
    spec = importlib.util.spec_from_file_location("_flashmimic_sim2sim", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return int(mod.main(argv))


if __name__ == "__main__":
    raise SystemExit(main())
