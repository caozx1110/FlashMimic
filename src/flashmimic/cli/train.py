"""Single-command training CLI: ``flashmimic-train`` (FlashMimic v2 / UniLab TorchEnv Direct)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from flashmimic.config import load_config, validate_flashmimic_v2_config
from flashmimic.utils import atomic_json


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="flashmimic-train",
        description=(
            "Validate and prepare a FlashMimic v2 (UniLab TorchEnv Direct) training run. "
            "For the legacy Manager-Based (MBA) trainer, switch to branch legacy/v1-unilab-mba."
        ),
    )
    p.add_argument(
        "--config",
        type=str,
        default="configs/flashmimic_v2_f5.yaml",
        help="FlashMimic v2 recipe YAML config path (default: configs/flashmimic_v2_f5.yaml)",
    )
    p.add_argument(
        "--motion-manifest",
        type=Path,
        default=None,
        help="Path to motion dataset manifest.json (or set FLASHMIMIC_MOTION_MANIFEST)",
    )
    p.add_argument(
        "--mmap-sidecar",
        type=Path,
        default=None,
        help="Optional global mmap sidecar directory (or set FLASHMIMIC_GLOBAL_MMAP_SIDECAR)",
    )
    p.add_argument(
        "--core-index",
        type=Path,
        default=None,
        help="Path to PrototypeCriticalSampling core-v1/index.json (or set FLASHMIMIC_CORE_INDEX)",
    )
    p.add_argument(
        "--mesh-dir",
        type=Path,
        default=None,
        help="Optional robot STL mesh directory (or set FLASHMIMIC_G1_MESH_DIR / FLASHMIMIC_T800_MESH_DIR)",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for resolved run configuration and training artifacts",
    )
    p.add_argument("--seed", type=int, default=None, help="Override random seed")
    p.add_argument("--max-iterations", type=int, default=None, help="Override max training iterations")
    p.add_argument("--num-envs", type=int, default=None, help="Override parallel MJWarp environment count")
    p.add_argument("--batch-size", type=int, default=None, help="Override learner minibatch size")
    p.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate config, RobotSpec, and core-index SHA256, write resolved config.json, and exit",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mesh_dir is not None:
        resolved_mesh = str(args.mesh_dir.expanduser().resolve())
        os.environ["FLASHMIMIC_G1_MESH_DIR"] = resolved_mesh

    try:
        cfg_dict = load_config(
            args.config,
            motion_manifest=args.motion_manifest,
            mmap_sidecar=args.mmap_sidecar,
            core_index=args.core_index,
            seed=args.seed,
            max_iterations=args.max_iterations,
            num_envs=args.num_envs,
            output_dir=args.output_dir,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: Invalid configuration: {exc}", file=sys.stderr)
        return 2

    if "flashmimic_v2" not in cfg_dict:
        print(
            "ERROR: This branch runs FlashMimic v2 (UniLab TorchEnv Direct) configs only. "
            "For legacy v1 MBA configs, switch to branch 'legacy/v1-unilab-mba'.",
            file=sys.stderr,
        )
        return 2

    if args.batch_size is not None:
        cfg_dict["algo"]["batch_size"] = int(args.batch_size)

    try:
        validate_flashmimic_v2_config(cfg_dict, require_core_index=True)
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: Invalid FlashMimic v2 configuration: {exc}", file=sys.stderr)
        return 2

    if args.validate_only:
        out_dir = Path(cfg_dict["training"]["log_dir"]).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(
            out_dir / "config.json",
            {"schema": "flashmimic.run-config.v2", "config": cfg_dict},
        )
        return 0

    print(
        "ERROR: The unified public CLI training loop (schedule/runner) is staged for the next "
        "release increment. Launch training directly through "
        "flashmimic_v2.unilab_direct.make_direct_env / flashmimic_v2.sim.TrainingEngine "
        "paired with flashmimic_v2.algo.FlashSAC (or pass --validate-only to verify configs).",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
