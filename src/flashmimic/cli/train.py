"""Single-command training CLI: ``flashmimic-train``."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from omegaconf import OmegaConf

from flashmimic.config import load_config, validate_flashmimic_v2_config
from flashmimic.registration import ensure_registered
from flashmimic.runtime import apply_runtime_config, current_runtime_summary
from flashmimic.utils import atomic_json, require_physics_step_contract


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="flashmimic-train",
        description="Train a FlashMimic Unitree G1 29-DoF whole-body motion tracking policy.",
    )
    p.add_argument(
        "--config",
        type=str,
        default="configs/flashmimic_w120.yaml",
        help="Flagship or ablation YAML config path (default: configs/flashmimic_w120.yaml)",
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
        help="Path to PrototypeCriticalSampling core-v1/index.json for FlashMimic v2 configs (or set FLASHMIMIC_CORE_INDEX)",
    )
    p.add_argument(
        "--mesh-dir",
        type=Path,
        default=None,
        help="Optional Unitree G1 STL mesh directory (or set FLASHMIMIC_G1_MESH_DIR)",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for checkpoints, TensorBoard logs, and resolved config",
    )
    p.add_argument("--seed", type=int, default=None, help="Override random seed")
    p.add_argument("--max-iterations", type=int, default=None, help="Override max training iterations")
    p.add_argument("--num-envs", type=int, default=None, help="Override parallel MJWarp environment count")
    p.add_argument("--batch-size", type=int, default=None, help="Override learner minibatch size")
    p.add_argument("--learning-starts", type=int, default=None, help="Override replay warmup steps before updates")
    p.add_argument(
        "--motion-storage",
        choices=("cuda", "cpu_pinned"),
        default=None,
        help="Motion table residency ('cuda' default or 'cpu_pinned' for large corpora on 24GB GPUs)",
    )
    p.add_argument(
        "--no-fast-learner",
        action="store_true",
        help="Disable FastLearner lossless Triton/graph learner optimizations",
    )
    p.add_argument(
        "--no-step-graph",
        action="store_true",
        help="Disable MJWarp StepGraph CUDA graph capture (debug/ablation)",
    )
    p.add_argument(
        "--no-obs-graph",
        action="store_true",
        help="Disable ObsGraph CUDA graph capture (debug/ablation)",
    )
    p.add_argument(
        "--no-single-process-1g",
        action="store_true",
        help="Disable single-process 1-GPU dual-stream runner (use multi-process runner)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mesh_dir is not None:
        os.environ["FLASHMIMIC_G1_MESH_DIR"] = str(args.mesh_dir.expanduser().resolve())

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
    if "flashmimic_v2" in cfg_dict:
        try:
            validate_flashmimic_v2_config(cfg_dict, require_core_index=True)
        except (ValueError, FileNotFoundError) as exc:
            print(f"ERROR: Invalid FlashMimic v2 configuration: {exc}", file=sys.stderr)
            return 2
        print(
            "ERROR: Config contains 'flashmimic_v2' (MJWarp/MuJoCo 4.2.0 flat engine). "
            "flashmimic-train targets the official PyPI unilab==1.7.0 / mujoco==4.1.0 runner and "
            "refuses to silently drop flashmimic_v2 settings. Launch this recipe through "
            "flashmimic_v2.sim.TrainingEngine + flashmimic_v2.algo.FlashSAC.",
            file=sys.stderr,
        )
        return 2
    if args.motion_storage is not None:
        cfg_dict["env"]["commands"]["motion"]["params"]["motion_table_storage"] = args.motion_storage
    if args.batch_size is not None:
        cfg_dict["algo"]["batch_size"] = int(args.batch_size)
    if args.learning_starts is not None:
        cfg_dict["algo"]["learning_starts"] = int(args.learning_starts)

    motion_file = cfg_dict["env"]["commands"]["motion"]["params"].get("motion_file")
    if not motion_file:
        print(
            "ERROR: No motion manifest specified. Pass --motion-manifest /path/to/manifest.json "
            "or export FLASHMIMIC_MOTION_MANIFEST.",
            file=sys.stderr,
        )
        return 2

    cli_runtime_overrides: dict[str, bool] = {}
    if args.no_fast_learner:
        cli_runtime_overrides["fast_learner"] = False
    if args.no_step_graph:
        cli_runtime_overrides["step_graph"] = False
    if args.no_obs_graph:
        cli_runtime_overrides["obs_graph"] = False
    if args.no_single_process_1g:
        cli_runtime_overrides["single_process_1g"] = False
        cfg_dict["training"]["single_process_1g"]["enabled"] = False

    runtime_cfg = cfg_dict.pop("runtime", None)
    apply_runtime_config(runtime_cfg, overrides=cli_runtime_overrides, mode="train")

    out_dir = Path(cfg_dict["training"]["log_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(
        out_dir / "config.json",
        {"schema": "flashmimic.run-config.v1", "runtime": current_runtime_summary(), "config": cfg_dict},
    )

    ensure_registered()
    require_physics_step_contract()

    from flashmimic.algorithms.train import main as run_training

    omega_cfg = OmegaConf.create(cfg_dict)
    run_training(omega_cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
