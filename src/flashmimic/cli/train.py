"""Single-command training CLI: ``flashmimic-train`` (UniLab TorchEnv Direct & native MJWarp)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import yaml

from flashmimic.config import DEFAULT_RECIPE_NAME, load_config
from flashmimic.runtime import ensure_cuda_home_for_torch
from flashmimic.utils import atomic_json
from flashmimic.engine.runner import AssetSpec, run_training, validate_training_config


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="flashmimic-train",
        description=(
            "Validate and run FlashMimic whole-body humanoid motion tracking "
            "via UniLab TorchEnv Direct or native MJWarp."
        ),
    )
    p.add_argument(
        "--config",
        type=str,
        default=f"configs/{DEFAULT_RECIPE_NAME}",
        help=f"FlashMimic recipe YAML or resolved JSON config path (default: configs/{DEFAULT_RECIPE_NAME})",
    )
    p.add_argument(
        "--base-config",
        type=Path,
        default=None,
        help="Optional explicit base YAML config for overlay resolution (defaults to configs/base.yaml)",
    )
    p.add_argument(
        "--backend",
        choices=("direct", "native"),
        default="direct",
        help="Simulation backend wrapper: 'direct' (UniLab TorchEnv Direct, default) or 'native' (TrainingEngine)",
    )
    p.add_argument(
        "--motion-manifest",
        type=Path,
        default=None,
        help="Path to motion dataset manifest.json (or set FLASHMIMIC_MOTION_MANIFEST)",
    )
    p.add_argument(
        "--motion-store-dir",
        type=Path,
        default=None,
        help="Path to packed motion store directory (or set FLASHMIMIC_MOTION_STORE_DIR; defaults to manifest parent)",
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
        help=(
            "Path to training-set prototype index JSON ({'eligible': [...], 'core': [...]}) "
            "verified against source_core_sha256 (or set FLASHMIMIC_CORE_INDEX)"
        ),
    )
    p.add_argument(
        "--source-core-sha256",
        type=str,
        default=None,
        help=(
            "Optional expected SHA-256 hex digest for a custom --core-index file "
            "(or set FLASHMIMIC_SOURCE_CORE_SHA256; overrides the preset's built-in "
            "source_core_sha256 while preserving strict verification)"
        ),
    )
    p.add_argument(
        "--expected-eligible-sha256",
        type=str,
        default=None,
        help=(
            "Optional extra integrity SHA-256 hex digest of JSON-serialized core_index['eligible'] "
            "(does not substitute for corpus order binding via manifest source_clip_id, core_index "
            "'clip_ids', or core_index 'manifest_sha256')"
        ),
    )
    p.add_argument(
        "--allow-uniform-fallback",
        action="store_true",
        help=(
            "Explicitly opt into downgrading from prototype warmup to failure-bin + "
            "inverse-sqrt coverage Sampling when source_core_index is null/unset"
        ),
    )
    p.add_argument(
        "--mesh-dir",
        type=Path,
        default=None,
        help=(
            "Optional robot mesh directory (Unitree G1 meshes/*.STL or EngineAI T800 meshes/*.obj; "
            "sets FLASHMIMIC_G1_MESH_DIR or FLASHMIMIC_T800_MESH_DIR)"
        ),
    )
    p.add_argument(
        "--xml-path",
        type=Path,
        default=None,
        help="Optional explicit MJCF scene XML path overriding automatic scene materialization",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for resolved run configuration, manifest, clocks, and checkpoints",
    )
    p.add_argument(
        "--progress-clock",
        choices=("wall_clock", "updates"),
        default=None,
        help="Override declared curriculum progress clock ('wall_clock' or 'updates')",
    )
    p.add_argument("--seed", type=int, default=None, help="Override random seed across algo, env, and mirror")
    p.add_argument("--max-iterations", type=int, default=None, help="Override algo.max_iterations")
    p.add_argument("--max-updates", type=int, default=None, help="Cap training window critic updates")
    p.add_argument("--max-env-steps", type=int, default=None, help="Cap training window environment steps")
    p.add_argument("--num-envs", type=int, default=None, help="Override parallel MJWarp environment count")
    p.add_argument("--batch-size", type=int, default=None, help="Override learner minibatch size")
    p.add_argument(
        "--no-cuda-graph",
        action="store_true",
        help="Disable CUDA Graph capture in the simulation backend (debugging / eager mode)",
    )
    p.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate runnable config, RobotSpec, curriculum schedule, and core-index SHA256, then exit",
    )
    return p


def _resolve_motion_store_dir(
    args: argparse.Namespace,
    resolved_raw_config: dict,
    motion_manifest: Path | str | None,
) -> Path | None:
    """Resolve motion store directory with explicit precedence and conflict detection."""
    if args.motion_store_dir is not None and args.mmap_sidecar is not None:
        store_p = args.motion_store_dir.expanduser().resolve()
        mmap_p = args.mmap_sidecar.expanduser().resolve()
        if store_p != mmap_p:
            raise ValueError(
                f"Conflicting --motion-store-dir ({store_p}) and --mmap-sidecar ({mmap_p}); "
                "specify a single motion store directory."
            )
        return store_p

    cfg_sidecar = (
        resolved_raw_config.get("env", {})
        .get("commands", {})
        .get("motion", {})
        .get("params", {})
        .get("global_mmap_sidecar")
    )
    candidate = (
        args.motion_store_dir
        or args.mmap_sidecar
        or os.environ.get("FLASHMIMIC_MOTION_STORE_DIR")
        or os.environ.get("FLASHMIMIC_GLOBAL_MMAP_SIDECAR")
        or cfg_sidecar
    )
    if candidate is not None:
        return Path(candidate).expanduser().resolve()
    if motion_manifest is not None:
        return Path(motion_manifest).expanduser().resolve().parent
    return None


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.motion_store_dir is not None and args.mmap_sidecar is not None:
        if args.motion_store_dir.expanduser().resolve() != args.mmap_sidecar.expanduser().resolve():
            print(
                "ERROR: Invalid configuration: Conflicting --motion-store-dir and --mmap-sidecar paths.",
                file=sys.stderr,
            )
            return 2

    if args.max_iterations is not None and args.progress_clock == "wall_clock":
        print(
            "ERROR: Invalid configuration: --max-iterations cannot be combined with --progress-clock wall_clock.",
            file=sys.stderr,
        )
        return 2

    effective_sidecar = args.motion_store_dir or args.mmap_sidecar
    try:
        cfg_dict = load_config(
            args.config,
            base_config_path=args.base_config,
            motion_manifest=args.motion_manifest,
            mmap_sidecar=effective_sidecar,
            core_index=args.core_index,
            source_core_sha256=args.source_core_sha256,
            seed=args.seed,
            max_iterations=args.max_iterations,
            num_envs=args.num_envs,
            output_dir=args.output_dir,
        )
    except (ValueError, FileNotFoundError, yaml.YAMLError, json.JSONDecodeError) as exc:
        print(f"ERROR: Invalid configuration: {exc}", file=sys.stderr)
        return 2

    if "flashmimic" not in cfg_dict:
        print(
            "ERROR: Missing required 'flashmimic' engine section in resolved configuration.",
            file=sys.stderr,
        )
        return 2

    if args.batch_size is not None:
        cfg_dict["algo"]["batch_size"] = int(args.batch_size)

    try:
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            resolved = validate_training_config(
                cfg_dict,
                core_index=args.core_index,
                seed=args.seed,
                progress_clock=args.progress_clock,
                require_core_index=True,
                allow_uniform_fallback=bool(args.allow_uniform_fallback),
                verify_paths=True,
                require_runnable=True,
                allow_env_overrides=True,
            )
    except (ValueError, FileNotFoundError) as exc:
        print(
            f"ERROR: Invalid FlashMimic training configuration: {exc}\n"
            "HINT: Pass --core-index /path/to/core_index.json (or set FLASHMIMIC_CORE_INDEX) "
            "with a prototype index JSON matching source_core_sha256, or pass "
            "--allow-uniform-fallback to run with failure-bin + coverage Sampling.",
            file=sys.stderr,
        )
        return 2

    for w in caught_warnings:
        print(f"WARNING: {w.message}", file=sys.stderr)

    manifest = resolved.to_manifest()
    effective_output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else (Path(resolved.output_dir).expanduser().resolve() if resolved.output_dir else None)
    )
    if effective_output_dir is None:
        print(
            "ERROR: Invalid configuration: Missing output/log destination; "
            "set training.log_dir in the config or pass --output-dir explicitly.",
            file=sys.stderr,
        )
        return 2

    if args.validate_only:
        if args.output_dir is not None:
            effective_output_dir.mkdir(parents=True, exist_ok=True)
            atomic_json(
                effective_output_dir / "config.json",
                {"schema": "flashmimic.run-config", "config": resolved.raw_config},
            )
            atomic_json(effective_output_dir / "resolved_manifest.json", manifest)
        print(json.dumps({"ok": True, "validate_only": True, "manifest": manifest}, indent=2, sort_keys=True))
        return 0

    if args.mesh_dir is not None:
        resolved_mesh = str(args.mesh_dir.expanduser().resolve())
        mesh_env = (
            "FLASHMIMIC_T800_MESH_DIR"
            if resolved.robot_spec.name == "engineai_t800_25dof"
            else "FLASHMIMIC_G1_MESH_DIR"
        )
        os.environ[mesh_env] = resolved_mesh

    ensure_cuda_home_for_torch(warn=False)

    motion_manifest = (
        args.motion_manifest
        or os.environ.get("FLASHMIMIC_MOTION_MANIFEST")
        or resolved.raw_config.get("env", {}).get("commands", {}).get("motion", {}).get("params", {}).get("motion_file")
    )
    try:
        motion_store_dir = _resolve_motion_store_dir(args, resolved.raw_config, motion_manifest)
    except ValueError as exc:
        print(f"ERROR: Invalid configuration: {exc}", file=sys.stderr)
        return 2

    assets = AssetSpec(
        backend=args.backend,
        xml_path=args.xml_path,
        motion_store_dir=motion_store_dir,
        motion_manifest_path=motion_manifest,
        expected_eligible_sha256=args.expected_eligible_sha256,
        use_cuda_graph=not bool(args.no_cuda_graph),
    )
    try:
        result = run_training(
            resolved,
            assets=assets,
            max_updates=args.max_updates,
            max_env_steps=args.max_env_steps,
            output_dir=effective_output_dir,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: Training launch rejected: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(f"ERROR: Training failed: {exc}", file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "ok": True,
                "clock": result.clock.to_dict(),
                "saved_artifacts": result.saved_artifacts,
                "warnings": list(result.warnings),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
