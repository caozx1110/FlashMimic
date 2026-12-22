"""Unified evaluation CLI: ``flashmimic-eval``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from flashmimic.evaluation.evaluator import evaluate_policy


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="flashmimic-eval",
        description=(
            "Evaluate a FlashMimic policy checkpoint on BONES-SEED, LAFAN1, or custom motion clips "
            "(CPU MuJoCo or GPU MJWarp Direct, emitting summary.json and eval_summary.json)."
        ),
    )
    p.add_argument(
        "--checkpoint", type=Path, required=True, help="Actor pack or full learner checkpoint (.pt)"
    )
    p.add_argument(
        "--manifest", type=Path, required=True, help="Path to evaluation motion manifest.json"
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for summary.json, eval_summary.json, per_clip.csv & clips.npz",
    )
    p.add_argument("--config", type=Path, default=None, help="Optional config YAML/JSON override")
    p.add_argument(
        "--protocol",
        choices=("supermimic", "strict"),
        default="supermimic",
        help="Deterministic evaluation protocol: 'supermimic' or 4-term 'strict' (default: supermimic)",
    )
    p.add_argument(
        "--clip-indices", type=int, nargs="+", default=None, help="Explicit clip indices to evaluate"
    )
    p.add_argument(
        "--max-clips",
        type=int,
        default=None,
        help="Evaluate first N clips when --clip-indices is omitted",
    )
    p.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional positive max control steps per clip (smoke/debug; marks unfinished clips unresolved)",
    )
    p.add_argument("--seed", type=int, default=7, help="Evaluation RNG seed (default: 7)")
    p.add_argument(
        "--ema-half-life",
        type=float,
        default=None,
        help="EMA half-life when loading full learner checkpoint",
    )
    p.add_argument(
        "--mesh-dir",
        type=Path,
        default=None,
        help="Optional robot mesh directory (Unitree G1 meshes/*.STL or EngineAI T800 meshes/*.obj)",
    )
    p.add_argument(
        "--xml-path",
        type=Path,
        default=None,
        help="Optional explicit MJCF scene XML path overriding automatic scene materialization",
    )
    p.add_argument(
        "--motion-store-dir",
        type=Path,
        default=None,
        help="Optional contiguous mmap sidecar directory (alternative to per-clip .npz files)",
    )
    p.add_argument(
        "--mmap-sidecar",
        type=Path,
        default=None,
        help="Alias for --motion-store-dir",
    )
    p.add_argument(
        "--materialize-selected",
        action="store_true",
        help="Hardlink only selected clips before upload",
    )
    p.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Torch device ('auto', 'cpu', or 'cuda:0'; default: 'auto' -> cuda:0 if available else cpu)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.motion_store_dir is not None and args.mmap_sidecar is not None:
        if args.motion_store_dir.expanduser().resolve() != args.mmap_sidecar.expanduser().resolve():
            print(
                "ERROR: Conflicting --motion-store-dir and --mmap-sidecar paths.",
                file=sys.stderr,
            )
            return 2
    store_dir = args.motion_store_dir or args.mmap_sidecar
    try:
        summary = evaluate_policy(
            checkpoint_path=args.checkpoint,
            manifest_path=args.manifest,
            output_dir=args.output_dir,
            config_path=args.config,
            protocol=args.protocol,
            clip_indices=args.clip_indices,
            max_clips=args.max_clips,
            max_steps=args.max_steps,
            seed=args.seed,
            ema_half_life=args.ema_half_life,
            mesh_dir=args.mesh_dir,
            xml_path=args.xml_path,
            motion_store_dir=store_dir,
            materialize_selected=args.materialize_selected,
            device=args.device,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: Evaluation configuration invalid: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(f"ERROR: Evaluation failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
