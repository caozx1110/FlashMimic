"""Single-command training CLI: ``flashmimic-train`` (UniLab TorchEnv Direct & native MJWarp)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import yaml

from flashmimic import __version__ as _FLASHMIMIC_VERSION
from flashmimic.config import DEFAULT_RECIPE_NAME, enable_terrain_config, load_config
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
            "Optional path to training-set prototype index JSON ({'eligible': [...], 'core': [...]}) "
            "(or set FLASHMIMIC_CORE_INDEX; when omitted, falls back cleanly to Sampling)"
        ),
    )
    p.add_argument(
        "--source-core-sha256",
        type=str,
        default=None,
        help="Optional expected SHA-256 hex digest for --core-index (verified only when explicitly set)",
    )
    p.add_argument(
        "--allow-uniform-fallback",
        action="store_true",
        help="Deprecated no-op: omitting --core-index now automatically falls back to Sampling.",
    )
    p.add_argument(
        "--terrain-pack",
        type=Path,
        default=None,
        help=(
            "Optional analytical 12-box terrain pack (.npz compatible with AnalyticalTerrainTable.load) "
            "for flat+terrain co-training (or set FLASHMIMIC_TERRAIN_PACK; GRAIL box assets are hosted externally)"
        ),
    )
    p.add_argument(
        "--clip-blacklist",
        type=Path,
        default=None,
        help="Optional path to clip blacklist JSON/JSONL (verified against flashmimic.clip_blacklist_sha256 when set)",
    )
    p.add_argument(
        "--clip-blacklist-sha256",
        type=str,
        default=None,
        help="Optional expected SHA-256 hex digest for a custom --clip-blacklist file",
    )
    p.add_argument(
        "--expected-active-clips",
        type=int,
        default=None,
        help="Optional override for flashmimic.expected_active_clips (pass 0 to disable count assertion on custom corpora)",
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
        "--log-interval",
        type=int,
        default=100,
        help="Environment-step interval between live stdout progress lines and atomic progress.json writes (default: 100)",
    )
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
        parent = Path(motion_manifest).expanduser().resolve().parent
        if (parent / "metadata.json").is_file():
            return parent
    return None


def _detect_git_commit() -> str | None:
    try:
        repo_dir = Path(__file__).resolve().parents[3]
        if not (repo_dir / ".git").exists():
            return None
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        return out or None
    except Exception:
        return None


def _cuda_vram_gib() -> tuple[float | None, float | None]:
    try:
        import torch

        if not torch.cuda.is_available():
            return None, None
        alloc = float(torch.cuda.memory_allocated()) / float(1024**3)
        peak = float(torch.cuda.max_memory_allocated()) / float(1024**3)
        return round(alloc, 3), round(peak, 3)
    except Exception:
        return None, None


def _make_cli_progress_callbacks(
    output_dir: Path,
    *,
    backend: str,
    config_arg: str,
    resolved: Any,
    git_commit: str | None,
):
    progress_path = output_dir / "progress.json"
    variant = (resolved.raw_config.get("flashmimic") or {}).get("variant", "custom")
    schedule_steps = resolved.schedule_config.total_updates
    clock_mode = resolved.schedule_config.progress_clock
    horizon_s = resolved.schedule_config.horizon_seconds

    def _on_start(info: dict[str, Any]) -> None:
        vram_gib, vram_peak_gib = _cuda_vram_gib()
        payload = {
            "event": "train_start",
            "version": _FLASHMIMIC_VERSION,
            "git_commit": git_commit,
            "backend": backend,
            "config": str(config_arg),
            "variant": variant,
            "seed": resolved.seed,
            "vram_gib": vram_gib,
            "vram_peak_gib": vram_peak_gib,
            **info,
        }
        atomic_json(progress_path, payload)
        vram_str = f"{vram_gib:.2f}GiB" if vram_gib is not None else "n/a"
        load_s = info.get("motion_load_s")
        load_str = f"{float(load_s):.2f}s" if load_s is not None else "n/a"
        integrity_mode = info.get("integrity_mode") or "header_only"
        print(
            f"[flashmimic-train] READY variant={variant} backend={backend} "
            f"version={_FLASHMIMIC_VERSION} commit={git_commit or 'none'} seed={resolved.seed} "
            f"active_clips={info.get('active_clips')} excluded_clips={info.get('excluded_clips')} "
            f"sampler={info.get('sampler')} clock={clock_mode} schedule_steps={schedule_steps} "
            f"horizon_s={horizon_s} motion_load={load_str} integrity_mode={integrity_mode} vram={vram_str}",
            flush=True,
        )
        if info.get("hardware_dr_audit") is not None:
            print(
                "[flashmimic-train] HARDWARE_DR_AUDIT="
                + json.dumps(
                    {
                        "decoder_contract": info.get("decoder_contract"),
                        **info["hardware_dr_audit"],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

    def _on_log(row: dict[str, Any]) -> None:
        vram_gib, vram_peak_gib = _cuda_vram_gib()
        payload = {
            "event": "train_progress",
            "version": _FLASHMIMIC_VERSION,
            "git_commit": git_commit,
            "backend": backend,
            "variant": variant,
            "seed": resolved.seed,
            "vram_gib": vram_gib,
            "vram_peak_gib": vram_peak_gib,
            **row,
        }
        atomic_json(progress_path, payload)
        ep_len = row.get("mean_episode_length")
        ep_str = f"{float(ep_len):.1f}" if ep_len is not None else "n/a"
        vram_str = f"{vram_gib:.2f}/{vram_peak_gib:.2f}GiB" if vram_gib is not None and vram_peak_gib is not None else "n/a"
        print(
            f"[flashmimic-train] t={float(row.get('pure_train_elapsed_s', 0.0)):.1f}s "
            f"prog={100.0 * float(row.get('progress', 0.0)):.2f}% "
            f"env_steps={int(row.get('env_steps', 0))} "
            f"updates={int(row.get('critic_updates', 0))} "
            f"fps={float(row.get('fps', 0.0)):.1f} "
            f"ups={float(row.get('ups', 0.0)):.2f} "
            f"ep_len={ep_str} "
            f"skips={int(row.get('actor_skip_streak', 0))}/{int(row.get('actor_skipped_total', 0))} "
            f"active_clips={row.get('active_clips')} "
            f"vram={vram_str}",
            flush=True,
        )

    return _on_start, _on_log


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.log_interval is None or int(args.log_interval) < 1:
        print(
            f"ERROR: Invalid configuration: --log-interval must be >= 1, got {args.log_interval!r}.",
            file=sys.stderr,
        )
        return 2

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
            clip_blacklist=args.clip_blacklist,
            clip_blacklist_sha256=args.clip_blacklist_sha256,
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
    if args.expected_active_clips is not None:
        if args.expected_active_clips < 0:
            print(
                "ERROR: Invalid configuration: --expected-active-clips must be >= 0 (0 disables count check).",
                file=sys.stderr,
            )
            return 2
        cfg_dict["flashmimic"]["expected_active_clips"] = (
            None if args.expected_active_clips == 0 else int(args.expected_active_clips)
        )

    raw_terrain_pack = args.terrain_pack or os.environ.get("FLASHMIMIC_TERRAIN_PACK")
    terrain_pack_path: Path | None = None
    terrain_pack_summary: dict[str, int] | None = None
    if raw_terrain_pack is not None and str(raw_terrain_pack).strip():
        terrain_pack_path = Path(raw_terrain_pack).expanduser().resolve()
        if not terrain_pack_path.is_file():
            print(
                f"ERROR: Invalid configuration: --terrain-pack file not found: {terrain_pack_path}",
                file=sys.stderr,
            )
            return 2
        try:
            from flashmimic.tasks.analytical_terrain import TerrainPack

            pack = TerrainPack.load(terrain_pack_path, device="cpu")
            terrain_pack_summary = {
                "num_scenes": int(pack.table_pos.shape[0]),
                "num_slots": int(pack.num_slots),
                "floor_z": float(pack.floor_z),
            }
        except (ValueError, KeyError, OSError) as exc:
            print(
                f"ERROR: Invalid --terrain-pack {terrain_pack_path}: {exc}",
                file=sys.stderr,
            )
            return 2
        if cfg_dict["flashmimic"].get("terrain_enabled") is not True:
            enable_terrain_config(cfg_dict, slots=int(terrain_pack_summary["num_slots"]))

    try:
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            resolved = validate_training_config(
                cfg_dict,
                core_index=args.core_index,
                seed=args.seed,
                progress_clock=args.progress_clock,
                require_core_index=False,
                allow_uniform_fallback=bool(args.allow_uniform_fallback),
                verify_paths=True,
                require_core_sha256=False,
                require_runnable=True,
                allow_env_overrides=True,
            )
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: Invalid FlashMimic training configuration: {exc}", file=sys.stderr)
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
        payload = {"ok": True, "validate_only": True, "manifest": manifest}
        if terrain_pack_path is not None and terrain_pack_summary is not None:
            payload["terrain_pack"] = {"path": str(terrain_pack_path), **terrain_pack_summary}
        print(json.dumps(payload, indent=2, sort_keys=True))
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

    git_commit = _detect_git_commit()
    on_start_cb, on_log_cb = _make_cli_progress_callbacks(
        effective_output_dir,
        backend=args.backend,
        config_arg=args.config,
        resolved=resolved,
        git_commit=git_commit,
    )
    print(
        f"[flashmimic-train] STARTING config={args.config} backend={args.backend} "
        f"version={_FLASHMIMIC_VERSION} commit={git_commit or 'none'} seed={resolved.seed} "
        f"schedule_steps={resolved.schedule_config.total_updates} "
        f"clock={resolved.schedule_config.progress_clock} output_dir={effective_output_dir}",
        flush=True,
    )
    assets = AssetSpec(
        backend=args.backend,
        xml_path=args.xml_path,
        motion_store_dir=motion_store_dir,
        motion_manifest_path=motion_manifest,
        terrain_pack=terrain_pack_path,
        use_cuda_graph=not bool(args.no_cuda_graph),
    )
    try:
        result = run_training(
            resolved,
            assets=assets,
            max_updates=args.max_updates,
            max_env_steps=args.max_env_steps,
            output_dir=effective_output_dir,
            log_interval_env_steps=int(args.log_interval),
            on_log=on_log_cb,
            on_start=on_start_cb,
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
