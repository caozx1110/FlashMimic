"""Tests for YAML configs, hardware presets, runtime defaults, and target normalization."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest

from flashmimic.algorithms.c51_per import parse_c51_per_config
from flashmimic.algorithms.replay import build_replay_batch_transform
from flashmimic.algorithms.vector_c51 import parse_vector_c51_config
from flashmimic.config import default_configs_dir, load_config, normalize_config_targets
from flashmimic.engine.runner import validate_training_config
from flashmimic.runtime import RUNTIME_FLAG_SPECS, apply_runtime_config, current_runtime_summary


def test_unified_single_package_no_legacy_shim() -> None:
    """Confirm the repository exposes a single `flashmimic` package with zero legacy aliases."""
    assert importlib.util.find_spec("flashmimic") is not None
    assert importlib.util.find_spec("flashmimic.engine") is not None
    assert importlib.util.find_spec("flashmimic_" + "v2") is None


@pytest.mark.parametrize(
    ("name", "expected_iters", "expected_robot", "expected_variant", "expected_storage", "expected_envs", "expected_utd"),
    [
        ("g1_default.yaml", 267840, "g1_29dof", "g1_default", "cuda", 6144, 2),
        ("g1_robust.yaml", 267840, "g1_29dof", "g1_robust", "cuda", 6144, 2),
        ("g1_terrain.yaml", 267840, "g1_29dof", "g1_terrain_default_off", "cuda", 6144, 2),
        ("g1_rtx4090_24gb.yaml", 267840, "g1_29dof", "g1_rtx4090_24gb", "cpu_pinned", 3072, 1),
        ("g1_rtx4090_48gb.yaml", 267840, "g1_29dof", "g1_rtx4090_48gb", "cpu_pinned", 6144, 2),
        ("g1_l40s_45gb.yaml", 267840, "g1_29dof", "g1_l40s_45gb", "cpu_pinned", 6144, 2),
        ("t800_default.yaml", 267840, "engineai_t800_25dof", "t800_default", "cuda", 6144, 2),
    ],
)
def test_all_preset_configs_resolve_and_validate_cleanly(
    name: str,
    expected_iters: int,
    expected_robot: str,
    expected_variant: str,
    expected_storage: str,
    expected_envs: int,
    expected_utd: int,
) -> None:
    from flashmimic.robots import from_cfg

    cfg = load_config(name)
    assert cfg["algo"]["max_iterations"] == expected_iters
    assert cfg["algo"]["num_envs"] == expected_envs
    assert cfg["algo"]["batch_size"] == 8192
    assert cfg["flashmimic"]["variant"] == expected_variant
    assert cfg["flashmimic"]["motion_table_storage"] == expected_storage
    assert cfg["flashmimic"]["updates_per_env_step"] == expected_utd
    # Exact 1:1 UTD parity: 3072 env frames per learner update across all single-GPU presets.
    assert expected_envs // expected_utd == 3072
    assert from_cfg(cfg).name == expected_robot
    assert cfg["algo"]["algo_params"]["vector_c51"]["enabled"] is True
    assert cfg["algo"]["algo_params"]["c51_per"]["enabled"] is True
    assert cfg["algo"]["algo_params"]["actor_config"]["kwargs"]["hyperspherical_norm"] is True
    ap = cfg["algo"]["algo_params"]
    assert set(ap["gamma_ramp"]) == {"start_iteration", "end_iteration", "final_gamma"}
    assert parse_vector_c51_config(ap["vector_c51"]) is not None
    assert parse_c51_per_config(ap["c51_per"]).enabled is True
    assert build_replay_batch_transform(ap["replay_batch_transform"]) is not None

    # Every preset must validate cleanly as runnable with uniform fallback (no hardcoded paths).
    resolved = validate_training_config(cfg, allow_uniform_fallback=True, require_runnable=True)
    assert resolved.is_runnable is True
    assert resolved.motion_table_storage == expected_storage
    assert resolved.updates_per_env_step == expected_utd


def test_hardware_presets_uva_storage_and_terrain_conflict() -> None:
    for preset, expected_rb in (
        ("g1_rtx4090_24gb.yaml", 256),
        ("g1_rtx4090_48gb.yaml", 384),
        ("g1_l40s_45gb.yaml", 384),
    ):
        cfg = load_config(preset)
        assert cfg["algo"]["replay_buffer_n"] == expected_rb
        assert cfg["flashmimic"]["motion_table_storage"] == "cpu_pinned"
        assert cfg["flashmimic"]["source_core_index"] is None
        assert cfg["flashmimic"]["exclude_clip_ids"] == [11803, 36340, 101545, 125100, 125101]

    # CPU-pinned UVA storage is incompatible with terrain_enabled=True and must fail closed.
    bad_cfg = load_config("g1_rtx4090_24gb.yaml")
    bad_cfg["flashmimic"]["terrain_enabled"] = True
    bad_cfg["flashmimic"]["terrain_prob_knots"] = [[0.0, 0.15], [1.0, 0.15]]
    bad_cfg["flashmimic"]["sampler"] = "FlatTerrainMixedSampling"
    with pytest.raises(ValueError, match="cpu_pinned"):
        validate_training_config(bad_cfg, allow_uniform_fallback=True, require_runnable=False)

    # Invalid motion_table_storage value must fail closed.
    bad_storage = load_config("g1_default.yaml")
    bad_storage["flashmimic"]["motion_table_storage"] = "disk_mmap"
    with pytest.raises(ValueError, match="motion_table_storage"):
        validate_training_config(bad_storage, allow_uniform_fallback=True, require_runnable=False)


def test_terrain_config_defaults_off() -> None:
    cfg = load_config(default_configs_dir() / "g1_terrain.yaml")
    fm = cfg["flashmimic"]
    assert fm["terrain_enabled"] is False
    assert fm["terrain_box_slots"] == 0
    assert fm["terrain_prob_knots"] is None


def test_runtime_defaults_on_and_mps_sanitization(monkeypatch: pytest.MonkeyPatch) -> None:
    for _key, (env_name, _default) in RUNTIME_FLAG_SPECS.items():
        monkeypatch.delenv(env_name, raising=False)
    monkeypatch.setenv("CUDA_MPS_PIPE_DIRECTORY", "/tmp/fake-mps-pipe")
    monkeypatch.setenv("CUDA_MPS_LOG_DIRECTORY", "/tmp/fake-mps-log")

    applied = apply_runtime_config(None, mode="train", warn_mps=False)
    assert applied["FLASHMIMIC_FAST_LEARNER"] == "1"
    assert applied["FLASHMIMIC_FAST_PARAM_OPS"] == "1"
    assert "CUDA_MPS_PIPE_DIRECTORY" not in os.environ
    assert "CUDA_MPS_LOG_DIRECTORY" not in os.environ

    summary = current_runtime_summary()
    assert all(summary.values())

    # Opt-out via YAML runtime block disables fast_learner and sub-flags cleanly.
    apply_runtime_config({"fast_learner": False}, mode="train", warn_mps=False)
    off_summary = current_runtime_summary()
    assert off_summary["fast_learner"] is False
    assert off_summary["fused_vector_c51"] is False
    assert off_summary["freeze_critic_in_actor"] is False

    # Eval mode defaults graph toggles to OFF when unset.
    monkeypatch.delenv("FLASHMIMIC_OBS_GRAPH", raising=False)
    monkeypatch.delenv("FLASHMIMIC_STEP_GRAPH", raising=False)
    eval_applied = apply_runtime_config(None, mode="eval", warn_mps=False)
    assert eval_applied["FLASHMIMIC_OBS_GRAPH"] == "0"
    assert eval_applied["FLASHMIMIC_STEP_GRAPH"] == "0"


def test_normalize_config_targets_handles_nested_lists_and_preserves_unilab() -> None:
    legacy_tree = {
        "training": {"task_name": "SonicTorchFlashSACG1Tracking"},
        "env": {
            "scene": {"model_file": "sonic://scene_sonic.xml"},
            "actions": {
                "joint_pos": {"_target_": "legacy_pkg.tasks.tensor_actions.SonicTensorJointPositionActionCfg"}
            },
            "events": {
                "push": {"func": "legacy_pkg.tasks.official_events.OfficialVelocityPush"},
            },
        },
        "algo": {
            "algo_params": {
                "actor_config": {"builder": "legacy_pkg.supermimic_actor:build_resrms_actor"},
                "replay_batch_transform": {
                    "builder": "legacy_pkg.mirror:ReplayMirrorTransform",
                    "kwargs": {
                        "actor_terms": [
                            ["legacy_pkg.tasks.tensor_observations.sonic_base_ang_vel", 10],
                        ]
                    },
                },
            }
        },
        "reward": {
            "root_pos": {
                "func": "unilab.tasks.motion_tracking.common.manager_terms.motion_global_anchor_position_error_exp"
            }
        },
    }
    norm = normalize_config_targets(legacy_tree)
    assert norm["training"]["task_name"] == "FlashMimicDirectG1Tracking"
    assert norm["env"]["scene"]["model_file"] == "flashmimic://scene_flashmimic.xml"
    assert (
        norm["env"]["actions"]["joint_pos"]["_target_"]
        == "flashmimic.tasks.tensor_actions.FlashMimicJointPositionActionCfg"
    )
    assert (
        norm["env"]["events"]["push"]["func"]
        == "flashmimic.tasks.domain_randomization.OfficialVelocityPush"
    )
    assert (
        norm["algo"]["algo_params"]["actor_config"]["builder"]
        == "flashmimic.algorithms.actors:build_resrms_actor"
    )
    assert (
        norm["algo"]["algo_params"]["replay_batch_transform"]["kwargs"]["actor_terms"][0][0]
        == "flashmimic.tasks.tensor_observations.sonic_base_ang_vel"
    )
    assert norm["reward"]["root_pos"]["func"].startswith("unilab.")


def test_load_config_cli_overrides(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    cfg = load_config(
        "configs/g1_default.yaml",
        motion_manifest=manifest,
        seed=123,
        max_iterations=60,
        num_envs=512,
        output_dir=tmp_path / "run",
    )
    assert cfg["algo"]["seed"] == 123
    assert cfg["env"]["seed"] == 123
    assert cfg["algo"]["max_iterations"] == 60
    assert cfg["algo"]["save_interval"] == 60
    assert cfg["algo"]["num_envs"] == 512
    assert cfg["env"]["commands"]["motion"]["params"]["motion_file"] == str(manifest.resolve())
