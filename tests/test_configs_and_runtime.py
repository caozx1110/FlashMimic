"""Tests for YAML configs, hardware presets, runtime defaults, strict preflight, and data provenance."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from flashmimic.algorithms.c51_per import parse_c51_per_config
from flashmimic.algorithms.replay import build_replay_batch_transform
from flashmimic.algorithms.vector_c51 import parse_vector_c51_config
from flashmimic.cli import train as train_cli
from flashmimic.config import (
    default_configs_dir,
    load_config,
    validate_canonical_identifiers,
)
from flashmimic.data.motion_store import package_provenance
from flashmimic.engine.runner import TrainingRunner, validate_training_config
from flashmimic.runtime import RUNTIME_FLAG_SPECS, apply_runtime_config, env_flag

REPO_ROOT = Path(__file__).resolve().parents[1]
CHECK_CONTRACT = REPO_ROOT / ".agents/skills/flashmimic/scripts/check_contract.py"


def test_unified_single_package_no_legacy_shim() -> None:
    """Confirm the repository exposes a single `flashmimic` package with zero legacy aliases."""
    assert importlib.util.find_spec("flashmimic") is not None
    assert importlib.util.find_spec("flashmimic.engine") is not None
    assert importlib.util.find_spec("flashmimic_" + "v2") is None


@pytest.mark.parametrize(
    (
        "name",
        "expected_iters",
        "expected_robot",
        "expected_variant",
        "expected_storage",
        "expected_envs",
        "expected_utd",
        "expected_clock",
        "expected_log_dir",
    ),
    [
        ("g1_default.yaml", 267840, "g1_29dof", "g1_default", "cuda", 6144, 2, "wall_clock", "runs/g1_default"),
        ("g1_robust.yaml", 267840, "g1_29dof", "g1_robust", "cuda", 6144, 2, "wall_clock", "runs/g1_robust"),
        (
            "g1_terrain.yaml",
            267840,
            "g1_29dof",
            "g1_terrain_default_off",
            "cuda",
            6144,
            2,
            "wall_clock",
            "runs/g1_terrain",
        ),
        (
            "g1_rtx4090_24gb.yaml",
            267840,
            "g1_29dof",
            "g1_rtx4090_24gb",
            "cpu_pinned",
            3072,
            1,
            "updates",
            "runs/g1_rtx4090_24gb",
        ),
        (
            "g1_rtx4090_48gb.yaml",
            267840,
            "g1_29dof",
            "g1_rtx4090_48gb",
            "cpu_pinned",
            6144,
            2,
            "updates",
            "runs/g1_rtx4090_48gb",
        ),
        (
            "g1_l40s_45gb.yaml",
            267840,
            "g1_29dof",
            "g1_l40s_45gb",
            "cpu_pinned",
            6144,
            2,
            "updates",
            "runs/g1_l40s_45gb",
        ),
        ("t800_default.yaml", 267840, "engineai_t800_25dof", "t800_default", "cuda", 6144, 2, "wall_clock", "runs/t800_default"),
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
    expected_clock: str,
    expected_log_dir: str,
) -> None:
    from flashmimic.robots import from_cfg

    cfg = load_config(name)
    assert cfg["algo"]["max_iterations"] == expected_iters
    assert cfg["algo"]["num_envs"] == expected_envs
    assert cfg["algo"]["batch_size"] == 8192
    assert cfg["flashmimic"]["variant"] == expected_variant
    assert cfg["flashmimic"]["motion_table_storage"] == expected_storage
    assert cfg["flashmimic"]["updates_per_env_step"] == expected_utd
    assert cfg["training"]["log_dir"] == expected_log_dir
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

    resolved = validate_training_config(cfg, allow_uniform_fallback=True, require_runnable=True)
    assert resolved.is_runnable is True
    assert resolved.motion_table_storage == expected_storage
    assert resolved.updates_per_env_step == expected_utd
    assert resolved.schedule_config.progress_clock == expected_clock
    assert resolved.output_dir == expected_log_dir
    assert resolved.to_manifest()["output_dir"] == expected_log_dir


def test_hardware_presets_fixed_updates_clock_and_max_iterations_precedence(tmp_path: Path) -> None:
    for preset, expected_rb in (
        ("g1_rtx4090_24gb.yaml", 256),
        ("g1_rtx4090_48gb.yaml", 384),
        ("g1_l40s_45gb.yaml", 384),
    ):
        cfg = load_config(preset)
        assert cfg["algo"]["replay_buffer_n"] == expected_rb
        assert cfg["flashmimic"]["motion_table_storage"] == "cpu_pinned"
        assert cfg["flashmimic"]["progress_clock"] == "updates"
        assert cfg["flashmimic"]["total_updates"] == 267840
        assert cfg["flashmimic"]["swa_clock"] == "updates"
        assert cfg["flashmimic"]["source_core_index"] is None
        assert cfg["flashmimic"]["exclude_clip_ids"] == [11803, 36340, 101545, 125100, 125101]
        assert "wall_clock_minutes" not in cfg["flashmimic"]
        resolved = validate_training_config(cfg, allow_uniform_fallback=True, require_runnable=True)
        assert resolved.schedule_config.progress_clock == "updates"
        assert resolved.schedule_config.total_updates == 267840
        assert resolved.schedule_config.swa_clock == "updates"
        assert resolved.schedule_config.swa_update_steps == (243734, 249762, 255788, 261814)

    # --max-iterations 1 must override the scheduled update budget on BOTH CLI and load_config.
    cfg_1 = load_config("configs/g1_rtx4090_24gb.yaml", max_iterations=1)
    res_1 = validate_training_config(cfg_1, allow_uniform_fallback=True, require_runnable=True)
    assert res_1.schedule_config.progress_clock == "updates"
    assert res_1.schedule_config.total_updates == 1
    assert cfg_1["algo"]["max_iterations"] == 1

    out_1 = tmp_path / "max_iter_1"
    rc = train_cli.main(
        [
            "--config",
            "configs/g1_rtx4090_24gb.yaml",
            "--allow-uniform-fallback",
            "--max-iterations",
            "1",
            "--output-dir",
            str(out_1),
            "--validate-only",
        ]
    )
    assert rc == 0
    manifest_1 = json.loads((out_1 / "resolved_manifest.json").read_text(encoding="utf-8"))
    assert manifest_1["schedule"]["progress_clock"] == "updates"
    assert manifest_1["schedule"]["total_updates"] == 1

    # Conflicting --max-iterations and --progress-clock wall_clock must fail closed.
    rc_conflict = train_cli.main(
        [
            "--config",
            "configs/g1_default.yaml",
            "--allow-uniform-fallback",
            "--max-iterations",
            "1",
            "--progress-clock",
            "wall_clock",
            "--validate-only",
        ]
    )
    assert rc_conflict == 2

    # CPU-pinned UVA storage is incompatible with terrain_enabled=True and must fail closed.
    bad_cfg = load_config("g1_rtx4090_24gb.yaml")
    bad_cfg["flashmimic"]["terrain_enabled"] = True
    bad_cfg["flashmimic"]["terrain_prob_knots"] = [[0.0, 0.15], [1.0, 0.15]]
    bad_cfg["flashmimic"]["sampler"] = "FlatTerrainMixedSampling"
    with pytest.raises(ValueError, match="cpu_pinned"):
        validate_training_config(bad_cfg, allow_uniform_fallback=True, require_runnable=False)

    bad_storage = load_config("g1_default.yaml")
    bad_storage["flashmimic"]["motion_table_storage"] = "disk_mmap"
    with pytest.raises(ValueError, match="motion_table_storage"):
        validate_training_config(bad_storage, allow_uniform_fallback=True, require_runnable=False)


def test_missing_output_dir_rejected_when_log_dir_is_null(tmp_path: Path) -> None:
    doc = yaml.safe_load((REPO_ROOT / "configs/g1_rtx4090_24gb.yaml").read_text(encoding="utf-8"))
    doc["training"]["log_dir"] = None
    no_log_yaml = tmp_path / "no_log_dir.yaml"
    no_log_yaml.write_text(yaml.safe_dump(doc), encoding="utf-8")

    # Without --output-dir, CLI must reject a null log_dir before training starts.
    rc = train_cli.main(["--config", str(no_log_yaml), "--allow-uniform-fallback", "--validate-only"])
    assert rc == 2

    # Supplying --output-dir explicitly satisfies the output destination contract.
    explicit_out = tmp_path / "explicit_run"
    rc_ok = train_cli.main(
        [
            "--config",
            str(no_log_yaml),
            "--allow-uniform-fallback",
            "--output-dir",
            str(explicit_out),
            "--validate-only",
        ]
    )
    assert rc_ok == 0
    assert (explicit_out / "resolved_manifest.json").is_file()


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
    assert env_flag("FLASHMIMIC_FAST_LEARNER", default=False) is True

    # Opt-out via YAML runtime block disables fast_learner and sub-flags cleanly.
    apply_runtime_config({"fast_learner": False}, mode="train", warn_mps=False)
    assert env_flag("FLASHMIMIC_FAST_LEARNER", default=True) is False
    assert env_flag("FLASHMIMIC_FUSED_VECTOR_C51", default=True) is False
    assert env_flag("FLASHMIMIC_FREEZE_CRITIC_IN_ACTOR", default=True) is False


def test_canonical_identifiers_reject_retired_names_and_uris(tmp_path: Path) -> None:
    base_good = load_config("configs/g1_default.yaml")
    validate_canonical_identifiers(base_good)

    bad_cases = [
        (
            "retired_task_name",
            lambda c: c["training"].__setitem__("task_name", "SonicTorchFlashSACG1Tracking"),
            "training.task_name",
        ),
        (
            "retired_scene_uri",
            lambda c: c["env"]["scene"].__setitem__("model_file", "sonic://scene_sonic.xml"),
            "env.scene.model_file",
        ),
        (
            "retired_actor_builder_v2",
            lambda c: c["algo"]["algo_params"]["actor_config"].__setitem__(
                "builder", ("flashmimic_" + "v2") + ".actors:build_resrms_actor"
            ),
            "actor_config.builder",
        ),
        (
            "retired_actor_builder_legacy",
            lambda c: c["algo"]["algo_params"]["actor_config"].__setitem__(
                "builder", "legacy_pkg.supermimic_actor:build_resrms_actor"
            ),
            "actor_config.builder",
        ),
        (
            "retired_mirror_builder",
            lambda c: c["algo"]["algo_params"]["replay_batch_transform"].__setitem__(
                "builder", "legacy_pkg.mirror:ReplayMirrorTransform"
            ),
            "replay_batch_transform.builder",
        ),
        (
            "non_canonical_dotted_target",
            lambda c: c["env"]["actions"]["joint_pos"].__setitem__(
                "_target_", "legacy_pkg.tasks.tensor_actions.SonicTensorJointPositionActionCfg"
            ),
            "Non-canonical dotted target",
        ),
    ]
    for label, mutate, expected_msg in bad_cases:
        cand = copy.deepcopy(base_good)
        mutate(cand)
        with pytest.raises(ValueError, match=expected_msg):
            validate_canonical_identifiers(cand)
        p = tmp_path / f"{label}.yaml"
        p.write_text(yaml.safe_dump(cand), encoding="utf-8")
        assert train_cli.main(["--config", str(p), "--allow-uniform-fallback", "--validate-only"]) == 2

    # Dotted legacy term strings in replay_batch_transform.kwargs.actor_terms must also fail.
    dotted_mirror = copy.deepcopy(base_good)
    dotted_mirror["algo"]["algo_params"]["replay_batch_transform"]["kwargs"]["actor_terms"][0][0] = (
        "flashmimic.tasks.tensor_observations.sonic_base_ang_vel"
    )
    with pytest.raises(ValueError, match="canonical short term ID"):
        validate_training_config(dotted_mirror, allow_uniform_fallback=True, require_runnable=True)


def test_preflight_rejects_contradictory_storage_bad_n_step_bad_engine_and_unknown_training_key(
    tmp_path: Path,
) -> None:
    """CLI, programmatic runner, and check_contract.py must all reject invalid recipe mutations."""
    raw_24g = yaml.safe_load((REPO_ROOT / "configs/g1_rtx4090_24gb.yaml").read_text(encoding="utf-8"))
    base_yaml = REPO_ROOT / "configs/base.yaml"
    retired_pkg = "flashmimic_" + "v2"

    def _add_nested_cuda(d: dict) -> None:
        d.setdefault("env", {}).setdefault("commands", {}).setdefault("motion", {}).setdefault(
            "params", {}
        )["motion_table_storage"] = "cuda"

    mutations = [
        (
            "contradictory_storage_dotted",
            lambda d: d["env_overrides"].__setitem__(
                "env.commands.motion.params.motion_table_storage", "cuda"
            ),
        ),
        (
            "contradictory_storage_nested_with_dotted",
            _add_nested_cuda,
        ),
        (
            "invalid_n_step_1",
            lambda d: d["algo"]["algo_params"].__setitem__("n_step", 1),
        ),
        (
            "invalid_n_step_2",
            lambda d: d["algo"]["algo_params"].__setitem__("n_step", 2),
        ),
        (
            "nonexistent_engine",
            lambda d: d["flashmimic"].__setitem__("engine", "flashmimic.nonexistent_engine"),
        ),
        (
            "unknown_training_key",
            lambda d: d["training"].__setitem__("unexpected_knob", True),
        ),
        (
            "retired_action_target",
            lambda d: d.setdefault("action_overrides", {}).__setitem__(
                "env.actions.joint_pos._target_", f"{retired_pkg}.tasks.tensor_actions.X"
            ),
        ),
        (
            "misspelled_action_target",
            lambda d: d.setdefault("action_overrides", {}).__setitem__(
                "env.actions.joint_pos._target_", "flahsmimic.tasks.tensor_actions.X"
            ),
        ),
        (
            "nonexistent_flashmimic_target",
            lambda d: d.setdefault("action_overrides", {}).__setitem__(
                "env.actions.joint_pos._target_", "flashmimic.tasks.tensor_actions.X"
            ),
        ),
        (
            "retired_reward_override_func",
            lambda d: d.setdefault("reward_overrides", {}).__setitem__(
                "reward.foo.func", f"{retired_pkg}.tasks.rewards.foo"
            ),
        ),
        (
            "retired_runtime_loop_trim",
            lambda d: d.setdefault("runtime", {}).__setitem__("loop_trim", True),
        ),
        (
            "retired_runtime_single_process_1g",
            lambda d: d.setdefault("runtime", {}).__setitem__("single_process_1g", True),
        ),
        (
            "trailing_dot_target",
            lambda d: d.setdefault("reward_overrides", {}).__setitem__(
                "reward.tracking_vr_5point.func", "flashmimic.algorithms.actors:build_actor."
            ),
        ),
        (
            "unverifiable_nested_triton_attr",
            lambda d: d.setdefault("action_overrides", {}).__setitem__(
                "env.actions.joint_pos._target_",
                "flashmimic.algorithms.n_step_triton:pack_three.MissingSymbol",
            ),
        ),
        (
            "unverifiable_nested_mirror_attr",
            lambda d: d.setdefault("reward_overrides", {}).__setitem__(
                "reward.tracking_vr_5point.func",
                "flashmimic.algorithms.mirror_cuda:masked_mirror.DoesNotExist",
            ),
        ),
        (
            "retired_unilab_noise_target",
            lambda d: d.setdefault("env_overrides", {}).__setitem__(
                "env.observations.actor.terms.base_ang_vel.noise",
                {"_target_": "unilab.managers._noise.UniformNoiseCfg", "n_min": -0.2, "n_max": 0.2},
            ),
        ),
        (
            "retired_unilab_scene_entity_cfg",
            lambda d: d.setdefault("reward_overrides", {}).__setitem__(
                "reward.feet_acc.params.asset_cfg._target_",
                "unilab.managers.SceneEntityCfg",
            ),
        ),
        (
            "retired_unilab_manager_terms_reward",
            lambda d: d.setdefault("reward_overrides", {}).__setitem__(
                "reward.motion_global_root_pos.func",
                "unilab.tasks.motion_tracking.common.manager_terms.motion_global_anchor_position_error_exp",
            ),
        ),
        (
            "mismatched_t800_task_name_on_g1",
            lambda d: d["training"].__setitem__("task_name", "FlashMimicDirectT800Tracking"),
        ),
    ]

    for label, mutate in mutations:
        doc = copy.deepcopy(raw_24g)
        mutate(doc)
        p = tmp_path / f"bad_{label}.yaml"
        p.write_text(yaml.safe_dump(doc), encoding="utf-8")

        # 1. CLI preflight rejects (exit code 2).
        rc_cli = train_cli.main(
            ["--config", str(p), "--allow-uniform-fallback", "--validate-only"]
        )
        assert rc_cli == 2, f"flashmimic-train failed to reject {label}"

        # 2. Programmatic validate_training_config rejects with ValueError.
        with pytest.raises(ValueError):
            validate_training_config(
                doc,
                base_config=base_yaml,
                allow_uniform_fallback=True,
                require_runnable=True,
            )

        # 3. Skill check_contract.py rejects (exit code 1).
        proc = subprocess.run(
            [
                sys.executable,
                str(CHECK_CONTRACT),
                "config",
                str(p),
                "--base-config",
                str(base_yaml),
                "--allow-uniform-fallback",
                "--require-runnable",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 1, f"check_contract.py failed to reject {label}: {proc.stdout} {proc.stderr}"

    # Wrapper robot conflict must fail in validate_training_config & load_training_config BOTH with and without base_config!
    from flashmimic.engine.runner import load_training_config

    resolved_g1 = load_config("configs/g1_default.yaml")
    bad_wrapper = {
        "schema": "flashmimic.run-config",
        "robot": "engineai_t800_25dof",
        "config": resolved_g1,
    }
    bad_wrapper_p = tmp_path / "bad_wrapper_robot.json"
    bad_wrapper_p.write_text(json.dumps(bad_wrapper), encoding="utf-8")
    for base_arg in (None, base_yaml):
        with pytest.raises(ValueError, match="Conflicting robot/task declarations"):
            validate_training_config(
                bad_wrapper,
                base_config=base_arg,
                allow_uniform_fallback=True,
                require_runnable=True,
            )
        with pytest.raises(ValueError, match="Conflicting robot/task declarations"):
            load_training_config(
                bad_wrapper_p,
                base_config=base_arg,
                allow_uniform_fallback=True,
                require_runnable=True,
            )


def test_output_destination_guard_across_cli_runner_and_skill(tmp_path: Path) -> None:
    """Omitting training.log_dir must never inherit runs/g1_default or discard artifacts."""
    base_yaml = REPO_ROOT / "configs/base.yaml"
    base_raw = yaml.safe_load(base_yaml.read_text(encoding="utf-8"))
    assert base_raw["training"]["log_dir"] is None

    # Custom overlay omitting training.log_dir fails CLI, programmatic validator, skill, and TrainingRunner.run().
    custom_ov = yaml.safe_load((REPO_ROOT / "configs/g1_rtx4090_24gb.yaml").read_text(encoding="utf-8"))
    custom_ov["training"].pop("log_dir", None)
    custom_p = tmp_path / "custom_no_log_dir.yaml"
    custom_p.write_text(yaml.safe_dump(custom_ov), encoding="utf-8")

    assert train_cli.main(["--config", str(custom_p), "--allow-uniform-fallback", "--validate-only"]) == 2
    assert (
        train_cli.main(
            [
                "--config",
                str(custom_p),
                "--allow-uniform-fallback",
                "--output-dir",
                str(tmp_path / "explicit_out"),
                "--validate-only",
            ]
        )
        == 0
    )

    with pytest.raises(ValueError, match="training.log_dir"):
        validate_training_config(
            custom_ov,
            base_config=base_yaml,
            allow_uniform_fallback=True,
            require_runnable=True,
        )

    proc = subprocess.run(
        [
            sys.executable,
            str(CHECK_CONTRACT),
            "config",
            str(custom_p),
            "--base-config",
            str(base_yaml),
            "--allow-uniform-fallback",
            "--require-runnable",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1 and "training.log_dir" in proc.stdout

    # TrainingRunner.run() with null output_dir must fail BEFORE invoking world_factory.
    resolved_no_out = validate_training_config(
        custom_ov,
        base_config=base_yaml,
        allow_uniform_fallback=True,
        require_runnable=False,
    )
    assert resolved_no_out.output_dir is None
    factory_called = False

    def _forbid_world_build(_resolved):
        nonlocal factory_called
        factory_called = True
        raise AssertionError("world_factory must not execute when output destination is missing")

    runner = TrainingRunner(resolved_no_out, world_factory=_forbid_world_build)
    with pytest.raises(ValueError, match="explicit output destination"):
        runner.run(max_updates=1)
    assert factory_called is False


def test_motion_store_provenance_uses_package_metadata_and_real_module_hashes() -> None:
    prov = package_provenance()
    assert prov["package"] == "flashmimic"
    assert prov["materializer"] == "flashmimic.data.motion_store"
    assert isinstance(prov["version"], str) and prov["version"]
    assert set(prov["source_files"]) == {"motion_store.py", "robot_motions.py", "smpl_motions.py"}
    for digest in prov["source_files"].values():
        assert len(digest) == 64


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
    assert cfg["flashmimic"]["progress_clock"] == "updates"
    assert cfg["flashmimic"]["total_updates"] == 60
    assert cfg["env"]["commands"]["motion"]["params"]["motion_file"] == str(manifest.resolve())
