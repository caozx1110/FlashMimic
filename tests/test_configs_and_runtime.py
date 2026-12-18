"""Tests for YAML configs, single-variable ablations, runtime defaults, and target normalization."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from flashmimic.algorithms.c51_per import parse_c51_per_config
from flashmimic.algorithms.lifecycle import resolve_offpolicy_lifecycle
from flashmimic.algorithms.replay import build_replay_batch_transform
from flashmimic.algorithms.reward_ramp import parse_residual_action_acc_ramp
from flashmimic.algorithms.vector_c51 import parse_vector_c51_config
from flashmimic.config import default_configs_dir, load_config, normalize_config_targets
from flashmimic.runtime import RUNTIME_FLAG_SPECS, apply_runtime_config, current_runtime_summary


@pytest.mark.parametrize(
    ("name", "expected_iters", "expected_ema"),
    [
        ("flashmimic_w30.yaml", 50000, [3000]),
        ("flashmimic_w90.yaml", 145000, [6000]),
        ("flashmimic_w120.yaml", 190000, [8000]),
        ("flashmimic_w180.yaml", 350000, [15000]),
    ],
)
def test_flagship_configs_resolve_cleanly(
    name: str, expected_iters: int, expected_ema: list[int]
) -> None:
    cfg = load_config(name)
    assert cfg["algo"]["max_iterations"] == expected_iters
    assert cfg["algo"]["algo_params"]["actor_ema_half_lives"] == expected_ema
    assert cfg["algo"]["algo_params"]["vector_c51"]["enabled"] is True
    assert cfg["algo"]["algo_params"]["c51_per"]["enabled"] is True
    assert cfg["algo"]["algo_params"]["actor_config"]["kwargs"]["hyperspherical_norm"] is True
    assert cfg["env"]["mjwarp_nconmax"] == 64
    assert cfg["env"]["mjwarp_njmax"] == 384
    assert cfg["training"]["task_name"] == "FlashMimicG1Tracking"

    # Must satisfy lifecycle, gamma_ramp, vector_c51, c51_per, and reward ramp parsers cleanly.
    hook, ckpts = resolve_offpolicy_lifecycle(cfg["training"])
    assert hook is None
    assert len(ckpts) == 5 and ckpts[-1] == expected_iters
    ap = cfg["algo"]["algo_params"]
    assert set(ap["gamma_ramp"]) == {"start_iteration", "end_iteration", "final_gamma"}
    assert parse_vector_c51_config(ap["vector_c51"]) is not None
    assert parse_c51_per_config(ap["c51_per"]).enabled is True
    assert parse_residual_action_acc_ramp(ap["residual_action_acc_ramp"]) is not None
    assert build_replay_batch_transform(ap["replay_batch_transform"]) is not None


def test_ablation_configs_isolate_single_variables() -> None:
    cfg_dir = default_configs_dir() / "ablations"

    wo_d2a = load_config(cfg_dir / "wo_d2a.yaml")
    assert wo_d2a["algo"]["max_iterations"] == 145000
    assert wo_d2a["algo"]["algo_params"]["residual_action_acc_ramp"] is None
    assert "residual_action_acc_l2" not in wo_d2a["reward"]
    assert wo_d2a["algo"]["algo_params"]["vector_c51"]["enabled"] is True

    wo_simba = load_config(cfg_dir / "wo_simbav2.yaml")
    assert wo_simba["algo"]["algo_params"]["actor_config"]["kwargs"]["hyperspherical_norm"] is False
    assert wo_simba["algo"]["algo_params"]["vector_c51"]["enabled"] is True

    wo_vc51 = load_config(cfg_dir / "wo_vecc51.yaml")
    assert wo_vc51["algo"]["algo_params"]["vector_c51"] is None
    assert wo_vc51["runtime"]["fused_vector_c51"] is False

    wo_per = load_config(cfg_dir / "wo_sirper.yaml")
    assert wo_per["algo"]["algo_params"]["c51_per"] is None
    assert wo_per["algo"]["algo_params"]["vector_c51"]["enabled"] is True

    wo_fl = load_config(cfg_dir / "wo_fastlearner.yaml")
    assert wo_fl["algo"]["max_iterations"] == 134000
    assert wo_fl["runtime"]["fast_learner"] is False

    for cfg in (wo_d2a, wo_simba, wo_vc51, wo_per, wo_fl):
        hook, ckpts = resolve_offpolicy_lifecycle(cfg["training"])
        assert hook is None and len(ckpts) == 5


def test_runtime_defaults_on_and_mps_sanitization(monkeypatch: pytest.MonkeyPatch) -> None:
    for _key, (env_name, _default) in RUNTIME_FLAG_SPECS.items():
        monkeypatch.delenv(env_name, raising=False)
    monkeypatch.setenv("CUDA_MPS_PIPE_DIRECTORY", "/tmp/fake-mps-pipe")
    monkeypatch.setenv("CUDA_MPS_LOG_DIRECTORY", "/tmp/fake-mps-log")

    applied = apply_runtime_config(None, mode="train", warn_mps=False)
    assert applied["FLASHMIMIC_SINGLE_PROCESS_1G"] == "1"
    assert applied["FLASHMIMIC_FAST_LEARNER"] == "1"
    assert applied["FLASHMIMIC_STEP_GRAPH"] == "1"
    assert applied["FLASHMIMIC_OBS_GRAPH"] == "1"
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

    # Eval mode defaults OBS_GRAPH & STEP_GRAPH to OFF when unset.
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
    assert norm["training"]["task_name"] == "FlashMimicG1Tracking"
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
        "configs/flashmimic_w120.yaml",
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
    hook, ckpts = resolve_offpolicy_lifecycle(cfg["training"])
    assert hook is None and ckpts == (60,)
