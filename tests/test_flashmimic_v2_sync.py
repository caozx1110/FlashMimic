"""Contract & parity tests for FlashMimic (g1_default EMA + g1_robust SWA), PER alpha curriculum, ONNX post-norm folding, and G1 88 Nm empty-intersection guardrail."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import types

import numpy as np
import pytest
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
DEPLOY_DIR = REPO_ROOT / "deploy"
if str(DEPLOY_DIR) not in sys.path:
    sys.path.insert(0, str(DEPLOY_DIR))

from flashmimic.algorithms.actors import build_resrms_actor  # noqa: E402
from flashmimic.algorithms.c51_per import C51PrioritizedSampler, parse_c51_per_config  # noqa: E402
from flashmimic.algorithms.flashsac_learner import SonicFlashSACLearner  # noqa: E402
from flashmimic.algorithms.single_process_1g import parse_single_process_1g_config  # noqa: E402
from flashmimic.algorithms.vector_c51 import parse_vector_c51_config  # noqa: E402
from flashmimic.cli import train as train_cli  # noqa: E402
from flashmimic.config import load_config, validate_flashmimic_v2_config  # noqa: E402
from flashmimic_contract import (  # noqa: E402
    ACTOR_OBS_DIM,
    ActionDecoderConfig,
    DEFAULT_JOINT_POS_FAULT_TOLERANCE_RAD,
    DEFAULT_MAX_CONSECUTIVE_EMPTY_INTERSECTION_STEPS,
    FlashMimicActionDecoder,
    G1_HW_TORQUE_LIMIT_SDK,
    SONIC_DEFAULT_JOINT_POS_SDK,
    SONIC_JOINT_LIMIT_HIGH_SDK,
    SONIC_JOINT_LIMIT_LOW_SDK,
    SONIC_JOINT_ORDER,
    SONIC_KD_SDK,
    SONIC_KP_SDK,
    compute_supermimic_goal_sequence,
    extract_future_frame_offsets,
)
from flashmimic_v2.algo import FlashSAC  # noqa: E402
from flashmimic_v2.motion import PrototypeCriticalSampling, WIDTH  # noqa: E402

MULTISCALE_OFFSETS = [1, 2, 3, 5, 8, 12, 18, 26, 37, 50]

DEFAULT_CONFIG = REPO_ROOT / "configs/g1_default.yaml"
ROBUST_CONFIG = REPO_ROOT / "configs/g1_robust.yaml"


def test_flashmimic_v2_modules_cleanliness_and_line_budget() -> None:
    v2_dir = REPO_ROOT / "src/flashmimic_v2"
    core_files = {
        "__init__.py",
        "algo.py",
        "eval_deploy.py",
        "fast_env.py",
        "fast_learner.py",
        "mdp.py",
        "motion.py",
        "sim.py",
        "terrain.py",
        "unilab_direct.py",
    }
    ext_files = {"runner.py", "schedule.py"}
    expected_files = core_files | ext_files
    actual_files = {p.name for p in v2_dir.glob("*.py")}
    assert actual_files == expected_files

    core_lines = sum(
        len((v2_dir / name).read_text(encoding="utf-8").splitlines()) for name in core_files
    )
    ext_lines = sum(
        len((v2_dir / name).read_text(encoding="utf-8").splitlines()) for name in ext_files
    )
    assert core_lines < 5000, f"src/flashmimic_v2 core exceeded line budget: {core_lines}"
    assert ext_lines < 4000, f"src/flashmimic_v2 runner/schedule exceeded line budget: {ext_lines}"
    for name in expected_files:
        txt = (v2_dir / name).read_text(encoding="utf-8")
        assert "HopperFP8" not in txt
        assert "GreenContextPair" not in txt
        assert "decode_mode" not in txt
        assert ("sonic_" + "unilab") not in txt


def test_per_alpha_strictly_before_direct_mirror() -> None:
    events: list[tuple[str, int]] = []

    class FakePER:
        last_is_weights = torch.ones(4)
        last_chosen_indices = torch.arange(4)

        def update_beta_for_iteration(self, step: int) -> None:
            events.append(("beta", step))

        def update_alpha_for_iteration(self, step: int) -> None:
            events.append(("alpha", step))

        def update_priorities(self, idx: torch.Tensor, losses: torch.Tensor) -> None:
            events.append(("prio", int(losses.numel())))

    class FakeRing:
        c51_per = FakePER()

        def try_sample_mirror_into_static(self, step: int, batch: int, static: dict) -> dict:
            events.append(("direct_mirror", step))
            return static

        def sample_batch(self, step: int, batch: int) -> dict:
            raise AssertionError("fallback should not be taken when DirectMirror succeeds")

    class FakeLearner:
        _update_cycle_static_batch = {"obs": torch.zeros(4, 1)}
        update_count = 0

        def update_gamma_for_iteration(self, step: int) -> None:
            events.append(("gamma", step))

        def update_cycle(self, batch: dict, **kwargs) -> None:
            events.append(("update_cycle", 1))

        def last_critic_cycle_sample_losses(self) -> torch.Tensor:
            return torch.ones(4)

        def discard_deferred_cycle_metrics(self) -> None:
            events.append(("discard", 1))

    fake = types.SimpleNamespace(
        updates=0,
        batch=4,
        direct_mirror=True,
        ring=FakeRing(),
        learner=FakeLearner(),
        kwargs={},
    )
    FlashSAC.update(fake)
    assert fake.updates == 1 and fake.learner.update_count == 1
    names = [e[0] for e in events]
    assert names.index("beta") < names.index("direct_mirror")
    assert names.index("alpha") < names.index("direct_mirror")
    assert names.index("direct_mirror") < names.index("update_cycle")
    assert names.index("update_cycle") < names.index("prio")


def test_c51_per_alpha_curriculum_and_legacy_default() -> None:
    legacy_cfg = parse_c51_per_config({"enabled": True, "alpha": 0.6})
    assert legacy_cfg.alpha_start is None
    assert legacy_cfg.alpha_anneal_steps == 0
    assert "alpha_start" not in legacy_cfg.manifest()

    curr_cfg = parse_c51_per_config(
        {
            "enabled": True,
            "k_cand": 4,
            "alpha": 0.6,
            "alpha_start": 0.25,
            "alpha_anneal_steps": 93744,
            "beta_start": 0.4,
            "beta_end": 1.0,
            "beta_anneal_steps": 267840,
        }
    )
    assert curr_cfg.alpha_start == pytest.approx(0.25)
    assert curr_cfg.alpha_anneal_steps == 93744
    assert curr_cfg.manifest()["alpha_start"] == pytest.approx(0.25)

    sampler = C51PrioritizedSampler(
        capacity=128,
        batch_size=16,
        cfg=curr_cfg,
        device=torch.device("cpu"),
        seed=42,
    )
    assert sampler.alpha_for_iteration(0) == pytest.approx(0.25)
    assert sampler.alpha_for_iteration(46872) == pytest.approx(0.425)
    assert sampler.alpha_for_iteration(93744) == pytest.approx(0.60)
    assert sampler.alpha_for_iteration(200000) == pytest.approx(0.60)
    assert sampler.update_alpha_for_iteration(46872) == pytest.approx(0.425)
    assert float(sampler._alpha_tensor.item()) == pytest.approx(0.425)


def test_v3_hard_tail_sampling_schedule(tmp_path: Path) -> None:
    torch.manual_seed(589)
    ends = np.array([100, 220, 350, 500], dtype=np.int64)
    ref = torch.zeros(500, WIDTH)
    ref[:, 2] = 0.75
    core_doc = dict(eligible=[10, 20, 30, 40], core=[20, 40])
    idx_path = tmp_path / "core.json"
    raw = json.dumps(core_doc).encode()
    idx_path.write_bytes(raw)
    sha_hex = hashlib.sha256(raw).hexdigest()

    sampler = PrototypeCriticalSampling(
        ref, ends, idx_path, num_envs=16, core_sha256=sha_hex, schedule_mode="v3"
    )
    assert sampler.fail_mix == pytest.approx(0.65)
    sampler.set_schedule(0.06)
    assert float(sampler.p_core) == pytest.approx(1.0) and float(sampler.p_crit) == pytest.approx(0.0)
    sampler.set_schedule(0.22)
    assert float(sampler.p_core) == pytest.approx(0.0) and float(sampler.p_crit) == pytest.approx(0.40)
    sampler.set_schedule(0.85)
    assert float(sampler.p_core) == pytest.approx(0.0) and float(sampler.p_crit) == pytest.approx(0.18)


def test_default_and_robust_configs_parse_through_real_validators() -> None:
    default_rec = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    robust_rec = yaml.safe_load(ROBUST_CONFIG.read_text(encoding="utf-8"))

    for label, rec in (("g1_default", default_rec), ("g1_robust", robust_rec)):
        algo_node = rec["algo"]
        ap = algo_node["algo_params"]
        dummy_learner = types.SimpleNamespace(
            gamma=float(algo_node["gamma"]),
            n_step=3,
            gamma_schedule=None,
            value_heads=None,
            device=torch.device("cpu"),
            _reward_denominator_tensor=torch.tensor(float(ap["reward_denominator_fixed"])),
            explicit_target_entropy=None,
            action_dim=29,
            target_entropy=-29.0,
            _target_entropy_tensor=torch.tensor(-29.0),
            actor_update_every=int(ap["actor_update_every"]),
            actor_scheduler=types.SimpleNamespace(last_epoch=0),
            robot_spec=None,
            gamma_ramp=None,
            target_entropy_anneal=None,
        )
        dummy_learner.update_gamma_for_iteration = types.MethodType(
            SonicFlashSACLearner.update_gamma_for_iteration, dummy_learner
        )
        dummy_learner._refresh_target_entropy_anneal = types.MethodType(
            SonicFlashSACLearner._refresh_target_entropy_anneal, dummy_learner
        )
        SonicFlashSACLearner.configure_gamma_ramp(dummy_learner, ap["gamma_ramp"])
        assert dummy_learner.gamma_ramp == (133920, 267840, 0.96), label
        SonicFlashSACLearner.configure_target_entropy_anneal(
            dummy_learner, ap["temp_target_entropy_anneal"]
        )
        assert dummy_learner.target_entropy_anneal["start"] == 80352
        assert dummy_learner.target_entropy_anneal["end"] == 241056
        vc51 = parse_vector_c51_config(ap["vector_c51"])
        assert vc51 is not None and vc51.num_channels == 4
        per_cfg = parse_c51_per_config(ap["c51_per"])
        assert per_cfg.enabled is True
        assert per_cfg.alpha == pytest.approx(0.6)
        assert per_cfg.alpha_start == pytest.approx(0.25)
        assert per_cfg.alpha_anneal_steps == 93744
        sp_cfg = parse_single_process_1g_config(rec)
        assert sp_cfg.enabled is True and sp_cfg.overlap_streams is True
        assert rec["flashmimic_v2"]["future_frame_offsets"] == MULTISCALE_OFFSETS
        assert rec["flashmimic_v2"]["fine_local_reward"] == "v2_dual_ee"
        assert rec["flashmimic_v2"]["reward_reg_scale"] == pytest.approx(1.35)
        assert rec["flashmimic_v2"]["source_schedule_mode"] == "v3"
        assert rec["flashmimic_v2"]["source_core_index"] is None

    assert default_rec["flashmimic_v2"]["friction_stratified"] == [12, 0.25, 0.62, 0.85, 1.45]
    assert default_rec["flashmimic_v2"]["control_delay_prob"] == 0.0
    assert default_rec["flashmimic_v2"]["wrist_load_dr"] == [0.20, 0.85]

    assert robust_rec["flashmimic_v2"]["friction_stratified"] == [16, 0.22, 0.56, 0.85, 1.45]
    assert robust_rec["flashmimic_v2"]["control_delay_prob"] == pytest.approx(0.15)
    assert robust_rec["flashmimic_v2"]["control_delay_ramp"] == [0.30, 0.70]
    assert robust_rec["flashmimic_v2"]["wrist_load_dr"] == [0.25, 0.90]


def test_flashmimic_v2_sim_offsets_if_mjwarp_available() -> None:
    pytest.importorskip("mujoco_warp")
    from flashmimic_v2.sim import MULTISCALE_1S_FUTURE_OFFSETS

    assert list(MULTISCALE_1S_FUTURE_OFFSETS) == MULTISCALE_OFFSETS


def test_load_config_preserves_v2_and_validates_core_index(tmp_path: Path) -> None:
    cfg = load_config(DEFAULT_CONFIG)
    assert "flashmimic_v2" in cfg
    assert cfg["flashmimic_v2"]["future_frame_offsets"] == MULTISCALE_OFFSETS
    assert cfg["env"]["commands"]["motion"]["params"]["future_frame_offsets"] == MULTISCALE_OFFSETS
    assert cfg["env"]["commands"]["motion"]["params"]["source_schedule_mode"] == "v3"
    assert cfg["env"]["commands"]["motion"]["params"]["source_core_sha256"] == cfg["flashmimic_v2"]["source_core_sha256"]

    with pytest.raises(ValueError, match="source_core_index is required"):
        validate_flashmimic_v2_config(cfg, require_core_index=True)

    missing_idx = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError):
        load_config(DEFAULT_CONFIG, core_index=missing_idx)

    bad_idx = tmp_path / "bad.json"
    bad_idx.write_text('{"eligible": [0], "core": [0]}', encoding="utf-8")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        load_config(DEFAULT_CONFIG, core_index=bad_idx)

    # Missing source_core_sha256 MUST be rejected when source_core_index is set.
    no_sha_cfg = load_config(DEFAULT_CONFIG)
    no_sha_cfg["flashmimic_v2"]["source_core_index"] = str(bad_idx)
    no_sha_cfg["flashmimic_v2"]["source_core_sha256"] = None
    with pytest.raises(ValueError, match="source_core_sha256 is required"):
        validate_flashmimic_v2_config(no_sha_cfg, require_core_index=True)

    # Valid core index + matching SHA256 propagates into nested env.commands.motion.params.
    good_raw = b'{"eligible": [0], "core": [0]}'
    good_idx = tmp_path / "good.json"
    good_idx.write_bytes(good_raw)
    good_sha = hashlib.sha256(good_raw).hexdigest()
    good_yaml = tmp_path / "default_local.yaml"
    default_doc = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    default_doc["flashmimic_v2"]["source_core_index"] = str(good_idx)
    default_doc["flashmimic_v2"]["source_core_sha256"] = good_sha
    good_yaml.write_text(yaml.safe_dump(default_doc), encoding="utf-8")
    cfg_ok = load_config(good_yaml)
    mp = cfg_ok["env"]["commands"]["motion"]["params"]
    assert mp["source_core_index"] == str(good_idx.resolve())
    assert mp["source_core_sha256"] == good_sha
    assert mp["source_schedule_mode"] == "v3"
    assert mp["future_frame_offsets"] == MULTISCALE_OFFSETS

    # flashmimic-train fails closed (rc=2) for missing, nonexistent, or SHA-mismatched core index,
    # and succeeds (rc=0) on --validate-only with valid core index or --allow-uniform-fallback.
    for extra in ([], ["--core-index", str(missing_idx)], ["--core-index", str(bad_idx)]):
        assert (
            train_cli.main(
                [
                    "--config",
                    str(DEFAULT_CONFIG),
                    "--motion-manifest",
                    str(bad_idx),
                    "--output-dir",
                    str(tmp_path / "out"),
                    "--validate-only",
                    *extra,
                ]
            )
            == 2
        )
    assert (
        train_cli.main(
            [
                "--config",
                str(good_yaml),
                "--output-dir",
                str(tmp_path / "out_valid"),
                "--validate-only",
            ]
        )
        == 0
    )
    assert (tmp_path / "out_valid" / "resolved_manifest.json").is_file()
    assert (
        train_cli.main(
            [
                "--config",
                str(DEFAULT_CONFIG),
                "--output-dir",
                str(tmp_path / "out_fallback"),
                "--allow-uniform-fallback",
                "--validate-only",
            ]
        )
        == 0
    )
    fb_manifest = json.loads((tmp_path / "out_fallback" / "resolved_manifest.json").read_text(encoding="utf-8"))
    assert fb_manifest["sampler_fallback"] is True
    assert fb_manifest["effective_sampler"] == "Sampling"
    assert "TrainingWorld" not in (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "TrainingEngine" in (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "TrainingWorld" not in (REPO_ROOT / "src/flashmimic/cli/train.py").read_text(encoding="utf-8")
    assert "run_v2_training" in (REPO_ROOT / "src/flashmimic/cli/train.py").read_text(encoding="utf-8")
    assert "FlashMimicV2DirectEnv" in (REPO_ROOT / "src/flashmimic_v2/unilab_direct.py").read_text(encoding="utf-8")

    # Regression 1: wrapped run_config.json preserves sibling flashmimic_v2 & cli/train.py rejects it (rc=2).
    wrapped_doc = {
        "schema": "flashmimic.run-config.v1",
        "flashmimic_v2": copy.deepcopy(default_doc["flashmimic_v2"]),
        "config": {
            "algo": copy.deepcopy(cfg["algo"]),
            "env": copy.deepcopy(cfg["env"]),
            "reward": copy.deepcopy(cfg["reward"]),
            "training": copy.deepcopy(cfg["training"]),
        },
    }
    wrapped_doc["flashmimic_v2"]["source_core_index"] = None
    wrapped_doc["config"]["env"]["commands"]["motion"]["params"].pop("source_core_index", None)
    wrapped_path = tmp_path / "wrapped_v2_run_config.json"
    wrapped_path.write_text(json.dumps(wrapped_doc), encoding="utf-8")
    loaded_wrapped = load_config(wrapped_path)
    assert "flashmimic_v2" in loaded_wrapped
    assert loaded_wrapped["flashmimic_v2"]["future_frame_offsets"] == MULTISCALE_OFFSETS
    assert (
        train_cli.main(
            [
                "--config",
                str(wrapped_path),
                "--motion-manifest",
                str(good_idx),
                "--output-dir",
                str(tmp_path / "out_wrapped"),
            ]
        )
        == 2
    )

    # Regression 2: unverified nested source_core_index (when top-level is null) is rejected, and
    # stale nested source_core_sha256 (when top-level is null) is cleared.
    stale_idx_doc = copy.deepcopy(wrapped_doc)
    stale_idx_doc["config"]["env"]["commands"]["motion"]["params"]["source_core_index"] = str(bad_idx)
    stale_idx_doc["config"]["env"]["commands"]["motion"]["params"].pop("source_core_sha256", None)
    stale_idx_path = tmp_path / "stale_nested_idx.json"
    stale_idx_path.write_text(json.dumps(stale_idx_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="Unverified nested"):
        load_config(stale_idx_path)
    assert (
        train_cli.main(
            [
                "--config",
                str(stale_idx_path),
                "--motion-manifest",
                str(good_idx),
                "--output-dir",
                str(tmp_path / "out_stale_idx"),
            ]
        )
        == 2
    )

    stale_sha_doc = copy.deepcopy(wrapped_doc)
    stale_sha_doc["flashmimic_v2"]["source_core_sha256"] = None
    stale_sha_doc["config"]["env"]["commands"]["motion"]["params"]["source_core_sha256"] = "deadbeef"
    stale_sha_path = tmp_path / "stale_nested_sha.json"
    stale_sha_path.write_text(json.dumps(stale_sha_doc), encoding="utf-8")
    loaded_stale_sha = load_config(stale_sha_path)
    assert "source_core_sha256" not in loaded_stale_sha["env"]["commands"]["motion"]["params"]


def test_a1_future_frame_offsets_propagated_to_motion_pack(tmp_path: Path) -> None:
    import export_motion_pack as emp

    t_len = 60
    root_pos = np.zeros((t_len, 3), dtype=np.float32)
    root_pos[:, 0] = np.arange(t_len, dtype=np.float32) * 0.01
    root_quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (t_len, 1))
    root_lin_vel = np.zeros((t_len, 3), dtype=np.float32)
    root_ang_vel = np.zeros((t_len, 3), dtype=np.float32)
    q_sdk = np.zeros((t_len, 29), dtype=np.float32)
    dq_sdk = np.zeros((t_len, 29), dtype=np.float32)

    goal_default = compute_supermimic_goal_sequence(
        root_pos, root_quat, root_lin_vel, root_ang_vel, q_sdk, dq_sdk
    )
    goal_a1 = compute_supermimic_goal_sequence(
        root_pos, root_quat, root_lin_vel, root_ang_vel, q_sdk, dq_sdk, future_frame_offsets=MULTISCALE_OFFSETS
    )
    assert not np.allclose(goal_default, goal_a1)
    # At t=0, last future frame index for A1 is 50 -> x=0.50; default is 10 -> x=0.10.
    assert goal_a1[0, 9 * 73] == pytest.approx(0.50, abs=1e-5)
    assert goal_default[0, 9 * 73] == pytest.approx(0.10, abs=1e-5)

    assert extract_future_frame_offsets(yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))) == MULTISCALE_OFFSETS
    spec = emp.ClipSpec(
        name="a1_unit",
        category="unit",
        exp_tag="unit",
        safety_tier="low",
        description="unit test",
        clip_idx=0,
    )
    data = {
        "clip_idx": [0],
        "clip_id": "unit",
        "source_path": ["unit"],
        "source_sha256": ["0" * 64],
        "fps": 50.0,
        "q_sdk": q_sdk,
        "dq_sdk": dq_sdk,
        "root_pos": root_pos,
        "root_quat": root_quat,
        "root_lin_vel": root_lin_vel,
        "root_ang_vel": root_ang_vel,
    }
    emp._export_single_pack(spec, data, tmp_path, future_frame_offsets=MULTISCALE_OFFSETS)
    pack = np.load(tmp_path / "a1_unit.npz")
    assert pack["future_frame_offsets"].tolist() == MULTISCALE_OFFSETS
    assert float(pack["control_dt"]) == pytest.approx(0.02)
    assert pack["goal_vec"][0, 9 * 73] == pytest.approx(0.50, abs=1e-5)


def test_export_onnx_fold_post_norm_default_off_and_opt_in(tmp_path: Path) -> None:
    ort = pytest.importorskip("onnxruntime")
    import export_onnx as exporter

    torch.manual_seed(591)
    actor_kwargs = {
        "goal_dim": 730,
        "hidden_dim": 64,
        "num_blocks": 1,
        "hyperspherical_norm": True,
    }
    actor = build_resrms_actor(
        obs_dim=ACTOR_OBS_DIM, action_dim=29, device="cpu", **actor_kwargs
    ).eval()
    with torch.no_grad():
        actor.post_norm.weight.uniform_(0.25, 2.25)
        actor.normalize_parameters()

    folded, did_fold = exporter._fold_post_norm_for_export(actor)
    assert did_fold is True
    assert torch.allclose(folded.post_norm.weight, torch.ones_like(folded.post_norm.weight))
    assert not torch.allclose(actor.post_norm.weight, torch.ones_like(actor.post_norm.weight))

    run_doc = {
        "config": {
            "env": {
                "ctrl_dt": 0.02,
                "sim_dt": 0.005,
                "commands": {"motion": {"params": {"future_frame_offsets": MULTISCALE_OFFSETS}}},
                "actions": {
                    "joint_pos": {
                        "normalized_action_mode": "reference_residual",
                        "normalized_action_gain": 2.25,
                        "normalized_action_gain_max": 4.5,
                        "reference_velocity_feedforward": 0.0637,
                        "action_clip_value": 20.0,
                    }
                },
            },
            "algo": {"obs_normalization": True},
        }
    }
    cfg_path = tmp_path / "run_config.json"
    cfg_path.write_text(json.dumps(run_doc), encoding="utf-8")

    ckpt_path = tmp_path / "actor_pack.pt"
    torch.save(
        {
            "actor": actor.state_dict(),
            "obs_normalizer": {
                "_mean": torch.zeros(ACTOR_OBS_DIM),
                "_std": torch.ones(ACTOR_OBS_DIM),
                "count": torch.tensor(100),
            },
            "actor_semantics": {
                "builder": "flashmimic.algorithms.actors:build_resrms_actor",
                "obs_dim": ACTOR_OBS_DIM,
                "action_dim": 29,
                "kwargs": actor_kwargs,
            },
        },
        ckpt_path,
    )

    out_default = tmp_path / "out_default"
    assert (
        exporter.main(
            [
                "--checkpoint",
                str(ckpt_path),
                "--run-config",
                str(cfg_path),
                "--output-dir",
                str(out_default),
            ]
        )
        == 0
    )
    meta_default = ort.InferenceSession(
        str(out_default / "exported/policy.onnx"), providers=["CPUExecutionProvider"]
    ).get_modelmeta().custom_metadata_map
    assert meta_default["post_norm_folded"] == "false"
    assert json.loads(meta_default["future_frame_offsets"]) == MULTISCALE_OFFSETS
    assert float(meta_default["control_dt"]) == pytest.approx(0.02)
    rep_default = json.loads((out_default / "export_report.json").read_text(encoding="utf-8"))
    assert rep_default["future_frame_offsets"] == MULTISCALE_OFFSETS
    assert rep_default["decoder_config"]["post_norm_folded"] is False
    assert rep_default["gate1_policy_random"]["num_samples"] == 128
    assert rep_default["gate1_policy_random"]["gate1_random_pass"] is True
    assert rep_default["gate1_decoder_random"]["gate1_random_pass"] is True

    deploy_default = yaml.safe_load(
        (out_default / "params/deploy.yaml").read_text(encoding="utf-8")
    )
    assert (
        deploy_default["observations"]["flashmimic_supermimic_goal"]["params"]["future_frame_offsets"]
        == MULTISCALE_OFFSETS
    )
    assert deploy_default["flashmimic_decoder"]["safety"]["joint_pos_fault_tolerance_rad"] == pytest.approx(
        DEFAULT_JOINT_POS_FAULT_TOLERANCE_RAD
    )
    assert (
        deploy_default["flashmimic_decoder"]["safety"]["max_consecutive_empty_intersection_steps"]
        == DEFAULT_MAX_CONSECUTIVE_EMPTY_INTERSECTION_STEPS
    )

    out_folded = tmp_path / "out_folded"
    assert (
        exporter.main(
            [
                "--checkpoint",
                str(ckpt_path),
                "--run-config",
                str(cfg_path),
                "--output-dir",
                str(out_folded),
                "--fold-post-norm",
            ]
        )
        == 0
    )
    meta_folded = ort.InferenceSession(
        str(out_folded / "exported/policy.onnx"), providers=["CPUExecutionProvider"]
    ).get_modelmeta().custom_metadata_map
    assert meta_folded["post_norm_folded"] == "true"
    assert json.loads(meta_folded["future_frame_offsets"]) == MULTISCALE_OFFSETS
    rep_folded = json.loads((out_folded / "export_report.json").read_text(encoding="utf-8"))
    assert rep_folded["future_frame_offsets"] == MULTISCALE_OFFSETS
    assert rep_folded["decoder_config"]["post_norm_folded"] is True
    assert rep_folded["gate1_policy_random"]["num_samples"] == 128
    assert rep_folded["gate1_policy_random"]["gate1_random_pass"] is True
    assert rep_folded["gate1_policy_random"]["max_abs_err"]["actions"] < 5e-6
    assert rep_folded["gate1_decoder_random"]["gate1_random_pass"] is True
    assert rep_folded["gate1_decoder_random"]["max_abs_err"]["joint_pos_target_sdk"] < 1e-5


def test_python_and_cpp17_empty_intersection_guard_parity(tmp_path: Path) -> None:
    assert SONIC_JOINT_ORDER[21] == "left_wrist_yaw_joint"
    cfg = ActionDecoderConfig(
        enable_joint_limit_clamp=True,
        joint_limit_margin_rad=0.02,
        enable_torque_guard=True,
        torque_guard_ratio=0.90,
        use_hw_88nm_hip_pitch_limit=True,
    )
    dec = FlashMimicActionDecoder(cfg)

    q_base = SONIC_DEFAULT_JOINT_POS_SDK.copy()
    dq_zero = np.zeros(29, dtype=np.float32)

    q_pos_imp = q_base.copy()
    q_pos_imp[21] = 1.0775
    dq_pos_imp = dq_zero.copy()
    dq_pos_imp[21] = 13.9
    raw_pos_imp = q_base.copy()
    raw_pos_imp[21] = 1.0322

    # Confirm exact precondition: |Kd * dq| > tau_cap = 4.5 Nm & tau_lo > pos_hi.
    tau_cap_21 = 0.90 * float(G1_HW_TORQUE_LIMIT_SDK[21])
    assert abs(tau_cap_21 - 4.5) < 1e-6
    pos_hi_21 = float(SONIC_JOINT_LIMIT_HIGH_SDK[21] - np.float32(0.02))
    tau_lo_21 = float(q_pos_imp[21] + (SONIC_KD_SDK[21] * dq_pos_imp[21] - tau_cap_21) / SONIC_KP_SDK[21])
    assert tau_lo_21 > pos_hi_21

    q_neg_imp = q_base.copy()
    q_neg_imp[21] = -1.0775
    dq_neg_imp = dq_zero.copy()
    dq_neg_imp[21] = -15.0

    q_over = q_base.copy()
    q_over[21] = float(SONIC_JOINT_LIMIT_HIGH_SDK[21]) + 0.30

    q_nan = q_base.copy()
    q_nan[21] = float("nan")

    cases: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = [
        (1, q_base, q_base, dq_zero),  # 0: normal
        (0, raw_pos_imp, q_pos_imp, dq_pos_imp),  # 1: +dq empty #1 (clamp pos_hi)
        (0, raw_pos_imp, q_pos_imp, dq_pos_imp),  # 2: +dq empty #2
        (0, q_base, q_base, dq_zero),  # 3: normal resets counter
        (0, q_neg_imp, q_neg_imp, dq_neg_imp),  # 4: -dq empty #1 (clamp pos_lo)
        (1, raw_pos_imp, q_pos_imp, dq_pos_imp),  # 5..9: 5 consecutive pass
        (0, raw_pos_imp, q_pos_imp, dq_pos_imp),
        (0, raw_pos_imp, q_pos_imp, dq_pos_imp),
        (0, raw_pos_imp, q_pos_imp, dq_pos_imp),
        (0, raw_pos_imp, q_pos_imp, dq_pos_imp),
        (0, raw_pos_imp, q_pos_imp, dq_pos_imp),  # 10: 6th consecutive faults
        (1, q_over, q_over, dq_zero),  # 11: over-travel hard fault
        (1, q_nan, q_base, dq_zero),  # 12: NaN hard fault
    ]

    py_results = []
    for do_reset, qr, qc, dqc in cases:
        if do_reset:
            dec.reset_safety_guard_state()
        py_results.append(
            dec.clamp_and_verify_target_sdk(
                qr, current_joint_pos_sdk=qc, current_joint_vel_sdk=dqc
            )
        )

    assert py_results[1].ok and py_results[1].empty_intersection_joints == (21,)
    assert abs(float(py_results[1].joint_pos_target_sdk[21]) - pos_hi_21) < 1e-6
    assert py_results[3].consecutive_empty_intersection_steps == 0
    pos_lo_21 = float(SONIC_JOINT_LIMIT_LOW_SDK[21] + np.float32(0.02))
    assert abs(float(py_results[4].joint_pos_target_sdk[21]) - pos_lo_21) < 1e-6
    assert not py_results[10].ok and py_results[10].finite_ok and py_results[10].fault_joint == 21
    assert not py_results[11].ok and py_results[11].finite_ok and py_results[11].fault_joint == 21
    assert not py_results[12].ok and not py_results[12].finite_ok and py_results[12].fault_joint == 21

    compiler = shutil.which("g++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("C++17 compiler not available")

    in_bin = tmp_path / "cases.bin"
    out_json = tmp_path / "cpp_out.json"
    cpp_src = tmp_path / "parity.cpp"
    cpp_bin = tmp_path / "parity_bin"

    with in_bin.open("wb") as f:
        f.write(np.uint32(len(cases)).tobytes())
        for do_reset, qr, qc, dqc in cases:
            f.write(np.uint32(do_reset).tobytes())
            f.write(np.asarray(qr, dtype=np.float32).tobytes())
            f.write(np.asarray(qc, dtype=np.float32).tobytes())
            f.write(np.asarray(dqc, dtype=np.float32).tobytes())

    cpp_src.write_text(
        """
#include <array>
#include <cassert>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include "FlashMimicControllerCore.h"

int main(int argc, char** argv) {
    assert(argc == 3);
    std::ifstream ifs(argv[1], std::ios::binary);
    uint32_t n = 0;
    ifs.read(reinterpret_cast<char*>(&n), sizeof(n));
    flashmimic::DecoderParams params{};
    params.enable_joint_limit_clamp = true;
    params.joint_limit_margin_rad = 0.02f;
    params.enable_torque_guard = true;
    params.torque_guard_ratio = 0.90f;
    params.use_hw_88nm_hip_pitch_limit = true;
    flashmimic::FlashMimicControllerCore core(params);
    std::ofstream ofs(argv[2]);
    ofs << std::setprecision(9) << "[\\n";
    for (uint32_t idx = 0; idx < n; ++idx) {
        uint32_t do_reset = 0;
        std::array<float, flashmimic::kNumJoints> qr{}, qc{}, dqc{};
        ifs.read(reinterpret_cast<char*>(&do_reset), sizeof(do_reset));
        ifs.read(reinterpret_cast<char*>(qr.data()), sizeof(qr));
        ifs.read(reinterpret_cast<char*>(qc.data()), sizeof(qc));
        ifs.read(reinterpret_cast<char*>(dqc.data()), sizeof(dqc));
        if (do_reset != 0u) core.reset_safety_guard_state();
        const auto res = core.clamp_and_verify_target_sdk(qr, qc, dqc);
        ofs << "  {\\"ok\\":" << (res.ok ? "true" : "false")
            << ",\\"finite_ok\\":" << (res.finite_ok ? "true" : "false")
            << ",\\"safety_clamped\\":" << (res.safety_clamped ? "true" : "false")
            << ",\\"empty_intersection_clamped\\":" << (res.empty_intersection_clamped ? "true" : "false")
            << ",\\"empty_intersection_joint_mask\\":" << res.empty_intersection_joint_mask
            << ",\\"consecutive_empty_intersection_steps\\":" << res.consecutive_empty_intersection_steps
            << ",\\"fault_joint\\":" << res.fault_joint
            << ",\\"q\\":[";
        for (size_t j = 0; j < flashmimic::kNumJoints; ++j) { if (j) ofs << ","; ofs << res.joint_pos_target_sdk[j]; }
        ofs << "],\\"tau\\":[";
        for (size_t j = 0; j < flashmimic::kNumJoints; ++j) { if (j) ofs << ","; ofs << res.estimated_torque_sdk[j]; }
        ofs << "]}" << (idx + 1 < n ? ",\\n" : "\\n");
    }
    ofs << "]\\n";
    return 0;
}
""",
        encoding="utf-8",
    )
    inc = REPO_ROOT / "deploy/unitree_rl_lab/include"
    comp = subprocess.run(
        [compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{inc}", str(cpp_src), "-o", str(cpp_bin)],
        capture_output=True,
        text=True,
    )
    assert comp.returncode == 0, comp.stderr
    run = subprocess.run([str(cpp_bin), str(in_bin), str(out_json)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    cpp_results = json.loads(out_json.read_text(encoding="utf-8"))
    for idx, (py_r, cpp_r) in enumerate(zip(py_results, cpp_results, strict=True)):
        assert cpp_r["ok"] == py_r.ok, idx
        assert cpp_r["finite_ok"] == py_r.finite_ok, idx
        assert cpp_r["safety_clamped"] == py_r.safety_clamped, idx
        assert cpp_r["empty_intersection_clamped"] == py_r.empty_intersection_clamped, idx
        assert cpp_r["empty_intersection_joint_mask"] == py_r.empty_intersection_joint_mask, idx
        assert (
            cpp_r["consecutive_empty_intersection_steps"]
            == py_r.consecutive_empty_intersection_steps
        ), idx
        assert cpp_r["fault_joint"] == py_r.fault_joint, idx
        assert float(np.max(np.abs(py_r.joint_pos_target_sdk - np.asarray(cpp_r["q"], dtype=np.float32)))) < 1e-6
        assert float(np.max(np.abs(py_r.estimated_torque_sdk - np.asarray(cpp_r["tau"], dtype=np.float32)))) < 1e-6
