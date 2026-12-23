"""Tests for strict canonical checkpoint loading, ONNX strict-load enforcement, EMA, and SWA."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest
import torch

from flashmimic.algorithms.actors import build_resrms_actor
from flashmimic.algorithms.checkpoint import ACTOR_PACK_SCHEMA, load_actor_checkpoint
from flashmimic.algorithms.flashsac_learner import SonicFlashSACLearner
from flashmimic.cli import evaluate as cli_eval
from flashmimic.cli import export as cli_export
from flashmimic.config import load_config
from flashmimic.engine.runner import build_swa_actor_state, save_run_artifacts, validate_training_config
from flashmimic.engine.schedule import ClockSnapshot
from flashmimic.robots import G1

REPO_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DIR = REPO_ROOT / "deploy"
if str(DEPLOY_DIR) not in sys.path:
    sys.path.insert(0, str(DEPLOY_DIR))


def _make_synthetic_actor_and_norm(
    *,
    obs_dim: int = G1.actor_dim,
    action_dim: int = G1.dof,
    goal_dim: int = G1.goal_dim,
    hidden_dim: int = 64,
    num_blocks: int = 2,
):
    torch.manual_seed(5)
    actor = build_resrms_actor(
        obs_dim=obs_dim,
        action_dim=action_dim,
        device="cpu",
        goal_dim=goal_dim,
        hidden_dim=hidden_dim,
        num_blocks=num_blocks,
        hyperspherical_norm=True,
    )
    actor.eval()
    obs_norm_sd = {
        "_mean": torch.randn(1, obs_dim, dtype=torch.float32) * 0.2,
        "_std": torch.rand(1, obs_dim, dtype=torch.float32) + 0.5,
        "count": torch.tensor(10000, dtype=torch.int64),
    }
    return actor, obs_norm_sd


def test_canonical_actor_pack_loading_and_strict_rejection_of_retired_identifiers(tmp_path: Path) -> None:
    actor, obs_norm_sd = _make_synthetic_actor_and_norm()
    base_cfg = load_config("configs/g1_default.yaml")
    base_cfg["algo"]["algo_params"]["actor_config"]["kwargs"].update(
        goal_dim=G1.goal_dim, hidden_dim=64, num_blocks=2, hyperspherical_norm=True
    )

    canonical_pack = {
        "schema": ACTOR_PACK_SCHEMA,
        "variant": "g1_default",
        "seed": 10,
        "method": "ema",
        "update_count": 190000,
        "actor_semantics": {
            "schema_version": 1,
            "kind": "custom",
            "builder": "flashmimic.algorithms.actors:build_resrms_actor",
            "kwargs": {
                "goal_dim": G1.goal_dim,
                "hidden_dim": 64,
                "num_blocks": 2,
                "hyperspherical_norm": True,
            },
            "obs_dim": G1.actor_dim,
            "action_dim": G1.dof,
            "action_transform": "tanh",
        },
        "actor": actor.state_dict(),
        "obs_normalizer": obs_norm_sd,
        "portable_run_config": {"config": base_cfg},
    }
    clean_path = tmp_path / "canonical_pack.pt"
    torch.save(canonical_pack, clean_path)

    restored = load_actor_checkpoint(clean_path, device="cpu")
    x = torch.randn(8, G1.actor_dim)
    with torch.inference_mode():
        norm_x = (x - obs_norm_sd["_mean"]) / (obs_norm_sd["_std"] + 1e-2)
        mean_ref, _ = actor.get_mean_and_std(norm_x, training=False)
        ref_act = torch.tanh(mean_ref)
    torch.testing.assert_close(restored.deterministic_action(x), ref_act, atol=1e-6, rtol=0.0)
    assert restored.config["env"]["scene"]["model_file"] == "flashmimic://scene_flashmimic.xml"

    # Retired builder names must fail loudly (zero alias remapping).
    for retired_builder in (
        "legacy_pkg.supermimic_actor:build_resrms_actor",
        ("flashmimic_" + "v2") + ".actors:build_resrms_actor",
        "build_resrms_actor",
    ):
        bad_pack = dict(canonical_pack)
        bad_pack["actor_semantics"] = {**canonical_pack["actor_semantics"], "builder": retired_builder}
        bad_path = tmp_path / "retired_builder.pt"
        torch.save(bad_pack, bad_path)
        with pytest.raises(ValueError, match="Unsupported actor builder"):
            load_actor_checkpoint(bad_path, device="cpu")

    # Retired scene URI in embedded config must fail loudly.
    bad_uri_cfg = load_config("configs/g1_default.yaml")
    bad_uri_cfg["algo"]["algo_params"]["actor_config"]["kwargs"].update(
        goal_dim=G1.goal_dim, hidden_dim=64, num_blocks=2, hyperspherical_norm=True
    )
    bad_uri_cfg["env"]["scene"]["model_file"] = "sonic://scene_sonic.xml"
    bad_uri_pack = {**canonical_pack, "portable_run_config": {"config": bad_uri_cfg}}
    bad_uri_path = tmp_path / "retired_uri.pt"
    torch.save(bad_uri_pack, bad_uri_path)
    with pytest.raises(ValueError, match="Unsupported env.scene.model_file URI"):
        load_actor_checkpoint(bad_uri_path, device="cpu")

    # Missing config must fail loudly instead of silently falling back to default G1.
    no_cfg_pack = {k: v for k, v in canonical_pack.items() if k != "portable_run_config"}
    no_cfg_path = tmp_path / "missing_config.pt"
    torch.save(no_cfg_pack, no_cfg_path)
    with pytest.raises(ValueError, match="has no embedded or sibling config"):
        load_actor_checkpoint(no_cfg_path, device="cpu")


def test_checkpoint_and_onnx_reject_block_count_mismatch_strictly(tmp_path: Path) -> None:
    """Loading or exporting a 3-block G1 actor against a 1-block declared config must fail strictly."""
    import export_onnx as exporter

    actor_3blk, obs_norm_sd = _make_synthetic_actor_and_norm(
        obs_dim=G1.actor_dim, action_dim=G1.dof, goal_dim=G1.goal_dim, num_blocks=3
    )
    cfg_1blk = load_config("configs/g1_default.yaml")
    cfg_1blk["algo"]["algo_params"]["actor_config"]["kwargs"].update(
        goal_dim=G1.goal_dim, hidden_dim=64, num_blocks=1, hyperspherical_norm=True
    )
    bad_semantics = {
        "schema_version": 1,
        "kind": "custom",
        "builder": "flashmimic.algorithms.actors:build_resrms_actor",
        "kwargs": {
            "goal_dim": G1.goal_dim,
            "hidden_dim": 64,
            "num_blocks": 1,
            "hyperspherical_norm": True,
        },
        "obs_dim": G1.actor_dim,
        "action_dim": G1.dof,
    }
    mismatch_ckpt = tmp_path / "mismatch_3blk_vs_1blk.pt"
    torch.save(
        {
            "schema": ACTOR_PACK_SCHEMA,
            "actor": actor_3blk.state_dict(),
            "obs_normalizer": obs_norm_sd,
            "actor_semantics": bad_semantics,
            "portable_run_config": {"config": cfg_1blk},
        },
        mismatch_ckpt,
    )

    with pytest.raises(RuntimeError, match="Unexpected key|Error\\(s\\) in loading state_dict"):
        load_actor_checkpoint(mismatch_ckpt, device="cpu")

    run_cfg_path = tmp_path / "run_cfg_1blk.json"
    run_cfg_path.write_text(json.dumps({"config": cfg_1blk}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Unexpected key|Error\\(s\\) in loading state_dict"):
        exporter.load_actor_and_config(
            mismatch_ckpt,
            run_cfg_path,
            ema_half_life=None,
        )

    # Also reject config vs actor_semantics disagreement (e.g. semantics=3 blocks, config=1 block).
    conflict_semantics = {
        **bad_semantics,
        "kwargs": {**bad_semantics["kwargs"], "num_blocks": 3},
    }
    conflict_ckpt = tmp_path / "conflict_semantics_vs_cfg.pt"
    torch.save(
        {
            "schema": ACTOR_PACK_SCHEMA,
            "actor": actor_3blk.state_dict(),
            "obs_normalizer": obs_norm_sd,
            "actor_semantics": conflict_semantics,
            "portable_run_config": {"config": cfg_1blk},
        },
        conflict_ckpt,
    )
    with pytest.raises(ValueError, match="disagrees with config"):
        load_actor_checkpoint(conflict_ckpt, device="cpu")
    with pytest.raises(ValueError, match="disagrees with config"):
        exporter.load_actor_and_config(
            conflict_ckpt,
            run_cfg_path,
            ema_half_life=None,
        )


def test_full_learner_checkpoint_ema_loading_and_swa_average(tmp_path: Path) -> None:
    actor_raw, obs_norm_sd = _make_synthetic_actor_and_norm()
    actor_ema = build_resrms_actor(
        obs_dim=G1.actor_dim,
        action_dim=G1.dof,
        device="cpu",
        goal_dim=G1.goal_dim,
        hidden_dim=64,
        num_blocks=2,
        hyperspherical_norm=True,
    )
    with torch.no_grad():
        for p_ema, p_raw in zip(actor_ema.parameters(), actor_raw.parameters(), strict=True):
            p_ema.copy_(p_raw * 0.5)
    actor_ema.eval()

    cfg = load_config("configs/g1_default.yaml")
    cfg["algo"]["algo_params"]["actor_config"]["kwargs"].update(
        goal_dim=G1.goal_dim, hidden_dim=64, num_blocks=2, hyperspherical_norm=True
    )

    ckpt_path = tmp_path / "model_190000.pt"
    torch.save(
        {
            "actor": actor_raw.state_dict(),
            "critic": {},
            "obs_normalizer": obs_norm_sd,
            "actor_semantics": {
                "builder": "flashmimic.algorithms.actors:build_resrms_actor",
                "kwargs": {
                    "goal_dim": G1.goal_dim,
                    "hidden_dim": 64,
                    "num_blocks": 2,
                    "hyperspherical_norm": True,
                },
                "obs_dim": G1.actor_dim,
                "action_dim": G1.dof,
            },
            "actor_ema": {
                "half_lives": [8000.0],
                "states": [actor_ema.state_dict()],
            },
            "portable_run_config": {"config": cfg},
            "update_count": 190000,
        },
        ckpt_path,
    )

    restored_raw = load_actor_checkpoint(ckpt_path, device="cpu")
    restored_ema = load_actor_checkpoint(ckpt_path, device="cpu", ema_half_life=8000.0)
    x = torch.randn(4, G1.actor_dim)
    a_raw = restored_raw.deterministic_action(x)
    a_ema = restored_ema.deterministic_action(x)
    assert float((a_raw - a_ema).abs().max()) > 1e-3

    # Verify production FP64 SWA arithmetic average across 3 states.
    sd1 = {"w": torch.tensor([1.0, 2.0]), "tag": torch.tensor(10, dtype=torch.int64)}
    sd2 = {"w": torch.tensor([4.0, 5.0]), "tag": torch.tensor(10, dtype=torch.int64)}
    sd3 = {"w": torch.tensor([7.0, 8.0]), "tag": torch.tensor(10, dtype=torch.int64)}
    swa, _ = build_swa_actor_state([sd1, sd2, sd3], reproject_unit_linear=False)
    torch.testing.assert_close(swa["w"], torch.tensor([4.0, 5.0]))
    assert int(swa["tag"].item()) == 10


def test_checkpoint_and_onnx_unified_strict_metadata_and_normalizer_validation(tmp_path: Path) -> None:
    """Portable and full checkpoints must reject omitted defaults, cross-robot labels, legacy URIs, and 1-elem norms."""
    import export_onnx as exporter

    actor_3blk, obs_norm_sd = _make_synthetic_actor_and_norm(
        obs_dim=G1.actor_dim, action_dim=G1.dof, goal_dim=G1.goal_dim, hidden_dim=64, num_blocks=3
    )

    # 1. Omitted num_blocks in actor_semantics (effective default=3) vs config num_blocks=1 MUST fail in both!
    cfg_1blk = load_config("configs/g1_default.yaml")
    cfg_1blk["algo"]["algo_params"]["actor_config"]["kwargs"].update(
        goal_dim=G1.goal_dim, hidden_dim=64, num_blocks=1, hyperspherical_norm=True
    )
    omitted_sem = {
        "schema_version": 1,
        "kind": "custom",
        "builder": "flashmimic.algorithms.actors:build_resrms_actor",
        "kwargs": {"goal_dim": G1.goal_dim, "hidden_dim": 64, "hyperspherical_norm": True},
        "obs_dim": G1.actor_dim,
        "action_dim": G1.dof,
    }
    omitted_ckpt = tmp_path / "omitted_num_blocks.pt"
    torch.save(
        {
            "schema": ACTOR_PACK_SCHEMA,
            "actor": actor_3blk.state_dict(),
            "obs_normalizer": obs_norm_sd,
            "actor_semantics": omitted_sem,
            "portable_run_config": {"config": cfg_1blk},
        },
        omitted_ckpt,
    )
    with pytest.raises(ValueError, match="num_blocks"):
        load_actor_checkpoint(omitted_ckpt, device="cpu")
    with pytest.raises(ValueError, match="num_blocks"):
        exporter.load_actor_and_config(omitted_ckpt, None)

    # 2. G1 actor weights labeled with T800 config MUST fail in both!
    t800_cfg = load_config("configs/t800_default.yaml")
    t800_cfg["algo"]["algo_params"]["actor_config"]["kwargs"].update(hidden_dim=64, num_blocks=3)
    good_g1_sem = {
        "schema_version": 1,
        "kind": "custom",
        "builder": "flashmimic.algorithms.actors:build_resrms_actor",
        "kwargs": {
            "goal_dim": G1.goal_dim,
            "hidden_dim": 64,
            "num_blocks": 3,
            "hyperspherical_norm": True,
        },
        "obs_dim": G1.actor_dim,
        "action_dim": G1.dof,
    }
    t800_labeled_ckpt = tmp_path / "g1_labeled_t800.pt"
    torch.save(
        {
            "schema": ACTOR_PACK_SCHEMA,
            "actor": actor_3blk.state_dict(),
            "obs_normalizer": obs_norm_sd,
            "actor_semantics": good_g1_sem,
            "portable_run_config": {"config": t800_cfg},
        },
        t800_labeled_ckpt,
    )
    with pytest.raises(ValueError, match="obs_dim|engineai_t800_25dof"):
        load_actor_checkpoint(t800_labeled_ckpt, device="cpu")
    with pytest.raises(ValueError, match="obs_dim|engineai_t800_25dof"):
        exporter.load_actor_and_config(t800_labeled_ckpt, None)

    # 3. Retired scene URI in portable pack MUST fail in ONNX exporter too!
    bad_uri_cfg = load_config("configs/g1_default.yaml")
    bad_uri_cfg["algo"]["algo_params"]["actor_config"]["kwargs"].update(
        goal_dim=G1.goal_dim, hidden_dim=64, num_blocks=3, hyperspherical_norm=True
    )
    bad_uri_cfg["env"]["scene"]["model_file"] = "sonic://scene_sonic.xml"
    bad_uri_ckpt = tmp_path / "portable_legacy_uri.pt"
    torch.save(
        {
            "schema": ACTOR_PACK_SCHEMA,
            "actor": actor_3blk.state_dict(),
            "obs_normalizer": obs_norm_sd,
            "actor_semantics": good_g1_sem,
            "portable_run_config": {"config": bad_uri_cfg},
        },
        bad_uri_ckpt,
    )
    with pytest.raises(ValueError, match="Unsupported env.scene.model_file URI"):
        exporter.load_actor_and_config(bad_uri_ckpt, None)

    # 4. Single-element broadcast normalizer MUST fail in both checkpoint loader and ONNX exporter!
    good_g1_cfg = load_config("configs/g1_default.yaml")
    good_g1_cfg["algo"]["algo_params"]["actor_config"]["kwargs"].update(
        goal_dim=G1.goal_dim, hidden_dim=64, num_blocks=3, hyperspherical_norm=True
    )
    for bad_shape in ((1,), (1, 1)):
        bad_norm_ckpt = tmp_path / f"bad_norm_{len(bad_shape)}d.pt"
        torch.save(
            {
                "schema": ACTOR_PACK_SCHEMA,
                "actor": actor_3blk.state_dict(),
                "obs_normalizer": {
                    "_mean": torch.zeros(bad_shape, dtype=torch.float32),
                    "_std": torch.ones(bad_shape, dtype=torch.float32),
                },
                "actor_semantics": good_g1_sem,
                "portable_run_config": {"config": good_g1_cfg},
            },
            bad_norm_ckpt,
        )
        with pytest.raises(ValueError, match="obs_normalizer._mean must have shape"):
            load_actor_checkpoint(bad_norm_ckpt, device="cpu")
        with pytest.raises(ValueError, match="obs_normalizer._mean must have shape"):
            exporter.load_actor_and_config(bad_norm_ckpt, None)

    # 5. Outer wrapper / portable robot tampering, contradictory task_name, retired embedded fields,
    #    embedded nested storage conflict, and empty {"env": {}} MUST all fail in both loaders!
    bad_embedded_cases = []

    # 5a. Portable pack outer robot = engineai_t800_25dof on G1 weights/config
    bad_embedded_cases.append(
        (
            "outer_pack_robot_t800",
            {
                "schema": ACTOR_PACK_SCHEMA,
                "robot": "engineai_t800_25dof",
                "actor": actor_3blk.state_dict(),
                "obs_normalizer": obs_norm_sd,
                "actor_semantics": good_g1_sem,
                "portable_run_config": {"robot": "engineai_t800_25dof", "config": good_g1_cfg},
            },
            "Conflicting robot/task declarations",
        )
    )

    # 5b. Contradictory training.task_name = FlashMimicDirectT800Tracking on G1
    t800_task_cfg = json.loads(json.dumps(good_g1_cfg))
    t800_task_cfg["training"]["task_name"] = "FlashMimicDirectT800Tracking"
    bad_embedded_cases.append(
        (
            "t800_task_on_g1",
            {
                "schema": ACTOR_PACK_SCHEMA,
                "actor": actor_3blk.state_dict(),
                "obs_normalizer": obs_norm_sd,
                "actor_semantics": good_g1_sem,
                "portable_run_config": {"config": t800_task_cfg},
            },
            "Conflicting robot/task declarations",
        )
    )

    # 5c. Retired training.trace_output_dir inside embedded portable config
    trace_cfg = json.loads(json.dumps(good_g1_cfg))
    trace_cfg["training"]["trace_output_dir"] = None
    bad_embedded_cases.append(
        (
            "embedded_trace_output_dir",
            {
                "schema": ACTOR_PACK_SCHEMA,
                "actor": actor_3blk.state_dict(),
                "obs_normalizer": obs_norm_sd,
                "actor_semantics": good_g1_sem,
                "portable_run_config": {"config": trace_cfg},
            },
            "trace_output_dir",
        )
    )

    # 5d. Unknown training field inside embedded portable config
    unk_cfg = json.loads(json.dumps(good_g1_cfg))
    unk_cfg["training"]["bogus_knob"] = True
    bad_embedded_cases.append(
        (
            "embedded_unknown_training_key",
            {
                "schema": ACTOR_PACK_SCHEMA,
                "actor": actor_3blk.state_dict(),
                "obs_normalizer": obs_norm_sd,
                "actor_semantics": good_g1_sem,
                "portable_run_config": {"config": unk_cfg},
            },
            "bogus_knob",
        )
    )

    # 5e. Conflicting nested CUDA vs cpu_pinned storage inside embedded portable config
    stor_cfg = json.loads(json.dumps(good_g1_cfg))
    stor_cfg["flashmimic"]["motion_table_storage"] = "cpu_pinned"
    stor_cfg["env"]["commands"]["motion"]["params"]["motion_table_storage"] = "cuda"
    bad_embedded_cases.append(
        (
            "embedded_storage_conflict",
            {
                "schema": ACTOR_PACK_SCHEMA,
                "actor": actor_3blk.state_dict(),
                "obs_normalizer": obs_norm_sd,
                "actor_semantics": good_g1_sem,
                "portable_run_config": {"config": stor_cfg},
            },
            "Conflicting motion_table_storage",
        )
    )

    # 5f. Empty {"env": {}} embedded config
    bad_embedded_cases.append(
        (
            "embedded_empty_env",
            {
                "schema": ACTOR_PACK_SCHEMA,
                "actor": actor_3blk.state_dict(),
                "obs_normalizer": obs_norm_sd,
                "actor_semantics": good_g1_sem,
                "portable_run_config": {"config": {"env": {}}},
            },
            "identifiable robot|missing required",
        )
    )

    for label, payload, msg_re in bad_embedded_cases:
        p = tmp_path / f"{label}.pt"
        torch.save(payload, p)
        with pytest.raises(ValueError, match=msg_re):
            load_actor_checkpoint(p, device="cpu")
        with pytest.raises(ValueError, match=msg_re):
            exporter.load_actor_and_config(p, None)

    # 6. Sibling config.json with outer robot="engineai_t800_25dof" OR empty {"env": {}} MUST fail in both loaders!
    sib_dir_robot = tmp_path / "sib_tampered_robot"
    sib_dir_robot.mkdir()
    sib_ckpt = sib_dir_robot / "final.pt"
    torch.save(
        {
            "actor": actor_3blk.state_dict(),
            "critic": {},
            "obs_normalizer": obs_norm_sd,
            "actor_semantics": good_g1_sem,
        },
        sib_ckpt,
    )
    (sib_dir_robot / "config.json").write_text(
        json.dumps({"schema": "flashmimic.run-config", "robot": "engineai_t800_25dof", "config": good_g1_cfg}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Conflicting robot/task declarations"):
        load_actor_checkpoint(sib_ckpt, device="cpu")
    with pytest.raises(ValueError, match="Conflicting robot/task declarations"):
        exporter.load_actor_and_config(sib_ckpt, None)

    sib_dir_empty = tmp_path / "sib_empty_env"
    sib_dir_empty.mkdir()
    sib_empty_ckpt = sib_dir_empty / "final.pt"
    torch.save(
        {
            "actor": actor_3blk.state_dict(),
            "critic": {},
            "obs_normalizer": obs_norm_sd,
            "actor_semantics": good_g1_sem,
        },
        sib_empty_ckpt,
    )
    (sib_dir_empty / "config.json").write_text(json.dumps({"env": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="identifiable robot|missing required"):
        load_actor_checkpoint(sib_empty_ckpt, device="cpu")
    with pytest.raises(ValueError, match="identifiable robot|missing required"):
        exporter.load_actor_and_config(sib_empty_ckpt, None)

    # 7. Valid primary `config` paired with ANY defective `portable_run_config.config`
    #    (plus malformed primary `config` missing 'env' paired with valid portable) MUST fail in both loaders!
    def _mut_portable(fn):
        c = json.loads(json.dumps(good_g1_cfg))
        fn(c)
        return c

    dual_cases = [
        (
            "dual_portable_robot_t800",
            good_g1_cfg,
            _mut_portable(lambda c: c["flashmimic"].__setitem__("robot", "engineai_t800_25dof")),
            "Conflicting robot/task declarations",
        ),
        (
            "dual_portable_task_t800",
            good_g1_cfg,
            _mut_portable(lambda c: c["training"].__setitem__("task_name", "FlashMimicDirectT800Tracking")),
            "Conflicting robot/task declarations",
        ),
        (
            "dual_portable_trace_dir",
            good_g1_cfg,
            _mut_portable(lambda c: c["training"].__setitem__("trace_output_dir", None)),
            "trace_output_dir",
        ),
        (
            "dual_portable_unknown_training_key",
            good_g1_cfg,
            _mut_portable(lambda c: c["training"].__setitem__("unknown_training_key", True)),
            "unknown_training_key",
        ),
        (
            "dual_portable_storage_conflict",
            good_g1_cfg,
            _mut_portable(
                lambda c: (
                    c["flashmimic"].__setitem__("motion_table_storage", "cpu_pinned"),
                    c["env"]["commands"]["motion"]["params"].__setitem__("motion_table_storage", "cuda"),
                )
            ),
            "Conflicting motion_table_storage",
        ),
        (
            "dual_portable_empty_env",
            good_g1_cfg,
            {"env": {}},
            "identifiable robot|missing required",
        ),
        (
            "dual_malformed_primary_missing_env",
            {"algo": {"obs_normalization": True}},
            good_g1_cfg,
            "malformed embedded 'config'",
        ),
    ]
    explicit_valid_cfg_path = tmp_path / "explicit_valid_config.json"
    explicit_valid_cfg_path.write_text(
        json.dumps({"schema": "flashmimic.run-config", "robot": "g1_29dof", "config": good_g1_cfg}),
        encoding="utf-8",
    )

    for label, prim_cfg, port_cfg, msg_re in dual_cases:
        dp = tmp_path / f"{label}.pt"
        torch.save(
            {
                "schema": ACTOR_PACK_SCHEMA,
                "robot": "g1_29dof",
                "actor": actor_3blk.state_dict(),
                "obs_normalizer": obs_norm_sd,
                "actor_semantics": good_g1_sem,
                "config": prim_cfg,
                "portable_run_config": {"robot": "g1_29dof", "config": port_cfg},
            },
            dp,
        )
        with pytest.raises(ValueError, match=msg_re):
            load_actor_checkpoint(dp, device="cpu")
        with pytest.raises(ValueError, match=msg_re):
            exporter.load_actor_and_config(dp, None)
        # Supplying a valid explicit config_path must STILL reject every defective embedded copy.
        with pytest.raises(ValueError, match=msg_re):
            load_actor_checkpoint(dp, config_path=explicit_valid_cfg_path, device="cpu")
        with pytest.raises(ValueError, match=msg_re):
            exporter.load_actor_and_config(dp, explicit_valid_cfg_path)

    # 8. Valid checkpoint with NO embedded configs still loads cleanly with an explicit config_path,
    #    while a valid G1 embedded pack rejects a conflicting T800 explicit config_path.
    no_embedded_dir = tmp_path / "no_embedded_only"
    no_embedded_dir.mkdir()
    no_embedded_ckpt = no_embedded_dir / "full_weights_only.pt"
    torch.save(
        {
            "actor": actor_3blk.state_dict(),
            "obs_normalizer": obs_norm_sd,
            "actor_semantics": good_g1_sem,
        },
        no_embedded_ckpt,
    )
    restored_no_emb = load_actor_checkpoint(
        no_embedded_ckpt, config_path=explicit_valid_cfg_path, device="cpu"
    )
    assert restored_no_emb.config["flashmimic"]["robot"] == "g1_29dof"
    exp_actor, _, _, _ = exporter.load_actor_and_config(no_embedded_ckpt, explicit_valid_cfg_path)
    assert exp_actor is not None

    valid_dual_ckpt = tmp_path / "valid_dual_g1.pt"
    torch.save(
        {
            "schema": ACTOR_PACK_SCHEMA,
            "robot": "g1_29dof",
            "actor": actor_3blk.state_dict(),
            "obs_normalizer": obs_norm_sd,
            "actor_semantics": good_g1_sem,
            "config": good_g1_cfg,
            "portable_run_config": {"robot": "g1_29dof", "config": good_g1_cfg},
        },
        valid_dual_ckpt,
    )
    explicit_t800_cfg_path = tmp_path / "explicit_t800_config.json"
    explicit_t800_cfg_path.write_text(
        json.dumps(
            {
                "schema": "flashmimic.run-config",
                "robot": "engineai_t800_25dof",
                "config": load_config("configs/t800_default.yaml"),
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Conflicting robot/task declarations"):
        load_actor_checkpoint(valid_dual_ckpt, config_path=explicit_t800_cfg_path, device="cpu")
    with pytest.raises(ValueError, match="Conflicting robot/task declarations"):
        exporter.load_actor_and_config(valid_dual_ckpt, explicit_t800_cfg_path)

    # 9. Swapped actuator order and altered per-joint action scale in EITHER portable OR primary
    #    config MUST be rejected both without and with an explicit valid config_path, and
    #    export_onnx MUST refuse mismatched per-joint scales even when both copies agree.
    def _swap_hip_order(c: dict) -> None:
        names = list(c["env"]["actions"]["joint_pos"]["actuator_names"])
        names[0], names[1] = names[1], names[0]
        c["env"]["actions"]["joint_pos"]["actuator_names"] = names

    def _double_hip_pitch_scale(c: dict) -> None:
        sc = dict(c["env"]["actions"]["joint_pos"]["scale"])
        sc["left_hip_pitch_joint"] = float(sc["left_hip_pitch_joint"]) * 2.0
        c["env"]["actions"]["joint_pos"]["scale"] = sc

    action_contract_cases = [
        ("swap_order_portable", good_g1_cfg, _mut_portable(_swap_hip_order), "canonical joint order"),
        ("swap_order_primary", _mut_portable(_swap_hip_order), good_g1_cfg, "canonical joint order"),
        ("double_scale_portable", good_g1_cfg, _mut_portable(_double_hip_pitch_scale), "left_hip_pitch_joint"),
        ("double_scale_primary", _mut_portable(_double_hip_pitch_scale), good_g1_cfg, "left_hip_pitch_joint"),
    ]
    for label, prim_cfg, port_cfg, msg_re in action_contract_cases:
        ap_pt = tmp_path / f"{label}.pt"
        torch.save(
            {
                "schema": ACTOR_PACK_SCHEMA,
                "robot": "g1_29dof",
                "actor": actor_3blk.state_dict(),
                "obs_normalizer": obs_norm_sd,
                "actor_semantics": good_g1_sem,
                "config": prim_cfg,
                "portable_run_config": {"robot": "g1_29dof", "config": port_cfg},
            },
            ap_pt,
        )
        for cfg_arg in (None, explicit_valid_cfg_path):
            with pytest.raises(ValueError, match=msg_re):
                load_actor_checkpoint(ap_pt, config_path=cfg_arg, device="cpu")
            with pytest.raises(ValueError, match=msg_re):
                exporter.load_actor_and_config(ap_pt, cfg_arg)

    # Even if BOTH copies share a doubled per-joint scale, explicit canonical config_path and
    # G1 ONNX export must both reject the scale mismatch (never silently emit canonical 0.35066).
    both_scaled_cfg = _mut_portable(_double_hip_pitch_scale)
    both_scaled_pt = tmp_path / "both_doubled_scale.pt"
    torch.save(
        {
            "schema": ACTOR_PACK_SCHEMA,
            "robot": "g1_29dof",
            "actor": actor_3blk.state_dict(),
            "obs_normalizer": obs_norm_sd,
            "actor_semantics": good_g1_sem,
            "config": both_scaled_cfg,
            "portable_run_config": {"robot": "g1_29dof", "config": both_scaled_cfg},
        },
        both_scaled_pt,
    )
    with pytest.raises(ValueError, match="left_hip_pitch_joint"):
        load_actor_checkpoint(both_scaled_pt, config_path=explicit_valid_cfg_path, device="cpu")
    with pytest.raises(ValueError, match="canonical G1 scale"):
        exporter.load_actor_and_config(both_scaled_pt, None)
    with pytest.raises(ValueError, match="left_hip_pitch_joint"):
        exporter.load_actor_and_config(both_scaled_pt, explicit_valid_cfg_path)


def test_full_learner_checkpoint_save_reload_eval_and_export_end_to_end(tmp_path: Path) -> None:
    """Save full SonicFlashSACLearner state + sanitized sibling config.json -> reload in eval & export."""
    cfg = load_config("configs/g1_default.yaml")
    cfg["algo"]["num_envs"] = 4
    cfg["algo"]["batch_size"] = 4
    cfg["algo"]["replay_buffer_n"] = 16
    cfg["algo"]["learning_starts"] = 1
    cfg["algo"]["algo_params"]["actor_config"]["kwargs"].update(
        goal_dim=G1.goal_dim, hidden_dim=64, num_blocks=1, hyperspherical_norm=True
    )
    cfg["training"]["log_dir"] = str(tmp_path / "run_out")
    resolved = validate_training_config(
        cfg,
        progress_clock="updates",
        allow_uniform_fallback=True,
        require_runnable=True,
        verify_paths=False,
    )

    torch.manual_seed(23)
    learner = SonicFlashSACLearner(
        obs_dim=G1.actor_dim,
        action_dim=G1.dof,
        critic_obs_dim=16,
        device="cpu",
        use_amp=False,
        use_compile=False,
        obs_normalization=True,
        actor_config=cfg["algo"]["algo_params"]["actor_config"],
        actor_ema_half_lives=[8000.0],
        critic_hidden_dim=64,
        critic_num_blocks=1,
    )
    snap = ClockSnapshot(
        progress_clock="updates",
        progress=1.0,
        env_steps=2,
        critic_updates=4,
        actor_updates=4,
        total_env_steps=2,
        total_critic_updates=4,
        total_actor_updates=4,
        prefill_steps=0,
        graph_warmup_steps=0,
        total_collection_calls=2,
        pure_train_elapsed_s=1.0,
    )
    run_out = tmp_path / "run_out"
    saved = save_run_artifacts(
        run_out,
        resolved,
        snap,
        learner=learner,
        swa_actor_states=[{k: v.detach().cpu().clone() for k, v in learner.actor.state_dict().items()}],
    )
    final_pt = Path(saved["final_checkpoint"])
    sibling_cfg = Path(saved["run_config"])
    assert final_pt.is_file() and sibling_cfg.is_file()

    # Sibling config.json must not emit retired keys outside ALLOWED_TRAINING_KEYS.
    cfg_doc = json.loads(sibling_cfg.read_text(encoding="utf-8"))
    assert "trace_output_dir" not in cfg_doc["config"]["training"]
    assert "nan_guard" not in cfg_doc["config"]["training"]

    # Reload full final.pt via sibling config.json (exact flashmimic-eval & flashmimic-export path).
    restored = load_actor_checkpoint(final_pt, device="cpu")
    assert restored.metadata["source_kind"] == "full_learner_checkpoint"
    assert restored.deterministic_action(torch.zeros((2, G1.actor_dim))).shape == (2, G1.dof)

    # flashmimic-eval CLI parser + config/checkpoint reload succeeds without unknown-field error.
    eval_args = cli_eval.build_parser().parse_args(
        [
            "--checkpoint",
            str(final_pt),
            "--manifest",
            str(tmp_path / "dummy_manifest.json"),
            "--output-dir",
            str(tmp_path / "eval_out"),
        ]
    )
    reloaded_for_eval = load_actor_checkpoint(eval_args.checkpoint, config_path=eval_args.config, device="cpu")
    assert reloaded_for_eval.config["training"]["log_dir"] is None

    # flashmimic-export CLI reloads full final.pt via sibling config.json and passes Gate 1.
    bundle_dir = tmp_path / "export_full_bundle"
    rc = cli_export.main(
        ["--checkpoint", str(final_pt), "--output-dir", str(bundle_dir), "--verify-samples", "4"]
    )
    assert rc == 0
    rep = json.loads((bundle_dir / "export_report.json").read_text(encoding="utf-8"))
    assert rep["gate1_policy_random"]["gate1_random_pass"] is True
    assert rep["gate1_decoder_random"]["gate1_random_pass"] is True
