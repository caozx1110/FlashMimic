"""Tests for checkpoint compatibility, actor-pack sanitization, EMA, and SWA."""

from __future__ import annotations

from pathlib import Path

import torch

from flashmimic.algorithms.actor_ema import average_actor_states_swa
from flashmimic.algorithms.actors import build_resrms_actor
from flashmimic.algorithms.checkpoint import (
    ACTOR_PACK_SCHEMA,
    export_actor_pack,
    load_actor_checkpoint,
)
from flashmimic.config import load_config


def _make_synthetic_actor_and_norm():
    torch.manual_seed(5)
    actor = build_resrms_actor(
        obs_dim=96,
        action_dim=12,
        device="cpu",
        goal_dim=32,
        hidden_dim=64,
        num_blocks=2,
        hyperspherical_norm=True,
    )
    actor.eval()
    obs_norm_sd = {
        "_mean": torch.randn(1, 96, dtype=torch.float32) * 0.2,
        "_std": torch.rand(1, 96, dtype=torch.float32) + 0.5,
        "count": torch.tensor(10000, dtype=torch.int64),
    }
    return actor, obs_norm_sd


def test_legacy_actor_pack_loading_and_sanitized_roundtrip(tmp_path: Path) -> None:
    actor, obs_norm_sd = _make_synthetic_actor_and_norm()
    base_cfg = load_config("configs/g1_default.yaml")
    base_cfg["training"]["log_dir"] = "/tmp/machine-local/runs/exp"
    base_cfg["env"]["commands"]["motion"]["params"]["motion_file"] = "/tmp/machine-local/manifest.json"
    base_cfg["env"]["scene"]["model_file"] = "sonic://scene_sonic.xml"

    legacy_pack_path = tmp_path / "legacy_pack.pt"
    torch.save(
        {
            "schema": "legacy.actor-pack.v1",
            "variant": "g1_default",
            "seed": 10,
            "method": "ema",
            "update_count": 190000,
            "actor_semantics": {
                "schema_version": 1,
                "kind": "custom",
                "builder": "legacy_pkg.supermimic_actor:build_resrms_actor",
                "kwargs": {
                    "goal_dim": 32,
                    "hidden_dim": 64,
                    "num_blocks": 2,
                    "hyperspherical_norm": True,
                },
                "obs_dim": 96,
                "action_dim": 12,
                "action_transform": "tanh",
            },
            "actor": actor.state_dict(),
            "obs_normalizer": obs_norm_sd,
            "portable_run_config": {"config": base_cfg},
        },
        legacy_pack_path,
    )

    restored = load_actor_checkpoint(legacy_pack_path, device="cpu")
    x = torch.randn(8, 96)
    with torch.inference_mode():
        norm_x = (x - obs_norm_sd["_mean"]) / (obs_norm_sd["_std"] + 1e-2)
        mean_ref, _ = actor.get_mean_and_std(norm_x, training=False)
        ref_act = torch.tanh(mean_ref)
    got_act = restored.deterministic_action(x)
    torch.testing.assert_close(got_act, ref_act, atol=1e-6, rtol=0.0)
    assert restored.config["env"]["scene"]["model_file"] == "flashmimic://scene_flashmimic.xml"

    # Export sanitized FlashMimic actor pack and verify paths stripped + bit-exact parity.
    clean_pack_path = tmp_path / "clean_pack.pt"
    info = export_actor_pack(legacy_pack_path, clean_pack_path, variant="flashmimic_g1_default")
    assert info["schema"] == ACTOR_PACK_SCHEMA
    raw_clean = torch.load(clean_pack_path, map_location="cpu", weights_only=False)
    assert raw_clean["schema"] == ACTOR_PACK_SCHEMA
    assert raw_clean["config"]["training"]["log_dir"] is None
    assert raw_clean["config"]["env"]["commands"]["motion"]["params"]["motion_file"] is None
    assert (
        raw_clean["actor_semantics"]["builder"]
        == "flashmimic.algorithms.actors:build_resrms_actor"
    )

    reloaded = load_actor_checkpoint(clean_pack_path, device="cpu")
    torch.testing.assert_close(reloaded.deterministic_action(x), ref_act, atol=0.0, rtol=0.0)


def test_full_learner_checkpoint_ema_loading_and_swa_average(tmp_path: Path) -> None:
    actor_raw, obs_norm_sd = _make_synthetic_actor_and_norm()
    actor_ema = build_resrms_actor(
        obs_dim=96,
        action_dim=12,
        device="cpu",
        goal_dim=32,
        hidden_dim=64,
        num_blocks=2,
        hyperspherical_norm=True,
    )
    with torch.no_grad():
        for p_ema, p_raw in zip(actor_ema.parameters(), actor_raw.parameters(), strict=True):
            p_ema.copy_(p_raw * 0.5)
    actor_ema.eval()

    ckpt_path = tmp_path / "model_190000.pt"
    torch.save(
        {
            "actor": actor_raw.state_dict(),
            "critic": {},
            "obs_normalizer": obs_norm_sd,
            "actor_semantics": {
                "builder": "flashmimic.algorithms.actors:build_resrms_actor",
                "kwargs": {
                    "goal_dim": 32,
                    "hidden_dim": 64,
                    "num_blocks": 2,
                    "hyperspherical_norm": True,
                },
                "obs_dim": 96,
                "action_dim": 12,
            },
            "actor_ema": {
                "half_lives": [8000.0],
                "states": [actor_ema.state_dict()],
            },
            "update_count": 190000,
        },
        ckpt_path,
    )

    restored_raw = load_actor_checkpoint(ckpt_path, device="cpu")
    restored_ema = load_actor_checkpoint(ckpt_path, device="cpu", ema_half_life=8000.0)
    x = torch.randn(4, 96)
    a_raw = restored_raw.deterministic_action(x)
    a_ema = restored_ema.deterministic_action(x)
    assert float((a_raw - a_ema).abs().max()) > 1e-3

    # Verify SWA arithmetic average across 3 states.
    sd1 = {"w": torch.tensor([1.0, 2.0]), "step": torch.tensor(10, dtype=torch.int64)}
    sd2 = {"w": torch.tensor([4.0, 5.0]), "step": torch.tensor(20, dtype=torch.int64)}
    sd3 = {"w": torch.tensor([7.0, 8.0]), "step": torch.tensor(30, dtype=torch.int64)}
    swa = average_actor_states_swa([sd1, sd2, sd3])
    torch.testing.assert_close(swa["w"], torch.tensor([4.0, 5.0]))
    assert int(swa["step"].item()) == 30
