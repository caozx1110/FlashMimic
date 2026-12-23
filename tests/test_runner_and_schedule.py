"""0-GPU CPU regression tests for flashmimic.engine.schedule & flashmimic.engine.runner."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import types
import warnings

import numpy as np
import pytest
import torch
import torch.nn as nn
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from flashmimic.engine.algo import FlashSAC, make_learner  # noqa: E402
from flashmimic.engine.motion import (  # noqa: E402
    FlatTerrainMixedSampling,
    PrototypeCriticalSampling,
    Sampling,
    SourceBalancedCriticalSampling,
    WIDTH,
)
from flashmimic.engine.runner import (  # noqa: E402
    AssetSpec,
    TrainingRunner,
    build_direct_world_factory,
    build_native_world_factory,
    build_swa_actor_state,
    check_runnable_completeness,
    load_training_config,
    merge_overlay,
    run_training,
    validate_core_index_file,
    validate_training_config,
)
from flashmimic.engine.schedule import (  # noqa: E402
    TrainingScheduleConfig,
    CurriculumScheduler,
    eval_piecewise_knots,
    eval_sampler_probs,
)
from flashmimic.robots import G1, T800  # noqa: E402

ANNEAL_FLAT_KNOTS = (
    (0.0, 0.15),
    (0.06, 0.15),
    (0.20, 0.30),
    (0.60, 0.30),
    (0.85, 0.08),
    (1.0, 0.08),
)


def _write_core_index(tmp_path: Path, n_clips: int = 8) -> tuple[Path, str]:
    doc = {"eligible": list(range(100, 100 + n_clips)), "core": [100, 102, 104, 106]}
    raw = json.dumps(doc).encode("utf-8")
    p = tmp_path / "core_index.json"
    p.write_bytes(raw)
    return p, hashlib.sha256(raw).hexdigest()


def _minimal_base_cfg(robot: str = "g1_29dof") -> dict:
    spec = T800 if "t800" in robot else G1
    return {
        "training": {"use_amp": True},
        "algo": {
            "seed": 42,
            "num_envs": 1024,
            "batch_size": 2048,
            "replay_buffer_n": 64,
            "learning_starts": 4,
            "max_iterations": 1000,
            "gamma": 0.96,
            "tau": 0.02,
            "actor_lr": 3.0e-4,
            "critic_lr": 3.0e-4,
            "critic_hidden_dim": 2048,
            "num_atoms": 201,
            "obs_normalization": True,
            "algo_params": {
                "n_step": 3,
                "actor_update_every": 1,
                "reward_denominator_fixed": 1.58,
                "gamma_ramp": {"start_iteration": 500, "end_iteration": 1000, "final_gamma": 0.96},
                "temp_target_entropy_anneal": {"start": 300, "end": 900, "final_sigma": 0.12},
                "c51_per": {
                    "enabled": True,
                    "alpha": 0.60,
                    "alpha_start": 0.25,
                    "alpha_anneal_steps": 350,
                    "beta_start": 0.40,
                    "beta_end": 1.00,
                    "beta_anneal_steps": 1000,
                },
                "vector_c51": {
                    "num_channels": 4,
                    "entropy_channel_weights": [0.0, 1.0, 0.0, 0.0],
                    "channel_v_bounds": [[-5, 10], [-12, 12], [-8, 6], [-10, 6]],
                },
                "actor_config": {
                    "builder": "flashmimic.algorithms.actors:build_resrms_actor",
                    "kwargs": {"goal_dim": spec.goal_dim, "hyperspherical_norm": True},
                },
                "replay_batch_transform": {
                    "builder": "flashmimic.algorithms.mirror:ReplayMirrorTransform",
                    "kwargs": {
                        "probability": 0.5,
                        "actor_terms": [
                            ["sonic_base_ang_vel", 10],
                            ["sonic_joint_pos_rel", 10],
                            ["sonic_joint_vel_rel", 10],
                            ["sonic_last_action", 10],
                            ["sonic_projected_gravity", 10],
                            ["supermimic_root_relative_rotation", 10],
                            ["supermimic_reference_joint_pos", 1],
                            ["supermimic_goal", 1],
                        ],
                        "critic_terms": [
                            ["supermimic_goal", 1],
                            ["motion_anchor_pos_b", 1],
                            ["motion_anchor_ori_b", 1],
                            ["robot_body_pos_b", 1],
                            ["robot_body_ori_b", 1],
                            ["sonic_base_lin_vel", 10],
                            ["sonic_base_ang_vel", 10],
                            ["sonic_joint_pos_rel", 10],
                            ["sonic_joint_vel_rel", 10],
                            ["sonic_last_action", 10],
                            ["sonic_projected_gravity", 10],
                            ["motion_anchor_displacement_error", 1],
                            ["robot_body_support", 4],
                        ],
                        "joint_names": list(spec.policy),
                        "body_names": list(spec.bodies),
                        "future_frames": 10,
                        "support_body_names": list(spec.bodies[:18]),
                        "support_include_log_force": True,
                        "seed": 147009,
                    },
                },
                "residual_action_acc_ramp": {
                    "start": 750,
                    "end": 1000,
                    "terms": {"residual_action_acc_l2": {"initial": 0.0, "final": -0.025}},
                },
            },
        },
        "env": {
            "seed": 42,
            "mjwarp_njmax": 400,
            "actions": {
                "joint_pos": {
                    "actuator_names": list(spec.joints),
                    "scale": 0.5,
                    "normalized_action_mode": "reference_residual",
                    "normalized_action_gain": 1.0,
                    "normalized_action_gain_max": 1.0,
                    "action_clip_value": 1.0,
                    "reference_velocity_feedforward": 0.0637,
                }
            },
            "observations": {
                "critic": {
                    "terms": {
                        "body_support": {
                            "params": {"body_names": list(spec.bodies[:18])},
                        }
                    }
                }
            },
        },
        "reward": {},
    }


def _minimal_cfg(
    *,
    core_index: str | None = None,
    core_sha256: str | None = None,
    robot: str = "g1_29dof",
    updates_per_env_step: int | None = 2,
    seed: int = 12345,
    batch_size: int = 2048,
    num_envs: int = 1024,
    progress_clock: str = "updates",
    total_updates: int = 1000,
    wall_clock_minutes: float | None = None,
    control_delay_prob: float = 0.15,
    control_delay_ramp: list[float] | None = None,
    terrain_prob_knots: list[list[float]] | None = None,
    include_base: bool = True,
) -> dict:
    v2: dict = {
        "robot": robot,
        "progress_clock": progress_clock,
        "total_updates": total_updates,
        "fast_env": True,
        "direct_mirror": True,
        "fused_add_step": True,
        "fast_pipeline": True,
        "future_frame_offsets": [1, 2, 3, 5, 8, 12, 18, 26, 37, 50],
        "fine_local_reward": "dual_ee",
        "reward_reg_scale": 1.35,
        "friction_stratified": [16, 0.22, 0.56, 0.85, 1.45],
        "control_delay_prob": control_delay_prob,
        "control_delay_prob_start": 0.0,
        "control_delay_ramp": control_delay_ramp,
        "wrist_load_dr": [0.25, 0.90],
        "sampler": "PrototypeCriticalSampling",
        "source_core_index": core_index,
        "source_core_sha256": core_sha256,
        "source_schedule_mode": "hard_tail",
    }
    if wall_clock_minutes is not None:
        v2["wall_clock_minutes"] = wall_clock_minutes
    if updates_per_env_step is not None:
        v2["updates_per_env_step"] = updates_per_env_step
    if terrain_prob_knots is not None:
        v2["terrain_enabled"] = True
        v2["terrain_prob_knots"] = terrain_prob_knots

    cfg = _minimal_base_cfg(robot) if include_base else {"algo": {"algo_params": {}}}
    cfg["flashmimic"] = v2
    cfg["algo"].update(
        {
            "seed": seed,
            "num_envs": num_envs,
            "batch_size": batch_size,
            "replay_buffer_n": 64,
            "learning_starts": 4,
            "max_iterations": total_updates,
            "gamma": 0.96,
            "tau": 0.02,
            "actor_lr": 2.85e-4,
            "critic_lr": 2.85e-4,
        }
    )
    ap = cfg["algo"].setdefault("algo_params", {})
    ap["actor_update_every"] = 1
    ap["temp_target_entropy_anneal"] = {
        "start": int(round(0.30 * total_updates)),
        "end": int(round(0.90 * total_updates)),
        "final_sigma": 0.12,
    }
    ap["c51_per"] = {
        "enabled": True,
        "alpha": 0.60,
        "alpha_start": 0.25,
        "alpha_anneal_steps": int(round(0.35 * total_updates)),
        "beta_start": 0.40,
        "beta_end": 1.00,
        "beta_anneal_steps": total_updates,
    }
    ap["residual_action_acc_ramp"] = {
        "start": int(round(0.75 * total_updates)),
        "end": total_updates,
        "terms": {"residual_action_acc_l2": {"initial": 0.0, "final": -0.025}},
    }
    if updates_per_env_step is not None:
        cfg["algo"]["updates_per_env_step"] = updates_per_env_step
        cfg["algo"]["updates_per_step"] = 1
    return cfg


# ---------------------------------------------------------------------------
# 1. Curriculum nodes (0%..100%) + live device tensor verification
# ---------------------------------------------------------------------------


def test_curriculum_nodes_0_to_100_percent_and_device_readback(tmp_path: Path) -> None:
    """Verify exact values at 0%, 6%, 20%, 35%, 60%, 75%, 85%, 100%, in-place writes & live readback."""
    flat_lengths = np.array([100, 120, 150, 80, 110, 90, 130, 140], dtype=np.int64)
    flat_ends = flat_lengths.cumsum()
    terr_ends = np.array([100, 220, 300, 390], dtype=np.int64)
    ref_flat = torch.zeros((int(flat_ends[-1]), WIDTH), dtype=torch.float32)
    ref_flat[:, 2] = 0.78
    ref_terr = torch.zeros((int(terr_ends[-1]), WIDTH), dtype=torch.float32)
    ref_terr[:, 2] = 1.05
    core_path, core_sha = _write_core_index(tmp_path)

    flat_sampler = PrototypeCriticalSampling(
        ref_flat, flat_ends, core_path, num_envs=16, core_sha256=core_sha, schedule_mode="hard_tail"
    )
    terr_sampler = SourceBalancedCriticalSampling(
        ref_terr, terr_ends, num_envs=16, family_ids=[0, 0, 1, 2], fail_mix=0.65
    )
    mixed = FlatTerrainMixedSampling(
        flat_sampler,
        terr_sampler,
        flat_clip_count=len(flat_ends),
        flat_total_frames=int(flat_ends[-1]),
        terrain_prob_knots=ANNEAL_FLAT_KNOTS,
    )

    sched_cfg = TrainingScheduleConfig(
        progress_clock="updates",
        total_updates=1000,
        num_envs=6144,
        sampler_schedule_mode="hard_tail",
        terrain_prob_knots=ANNEAL_FLAT_KNOTS,
        control_delay_prob_start=0.0,
        control_delay_prob_end=0.15,
        control_delay_ramp=(0.30, 0.70),
        acc_weight_start_frac=0.75,
        acc_weight_end_frac=1.0,
        acc_weight_initial=0.0,
        acc_weight_target=1.0,
        per_alpha_start=0.25,
        per_alpha_end=0.60,
        per_alpha_anneal_steps=350,
        per_beta_start=0.40,
        per_beta_end=1.00,
        per_beta_anneal_steps=1000,
        entropy_anneal_start_frac=0.30,
        entropy_anneal_end_frac=0.90,
        swa_clock="updates",
        swa_update_steps=(800, 850, 900, 950),
    )
    assert TrainingScheduleConfig.from_dict(sched_cfg.to_dict()) == sched_cfg
    scheduler = CurriculumScheduler(sched_cfg)

    class _LiveTensorState:
        def __init__(self, sampler):
            self.sampler = sampler
            self.acc_weight = torch.zeros(1, dtype=torch.float32)
            self.delay_prob_t = torch.zeros((), dtype=torch.float32)

        def set_delay_prob(self, p: float) -> None:
            self.delay_prob_t.fill_(p)

    world = _LiveTensorState(mixed)
    ptrs = (
        world.acc_weight.data_ptr(),
        world.delay_prob_t.data_ptr(),
        mixed.p_terrain.data_ptr(),
        flat_sampler.p_core.data_ptr(),
        flat_sampler.p_crit.data_ptr(),
    )

    expected_nodes = [
        (0.00, 1.0, 0.0, 0.15, 0.0, 0.0, 0.0),
        (0.06, 1.0, 0.0, 0.15, 0.0, 0.0, 0.0),
        (0.20, 1.0 - (0.14 / 0.16), 0.40 * (0.14 / 0.16), 0.30, 0.0, 0.0, 0.0),
        (0.35, 0.0, 0.40 - 0.22 * (0.13 / 0.50), 0.30, 0.15 * (0.05 / 0.40), 0.0, 0.05 / 0.60),
        (0.60, 0.0, 0.40 - 0.22 * (0.38 / 0.50), 0.30, 0.15 * (0.30 / 0.40), 0.0, 0.30 / 0.60),
        (0.75, 0.0, 0.18, 0.30 - 0.22 * (0.15 / 0.25), 0.15, 0.0, 0.45 / 0.60),
        (0.85, 0.0, 0.18, 0.08, 0.15, 0.40, 0.55 / 0.60),
        (1.00, 0.0, 0.18, 0.08, 0.15, 1.00, 1.00),
    ]

    for prog, exp_core, exp_crit, exp_terr, exp_delay, exp_acc, exp_ent in expected_nodes:
        st = scheduler.apply(prog, world=world)
        assert st.sampler_p_core == pytest.approx(exp_core, abs=1e-6)
        assert st.sampler_p_crit == pytest.approx(exp_crit, abs=1e-6)
        assert st.terrain_prob == pytest.approx(exp_terr, abs=1e-6)
        assert st.delay_prob == pytest.approx(exp_delay, abs=1e-6)
        assert st.acc_weight == pytest.approx(exp_acc, abs=1e-6)
        assert st.entropy_progress == pytest.approx(exp_ent, abs=1e-6)
        live = scheduler.verify_live_device_state(world=world, progress=prog)
        assert live["p_terrain"] == pytest.approx(exp_terr, abs=1e-6)
        assert live["delay_prob"] == pytest.approx(exp_delay, abs=1e-6)
        assert live["acc_weight"] == pytest.approx(exp_acc, abs=1e-6)
        assert (
            world.acc_weight.data_ptr(),
            world.delay_prob_t.data_ptr(),
            mixed.p_terrain.data_ptr(),
            flat_sampler.p_core.data_ptr(),
            flat_sampler.p_crit.data_ptr(),
        ) == ptrs

    # Verify mismatch detection in live readback
    mixed.p_terrain.fill_(0.50)
    with pytest.raises(RuntimeError, match="p_terrain"):
        scheduler.verify_live_device_state(world=world, progress=1.0)

    # Delay ramp [0.15, 0.45] 0->0.10 and constant 0 default
    delay_sched = CurriculumScheduler(
        TrainingScheduleConfig(
            progress_clock="updates",
            total_updates=100,
            control_delay_prob_start=0.0,
            control_delay_prob_end=0.10,
            control_delay_ramp=(0.15, 0.45),
        )
    )
    assert delay_sched.delay_prob_at(0.30) == pytest.approx(0.05)
    assert delay_sched.delay_prob_at(0.45) == pytest.approx(0.10)
    assert eval_sampler_probs("fast_decay", 0.90) == pytest.approx((0.0, 0.08))
    assert eval_piecewise_knots(ANNEAL_FLAT_KNOTS, 0.725) == pytest.approx(0.19)


# ---------------------------------------------------------------------------
# 2. World without graph fail-closed & factory lifecycle cleanup
# ---------------------------------------------------------------------------


def test_world_without_graph_and_factory_cleanup(tmp_path: Path) -> None:
    """Fail immediately if world lacks graph; verify cleanup on factory/validation errors."""
    import inspect

    core_path, core_sha = _write_core_index(tmp_path)
    cfg = _minimal_cfg(core_index=str(core_path), core_sha256=core_sha)
    resolved = validate_training_config(cfg, require_runnable=True)

    # 1. Passing world without graph must fail immediately at __init__ (never reaches None.replay()).
    with pytest.raises(ValueError, match="world was provided without graph"):
        TrainingRunner(resolved, world=object(), graph=None)

    ref_direct = torch.zeros((800, WIDTH))
    ref_direct[:, 2] = 0.78

    # 2. Exception in agent_factory must still invoke the world cleanup callback.
    closes: list[str] = []

    def _boom_world_factory(r):
        return (
            types.SimpleNamespace(
                sampler=PrototypeCriticalSampling(
                    ref_direct, np.cumsum([100] * 8), core_path, num_envs=4, core_sha256=core_sha, schedule_mode="hard_tail"
                ),
                acc_weight=torch.zeros(1),
                delay_prob_t=torch.zeros(()),
                set_delay_prob=lambda p: None,
            ),
            object(),
            lambda: closes.append("closed"),
        )

    with pytest.raises(ZeroDivisionError):
        TrainingRunner(
            resolved,
            world_factory=_boom_world_factory,
            agent_factory=lambda r, w, s: 1 / 0,
            sync_fn=lambda: None,
        ).run(max_env_steps=1)
    assert closes == ["closed"]

    # 3. Exception in sampler mismatch during _ensure_components must still close.
    closes.clear()

    def _bad_sampler_factory(r):
        return (
            types.SimpleNamespace(sampler=object(), acc_weight=torch.zeros(1), delay_prob_t=torch.zeros(())),
            object(),
            lambda: closes.append("closed"),
        )

    with pytest.raises(RuntimeError, match="Sampler mismatch"):
        TrainingRunner(
            resolved,
            world_factory=_bad_sampler_factory,
            agent=types.SimpleNamespace(updates_per_env_step=2),
            sync_fn=lambda: None,
        ).run(max_env_steps=1)
    assert closes == ["closed"]

    # 4. Direct and native factory builders wire lifecycle cleanup and pre-capture checks.
    direct_src = inspect.getsource(build_direct_world_factory)
    assert "direct_env.close()" in direct_src
    assert "pre_capture_check" in direct_src
    assert "use_cuda_graph=False" in direct_src
    assert "capture_step_graphs()" in direct_src
    assert "as_step_graph_proxy()" in direct_src
    native_src = inspect.getsource(build_native_world_factory)
    assert "world.close()" in native_src
    assert "world.capture()" in native_src


# ---------------------------------------------------------------------------
# 3. Overlay merge vs runnable completeness & real make_learner
# ---------------------------------------------------------------------------


def test_overlay_merge_completeness_and_real_make_learner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Incomplete overlay fails closed under require_runnable=True; merged overlay passes & builds learner."""
    core_path, core_sha = _write_core_index(tmp_path)
    base = _minimal_base_cfg("g1_29dof")

    # Incomplete overlay (no training.use_amp, no n_step, no actuator_names/scale/decoder, no body_support)
    overlay = {
        "seeds": {"seed0": 42, "seed1": 43},
        "algo": {
            "num_envs": 6144,
            "batch_size": 8192,
            "updates_per_env_step": 2,
            "updates_per_step": 1,
            "actor_lr": 2.85e-4,
            "critic_lr": 2.85e-4,
            "algo_params": {
                "temp_target_entropy_anneal": {"start": 80352, "end": 241056, "final_sigma": 0.12},
            },
        },
        "flashmimic": {
            "robot": "g1_29dof",
            "progress_clock": "updates",
            "total_updates": 267840,
            "updates_per_env_step": 2,
            "sampler": "PrototypeCriticalSampling",
            "source_core_index": str(core_path),
            "source_core_sha256": core_sha,
            "source_schedule_mode": "hard_tail",
            "control_delay_prob": 0.15,
            "control_delay_ramp": [0.30, 0.70],
        },
        "action_overrides": {"env.actions.joint_pos.reference_velocity_feedforward": 0.0637},
        "critic_observations": {"robot_body_support": {"history_length": 4, "params": {"threshold": 1.0}}},
    }

    # Unmerged overlay fails closed with full missing field list
    with pytest.raises(ValueError, match="training.use_amp"):
        validate_training_config(overlay, require_runnable=True)
    missing = check_runnable_completeness(overlay, G1)
    assert any("training.use_amp" in m for m in missing)
    assert any("n_step" in m for m in missing)
    assert any("replay_batch_transform.builder" in m for m in missing)
    assert any("body_support" in m for m in missing)

    # Deep completeness catches deleting builder / goal_dim / final_gamma / bad scale,
    # and merge_overlay preserves canonical body_support func and ground_geom_names.
    base_pub = json.loads(json.dumps(base))
    base_pub["env"]["observations"]["critic"]["terms"]["body_support"]["func"] = "robot_body_support"
    base_pub["env"]["observations"]["critic"]["terms"]["body_support"]["params"]["ground_geom_names"] = ["floor"]
    merged_pub = merge_overlay(base_pub, overlay)
    bs_merged = merged_pub["env"]["observations"]["critic"]["terms"]["body_support"]
    assert bs_merged["func"] == "robot_body_support"
    assert bs_merged["params"]["ground_geom_names"] == ["floor"]

    for drop_desc, mutator in (
        ("actor_config.builder", lambda d: d["algo"]["algo_params"]["actor_config"].pop("builder")),
        ("actor_config.kwargs.goal_dim", lambda d: d["algo"]["algo_params"]["actor_config"]["kwargs"].pop("goal_dim")),
        ("gamma_ramp.final_gamma", lambda d: d["algo"]["algo_params"]["gamma_ramp"].pop("final_gamma")),
        ("bad scale", lambda d: d["env"]["actions"]["joint_pos"].__setitem__("scale", -0.5)),
    ):
        broken = json.loads(json.dumps(merged_pub))
        mutator(broken)
        with pytest.raises(ValueError, match="incomplete overlay"):
            validate_training_config(broken, require_runnable=True)

    # Merged overlay is complete, deterministic seed=42 (no lexical s10=43 drift!), no LR double-scaling
    merged = merge_overlay(base, overlay)
    assert merged["algo"]["actor_lr"] == pytest.approx(2.85e-4)
    res = validate_training_config(overlay, base_config=base, require_runnable=True)
    assert res.config_kind == "resolved" and res.is_runnable is True
    assert res.seed == 42
    assert res.raw_config["algo"]["seed"] == 42
    assert res.raw_config["env"]["seed"] == 42
    assert res.raw_config["algo"]["algo_params"]["replay_batch_transform"]["kwargs"]["seed"] == 147009

    # Real repo recipes merged onto configs/base.yaml (all 4 semantic presets!)
    base_yaml = ROOT / "configs/base.yaml"
    all_presets = (
        "configs/g1_default.yaml",
        "configs/g1_robust.yaml",
        "configs/g1_terrain.yaml",
        "configs/t800_default.yaml",
    )
    for rel in all_presets:
        ov_res = load_training_config(
            ROOT / rel,
            require_core_index=False,
            verify_paths=False,
            require_runnable=False,
        )
        assert ov_res.config_kind == "overlay" and ov_res.updates_per_env_step == 2
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rc_res = load_training_config(
                ROOT / rel,
                base_config=base_yaml,
                allow_uniform_fallback=True,
                verify_paths=True,
                require_runnable=True,
            )
        assert rc_res.config_kind == "resolved" and rc_res.is_runnable is True

    # If unilab is available in this Python environment, verify REAL make_learner(...) with 0 KeyErrors!
    try:
        import flashmimic.algorithms.flashsac_learner as fl_mod
    except ImportError:
        return

    orig_init = fl_mod.SonicFlashSACLearner.__init__

    def _cpu_init(self, *args, **kwargs):
        if str(kwargs.get("device", "")).startswith("cuda"):
            kwargs["device"] = "cpu"
        kwargs["use_compile"] = False
        kwargs["use_learner_cuda_graph"] = False
        kwargs["use_whole_cycle_cuda_graph"] = False
        kwargs["use_amp"] = False
        return orig_init(self, *args, **kwargs)

    monkeypatch.setattr(fl_mod.SonicFlashSACLearner, "__init__", _cpu_init)
    for rel in ("configs/g1_default.yaml", "configs/g1_robust.yaml", "configs/t800_default.yaml"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rc_res = load_training_config(
                ROOT / rel,
                base_config=base_yaml,
                allow_uniform_fallback=True,
                verify_paths=True,
                require_runnable=True,
            )
        sup = rc_res.raw_config["env"]["observations"]["critic"]["terms"]["body_support"]["params"]["body_names"]
        learner = make_learner(rc_res.raw_config, rc_res.robot_spec.critic_dim(len(sup)), spec=rc_res.robot_spec)
        assert learner.action_dim == rc_res.robot_spec.dof


# ---------------------------------------------------------------------------
# 4. Strict booleans, core JSON semantics & true sampler binding
# ---------------------------------------------------------------------------


def test_strict_booleans_core_semantics_and_sampler_identity(tmp_path: Path) -> None:
    """Reject string booleans, unverified require_core_index=False runner, bad core JSON, and mismatched samplers."""
    core_path, core_sha = _write_core_index(tmp_path)

    # String boolean "false" must raise ValueError (never evaluated via truthiness).
    str_bool = _minimal_cfg(core_index=None)
    str_bool["flashmimic"]["allow_uniform_fallback"] = "false"
    with pytest.raises(ValueError, match="strict bool"):
        validate_training_config(str_bool)

    # require_core_index=False parses with missing_unverified, and TrainingRunner MUST refuse to start!
    no_core = _minimal_cfg(core_index=None)
    res_unverified = validate_training_config(no_core, require_core_index=False)
    assert res_unverified.core_index_status == "missing_unverified"
    assert res_unverified.to_manifest()["core_index_status"] == "missing_unverified"
    with pytest.raises(ValueError, match="unverified null source_core_index"):
        TrainingRunner(res_unverified, world=object(), graph=object())

    # Explicit fallback scrubs core/mode keys from raw_config and logs exact distribution.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fb = validate_training_config(no_core, allow_uniform_fallback=True, require_runnable=True)
    assert len(caught) == 1
    assert fb.sampler_fallback is True
    assert fb.effective_sampler == "Sampling"
    assert fb.effective_sampling_distribution == "failure_bins_plus_inv_sqrt_coverage"
    assert fb.raw_config["flashmimic"]["source_core_index"] is None
    assert fb.raw_config["flashmimic"]["source_schedule_mode"] is None

    # Core index JSON semantic checks (even with matching SHA256!)
    bad_dup = tmp_path / "dup.json"
    dup_bytes = json.dumps({"eligible": [0, 0, 1], "core": [0]}).encode()
    bad_dup.write_bytes(dup_bytes)
    with pytest.raises(ValueError, match="duplicate"):
        validate_core_index_file(bad_dup, expected_sha256=hashlib.sha256(dup_bytes).hexdigest())

    bad_sub = tmp_path / "nsub.json"
    sub_bytes = json.dumps({"eligible": [0, 1], "core": [0, 99]}).encode()
    bad_sub.write_bytes(sub_bytes)
    with pytest.raises(ValueError, match="outside 'eligible'"):
        validate_core_index_file(bad_sub, expected_sha256=hashlib.sha256(sub_bytes).hexdigest())

    with pytest.raises(ValueError, match="corpus clip count"):
        validate_core_index_file(core_path, expected_sha256=core_sha, expected_num_clips=99)

    # Permuted eligible=[1,0,2,3] passes corpus-less structural preflight (legal non-monotonic order),
    # but fails closed against mismatched manifest order [0,1,2,3] and under require_order_binding=True without corpus proof!
    perm_path = tmp_path / "perm_core.json"
    perm_bytes = json.dumps({"eligible": [1, 0, 2, 3], "core": [0]}).encode()
    perm_path.write_bytes(perm_bytes)
    perm_sha = hashlib.sha256(perm_bytes).hexdigest()
    perm_meta = validate_core_index_file(perm_path, expected_sha256=perm_sha)
    assert perm_meta["core_positions"] == [1]
    with pytest.raises(ValueError, match="clip-ID order"):
        validate_core_index_file(perm_path, expected_sha256=perm_sha, expected_clip_ids=[0, 1, 2, 3])
    with pytest.raises(ValueError, match="corpus-bound order proof"):
        validate_core_index_file(perm_path, expected_sha256=perm_sha, require_order_binding=True)

    # Omitted source_schedule_mode unifies to 'standard' across manifest, schedule & real sampler!
    nomode_cfg = _minimal_cfg(core_index=str(core_path), core_sha256=core_sha)
    nomode_cfg["flashmimic"].pop("source_schedule_mode")
    res_nomode = validate_training_config(nomode_cfg, require_runnable=True)
    assert res_nomode.effective_sampling_distribution == "prototype_critical_standard"
    assert res_nomode.schedule_config.sampler_schedule_mode == "standard"
    assert res_nomode.raw_config["flashmimic"]["source_schedule_mode"] == "standard"

    # Sampling + schedule.sampler_schedule_mode='hard_tail' is rejected; fallback scrubs schedule mode.
    bad_samp_mode = json.loads(json.dumps(fb.raw_config))
    bad_samp_mode["schedule"] = {"sampler_schedule_mode": "hard_tail"}
    with pytest.raises(ValueError, match="conflicts with"):
        validate_training_config(bad_samp_mode)
    fb_with_sched = _minimal_cfg(core_index=None)
    fb_with_sched["schedule"] = {"sampler_schedule_mode": "hard_tail"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fb2 = validate_training_config(fb_with_sched, allow_uniform_fallback=True, require_runnable=True)
    assert fb2.schedule_config.sampler_schedule_mode is None
    assert CurriculumScheduler(fb2.schedule_config).evaluate(0.0).sampler_p_core is None

    # verify_paths=False ('unverified_path') with non-existent file is rejected at runner init.
    unver_cfg = _minimal_cfg(core_index=str(tmp_path / "missing.json"), core_sha256="a" * 64)
    res_unver = validate_training_config(unver_cfg, verify_paths=False)
    assert res_unver.core_index_status == "unverified_path"
    with pytest.raises(FileNotFoundError):
        TrainingRunner(res_unver, world=object(), graph=object())

    # terrain_enabled=True rejects SourceBalancedCriticalSampling, PrototypeCriticalSampling, and Sampling.
    for bad_ts in ("SourceBalancedCriticalSampling", "PrototypeCriticalSampling", "Sampling"):
        tc = _minimal_cfg(core_index=str(core_path), core_sha256=core_sha, terrain_prob_knots=[list(k) for k in ANNEAL_FLAT_KNOTS])
        tc["flashmimic"]["sampler"] = bad_ts
        with pytest.raises(ValueError, match="requires sampler='FlatTerrainMixedSampling'"):
            validate_training_config(tc)

    # Two-way sampler consistency
    samp_with_core = _minimal_cfg(core_index=str(core_path), core_sha256=core_sha)
    samp_with_core["flashmimic"]["sampler"] = "Sampling"
    with pytest.raises(ValueError, match="conflicts with non-null source_core_index"):
        validate_training_config(samp_with_core)

    terr_no_flag = _minimal_cfg(core_index=None)
    terr_no_flag["flashmimic"]["sampler"] = "FlatTerrainMixedSampling"
    terr_no_flag["flashmimic"]["terrain_enabled"] = False
    with pytest.raises(ValueError, match="requires terrain_enabled=True"):
        validate_training_config(terr_no_flag)

    sb_no_flag = _minimal_cfg(core_index=None)
    sb_no_flag["flashmimic"]["sampler"] = "SourceBalancedCriticalSampling"
    sb_no_flag["flashmimic"]["terrain_enabled"] = False
    with pytest.raises(ValueError, match="requires terrain_enabled=True"):
        validate_training_config(sb_no_flag)


# ---------------------------------------------------------------------------
# 5. Unreachable learning_starts, inner UTD, overlap conflict & odd budget
# ---------------------------------------------------------------------------


def test_unreachable_learning_starts_utd_and_odd_budget(tmp_path: Path) -> None:
    """Reject learning_starts>replay_buffer_n, inner updates_per_step!=1, overlap+k>1, and clamp odd budgets."""
    core_path, core_sha = _write_core_index(tmp_path)

    # learning_starts=513 > replay_buffer_n=512 must fail.
    bad_ls = _minimal_cfg(core_index=str(core_path), core_sha256=core_sha)
    bad_ls["algo"]["replay_buffer_n"] = 512
    bad_ls["algo"]["learning_starts"] = 513
    with pytest.raises(ValueError, match="replay_buffer_n"):
        validate_training_config(bad_ls)

    # algo.updates_per_step=3 with outer updates_per_env_step=2 must fail.
    bad_inner = _minimal_cfg(core_index=str(core_path), core_sha256=core_sha, updates_per_env_step=2)
    bad_inner["algo"]["updates_per_step"] = 3
    with pytest.raises(ValueError, match="updates_per_step=3"):
        validate_training_config(bad_inner)

    # Standalone algo.updates_per_step=3 (no updates_per_env_step) must also fail.
    standalone_inner = _minimal_cfg(core_index=str(core_path), core_sha256=core_sha, updates_per_env_step=None)
    standalone_inner["algo"]["updates_per_step"] = 3
    with pytest.raises(ValueError, match="updates_per_step=3"):
        validate_training_config(standalone_inner)

    # Overlap + env_steps_per_update > 1 rejected
    bad_ov = _minimal_cfg(core_index=str(core_path), core_sha256=core_sha)
    bad_ov["flashmimic"]["overlap_streams"] = True
    bad_ov["flashmimic"]["env_steps_per_update"] = 2
    with pytest.raises(ValueError, match="overlap_streams=True"):
        validate_training_config(bad_ov)

    # Odd update budget (max_updates=5 with updates_per_env_step=2): MUST land on EXACTLY 5 (no overshoot!)
    cfg = _minimal_cfg(core_index=str(core_path), core_sha256=core_sha, updates_per_env_step=2, total_updates=20)
    res = validate_training_config(cfg, require_runnable=True)

    class _CountingAgent:
        def __init__(self, upes: int):
            self.updates_per_env_step = upes
            self.updates = 0
            self.env_steps = 0

        def advance(self, world, graph, overlap: bool) -> None:
            self.env_steps += 1
            self.updates += self.updates_per_env_step

    ref_800 = torch.zeros((800, WIDTH))
    ref_800[:, 2] = 0.78
    world = types.SimpleNamespace(
        sampler=PrototypeCriticalSampling(
            ref_800, np.cumsum([100] * 8), core_path, num_envs=4, core_sha256=core_sha, schedule_mode="hard_tail"
        ),
        acc_weight=torch.zeros(1),
        delay_prob_t=torch.zeros(()),
    )
    world.set_delay_prob = lambda p: world.delay_prob_t.fill_(p)
    ag = _CountingAgent(2)
    out = TrainingRunner(
        res, world=world, graph=object(), agent=ag, sync_fn=lambda: None, prefill_to_learning_starts=False
    ).run(max_updates=5)
    assert out.clock.critic_updates == 5
    assert out.clock.env_steps == 3
    assert ag.updates_per_env_step == 2  # restored cleanly after final odd clamp

    # Zero-progress guard aborts stalled loop cleanly
    class _StalledAgent:
        updates_per_env_step = 2
        updates = 0
        env_steps = 0

        def advance(self, world, graph, overlap: bool) -> None:
            pass

    stalled_runner = TrainingRunner(
        res,
        world=world,
        graph=object(),
        agent=_StalledAgent(),
        sync_fn=lambda: None,
        prefill_to_learning_starts=False,
        max_zero_progress_calls=4,
    )
    with pytest.raises(RuntimeError, match="Zero-progress guard"):
        stalled_runner.run(max_updates=5)

    # Agent advancing only env_steps under 'updates' clock trips the stall guard on call 4.
    class _EnvOnlyStalledAgent:
        updates_per_env_step = 2
        updates = 0
        env_steps = 0

        def advance(self, world, graph, overlap: bool) -> None:
            self.env_steps += 1  # du == 0!

    with pytest.raises(RuntimeError, match="Zero-progress guard"):
        TrainingRunner(
            res,
            world=world,
            graph=object(),
            agent=_EnvOnlyStalledAgent(),
            sync_fn=lambda: None,
            prefill_to_learning_starts=False,
            max_zero_progress_calls=4,
        ).run(max_updates=5)


# ---------------------------------------------------------------------------
# 6. SWA 5-point capture, dedup, FP64 average, reprojection & checkpoints
# ---------------------------------------------------------------------------


def test_swa_five_points_fp64_reprojection_and_checkpoints(tmp_path: Path) -> None:
    """Verify SWA final endpoint, long-step mark dedup, no false capture claims, and FP64 UnitLinear export."""
    core_path, core_sha = _write_core_index(tmp_path)
    cfg = _minimal_cfg(
        core_index=str(core_path),
        core_sha256=core_sha,
        progress_clock="wall_clock",
        wall_clock_minutes=1.0,
        total_updates=40,
    )
    cfg["flashmimic"]["swa_clock"] = "wall_clock"
    cfg["flashmimic"]["swa_wall_clock_minutes"] = [0.25, 0.50, 0.75, 0.90]
    res = validate_training_config(cfg, require_runnable=True)

    # 1. Single long step crossing 3 marks records only 1 trigger mark (deduplicated) + skips older marks.
    sched = CurriculumScheduler(res.schedule_config)
    m = sched.poll_swa_mark(pure_train_elapsed_s=50.0, critic_updates=10)
    assert m is not None and m["mark"] == pytest.approx(0.75)
    assert m["skipped_marks"] == [0.25, 0.50]

    # 2. Without actor/writer, swa_triggers records timestamps while swa_snapshots stays EMPTY (no false claim!).
    t = [0.0]
    ref_800 = torch.zeros((800, WIDTH))
    ref_800[:, 2] = 0.78
    world = types.SimpleNamespace(
        sampler=PrototypeCriticalSampling(
            ref_800, np.cumsum([100] * 8), core_path, num_envs=4, core_sha256=core_sha, schedule_mode="hard_tail"
        ),
        acc_weight=torch.zeros(1),
        delay_prob_t=torch.zeros(()),
    )
    world.set_delay_prob = lambda p: world.delay_prob_t.fill_(p)

    class _NoActorAgent:
        updates_per_env_step = 2
        updates = 0
        env_steps = 0

        def advance(self, w, g, ov):
            t[0] += 6.0
            self.env_steps += 1
            self.updates += 2

    res_no_actor = TrainingRunner(
        res, world=world, graph=object(), agent=_NoActorAgent(), clock_fn=lambda: t[0], sync_fn=lambda: None, prefill_to_learning_starts=False
    ).run()
    assert len(res_no_actor.swa_triggers) == 5
    assert res_no_actor.swa_triggers[-1]["is_final"] is True
    assert res_no_actor.swa_snapshots == []

    # 3. With real nn.Module actor & learner, exports reloadable final.pt, actor_ema.pt, actor_swa.pt & returns agent!
    class UnitLinear(nn.Linear):
        pass

    class _TinyActor(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = UnitLinear(4, 3, bias=False)
            self.register_buffer("tag", torch.tensor([7], dtype=torch.int64))
            self.norm_calls = 0

        def normalize_parameters(self):
            self.norm_calls += 1
            with torch.no_grad():
                w = self.fc.weight
                w.div_(w.norm(dim=1, keepdim=True).clamp_min(1e-8))

    # Direct unit test of build_swa_actor_state FP64 + conditional reprojection + non-float mismatch rejection
    a_tpl = _TinyActor()
    s1 = {"fc.weight": torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]), "tag": torch.tensor([7])}
    s2 = {"fc.weight": torch.tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]]), "tag": torch.tensor([7])}
    avg_proj, max_delta = build_swa_actor_state([s1, s2], actor_template=a_tpl, reproject_unit_linear=True)
    assert max_delta > 0.0
    assert torch.allclose(avg_proj["fc.weight"].norm(dim=1), torch.ones(3), atol=1e-6)

    avg_noproj, no_delta = build_swa_actor_state([s1, s2], actor_template=a_tpl, reproject_unit_linear=False)
    assert no_delta == 0.0
    assert torch.allclose(avg_noproj["fc.weight"], 0.5 * (s1["fc.weight"] + s2["fc.weight"]))

    s_bad = {"fc.weight": s2["fc.weight"], "tag": torch.tensor([8])}
    with pytest.raises(ValueError, match="Non-floating SWA buffer mismatch"):
        build_swa_actor_state([s1, s_bad])

    # End-to-end checkpoint export
    t[0] = 0.0
    actor = _TinyActor()
    learner = types.SimpleNamespace(
        actor=actor,
        get_state_dict=lambda: {
            "update_count": 20,
            "actor": actor.state_dict(),
            "actor_ema": {"states": [actor.state_dict()]},
            "obs_normalizer": {"mean": torch.zeros(4)},
            "actor_semantics": {"version": "test"},
        },
    )

    class _RealActorAgent:
        def __init__(self):
            self.updates_per_env_step = 2
            self.updates = 0
            self.env_steps = 0
            self.learner = learner

        def advance(self, w, g, ov):
            t[0] += 6.0
            self.env_steps += 1
            self.updates += 2
            with torch.no_grad():
                actor.fc.weight.add_(0.05)

    out_dir = tmp_path / "ckpt_out"
    cfg_yaml_path = tmp_path / "run_ckpt.yaml"
    cfg_yaml_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    res_ckpt = run_training(
        cfg_yaml_path,
        world=world,
        graph=object(),
        agent=_RealActorAgent(),
        clock_fn=lambda: t[0],
        sync_fn=lambda: None,
        prefill_to_learning_starts=False,
        output_dir=out_dir,
    )
    assert res_ckpt.agent is not None
    assert len(res_ckpt.swa_snapshots) == 5  # 4 marks + final endpoint!
    assert (out_dir / "final.pt").is_file()
    assert (out_dir / "actor_ema.pt").is_file()
    assert (out_dir / "actor_swa.pt").is_file()
    swa_loaded = torch.load(out_dir / "actor_swa.pt", map_location="cpu", weights_only=False)
    assert swa_loaded["weight_type"] == "swa" and swa_loaded["num_swa_nodes"] == 5
    ema_loaded = torch.load(out_dir / "actor_ema.pt", map_location="cpu", weights_only=False)
    assert ema_loaded["weight_type"] == "ema"

    # SWA final dedup (swa_update_steps=[2,4,5], max_updates=5 -> [2,4,5], not [2,4,5,5]),
    # None callback receipt not marked captured, and checkpoint_selection='swa' executed in manifest & artifacts.
    dedup_cfg = _minimal_cfg(core_index=str(core_path), core_sha256=core_sha, updates_per_env_step=1, total_updates=5)
    dedup_cfg["flashmimic"]["swa_clock"] = "updates"
    dedup_cfg["flashmimic"]["swa_update_steps"] = [2, 4, 5]
    dedup_cfg["flashmimic"]["checkpoint_selection"] = "swa"
    res_dedup = validate_training_config(dedup_cfg, require_runnable=True)
    assert res_dedup.checkpoint_selection == "swa"
    assert res_dedup.to_manifest()["checkpoint_selection"] == "swa"

    # None callback + no actor => swa_snapshots stays empty!
    class _UnitStepNoActor:
        updates_per_env_step = 1
        updates = 0
        env_steps = 0

        def advance(self, w, g, ov):
            self.env_steps += 1
            self.updates += 1

    r_none_cb = TrainingRunner(
        res_dedup,
        world=world,
        graph=object(),
        agent=_UnitStepNoActor(),
        sync_fn=lambda: None,
        prefill_to_learning_starts=False,
        on_swa_snapshot=lambda m, a: None,
    ).run(max_updates=5)
    assert r_none_cb.swa_snapshots == []

    # Real actor => exact 3 nodes [2, 4, 5] (no duplicate 5!) + selected_checkpoint == swa_checkpoint!
    class _UnitStepActor:
        def __init__(self):
            self.updates_per_env_step = 1
            self.updates = 0
            self.env_steps = 0
            self.learner = learner

        def advance(self, w, g, ov):
            self.env_steps += 1
            self.updates += 1

    out_sel = tmp_path / "ckpt_sel"
    r_sel = TrainingRunner(
        res_dedup,
        world=world,
        graph=object(),
        agent=_UnitStepActor(),
        sync_fn=lambda: None,
        prefill_to_learning_starts=False,
    ).run(max_updates=5, output_dir=out_sel)
    assert [s["critic_updates"] for s in r_sel.swa_snapshots] == [2, 4, 5]
    assert r_sel.saved_artifacts["selected_weight_type"] == "swa"
    assert r_sel.saved_artifacts["selected_checkpoint"] == r_sel.saved_artifacts["swa_checkpoint"]


# ---------------------------------------------------------------------------
# 7. Real FlashSAC.advance 3-phase run (0-update prefill + warmup + window)
# ---------------------------------------------------------------------------


def test_real_flashsac_advance_zero_update_prefill_and_three_phases(tmp_path: Path) -> None:
    """Real FlashSAC.advance with learning_starts=98, UTD=2 performs 0 updates during prefill."""
    from flashmimic.algorithms.flashsac_learner import SonicFlashSACLearner
    from flashmimic.algorithms.inference import SingleProcessInferenceEngine
    from flashmimic.algorithms.replay import InProcessDeviceReplayBuffer

    core_path, core_sha = _write_core_index(tmp_path)
    cfg = _minimal_cfg(
        core_index=str(core_path),
        core_sha256=core_sha,
        updates_per_env_step=2,
        progress_clock="updates",
        total_updates=20,
    )
    cfg["algo"]["replay_buffer_n"] = 128
    cfg["algo"]["learning_starts"] = 98
    cfg["algo"]["algo_params"]["actor_update_every"] = 2
    cfg["flashmimic"]["overlap_streams"] = False
    res = validate_training_config(cfg, require_runnable=True)

    n = 4
    obs_dim, critic_dim, act_dim = 8, 12, 3

    def _make_cpu_flashsac(learning_starts: int, env_steps_per_update: int, updates_per_env_step: int) -> FlashSAC:
        learner = SonicFlashSACLearner(
            obs_dim=obs_dim,
            action_dim=act_dim,
            critic_obs_dim=critic_dim,
            device="cpu",
            use_amp=False,
            use_compile=False,
            actor_hidden_dim=16,
            critic_hidden_dim=16,
            actor_num_blocks=1,
            critic_num_blocks=1,
        )
        ring = InProcessDeviceReplayBuffer(
            capacity=n * max(learning_starts + 16, 32),
            num_envs=n,
            obs_dim=obs_dim,
            action_dim=act_dim,
            critic_dim=critic_dim,
            sample_count=4,
            batch_size=4,
            device="cpu",
            storage_dtype="float32",
            n_step=1,
        )
        infer = SingleProcessInferenceEngine(
            learner=learner,
            algo_type="flashsac",
            num_envs=n,
            obs_dim=obs_dim,
            action_dim=act_dim,
            obs_normalization=True,
            use_cudagraph=False,
            use_amp=False,
        )
        agent_obj = object.__new__(FlashSAC)
        agent_obj.n = n
        agent_obj.learning_starts = learning_starts
        agent_obj.env_steps_per_update = env_steps_per_update
        agent_obj.updates_per_env_step = updates_per_env_step
        agent_obj.fused_add_step = False
        agent_obj.fast_pipeline = False
        agent_obj.learner = learner
        agent_obj.ring = ring
        agent_obj.infer = infer
        agent_obj.env_steps = 0
        agent_obj.updates = 0
        agent_obj.update = lambda **kw: setattr(agent_obj, "updates", agent_obj.updates + 1)
        return agent_obj

    agent = _make_cpu_flashsac(learning_starts=98, env_steps_per_update=1, updates_per_env_step=2)

    ref_800 = torch.zeros((800, WIDTH))
    ref_800[:, 2] = 0.78
    world = types.SimpleNamespace(
        sampler=PrototypeCriticalSampling(
            ref_800, np.cumsum([100] * 8), core_path, num_envs=n, core_sha256=core_sha, schedule_mode="hard_tail"
        ),
        acc_weight=torch.zeros(1),
        delay_prob_t=torch.zeros(()),
        obs=torch.zeros((n, obs_dim)),
        critic=torch.zeros((n, critic_dim)),
        units=torch.zeros((n, act_dim)),
        channels=torch.zeros((n, 4)),
        done=torch.zeros(n, dtype=torch.bool),
        timeout=torch.zeros(n, dtype=torch.bool),
        terminal_obs=torch.zeros((n, obs_dim)),
        terminal_critic=torch.zeros((n, critic_dim)),
    )
    world.set_delay_prob = lambda p: world.delay_prob_t.fill_(p)
    replays = {"n": 0}
    graph = types.SimpleNamespace(replay=lambda: replays.__setitem__("n", replays["n"] + 1))

    t = [0.0]

    def _clock():
        t[0] += 1.0
        return t[0]

    # Default runner (prefill_to_learning_starts omitted -> True) isolates prefill before t0.
    result = TrainingRunner(
        res,
        world=world,
        graph=graph,
        agent=agent,
        clock_fn=_clock,
        sync_fn=lambda: None,
        graph_warmup_steps=3,
    ).run(max_updates=6)

    assert result.clock.prefill_steps == 98
    assert result.clock.graph_warmup_steps == 3
    assert result.clock.env_steps == 3
    assert result.clock.critic_updates == 6
    assert result.clock.actor_updates == 3
    assert result.clock.total_env_steps == 6
    assert result.clock.total_critic_updates == 12
    assert result.clock.total_actor_updates == 6
    assert result.clock.total_collection_calls == 98 + 3 + 3
    assert replays["n"] == 98 + 3 + 3

    # k=2 with odd max_env_steps=3 runs exact 3 window env_steps,
    # and k=2 with 6 alternating sub-step dones [1,0,1,0,1,0] catches all 3 terminations.
    k2_cfg = _minimal_cfg(core_index=str(core_path), core_sha256=core_sha, updates_per_env_step=1, total_updates=20)
    k2_cfg["algo"]["replay_buffer_n"] = 16
    k2_cfg["algo"]["learning_starts"] = 1
    k2_cfg["flashmimic"]["overlap_streams"] = False
    k2_cfg["flashmimic"]["env_steps_per_update"] = 2
    res_k2 = validate_training_config(k2_cfg, require_runnable=True)

    agent_k2 = _make_cpu_flashsac(learning_starts=1, env_steps_per_update=2, updates_per_env_step=1)

    replays_k2 = {"n": 0}
    r_k2_odd = TrainingRunner(
        res_k2,
        world=world,
        graph=types.SimpleNamespace(replay=lambda: replays_k2.__setitem__("n", replays_k2["n"] + 1)),
        agent=agent_k2,
        sync_fn=lambda: None,
    ).run(max_env_steps=3)
    assert r_k2_odd.clock.prefill_steps == 1
    assert r_k2_odd.clock.env_steps == 3
    assert replays_k2["n"] == 4

    k2_cfg2 = _minimal_cfg(core_index=str(core_path), core_sha256=core_sha, updates_per_env_step=1, total_updates=20)
    k2_cfg2["algo"]["replay_buffer_n"] = 16
    k2_cfg2["algo"]["learning_starts"] = 2
    k2_cfg2["flashmimic"]["overlap_streams"] = False
    k2_cfg2["flashmimic"]["env_steps_per_update"] = 2
    res_k2_done = validate_training_config(k2_cfg2, require_runnable=True)

    agent_d = _make_cpu_flashsac(learning_starts=2, env_steps_per_update=2, updates_per_env_step=1)

    done_pattern = [0, 0, 1, 0, 1, 0, 1, 0]
    sub_idx = {"i": 0}
    w_done = types.SimpleNamespace(**world.__dict__)
    w_done.delay_prob_t = torch.zeros(())
    w_done.set_delay_prob = lambda p: w_done.delay_prob_t.fill_(p)
    w_done.done = torch.zeros(n, dtype=torch.bool)

    def _step_done():
        v = done_pattern[sub_idx["i"]]
        sub_idx["i"] += 1
        w_done.done.zero_()
        w_done.done[0] = bool(v)

    r_done = TrainingRunner(
        res_k2_done,
        world=w_done,
        graph=types.SimpleNamespace(replay=_step_done),
        agent=agent_d,
        sync_fn=lambda: None,
        log_interval_env_steps=2,
        collapse_min_env_steps=999,
    ).run(max_env_steps=6)
    total_episodes_logged = sum(row.get("episodes", 0.0) for row in r_done.log_rows)
    assert total_episodes_logged == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# 8. Entropy PD2, min_entropy_start_frac, PER beta_anneal=0 & conflicts
# ---------------------------------------------------------------------------


def test_single_source_entropy_pd2_per_beta_and_conflicts(tmp_path: Path) -> None:
    """Verify PD2 entropy on total_updates clock, min_entropy_start_frac, beta_anneal=0, and conflict rejection."""
    core_path, core_sha = _write_core_index(tmp_path)

    # 1. Counterexample: 267840 updates, actor_update_every=2, start=80352, end=241056 -> 0.30..0.90!
    pd2_cfg = _minimal_cfg(core_index=str(core_path), core_sha256=core_sha, total_updates=267840)
    pd2_cfg["algo"]["algo_params"]["actor_update_every"] = 2
    pd2_cfg["algo"]["algo_params"]["temp_target_entropy_anneal"] = {"start": 80352, "end": 241056, "final_sigma": 0.12}
    res_pd2 = validate_training_config(pd2_cfg)
    assert res_pd2.schedule_config.entropy_anneal_start_frac == pytest.approx(0.30, abs=1e-4)
    assert res_pd2.schedule_config.entropy_anneal_end_frac == pytest.approx(0.90, abs=1e-4)
    sched_pd2 = CurriculumScheduler(res_pd2.schedule_config)
    # Match SonicFlashSACLearner._refresh_target_entropy_anneal: step = actor_updates * 2
    assert sched_pd2.entropy_progress_for_actor_updates(40176) == pytest.approx(0.0)
    assert sched_pd2.entropy_progress_for_actor_updates(80352) == pytest.approx(0.5, abs=1e-4)
    assert sched_pd2.entropy_progress_for_actor_updates(120528) == pytest.approx(1.0)

    # 2. schedule.min_entropy_start_frac=0.45 is enforced.
    min_f = _minimal_cfg(core_index=str(core_path), core_sha256=core_sha, total_updates=1000)
    min_f["schedule"] = {"min_entropy_start_frac": 0.45}
    with pytest.raises(ValueError, match="start_frac=0.300 < 0.450"):
        validate_training_config(min_f)

    # 3. Conflicting schedule.per_alpha_end=0.1 vs c51_per.alpha=0.6 is rejected.
    conf_per = _minimal_cfg(core_index=str(core_path), core_sha256=core_sha)
    conf_per["schedule"] = {"per_alpha_end": 0.1}
    with pytest.raises(ValueError, match="Conflicting schedule.per_alpha_end"):
        validate_training_config(conf_per)

    # 4. beta_anneal_steps=0 returns beta_start (matching c51_per.py).
    sc_zero = CurriculumScheduler(
        TrainingScheduleConfig(
            progress_clock="updates",
            total_updates=100,
            per_beta_start=0.4,
            per_beta_end=1.0,
            per_beta_anneal_steps=0,
        )
    )
    assert sc_zero.per_beta_at(50) == pytest.approx(0.4)

    # 5. Live before_update_sample + verify_live_device_state against real C51PrioritizedSampler!
    from flashmimic.algorithms.c51_per import C51PrioritizedSampler, parse_c51_per_config

    per_cfg = parse_c51_per_config(
        {
            "enabled": True,
            "k_cand": 4,
            "alpha": 0.60,
            "alpha_start": 0.25,
            "alpha_anneal_steps": 350,
            "beta_start": 0.40,
            "beta_end": 1.00,
            "beta_anneal_steps": 1000,
        }
    )
    per = C51PrioritizedSampler(capacity=64, batch_size=8, cfg=per_cfg, device=torch.device("cpu"), seed=42)
    sc = CurriculumScheduler(
        TrainingScheduleConfig(
            progress_clock="updates",
            total_updates=1000,
            per_alpha_start=0.25,
            per_alpha_end=0.60,
            per_alpha_anneal_steps=350,
            per_beta_start=0.40,
            per_beta_end=1.00,
            per_beta_anneal_steps=1000,
        )
    )
    sc.before_update_sample(175, per=per)
    sc.record_step(critic_updates_delta=175, total_critic_updates=175)
    live = sc.verify_live_device_state(per=per)
    assert live["per_alpha"] == pytest.approx(0.425, abs=1e-6)
    assert live["per_beta"] == pytest.approx(0.505, abs=1e-6)

    # PD2 learner entropy phase (pre_step at last_epoch=60000 vs post_step at 60001) + NaN rejection.
    from flashmimic.algorithms.flashsac_learner import SonicFlashSACLearner

    real_learner = SonicFlashSACLearner(
        obs_dim=16,
        action_dim=29,
        critic_obs_dim=16,
        device="cpu",
        use_amp=False,
        use_compile=False,
        actor_hidden_dim=16,
        critic_hidden_dim=16,
        actor_num_blocks=1,
        critic_num_blocks=1,
        actor_update_every=2,
    )
    real_learner.configure_target_entropy_anneal({"start": 80352, "end": 241056, "final_sigma": 0.12})
    init_ent = float(real_learner.target_entropy)
    fin_ent = float(real_learner.target_entropy_anneal["final"])
    ep60k = sched_pd2.entropy_progress_for_actor_updates(60000)
    assert ep60k is not None
    val60k = init_ent + ep60k * (fin_ent - init_ent)
    real_learner.actor_scheduler.last_epoch = 60000
    real_learner._refresh_target_entropy_anneal()
    obs_pre = sched_pd2.verify_live_device_state(learner=real_learner, entropy_phase="pre_step")
    assert obs_pre["target_entropy"] == pytest.approx(val60k, abs=1e-5)
    # Simulate actor_scheduler.step() advancing last_epoch -> 60001: post_step still verifies consumed step 60000.
    real_learner.actor_scheduler.last_epoch = 60001
    obs_post = sched_pd2.verify_live_device_state(learner=real_learner, entropy_phase="post_step")
    assert obs_post["target_entropy"] == pytest.approx(val60k, abs=1e-5)
    # NaN in live tensor must raise RuntimeError.
    real_learner._target_entropy_tensor.fill_(float("nan"))
    with pytest.raises(RuntimeError, match="Non-finite"):
        sched_pd2.verify_live_device_state(learner=real_learner, entropy_phase="post_step")


# ---------------------------------------------------------------------------
# 9. Terrain knots check, delay check, collapse, sync error, override & seed
# ---------------------------------------------------------------------------


def test_terrain_delay_collapse_sync_overrides_and_seed(tmp_path: Path) -> None:
    """Verify live knots mismatch rejection, delay buffer check, real done collapse, CUDA RuntimeError propagation, override & seed."""
    core_path, core_sha = _write_core_index(tmp_path)

    # FlatTerrainMixedSampling with mismatched knots (default 0.50) vs anneal schedule is rejected by runner.
    def _add_terrain_layout(d: dict, *, actor_blind: bool = True) -> dict:
        obs_c = d["env"]["observations"]["critic"]["terms"]
        obs_c["terrain_height_scan"] = {"func": "terrain_height_scan", "params": {"nx": 11, "ny": 11}, "history_length": 1}
        obs_c["terrain_boxes"] = {"func": "terrain_boxes", "params": {"num_slots": 12}, "history_length": 1}
        rbt_kw = d["algo"]["algo_params"]["replay_batch_transform"]["kwargs"]
        rbt_kw["critic_terms"] = list(rbt_kw["critic_terms"]) + [
            ["terrain_height_scan", 1],
            ["terrain_boxes", 1],
        ]
        if not actor_blind:
            d["algo"]["algo_params"]["actor_config"]["kwargs"]["height_scan_dim"] = 121
            d["env"]["observations"].setdefault("actor", {}).setdefault("terms", {})["terrain_height_scan"] = {
                "func": "terrain_height_scan", "params": {"nx": 11, "ny": 11}, "history_length": 1
            }
            rbt_kw["actor_terms"] = list(rbt_kw["actor_terms"]) + [["terrain_height_scan", 1]]
        else:
            d["algo"]["algo_params"]["actor_config"]["kwargs"]["height_scan_dim"] = 0
        return d

    terr_cfg = _add_terrain_layout(
        _minimal_cfg(
            core_index=str(core_path),
            core_sha256=core_sha,
            terrain_prob_knots=[list(k) for k in ANNEAL_FLAT_KNOTS],
            control_delay_prob=0.15,
            control_delay_ramp=[0.30, 0.70],
        ),
        actor_blind=True,
    )
    terr_cfg["flashmimic"].update(
        {
            "sampler": "FlatTerrainMixedSampling",
            "actor_blind_terrain": True,
            "height_noise_max": 0.01,
            "use_terrain_ground_z": True,
            "terrain_termination": True,
        }
    )
    res_terr = validate_training_config(terr_cfg, require_runnable=True)
    assert res_terr.raw_config["flashmimic"]["actor_blind_terrain"] is True
    assert res_terr.raw_config["flashmimic"]["height_noise_max"] == pytest.approx(0.01)

    flat_ends = np.cumsum([100] * 8)
    terr_ends = np.cumsum([100] * 4)
    flat_s_v1 = PrototypeCriticalSampling(torch.zeros((int(flat_ends[-1]), WIDTH)), flat_ends, core_path, num_envs=4, core_sha256=core_sha)
    flat_s = PrototypeCriticalSampling(
        torch.zeros((int(flat_ends[-1]), WIDTH)), flat_ends, core_path, num_envs=4, core_sha256=core_sha, schedule_mode="hard_tail"
    )
    terr_s = SourceBalancedCriticalSampling(torch.zeros((int(terr_ends[-1]), WIDTH)), terr_ends, num_envs=4, family_ids=[0, 0, 1, 2])
    # Verify inner flat_sampler schedule_mode mismatch ('v1' vs 'v3') is caught!
    bad_inner_mode = FlatTerrainMixedSampling(
        flat_s_v1, terr_s, flat_clip_count=len(flat_ends), flat_total_frames=int(flat_ends[-1]), terrain_prob_knots=ANNEAL_FLAT_KNOTS
    )
    bad_inner_world = types.SimpleNamespace(sampler=bad_inner_mode, acc_weight=torch.zeros(1), delay_prob_t=torch.zeros(()))
    dummy_agent = types.SimpleNamespace(updates_per_env_step=2, updates=0, env_steps=0, advance=lambda w, g, o: None)
    with pytest.raises(RuntimeError, match="inner flat_sampler schedule_mode"):
        TrainingRunner(res_terr, world=bad_inner_world, graph=object(), agent=dummy_agent, sync_fn=lambda: None).run(max_env_steps=1)

    bad_mixed = FlatTerrainMixedSampling(
        flat_s,
        terr_s,
        flat_clip_count=len(flat_ends),
        flat_total_frames=int(flat_ends[-1]),
        terrain_prob_start=0.50,
        terrain_prob_end=0.50,
    )  # knots mismatch!
    bad_world = types.SimpleNamespace(
        sampler=bad_mixed,
        acc_weight=torch.zeros(1),
        delay_prob_t=torch.zeros(()),
        set_delay_prob=lambda p: None,
    )
    with pytest.raises(RuntimeError, match="prob_knots"):
        TrainingRunner(res_terr, world=bad_world, graph=object(), agent=dummy_agent, sync_fn=lambda: None).run(max_env_steps=1)

    # Delay active in schedule but world.delay_prob_t is None or attribute missing -> rejected.
    good_mixed = FlatTerrainMixedSampling(
        flat_s,
        terr_s,
        flat_clip_count=len(flat_ends),
        flat_total_frames=int(flat_ends[-1]),
        terrain_prob_knots=ANNEAL_FLAT_KNOTS,
    )
    no_delay_world = types.SimpleNamespace(sampler=good_mixed, acc_weight=torch.zeros(1), delay_prob_t=None)
    with pytest.raises(RuntimeError, match="delay_prob_t is None"):
        TrainingRunner(res_terr, world=no_delay_world, graph=object(), agent=dummy_agent, sync_fn=lambda: None).run(max_env_steps=1)
    no_delay_attr = types.SimpleNamespace(sampler=good_mixed, acc_weight=torch.zeros(1))
    with pytest.raises(RuntimeError, match="delay_prob_t is None"):
        TrainingRunner(res_terr, world=no_delay_attr, graph=object(), agent=dummy_agent, sync_fn=lambda: None).run(max_env_steps=1)

    # terrain_prob_start/end/ramp_frac converts into exact knots (not dropped to 0.50),
    # missing terrain_pack fails before backend, and non-blind terrain requires height_scan_dim == 121 + mirror.
    ramp_cfg = _add_terrain_layout(_minimal_cfg(core_index=str(core_path), core_sha256=core_sha), actor_blind=True)
    ramp_cfg["flashmimic"].update(
        {
            "terrain_enabled": True,
            "sampler": "FlatTerrainMixedSampling",
            "actor_blind_terrain": True,
            "terrain_prob_start": 0.17,
            "terrain_prob_end": 0.07,
            "terrain_ramp_frac": [0.0, 1.0],
        }
    )
    res_ramp = validate_training_config(ramp_cfg, require_runnable=True)
    assert res_ramp.schedule_config.terrain_prob_knots == ((0.0, 0.17), (1.0, 0.07))
    assert CurriculumScheduler(res_ramp.schedule_config).terrain_prob_at(1.0) == pytest.approx(0.07)
    # Missing terrain_pack fails BEFORE calling backend!
    with pytest.raises(ValueError, match="assets.terrain_pack"):
        build_native_world_factory(AssetSpec(motion_ref=torch.zeros((10, WIDTH)), motion_ends=np.array([10])))(res_ramp)
    # Non-blind terrain with height_scan_dim=0 fails require_runnable=True!
    nonblind = json.loads(json.dumps(ramp_cfg))
    nonblind["flashmimic"]["actor_blind_terrain"] = False
    with pytest.raises(ValueError, match="height_scan_dim"):
        validate_training_config(nonblind, require_runnable=True)

    # Real per-lane world.done episode collapse caught cleanly even when k>1 skips multiples.
    ok_cfg = _minimal_cfg(core_index=str(core_path), core_sha256=core_sha, updates_per_env_step=2)
    res_ok = validate_training_config(ok_cfg, require_runnable=True)
    collapse_world = types.SimpleNamespace(
        sampler=flat_s,
        acc_weight=torch.zeros(1),
        delay_prob_t=torch.zeros(()),
        done=torch.ones(4, dtype=torch.bool),  # every lane fails on step 1 -> mean length = 1.0!
    )
    collapse_world.set_delay_prob = lambda p: collapse_world.delay_prob_t.fill_(p)

    class _StepAgent:
        updates_per_env_step = 2
        updates = 0
        env_steps = 0

        def advance(self, w, g, ov):
            g.replay()
            self.env_steps += 1
            self.updates += 2

    with pytest.raises(RuntimeError, match="Collapsed episodes"):
        TrainingRunner(
            res_ok,
            world=collapse_world,
            graph=types.SimpleNamespace(replay=lambda: None),
            agent=_StepAgent(),
            sync_fn=lambda: None,
            prefill_to_learning_starts=False,
            log_interval_env_steps=3,
            collapse_min_env_steps=2,
            collapse_min_mean_length=2.0,
        ).run(max_env_steps=10)

    # CUDA synchronize() RuntimeError is propagated (never swallowed).
    def _boom_sync():
        raise RuntimeError("CUDA error: device-side assert triggered")

    with pytest.raises(RuntimeError, match="device-side assert"):
        TrainingRunner(
            res_ok,
            world=collapse_world,
            graph=types.SimpleNamespace(replay=lambda: None),
            agent=_StepAgent(),
            sync_fn=_boom_sync,
            prefill_to_learning_starts=False,
        ).run(max_env_steps=2)

    # env_overrides smuggling flashmimic.typo or typo leaf inside env.actions.joint_pos must fail closed.
    smuggle = _minimal_cfg(core_index=str(core_path), core_sha256=core_sha)
    smuggle["env_overrides"] = {"flashmimic.typo": 123}
    with pytest.raises(ValueError, match="must start with 'env.'"):
        validate_training_config(smuggle)

    leaf_typo = _minimal_cfg(core_index=str(core_path), core_sha256=core_sha)
    leaf_typo["env_overrides"] = {"env.actions.joint_pos.normalized_action_gaim": 99}
    with pytest.raises(ValueError, match="normalized_action_gaim"):
        validate_training_config(leaf_typo)

    # env.control_delay_prob=0.8 conflicting with flashmimic.control_delay_prob=0.0 is rejected.
    delay_conf = _minimal_cfg(core_index=str(core_path), core_sha256=core_sha, control_delay_prob=0.0)
    delay_conf["env"]["control_delay_prob"] = 0.8
    with pytest.raises(ValueError, match="Conflicting env.control_delay_prob"):
        validate_training_config(delay_conf)

    # Explicit seed=7 and config-only algo.seed=7 both propagate uniformly to algo, env, and mirror_seed.
    seeded = validate_training_config(ok_cfg, seed=7, require_runnable=True)
    assert seeded.seed == 7
    assert seeded.raw_config["algo"]["seed"] == 7
    assert seeded.raw_config["env"]["seed"] == 7
    assert seeded.mirror_seed == 147009 + 7 - 42
    assert seeded.raw_config["algo"]["algo_params"]["replay_batch_transform"]["kwargs"]["seed"] == 147009 + 7 - 42

    cfg_seeded = _minimal_cfg(core_index=str(core_path), core_sha256=core_sha, seed=7)
    res_cfg_seeded = validate_training_config(cfg_seeded, require_runnable=True)
    assert res_cfg_seeded.mirror_seed == 147009 + 7 - 42

    # _seed_all_rngs seeds Python random, NumPy, and Torch identically.
    import random
    from flashmimic.engine.runner import _seed_all_rngs

    _seed_all_rngs(7)
    s_a = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))
    _seed_all_rngs(7)
    s_b = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))
    assert s_a == s_b


# ---------------------------------------------------------------------------
# 10. Core-index integrity, terrain asset layout, SWA dedup, and delay precedence
# ---------------------------------------------------------------------------


def test_core_index_bypasses_and_mode_conflict(tmp_path: Path) -> None:
    """Reject missing SHA, tensor manifest order mismatch, swapped core, and schedule mode conflict."""
    idx_doc = {"eligible": [0, 1, 2, 3], "core": [0]}
    idx_bytes = json.dumps(idx_doc).encode("utf-8")
    idx_path = tmp_path / "core4.json"
    idx_path.write_bytes(idx_bytes)
    idx_sha = hashlib.sha256(idx_bytes).hexdigest()

    # 1. Missing source_core_sha256 rejected on EVERY path (verify_paths=False + require_runnable=True,
    #    TrainingRunner, AND direct factory)!
    no_sha_cfg = _minimal_cfg(core_index=str(idx_path), core_sha256=idx_sha)
    no_sha_cfg["flashmimic"].pop("source_core_sha256")
    with pytest.raises(ValueError, match="source_core_sha256"):
        validate_training_config(no_sha_cfg, verify_paths=False, require_runnable=True)
    res_schema_only = validate_training_config(no_sha_cfg, verify_paths=False, require_runnable=False)
    assert res_schema_only.core_index_status == "unverified_path"
    with pytest.raises(ValueError, match="source_core_sha256"):
        TrainingRunner(res_schema_only, world=object(), graph=object())
    ref4 = torch.zeros((400, WIDTH))
    ends4 = np.array([100, 200, 300, 400], dtype=np.int64)
    with pytest.raises(ValueError, match="source_core_sha256"):
        build_direct_world_factory(
            AssetSpec(backend="direct", motion_ref=ref4, motion_ends=ends4, corpus_clip_ids=[0, 1, 2, 3])
        )(res_schema_only)

    # Valid verify_paths=False WITH valid SHA upgrades cleanly to verified inside TrainingRunner.__init__!
    with_sha_cfg = _minimal_cfg(core_index=str(idx_path), core_sha256=idx_sha)
    res_unver_ok = validate_training_config(with_sha_cfg, verify_paths=False, require_runnable=True)
    assert res_unver_ok.core_index_status == "unverified_path"
    r_upg = TrainingRunner(res_unver_ok, world=object(), graph=object())
    assert r_upg.resolved.core_index_status == "verified"
    assert r_upg.resolved.core_index_meta is not None
    assert r_upg.resolved.core_index_meta["core_positions"] == [0]

    # 2. Tensor branch MUST read & cross-check motion_manifest_path AND reject unbound monotonic IDs!
    res_valid = validate_training_config(with_sha_cfg, require_runnable=True)
    bad_manifest = tmp_path / "manifest_swapped.json"
    bad_manifest.write_text(
        json.dumps({"clips": [{"clip_id": 1}, {"clip_id": 0}, {"clip_id": 2}, {"clip_id": 3}]}),
        encoding="utf-8",
    )
    # 2a. Tensor + ends=[100,200,300,400] + manifest=[1,0,2,3] must be rejected.
    with pytest.raises(ValueError, match="clip-ID order"):
        build_direct_world_factory(
            AssetSpec(backend="direct", motion_ref=ref4, motion_ends=ends4, motion_manifest_path=bad_manifest)
        )(res_valid)
    # 2b. Cross-check conflict between corpus_clip_ids=[0,1,2,3] and manifest=[1,0,2,3] MUST fail!
    with pytest.raises(ValueError, match="Conflicting clip-ID order"):
        build_direct_world_factory(
            AssetSpec(
                backend="direct", motion_ref=ref4, motion_ends=ends4,
                corpus_clip_ids=[0, 1, 2, 3], motion_manifest_path=bad_manifest,
            )
        )(res_valid)
    # 2c. Monotonic [10,20,30,40] without explicit corpus_clip_ids/manifest/digest MUST fail!
    mono_bytes = json.dumps({"eligible": [10, 20, 30, 40], "core": [10]}).encode("utf-8")
    mono_p = tmp_path / "mono.json"
    mono_p.write_bytes(mono_bytes)
    mono_sha = hashlib.sha256(mono_bytes).hexdigest()
    res_mono = validate_training_config(_minimal_cfg(core_index=str(mono_p), core_sha256=mono_sha), require_runnable=True)
    with pytest.raises(ValueError, match="monotonic IDs alone do not prove"):
        build_direct_world_factory(AssetSpec(backend="direct", motion_ref=ref4, motion_ends=ends4))(res_mono)

    # 3. Instance-level core swap (same eligible, same mode, core=[3] instead of [0]) rejected on flat & mixed!
    swap_bytes = json.dumps({"eligible": [0, 1, 2, 3], "core": [3]}).encode("utf-8")
    swap_p = tmp_path / "core_swapped.json"
    swap_p.write_bytes(swap_bytes)
    swap_sha = hashlib.sha256(swap_bytes).hexdigest()
    swapped_sampler = PrototypeCriticalSampling(
        ref4, ends4, swap_p, num_envs=4, core_sha256=swap_sha, schedule_mode="hard_tail"
    )
    swapped_world = types.SimpleNamespace(sampler=swapped_sampler, acc_weight=torch.zeros(1), delay_prob_t=torch.zeros(()))
    dummy_agent = types.SimpleNamespace(updates_per_env_step=2, updates=0, env_steps=0, advance=lambda w, g, o: None)
    with pytest.raises(RuntimeError, match="_core_list="):
        TrainingRunner(res_valid, world=swapped_world, graph=object(), agent=dummy_agent, sync_fn=lambda: None).run(max_env_steps=1)

    # Mixed flat_sampler core swap ALSO rejected!
    terr_cfg = _minimal_cfg(
        core_index=str(idx_path), core_sha256=idx_sha, terrain_prob_knots=[list(k) for k in ANNEAL_FLAT_KNOTS]
    )
    terr_cfg["flashmimic"].update({"sampler": "FlatTerrainMixedSampling", "actor_blind_terrain": True})
    res_terr_s = validate_training_config(terr_cfg, require_runnable=False)
    terr_s = SourceBalancedCriticalSampling(torch.zeros((200, WIDTH)), np.array([100, 200]), num_envs=4, family_ids=[0, 1])
    mixed_swapped = FlatTerrainMixedSampling(
        swapped_sampler, terr_s, flat_clip_count=4, flat_total_frames=400, terrain_prob_knots=ANNEAL_FLAT_KNOTS
    )
    mixed_world = types.SimpleNamespace(sampler=mixed_swapped, acc_weight=torch.zeros(1), delay_prob_t=torch.zeros(()))
    with pytest.raises(RuntimeError, match="_core_list="):
        TrainingRunner(res_terr_s, world=mixed_world, graph=object(), agent=dummy_agent, sync_fn=lambda: None).run(max_env_steps=1)

    # 4. Conflicting engine source_schedule_mode='hard_tail' vs schedule.sampler_schedule_mode='standard' raises ValueError!
    mode_conflict = _minimal_cfg(core_index=str(idx_path), core_sha256=idx_sha)
    mode_conflict["flashmimic"]["source_schedule_mode"] = "hard_tail"
    mode_conflict["schedule"] = {"sampler_schedule_mode": "standard"}
    with pytest.raises(ValueError, match="Conflicting"):
        validate_training_config(mode_conflict)


def test_terrain_assets_deep_layout_and_pre_backend_validation(tmp_path: Path) -> None:
    """Validate split/slots/terrain_sampler pre-backend and 121D/1870/2320 terrain layout."""
    idx_bytes = json.dumps({"eligible": [0, 1, 2, 3], "core": [0]}).encode("utf-8")
    idx_p = tmp_path / "core4.json"
    idx_p.write_bytes(idx_bytes)
    idx_sha = hashlib.sha256(idx_bytes).hexdigest()

    from flashmimic.config import load_config

    base_doc = load_config(ROOT / "configs/g1_default.yaml")
    base_doc["flashmimic"] = {
        "robot": "g1_29dof",
        "progress_clock": "updates",
        "total_updates": 1000,
        "updates_per_env_step": 2,
        "terrain_enabled": True,
        "terrain_box_slots": 12,
        "actor_blind_terrain": False,
        "terrain_prob_knots": [list(k) for k in ANNEAL_FLAT_KNOTS],
        "sampler": "FlatTerrainMixedSampling",
        "source_core_index": str(idx_p),
        "source_core_sha256": idx_sha,
        "source_schedule_mode": "hard_tail",
        "control_delay_prob": 0.15,
        "control_delay_ramp": [0.30, 0.70],
    }
    base_doc["env"]["control_delay_prob"] = 0.15
    base_doc["env"]["control_delay_ramp"] = [0.30, 0.70]
    base_doc["algo"]["algo_params"]["temp_target_entropy_anneal"] = {"start": 300, "end": 900, "final_sigma": 0.12}
    base_doc["algo"]["algo_params"]["residual_action_acc_ramp"] = {"start": 750, "end": 1000, "terms": {"residual_action_acc_l2": {"initial": 0.0, "final": -0.025}}}

    # Counterexample A: flat default mirror + height_scan_dim=1 must fail require_runnable.
    bad_hsd1 = json.loads(json.dumps(base_doc))
    bad_hsd1["algo"]["algo_params"]["actor_config"]["kwargs"]["height_scan_dim"] = 1
    with pytest.raises(ValueError, match="must be 121"):
        validate_training_config(bad_hsd1, require_runnable=True)

    # Counterexample B: height_scan_dim=121 with flat 1749/2043 mirror must fail.
    bad_flat_mirror = json.loads(json.dumps(base_doc))
    bad_flat_mirror["algo"]["algo_params"]["actor_config"]["kwargs"]["height_scan_dim"] = 121
    with pytest.raises(ValueError, match="replay_batch_transform"):
        validate_training_config(bad_flat_mirror, require_runnable=True)

    # Complete non-blind terrain config passes and reports manifest actor_dim=1870, critic_dim=2320.
    good_terr = json.loads(json.dumps(base_doc))
    good_terr["algo"]["algo_params"]["actor_config"]["kwargs"].update(
        height_scan_dim=121, height_hidden_dim=256, height_gate_init=0.0
    )
    hscan_meta = {"func": "terrain_height_scan", "params": {"nx": 11, "ny": 11}, "history_length": 1}
    good_terr["env"]["observations"].setdefault("actor", {}).setdefault("terms", {})["terrain_height_scan"] = hscan_meta
    good_terr["env"]["observations"]["critic"]["terms"]["terrain_height_scan"] = hscan_meta
    good_terr["env"]["observations"]["critic"]["terms"]["terrain_boxes"] = {
        "func": "terrain_boxes", "params": {"num_slots": 12}, "history_length": 1
    }
    rbt_kw = good_terr["algo"]["algo_params"]["replay_batch_transform"]["kwargs"]
    rbt_kw["actor_terms"] = list(rbt_kw["actor_terms"]) + [["terrain_height_scan", 1]]
    rbt_kw["critic_terms"] = list(rbt_kw["critic_terms"]) + [
        ["terrain_height_scan", 1],
        ["terrain_boxes", 1],
    ]
    res_nb = validate_training_config(good_terr, require_runnable=True)
    assert res_nb.actor_dim == 1870 and res_nb.critic_dim == 2320
    assert res_nb.to_manifest()["actor_dim"] == 1870 and res_nb.to_manifest()["critic_dim"] == 2320

    # height_scan_grid=[9, 9] (produces 1830/2280), missing joint_names, and dropped actor_terms[0] must fail.
    bad_grid9 = json.loads(json.dumps(good_terr))
    bad_grid9["algo"]["algo_params"]["replay_batch_transform"]["kwargs"]["height_scan_grid"] = [9, 9]
    with pytest.raises(ValueError, match="height_scan_grid|1830"):
        validate_training_config(bad_grid9, require_runnable=True)

    bad_no_jnames = json.loads(json.dumps(good_terr))
    bad_no_jnames["algo"]["algo_params"]["replay_batch_transform"]["kwargs"].pop("joint_names")
    with pytest.raises(ValueError, match="joint_names"):
        validate_training_config(bad_no_jnames, require_runnable=True)

    bad_drop_first_actor = json.loads(json.dumps(good_terr))
    bad_drop_first_actor["algo"]["algo_params"]["replay_batch_transform"]["kwargs"]["actor_terms"].pop(0)
    with pytest.raises(ValueError, match="1840 != expected 1870"):
        validate_training_config(bad_drop_first_actor, require_runnable=True)

    # Blind terrain with height_scan_dim=121 is rejected.
    bad_blind = json.loads(json.dumps(good_terr))
    bad_blind["flashmimic"]["actor_blind_terrain"] = True
    with pytest.raises(ValueError, match="must be 0 for actor_blind_terrain"):
        validate_training_config(bad_blind, require_runnable=True)

    # Asset pre-backend checks: 6 clips x 100 frames, flat=4/400 (all fail before entering any backend).
    ref6 = torch.zeros((600, WIDTH))
    ends6 = np.array([100, 200, 300, 400, 500, 600], dtype=np.int64)
    terr_s_ok = SourceBalancedCriticalSampling(torch.zeros((200, WIDTH)), np.array([100, 200]), num_envs=4, family_ids=[0, 1])

    def _make_pack(slots: int = 12, n_clips: int = 6):
        return types.SimpleNamespace(
            num_slots=slots,
            clip_to_row=torch.tensor([0, 0, 0, 0, 1, 2][:n_clips], dtype=torch.int32),
            table_pos=torch.zeros((3, slots, 3)),
            table_quat=torch.zeros((3, slots, 4)),
            table_rot=torch.zeros((3, slots, 3, 3)),
            table_half=torch.zeros((3, slots, 3)),
            table_rbound=torch.zeros((3, slots)),
            table_active=torch.zeros((3, slots)),
        )

    bad_specs = [
        ("bad_frame_split_399", AssetSpec(backend="direct", motion_ref=ref6, motion_ends=ends6, corpus_clip_ids=[0, 1, 2, 3], terrain_pack=_make_pack(12), terrain_sampler=terr_s_ok, flat_clip_count=4, flat_total_frames=399)),
        ("bad_pack_slots_3", AssetSpec(backend="direct", motion_ref=ref6, motion_ends=ends6, corpus_clip_ids=[0, 1, 2, 3], terrain_pack=_make_pack(3), terrain_sampler=terr_s_ok, flat_clip_count=4, flat_total_frames=400)),
        ("bad_terrain_sampler_obj", AssetSpec(backend="direct", motion_ref=ref6, motion_ends=ends6, corpus_clip_ids=[0, 1, 2, 3], terrain_pack=_make_pack(12), terrain_sampler=object(), flat_clip_count=4, flat_total_frames=400)),
        ("bad_terr_split_50_200", AssetSpec(backend="direct", motion_ref=ref6, motion_ends=ends6, corpus_clip_ids=[0, 1, 2, 3], terrain_pack=_make_pack(12), terrain_sampler=Sampling(torch.zeros((200, WIDTH)), np.array([50, 200])), flat_clip_count=4, flat_total_frames=400)),
        ("bad_terr_oob_100_300", AssetSpec(backend="direct", motion_ref=ref6, motion_ends=ends6, corpus_clip_ids=[0, 1, 2, 3], terrain_pack=_make_pack(12), terrain_sampler=Sampling(torch.zeros((300, WIDTH)), np.array([100, 300])), flat_clip_count=4, flat_total_frames=400)),
    ]
    for _label, spec_bad in bad_specs:
        with pytest.raises(ValueError):
            build_direct_world_factory(spec_bad)(res_nb)
        with pytest.raises(ValueError):
            build_native_world_factory(spec_bad)(res_nb)


def test_swa_dedup_final_nan_and_explicit_zero_delay(tmp_path: Path) -> None:
    """Verify no-actor final SWA dedup, empty callback receipt rejection, short-run final NaN check, and explicit 0 delay conflict."""
    core_path, core_sha = _write_core_index(tmp_path)

    # 1. No actor + swa_update_steps=[2,4,5] + max_updates=5 -> triggers=[2,4,5] (not [2,4,5,5]),
    #    empty {} callback receipt must not mark captured_weights=True.
    cfg = _minimal_cfg(core_index=str(core_path), core_sha256=core_sha, updates_per_env_step=1, total_updates=5)
    cfg["flashmimic"]["swa_clock"] = "updates"
    cfg["flashmimic"]["swa_update_steps"] = [2, 4, 5]
    res = validate_training_config(cfg, require_runnable=True)

    ref8 = torch.zeros((800, WIDTH))
    world = types.SimpleNamespace(
        sampler=PrototypeCriticalSampling(ref8, np.cumsum([100] * 8), core_path, num_envs=4, core_sha256=core_sha, schedule_mode="hard_tail"),
        acc_weight=torch.zeros(1),
        delay_prob_t=torch.zeros(()),
    )
    world.set_delay_prob = lambda p: world.delay_prob_t.fill_(p)

    class _UnitAgent:
        def __init__(self, learner=None):
            self.updates_per_env_step = 1
            self.updates = 0
            self.env_steps = 0
            self.learner = learner

        def advance(self, w, g, ov):
            self.env_steps += 1
            self.updates += 1

    cb_updates: list[int] = []
    out_none = TrainingRunner(
        res, world=world, graph=object(), agent=_UnitAgent(), sync_fn=lambda: None, prefill_to_learning_starts=False,
        on_swa_snapshot=lambda m, a: (cb_updates.append(m["critic_updates"]), None)[1],
    ).run(max_updates=5)
    assert [m["critic_updates"] for m in out_none.swa_triggers] == [2, 4, 5]
    assert cb_updates == [2, 4, 5]
    assert out_none.swa_snapshots == []

    # Empty dict {} receipt MUST NOT set captured_weights=True!
    out_empty = TrainingRunner(
        res, world=world, graph=object(), agent=_UnitAgent(), sync_fn=lambda: None, prefill_to_learning_starts=False,
        on_swa_snapshot=lambda m, a: {},
    ).run(max_updates=5)
    assert [m["critic_updates"] for m in out_empty.swa_triggers] == [2, 4, 5]
    assert out_empty.swa_snapshots == []

    # Non-empty valid receipt dict DOES capture!
    out_receipt = TrainingRunner(
        res, world=world, graph=object(), agent=_UnitAgent(), sync_fn=lambda: None, prefill_to_learning_starts=False,
        on_swa_snapshot=lambda m, a: {"path": f"swa_{m['critic_updates']}.pt"},
    ).run(max_updates=5)
    assert [s["critic_updates"] for s in out_receipt.swa_snapshots] == [2, 4, 5]
    assert all(s["captured_weights"] is True for s in out_receipt.swa_snapshots)

    # 2. Short run (2 updates < default log_interval=50) must still catch NaN _target_entropy_tensor at final sync.
    from flashmimic.algorithms.flashsac_learner import SonicFlashSACLearner

    nan_learner = SonicFlashSACLearner(
        obs_dim=16,
        action_dim=29,
        critic_obs_dim=16,
        device="cpu",
        use_amp=False,
        use_compile=False,
        actor_hidden_dim=16,
        critic_hidden_dim=16,
        actor_num_blocks=1,
        critic_num_blocks=1,
    )
    nan_learner.configure_target_entropy_anneal({"start": 300, "end": 900, "final_sigma": 0.12})
    nan_learner.actor_scheduler.last_epoch = 2
    nan_learner._target_entropy_tensor.fill_(float("nan"))
    with pytest.raises(RuntimeError, match="Non-finite"):
        TrainingRunner(
            res, world=world, graph=object(), agent=_UnitAgent(learner=nan_learner),
            sync_fn=lambda: None, prefill_to_learning_starts=False, log_interval_env_steps=50,
        ).run(max_updates=2)

    # 3. Distinguish inherited base default 0.0 (allowed) vs explicit env_overrides['env.control_delay_prob']=0.0 (conflict).
    base = _minimal_base_cfg("g1_29dof")
    base["env"]["control_delay_prob"] = 0.0
    robust_ov = {
        "algo": {"num_envs": 1024, "batch_size": 2048, "updates_per_env_step": 2, "updates_per_step": 1},
        "flashmimic": {
            "robot": "g1_29dof", "progress_clock": "updates", "total_updates": 1000,
            "updates_per_env_step": 2, "sampler": "PrototypeCriticalSampling",
            "source_core_index": str(core_path), "source_core_sha256": core_sha,
            "control_delay_prob": 0.15, "control_delay_ramp": [0.30, 0.70],
        },
    }
    res_robust = validate_training_config(robust_ov, base_config=base, require_runnable=True)
    assert res_robust.raw_config["env"]["control_delay_prob"] == pytest.approx(0.15)

    robust_conflict = json.loads(json.dumps(robust_ov))
    robust_conflict["env_overrides"] = {"env.control_delay_prob": 0.0}
    with pytest.raises(ValueError, match="Conflicting.*control_delay_prob"):
        validate_training_config(robust_conflict, base_config=base, require_runnable=True)
    with pytest.raises(ValueError, match="Conflicting.*control_delay_prob"):
        validate_training_config(robust_conflict, require_runnable=False)


# ---------------------------------------------------------------------------
# 11. Mirror future_frames, support_include_log_force, empty-CWD & CLI dispatch
# ---------------------------------------------------------------------------


def test_mirror_future_frames_fallback_and_support_log_force(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify future_frames=9 parity on real & fallback width checks and support_include_log_force=False rejection."""
    from flashmimic.algorithms.mirror import ReplayMirrorTransform
    from flashmimic.config import load_config

    idx_bytes = json.dumps({"eligible": [0, 1, 2, 3], "core": [0]}).encode("utf-8")
    idx_p = tmp_path / "core4.json"
    idx_p.write_bytes(idx_bytes)
    idx_sha = hashlib.sha256(idx_bytes).hexdigest()

    good_terr = load_config(ROOT / "configs/g1_default.yaml")
    good_terr["flashmimic"].update(
        {
            "robot": "g1_29dof",
            "progress_clock": "updates",
            "total_updates": 1000,
            "updates_per_env_step": 2,
            "terrain_enabled": True,
            "terrain_box_slots": 12,
            "actor_blind_terrain": False,
            "terrain_prob_knots": [list(k) for k in ANNEAL_FLAT_KNOTS],
            "sampler": "FlatTerrainMixedSampling",
            "source_core_index": str(idx_p),
            "source_core_sha256": idx_sha,
            "source_schedule_mode": "hard_tail",
        }
    )
    good_terr["algo"]["algo_params"]["temp_target_entropy_anneal"] = {
        "start": 300,
        "end": 900,
        "final_sigma": 0.12,
    }
    good_terr["algo"]["algo_params"]["residual_action_acc_ramp"] = {
        "start": 750,
        "end": 1000,
        "terms": {"residual_action_acc_l2": {"initial": 0.0, "final": -0.025}},
    }
    good_terr["algo"]["algo_params"]["actor_config"]["kwargs"].update(
        height_scan_dim=121, height_hidden_dim=256, height_gate_init=0.0
    )
    hscan_meta = {
        "func": "terrain_height_scan",
        "params": {"nx": 11, "ny": 11},
        "history_length": 1,
    }
    good_terr["env"]["observations"].setdefault("actor", {}).setdefault("terms", {})[
        "terrain_height_scan"
    ] = hscan_meta
    good_terr["env"]["observations"]["critic"]["terms"]["terrain_height_scan"] = hscan_meta
    good_terr["env"]["observations"]["critic"]["terms"]["terrain_boxes"] = {
        "func": "terrain_boxes",
        "params": {"num_slots": 12},
        "history_length": 1,
    }
    rbt_kw = good_terr["algo"]["algo_params"]["replay_batch_transform"]["kwargs"]
    rbt_kw["actor_terms"] = list(rbt_kw["actor_terms"]) + [
        ["terrain_height_scan", 1]
    ]
    rbt_kw["critic_terms"] = list(rbt_kw["critic_terms"]) + [
        ["terrain_height_scan", 1],
        ["terrain_boxes", 1],
    ]

    # future_frames=9 on compliant non-blind terrain config (supermimic_goal fixes GOAL_FRAMES=10).
    ff9 = json.loads(json.dumps(good_terr))
    ff9["algo"]["algo_params"]["replay_batch_transform"]["kwargs"]["future_frames"] = 9

    res_real = validate_training_config(ff9, verify_paths=True, require_runnable=True)
    assert res_real.actor_dim == 1870 and res_real.critic_dim == 2320
    tx_kw = dict(res_real.raw_config["algo"]["algo_params"]["replay_batch_transform"]["kwargs"])
    tx_kw["fused_cuda"] = False
    tx_kw["spec"] = G1
    tx = ReplayMirrorTransform(**tx_kw)
    assert len(tx._maps["actor"][0]) == 1870 and len(tx._maps["critic"][0]) == 2320

    # Pure-Python fallback path must also pass with exact 1870/2320.
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "flashmimic.algorithms.mirror", None)
        res_fallback = validate_training_config(ff9, verify_paths=True, require_runnable=True)
        assert res_fallback.actor_dim == 1870 and res_fallback.critic_dim == 2320

        bad_sfc = json.loads(json.dumps(ff9))
        bad_sfc["algo"]["algo_params"]["replay_batch_transform"]["kwargs"]["actor_terms"] = [
            ["sonic_future_command", 1],
            ["terrain_height_scan", 1],
        ]
        missing_sfc = check_runnable_completeness(bad_sfc, G1)
        assert any("643 != expected 1870" in m for m in missing_sfc)

    # support_include_log_force=False (env body_support unchanged) -> 2248 != 2320 on both paths.
    no_log = json.loads(json.dumps(good_terr))
    no_log["algo"]["algo_params"]["replay_batch_transform"]["kwargs"]["support_include_log_force"] = False
    with pytest.raises(ValueError, match="2248 != expected 2320"):
        validate_training_config(no_log, verify_paths=True, require_runnable=True)
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "flashmimic.algorithms.mirror", None)
        with pytest.raises(ValueError, match="2248 != expected 2320"):
            validate_training_config(no_log, verify_paths=True, require_runnable=True)


def test_config_schedule_preservation_empty_cwd_and_public_cli_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify config.py preserves schedule/ground_geom_names/flashmimic.tasks in empty CWD and CLI calls run_training."""
    from flashmimic.cli import train as train_cli
    from flashmimic.config import load_config

    # 1. Overlay with schedule section preserves schedule, base func namespace & ground_geom_names=['floor'] in empty CWD!
    ov = yaml.safe_load((ROOT / "configs/g1_default.yaml").read_text(encoding="utf-8"))
    ov["schedule"] = {"progress_clock": "updates", "total_updates": 267840, "min_entropy_start_frac": 0.25}
    ov_path = tmp_path / "custom_sched.yaml"
    ov_path.write_text(yaml.safe_dump(ov), encoding="utf-8")

    empty_cwd = tmp_path / "empty_dir"
    empty_cwd.mkdir()
    monkeypatch.chdir(empty_cwd)

    cfg = load_config(ov_path)
    assert cfg["schedule"]["progress_clock"] == "updates"
    assert cfg["schedule"]["min_entropy_start_frac"] == pytest.approx(0.25)
    bs = cfg["env"]["observations"]["critic"]["terms"]["body_support"]
    assert bs["func"] == "robot_body_support"
    assert bs["params"]["ground_geom_names"] == ["floor"]

    # Relative repo config name also resolves cleanly from empty CWD!
    cfg_rel = load_config("configs/t800_default.yaml")
    assert cfg_rel["flashmimic"]["robot"] == "engineai_t800_25dof"
    assert "final" not in cfg_rel["algo"]["algo_params"]["temp_target_entropy_anneal"]
    assert cfg_rel["algo"]["algo_params"]["temp_target_entropy_anneal"]["final_sigma"] == pytest.approx(0.12)

    # Unknown field in overlay fails closed in config.py too!
    bad_ov = dict(ov)
    bad_ov["flashmimic"] = dict(ov["flashmimic"], unknown_typo_key=1)
    bad_ov_p = tmp_path / "bad_ov.yaml"
    bad_ov_p.write_text(yaml.safe_dump(bad_ov), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown_typo_key"):
        load_config(bad_ov_p)

    # 2. Public flashmimic-train CLI validates & resolves all CLI flags cleanly from empty CWD.
    run_out = tmp_path / "run_out"
    manifest_p = tmp_path / "manifest.json"
    manifest_p.write_text("{}", encoding="utf-8")
    rc = train_cli.main(
        [
            "--config",
            "configs/g1_robust.yaml",
            "--backend",
            "native",
            "--motion-manifest",
            str(manifest_p),
            "--allow-uniform-fallback",
            "--progress-clock",
            "updates",
            "--seed",
            "77",
            "--max-updates",
            "8",
            "--max-env-steps",
            "4",
            "--output-dir",
            str(run_out),
            "--validate-only",
        ]
    )
    assert rc == 0
    manifest_out = json.loads((run_out / "resolved_manifest.json").read_text(encoding="utf-8"))
    assert manifest_out["seed"] == 77
    assert manifest_out["sampler_fallback"] is True
    assert manifest_out["schedule"]["progress_clock"] == "updates"
    assert manifest_out["output_dir"] == str(run_out)
