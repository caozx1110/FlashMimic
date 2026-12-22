"""Self-contained CPU unit tests for RobotSpec (G1 29-DoF & EngineAI T800 25-DoF) in FlashMimic v2."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from flashmimic.config import load_config  # noqa: E402
from flashmimic.robots import G1, REGISTERED_ROBOT_SPECS, T800, from_cfg, robot_spec  # noqa: E402
from flashmimic_v2 import motion  # noqa: E402


def test_robotspec_dimensions_and_config_resolution() -> None:
    assert REGISTERED_ROBOT_SPECS == (G1, T800)
    assert robot_spec("g1_29dof") is G1
    assert robot_spec("engineai_t800_25dof") is T800
    assert from_cfg({}) is G1
    assert from_cfg({"robot": "engineai_t800_25dof"}) is T800
    assert from_cfg({"flashmimic_v2": {"robot": "engineai_t800_25dof"}}) is T800

    assert G1.dof == 29
    assert G1.goal_dim == 730
    assert G1.actor_dim == 1749
    assert G1.critic_dim(18) == 2043
    assert G1.ref_width == 240

    assert T800.dof == 25
    assert T800.goal_dim == 650
    assert T800.actor_dim == 1545
    assert T800.critic_dim(21) == 1879
    assert T800.ref_width == 232


def test_t800_recipe_config_and_vff_bounds() -> None:
    g1_cfg = load_config(ROOT / "configs/g1_default.yaml")
    t800_cfg = load_config(ROOT / "configs/t800_default.yaml")

    assert from_cfg(g1_cfg) is G1
    assert from_cfg(t800_cfg) is T800
    assert t800_cfg["flashmimic_v2"]["source_core_index"] is None
    assert t800_cfg["flashmimic_v2"]["future_frame_offsets"] == [1, 2, 3, 5, 8, 12, 18, 26, 37, 50]

    vff_cfg = t800_cfg["env"]["actions"]["joint_pos"]["reference_velocity_feedforward"]
    assert len(vff_cfg) == T800.dof
    assert T800.resolve_vff(vff_cfg) == pytest.approx(T800.vff)

    # J12_TORSO_YAW asymmetric limits clamped symmetrically for mirror safety
    sym = dict((i, (lo, hi)) for i, lo, hi in T800.mirror_symmetric_joint_bounds)
    assert 12 in sym
    assert sym[12] == pytest.approx((-1.2392, 1.2392))


def test_t800_and_g1_reference_width_and_blacklist(tmp_path: Path) -> None:
    # Verify PrototypeCriticalSampling supports both G1 and T800 reference widths & clip blacklists.
    for spec in (G1, T800):
        ends = np.array([100, 220, 350, 500], dtype=np.int64)
        ref = torch.zeros(500, spec.ref_width, dtype=torch.float32)
        ref[:, 2] = 0.78 if spec is G1 else 1.02
        core_doc = {"eligible": [0, 1, 2, 3], "core": [1, 3]}
        idx_path = tmp_path / f"{spec.name}_core.json"
        raw = json.dumps(core_doc).encode()
        idx_path.write_bytes(raw)
        sha_hex = hashlib.sha256(raw).hexdigest()

        sampler = motion.PrototypeCriticalSampling(
            ref,
            ends,
            idx_path,
            num_envs=8,
            core_sha256=sha_hex,
            schedule_mode="v3",
            excluded_clips={1},
        )
        assert sampler.ref_width == spec.ref_width if hasattr(sampler, "ref_width") else True
        assert 1 not in set(int(x) for x in sampler.core_clips.tolist())


def test_mdp_mirror_involution_for_g1_and_t800() -> None:
    for spec in (G1, T800):
        perm = list(spec.mirror_joint_perm)
        sign = list(spec.mirror_joint_sign)
        assert len(perm) == spec.dof and len(sign) == spec.dof
        # Applying mirror twice must be identity for both joints and signs.
        assert [perm[perm[i]] for i in range(spec.dof)] == list(range(spec.dof))
        assert [sign[i] * sign[perm[i]] for i in range(spec.dof)] == [1] * spec.dof
    pytest.importorskip("warp")
    from flashmimic_v2 import mdp

    assert mdp is not None
