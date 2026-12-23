"""Self-contained CPU unit tests for piecewise-linear FlatTerrainMixedSampling schedules."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from flashmimic.engine.motion import (
    FlatTerrainMixedSampling,
    PrototypeCriticalSampling,
    SourceBalancedCriticalSampling,
    WIDTH,
)


def _make_samplers(tmp_path: Path, excluded: set[int] = frozenset({2, 5})):
    flat_lengths = np.array([100, 120, 150, 80, 110, 90, 130, 140], dtype=np.int64)
    flat_ends = flat_lengths.cumsum()
    terr_lengths = np.array([100, 120, 80, 90], dtype=np.int64)
    terr_ends = terr_lengths.cumsum()

    ref_flat = torch.zeros((int(flat_ends[-1]), WIDTH), dtype=torch.float32)
    ref_flat[:, 2] = 0.78
    ref_terr = torch.zeros((int(terr_ends[-1]), WIDTH), dtype=torch.float32)
    ref_terr[:, 2] = 1.05

    core_doc = dict(eligible=list(range(100, 108)), core=[100, 102, 104, 106])
    core_path = tmp_path / "core.json"
    raw = json.dumps(core_doc).encode()
    core_path.write_bytes(raw)

    flat_sampler = PrototypeCriticalSampling(
        ref_flat,
        flat_ends,
        core_path,
        num_envs=32,
        core_sha256=hashlib.sha256(raw).hexdigest(),
        schedule_mode="hard_tail",
        excluded_clips=set(excluded),
    )
    terr_sampler = SourceBalancedCriticalSampling(
        ref_terr,
        terr_ends,
        num_envs=32,
        family_ids=[0, 0, 1, 2],
        fail_mix=0.65,
    )
    return flat_sampler, terr_sampler, flat_ends, terr_ends


def test_piecewise_knots_low_cap_and_anneal_flat_exact_and_in_place(tmp_path: Path) -> None:
    """Verify exact piecewise interpolation, clamping, and CUDA-graph-safe in-place tensor writes."""
    flat_s, terr_s, flat_ends, _ = _make_samplers(tmp_path)

    # Low-cap schedule: steady 20% -> 15% over [50%, 85%]
    cap_knots = ((0.0, 0.20), (0.50, 0.20), (0.85, 0.15), (1.0, 0.15))
    cap_s = FlatTerrainMixedSampling(
        flat_s,
        terr_s,
        flat_clip_count=len(flat_ends),
        flat_total_frames=int(flat_ends[-1]),
        terrain_prob_knots=cap_knots,
    )
    ptr_cap = cap_s.p_terrain.data_ptr()
    assert float(cap_s.p_terrain.item()) == pytest.approx(0.20)
    for frac, expected in (
        (-0.2, 0.20),
        (0.0, 0.20),
        (0.25, 0.20),
        (0.50, 0.20),
        (0.675, 0.175),
        (0.85, 0.15),
        (0.95, 0.15),
        (1.5, 0.15),
    ):
        cap_s.set_schedule(frac)
        assert float(cap_s.p_terrain.item()) == pytest.approx(expected, abs=1e-6)
        assert cap_s.p_terrain.data_ptr() == ptr_cap
    cap_s.reset()
    assert float(cap_s.p_terrain.item()) == pytest.approx(0.20)
    assert cap_s.p_terrain.data_ptr() == ptr_cap

    # Flat-polish anneal schedule: flat-first 15% -> mid plateau 30% -> tail flat-polish anneal 8%
    anneal_knots = ((0.0, 0.15), (0.06, 0.15), (0.20, 0.30), (0.60, 0.30), (0.85, 0.08), (1.0, 0.08))
    anneal_s = FlatTerrainMixedSampling(
        flat_s,
        terr_s,
        flat_clip_count=len(flat_ends),
        flat_total_frames=int(flat_ends[-1]),
        terrain_prob_knots=anneal_knots,
    )
    ptr_anneal = anneal_s.p_terrain.data_ptr()
    assert float(anneal_s.p_terrain.item()) == pytest.approx(0.15)
    for frac, expected in (
        (0.0, 0.15),
        (0.06, 0.15),
        (0.13, 0.225),
        (0.20, 0.30),
        (0.45, 0.30),
        (0.60, 0.30),
        (0.725, 0.19),
        (0.85, 0.08),
        (0.95, 0.08),
        (1.0, 0.08),
    ):
        anneal_s.set_schedule(frac)
        assert float(anneal_s.p_terrain.item()) == pytest.approx(expected, abs=1e-6)
        assert anneal_s.p_terrain.data_ptr() == ptr_anneal
        # Underlying flat sampler schedule must still advance in lockstep.
        if frac <= 0.06:
            assert float(flat_s.p_core.item()) == pytest.approx(1.0)
        elif frac >= 0.22:
            assert float(flat_s.p_core.item()) == pytest.approx(0.0)


def test_piecewise_knots_empirical_sampling_and_zero_leakage(tmp_path: Path) -> None:
    """Empirical draws track annealed terrain prob accurately with 0 / 200,000 excluded leakage."""
    torch.manual_seed(598)
    excluded = {2, 5}
    flat_s, terr_s, flat_ends, _ = _make_samplers(tmp_path, excluded=excluded)
    knots = ((0.0, 0.15), (0.06, 0.15), (0.20, 0.30), (0.60, 0.30), (0.85, 0.08), (1.0, 0.08))
    mixed = FlatTerrainMixedSampling(
        flat_s,
        terr_s,
        flat_clip_count=len(flat_ends),
        flat_total_frames=int(flat_ends[-1]),
        terrain_prob_knots=knots,
    )

    for frac, expected_p in ((0.02, 0.15), (0.40, 0.30), (0.725, 0.19), (0.95, 0.08)):
        mixed.set_schedule(frac)
        c, f = mixed.sample(50_000)
        assert c.shape == (50_000,) and f.shape == (50_000,)
        for ex_id in excluded:
            assert int((c == ex_id).sum().item()) == 0
        obs_c, obs_f = mixed.sample(32)
        mixed.observe(obs_f, torch.randint(0, 2, (32,), dtype=torch.bool))
        mixed.refresh()
        emp_terr = float((c >= len(flat_ends)).float().mean().item())
        assert abs(emp_terr - expected_p) < 0.015


def test_piecewise_knots_validation_and_legacy_compatibility(tmp_path: Path) -> None:
    """Invalid knot specs fail loudly; legacy ramp & constant modes stay bit-for-bit intact."""
    flat_s, terr_s, flat_ends, _ = _make_samplers(tmp_path)
    kw = dict(flat_clip_count=len(flat_ends), flat_total_frames=int(flat_ends[-1]))

    # Conflicting arguments
    with pytest.raises(ValueError, match="either terrain_prob_knots or terrain_ramp_frac"):
        FlatTerrainMixedSampling(
            flat_s, terr_s, **kw, terrain_ramp_frac=(0.1, 0.5), terrain_prob_knots=((0.0, 0.2),)
        )
    # Empty knots
    with pytest.raises(ValueError, match="non-empty"):
        FlatTerrainMixedSampling(flat_s, terr_s, **kw, terrain_prob_knots=())
    # Non-strictly increasing fractions
    with pytest.raises(ValueError, match="strictly increasing"):
        FlatTerrainMixedSampling(
            flat_s, terr_s, **kw, terrain_prob_knots=((0.0, 0.2), (0.5, 0.3), (0.5, 0.1))
        )
    # Out-of-bounds frac or prob
    with pytest.raises(ValueError, match="invalid knot frac"):
        FlatTerrainMixedSampling(flat_s, terr_s, **kw, terrain_prob_knots=((1.1, 0.2),))
    with pytest.raises(ValueError, match="invalid knot prob"):
        FlatTerrainMixedSampling(flat_s, terr_s, **kw, terrain_prob_knots=((0.0, -0.05),))
    with pytest.raises(ValueError, match="invalid knot prob"):
        FlatTerrainMixedSampling(flat_s, terr_s, **kw, terrain_prob_knots=((0.0, math.nan),))

    # Non-finite frac at runtime
    single = FlatTerrainMixedSampling(flat_s, terr_s, **kw, terrain_prob_knots=((0.3, 0.12),))
    assert single.eval_terrain_prob(0.0) == pytest.approx(0.12)
    assert single.eval_terrain_prob(1.0) == pytest.approx(0.12)
    with pytest.raises(ValueError, match="non-finite"):
        single.set_schedule(float("nan"))

    # Legacy single-ramp behavior unchanged
    legacy = FlatTerrainMixedSampling(
        flat_s,
        terr_s,
        **kw,
        terrain_prob_start=0.15,
        terrain_prob_end=0.50,
        terrain_ramp_frac=(0.06, 0.30),
    )
    legacy.set_schedule(0.0)
    assert float(legacy.p_terrain.item()) == pytest.approx(0.15)
    legacy.set_schedule(0.18)
    assert float(legacy.p_terrain.item()) == pytest.approx(0.325)
    legacy.set_schedule(0.80)
    assert float(legacy.p_terrain.item()) == pytest.approx(0.50)

    # Legacy constant behavior unchanged
    const = FlatTerrainMixedSampling(flat_s, terr_s, **kw, terrain_prob_start=0.35)
    const.set_schedule(0.5)
    assert float(const.p_terrain.item()) == pytest.approx(0.35)
