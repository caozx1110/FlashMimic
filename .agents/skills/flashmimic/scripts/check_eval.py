#!/usr/bin/env python3
"""0-GPU evaluation summary integrity verifier for FlashMimic (stdlib only).

Enforces:
  1. Same-frame alignment marker (post-step sim(k) vs ref(k)).
  2. Strict conservation: total_clips > 0, non-negative ints passed/failed/unresolved,
     and passed + failed + unresolved == total_clips on every row.
  3. Unified ratio units (rejects mixing 0.9 and 90% in the same table or non-finite values).
  4. Actuator PD alignment metadata (rejects empty actuator_alignment={} and never
     allows top-level pd_aligned=true to mask a nested or row-level false).
  5. Per-(seed, weight_type) row integrity and strict recomputation of every
     headline / summary entry against actual rows of the SAME locked weight_type
     (blocks unsourced claims and cross-EMA/SWA splicing).
  6. Dual-cohort disclosure when geometric error metrics are reported.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping
import json
import math
from pathlib import Path
import statistics
from typing import Any

_VALID_WEIGHT_TYPES = frozenset({"ema", "swa", "raw"})
_RATE_KEYS = frozenset({"pass_rate", "survival_rate"})
_ERROR_METRIC_KEYS = frozenset({"mpjpe_l_mm", "mpjpe_mm", "local_err_mm", "root_drift_mm", "drift_mm"})
_NUMERIC_SUMMARY_KEYS = (
    "pass_rate", "survival_rate", "passed", "failed", "unresolved",
    "mpjpe_l_mm", "drift_mm", "root_drift_mm", "strict", "sm", "combined_stress_strict",
    "jerk30",
)


def _is_int(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, int)


def _is_finite_num(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def check_eval_report(
    report: Mapping[str, Any],
    *,
    allow_unresolved: bool = False,
    require_pd_aligned: bool = False,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(report, Mapping):
        return {"ok": False, "errors": ["Evaluation report root must be a JSON object"], "warnings": [], "groups": []}

    rows = report.get("rows")
    if not isinstance(rows, list) or len(rows) == 0:
        return {"ok": False, "errors": ["Evaluation report requires a non-empty 'rows' list"], "warnings": [], "groups": []}

    top_same_frame = report.get("same_frame_aligned")
    top_act_align = report.get("actuator_alignment")
    top_pd_aligned = report.get("pd_aligned")
    top_cohort = report.get("cohort_scope")
    declared_unit = report.get("rate_unit")
    if declared_unit is not None and declared_unit not in ("percent", "fraction"):
        errors.append(f"rate_unit must be 'percent' or 'fraction', got {declared_unit!r}")
    comparison_mode = str(report.get("comparison_mode", "ranking"))
    if comparison_mode not in ("ranking", "single_policy"):
        errors.append(
            f"comparison_mode must be 'ranking' or 'single_policy', got {comparison_mode!r}"
        )

    seen_seed_weight: set[tuple[str, str, str, str]] = set()
    actuator_profiles: set[str] = set()
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    observed_units: set[str] = set()

    for idx, row in enumerate(rows):
        prefix = f"rows[{idx}]"
        if not isinstance(row, Mapping):
            errors.append(f"{prefix}: expected object, got {type(row).__name__}")
            continue

        # Reject any non-finite numbers across all numeric fields.
        for rk, rv in row.items():
            if not isinstance(rv, bool) and isinstance(rv, float) and not math.isfinite(rv):
                errors.append(f"{prefix}.{rk}: non-finite float value {rv!r}")

        # 1. Same-frame alignment
        sf = row.get("same_frame_aligned", top_same_frame)
        if sf is not True:
            errors.append(f"{prefix}: same_frame_aligned must be explicitly true (got {sf!r})")

        # 2. Strict clip conservation: total_clips > 0, non-negative ints, sum == total_clips
        passed, failed, unresolved, total = row.get("passed"), row.get("failed"), row.get("unresolved"), row.get("total_clips")
        counts_ok = True
        for cname, cval in (("passed", passed), ("failed", failed), ("unresolved", unresolved), ("total_clips", total)):
            if cval is None or not _is_int(cval):
                errors.append(f"{prefix}: required integer field {cname!r} missing or invalid ({cval!r})")
                counts_ok = False
        if counts_ok:
            assert isinstance(passed, int) and isinstance(failed, int) and isinstance(unresolved, int) and isinstance(total, int)
            if total <= 0:
                errors.append(f"{prefix}: total_clips must be > 0 (got {total})")
                counts_ok = False
            if passed < 0 or failed < 0 or unresolved < 0:
                errors.append(f"{prefix}: passed/failed/unresolved must be >= 0 (got {passed}/{failed}/{unresolved})")
                counts_ok = False
            if unresolved > 0 and not allow_unresolved:
                errors.append(
                    f"{prefix}: unresolved={unresolved} > 0 (never count unresolved as passed; "
                    "pass --allow-unresolved only when auditing partial-horizon runs)"
                )
            if counts_ok and (passed + failed + unresolved != total):
                errors.append(
                    f"{prefix}: conservation failed: passed({passed}) + failed({failed}) + unresolved({unresolved}) != total_clips({total})"
                )

        # 3. Unified ratio unit enforcement against passed / total_clips
        if counts_ok and isinstance(total, int) and total > 0:
            expected_frac = float(passed) / float(total)  # type: ignore[arg-type]
            for rkey in _RATE_KEYS:
                if rkey not in row or row[rkey] is None:
                    continue
                if not _is_finite_num(row[rkey]):
                    errors.append(f"{prefix}.{rkey}: must be a finite number")
                    continue
                val = float(row[rkey])
                if declared_unit == "fraction":
                    if not (0.0 <= val <= 1.0) or abs(val - expected_frac) > 1e-3:
                        errors.append(f"{prefix}.{rkey}={val} disagrees with fraction passed/total={expected_frac:.6f}")
                    observed_units.add("fraction")
                elif declared_unit == "percent":
                    exp_pct = 100.0 * expected_frac
                    if not (0.0 <= val <= 100.0) or abs(val - exp_pct) > 1e-1:
                        errors.append(f"{prefix}.{rkey}={val} disagrees with percent 100*passed/total={exp_pct:.4f}")
                    observed_units.add("percent")
                else:
                    matches_frac = (0.0 <= val <= 1.0) and abs(val - expected_frac) <= 1e-3
                    matches_pct = (0.0 <= val <= 100.0) and abs(val - 100.0 * expected_frac) <= 1e-1
                    if matches_frac and not matches_pct:
                        observed_units.add("fraction")
                    elif matches_pct and not matches_frac:
                        observed_units.add("percent")
                    elif matches_frac and matches_pct:
                        # Only zero (0.0 == 0%) is identical in both scales.
                        pass
                    else:
                        errors.append(
                            f"{prefix}.{rkey}={val} disagrees with passed/total={expected_frac:.4f} (or {100.0 * expected_frac:.2f}%)"
                        )

        # 4. Seed & locked weight_type
        seed = row.get("seed")
        if seed is None or isinstance(seed, bool) or (isinstance(seed, str) and not seed.strip()):
            errors.append(f"{prefix}: missing or invalid 'seed'")
        wt = row.get("weight_type")
        if not isinstance(wt, str) or wt.lower() not in _VALID_WEIGHT_TYPES:
            errors.append(f"{prefix}: weight_type must be one of {sorted(_VALID_WEIGHT_TYPES)} (got {wt!r})")
            wt_norm = str(wt)
        else:
            wt_norm = wt.lower()

        variant = str(row.get("variant") or row.get("model") or "default")
        protocol = str(row.get("protocol") or "default")
        dedup_key = (variant, protocol, str(seed), wt_norm)
        if dedup_key in seen_seed_weight:
            errors.append(f"{prefix}: duplicate (variant, protocol, seed, weight_type) entry {dedup_key}")
        seen_seed_weight.add(dedup_key)

        # 5. Actuator alignment (reject empty {}, check EVERY level so top/nested false is NEVER masked!)
        has_row_act = "actuator_alignment" in row
        act_align = row["actuator_alignment"] if has_row_act else top_act_align
        row_pd = row.get("pd_aligned")
        row_nested_pd = act_align.get("pd_aligned") if isinstance(act_align, Mapping) else None
        top_nested_pd = top_act_align.get("pd_aligned") if isinstance(top_act_align, Mapping) else None

        if act_align is None and row_pd is None and top_pd_aligned is None and top_nested_pd is None:
            errors.append(f"{prefix}: missing actuator_alignment / pd_aligned metadata")
        else:
            if isinstance(act_align, Mapping):
                if len(act_align) == 0:
                    errors.append(f"{prefix}: actuator_alignment cannot be an empty object {{}}")
                profile = str(act_align.get("profile") or act_align.get("contract") or "").strip()
                if not profile:
                    errors.append(f"{prefix}: actuator_alignment object must specify non-empty 'profile' or 'contract'")
                    profile = "unspecified"
            elif isinstance(act_align, str):
                profile = act_align.strip()
                if not profile:
                    errors.append(f"{prefix}: actuator_alignment string cannot be empty")
                    profile = "unspecified"
            elif act_align is not None:
                errors.append(f"{prefix}: invalid actuator_alignment type {type(act_align).__name__}")
                profile = "invalid"
            else:
                profile = "declared_pd_flag"
            actuator_profiles.add(profile)

            # Check explicit false across ALL levels (top, top.actuator_alignment, row, row.actuator_alignment).
            explicit_bools = [b for b in (row_pd, row_nested_pd, top_nested_pd, top_pd_aligned) if b is not None]
            if any(not isinstance(b, bool) for b in explicit_bools):
                errors.append(f"{prefix}: pd_aligned must be a strict bool")
            if True in explicit_bools and False in explicit_bools:
                errors.append(
                    f"{prefix}: conflicting pd_aligned flags "
                    f"(top={top_pd_aligned!r}, top_nested={top_nested_pd!r}, row={row_pd!r}, row_nested={row_nested_pd!r})"
                )
            eff_pd = False if (False in explicit_bools) else (True if (True in explicit_bools) else None)
            if require_pd_aligned and eff_pd is not True:
                errors.append(f"{prefix}: pd_aligned must be true under --require-pd-aligned (got {eff_pd!r})")
            if eff_pd is False and comparison_mode == "ranking":
                errors.append(f"{prefix}: unaligned actuator transfer (pd_aligned=false) forbidden in ranking comparisons")

        # 1b. Clip integrity verification disclosure (never silently pass unverified hand-written manifests)
        clip_int = row.get("clip_integrity_verified", report.get("clip_integrity_verified"))
        if clip_int is False:
            errors.append(
                f"{prefix}: clip_integrity_verified is false (manifest lacked verifiable clip SHA-256 / frame counts)"
            )
        elif clip_int is not None and not isinstance(clip_int, bool):
            errors.append(f"{prefix}: clip_integrity_verified must be a strict bool (got {clip_int!r})")

        # 6. Dual-cohort & coverage cross-validation against actual row counts
        has_err_metrics = any(k in row and row[k] is not None for k in _ERROR_METRIC_KEYS)
        cohort = row.get("cohort_scope", top_cohort)
        if has_err_metrics or comparison_mode == "ranking":
            if not isinstance(cohort, Mapping):
                errors.append(
                    f"{prefix}: {'ranking report' if comparison_mode == 'ranking' else 'geometric error'} "
                    "requires cohort_scope declaring full_corpus_survival and common_paired_error"
                )
        if isinstance(cohort, Mapping):
            fcs = cohort.get("full_corpus_survival")
            cpe = cohort.get("common_paired_error")
            if comparison_mode == "ranking":
                if fcs is not True or cpe is not True:
                    errors.append(
                        f"{prefix}: ranking cohort_scope must declare both full_corpus_survival=true and common_paired_error=true"
                    )
            else:
                if not isinstance(fcs, bool) or not isinstance(cpe, bool):
                    errors.append(
                        f"{prefix}: cohort_scope must declare boolean full_corpus_survival and common_paired_error"
                    )
            eval_c = cohort.get("evaluated_clips")
            man_c = cohort.get("manifest_total_clips")
            comp_c = cohort.get("completed_clips")
            if eval_c is not None:
                if not _is_int(eval_c) or eval_c <= 0:
                    errors.append(f"{prefix}: cohort_scope.evaluated_clips must be a positive int (got {eval_c!r})")
                elif counts_ok and int(eval_c) != int(total):  # type: ignore[arg-type]
                    errors.append(
                        f"{prefix}: cohort_scope.evaluated_clips ({eval_c}) disagrees with row total_clips ({total})"
                    )
            if comp_c is not None:
                if not _is_int(comp_c) or comp_c < 0:
                    errors.append(f"{prefix}: cohort_scope.completed_clips must be a non-negative int (got {comp_c!r})")
                elif counts_ok and int(comp_c) != int(passed):  # type: ignore[arg-type]
                    errors.append(
                        f"{prefix}: cohort_scope.completed_clips ({comp_c}) disagrees with row passed ({passed})"
                    )
            if man_c is not None:
                if not _is_int(man_c) or man_c <= 0:
                    errors.append(f"{prefix}: cohort_scope.manifest_total_clips must be a positive int (got {man_c!r})")
                elif counts_ok and int(total) > int(man_c):  # type: ignore[arg-type]
                    errors.append(
                        f"{prefix}: row total_clips ({total}) exceeds cohort_scope.manifest_total_clips ({man_c})"
                    )
            if fcs is True:
                if not _is_int(man_c) or int(man_c) <= 0:
                    errors.append(
                        f"{prefix}: full_corpus_survival=true requires positive integer manifest_total_clips (got {man_c!r})"
                    )
                else:
                    eff_eval = eval_c if eval_c is not None else total
                    if not _is_int(eff_eval) or int(eff_eval) != int(man_c):
                        errors.append(
                            f"{prefix}: full_corpus_survival=true contradicts subset coverage "
                            f"(evaluated_clips={eff_eval!r} != manifest_total_clips={man_c!r})"
                        )
                if counts_ok and int(unresolved) != 0:  # type: ignore[arg-type]
                    errors.append(
                        f"{prefix}: full_corpus_survival=true requires unresolved=0 (got {unresolved})"
                    )
            if cpe is True:
                if comparison_mode == "single_policy":
                    errors.append(
                        f"{prefix}: common_paired_error=true is invalid under comparison_mode='single_policy'"
                    )
                eff_comp = comp_c if comp_c is not None else passed
                if not _is_int(eff_comp) or int(eff_comp) <= 0:
                    errors.append(
                        f"{prefix}: common_paired_error=true requires positive completed_clips > 0 (got {eff_comp!r})"
                    )
            if comparison_mode == "ranking":
                eff_comp = comp_c if comp_c is not None else passed
                if not _is_int(eff_comp) or int(eff_comp) <= 0:
                    errors.append(
                        f"{prefix}: comparison_mode='ranking' requires positive completed clips > 0 (got {eff_comp!r})"
                    )

        grouped[(variant, protocol, wt_norm)].append(dict(row))

    if len(observed_units) > 1:
        errors.append(
            f"Mixed rate units detected across rows ({sorted(observed_units)}); "
            "all rows must use a single consistent scale ('percent' or 'fraction') to avoid corrupting means."
        )

    if len(actuator_profiles) > 1 and comparison_mode == "ranking" and top_pd_aligned is not True:
        errors.append(f"Multiple actuator profiles {sorted(actuator_profiles)} mixed in ranking report without pd_aligned=true")

    distinct_variants = {v for v, _, _ in grouped}
    if comparison_mode == "single_policy" and len(distinct_variants) > 1:
        errors.append(
            f"comparison_mode='single_policy' cannot mix multiple variants {sorted(distinct_variants)}; "
            "use comparison_mode='ranking' with full_corpus_survival=true and common_paired_error=true."
        )
    if comparison_mode == "ranking" and len(distinct_variants) < 2:
        errors.append(
            f"comparison_mode='ranking' requires at least 2 distinct variants (got {sorted(distinct_variants)}); "
            "use comparison_mode='single_policy' for single-policy evaluation summaries."
        )
    any_common_paired = any(
        isinstance((r.get("cohort_scope", top_cohort)), Mapping)
        and (r.get("cohort_scope", top_cohort)).get("common_paired_error") is True
        for r in rows
        if isinstance(r, Mapping)
    )
    if any_common_paired and len(distinct_variants) < 2:
        errors.append(
            f"common_paired_error=true requires at least 2 distinct variants (got {sorted(distinct_variants)})"
        )

    # Build authoritative per-(variant, protocol, weight_type) group summaries (recomputed from counts!).
    canonical_unit = declared_unit if declared_unit in ("fraction", "percent") else (
        next(iter(observed_units)) if len(observed_units) == 1 else "percent"
    )
    rate_scale = 1.0 if canonical_unit == "fraction" else 100.0
    group_summaries: list[dict[str, Any]] = []
    group_lookup: dict[tuple[str, str, str], dict[str, dict[str, float]]] = {}
    group_meta: dict[tuple[str, str, str], dict[str, Any]] = {}
    for (variant, protocol, wt_norm), grp_rows in sorted(grouped.items()):
        metrics_out: dict[str, dict[str, float]] = {}
        # Always recompute pass_rate from EVERY row's passed / total_clips so omitted low-score rows cannot inflate mean!
        recomputed_rates: list[float] = []
        for r in grp_rows:
            p_v, t_v = r.get("passed"), r.get("total_clips")
            if _is_int(p_v) and _is_int(t_v) and int(t_v) > 0:
                recomputed_rates.append(rate_scale * float(p_v) / float(t_v))
        if len(recomputed_rates) == len(grp_rows) and recomputed_rates:
            metrics_out["pass_rate"] = {
                "mean": round(statistics.mean(recomputed_rates), 6),
                "std": round(statistics.stdev(recomputed_rates), 6) if len(recomputed_rates) > 1 else 0.0,
                "min": round(min(recomputed_rates), 6),
                "max": round(max(recomputed_rates), 6),
            }
        for k in _NUMERIC_SUMMARY_KEYS:
            if k == "pass_rate":
                continue
            vals = [float(r[k]) for r in grp_rows if k in r and r[k] is not None and _is_finite_num(r[k])]
            if vals:
                if len(vals) != len(grp_rows):
                    errors.append(
                        f"group ({variant}, {protocol}, {wt_norm}) metric {k!r} reported on only "
                        f"{len(vals)}/{len(grp_rows)} seeds (partial-seed omission forbidden)"
                    )
                metrics_out[k] = {
                    "mean": round(statistics.mean(vals), 6),
                    "std": round(statistics.stdev(vals), 6) if len(vals) > 1 else 0.0,
                    "min": round(min(vals), 6),
                    "max": round(max(vals), 6),
                }
        group_lookup[(variant, protocol, wt_norm)] = metrics_out
        grp_seeds = [r.get("seed") for r in grp_rows]
        group_meta[(variant, protocol, wt_norm)] = {
            "n_seeds": len(grp_rows),
            "seeds": [str(s) for s in grp_seeds],
        }
        group_summaries.append({
            "variant": variant,
            "protocol": protocol,
            "weight_type": wt_norm,
            "n_seeds": len(grp_rows),
            "seeds": grp_seeds,
            "rate_unit": canonical_unit,
            "metrics": metrics_out,
        })

    # 7. Strictly verify EVERY summary / headline entry (top-level AND nested .metrics, rejecting unknown fields)!
    allowed_entry_keys = frozenset({
        "variant", "model", "protocol", "weight_type", "metric_sources", "weight_types_used",
        "metrics", "n_seeds", "seeds", "notes", "rate_unit", *_NUMERIC_SUMMARY_KEYS,
    })
    for block_name in ("summary", "headline", "headlines"):
        block = report.get(block_name)
        if block is None:
            continue
        entries = block if isinstance(block, list) else ([block] if isinstance(block, Mapping) else [])
        if not entries:
            errors.append(f"{block_name}: expected object or non-empty list")
            continue
        for e_idx, entry in enumerate(entries):
            ep = f"{block_name}[{e_idx}]"
            if not isinstance(entry, Mapping):
                errors.append(f"{ep}: expected object")
                continue
            unknown_ek = sorted(set(entry.keys()) - allowed_entry_keys)
            if unknown_ek:
                errors.append(f"{ep}: unsupported summary/headline field(s): {unknown_ek}")
            ewt = entry.get("weight_type")
            if not isinstance(ewt, str) or ewt.lower() not in _VALID_WEIGHT_TYPES:
                errors.append(f"{ep}: weight_type must be a single locked type in {sorted(_VALID_WEIGHT_TYPES)} (got {ewt!r})")
                continue
            ewt_norm = ewt.lower()
            # Check BOTH metric_sources and weight_types_used independently (never 'or' short-circuit!).
            if "metric_sources" in entry and entry["metric_sources"] is not None:
                ms = entry["metric_sources"]
                if not isinstance(ms, Mapping) or len(ms) == 0:
                    errors.append(f"{ep}.metric_sources: must be a non-empty object")
                else:
                    used = {str(v).lower() for v in ms.values()}
                    if len(used) > 1 or used != {ewt_norm}:
                        errors.append(
                            f"{ep}: cross-weight cherry-picking detected in metric_sources={dict(ms)!r} for weight_type={ewt_norm!r}"
                        )
            if "weight_types_used" in entry and entry["weight_types_used"] is not None:
                wtu = entry["weight_types_used"]
                if not isinstance(wtu, list) or len(wtu) == 0:
                    errors.append(f"{ep}.weight_types_used: must be a non-empty list")
                else:
                    used = {str(v).lower() for v in wtu}
                    if len(used) > 1 or used != {ewt_norm}:
                        errors.append(
                            f"{ep}: cross-weight cherry-picking detected in weight_types_used={wtu!r} for weight_type={ewt_norm!r}"
                        )

            ev = str(entry.get("variant") or entry.get("model") or "default")
            eproto = str(entry.get("protocol") or "default")
            gkey = (ev, eproto, ewt_norm)
            if gkey not in group_lookup:
                errors.append(
                    f"{ep}: claims (variant={ev!r}, protocol={eproto!r}, weight_type={ewt_norm!r}) "
                    "which has no matching rows in 'rows' (forbids unsourced/cross-weight headlines)"
                )
                continue
            ref_metrics = group_lookup[gkey]
            ref_meta = group_meta[gkey]

            if "n_seeds" in entry and entry["n_seeds"] is not None:
                ns = entry["n_seeds"]
                if not _is_int(ns) or int(ns) != ref_meta["n_seeds"]:
                    errors.append(
                        f"{ep}.n_seeds={ns!r} disagrees with matching row count {ref_meta['n_seeds']} for {gkey}"
                    )
            if "seeds" in entry and entry["seeds"] is not None:
                es = entry["seeds"]
                if not isinstance(es, list) or any(isinstance(x, bool) or x is None for x in es):
                    errors.append(f"{ep}.seeds: must be a list of seed identifiers")
                else:
                    es_norm = [str(x) for x in es]
                    if len(es_norm) != len(set(es_norm)) or sorted(es_norm) != sorted(ref_meta["seeds"]):
                        errors.append(
                            f"{ep}.seeds={es!r} disagrees with matching row seeds {ref_meta['seeds']} for {gkey}"
                        )
            if "rate_unit" in entry and entry["rate_unit"] is not None:
                if entry["rate_unit"] != canonical_unit:
                    errors.append(f"{ep}.rate_unit={entry['rate_unit']!r} disagrees with canonical unit {canonical_unit!r}")

            # Collect numeric claims from both entry top-level AND nested entry["metrics"].
            claim_maps: list[tuple[str, Mapping[str, Any]]] = [(ep, entry)]
            nested_m = entry.get("metrics")
            if nested_m is not None:
                if not isinstance(nested_m, Mapping):
                    errors.append(f"{ep}.metrics: must be an object")
                else:
                    unknown_nm = sorted(set(nested_m.keys()) - set(_NUMERIC_SUMMARY_KEYS))
                    if unknown_nm:
                        errors.append(f"{ep}.metrics: unsupported metric field(s): {unknown_nm}")
                    claim_maps.append((f"{ep}.metrics", nested_m))

            _valid_stat_keys = frozenset({"mean", "std", "min", "max"})
            for cmap_prefix, cmap in claim_maps:
                for mk in _NUMERIC_SUMMARY_KEYS:
                    if mk not in cmap or cmap[mk] is None:
                        continue
                    raw_claim = cmap[mk]
                    if mk not in ref_metrics:
                        errors.append(f"{cmap_prefix}.{mk}: metric not present in matching rows for {gkey}")
                        continue
                    if isinstance(raw_claim, Mapping):
                        if len(raw_claim) == 0:
                            errors.append(f"{cmap_prefix}.{mk}: empty stat object {{}}")
                            continue
                        bad_sk = sorted(set(raw_claim.keys()) - _valid_stat_keys)
                        if bad_sk:
                            errors.append(f"{cmap_prefix}.{mk}: unsupported stat field(s): {bad_sk}")
                        for sk, sv in raw_claim.items():
                            if sk not in _valid_stat_keys:
                                continue
                            if not _is_finite_num(sv):
                                errors.append(f"{cmap_prefix}.{mk}.{sk}: non-finite stat value {sv!r}")
                                continue
                            recomputed = ref_metrics[mk][sk]
                            if abs(float(sv) - recomputed) > 1e-2:
                                errors.append(
                                    f"{cmap_prefix}.{mk}.{sk}={sv} disagrees with recomputed {ewt_norm} row {sk}={recomputed}"
                                )
                    else:
                        if not _is_finite_num(raw_claim):
                            errors.append(f"{cmap_prefix}.{mk}: non-finite metric value {raw_claim!r}")
                            continue
                        recomputed = ref_metrics[mk]["mean"]
                        if abs(float(raw_claim) - recomputed) > 1e-2:
                            errors.append(
                                f"{cmap_prefix}.{mk}={raw_claim} disagrees with recomputed {ewt_norm} row mean={recomputed} "
                                "(possible cross-weight splicing, omitted low-score seed, or stale headline)"
                            )

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "groups": group_summaries,
        "scope_note": "Metadata and arithmetic consistency check only; does not re-simulate trajectories or verify live PD gains.",
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="FlashMimic 0-GPU evaluation report integrity verifier.")
    p.add_argument("path", type=Path, help="Path to evaluation summary JSON file.")
    p.add_argument("--allow-unresolved", action="store_true", help="Permit unresolved > 0 if conservation holds.")
    p.add_argument("--require-pd-aligned", action="store_true", help="Require pd_aligned=true on every row.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = json.loads(args.path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(json.dumps({"ok": False, "errors": [f"{type(exc).__name__}: {exc}"], "warnings": [], "groups": []}, indent=2))
        return 2

    res = check_eval_report(
        report,
        allow_unresolved=args.allow_unresolved,
        require_pd_aligned=args.require_pd_aligned,
    )
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
