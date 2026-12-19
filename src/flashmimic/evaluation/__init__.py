"""Unified motion-tracking evaluation harness and GMT metrics."""

from flashmimic.evaluation.evaluator import GEOMETRY_METRICS, evaluate_policy, run_evaluation_rollout
from flashmimic.evaluation.gmt_metrics import (
    BODY_NAMES,
    GMT_SUMMARY_KEYS,
    GMTAccumulator,
    quat_wxyz_to_mat,
    write_csv,
)
from flashmimic.evaluation.protocols import (
    configure_strict,
    configure_supermimic,
    strict_failure,
    strict_failure_terms,
)

__all__ = [
    "BODY_NAMES",
    "GEOMETRY_METRICS",
    "GMTAccumulator",
    "GMT_SUMMARY_KEYS",
    "configure_strict",
    "configure_supermimic",
    "evaluate_policy",
    "quat_wxyz_to_mat",
    "run_evaluation_rollout",
    "strict_failure",
    "strict_failure_terms",
    "write_csv",
]
