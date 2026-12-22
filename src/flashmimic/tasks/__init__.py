"""Shared task constants and analytical terrain helpers for FlashMimic v2."""

from flashmimic.tasks.analytical_terrain import (
    DEFAULT_HEIGHT_SCAN_DIM,
    MAX_TERRAIN_BOXES,
    TERRAIN_GEOM_PREFIX,
    AnalyticalTerrainManager,
    AnalyticalTerrainTable,
)
from flashmimic.tasks.constants import (
    G1_JOINT_ORDER,
    GROUND_GEOM_NAMES,
    GROUND_SUPPORT_BODY_NAMES,
    TRACKED_BODY_ORDER,
)

__all__ = [
    "AnalyticalTerrainManager",
    "AnalyticalTerrainTable",
    "DEFAULT_HEIGHT_SCAN_DIM",
    "G1_JOINT_ORDER",
    "GROUND_GEOM_NAMES",
    "GROUND_SUPPORT_BODY_NAMES",
    "MAX_TERRAIN_BOXES",
    "TERRAIN_GEOM_PREFIX",
    "TRACKED_BODY_ORDER",
]
