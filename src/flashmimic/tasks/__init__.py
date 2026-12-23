"""Shared task constants, analytical terrain utilities, and host-pinned UVA motion table."""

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
from flashmimic.tasks.pinned_motion_table import (
    MOTION_TABLE_STORAGE_CPU_PINNED,
    MOTION_TABLE_STORAGE_CUDA,
    HostPinnedMotionHandle,
    gather_pinned_rows,
    normalize_motion_table_storage,
    register_cuda_mapped,
)

__all__ = [
    "AnalyticalTerrainManager",
    "AnalyticalTerrainTable",
    "DEFAULT_HEIGHT_SCAN_DIM",
    "G1_JOINT_ORDER",
    "GROUND_GEOM_NAMES",
    "GROUND_SUPPORT_BODY_NAMES",
    "HostPinnedMotionHandle",
    "MAX_TERRAIN_BOXES",
    "MOTION_TABLE_STORAGE_CPU_PINNED",
    "MOTION_TABLE_STORAGE_CUDA",
    "TERRAIN_GEOM_PREFIX",
    "TRACKED_BODY_ORDER",
    "gather_pinned_rows",
    "normalize_motion_table_storage",
    "register_cuda_mapped",
]
