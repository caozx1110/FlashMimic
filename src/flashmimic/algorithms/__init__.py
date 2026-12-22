"""FlashSAC algorithm, SimBaV2 ResRMS actor, 4-channel Vector-C51, SIR-PER, and FastLearner ops."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "PreRMSNormResBlock": ("flashmimic.algorithms.actors", "PreRMSNormResBlock"),
    "ResRMSSuperMimicActor": ("flashmimic.algorithms.actors", "ResRMSSuperMimicActor"),
    "SuperMimicStyleActor": ("flashmimic.algorithms.actors", "SuperMimicStyleActor"),
    "build_actor": ("flashmimic.algorithms.actors", "build_actor"),
    "build_resrms_actor": ("flashmimic.algorithms.actors", "build_resrms_actor"),
    "resolve_actor_builder": ("flashmimic.algorithms.actors", "resolve_actor_builder"),
    "FrozenObsNormalizer": ("flashmimic.algorithms.checkpoint", "FrozenObsNormalizer"),
    "RestoredActor": ("flashmimic.algorithms.checkpoint", "RestoredActor"),
    "export_actor_pack": ("flashmimic.algorithms.checkpoint", "export_actor_pack"),
    "load_actor_checkpoint": ("flashmimic.algorithms.checkpoint", "load_actor_checkpoint"),
}

__all__ = (
    "FrozenObsNormalizer",
    "PreRMSNormResBlock",
    "ResRMSSuperMimicActor",
    "RestoredActor",
    "SuperMimicStyleActor",
    "build_actor",
    "build_resrms_actor",
    "export_actor_pack",
    "load_actor_checkpoint",
    "resolve_actor_builder",
)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    val = getattr(import_module(mod_name), attr_name)
    globals()[name] = val
    return val
