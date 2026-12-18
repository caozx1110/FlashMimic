"""Fail-closed device checks that do not force a host read on the step path."""

from __future__ import annotations

import torch


def require(env, ok: torch.Tensor, name: str, message: str) -> None:
    """Check a 0-d bool device verdict through the env's deferred verdicts.

    UniLab's ``TorchEnv.require`` ANDs the verdict into a persistent device
    flag and raises ``ValueError(message)`` at the next finite-validation poll
    when deferred validation is on; otherwise it reads and raises at once.
    Environments without ``require`` keep the eager read.
    """
    check = getattr(env, "require", None)
    if callable(check):
        check(ok, name, message)
    elif not bool(ok):
        raise ValueError(message)
