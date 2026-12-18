"""Single in-flight atomic checkpoint, with an isolated CPU snapshot."""

from concurrent.futures import ThreadPoolExecutor
from copy import copy, deepcopy
from pathlib import Path
import os
import tempfile

import torch


def _cpu_snapshot(state):
    if isinstance(state, torch.Tensor):
        return state.detach().to(device="cpu", copy=True)
    if isinstance(state, dict):
        result = copy(state)
        for key, value in state.items():
            result[key] = _cpu_snapshot(value)
        for key, value in getattr(state, "__dict__", {}).items():
            setattr(result, key, _cpu_snapshot(value))
        return result
    if isinstance(state, list):
        return [_cpu_snapshot(value) for value in state]
    if isinstance(state, tuple):
        items = tuple(_cpu_snapshot(value) for value in state)
        return type(state)(*items) if hasattr(state, "_fields") else items
    return deepcopy(state)


def atomic_save(state, path):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


class AsyncCheckpoint:
    def __init__(self):
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sonic-checkpoint")
        self._pending = None

    def wait(self):
        if self._pending is not None:
            future, path, logger = self._pending
            self._pending = None
            future.result()
            logger.log_save(path)

    def save(self, state, path, logger):
        self.wait()
        self._pending = (self._executor.submit(atomic_save, _cpu_snapshot(state), path), path, logger)

    def close(self):
        try:
            self.wait()
        finally:
            self._executor.shutdown()
