"""Host-pinned UVA zero-copy motion table and Triton gather kernel.

Keeps large full-library motion feature tables (e.g. 47.52M x 240D = 42.49 GiB)
resident in host pinned memory registered via ``cudaHostRegister(Mapped)`` and
reads only active per-step frame rows directly from GPU threads over PCIe UVA.
Because the gather executes purely on device with 64-bit byte offsets and zero
host synchronization, it is compatible with static CUDA Graphs and preserves
bitwise equality (``max_abs_diff == 0.0``) with GPU-resident tables.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
import threading
import weakref
from typing import Any

import torch

MOTION_TABLE_STORAGE_CUDA = "cuda"
MOTION_TABLE_STORAGE_CPU_PINNED = "cpu_pinned"
_VALID_STORAGE_MODES = frozenset({MOTION_TABLE_STORAGE_CUDA, MOTION_TABLE_STORAGE_CPU_PINNED})

_CUDA_HOST_REGISTER_MAPPED = 2
_LIBCUDART: ctypes.CDLL | None = None
_TRITON_KERNEL_CACHE: Any = None
_LOGGER = logging.getLogger(__name__)
_REGISTRY_LOCK = threading.Lock()
_REGISTERED_HOST_RANGES: dict[int, tuple[int, object]] = {}
_FAILED_UNREGISTER_STATES: dict[object, dict[str, Any]] = {}


def normalize_motion_table_storage(value: str | None) -> str:
    """Validate and normalize ``motion_table_storage``; unknown values fail closed."""
    if value is None:
        return MOTION_TABLE_STORAGE_CUDA
    if not isinstance(value, str):
        raise ValueError(
            f"motion_table_storage must be a string (cuda or cpu_pinned), got {value!r}"
        )
    text = value.strip().lower()
    if text not in _VALID_STORAGE_MODES:
        raise ValueError(
            f"Unsupported motion_table_storage {value!r}; expected cuda or cpu_pinned"
        )
    return text


def _get_libcudart() -> ctypes.CDLL:
    global _LIBCUDART
    if _LIBCUDART is not None:
        return _LIBCUDART
    candidates = ("libcudart.so", "libcudart.so.13", "libcudart.so.12")
    found = ctypes.util.find_library("cudart")
    if found:
        candidates = (found, *candidates)
    last_exc: Exception | None = None
    for name in candidates:
        try:
            lib = ctypes.CDLL(name)
            lib.cudaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
            lib.cudaHostRegister.restype = ctypes.c_int
            lib.cudaHostUnregister.argtypes = [ctypes.c_void_p]
            lib.cudaHostUnregister.restype = ctypes.c_int
            lib.cudaHostGetDevicePointer.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_void_p,
                ctypes.c_uint,
            ]
            lib.cudaHostGetDevicePointer.restype = ctypes.c_int
            _LIBCUDART = lib
            return lib
        except OSError as exc:
            last_exc = exc
    raise RuntimeError(f"Could not load libcudart for cpu_pinned motion table: {last_exc}")


def _reserve_host_range(host_ptr: int, nbytes: int, owner_token: object) -> None:
    """Enforce exclusive host-address-range ownership across active CUDA-mapped registrations."""
    end_ptr = host_ptr + nbytes
    with _REGISTRY_LOCK:
        for existing_start, (existing_end, _existing_owner) in _REGISTERED_HOST_RANGES.items():
            if host_ptr < existing_end and existing_start < end_ptr:
                raise RuntimeError(
                    f"Host address range [{host_ptr:#x}, {end_ptr:#x}) overlaps an active "
                    f"CUDA-mapped registration [{existing_start:#x}, {existing_end:#x}); "
                    "exclusive ownership requires unregistering the existing handle first."
                )
        _REGISTERED_HOST_RANGES[host_ptr] = (end_ptr, owner_token)


def _release_host_range(host_ptr: int, owner_token: object) -> None:
    """Release a reserved host address range only if still owned by ``owner_token``."""
    with _REGISTRY_LOCK:
        entry = _REGISTERED_HOST_RANGES.get(host_ptr)
        if entry is not None and entry[1] is owner_token:
            del _REGISTERED_HOST_RANGES[host_ptr]


def _retain_failed_state(state: dict[str, Any]) -> None:
    owner_token = state["owner_token"]
    with _REGISTRY_LOCK:
        _FAILED_UNREGISTER_STATES[owner_token] = state


def _discard_failed_state(owner_token: object) -> None:
    with _REGISTRY_LOCK:
        _FAILED_UNREGISTER_STATES.pop(owner_token, None)


def _unregister_host_ptr(
    host_ptr: int,
    state: dict[str, Any],
    *,
    raise_on_error: bool,
) -> None:
    lock: threading.Lock = state["lock"]
    owner_token = state["owner_token"]
    with lock:
        if not state["registered"]:
            return
        dev = state.get("device")
        if (
            dev is not None
            and getattr(dev, "type", None) == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.is_initialized()
        ):
            try:
                torch.cuda.synchronize(dev)
            except Exception as exc:
                state["error"] = f"synchronize_failed: {exc}"
                _retain_failed_state(state)
                _LOGGER.warning(
                    "CUDA synchronize failed before releasing host mapping (%#x) on %s: %s",
                    host_ptr,
                    dev,
                    exc,
                )
                if raise_on_error:
                    raise RuntimeError(
                        f"Failed to synchronize CUDA device {dev} before releasing host mapping ({host_ptr:#x}): {exc}"
                    ) from exc
                return
        if state.get("owns_registration", True):
            try:
                lib = _get_libcudart()
                rc = int(lib.cudaHostUnregister(ctypes.c_void_p(host_ptr)))
            except Exception as exc:
                state["error"] = str(exc)
                _retain_failed_state(state)
                _LOGGER.warning("cudaHostUnregister(%#x) raised: %s", host_ptr, exc)
                if raise_on_error:
                    raise RuntimeError(f"cudaHostUnregister({host_ptr:#x}) failed: {exc}") from exc
                return
            if rc != 0:
                state["error"] = rc
                _retain_failed_state(state)
                _LOGGER.warning(
                    "cudaHostUnregister(%#x) failed with CUDA error %d; registration state and storage retained",
                    host_ptr,
                    rc,
                )
                if raise_on_error:
                    raise RuntimeError(
                        f"cudaHostUnregister failed with CUDA error {rc} for host pointer {host_ptr:#x}"
                    )
                return
        state["registered"] = False
        state["error"] = None
        state["tensor_ref"] = None
        _discard_failed_state(owner_token)
        _release_host_range(host_ptr, owner_token)


def retry_failed_unregistrations() -> int:
    """Retry any retained failed host unregistrations; returns count remaining registered."""
    with _REGISTRY_LOCK:
        pending = list(_FAILED_UNREGISTER_STATES.values())
    for state in pending:
        _unregister_host_ptr(int(state["host_ptr"]), state, raise_on_error=False)
    with _REGISTRY_LOCK:
        return len(_FAILED_UNREGISTER_STATES)


def _finalize_host_ptr(host_ptr: int, state: dict[str, Any]) -> None:
    _unregister_host_ptr(host_ptr, state, raise_on_error=False)


class HostPinnedMotionHandle:
    """Device-accessible UVA pointer registered over a CPU float32 tensor.

    Implements ``data_ptr()`` and ``dtype`` so Triton and Warp can pass the
    registered host virtual address directly as a typed pointer argument.
    """

    def __init__(
        self,
        tensor: torch.Tensor,
        *,
        host_ptr: int,
        device_ptr: int,
        nbytes: int,
        registered: bool,
        device: torch.device | None = None,
        owns_registration: bool = True,
        owner_token: object | None = None,
        _state: dict[str, Any] | None = None,
    ) -> None:
        self._tensor_ref: torch.Tensor | None = tensor
        self.host_ptr = int(host_ptr)
        self._device_ptr = int(device_ptr)
        self.nbytes = int(nbytes)
        self.dtype = tensor.dtype
        self.device = device
        if _state is not None:
            self._state = _state
            self._owner_token = _state["owner_token"]
        else:
            self._owner_token = object() if owner_token is None else owner_token
            self._state = {
                "registered": bool(registered),
                "owns_registration": bool(owns_registration),
                "error": None,
                "device": device,
                "host_ptr": self.host_ptr,
                "lock": threading.Lock(),
                "owner_token": self._owner_token,
                "tensor_ref": tensor if registered else None,
            }
        self._finalizer = (
            weakref.finalize(self, _finalize_host_ptr, self.host_ptr, self._state)
            if self._state["registered"]
            else None
        )

    @property
    def registered(self) -> bool:
        return bool(self._state["registered"])

    @property
    def owns_registration(self) -> bool:
        return bool(self._state["owns_registration"])

    @property
    def unregister_error(self) -> int | str | None:
        return self._state["error"]

    def data_ptr(self) -> int:
        with self._state["lock"]:
            if not self._state["registered"]:
                raise RuntimeError("HostPinnedMotionHandle has already been unregistered")
            return self._device_ptr

    def unregister(self) -> None:
        """Synchronize the mapped device and release CUDA host pinning if owned."""
        _unregister_host_ptr(self.host_ptr, self._state, raise_on_error=True)
        if self._finalizer is not None and self._finalizer.alive:
            self._finalizer.detach()
        self._tensor_ref = None


def register_cuda_mapped(tensor: torch.Tensor, *, device: torch.device) -> HostPinnedMotionHandle:
    """Pin and UVA-map a contiguous CPU float32 tensor for direct GPU reads.

    Uses single ownership to avoid duplicate host copies and double CUDA registration:
      - Unpinned CPU tensors are registered in place via ``cudaHostRegister(Mapped)``
        and unregistered on ``unregister()`` (``owns_registration=True``).
      - Tensors already pinned by PyTorch (``tensor.is_pinned() == True``) reuse
        their existing CUDA host mapping directly via ``cudaHostGetDevicePointer``
        without calling ``cudaHostRegister`` or ``cudaHostUnregister``
        (``owns_registration=False``).

    Enforces exclusive handle ownership per host address range: attempting to
    register an overlapping range before unregistering the active handle raises
    ``RuntimeError`` without disturbing the existing mapping.
    """
    if tensor.device.type != "cpu":
        raise ValueError(f"register_cuda_mapped requires a CPU tensor, got {tensor.device}")
    if tensor.dtype != torch.float32 or not tensor.is_contiguous():
        raise ValueError("register_cuda_mapped requires a contiguous float32 CPU tensor")
    target_device = torch.device(device)
    if target_device.type != "cuda":
        raise ValueError(f"register_cuda_mapped requires a CUDA target device, got {target_device}")
    nbytes = int(tensor.numel()) * int(tensor.element_size())
    host_ptr = int(tensor.data_ptr())
    if nbytes == 0:
        return HostPinnedMotionHandle(
            tensor,
            host_ptr=host_ptr,
            device_ptr=host_ptr,
            nbytes=0,
            registered=False,
            owns_registration=False,
            device=target_device,
        )
    already_pinned = bool(tensor.is_pinned())
    owner_token = object()
    reg_state: dict[str, Any] = {
        "registered": False,
        "owns_registration": not already_pinned,
        "error": None,
        "device": target_device,
        "host_ptr": host_ptr,
        "lock": threading.Lock(),
        "owner_token": owner_token,
        "tensor_ref": tensor,
    }
    _reserve_host_range(host_ptr, nbytes, owner_token)
    did_host_register = False
    try:
        with torch.cuda.device(target_device):
            torch.cuda.init()
            lib = _get_libcudart()
            if not already_pinned:
                raw_rc = lib.cudaHostRegister(
                    ctypes.c_void_p(host_ptr), nbytes, _CUDA_HOST_REGISTER_MAPPED
                )
                if int(raw_rc) != 0:
                    raise RuntimeError(
                        f"cudaHostRegister(Mapped) failed with CUDA error {int(raw_rc)} for {nbytes} bytes "
                        f"({nbytes / 2**30:.2f} GiB). Check host RAM and ulimit -l."
                    )
                did_host_register = True
            reg_state["registered"] = True
            dev_ptr = ctypes.c_void_p()
            rc_dp = int(
                lib.cudaHostGetDevicePointer(ctypes.byref(dev_ptr), ctypes.c_void_p(host_ptr), 0)
            )
            if rc_dp != 0 or not dev_ptr.value:
                raise RuntimeError(f"cudaHostGetDevicePointer failed with CUDA error {rc_dp}")
        return HostPinnedMotionHandle(
            tensor,
            host_ptr=host_ptr,
            device_ptr=int(dev_ptr.value),
            nbytes=nbytes,
            registered=True,
            owns_registration=not already_pinned,
            device=target_device,
            owner_token=owner_token,
            _state=reg_state,
        )
    except BaseException:
        if did_host_register:
            reg_state["registered"] = True
            _unregister_host_ptr(host_ptr, reg_state, raise_on_error=False)
            if reg_state["registered"]:
                _LOGGER.warning(
                    "Rollback cudaHostUnregister(%#x) failed (%s); retaining tensor storage for retry",
                    host_ptr,
                    reg_state["error"],
                )
        else:
            reg_state["registered"] = False
            reg_state["tensor_ref"] = None
            _release_host_range(host_ptr, owner_token)
        raise


def _get_uva_gather_kernels():
    global _TRITON_KERNEL_CACHE
    if _TRITON_KERNEL_CACHE is not None:
        return _TRITON_KERNEL_CACHE
    import triton
    import triton.language as tl

    @triton.jit
    def _uva_gather_1d(
        table_ptr,
        idx_ptr,
        out_ptr,
        WIDTH: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        row_i = tl.program_id(0).to(tl.int64)
        src_row = tl.load(idx_ptr + row_i).to(tl.int64)
        col = tl.arange(0, BLOCK_W)
        mask = col < WIDTH
        # int64 byte offset: 47.5M * 240 * 4B = 45.6 GB > int32 max.
        val = tl.load(table_ptr + src_row * WIDTH + col, mask=mask, other=0.0)
        tl.store(out_ptr + row_i * WIDTH + col, val, mask=mask)

    @triton.jit
    def _uva_gather_2d(
        table_ptr,
        idx_ptr,
        out_ptr,
        WIDTH: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        row_i = tl.program_id(0).to(tl.int64)
        col = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)
        mask = col < WIDTH
        src_row = tl.load(idx_ptr + row_i).to(tl.int64)
        val = tl.load(table_ptr + src_row * WIDTH + col, mask=mask, other=0.0)
        tl.store(out_ptr + row_i * WIDTH + col, val, mask=mask)

    _TRITON_KERNEL_CACHE = (_uva_gather_1d, _uva_gather_2d, triton)
    return _TRITON_KERNEL_CACHE


def gather_pinned_rows(
    table: torch.Tensor,
    uva_handle: HostPinnedMotionHandle | None,
    indices: torch.Tensor,
    *,
    device: torch.device,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather rows indexed by ``indices`` from a host-pinned table onto ``device``.

    Supports both 2D ``(N, W)`` and ND ``(N, *trailing)`` tables, returning
    ``(indices.numel(), *trailing)`` on ``device`` with exact bitwise parity.
    """
    flat_indices = indices.reshape(-1)
    trailing = table.shape[1:]
    width = 1
    for dim in trailing:
        width *= int(dim)
    n_rows = int(flat_indices.numel())

    if out is None:
        result = torch.empty((n_rows, *trailing), dtype=table.dtype, device=device)
    else:
        if out.shape != (n_rows, *trailing) or out.dtype != table.dtype or out.device != device:
            raise ValueError(
                f"gather_pinned_rows out mismatch: got {tuple(out.shape)} {out.dtype} {out.device}, "
                f"expected {(n_rows, *trailing)} {table.dtype} {device}"
            )
        result = out

    if n_rows == 0 or width == 0:
        return result

    if device.type != "cuda" or uva_handle is None:
        cpu_idx = flat_indices.to(device=table.device, dtype=torch.int64)
        gathered = table.index_select(0, cpu_idx)
        if gathered.device != device:
            gathered = gathered.to(device=device)
        if out is not None:
            result.copy_(gathered)
            return result
        return gathered

    if flat_indices.device != device:
        flat_indices = flat_indices.to(device=device)
    if flat_indices.dtype not in (torch.int32, torch.int64):
        flat_indices = flat_indices.to(dtype=torch.int64)
    if not flat_indices.is_contiguous():
        flat_indices = flat_indices.contiguous()

    out_2d = result.reshape(n_rows, width)
    if not out_2d.is_contiguous():
        raise ValueError("gather_pinned_rows requires contiguous output buffer")

    kernel_1d, kernel_2d, triton = _get_uva_gather_kernels()
    if width <= 1024:
        block_w = max(32, int(triton.next_power_of_2(width)))
        num_warps = 4 if block_w <= 256 else 8
        kernel_1d[(n_rows,)](
            uva_handle,
            flat_indices,
            out_2d,
            WIDTH=width,
            BLOCK_W=block_w,
            num_warps=num_warps,
        )
    else:
        block_w = 256
        grid = (n_rows, triton.cdiv(width, block_w))
        kernel_2d[grid](
            uva_handle,
            flat_indices,
            out_2d,
            WIDTH=width,
            BLOCK_W=block_w,
            num_warps=4,
        )
    return result


__all__ = [
    "HostPinnedMotionHandle",
    "MOTION_TABLE_STORAGE_CPU_PINNED",
    "MOTION_TABLE_STORAGE_CUDA",
    "gather_pinned_rows",
    "normalize_motion_table_storage",
    "register_cuda_mapped",
    "retry_failed_unregistrations",
]
