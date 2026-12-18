"""Host-pinned UVA zero-copy motion table and Triton gather kernel.

Keeps large full-library motion feature tables (e.g. 47.5M x 240D = 42.49 GiB)
resident in host pinned memory registered via ``cudaHostRegister(Mapped)`` and
reads only the active per-step frame rows directly from GPU threads over PCIe
UVA. Because the gather is a pure CUDA/Triton kernel with zero host-side
synchronization, it is natively compatible with ``torch.cuda.CUDAGraph``
(``ObsGraph``) and introduces zero ``torch._dynamo`` recompilations while
preserving bitwise equality (``max_abs_diff == 0.0``) with GPU-resident tables.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import weakref
from typing import Any

import torch

MOTION_TABLE_STORAGE_CUDA = "cuda"
MOTION_TABLE_STORAGE_CPU_PINNED = "cpu_pinned"
_VALID_STORAGE_MODES = frozenset({MOTION_TABLE_STORAGE_CUDA, MOTION_TABLE_STORAGE_CPU_PINNED})

_CUDA_HOST_REGISTER_MAPPED = 2
_LIBCUDART: ctypes.CDLL | None = None
_TRITON_KERNEL_CACHE: Any = None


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


def _unregister_host_ptr(host_ptr: int, state: list[bool]) -> None:
    if not state[0]:
        return
    state[0] = False
    try:
        lib = _get_libcudart()
        lib.cudaHostUnregister(ctypes.c_void_p(host_ptr))
    except Exception:
        # Process shutdown / CUDA context teardown may already have released registrations.
        pass


class HostPinnedMotionHandle:
    """Device-accessible UVA pointer registered over a CPU float32 tensor.

    Implements ``data_ptr()`` and ``dtype`` so Triton can pass the registered
    host virtual address directly as a typed pointer argument.
    """

    def __init__(
        self,
        tensor: torch.Tensor,
        *,
        host_ptr: int,
        device_ptr: int,
        nbytes: int,
        registered: bool,
    ) -> None:
        self._tensor_ref = tensor
        self.host_ptr = int(host_ptr)
        self._device_ptr = int(device_ptr)
        self.nbytes = int(nbytes)
        self.dtype = tensor.dtype
        self._state = [bool(registered)]
        self._finalizer = (
            weakref.finalize(self, _unregister_host_ptr, self.host_ptr, self._state)
            if registered
            else None
        )

    @property
    def registered(self) -> bool:
        return bool(self._state[0])

    def data_ptr(self) -> int:
        if not self._state[0]:
            raise RuntimeError("HostPinnedMotionHandle has already been unregistered")
        return self._device_ptr

    def unregister(self) -> None:
        """Immediately release CUDA host pinning so OS memory is reclaimable."""
        if self._finalizer is not None and self._finalizer.alive:
            self._finalizer()
        elif self._state[0]:
            _unregister_host_ptr(self.host_ptr, self._state)
        self._tensor_ref = None  # type: ignore[assignment]


def register_cuda_mapped(tensor: torch.Tensor, *, device: torch.device) -> HostPinnedMotionHandle:
    """Pin and UVA-map a contiguous CPU float32 tensor for direct GPU reads."""
    if tensor.device.type != "cpu":
        raise ValueError(f"register_cuda_mapped requires a CPU tensor, got {tensor.device}")
    if tensor.dtype != torch.float32 or not tensor.is_contiguous():
        raise ValueError("register_cuda_mapped requires a contiguous float32 CPU tensor")
    nbytes = int(tensor.numel()) * int(tensor.element_size())
    host_ptr = int(tensor.data_ptr())
    if nbytes == 0:
        return HostPinnedMotionHandle(
            tensor, host_ptr=host_ptr, device_ptr=host_ptr, nbytes=0, registered=False
        )
    with torch.cuda.device(device):
        torch.cuda.init()
        lib = _get_libcudart()
        rc = int(lib.cudaHostRegister(ctypes.c_void_p(host_ptr), nbytes, _CUDA_HOST_REGISTER_MAPPED))
        if rc != 0:
            raise RuntimeError(
                f"cudaHostRegister(Mapped) failed with CUDA error {rc} for {nbytes} bytes "
                f"({nbytes / 2**30:.2f} GiB). Check host RAM and ulimit -l."
            )
        dev_ptr = ctypes.c_void_p()
        rc_dp = int(lib.cudaHostGetDevicePointer(ctypes.byref(dev_ptr), ctypes.c_void_p(host_ptr), 0))
        if rc_dp != 0 or not dev_ptr.value:
            lib.cudaHostUnregister(ctypes.c_void_p(host_ptr))
            raise RuntimeError(f"cudaHostGetDevicePointer failed with CUDA error {rc_dp}")
    return HostPinnedMotionHandle(
        tensor,
        host_ptr=host_ptr,
        device_ptr=int(dev_ptr.value),
        nbytes=nbytes,
        registered=True,
    )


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
]
