# Copyright (c) 2026, Swiss AI Initiative. All rights reserved.

"""Host-memory arena and NUMA binding utilities for CPU offloading."""

import ctypes
import ctypes.util
import logging
import mmap
from typing import List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

# cudaHostRegisterPortable | cudaHostRegisterMapped
_HOST_REGISTER_FLAGS = 0x01 | 0x02
_ALIGN_BYTES = 256
_MIN_CHUNK_BYTES = 4 << 20
_MAX_CHUNK_BYTES = 1 << 30


def _round_up(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


def _load_cdll(lib_name: str, fallbacks: Tuple[str, ...]) -> ctypes.CDLL:
    candidates: List[str] = []
    found = ctypes.util.find_library(lib_name)
    if found:
        candidates.append(found)
    for name in fallbacks:
        if name not in candidates:
            candidates.append(name)
    last_err: Optional[Exception] = None
    for name in candidates:
        try:
            return ctypes.CDLL(name, use_errno=True)
        except OSError as exc:
            last_err = exc
    raise OSError(f"could not load {lib_name} (tried {candidates}): {last_err}")


def _current_gpu_numa_node() -> int:
    """Return the Linux NUMA node local to the current CUDA device."""
    dev = torch.cuda.current_device()
    libcudart = _load_cdll("cudart", ("libcudart.so",))
    bus_buf = ctypes.create_string_buffer(32)
    rc = libcudart.cudaDeviceGetPCIBusId(bus_buf, 32, ctypes.c_int(dev))
    if rc != 0:
        raise RuntimeError(f"cudaDeviceGetPCIBusId failed for device {dev} (rc={rc})")
    bus_id = bus_buf.value.decode().lower()
    with open(f"/sys/bus/pci/devices/{bus_id}/numa_node") as f:
        node = int(f.read().strip())
    if node < 0:
        raise RuntimeError(f"GPU {dev} ({bus_id}) reported no NUMA node ({node})")
    return node


def _bind_memory_to_numa_node(ptr: int, nbytes: int, numa_node: int) -> None:
    """Bind mapped host pages to the GPU's local NUMA node via Linux mbind(MPOL_BIND)."""
    libnuma = _load_cdll("numa", ("libnuma.so.1", "libnuma.so"))
    mpol_bind = 2
    mpol_mf_move = 1 << 1
    words = (numa_node // 64) + 1
    mask = (ctypes.c_ulong * words)()
    mask[numa_node // 64] = 1 << (numa_node % 64)
    maxnode = words * 64 + 1
    rc = libnuma.mbind(
        ctypes.c_void_p(ptr),
        ctypes.c_size_t(nbytes),
        ctypes.c_int(mpol_bind),
        mask,
        ctypes.c_ulong(maxnode),
        ctypes.c_uint(mpol_mf_move),
    )
    if rc != 0:
        errno = ctypes.get_errno()
        raise OSError(errno, f"mbind to NUMA node {numa_node} failed (rc={rc})")


class _MappedHostChunk:
    """One page-locked host allocation mapped into the GPU address space."""

    _numa_warned = False

    def __init__(self, nbytes: int):
        self.nbytes = nbytes
        self._mmap = mmap.mmap(-1, nbytes)
        self._host = torch.frombuffer(self._mmap, dtype=torch.uint8)
        self._ptr = self._host.data_ptr()
        # Bind pages to the GPU's local NUMA node before cudaHostRegister faults them.
        try:
            _bind_memory_to_numa_node(self._ptr, nbytes, _current_gpu_numa_node())
        except Exception as exc:
            if not _MappedHostChunk._numa_warned:
                _MappedHostChunk._numa_warned = True
                logger.warning(f"muon_cpu_offload: NUMA binding skipped ({exc}).")
        cudart = torch.cuda.cudart()
        err = cudart.cudaHostRegister(self._ptr, nbytes, _HOST_REGISTER_FLAGS)
        if err != cudart.cudaError.success:
            raise RuntimeError(f"cudaHostRegister of {nbytes} bytes failed: {err}")
        self._registered = True
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (self._ptr, False),
            "version": 3,
        }
        device = torch.device("cuda", torch.cuda.current_device())
        self.device_view = torch.as_tensor(self, device=device)
        assert self.device_view.data_ptr() == self._ptr, "mapped host memory was copied"
        self._host[0] = 0x5A
        if int(self.device_view[0].item()) != 0x5A:
            raise RuntimeError("device access to registered host memory does not see host writes")
        self._host[0] = 0

    def __del__(self):
        if getattr(self, "_registered", False):
            try:
                torch.cuda.cudart().cudaHostUnregister(self._ptr)
            except Exception:  # interpreter shutdown
                pass
            self._registered = False


class _MappedHostArena:
    """Bump allocator of mapped pinned host tensors with geometric chunk growth."""

    def __init__(
        self,
        min_chunk_bytes: int = _MIN_CHUNK_BYTES,
        max_chunk_bytes: int = _MAX_CHUNK_BYTES,
    ):
        self._next_chunk_bytes = min_chunk_bytes
        self._max_chunk_bytes = max(min_chunk_bytes, max_chunk_bytes)
        self._chunk: Optional[_MappedHostChunk] = None
        self._chunks: List[_MappedHostChunk] = []
        self._offset = 0
        self.total_bytes = 0

    def empty(self, shape, dtype: torch.dtype) -> torch.Tensor:
        """Return a zero-filled CUDA tensor backed by mapped pinned host memory."""
        element_size = torch.empty((), dtype=dtype).element_size()
        numel = torch.Size(shape).numel()
        nbytes = max(1, numel) * element_size
        if self._chunk is None or self._offset + nbytes > self._chunk.nbytes:
            chunk_bytes = max(self._next_chunk_bytes, _round_up(nbytes, mmap.PAGESIZE))
            self._chunk = _MappedHostChunk(chunk_bytes)
            self._chunks.append(self._chunk)
            self._offset = 0
            self.total_bytes += chunk_bytes
            self._next_chunk_bytes = min(self._max_chunk_bytes, chunk_bytes * 2)
        assert self._offset % element_size == 0
        tensor = torch.empty(0, dtype=dtype, device=self._chunk.device_view.device)
        # set_ (not slicing) avoids an autograd view so .data can be swapped freely.
        tensor.set_(
            self._chunk.device_view.untyped_storage(), self._offset // element_size, tuple(shape)
        )
        self._offset = _round_up(self._offset + nbytes, _ALIGN_BYTES)
        return tensor

    def contains(self, tensor: torch.Tensor) -> bool:
        """Return True if ``tensor`` is backed by a chunk in this arena."""
        ptr = tensor.data_ptr()
        return any(chunk._ptr <= ptr < chunk._ptr + chunk.nbytes for chunk in self._chunks)

    def cpu_view(self, tensor: torch.Tensor) -> torch.Tensor:
        """Return the pinned CPU tensor aliasing the exact host memory of ``tensor``."""
        ptr = tensor.data_ptr()
        for chunk in self._chunks:
            if chunk._ptr <= ptr < chunk._ptr + chunk.nbytes:
                start = ptr - chunk._ptr
                nbytes = tensor.numel() * tensor.element_size()
                return chunk._host[start : start + nbytes].view(tensor.dtype).view(tensor.shape)
        raise ValueError("tensor is not in this arena")
