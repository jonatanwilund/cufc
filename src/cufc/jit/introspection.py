"""CUDA device and compiled-kernel resource introspection."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

_CUDA_CORE: Any | None = None
_CUDA_DRIVER: Any | None = None
_DEVICE_INFO_CACHE: dict[int, DeviceInfo] = {}


def _import_cuda_core() -> Any:
    global _CUDA_CORE
    if _CUDA_CORE is not None:
        return _CUDA_CORE
    try:
        import cuda.core as cc
    except ImportError as exc:
        raise ImportError(
            "cuda-core is not installed. Install cufc with the CUDA extra matching "
            "your environment: `uv sync --extra cu12` or `uv sync --extra cu13`."
        ) from exc
    _CUDA_CORE = cc
    return cc


def _import_cuda_driver() -> Any:
    global _CUDA_DRIVER
    if _CUDA_DRIVER is not None:
        return _CUDA_DRIVER
    from cuda.bindings import driver as cudrv

    _CUDA_DRIVER = cudrv
    return cudrv


@dataclass(frozen=True, slots=True)
class DeviceInfo:
    """Hardware properties of a target CUDA GPU relevant to kernel optimization."""

    device_id: int
    name: str
    arch: str
    compute_capability: tuple[int, int]
    multiprocessor_count: int
    warp_size: int
    max_threads_per_block: int
    max_threads_per_multiprocessor: int
    max_registers_per_block: int
    max_registers_per_multiprocessor: int
    max_shared_memory_per_block: int
    max_shared_memory_per_block_optin: int
    max_shared_memory_per_multiprocessor: int
    total_constant_memory: int
    clock_rate_khz: int
    memory_clock_rate_khz: int
    memory_bus_width_bits: int

    @property
    def peak_memory_bandwidth_gbs(self) -> float:
        """Theoretical peak global memory bandwidth in GB/s (DDR factor 2)."""
        # memory_clock_rate_khz * 1e3 (Hz) * 2 (DDR) * (bus_width / 8) / 1e9
        return (self.memory_clock_rate_khz * 2.0 * (self.memory_bus_width_bits / 8.0)) / 1e6


@dataclass(frozen=True, slots=True)
class KernelStats:
    """Static resource footprint and theoretical occupancy of a compiled CUDA kernel."""

    name: str
    arch: str
    num_regs: int
    local_size_bytes: int
    shared_size_bytes: int
    const_size_bytes: int
    max_threads_per_block: int
    max_dynamic_shared_size_bytes: int
    ptx_version: int
    binary_version: int
    block_size: int
    dynamic_shared_bytes: int
    max_active_blocks_per_sm: int
    theoretical_occupancy: float

    @property
    def has_register_spills(self) -> bool:
        """Return True if the kernel allocates per-thread local memory (spills/local arrays)."""
        return self.local_size_bytes > 0

    def summary(self) -> str:
        """Format a concise single-block diagnostic summary of kernel resources."""
        spill_tag = " [SPILL WARNING]" if self.has_register_spills else ""
        return (
            f"Kernel '{self.name}' (sm_{self.arch}): "
            f"regs={self.num_regs}, "
            f"local={self.local_size_bytes}B{spill_tag}, "
            f"shared={self.shared_size_bytes}B (+{self.dynamic_shared_bytes}B dyn), "
            f"const={self.const_size_bytes}B, "
            f"block={self.block_size} -> "
            f"{self.max_active_blocks_per_sm} blocks/SM "
            f"({self.theoretical_occupancy * 100.0:.1f}% occupancy)"
        )


def get_device_info(device_id: int = 0) -> DeviceInfo:
    """Query hardware attributes of the specified CUDA device (cached per device_id)."""
    cached = _DEVICE_INFO_CACHE.get(device_id)
    if cached is not None:
        return cached
    cc = _import_cuda_core()
    dev = cc.Device(device_id)
    dev.set_current()
    props = dev.properties
    cc_val = dev.compute_capability
    info = DeviceInfo(
        device_id=device_id,
        name=str(dev.name),
        arch=str(dev.arch),
        compute_capability=(int(cc_val.major), int(cc_val.minor)),
        multiprocessor_count=int(props.multiprocessor_count),
        warp_size=int(props.warp_size),
        max_threads_per_block=int(props.max_threads_per_block),
        max_threads_per_multiprocessor=int(props.max_threads_per_multiprocessor),
        max_registers_per_block=int(props.max_registers_per_block),
        max_registers_per_multiprocessor=int(props.max_registers_per_multiprocessor),
        max_shared_memory_per_block=int(props.max_shared_memory_per_block),
        max_shared_memory_per_block_optin=int(props.max_shared_memory_per_block_optin),
        max_shared_memory_per_multiprocessor=int(props.max_shared_memory_per_multiprocessor),
        total_constant_memory=int(props.total_constant_memory),
        clock_rate_khz=int(props.clock_rate),
        memory_clock_rate_khz=int(props.memory_clock_rate),
        memory_bus_width_bits=int(props.global_memory_bus_width),
    )
    _DEVICE_INFO_CACHE[device_id] = info
    return info


def inspect_kernel(
    kernel: Any,
    name: str,
    *,
    block_size: int = 128,
    dynamic_shared_bytes: int = 0,
    device_id: int = 0,
    warn_on_spills: bool = True,
) -> KernelStats:
    """Inspect static register, memory, and occupancy attributes of a compiled CUDA kernel.

    Works identically across CUDA 12 and CUDA 13 via ``cuda.core``.
    """
    dev_info = get_device_info(device_id)
    attrs = kernel.attributes

    num_regs = int(attrs.num_regs)
    local_size_bytes = int(attrs.local_size_bytes)
    shared_size_bytes = int(attrs.shared_size_bytes)
    const_size_bytes = int(attrs.const_size_bytes)
    max_threads_per_block = int(attrs.max_threads_per_block)
    max_dynamic_shared_size_bytes = int(attrs.max_dynamic_shared_size_bytes)
    ptx_version = int(attrs.ptx_version)
    binary_version = int(attrs.binary_version)

    active_blocks = int(
        kernel.occupancy.max_active_blocks_per_multiprocessor(block_size, dynamic_shared_bytes)
    )
    active_threads = active_blocks * block_size
    occupancy = min(1.0, active_threads / float(dev_info.max_threads_per_multiprocessor))

    stats = KernelStats(
        name=name,
        arch=dev_info.arch,
        num_regs=num_regs,
        local_size_bytes=local_size_bytes,
        shared_size_bytes=shared_size_bytes,
        const_size_bytes=const_size_bytes,
        max_threads_per_block=max_threads_per_block,
        max_dynamic_shared_size_bytes=max_dynamic_shared_size_bytes,
        ptx_version=ptx_version,
        binary_version=binary_version,
        block_size=block_size,
        dynamic_shared_bytes=dynamic_shared_bytes,
        max_active_blocks_per_sm=active_blocks,
        theoretical_occupancy=occupancy,
    )

    if warn_on_spills and stats.has_register_spills:
        warnings.warn(
            f"CUDA kernel '{name}' uses {local_size_bytes} bytes/thread of local memory "
            f"(regs={num_regs}, sm_{dev_info.arch}), indicating register spilling or "
            "dynamically indexed thread-local arrays.",
            RuntimeWarning,
            stacklevel=2,
        )

    return stats
