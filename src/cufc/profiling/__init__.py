"""Built-in CUDA-event profiling telemetry, roofline reporting, and NVTX markers."""

from cufc.profiling.nvtx import nvtx_range
from cufc.profiling.telemetry import ProfileReport, benchmark_operator

__all__ = [
    "ProfileReport",
    "benchmark_operator",
    "nvtx_range",
]
