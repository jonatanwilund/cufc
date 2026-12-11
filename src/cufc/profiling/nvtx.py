"""Optional zero-overhead NVTX range markers for NVIDIA Nsight Systems timelines."""

from __future__ import annotations

import importlib
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

_nvtx_mod: Any | None = None
try:
    _nvtx_mod = importlib.import_module("nvtx")
except ImportError:
    _nvtx_mod = None


@contextmanager
def nvtx_range(name: str, *, color: str | None = None) -> Iterator[None]:
    """Push an NVTX range if the ``nvtx`` package is installed, otherwise no-op."""
    if _nvtx_mod is None:
        yield
        return
    with _nvtx_mod.annotate(name, color=color):
        yield
