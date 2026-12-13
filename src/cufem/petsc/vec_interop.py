"""Zero-copy GPU interoperability between PETSc VECCUDA vectors and cuda.core Buffers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Literal

import numpy as np

from cufem.cufc.codegen.cuda_emitter import ScalarTypeName
from cufem.cufc.jit.introspection import _import_cuda_core

AccessMode = Literal["r", "w", "rw"]

_PETSC_MOD: Any | None = None
_PETSC_SCALAR_TYPE: ScalarTypeName | None = None
_PETSC_SCALAR_ITEMSIZE: int | None = None


def _import_petsc() -> Any:
    global _PETSC_MOD
    if _PETSC_MOD is not None:
        return _PETSC_MOD
    try:
        from petsc4py import PETSc
    except ImportError as exc:
        raise ImportError(
            "petsc4py is not installed. Link it against a CUDA-enabled PETSc build, e.g.:\n"
            "  PETSC_DIR=/path/to/petsc PETSC_ARCH=arch-linux-c-opt "
            "uv pip install /path/to/petsc/src/binding/petsc4py"
        ) from exc
    _PETSC_MOD = PETSc
    return PETSc


def petsc_scalar_type() -> ScalarTypeName:
    """Return the cufc scalar type name matching PETSc's compiled ``PetscScalar`` precision."""
    global _PETSC_SCALAR_TYPE, _PETSC_SCALAR_ITEMSIZE
    if _PETSC_SCALAR_TYPE is not None:
        return _PETSC_SCALAR_TYPE
    PETSc = _import_petsc()
    dt = np.dtype(PETSc.ScalarType)
    _PETSC_SCALAR_ITEMSIZE = int(dt.itemsize)
    if dt == np.dtype(np.float64):
        _PETSC_SCALAR_TYPE = "float64"
        return "float64"
    if dt == np.dtype(np.float32):
        _PETSC_SCALAR_TYPE = "float32"
        return "float32"
    raise NotImplementedError(f"Unsupported PETSc.ScalarType for cufc: {dt!r}")


def petsc_scalar_itemsize() -> int:
    """Return cached byte size of ``PetscScalar`` (4 or 8)."""
    if _PETSC_SCALAR_ITEMSIZE is None:
        petsc_scalar_type()
    assert _PETSC_SCALAR_ITEMSIZE is not None
    return _PETSC_SCALAR_ITEMSIZE


def validate_cuda_vec(vec: Any) -> None:
    """Raise ``TypeError`` if ``vec`` is not a GPU-resident PETSc ``VECCUDA`` vector."""
    vec_type = str(vec.getType())
    if "cuda" not in vec_type:
        raise TypeError(
            f"Expected a GPU-resident VECCUDA PETSc Vec, got type {vec_type!r}. "
            "Configure PETSc with `-vec_type cuda` or `vec.setType(PETSc.Vec.Type.CUDA)`."
        )


def get_petsc_stream() -> Any:
    """Return the ``cuda.core`` stream matching PETSc's default CUDA execution stream."""
    cc = _import_cuda_core()
    return cc.LEGACY_DEFAULT_STREAM


def create_cuda_vec(
    local_size: int,
    *,
    global_size: int | None = None,
    comm: Any | None = None,
    block_size: int = 1,
) -> Any:
    """Create and allocate a GPU-resident PETSc ``VECCUDA`` vector."""
    PETSc = _import_petsc()
    vec_comm = comm if comm is not None else PETSc.COMM_SELF
    vec = PETSc.Vec().create(comm=vec_comm)
    vec.setType(PETSc.Vec.Type.CUDA)
    vec.setSizes((local_size, global_size), bsize=block_size)
    vec.setUp()
    return vec


@contextmanager
def petsc_vec_buffer(vec: Any, mode: AccessMode = "r") -> Iterator[Any]:
    """Yield a zero-copy ``cuda.core.Buffer`` pointing directly into a PETSc ``VECCUDA`` vector.

    Uses ``Vec.getCUDAHandle`` / ``Vec.restoreCUDAHandle`` (thin wrappers over PETSc's
    ``VecCUDAGetArrayRead``, ``VecCUDAGetArrayWrite``, and ``VecCUDAGetArray``), so PETSc's
    internal GPU offload state stays strictly up to date with zero host-device copies.
    """
    validate_cuda_vec(vec)
    cc = _import_cuda_core()
    nbytes = int(vec.getLocalSize()) * petsc_scalar_itemsize()

    handle = vec.getCUDAHandle(mode)
    buf = cc.Buffer.from_handle(int(handle), nbytes)
    try:
        yield buf
    finally:
        buf.close()
        vec.restoreCUDAHandle(handle, mode)
