"""Mixed-space block PETSc MatNest wrapper for GPU-resident PCFIELDSPLIT solves."""

from __future__ import annotations

from typing import Any

import numpy.typing as npt
import ufl

from cufc.frontend.ufl_analysis import extract_block_forms
from cufc.jit.nvrtc_backend import CompileOptions
from cufc.petsc.matshell import CufcMatShell
from cufc.petsc.vec_interop import _import_petsc, create_cuda_vec
from cufc.runtime.mesh_gpu import MeshGPU


class CufcBlockMatShell:
    """Decompose a mixed-element bilinear UFL form into a GPU-resident PETSc ``MatNest``.

    Uses ``ufl.extract_blocks(form)`` to compile each non-zero block ``(i, j)`` as a
    separate ``CufcMatShell`` (preventing register explosion across mixed polynomial orders
    such as Taylor-Hood ``P2-P1`` Stokes) and wires them into a ``VECCUDA`` ``MatNest``
    ready for ``KSP`` + ``PCFIELDSPLIT``.
    """

    def __init__(
        self,
        form: ufl.Form,
        meshes: list[MeshGPU],
        *,
        comm: Any | None = None,
        constants: npt.NDArray[Any] | list[float] | None = None,
        max_regs_32bit: int = 64,
        compile_options: CompileOptions | None = None,
        warn_on_spills: bool = True,
    ) -> None:
        PETSc = _import_petsc()
        self.comm = comm if comm is not None else PETSc.COMM_SELF
        self.meshes = meshes

        blocks = extract_block_forms(form)
        n_rows = len(blocks)
        n_cols = len(blocks[0])
        if n_rows != len(meshes) or n_cols != len(meshes):
            raise ValueError(
                f"Expected {n_rows}x{n_cols} block meshes, got {len(meshes)}."
            )

        self.sub_shells: list[list[CufcMatShell | None]] = []
        sub_mats: list[list[Any]] = []

        for i in range(n_rows):
            row_shells: list[CufcMatShell | None] = []
            row_mats: list[Any] = []
            for j in range(n_cols):
                blk_form = blocks[i][j]
                if blk_form is None:
                    row_shells.append(None)
                    row_mats.append(None)
                else:
                    shell = CufcMatShell(
                        blk_form,
                        meshes[i],
                        trial_mesh=meshes[j],
                        comm=self.comm,
                        constants=constants,
                        compile_diagonal=(i == j),
                        max_regs_32bit=max_regs_32bit,
                        compile_options=compile_options,
                        warn_on_spills=warn_on_spills,
                    )
                    row_shells.append(shell)
                    row_mats.append(shell.mat)
            self.sub_shells.append(row_shells)
            sub_mats.append(row_mats)

        self._mat = PETSc.Mat().createNest(sub_mats, comm=self.comm)
        self._mat.setVecType(PETSc.Vec.Type.CUDA)
        self._mat.setUp()
        self._destroyed = False

    @property
    def mat(self) -> Any:
        return self._mat

    def create_nest_vec(self) -> Any:
        """Create a GPU-resident PETSc ``VECNEST`` composed of ``VECCUDA`` sub-vectors."""
        PETSc = _import_petsc()
        sub_vecs = [
            create_cuda_vec(m.total_dofs, comm=self.comm, block_size=m.block_size)
            for m in self.meshes
        ]
        nest = PETSc.Vec().createNest(sub_vecs, comm=self.comm)
        for v in sub_vecs:
            v.destroy()
        return nest

    def get_fieldsplit_is(self) -> tuple[Any, ...]:
        """Return the PETSc ``IS`` tuple for configuring ``PCFIELDSPLIT``."""
        row_iss, _ = self._mat.getNestISs()
        return tuple(row_iss)

    def destroy(self) -> None:
        if self._destroyed:
            return
        self._mat.destroy()
        for row in self.sub_shells:
            for sh in row:
                if sh is not None:
                    sh.destroy()
        self._destroyed = True

    def __enter__(self) -> CufcBlockMatShell:
        return self

    def __exit__(self, *_: object) -> None:
        self.destroy()
