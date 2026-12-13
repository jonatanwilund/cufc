"""Mixed-space block PETSc MatNest wrapper for GPU-resident PCFIELDSPLIT solves."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import ufl

from cufc.frontend.ufl_analysis import extract_block_forms
from cufc.jit.nvrtc_backend import CompileOptions, compile_cuda_kernel
from cufc.petsc.matshell import _BC_LIFT_HELPERS, CufcMatShell
from cufc.petsc.vec_interop import (
    _import_petsc,
    create_cuda_vec,
    get_petsc_stream,
    petsc_scalar_type,
    petsc_vec_buffer,
)
from cufc.runtime.mesh_gpu import MeshGPU

_SUBTRACT_VEC_KERNEL = """
extern "C" __global__ void __launch_bounds__(256)
cufc_sub_inplace(int n, const {ctype}* __restrict__ a, {ctype}* __restrict__ b) {{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {{
        b[i] -= a[i];
    }}
}}
""".lstrip()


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
        self._stream = get_petsc_stream()
        self._extract_bc_kernel: Any | None = None
        self._sub_kernel: Any | None = None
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

    def lift_rhs(self, b_nest: Any, g_nest: Any | None = None) -> None:
        """Apply inhomogeneous Dirichlet lifting across all ``MatNest`` blocks on GPU.

        Computes ``b_i <- b_i - sum_j A_{ij,raw} g_{bc,j}`` on interior DOFs and sets
        ``b_i[bc_i] = g_i[bc_i]`` for every block ``i`` with Dirichlet BCs. When
        ``g_nest`` is ``None``, reads boundary values directly from each block's
        ``meshes[j].d_bc_values``.
        """
        if self._extract_bc_kernel is None or self._sub_kernel is None:
            ctype = "float" if petsc_scalar_type() == "float32" else "double"
            dev_id = self.meshes[0].device_id
            self._extract_bc_kernel = compile_cuda_kernel(
                _BC_LIFT_HELPERS.format(ctype=ctype),
                "cufc_extract_bc_only",
                device_id=dev_id,
                block_size=256,
                warn_on_spills=False,
            )
            self._sub_kernel = compile_cuda_kernel(
                _SUBTRACT_VEC_KERNEL.format(ctype=ctype),
                "cufc_sub_inplace",
                device_id=dev_id,
                block_size=256,
                warn_on_spills=False,
            )

        b_vecs = b_nest.getNestSubVecs()
        g_vecs = g_nest.getNestSubVecs() if g_nest is not None else None
        n_blocks = len(self.meshes)

        # 1. Extract g_{bc, j} (zero on interior, g on BC DOFs) for every block with BCs
        d_g_bc_list: list[Any | None] = [None] * n_blocks
        owned_tmp: list[Any] = []
        try:
            for j, mesh_j in enumerate(self.meshes):
                if mesh_j.d_bc_mask is None:
                    continue
                nj = mesh_j.total_dofs
                d_g_bc = mesh_j.device.allocate(nj * mesh_j.dtype.itemsize, stream=self._stream)
                owned_tmp.append(d_g_bc)
                grid_j = (nj + 255) // 256
                if g_vecs is not None:
                    with petsc_vec_buffer(g_vecs[j], "r") as d_gj:
                        self._extract_bc_kernel.launch(
                            self._stream,
                            grid_j,
                            256,
                            np.int32(nj),
                            mesh_j.d_bc_mask,
                            d_gj,
                            d_g_bc,
                        )
                elif mesh_j.d_bc_values is not None:
                    self._extract_bc_kernel.launch(
                        self._stream,
                        grid_j,
                        256,
                        np.int32(nj),
                        mesh_j.d_bc_mask,
                        mesh_j.d_bc_values,
                        d_g_bc,
                    )
                else:
                    d_g_bc.fill(0, stream=self._stream)
                d_g_bc_list[j] = d_g_bc

            # 2. For each block row i, subtract sum_j A_{ij, raw} g_{bc, j} and set b_i[bc_i] = g_i
            for i, mesh_i in enumerate(self.meshes):
                ni = mesh_i.total_dofs
                grid_i = (ni + 255) // 256
                d_tmp = mesh_i.device.allocate(ni * mesh_i.dtype.itemsize, stream=self._stream)
                owned_tmp.append(d_tmp)
                with petsc_vec_buffer(b_vecs[i], "rw") as d_bi:
                    for j, shell in enumerate(self.sub_shells[i]):
                        d_g_bc_j = d_g_bc_list[j]
                        if shell is None or d_g_bc_j is None:
                            continue
                        mesh_j = self.meshes[j]
                        saved_mi = mesh_i.d_bc_mask
                        saved_mj = mesh_j.d_bc_mask
                        mesh_i.d_bc_mask = None
                        mesh_j.d_bc_mask = None
                        try:
                            shell.action_op.apply_device(
                                mesh_i,
                                d_g_bc_j,
                                d_tmp,
                                stream=self._stream,
                                coeff_buffers=shell._action_coeff_buffers,
                                constants_buffer=shell._constants_buffer,
                                zero_output=True,
                                trial_mesh=None if (mesh_j is mesh_i) else mesh_j,
                                trial_bc_mask=np.uint64(0),
                                apply_bc_identity=False,
                            )
                        finally:
                            mesh_i.d_bc_mask = saved_mi
                            mesh_j.d_bc_mask = saved_mj
                        self._sub_kernel.launch(
                            self._stream, grid_i, 256, np.int32(ni), d_tmp, d_bi
                        )
                    if mesh_i.d_bc_mask is not None and d_g_bc_list[i] is not None:
                        mesh_i.apply_bc_values(d_bi, d_values=d_g_bc_list[i], stream=self._stream)
        finally:
            for buf in owned_tmp:
                buf.close()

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
