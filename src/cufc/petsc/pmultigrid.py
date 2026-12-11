"""Matrix-free GPU p-multigrid (PETSc PCMG) with exact Basix prolongation/restriction."""

from __future__ import annotations

from typing import Any

import basix
import numpy as np
import numpy.typing as npt
import ufl

from cufc.codegen.cuda_emitter import ScalarTypeName, cpp_scalar_type, emit_constant_array
from cufc.frontend.basix_tables import extract_basix_element
from cufc.jit.nvrtc_backend import CompileOptions, compile_cuda_kernel, to_device
from cufc.optimize.strategy import DofmapLayout
from cufc.petsc.matshell import CufcMatShell
from cufc.petsc.vec_interop import (
    _import_petsc,
    get_petsc_stream,
    petsc_scalar_type,
    petsc_vec_buffer,
)
from cufc.runtime.mesh_gpu import MeshGPU


def _generate_p_transfer_source(
    interp_matrix: npt.NDArray[np.float64],
    block_size: int,
    scalar_type: ScalarTypeName,
    tag: str,
) -> str:
    """Emit spill-free GPU prolongation (P) and exact-adjoint restriction (P^T) kernels.

    Uses inverse fine-DOF multiplicity ``inv_mult[i] = 1 / count(cells containing i)`` so:
      - ``P u_c`` reproduces ``P_loc u_c`` identically on continuous C0 functions, and
      - ``<P u_c, v_f> == <u_c, P^T v_f>`` holds to machine precision!
    """
    n_f, n_c = interp_matrix.shape
    ctype = cpp_scalar_type(scalar_type)
    zero = "0.0f" if scalar_type == "float32" else "0.0"
    p_decl = emit_constant_array("c_P", interp_matrix, scalar_type)
    if interp_matrix.nbytes > 32768:
        p_decl = p_decl.replace("__constant__ ", "__device__ const ", 1)

    return f"""{p_decl}

extern "C" __global__ void __launch_bounds__(128, 2)
cufc_p_prolong_{tag}(
    int num_cells,
    const int* __restrict__ coarse_dofmap,
    const int* __restrict__ fine_dofmap,
    const {ctype}* __restrict__ inv_mult,
    const unsigned char* __restrict__ coarse_bc_mask,
    const unsigned char* __restrict__ fine_bc_mask,
    const {ctype}* __restrict__ u_coarse,
    {ctype}* __restrict__ u_fine
) {{
    const int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= num_cells) return;
    const bool has_c_bc = (coarse_bc_mask != nullptr);
    const bool has_f_bc = (fine_bc_mask != nullptr);

    for (int i = 0; i < {n_f}; ++i) {{
        const int fdof_base = fine_dofmap[cell * {n_f} + i];
        const {ctype} scale = inv_mult[fdof_base];
        for (int comp = 0; comp < {block_size}; ++comp) {{
            const int fdof = ({block_size} > 1) ? (fdof_base * {block_size} + comp) : fdof_base;
            if (has_f_bc && fine_bc_mask[fdof]) continue;
            {ctype} acc = {zero};
            for (int j = 0; j < {n_c}; ++j) {{
                const int cdof_base = coarse_dofmap[cell * {n_c} + j];
                const int cdof = ({block_size} > 1) ? (cdof_base * {block_size} + comp) : cdof_base;
                const {ctype} uc = (has_c_bc && coarse_bc_mask[cdof]) ? {zero} : u_coarse[cdof];
                acc = fma(c_P[i * {n_c} + j], uc, acc);
            }}
            atomicAdd(&u_fine[fdof], scale * acc);
        }}
    }}
}}

extern "C" __global__ void __launch_bounds__(128, 2)
cufc_p_restrict_{tag}(
    int num_cells,
    const int* __restrict__ coarse_dofmap,
    const int* __restrict__ fine_dofmap,
    const {ctype}* __restrict__ inv_mult,
    const unsigned char* __restrict__ coarse_bc_mask,
    const unsigned char* __restrict__ fine_bc_mask,
    const {ctype}* __restrict__ v_fine,
    {ctype}* __restrict__ v_coarse
) {{
    const int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= num_cells) return;
    const bool has_c_bc = (coarse_bc_mask != nullptr);
    const bool has_f_bc = (fine_bc_mask != nullptr);

    for (int j = 0; j < {n_c}; ++j) {{
        const int cdof_base = coarse_dofmap[cell * {n_c} + j];
        for (int comp = 0; comp < {block_size}; ++comp) {{
            const int cdof = ({block_size} > 1) ? (cdof_base * {block_size} + comp) : cdof_base;
            if (has_c_bc && coarse_bc_mask[cdof]) continue;
            {ctype} acc = {zero};
            for (int i = 0; i < {n_f}; ++i) {{
                const int fdof_base = fine_dofmap[cell * {n_f} + i];
                const int fdof = ({block_size} > 1) ? (fdof_base * {block_size} + comp) : fdof_base;
                const {ctype} vf = (has_f_bc && fine_bc_mask[fdof])
                    ? {zero} : (inv_mult[fdof_base] * v_fine[fdof]);
                acc = fma(c_P[i * {n_c} + j], vf, acc);
            }}
            atomicAdd(&v_coarse[cdof], acc);
        }}
    }}
}}
"""


class _PTransferContext:
    def __init__(self, owner: CufcPTransferMat) -> None:
        self._owner = owner

    def mult(self, mat: Any, x_coarse: Any, y_fine: Any) -> None:
        self._owner._prolong(x_coarse, y_fine)

    def multTranspose(self, mat: Any, x_fine: Any, y_coarse: Any) -> None:  # noqa: N802
        self._owner._restrict(x_fine, y_coarse)


class CufcPTransferMat:
    """GPU-resident matrix-free prolongation ``P`` and exact-adjoint restriction ``P^T``."""

    def __init__(
        self,
        coarse_element: Any,
        fine_element: Any,
        coarse_mesh: MeshGPU,
        fine_mesh: MeshGPU,
        *,
        comm: Any | None = None,
        compile_options: CompileOptions | None = None,
    ) -> None:
        PETSc = _import_petsc()
        scalar_type = petsc_scalar_type()
        self.coarse_mesh = coarse_mesh
        self.fine_mesh = fine_mesh
        self.comm = comm if comm is not None else PETSc.COMM_SELF
        self._stream = get_petsc_stream()

        be_c, bs_c, _ = extract_basix_element(coarse_element)
        be_f, bs_f, _ = extract_basix_element(fine_element)
        if bs_c != bs_f:
            raise ValueError(f"Block size mismatch between coarse ({bs_c}) and fine ({bs_f}).")
        if coarse_mesh.num_cells != fine_mesh.num_cells:
            raise ValueError("p-multigrid transfer requires identical cell count across levels.")

        interp = np.asarray(basix.compute_interpolation_operator(be_c, be_f), dtype=np.float64)
        # Note: Basix returns shape (ndof_fine, ndof_coarse) when mapping coarse -> fine
        if interp.shape != (be_f.dim, be_c.dim):
            raise RuntimeError(
                f"Unexpected Basix interpolation matrix shape {interp.shape}, "
                f"expected {(be_f.dim, be_c.dim)}."
            )

        tag = f"p{be_c.degree}_to_p{be_f.degree}_{be_c.cell_type.name}"
        src = _generate_p_transfer_source(interp, bs_c, scalar_type, tag)
        self.prolong_kernel = compile_cuda_kernel(
            src,
            f"cufc_p_prolong_{tag}",
            options=compile_options,
            device_id=fine_mesh.device_id,
            block_size=128,
            warn_on_spills=False,
        )
        self.restrict_kernel = compile_cuda_kernel(
            src,
            f"cufc_p_restrict_{tag}",
            options=compile_options,
            device_id=fine_mesh.device_id,
            block_size=128,
            warn_on_spills=False,
        )

        # Precompute inverse multiplicity 1 / count(cells sharing fine scalar DOF i)
        counts = np.bincount(
            fine_mesh._host_test_dofmap.ravel(), minlength=fine_mesh.num_scalar_dofs
        ).astype(np.float64)
        inv_mult = np.where(counts > 0, 1.0 / counts, 0.0).astype(fine_mesh.dtype)
        self._d_inv_mult = to_device(inv_mult, device=fine_mesh.device, stream=self._stream)

        self._ctx = _PTransferContext(self)
        self._mat = PETSc.Mat().createPython(
            ((fine_mesh.total_dofs, None), (coarse_mesh.total_dofs, None)),
            comm=self.comm,
        )
        self._mat.setPythonContext(self._ctx)
        self._mat.setVecType(PETSc.Vec.Type.CUDA)
        self._mat.setUp()
        self._destroyed = False

    @property
    def mat(self) -> Any:
        return self._mat

    def _prolong(self, x_coarse: Any, y_fine: Any) -> None:
        n_cells = self.fine_mesh.num_cells
        grid = (n_cells + 127) // 128
        c_bc: Any = (
            self.coarse_mesh.d_bc_mask if self.coarse_mesh.d_bc_mask is not None else np.uint64(0)
        )
        f_bc: Any = (
            self.fine_mesh.d_bc_mask if self.fine_mesh.d_bc_mask is not None else np.uint64(0)
        )
        with petsc_vec_buffer(x_coarse, "r") as d_xc, petsc_vec_buffer(y_fine, "w") as d_yf:
            d_yf.fill(0, stream=self._stream)
            self.prolong_kernel.launch(
                self._stream,
                grid,
                128,
                np.int32(n_cells),
                self.coarse_mesh.get_test_dofmap(DofmapLayout.AOS),
                self.fine_mesh.get_test_dofmap(DofmapLayout.AOS),
                self._d_inv_mult,
                c_bc,
                f_bc,
                d_xc,
                d_yf,
            )

    def _restrict(self, x_fine: Any, y_coarse: Any) -> None:
        n_cells = self.fine_mesh.num_cells
        grid = (n_cells + 127) // 128
        c_bc: Any = (
            self.coarse_mesh.d_bc_mask if self.coarse_mesh.d_bc_mask is not None else np.uint64(0)
        )
        f_bc: Any = (
            self.fine_mesh.d_bc_mask if self.fine_mesh.d_bc_mask is not None else np.uint64(0)
        )
        with petsc_vec_buffer(x_fine, "r") as d_xf, petsc_vec_buffer(y_coarse, "w") as d_yc:
            d_yc.fill(0, stream=self._stream)
            self.restrict_kernel.launch(
                self._stream,
                grid,
                128,
                np.int32(n_cells),
                self.coarse_mesh.get_test_dofmap(DofmapLayout.AOS),
                self.fine_mesh.get_test_dofmap(DofmapLayout.AOS),
                self._d_inv_mult,
                c_bc,
                f_bc,
                d_xf,
                d_yc,
            )

    def destroy(self) -> None:
        if self._destroyed:
            return
        self._mat.destroy()
        self._d_inv_mult.close()
        self._destroyed = True

    def __enter__(self) -> CufcPTransferMat:
        return self

    def __exit__(self, *_: object) -> None:
        self.destroy()


class CufcPMultigrid:
    """100% GPU-resident matrix-free p-multigrid hierarchy wired to PETSc ``PCMG``.

    Parameters
    ----------
    levels:
        Sequence of ``(form, mesh, ufl_element)`` tuples ordered **coarsest to finest**
        (e.g., ``p=1``, ``p=2``, ``p=4``).
    """

    def __init__(
        self,
        levels: list[tuple[ufl.Form, MeshGPU, Any]],
        *,
        comm: Any | None = None,
        smoother_its: int = 2,
        coarse_max_it: int = 100,
        compile_options: CompileOptions | None = None,
    ) -> None:
        PETSc = _import_petsc()
        if len(levels) < 2:
            raise ValueError("CufcPMultigrid requires at least 2 polynomial levels.")
        self.comm = comm if comm is not None else PETSc.COMM_SELF
        self.smoother_its = smoother_its
        self.coarse_max_it = coarse_max_it

        self.level_shells: list[CufcMatShell] = [
            CufcMatShell(
                form,
                mesh,
                comm=self.comm,
                compile_diagonal=True,
                compile_options=compile_options,
            )
            for form, mesh, _ in levels
        ]
        self.transfers: list[CufcPTransferMat] = [
            CufcPTransferMat(
                levels[i][2],
                levels[i + 1][2],
                levels[i][1],
                levels[i + 1][1],
                comm=self.comm,
                compile_options=compile_options,
            )
            for i in range(len(levels) - 1)
        ]
        self._destroyed = False

    @property
    def fine_shell(self) -> CufcMatShell:
        return self.level_shells[-1]

    def configure_pc(self, pc: Any) -> None:
        """Configure a PETSc ``PC`` as a matrix-free GPU ``PCMG`` V-cycle preconditioner."""
        PETSc = _import_petsc()
        n_levels = len(self.level_shells)
        pc.setType(PETSc.PC.Type.MG)
        pc.setMGLevels(n_levels)
        pc.setMGType(PETSc.PC.MGType.MULTIPLICATIVE)

        for lvl in range(1, n_levels):
            pc.setMGInterpolation(lvl, self.transfers[lvl - 1].mat)
            pc.setMGRestriction(lvl, self.transfers[lvl - 1].mat)
            smoother = pc.getMGSmoother(lvl)
            smoother.setOperators(self.level_shells[lvl].mat)
            smoother.setType(PETSc.KSP.Type.CHEBYSHEV)
            smoother.setTolerances(max_it=self.smoother_its)
            smoother.getPC().setType(PETSc.PC.Type.JACOBI)

        coarse_ksp = pc.getMGCoarseSolve()
        coarse_ksp.setOperators(self.level_shells[0].mat)
        coarse_ksp.setType(PETSc.KSP.Type.CG)
        coarse_ksp.getPC().setType(PETSc.PC.Type.JACOBI)
        coarse_ksp.setTolerances(rtol=1e-6, max_it=self.coarse_max_it)

    def create_ksp(self, *, rtol: float = 1e-10, max_it: int = 200) -> Any:
        """Build a GPU-resident PETSc CG KSP preconditioned by this p-multigrid hierarchy."""
        PETSc = _import_petsc()
        ksp = PETSc.KSP().create(comm=self.comm)
        ksp.setOperators(self.fine_shell.mat)
        ksp.setType(PETSc.KSP.Type.CG)
        ksp.setTolerances(rtol=rtol, atol=1e-13, max_it=max_it)
        self.configure_pc(ksp.getPC())
        return ksp

    def destroy(self) -> None:
        if self._destroyed:
            return
        for tr in self.transfers:
            tr.destroy()
        for sh in self.level_shells:
            sh.destroy()
        self._destroyed = True

    def __enter__(self) -> CufcPMultigrid:
        return self

    def __exit__(self, *_: object) -> None:
        self.destroy()
