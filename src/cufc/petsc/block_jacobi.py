"""GPU-resident Point-Block Jacobi preconditioner (PETSc PCPYTHON) for coupled vector PDEs."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import ufl

from cufc.codegen.cuda_emitter import ScalarTypeName, cpp_scalar_type
from cufc.jit.introspection import _import_cuda_core
from cufc.jit.nvrtc_backend import CompileOptions, compile_cuda_kernel
from cufc.petsc.vec_interop import (
    _import_petsc,
    get_petsc_stream,
    petsc_scalar_type,
    validate_cuda_vec,
)
from cufc.runtime.mesh_gpu import MeshGPU
from cufc.runtime.operator import BoundOperator, MatrixFreeOperator, compile_form


def _generate_block_jacobi_kernels(block_size: int, scalar_type: ScalarTypeName) -> str:
    """Emit batched GPU Gauss-Jordan inversion and matvec kernels for ``B x B`` nodal blocks."""
    ctype = cpp_scalar_type(scalar_type)
    zero = "0.0f" if scalar_type == "float32" else "0.0"
    one = "1.0f" if scalar_type == "float32" else "1.0"
    eps = "1e-20f" if scalar_type == "float32" else "1e-30"
    fabs_fn = "fabsf" if scalar_type == "float32" else "fabs"
    B = block_size

    return f"""
extern "C" __global__ void __launch_bounds__(128)
cufc_invert_nodal_blocks_b{B}(
    int n_scalar,
    {ctype}* __restrict__ blocks
) {{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_scalar) return;
    {ctype}* blk = blocks + i * {B * B};

    {ctype} A[{B}][{B}];
    {ctype} Inv[{B}][{B}];
    {ctype} diag_orig[{B}];
    {ctype} diag_scale = {zero};
    #pragma unroll
    for (int r = 0; r < {B}; ++r) {{
        diag_orig[r] = blk[r * {B} + r];
        const {ctype} ad = {fabs_fn}(diag_orig[r]);
        if (ad > diag_scale) diag_scale = ad;
        #pragma unroll
        for (int c = 0; c < {B}; ++c) {{
            A[r][c] = blk[r * {B} + c];
            Inv[r][c] = (r == c) ? {one} : {zero};
        }}
    }}
    const {ctype} piv_tol = (diag_scale * static_cast<{ctype}>(1e-2) > {eps})
        ? (diag_scale * static_cast<{ctype}>(1e-2)) : {eps};

    // Gauss-Jordan elimination with partial pivoting (handles non-symmetric / indefinite blocks)
    for (int k = 0; k < {B}; ++k) {{
        int piv = k;
        {ctype} max_val = {fabs_fn}(A[k][k]);
        for (int r = k + 1; r < {B}; ++r) {{
            const {ctype} v = {fabs_fn}(A[r][k]);
            if (v > max_val) {{
                max_val = v;
                piv = r;
            }}
        }}
        // Detect singular or sign-flipped (indefinite hyperbolic boundary) Schur pivot:
        // when original diagonal was non-zero, a pivot that drops below 10% of diag_scale
        // or flips sign indicates a non-diagonally-dominant boundary block; fall back safely
        // to exact scalar diagonal scaling for this node.
        const {ctype} d_k = diag_orig[k];
        const bool bad_pivot = (max_val < piv_tol)
            || (piv == k && {fabs_fn}(d_k) > {eps}
                && (A[k][k] * d_k <= static_cast<{ctype}>(0.1) * d_k * d_k));
        if (bad_pivot) {{
            // Near-singular / ill-conditioned block fallback: safe scalar diagonal inverse
            #pragma unroll
            for (int r = 0; r < {B}; ++r) {{
                const {ctype} d = diag_orig[r];
                const {ctype} inv_d = ({fabs_fn}(d) > {eps}) ? ({one} / d) : {one};
                #pragma unroll
                for (int c = 0; c < {B}; ++c) {{
                    blk[r * {B} + c] = (r == c) ? inv_d : {zero};
                }}
            }}
            return;
        }}
        if (piv != k) {{
            #pragma unroll
            for (int c = 0; c < {B}; ++c) {{
                const {ctype} ta = A[k][c]; A[k][c] = A[piv][c]; A[piv][c] = ta;
                const {ctype} ti = Inv[k][c]; Inv[k][c] = Inv[piv][c]; Inv[piv][c] = ti;
            }}
        }}
        const {ctype} inv_p = {one} / A[k][k];
        #pragma unroll
        for (int c = 0; c < {B}; ++c) {{
            A[k][c] *= inv_p;
            Inv[k][c] *= inv_p;
        }}
        for (int r = 0; r < {B}; ++r) {{
            if (r == k) continue;
            const {ctype} factor = A[r][k];
            #pragma unroll
            for (int c = 0; c < {B}; ++c) {{
                A[r][c] = fma(-factor, A[k][c], A[r][c]);
                Inv[r][c] = fma(-factor, Inv[k][c], Inv[r][c]);
            }}
        }}
    }}

    #pragma unroll
    for (int r = 0; r < {B}; ++r) {{
        #pragma unroll
        for (int c = 0; c < {B}; ++c) {{
            blk[r * {B} + c] = Inv[r][c];
        }}
    }}
}}

extern "C" __global__ void __launch_bounds__(256)
cufc_apply_nodal_blocks_b{B}(
    int n_scalar,
    const {ctype}* __restrict__ inv_blocks,
    const {ctype}* __restrict__ x,
    {ctype}* __restrict__ y
) {{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_scalar) return;
    const {ctype}* blk = inv_blocks + i * {B * B};
    const {ctype}* xi = x + i * {B};
    {ctype}* yi = y + i * {B};

    {ctype} xv[{B}];
    #pragma unroll
    for (int c = 0; c < {B}; ++c) {{
        xv[c] = xi[c];
    }}
    #pragma unroll
    for (int r = 0; r < {B}; ++r) {{
        {ctype} acc = {zero};
        #pragma unroll
        for (int c = 0; c < {B}; ++c) {{
            acc = fma(blk[r * {B} + c], xv[c], acc);
        }}
        yi[r] = acc;
    }}
}}
""".lstrip()


class _BlockJacobiContext:
    def __init__(self, owner: CufcBlockJacobiPC) -> None:
        self._owner = owner

    def setUp(self, pc: Any) -> None:  # noqa: N802
        self._owner._setup(pc)

    def apply(self, pc: Any, x: Any, y: Any) -> None:
        self._owner._apply(x, y)


class CufcBlockJacobiPC:
    """100% GPU-resident Point-Block Jacobi PETSc ``PCPYTHON`` for coupled vector PDEs.

    Assembles the exact ``b x b`` nodal diagonal blocks ``D_i`` of a bilinear/Jacobian
    form via ``mode="block_diagonal"``, inverts every block in-place on GPU using
    partial-pivoting Gauss-Jordan elimination, and applies ``y_i = D_i^{-1} x_i`` with
    zero host-device transfers. Automatically tracks PETSc's ``Mat.stateGet()`` so
    blocks are recomputed only when the operator or nonlinear state changes.
    """

    def __init__(
        self,
        bilinear_form: ufl.Form,
        mesh: MeshGPU,
        *,
        coeff_buffers: dict[int, Any] | None = None,
        coeff_dofmaps: dict[int, Any] | None = None,
        constants_buffer: Any | None = None,
        state_vec_getter: Callable[[], tuple[int, Any]] | None = None,
        max_regs_32bit: int = 64,
        compile_options: CompileOptions | None = None,
        warn_on_spills: bool = False,
    ) -> None:
        scalar_type = petsc_scalar_type()
        if mesh.scalar_type != scalar_type:
            raise ValueError(
                f"MeshGPU scalar_type={mesh.scalar_type!r} does not match "
                f"PETSc ScalarType={scalar_type!r}."
            )
        self.mesh = mesh
        self.block_size = mesh.block_size
        self.scalar_type = scalar_type
        self._stream = get_petsc_stream()
        self._state_vec_getter = state_vec_getter

        self.block_diag_op: MatrixFreeOperator = compile_form(
            bilinear_form,
            mode="block_diagonal",
            scalar_type=scalar_type,
            device_id=mesh.device_id,
            max_regs_32bit=max_regs_32bit,
            compile_options=compile_options,
            warn_on_spills=warn_on_spills,
        )

        # Map original-form or pre-mapped coefficient buffers/dofmaps
        self._coeff_bufs = dict(coeff_buffers) if coeff_buffers else {}
        self._coeff_dms = dict(coeff_dofmaps) if coeff_dofmaps else {}
        self._constants_buf = constants_buffer
        self._bound_bdiag: BoundOperator | None = None

        # Allocate persistent GPU block-diagonal buffer: num_scalar_dofs * b * b scalars
        n_sc = mesh.num_scalar_dofs
        b = self.block_size
        self._n_scalar = n_sc
        self._d_blocks = mesh.device.allocate(
            n_sc * b * b * mesh.dtype.itemsize, stream=self._stream
        )

        # Compile batched invert & apply kernels
        src = _generate_block_jacobi_kernels(b, scalar_type)
        self._invert_ker = compile_cuda_kernel(
            src,
            f"cufc_invert_nodal_blocks_b{b}",
            options=compile_options,
            device_id=mesh.device_id,
            block_size=128,
            warn_on_spills=False,
        )
        self._apply_ker = compile_cuda_kernel(
            src,
            f"cufc_apply_nodal_blocks_b{b}",
            options=compile_options,
            device_id=mesh.device_id,
            block_size=256,
            warn_on_spills=False,
        )
        self._inv_cfg = self._invert_ker.get_launch_config((n_sc + 127) // 128, 128)
        self._app_cfg = self._apply_ker.get_launch_config((n_sc + 255) // 256, 256)
        self._n_sc_arg = np.int32(n_sc)
        self._cc = _import_cuda_core()
        self._last_mat_state: int = -1
        self._ctx = _BlockJacobiContext(self)
        self._destroyed = False

    def attach(self, pc: Any) -> None:
        """Configure a PETSc ``PC`` to use this GPU Point-Block Jacobi preconditioner."""
        PETSc = _import_petsc()
        pc.setType(PETSc.PC.Type.PYTHON)
        pc.setPythonContext(self._ctx)

    def invalidate(self) -> None:
        """Force rebinding and recomputation of nodal inverse blocks on next ``PCSetUp``."""
        self._bound_bdiag = None
        self._last_mat_state = -1

    def _get_bound(self) -> BoundOperator:
        if self._bound_bdiag is None:
            dyn: tuple[int, ...] = ()
            if self._state_vec_getter is not None:
                st_idx, _ = self._state_vec_getter()
                dyn = (st_idx,)
            self._bound_bdiag = self.block_diag_op.bind(
                self.mesh,
                coeff_buffers=self._coeff_bufs,
                coeff_dofmaps=self._coeff_dms or None,
                constants_buffer=self._constants_buf,
                apply_bc_identity=True,
                dynamic_coeff_indices=dyn,
            )
        return self._bound_bdiag

    def _setup(self, pc: Any) -> None:
        _, pmat = pc.getOperators()
        state = int(pmat.stateGet())
        if state == self._last_mat_state:
            return

        bound = self._get_bound()
        if self._state_vec_getter is not None:
            st_idx, u_vec = self._state_vec_getter()
            hu = u_vec.getCUDAHandle("r")
            try:
                bound.launch(
                    self._stream,
                    y_ptr=self._d_blocks,
                    coeff_ptrs={st_idx: int(hu)},
                    zero_output=True,
                )
            finally:
                u_vec.restoreCUDAHandle(hu, "r")
        else:
            bound.launch(self._stream, y_ptr=self._d_blocks, zero_output=True)

        self._cc.launch(
            self._stream,
            self._inv_cfg,
            self._invert_ker.kernel,
            self._n_sc_arg,
            self._d_blocks,
        )
        self._last_mat_state = state

    def _apply(self, x: Any, y: Any) -> None:
        validate_cuda_vec(x)
        validate_cuda_vec(y)
        hx = x.getCUDAHandle("r")
        hy = y.getCUDAHandle("w")
        try:
            self._cc.launch(
                self._stream,
                self._app_cfg,
                self._apply_ker.kernel,
                self._n_sc_arg,
                self._d_blocks,
                np.uint64(int(hx)),
                np.uint64(int(hy)),
            )
        finally:
            y.restoreCUDAHandle(hy, "w")
            x.restoreCUDAHandle(hx, "r")

    def destroy(self) -> None:
        if self._destroyed:
            return
        self._d_blocks.close()
        self._destroyed = True

    def __enter__(self) -> CufcBlockJacobiPC:
        return self

    def __exit__(self, *_: object) -> None:
        self.destroy()
