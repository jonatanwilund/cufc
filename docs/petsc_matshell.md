# PETSc `MatShell`, `SNES`, and `TS` Integration

This document details how **`cufc.petsc`** connects compiled CUDA kernels to **PETSc (`VECCUDA`)**, keeps linear (`KSP`), nonlinear (`SNES`), and time-dependent (`TS`) solves strictly GPU-resident, enforces boundary conditions, and provides GPU matrix-free preconditioners.

---

## 1. Zero-Copy GPU Interop (`cufc.petsc.vec_interop`)

The #1 performance trap in GPU PETSc applications is triggering hidden host–device copies during Krylov or Newton iterations. `cufc.petsc` enforces a strict **GPU-resident contract**:

1. **Always use `VECCUDA` vectors**:
   - `create_cuda_vec(n, comm=..., block_size=...)` creates `PETSc.Vec.Type.CUDA` vectors, and every `cufc` `MatPython` shell sets `mat.setVecType(PETSc.Vec.Type.CUDA)`.
   - `petsc_scalar_type()` detects whether PETSc was built in `float64` or `float32` and validates `MeshGPU.scalar_type` matches.
2. **Zero-copy device pointer extraction (`getCUDAHandle`)**:
   - Never calls `vec.getArray()` on the solve hot path.
   - Uses `petsc4py`'s `vec.getCUDAHandle("r")` / `vec.getCUDAHandle("w")` / `vec.getCUDAHandle("rw")` (paired with `restoreCUDAHandle`), which returns raw device pointers without copying and keeps PETSc's internal `PetscOffloadMask` (`PETSC_OFFLOAD_GPU`) synchronized.
   - **Important for PETSc `TS` (`TSBDF`)**: Use read-only `"r"` handles whenever a callback only inspects a vector — `"rw"` increments PETSc's vector state and can cause `TSBDF` to detect a spurious solution discontinuity and restart its BDF history.
3. **Minimal Python dispatch overhead (`BoundOperator`)**:
   - Every PETSc wrapper binds its `MatrixFreeOperator` via `op.bind(mesh, ...)` (`BoundOperator` in [operator.py](../src/cufc/runtime/operator.py)), pre-packing constant launch configs, dofmap pointers, and static coefficient pointers once so each `MatMult` / `IFunction` call only updates `x`/`y`/dynamic state pointers and invokes `cuda.core.launch()`.
4. **CUDA stream consistency**:
   - `get_petsc_stream()` aligns `cufc` kernel launches with PETSc's active CUDA stream so `MatMult` and PETSc's `VecAXPY`/`VecDot` kernels execute in order without cross-stream races.

---

## 2. Implemented PETSc Wrappers (`cufc.petsc`)

| Class | Module | PETSc Object | Purpose |
| --- | --- | --- | --- |
| **`CufcMatShell`** | `cufc.petsc.matshell` | `Mat` (`MATPYTHON`, `VECCUDA`) | Linear matrix-free operator: `mult`, `multAdd`, lazy `multTranspose` (`ufl.adjoint`), exact `getDiagonal`, plus `lift_rhs()` for inhomogeneous Dirichlet BCs. |
| **`CufcSNESProblem`** | `cufc.petsc.snes` | `SNES` + Jacobian `Mat` | Nonlinear Newton–Krylov solver compiling residual `F(u; v)`, exact Jacobian action `ufl.action(ufl.derivative(F, u), dx)`, and exact Jacobian diagonal on GPU. |
| **`CufcTSProblem`** | `cufc.petsc.ts` | `TS` + shifted `IJacobian` `Mat` | Implicit & IMEX time integrator compiling `IFunction` $F(t, u, \dot{u}; v)$, exact shifted `IJacobian` $(\partial F/\partial u + \sigma\,\partial F/\partial \dot{u})\,\delta u$, shifted diagonal, and optional `RHSFunction` $G(t, u; v)$. Supports `bdf`, `beuler`, `cn`, `theta`, `arkimex`, `dirk`, `rosw`, and `autotune=True`. |
| **`CufcBlockJacobiPC`** | `cufc.petsc.block_jacobi` | `PC` (`PCPYTHON`) | Matrix-free coupled nodal $b \times b$ block-diagonal preconditioner (assembles & inverts $b \times b$ nodal blocks on GPU via batched Gauss–Jordan, including `dx`, `ds`, and `dS` terms). |
| **`CufcBlockMatShell`** | `cufc.petsc.block_matshell` | `MatNest` | Mixed-space block operator (e.g., Taylor–Hood Stokes) compiled from `ufl.extract_blocks(a)` for `PCFIELDSPLIT`. |
| **`CufcPMultigrid` / `CufcPTransferMat`** | `cufc.petsc.pmultigrid` | `PCMG` + transfer `Mat`s | Matrix-free $p$-multigrid hierarchy with GPU Basix prolongation/restriction kernels, Chebyshev–Jacobi smoothers, and coarse solve. |
| **`DistributedCufcMatShell`** | `cufc.petsc.ghost_scatter` | Distributed `Mat` (`VECMPICUDA`) | Multi-GPU MPI operator using `partition_cells_for_overlap()` to overlap ghost `VecScatter` with `interior_cells` execution on separate CUDA streams. |

---

## 3. Matrix-Free Boundary Conditions on the GPU

### Strong Dirichlet BCs (`MeshGPU(..., bc_dofs=...)`)
Enforced symmetrically inside the fused CUDA kernels via a 1-byte device mask (`d_bc_mask`):
1. **In `MATOP_MULT` ($y = \tilde{A} x$)**: Action coefficient gather masks `x_eff[dof] = is_bc ? 0.0 : x[dof]`, scatter skips constrained rows, and a lightweight 1D helper sets `y[bc_dof] = x[bc_dof]` (preserving symmetry for CG).
2. **In `MATOP_GET_DIAGONAL` / `block_diagonal`**: Sets constrained diagonal entries to `1.0` (or the $b \times b$ identity block).
3. **In `SNES` / `TS` residuals**: Enforces `r[bc_dof] = u[bc_dof] - g[bc_dof]` on GPU.

### Weak Boundary Conditions (`ufl.ds`)
Alternatively, BCs (e.g., Lax–Friedrichs far-field and slip-wall Euler fluxes in [examples/sod_shock_tube_bdf_rv.py](../examples/sod_shock_tube_bdf_rv.py)) can be formulated directly via `ufl.ds` surface integrals. `cufc` compiles `ds` (and interior `dS`) integrals automatically for residuals, Jacobian actions, scalar diagonals, and $b \times b$ block diagonals — avoiding any strong-BC masking artifacts on coupled hyperbolic systems.

---

## 4. `CufcTSProblem` (Implicit & IMEX Time Integration)

`CufcTSProblem` implements PETSc's standard DAE interface $F(t, u, \dot{u}; v) = G(t, u; v)$:

```python
with CufcTSProblem(
    ifunction_form,
    state=u,
    state_dot=u_dot,
    mesh=mesh,
    time_constant=t_const,          # Optional UFL Constant auto-updated at each TS stage
    coeff_arrays={eps: eps0},       # Static/updated GPU auxiliary coefficients
    coeff_dofmaps={eps: dg0_dm},    # Optional non-matching spaces (e.g., DG0 viscosity)
    constants={lam: lam0},          # UFL Constant table synced to GPU
    ts_type="bdf",
    bdf_order=2,
    adapt_type="none",
    autotune=True,                  # Empirically tunes & caches IFunction + IJacobian
) as prob:
    prob.attach_block_jacobi(prob.ksp.getPC())  # Optional nodal b×b block Jacobi
    u_vec = prob.create_vec()
    prob.ts.solve(u_vec)
```

Key design points:
- **Live shift & scale**: PETSc passes the stage shift $\sigma$ into `IJacobian`; `CufcTSProblem` updates its internal shift `ufl.Constant` on GPU without recompiling. `_TSJacContext.scale()` also supports PETSc `MatScale` (used by fully-implicit `ARKIMEX`).
- **Dynamic auxiliary coefficients**: Update GPU auxiliary buffers between steps via `prob.set_coefficient_device(coeff_obj, d_buf)` or `prob.set_constant(const_obj, val)` with zero host–device round trips.
- **Isolated options prefix**: Every `CufcTSProblem` gets a unique PETSc options prefix so multiple problems in one process never collide in PETSc's global options database.

---

## 5. GPU-Resident Preconditioning Options

1. **Point-Jacobi & Chebyshev (`PCJACOBI` / `PCKSP` + `KSPCHEBYSHEV`)**: Available out of the box via `MATOP_GET_DIAGONAL`.
2. **Consistent Mass-Diagonal Jacobi (`shift * diag(M)`)**: For transient PDEs with a dominant mass term $\sigma M$, precomputing `diag(M)` once and scaling by PETSc's TS shift gives a strictly positive, zero-assembly preconditioner (demonstrated via `--pc mass-jacobi` in [examples/sod_shock_tube_bdf_rv.py](../examples/sod_shock_tube_bdf_rv.py)).
3. **Nodal Block-Jacobi (`CufcBlockJacobiPC`)**: Exact $b \times b$ nodal diagonal block inversion on GPU for coupled vector systems (`attach_block_jacobi(pc)` on `CufcSNESProblem` / `CufcTSProblem`).
4. **Matrix-Free $p$-Multigrid (`CufcPMultigrid`)**: Polynomial hierarchy $p \to \dots \to 1$ with GPU transfer operators and Chebyshev–Jacobi smoothers.
5. **Field-Split (`CufcBlockMatShell` + `PCFIELDSPLIT`)**: Block operators via `ufl.extract_blocks` + PETSc `MatNest`.

---

## 6. PETSc Profiling Integration

`CufcMatShell`, `CufcSNESProblem`, and `CufcTSProblem` report exact analytical kernel FLOPs across primary and facet stages to PETSc (`PetscLogGpuFlops`) and work seamlessly with `-log_view`, `-log_view_gpu_time`, and NVIDIA Nsight Systems (`nsys`). See [profiling.md](./profiling.md) for CLI workflows.
