# PETSc `MatShell` Integration for GPU-Resident Matrix-Free Solves

This document details how **`cufc`** connects compiled CUDA kernels to **PETSc `MatShell`**, keeps the entire Krylov/Newton solve strictly GPU-resident (`VECCUDA`), handles Dirichlet boundary conditions and multi-GPU ghost exchanges, and supports matrix-free preconditioning.

---

## 1. Zero-Copy GPU Interop: `petsc4py` + `VECCUDA`

The #1 performance trap in GPU PETSc applications is accidentally triggering hidden host–device copies during Krylov iterations. `cufc` must enforce a strict **GPU-resident contract**:

1. **Always configure `MatShell` vector type to CUDA**:
   - In C: `MatShellSetVecType(A, VECCUDA)` (or `VECSEQCUDA` / `VECMPICUDA`).
   - In `petsc4py` / runtime options: `-vec_type cuda` and `A.setVecType(PETSc.Vec.Type.CUDA)` (or `Mat.setType(PETSc.Mat.Type.SHELL)` with CUDA vectors from `MatCreateVecs`).
   - This guarantees internal work vectors created by KSP/SNES/Chebyshev live on the GPU.
2. **Never call `x.getArray()` inside a `MatMult` callback**:
   - `getArray()` synchronizes and copies `VECCUDA` data back to host RAM!
   - **In Python (`petsc4py`)**: Use zero-copy **DLPack** (`x.toDlpack()` → `cupy.from_dlpack(...)` or `cuda.core` / pointer extraction via `__cuda_array_interface__` / DLPack PyCapsule) to obtain the raw device pointer without copying.
   - **In C/C++ shim (recommended for production)**: Use `VecCUDAGetArrayRead(x, &d_x)` and `VecCUDAGetArrayWrite(y, &d_y)` (paired with `VecCUDARestoreArrayRead` / `VecCUDARestoreArrayWrite`), which also properly update PETSc's internal `PetscOffloadMask` (`PETSC_OFFLOAD_GPU`) so PETSc knows `y` is up-to-date on the device!
3. **Eliminating Python Callback Overhead**:
   - For small-to-medium GPU problems where a `MatMult` takes only 20–100 μs, calling back into Python on every KSP iteration adds ~10–20 μs of overhead (10–50% slowdown!).
   - **Best practice for `cufc`**: Compile kernels via NVRTC in Python, then pass the `CUfunction` handle + device buffers to a **tiny precompiled C/C++ PETSc `MatShell` bridge** (exposed via Cython/nanobind/ctypes) that implements `MATOP_MULT`, `MATOP_MULT_ADD`, `MATOP_MULT_TRANSPOSE`, and `MATOP_GET_DIAGONAL` directly in C using `VecCUDAGetArrayRead/Write` and `cuLaunchKernel`!
   - Keep a pure-Python `petsc4py` DLPack fallback so `cufc` works out of the box even without building the optional C shim.
4. **CUDA Stream Consistency**:
   - Launch `cufc` kernels on PETSc's active CUDA stream (retrieved from `PetscDeviceContextGetCurrentContext` in C, or the default stream matching PETSc) so there are no cross-stream races between `MatMult` and PETSc's `VecAXPY`/`VecDot` kernels.

---

## 2. `MatShell` Operations `cufc` Should Compile Automatically

From a single UFL bilinear form `a(u, v)` (or nonlinear residual `F(u; v)`), `cufc` can synthesize a complete suite of GPU kernels bound to one `MatShell` object:

| PETSc `MatOperation` | UFL Derivation | Purpose |
| --- | --- | --- |
| `MATOP_MULT` ($y = Ax$) | `ufl.action(a, x)` | Core Krylov matvec (CG, GMRES, MINRES, BiCGSTAB). Zeroes `y` on GPU (`cudaMemsetAsync`) then runs fused kernel. |
| `MATOP_MULT_ADD` ($z = Ax + y$) | `ufl.action(a, x)` | Copies `y` → `z` on GPU (or accumulates directly into `y` if `z == y`) without zeroing; avoids extra `VecAXPY` in Richardson/Chebyshev/multigrid. |
| `MATOP_MULT_TRANSPOSE` ($y = A^T x$) | `ufl.action(ufl.adjoint(a), x)` | Lazy-compiled on first use for BiCGSTAB, LSQR, or adjoint PDE solves. |
| `MATOP_GET_DIAGONAL` ($d_i = A_{ii}$) | Bilinear form with `part="diagonal"` | **Essential** for `PCJACOBI`, Chebyshev smoothers, and $p$-multigrid without assembling `A`! |
| `MATOP_DUPLICATE` / `MATOP_COPY` | Context clone | Allows PETSc solvers/PCs that duplicate operators to work cleanly. |
| **Nonlinear Residual** $r = F(u)$ | Rank-1 `F(u; v)` directly | Used as `SNESSetFunction` callback on `VECCUDA`. |
| **Nonlinear Jacobian** $y = J(u)x$ | `ufl.action(ufl.derivative(F, u), x)` | Used as `SNESSetJacobian` `MatShell` with updated device pointer to current Newton state `u` (no kernel recompilation needed when `u` changes!). |

---

## 3. Matrix-Free Dirichlet Boundary Conditions on the GPU

In assembled FEM, Dirichlet BCs are enforced by zeroing rows/columns of the sparse matrix and setting diagonal entries to $1$. In a **matrix-free `MatShell`**, there is no matrix to modify—so BCs must be enforced symmetrically inside the operator action on the GPU:

Given a device array `bc_dofs` (or a compact boolean/bitmask array `is_bc_dof[dof]`):
1. **Symmetric Zeroing in `MATOP_MULT` ($y = \tilde{A} x$)**:
   - **Pre-mask (or inside gather)**: When gathering `x[dof]` on a cell, treat `x_eff[dof] = is_bc_dof[dof] ? 0.0 : x[dof]`.
   - **Post-mask (or inside scatter)**: Skip scattering into `y[dof]` when `is_bc_dof[dof]` is true; then run a tiny 1D kernel (or fuse into `y` initialization) setting `y[bc_dof] = x[bc_dof]` (identity on BC rows, preserving SPD symmetry for CG!).
2. **In `MATOP_GET_DIAGONAL`**:
   - Set `d[bc_dof] = 1.0` so Jacobi/Chebyshev smoothers see the exact unit diagonal on constrained DOFs.
3. **In RHS / Residual Lifting**:
   - For inhomogeneous Dirichlet BCs $u|_{\Gamma_D} = g$:
     - **Linear problem**: Compute $b \leftarrow b - A g_{\text{bc}}$ once on the GPU using the exact same `MatMult` kernel with `g_bc` zeroed on interior DOFs, then set `b[bc_dof] = g[bc_dof]`.
     - **Nonlinear problem (`SNES`)**: Set `r[bc_dof] = u[bc_dof] - g[bc_dof]` on the GPU.

**Why masking inside the fused kernel is ideal**: Zeroing a temporary copy of `x` requires an extra full-vector read/write pass in global memory. Reading a 1-bit or 1-byte `bc_mask` during gather/scatter avoids copying `x` altogether!

---

## 4. Multi-GPU & GPU-Aware MPI Ghost Exchanges

For distributed meshes partitioned across multiple GPUs (e.g., DOLFINx `IndexMap` + MPI):

1. **Vector Layout**:
   - PETSc `VECMPICUDA` stores only **owned local DOFs** (`0 .. n_owned - 1`).
   - Matrix-free element evaluation needs **owned + ghost DOFs** (`0 .. n_owned + n_ghost - 1`) on each rank.
2. **Forward & Reverse Scatter on GPU**:
   - Use **PETSc `VecScatter` / `PetscSF`** (with GPU-aware MPI / NCCL / UCX) to maintain a persistent local GPU buffer `x_local` (size `n_owned + n_ghost`):
     - **Before `MatMult`**: Scatter owned `x` → `x_local` (updates ghosts directly GPU-to-GPU via NVLink/RDMA).
     - **During `MatMult`**: Run `cufc` kernel on `x_local` → `y_local` (accumulating owned + ghost contributions).
     - **After `MatMult`**: Reverse-scatter-add (`ADD_VALUES`) ghost entries of `y_local` back into owned PETSc vector `y`.
3. **Communication–Computation Overlap (Critical for Strong Scaling)**:
   - Partition local cells into two disjoint lists on setup:
     - **`interior_cells`**: Cells whose DOFs are 100% locally owned (no ghost DOFs).
     - **`boundary_cells`**: Cells touching at least one ghost DOF.
   - Execution pipeline on two CUDA streams (`stream_interior`, `stream_comm`):
     1. Start non-blocking GPU-aware MPI ghost exchange (`PetscSFBcastBegin`) for `x_local`.
     2. **Simultaneously** launch the `cufc` kernel on `interior_cells` (does not read ghost DOFs!).
     3. Finish ghost exchange (`PetscSFBcastEnd`), then launch the `cufc` kernel on `boundary_cells`.
     4. Start reverse-scatter-add of ghost contributions into `y`.

---

## 5. GPU-Resident Matrix-Free Preconditioning

A fast `MatMult` is only half the battle—solving PDEs efficiently requires a preconditioner that also avoids assembling the high-order global matrix:

1. **Level 1 (Built-in MVP): Jacobi & Chebyshev Smoothers**
   - Enabled immediately once `cufc` provides `MATOP_GET_DIAGONAL`:
     ```bash
     -vec_type cuda -ksp_type cg -pc_type jacobi
     # or polynomial smoother / preconditioner:
     -pc_type ksp -ksp_ksp_type chebyshev -ksp_pc_type jacobi
     ```
   - Runs 100% on GPU with zero assembled matrices.
2. **Level 2 (Target for High-Order Elliptic PDEs): Matrix-Free $p$-Multigrid (`PCMG`)**
   - Hierarchy of polynomial degrees $p \to \lfloor p/2 \rfloor \to \dots \to p=1$ on the same mesh:
     - **Fine levels ($p > 1$)**: Matrix-free `cufc` `MatShell` operators + **Chebyshev-Jacobi smoothers** (using `cufc`'s `MATOP_GET_DIAGONAL`).
     - **Prolongation / Restriction ($P, P^T$)**: Matrix-free element-wise GPU interpolation kernels compiled by `cufc` using Basix interpolation matrices between $V_{p_{\text{coarse}}}$ and $V_{p_{\text{fine}}}$!
     - **Coarsest level ($p = 1$)**: Small enough to assemble as a `MATAIJCUSPARSE` matrix and solve on GPU with **PETSc GAMG** or **hypre BoomerAMG / AmgX**.
3. **Level 3: Matrix-Free Block Preconditioners (`PCFIELDSPLIT`) for Mixed Problems**
   - Using `ufl.extract_blocks`, wrap diagonal blocks (e.g., velocity $A_{00}$ and mass/Schur approximation $S$) as `cufc` `MatShell`s inside PETSc `MatNest` + `PCFIELDSPLIT`—all GPU-resident.

---

## 6. PETSc Profiling & Diagnostics Integration

Inside the `MatShell` C/Python callbacks, integrate directly with PETSc's profiling infrastructure (see [profiling.md](./profiling.md) for full CLI usage):
- Wrap kernel launches in `PetscLogGpuTimeBegin()` / `PetscLogGpuTimeEnd()`.
- Report exact analytic kernel FLOPs via `PetscLogGpuFlops(num_cells * flops_per_cell)`.
- Because PETSc's `PETSCLOGHANDLERNVTX` automatically pushes NVTX ranges under `nsys profile`, `cufc` kernels automatically appear neatly nested inside `KSPSolve` → `MatMult` on Nsight Systems timelines.
