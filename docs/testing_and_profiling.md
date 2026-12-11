# Extensive Testing, Built-In Profiling, and Auto-Tuning for `cufc`

For a GPU form compiler, **correctness across the full UFL/Basix space** and **predictable near-roofline performance across GPU architectures** are equally critical. This document outlines `cufc`'s multi-tier testing architecture, built-in runtime/compile-time profiling telemetry, and kernel auto-tuning engine.

*(For manual CLI debugging and external NVIDIA profiler commands—`ncu`, `nsys`, `compute-sanitizer`, `cuda-gdb`, and PETSc `-log_view`—see [profiling.md](./profiling.md).)*

---

## 1. Multi-Tier Correctness Verification Suite

Every code-generation pass and optimization in `cufc` must be guarded by automated mathematical and memory-safety verification.

### Tier 1: Compiler Unit Tests (CPU-Runnable, Fast CI)
- **UFL Lowering & IR Tests**: Verify `ufl.action`, `ufl.derivative`, `ufl.adjoint`, `part="diagonal"`, `ufl.extract_blocks`, and `piecewise` vs. `varying` dependency tagging on synthetic forms.
- **Register-Pressure / Scheduler Tests**: Verify that the IR scheduler estimates max live variables accurately and triggers rematerialization or shared-memory staging when a form exceeds a configured register budget.
- **Codegen Golden/AST Tests**: Check that emitted CUDA C++ compiles cleanly via NVRTC with zero warnings and adheres to expected memory annotations (`__shared__`, `__constant__`, `__launch_bounds__`, padded shared dimensions).

### Tier 2: Mathematical Equivalence Against Reference FFCx / DOLFINx
Compare `cufc` GPU `MatShell` outputs against CPU-assembled DOLFINx/FFCx ground truth to machine tolerance (`rtol=1e-12, atol=1e-13` in FP64; `rtol=1e-5` in FP32):
1. **Operator Action (`MatMult`)**: Draw random vectors `x`, assert $\|A_{\text{cufc}} x - A_{\text{ffcx}} x\|_\infty / \|A_{\text{ffcx}} x\|_\infty < \text{tol}$.
2. **Exact Matrix Materialization (`MatComputeOperator`)**: On small meshes ($N_{\text{dof}} \le 500$), materialize `MatShell` column-by-column via PETSc's `MatComputeOperator()` and assert $\|A_{\text{materialized}} - A_{\text{ffcx}}\|_\infty < \text{tol}$ entry-by-entry! This catches subtle indexing, sign, or DOF-permutation bugs that random matvecs might mask.
3. **Diagonal Verification (`MatGetDiagonal`)**: Assert $\|d_{\text{cufc}} - \text{diag}(A_{\text{ffcx}})\|_\infty < \text{tol}$.
4. **Transpose & Adjoint Consistency**: Assert $\langle A x, y \rangle = \langle x, A^T y \rangle$ and compare `MatMultTranspose` against $A_{\text{ffcx}}^T$.
5. **Nonlinear Jacobian Taylor Test**: Verify $J_{\text{cufc}}(u) \delta u$ via second-order Taylor remainder convergence:
   $$\|F(u + h \delta u) - F(u) - h J(u)\delta u\| = \mathcal{O}(h^2) \quad \text{as } h \to 0.$$
6. **Dirichlet BC Symmetry & Lifting**: Verify $A_{\text{bc}}$ is strictly symmetric on SPD forms ($\langle A_{\text{bc}} x, y \rangle = \langle x, A_{\text{bc}} y \rangle$) and that the PETSc CG solve matches the CPU reference solution.

### Tier 3: Method of Manufactured Solutions (MMS) Convergence Tests
Run full matrix-free GPU KSP/SNES solves on sequences of refined meshes ($h, h/2, h/4$) and assert theoretical convergence rates $\|u - u_h\|_{L^2} = \mathcal{O}(h^{p+1})$ and $\|u - u_h\|_{H^1} = \mathcal{O}(h^p)$ across:
- Scalar elliptic (Poisson, Helmholtz, variable-coefficient diffusion)
- Vector PDEs (Linear elasticity, Stokes / Taylor–Hood mixed elements)
- Nonlinear PDEs (p-Laplacian, Neo-Hookean hyperelasticity, steady Navier–Stokes)
- Discontinuous Galerkin (Interior Penalty Poisson with `dS` interior facet integrals)
- Curved / high-order isoparametric meshes (e.g., spherical shell / deformed hexes with coordinate degree $p_g = 2, 3$)

### Tier 4: Test Matrix Coverage
Parametrize pytest suites systematically across:

| Axis | Test Values |
| --- | --- |
| **Cell types** | `interval`, `triangle`, `quadrilateral`, `tetrahedron`, `hexahedron` |
| **Polynomial degree $p$** | $1, 2, 3, 4, 5, 6, 7$ (stressing register pressure & shared memory limits!) |
| **Quadrature rules** | Default Gauss–Legendre, over-integrated ($q = p+3$), collocated GLL ($q = p+1$) |
| **Function spaces** | Scalar CG, Vector CG, Tensor CG, DG, Mixed ($P_2\text{–}P_1$, $Q_2\text{–}Q_1$), $H(\text{div})$ RT, $H(\text{curl})$ Nédélec |
| **Scalar precision** | `float64`, `float32` |
| **Parallelism** | Single GPU, Multi-GPU MPI (2 and 4 ranks, testing ghost exchange & overlap) |
| **Scatter mode** | `atomicAdd` vs. colored deterministic scatter (verify bit-exact vs. floating-point associative tolerance) |

### Tier 5: Automated GPU Memory-Safety CI (`compute-sanitizer`)
Run a representative subset of the test matrix (each cell type × low/high $p$ × facet integrals × mixed spaces) under:
- `compute-sanitizer --tool memcheck --error-exitcode=1`
- `compute-sanitizer --tool racecheck --error-exitcode=1`
- `compute-sanitizer --tool initcheck --error-exitcode=1`
- `compute-sanitizer --tool synccheck --error-exitcode=1`

Any out-of-bounds read, shared-memory race, uninitialized read, or barrier divergence fails CI immediately.

---

## 2. Built-In Compiler Telemetry & Profiling

Instead of requiring users to run external profilers just to know if a generated kernel is healthy, **`cufc` should include built-in compile-time and runtime profiling** accessible through a simple Python API (e.g., `op.profile_report()`).

### 2.1 Compile-Time Resource Introspection (Zero Runtime Overhead)
Immediately after NVRTC loads the compiled PTX/cubin into a `CUfunction`, `cufc` queries the CUDA Driver API (`cuda.bindings.driver`):

| Driver API Call / Attribute | Metric Captured | Why `cufc` Tracks It |
| --- | --- | --- |
| `CU_FUNC_ATTRIBUTE_NUM_REGS` | Registers per thread | Detect register bloat; verify `__launch_bounds__` took effect. |
| `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES` | Local memory per thread (bytes) | **Immediate spill alarm!** Any value $> 0$ triggers a warning or auto-recompilation with a lower-register schedule. |
| `CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES` | Static shared memory per block | Verify shared-memory occupancy limit. |
| `CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES` | Constant memory footprint | Ensure Basix tables fit in 64 KB constant cache. |
| `cuOccupancyMaxActiveBlocksPerMultiprocessor` | Active blocks/SM & theoretical occupancy % | Verify GPU latency hiding (target ≥ 25–50% for register-heavy high-$p$, ≥ 50–75% for low-$p$). |

### 2.2 Static Analytical Roofline Model (Computed from IR)
Because `cufc` *generated* the kernel, it knows the exact per-cell:
- **FLOP count** ($F_{\text{cell}}$): Counted directly from the scheduled GPU-IR (FMA = 2 FLOPs, div/sqrt weighted appropriately).
- **Minimum global memory bytes** ($B_{\text{cell}}$): Exact bytes read from `x`, coordinates/Q-data, `dofmap`, and written to `y` (both optimistic infinite-L2-cache bound and pessimistic cold-cache bound).
- **Arithmetic intensity**: $\text{AI} = F_{\text{cell}} / B_{\text{cell}}$ (FLOPs/byte).

Combined with device properties (`cuDeviceGetAttribute` for SM count, clock rate, memory bus width & clock → peak FP64/FP32 GFLOP/s and HBM GB/s), `cufc` computes a **theoretical roofline ceiling** for every compiled form!

### 2.3 Built-In Runtime Timing & Throughput Telemetry
When `cufc` profiling is enabled (`cufc.compile_form(..., profile=True)` or `with cufc.profiler():`):
- Wraps kernel launches with lightweight **`cudaEventRecord`** pairs on the active stream (deferred host sync so KSP loops aren't stalled on every iteration!).
- Computes and reports:
  - Kernel execution time (min / median / p95 / max in μs)
  - **DOF throughput**: **GDOFs/s** (Billions of DOFs/second — the standard matrix-free FEM benchmark metric from CEED Bake-Off Problems `BP1`–`BP6`!)
  - **Achieved GFLOP/s** and **% of hardware peak**
  - **Achieved effective bandwidth (GB/s)** and **% of HBM peak**
  - **Roofline efficiency**: % of the analytical roofline ceiling ($\min(\text{Peak FLOP/s}, \text{AI} \times \text{Peak BW})$)
  - **PETSc overhead breakdown**: Total `MatMult` wall time vs. pure GPU kernel time (immediately exposing Python callback overhead, MPI wait time, or unexpected H2D/D2H transfers!).
- Automatically exports:
  - Human-readable summary table (`op.summary()`)
  - JSON telemetry for CI performance-regression tracking
  - Optional NVTX range markers (`nvtxRangePushA` / `Pop`) for seamless inspection in Nsight Systems.

---

## 3. Built-In Benchmark Suite (CEED Bake-Off Problems)

Include standard **CEED Bake-Off Problems (BPs)** inside `cufc/benchmarks/` so every compiler optimization can be objectively measured against published deal.II and libCEED GPU numbers:
- **BP1 / BP2**: Scalar / vector mass matrix action ($p = 1 \dots 8$) — tests pure memory bandwidth and collocated GLL efficiency.
- **BP3 / BP4**: Scalar / vector Poisson diffusion operator ($p = 1 \dots 8$) — tests sum factorization, geometric factors, and register pressure.
- **BP5 / BP6**: Collocated GLL diffusion ($q = p+1$) — tests identity-basis shortcut ($B = I$) and peak throughput.
- **Simplex Benchmarks**: $P_1 \dots P_5$ Poisson & Elasticity on triangles and tetrahedra.
- **Nonlinear Benchmark**: 3D Neo-Hookean hyperelasticity Jacobian action — tests high register pressure and $Q$-data precomputation vs. on-the-fly recomputation.

---

## 4. Built-In Kernel Auto-Tuner

Because optimal CUDA launch parameters vary strongly across GPU architectures (e.g., Ampere vs. Hopper vs. consumer RTX), polynomial degrees, and PDE complexity, `cufc` should include a lightweight **compile-time auto-tuner**:

### Tunable Search Space
1. **Execution strategy**:
   - Tensor-product: 3D thread block `(q, q, q)` vs. 2D slice + $z$-register sweep `(q, q, K)`
   - Simplex: 1-thread/cell vs. warp-per-cell vs. block-per-cell
2. **Cells per thread block (`K`)**: e.g., `K ∈ {1, 2, 4, 8, 16}` (subject to shared-memory and thread-count constraints).
3. **`__launch_bounds__(threads, min_blocks)`**: e.g., `min_blocks ∈ {1, 2, 4}` (trading registers/thread vs. SM occupancy).
4. **Geometry handling**: On-the-fly Jacobian recomputation vs. precomputed geometric $Q$-data.
5. **CSE / Unroll level**: Full CSE vs. register-capped rematerialization; `#pragma unroll` vs. `#pragma unroll 1` on outer loops.

### Auto-Tuning Execution Flow
1. **Static Prune (Fast)**: Eliminate infeasible configs exceeding SM shared-memory or thread limits.
2. **Compile & Filter**: NVRTC-compile candidate configs in parallel; immediately penalize or discard configs with `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES > 0` (unless all candidates spill, in which case keep the lowest-spill candidates).
3. **Micro-Benchmark**: Run 2 warm-up + 10 timed CUDA-event launches on the actual mesh (or representative synthetic batch) and select the highest-GDOF/s variant.
4. **Persistent Disk Cache**: Store the winning configuration and compiled cubin/PTX in `~/.cache/cufc/` keyed by `(form_ir_hash, cell_type, degree, scalar_type, gpu_sm_arch, cuda_version)` so subsequent runs incur **zero tuning overhead**.
