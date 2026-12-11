# `cufc` Architecture & Implementation Roadmap

This document synthesizes the research from [ffcx.md](./ffcx.md), [ufl.md](./ufl.md), [cuda.md](./cuda.md), [petsc_matshell.md](./petsc_matshell.md), [testing_and_profiling.md](./testing_and_profiling.md), and [profiling.md](./profiling.md) into a concrete design and phased roadmap for the **`cufc`** (CUDA Form Compiler) Python package.

---

## 1. End-to-End Architecture

```text
User UFL Form (a(u, v) or F(u; v)) + DOLFINx Mesh / FunctionSpace
  │
  ▼  Stage 1: Symbolic Frontend (cufc.frontend)
     • Uses UFL: ufl.action, ufl.derivative, ufl.adjoint, ufl.extract_blocks
     • Calls ufl.algorithms.compute_form_data(...)
     • Extracts Basix elements, 1D/ND tables (via get_tensor_product_representation / TP DOF permutation), and quadrature rules (incl. GLL detection)
  │
  ▼  Stage 2: GPU-Aware IR (cufc.ir)
     • Decomposes each integral into fused stages: G (Gather) → B (Eval) → D (Physics) → B^T (Int) → G^T (Scatter)
     • Classifies DAG nodes: constant / piecewise / varying / Q-data invariant
     • Plans two-way sum factorization (forward B*x for Coefficients + adjoint B^T for Arguments on quad/hex) or quadrature-parallel / 1-thread-per-cell (tri/tet)
     • Supports rank-1 actions AND rank-1 diagonal extraction (part="diagonal")
  │
  ▼  Stage 3: Register-Aware Optimization & Scheduling (cufc.optimize)
     • Estimates live register count per thread & shared-memory footprint
     • Replaces greedy CPU CSE with register-budget-aware scheduling + rematerialization
     • Inserts shared-memory bank-conflict padding (+1 on even inner dims)
     • Decides precomputed Q-data vs. on-the-fly Jacobian computation
  │
  ▼  Stage 4: CUDA C++ Codegen (cufc.codegen)
     • Emits self-contained extern "C" __global__ CUDA C++ kernels
     • Emits __launch_bounds__, __constant__ Basix tables, __shared__ staging,
       BC masking, and atomicAdd / non-atomic DG / colored scatter
  │
  ▼  Stage 5: JIT Compilation, Introspection & Auto-Tuning (cufc.jit / cufc.autotune)
     • Compiles via cuda.core / NVRTC (with disk cache)
     • Queries cuFuncGetAttribute (NUM_REGS, LOCAL_SIZE_BYTES, SHARED_SIZE_BYTES, occupancy)
     • Auto-tunes (strategy, cells/block, launch bounds) & logs analytical roofline
  │
  ▼  Stage 6: PETSc MatShell & Runtime (cufc.petsc)
     • Transfers mesh dofmap (layout-matched SoA/AoS), coords, BC mask to GPU once
     • Creates GPU-resident PETSc MatShell (VECCUDA) with MATOP_MULT, MATOP_MULT_ADD,
       MATOP_MULT_TRANSPOSE, MATOP_GET_DIAGONAL (via zero-overhead C shim or DLPack)
     • Multi-GPU interior/boundary cell split for MPI ghost-exchange overlap
```

---

## 2. Proposed Python Package Layout

```text
cufc/
├── pyproject.toml
├── src/cufc/
│   ├── __init__.py               # Public API: compile_form, MatrixFreeOperator, create_matshell
│   ├── frontend/
│   │   ├── ufl_analysis.py       # compute_form_data, action/derivative/adjoint/blocks wrappers
│   │   └── basix_tables.py       # 1D & ND Basix tabulation, GLL identity detection, deduplication
│   ├── ir/
│   │   ├── gpu_ir.py             # Fused G → B → D → B^T → G^T IR dataclasses
│   │   ├── graph.py              # Scalar DAG builder, piecewise/varying & Q-data analysis
│   │   ├── sum_factorization.py  # 2D/3D tensor-product contraction planner (GPU shared/reg split)
│   │   └── diagonal.py           # Rank-2 → rank-1 diagonal contraction IR (part="diagonal")
│   ├── optimize/
│   │   ├── register_model.py     # Live-range analysis, register estimator, rematerialization
│   │   └── strategy.py           # Execution-strategy & memory-layout selector
│   ├── codegen/
│   │   ├── cuda_emitter.py       # Low-level CUDA C++ AST / printer
│   │   ├── kernel_tensor.py      # Sum-factorized quad/hex kernels (3D block & 2D z-sweep)
│   │   ├── kernel_simplex.py     # 1-thread/cell & warp/block-per-cell simplex kernels
│   │   └── kernel_facets.py      # Exterior (ds) and interior (dS) facet kernels
│   ├── jit/
│   │   ├── nvrtc_backend.py      # cuda.core / cuda.bindings NVRTC compilation + disk cache
│   │   ├── introspection.py      # cuFuncGetAttribute + occupancy + spill warnings
│   │   └── autotune.py           # Launch-config search & persistent cache
│   ├── profiling/
│   │   ├── telemetry.py          # cudaEvent timing, GDOFs/s, analytical roofline report
│   │   └── nvtx.py               # Optional NVTX range helpers
│   └── petsc/
│       ├── mesh_gpu.py           # Device-resident dofmap, coords, BC masks, cell partitioning
│       ├── matshell.py           # PETSc MatShell wrapper (KSP & SNES integration)
│       ├── ghost_scatter.py      # Multi-GPU VecScatter/SF + interior/boundary overlap
│       └── _c_shim/              # Optional tiny C/C++ extension for zero-Python-overhead callbacks
├── tests/
│   ├── unit/                     # IR, register estimator, codegen tests (CPU-safe)
│   ├── correctness/              # FFCx/DOLFINx equivalence, MatComputeOperator, Taylor tests
│   ├── convergence/              # MMS tests across cell types, degrees, nonlinear & DG PDEs
│   └── sanitizer/                # compute-sanitizer memcheck/racecheck/initcheck/synccheck suite
└── benchmarks/
    ├── ceed_bp.py                # CEED BP1–BP6 benchmarks (GDOFs/s & roofline plots)
    └── simplex_bench.py          # P1–P5 simplex & hyperelasticity benchmarks
```

---

## 3. Key Architectural Decisions (Summary)

1. **Standalone compiler reusing `ufl` + `basix` (and selective `ffcx` utilities), NOT an `ufcx.h` plugin**:
   - Enables full kernel fusion ($G^T B^T D B G$), GPU-friendly `dofmap` layouts, built-in BC masking, and direct PETSc `VECCUDA` integration without CPU stack-array or single-cell ABI constraints.
2. **`ufl.action` + `ufl.derivative` as first-class primitives**:
   - Compiles rank-1 actions directly for linear `MatMult`, transpose `MatMultTranspose`, nonlinear residuals, and exact matrix-free Newton Jacobians, plus a dedicated IR path for `MATOP_GET_DIAGONAL`.
3. **Register-pressure-first optimization**:
   - Explicitly bounds register usage via live-range scheduling, rematerialization, shared-memory staging, and `__launch_bounds__`, backed by automated post-JIT `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES` spill detection.
4. **Multi-strategy kernel generation**:
   - **Quads/Hexes**: Shared-memory + register $z$-sweep sum factorization in **both** directions (forward `Coefficient` evaluation $B x$ and backward `Argument` integration $B^T$, $\mathcal{O}(p^{d+1})$), automatically handling `basix.create_tp_element` or permuting standard Basix DOF orderings during gather/scatter.
   - **Low-order simplices ($P_1$)**: 1-thread-per-cell with SoA coalesced layouts.
   - **Higher-order simplices ($P_2+$)**: Warp/thread-block quadrature-parallel with shared-memory DOF staging and shuffle/shared reductions.
5. **NVRTC (`cuda.core`/`cuda.bindings`) + optional thin C-shim for PETSc**:
   - Fast Python-native JIT with full driver introspection (`NUM_REGS`, `LOCAL_SIZE_BYTES`, occupancy), paired with a minimal C callback shim so tight Krylov loops pay zero Python dispatch overhead.
6. **Hardware `atomicAdd` by default** (preserving Hilbert/Morton mesh locality) with non-atomic DG paths and optional mesh coloring for deterministic bitwise testing.

---

## 4. Phased Implementation Roadmap

### Phase 1 — Vertical Slice MVP (End-to-End Correctness & Profiling)
- **Scope**: Scalar cell integrals (`dx`) on `triangle`/`quadrilateral`/`tetrahedron`/`hexahedron` for $p=1\text{–}3$, linear PDEs (Mass, Poisson).
- **Deliverables**:
  - UFL `compute_form_data` + `ufl.action` frontend + Basix tabulation.
  - 1-thread-per-cell (simplex) and basic block-per-cell (quad/hex) CUDA emitters.
  - NVRTC JIT with `cuFuncGetAttribute` telemetry (registers, spills, occupancy) and `cudaEvent` timing.
  - PETSc `MatShell` (`MATOP_MULT`, `MATOP_GET_DIAGONAL`) on `VECCUDA` with Dirichlet BC masking.
  - Correctness tests vs. FFCx/DOLFINx (`MatComputeOperator`, random matvec, CG solve) + `compute-sanitizer` CI.

### Phase 2 — High-Order Performance (Sum Factorization, Register Tuning, Auto-Tuner)
- **Scope**: High-order tensor-product ($p = 1 \dots 8$) and higher-order simplex ($p = 2 \dots 5$), vector/tensor spaces (Linear Elasticity).
- **Deliverables**:
  - 2D $z$-sweep GPU sum-factorization codegen + shared-memory bank-conflict padding + collocated GLL ($B = I$) fast path.
  - Warp/block-cooperative simplex kernels.
  - Register-budget-aware scheduler + rematerialization + automatic spill avoidance.
  - Precomputed geometric $Q$-data option vs. on-the-fly Jacobian recomputation.
  - Built-in auto-tuner with persistent disk cache + CEED BP1–BP6 benchmark suite targeting ≥ 60–80% of hardware roofline.
  - Optional C/C++ PETSc `MatShell` callback shim to eliminate Python overhead.

### Phase 3 — Full PDE Generality (Nonlinear, Mixed Spaces, Facets)
- **Scope**: Nonlinear PDEs (SNES), mixed elements (Stokes, Navier–Stokes), exterior/interior facets (Neumann, Robin, DG).
- **Deliverables**:
  - Exact matrix-free SNES integration (`F(u)` + `ufl.action(ufl.derivative(F, u), dx)`).
  - `ufl.extract_blocks` + PETSc `MatNest` / `PCFIELDSPLIT` GPU support + fused vector/mixed kernels.
  - `ds` and `dS` facet kernels with Basix entity/facet DOF permutations.
  - $H(\text{div})$ / $H(\text{curl})$ Piola pullback support.

### Phase 4 — Scale-Out & Advanced Solvers
- **Scope**: Multi-GPU MPI & optimal matrix-free preconditioning.
- **Deliverables**:
  - Multi-GPU `PetscSF` / GPU-aware MPI ghost scatter overlapped with `interior_cells` vs. `boundary_cells` dual-stream execution.
  - Matrix-free **$p$-multigrid** (`PCMG`) with `cufc`-compiled GPU prolongation/restriction kernels, Chebyshev-Jacobi smoothers, and GPU AMG coarse solve ($p=1$).
  - CUDA Graphs support for multi-kernel operators and multigrid V-cycles.
  - Optional FP32 / mixed-precision solvers (FP32 preconditioner + FP64 outer KSP/defect correction).
