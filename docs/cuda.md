# CUDA Programming Models & Optimization Strategies for Matrix-Free FEM

This document surveys the NVIDIA CUDA hardware model, GPU matrix-free FEM algorithms from the state of the art (**deal.II / Kronbichler & Ljungkvist**, **libCEED `cuda-gen`**, **Settgast et al.**, **Firedrake/Loopy**), and recommends the specific CUDA mechanisms **`cufc`** should generate and why.

---

## 1. Why Matrix-Free FEM Wins on GPUs (Roofline Reality)

Modern NVIDIA GPUs (Ampere A100, Hopper H100, Blackwell B200, RTX 40/50 series) have an extreme **compute-to-memory-bandwidth ratio** (machine balance):
- Typical FP64 machine balance: **~5–15 FLOPs/byte** (even higher in FP32/Tensor Cores).
- **Assembled SpMV ($y = Ax$ with CSR)**: Loads matrix values + column indices + vector `x`, achieving only **~0.15–0.25 FLOPs/byte** → permanently stuck at ~2–5% of peak compute.
- **Matrix-free operator action ($y = \sum_e G_e^T B^T D_e B G_e x$)**:
  - Reads only global vector `x`, writes `y`, and reads compact mesh/geometric data.
  - With **sum factorization** on high-order tensor-product elements ($p \ge 2$), arithmetic intensity rises to **~3–15+ FLOPs/byte**, pushing execution close to or onto the **FP64 compute roof** while using orders of magnitude less GPU HBM memory!

---

## 2. CUDA Memory Hierarchy & What Goes Where in `cufc`

| Memory Space | Scope | Latency | Capacity (Typical SM) | Best Use in `cufc` |
| --- | --- | --- | --- | --- |
| **Registers** | Per-thread | ~1 cycle | 65,536 × 32-bit regs / SM (max 255/thread) | Loop indices, active scalar temporaries, 1D-sweep slices in sum factorization, quadrature-point physics ($D$). **Never put dynamically indexed arrays here.** |
| **Local Memory (`lmem`)** | Per-thread (spill) | L1/L2/HBM (~30–400 cycles) | Large, **AVOID** | **Register spilling destination!** Compiler spills here when live variables exceed register budget or when a thread-private array has non-constant indexing. Must be kept at **0 bytes** whenever possible. |
| **Shared Memory (`__shared__`)** | Per-thread-block | ~20–30 cycles (broadcast/bank-conflict-free) | 48 KB – 228 KB / SM | Staging cell DOF vectors ($u_e$, $v_e$), intermediate sum-factorization tensors, basis tables $B_{1D} / D_{1D}$, and cell coordinates/Jacobians shared across threads. |
| **Constant Memory (`__constant__`)** | Grid-wide (read-only) | ~1–4 cycles when **uniform** across warp | 64 KB total | Small 1D/ND Basix basis tables, quadrature weights, and UFL `Constant` scalars. All threads in a warp reading the same index get a single-cycle broadcast. |
| **Read-Only Cache (`__ldg` / `const __restrict__`)** | Grid-wide | L1/Tex cache | Per-SM L1 | Global DOF map (`dofmap`), read-only input vector `x`, precomputed geometric factors. |
| **Global Memory (HBM)** | Grid-wide | ~200–400 cycles | 16–192 GB | Global PETSc `VECCUDA` vectors `x`, `y`, mesh coordinates, DOF maps, optional precomputed $Q$-data. Access must be **coalesced** across warps (128-byte cache lines). |

---

## 3. Preventing Register Spilling (The Core Problem with FFCx on GPUs)

Why register spilling happens in generated FEM kernels and how `cufc` must prevent it:

1. **Occupancy vs. Register Budget**:
   - An SM has 65,536 32-bit registers.
   - To run 1,024 threads/SM (50% occupancy on a 2048-thread SM), each thread gets **≤ 64 32-bit registers** (= **32 FP64 `double`s** including address pointers and loop counters!).
   - Going from 64 to 72 registers can cut occupancy by 25–33%, and exceeding 255 forces immediate spills to local memory.
2. **Design Rules for `cufc`'s Code Generator**:
   - **Never emit thread-private arrays with runtime indices**: Put all indexed element/quadrature buffers in `__shared__` memory (or unroll tiny fixed-size arrays with `#pragma unroll` only when the size is ≤ 4–8 scalars).
   - **Register-budget-aware CSE + Rematerialization**: Don't hoard every intermediate scalar across loops. Recompute cheap values (e.g., `1.0 / detJ`, coordinate differences, or simple index expressions) if keeping them live increases max register pressure.
   - **Explicit `__launch_bounds__(THREADS_PER_BLOCK, MIN_BLOCKS_PER_SM)`**: Tells `ptxas` the exact target register budget so the compiler optimizes scheduling around occupancy rather than blindly chasing ILP.
   - **Inspect `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES` and `NUM_REGS` at JIT time**: `cufc` should automatically detect spills after NVRTC compilation and fall back to a lower-register schedule (e.g., spilling an intermediate buffer intentionally into `__shared__` memory instead of DRAM local memory, or reducing unrolling / cells-per-block).
   - **Watch CUDA's compiler flag `-Xptxas --warn-on-spills`**: Useful during development and CI testing to guarantee zero unexpected spills.

---

## 4. Parallelization Mapping Strategies (Choosing the Right Execution Model)

No single thread-to-cell mapping is optimal for every element type and polynomial degree! `cufc` should support **three core kernel templates** chosen by cell topology and polynomial degree $p$:

### Strategy A: Thread-Block-Per-Cell (or $K$ Cells-Per-Block) with Sum Factorization — *Tensor-Product Elements (Quads, Hexes), $p \ge 1$*
Used by **deal.II** and **libCEED `/gpu/cuda/gen`**:
- **2D Quads ($n_q = q^2$ points)**:
  - Assign a 2D thread tile `(q, q)` per cell, packing $K$ cells into one thread block (`dim3(q, q, K)` so total threads $\approx 128\text{–}256$).
  - Load 1D basis matrices $B_{1D}, D_{1D}$ into `__shared__` (or `__constant__`).
  - Stage cell DOFs $u_e$ into `__shared__`, contract along $x$, `__syncthreads()`, contract along $y$, evaluate physics $D$ in registers, then contract $B_y^T$, `__syncthreads()`, $B_x^T$.
- **3D Hexes ($n_q = q^3$ points)**:
  - **2D thread slice sweeping over $z$** (recommended by libCEED & Kronbichler for $p \ge 2$): Launch `dim3(q, q, K)` threads; each thread owns a **1D column of $q$ values in registers** along the $z$-axis!
    - $z$-contractions happen **purely in registers** (zero `__syncthreads()`, zero shared-memory traffic!).
    - $x$- and $y$-contractions happen in `__shared__` memory (only $q^2$ floats per slice or $q^3$ total).
    - Keeps thread count manageable even at $p=7$ ($q=8 \implies 64$ threads/cell instead of 512, avoiding register/block-size limits!).
  - **3D thread block `dim3(q, q, q)`**: Great for moderate $p \in [1, 4]$ ($q^3 \le 125$ threads/cell; pack multiple cells per block for $p=1, 2$ so block size $\ge 64\text{–}128$).
- **Complexity**: Drops 3D operator action from $\mathcal{O}(p^6)$ to **$\mathcal{O}(p^4)$** with very low register count per thread!

### Strategy B: Warp-Cooperative / Multi-Thread-Per-Cell — *Simplices (Triangles, Tetrahedra), $p \ge 2$*
Simplices lack Cartesian tensor-product structure (though collapsed/Duffy-coordinate sum factorization exists for very high $p \ge 4$):
- Assign **1 thread per quadrature point** (or 1 warp / sub-warp per cell, e.g., 32 threads for $n_q \le 32$, or $n_q$ threads per cell).
- Load cell DOFs $u_e$ cooperatively into `__shared__` memory.
- Each thread evaluates the basis contraction at its assigned quadrature point $q$ (reading basis table from `__constant__` or `__shared__`), computes the physics $D_q$ in registers, and then threads cooperate via **shared memory or warp shuffles (`__shfl_down_sync`)** to reduce contributions onto local test DOFs $v_i$.
- Keeps per-thread register usage flat regardless of $n_q$ and ensures coalesced reads of basis tables and coordinates.

### Strategy C: One-Thread-Per-Cell (or Batch-of-Cells) — *Low-Order Simplices ($P_1$ Tri/Tet, $Q_1$ Quad)*
Inspired by Settgast et al. (*Performant low-order matrix-free finite element kernels on GPU architectures*):
- For $P_1$ triangles (3 DOFs, 1 quad point) or $P_1$ tets (4 DOFs, 1 quad point):
  - 1 thread per cell has **zero `__syncthreads()` overhead**, uses very few registers (~24–40 regs), and achieves very high occupancy if cell DOF maps and coordinates are stored in **Structure-of-Arrays (SoA)** layout (`dofmap[local_dof * num_cells + cell_id]`) for perfect warp coalescing!
  - Even better: for affine $P_1$ simplices, $J^{-1}$ is constant across the cell and can be computed in ~15–20 FLOPs from vertex coordinates.

---

## 5. Key CUDA Features & Techniques `cufc` Should Use

### 5.1 Kernel Fusion ($G^T B^T D B G$ in One Launch)
Never materialize global element-vectors (`E-vectors`) or quadrature-vectors (`Q-vectors`) between stages unless deliberately caching invariant $Q$-data across Krylov iterations. Fusing gather → evaluate → physics → integrate → scatter into **one CUDA kernel**:
- Eliminates 2–4× global memory traffic.
- Eliminates kernel launch latency (~3–5 μs per launch, which dominates on small/medium grids or coarse multigrid levels).

### 5.2 Global Scatter: Hardware `atomicAdd` vs. Mesh Coloring
When scattering element results $v_e$ back into the global vector $y$ (continuous Galerkin, $C^0$ spaces), multiple cells write to shared DOFs concurrently:
- **Recommendation: Default to hardware `atomicAdd`** (native FP64 `atomicAdd` since Volta/sm_70, fast L2-cached atomics on Ampere/Hopper/Blackwell):
  - Zero extra memory or preprocessing overhead (no graph coloring needed).
  - Preserves **mesh locality / space-filling-curve ordering** (Hilbert/Morton cell ordering dramatically improves L2 cache hit rate for both gather `x` and atomic scatter `y`!).
  - Kronbichler & Ljungkvist showed `atomicAdd` matches or beats mesh coloring on modern NVIDIA GPUs because coloring breaks spatial locality and launches multiple kernels per matvec.
- **Optional optimization**: Support **non-atomic writes** for Discontinuous Galerkin (DG) spaces (DOFs are cell-owned!) and optional **mesh coloring** for deterministic bit-for-bit reproducible reductions when needed in strict regression tests.

### 5.3 Memory Coalescing & Cell Reordering
- **SoA layout for `dofmap` and per-cell arrays**:
  - For 1-thread-per-cell kernels: `dofmap[i * num_cells + c]` ensures adjacent threads `c, c+1, ...` read consecutive 4-byte integers (100% coalesced).
  - For block-per-cell kernels: `dofmap[c * ndofs_per_cell + i]` ensures adjacent threads `i, i+1, ...` within a cell read consecutive integers (100% coalesced).
  - **`cufc` should match the `dofmap` layout to the chosen execution strategy!**
- **Cell & DOF reordering** (e.g., Cuthill–McKee or Hilbert curve via DOLFINx/SCOTCH): Maximizes L2 cache reuse during irregular gather (`x[dof]`) and atomic scatter (`y[dof]`).

### 5.4 Shared Memory Bank-Conflict Avoidance
- NVIDIA shared memory has 32 banks of 4-byte width (64-bit `double` accesses use two consecutive banks; modern GPUs support 8-byte bank mode cleanly if stride is 1).
- When storing 2D/3D arrays in `__shared__` (e.g., `double s[8][8]` for $q=8$), strided column accesses hit the **same bank** (8-way bank conflict!).
- **Fix**: Pad inner shared-memory dimensions by `+1` when even (`s[q][q + 1]`) — trivial for `cufc` to emit automatically!

### 5.5 CUDA Streams & CUDA Graphs
- **Streams**: Always accept a `cudaStream_t` (matching PETSc's active stream) so `cufc` kernels never implicitly synchronize with the legacy default stream or stall concurrent MPI halo transfers.
- **CUDA Graphs**: For small/medium meshes or multigrid V-cycles where a `MatMult` launches multiple kernels (e.g., interior cells + boundary cells + facet integrals), capturing the operator evaluation as a **CUDA Graph** eliminates Python/CPU launch overhead completely.

### 5.6 Tensor Cores (WMMA / MMA) — When to Use vs. Skip
- Tensor Cores shine for large dense GEMMs ($M, N, K \ge 16$).
- For typical 3D FEM sum factorization ($p = 1 \dots 7 \implies q = 2 \dots 8$), the 1D contraction matrices $B_{1D}$ are tiny ($q \times q$), where **standard FP64 CUDA cores + shared memory / register sweeps** already achieve high efficiency without padding waste.
- **Exception**: Very high order ($p \ge 7$) or **batched simplex operators** (where $n_{\text{dof}} \times n_q$ matrices are $20\times 35$ or larger across batches of cells) can benefit from FP64 DMMA / FP32 TF32 Tensor Cores (`nvcuda::wmma` or CUTLASS/cuBLASDx). Treat this as a **Phase 4 / specialized backend**, not the MVP.

### 5.7 Warp Primitives & Cooperative Groups
- Use **`__shfl_down_sync` / `__shfl_xor_sync`** for fast intra-warp reductions in warp-per-cell simplex kernels and small dot/quadrature reductions (avoids `__shared__` allocation and `__syncthreads()`).
- Use **`#pragma unroll`** selectively on small inner loops (like spatial dimension `d = 0..2` or 1D contraction loops of length `q <= 8`), while keeping outer quadrature loops un-unrolled when register pressure is high.

---

## 6. Python-to-CUDA JIT Compilation Stack

How should `cufc` (a Python package) compile and launch its generated CUDA C++ kernels?

| Option | Pros | Cons | Verdict for `cufc` |
| --- | --- | --- | --- |
| **`cuda.core` + `cuda.bindings` (NVRTC + Driver API)** | Official NVIDIA Python stack; zero C++ build toolchain needed at runtime; fast in-process JIT; **direct access to `cuFuncGetAttribute`** (`NUM_REGS`, `LOCAL_SIZE_BYTES`, `SHARED_SIZE_BYTES`) and occupancy APIs; zero-copy stream & DLPack interop; built-in caching. | NVRTC has slightly fewer host-side C++ stdlib headers (not needed for generated FEM kernels!). | **Primary recommended backend.** |
| **`CuPy` (`cp.RawKernel`)** | Very easy prototyping; wraps NVRTC/nvcc; native DLPack support with `petsc4py`. | Heavier dependency than `cuda-core`; hides some low-level driver attribute/stream controls unless calling `cupy.cuda.runtime`/`driver` directly. | **Great optional interop / fallback** (especially for array utilities & testing). |
| **`nvcc` subprocess → `.so` + `ctypes` / Cython** | Full CUDA C++ feature set; easy to emit `.cubin` + inspect `-Xptxas -v` logs; can compile C-level PETSc `MatShell` callbacks (zero Python overhead per `MatMult`!). | Slower JIT latency (~1–3s per kernel vs ~100–300ms for NVRTC); requires `nvcc` on PATH. | **Recommended for AOT/C-callback mode** (eliminates Python callback overhead in tight Krylov loops!). |
| **Numba CUDA / Triton** | Python-native kernel syntax. | Numba CUDA lags on modern CUDA features & manual shared-memory/register tuning; Triton targets block-level GEMM/DL workloads, poorly suited to unstructured FEM scatter/sum-factorization. | **Not recommended** for `cufc`'s core backend. |

### Recommended Hybrid Strategy for `cufc`
1. **Generate pure, self-contained CUDA C++** (`extern "C" __global__ void ...`) with zero external header dependencies.
2. **Primary JIT**: Compile via **`cuda.core` / `cuda.bindings` (NVRTC)** for fast interactive iteration, automatic disk caching, and programmatic inspection of registers, spills, and occupancy via `cuFuncGetAttribute`.
3. **Zero-Python-Overhead C-Shim (for production KSP loops)**: Provide a tiny precompiled C/C++ shared library (or optional `nvcc` wrapper) that holds the `CUfunction` handle and registers a **C-level `MatShell` callback** with PETSc, avoiding Python GIL/wrapper overhead (~5–15 μs) on every single Krylov iteration!
