# Debugging and Profiling CUDA Kernels with PETSc `MatShell`

This guide summarizes the tools, compiler flags, and workflows for debugging and optimizing custom CUDA kernels integrated with PETSc's `MatShell` (e.g., `MATOP_MULT` callbacks).

---

## 1. Recommended Build Flags

Keep separate configurations for **debugging** and **profiling**—never benchmark with `-G`, which disables device-code optimizations.

| Purpose | Recommended `nvcc` Flags | Notes |
| --- | --- | --- |
| **Profiling / Optimization** | `-O3 -lineinfo -Xptxas -v` | `-lineinfo` maps SASS back to source lines with negligible overhead; `-Xptxas -v` prints register, shared memory, and spill counts at compile time. |
| **Sanitizer Checks** | `-O2 -lineinfo` (or `-g -G`) | `-lineinfo` is usually sufficient for file/line reporting in `compute-sanitizer`. |
| **Interactive Debugging** | `-g -G` | Required for full symbol inspection and stepping in `cuda-gdb`. |

---

## 2. Compile-Time Resource Inspection

### Register Usage and Spilling (`-Xptxas -v`)
Compiling with `-Xptxas -v` (or `--ptxas-options=-v`) reports static per-kernel resource usage:
- **Registers per thread** (`Used N registers`)
- **Local memory (`lmem`)**: Non-zero `bytes spill stores` / `bytes spill loads` indicate register spilling to local memory (cached in L1/L2, backed by global memory).
- **Shared memory (`smem`)** and **constant memory (`cmem`)**

### Controlling Register Pressure
Prefer per-kernel launch bounds over a global `-maxrregcount=N` flag:
```cpp
__global__ void __launch_bounds__(256, 4)
my_matshell_kernel(const double *__restrict__ x, double *__restrict__ y, int n) {
  // ...
}
```
Here `256` is `maxThreadsPerBlock` and `4` is `minBlocksPerMultiprocessor`. Lowering register pressure can raise occupancy, but watch `-Xptxas -v` and Nsight Compute to ensure you don't introduce harmful register spills.

### Inspecting Generated Assembly
To verify SASS instructions (e.g., `LDL`/`STL` spill instructions or memory access widths):
```bash
cuobjdump --dump-sass ./my_app > sass.txt
# or for annotated assembly from a cubin:
nvdisasm -c my_kernel.cubin
```

---

## 3. Correctness and Memory Debugging

### Compute Sanitizer (`compute-sanitizer`)
`compute-sanitizer` (replacement for legacy `cuda-memcheck`) catches memory and synchronization bugs before you waste time profiling broken kernels:

```bash
# Out-of-bounds and misaligned global/shared/local accesses
compute-sanitizer --tool memcheck ./my_app [petsc_options]

# Shared-memory data races
compute-sanitizer --tool racecheck ./my_app [petsc_options]

# Reads of uninitialized device global memory
compute-sanitizer --tool initcheck ./my_app [petsc_options]

# Invalid __syncthreads() or warp barrier divergence
compute-sanitizer --tool synccheck ./my_app [petsc_options]
```

With MPI, restrict sanitizer output per rank or log to separate files:
```bash
mpirun -n 2 compute-sanitizer --tool memcheck --log-file sanitizer.%q{OMPI_COMM_WORLD_RANK}.log ./my_app [petsc_options]
```
*(For MPICH/SLURM, substitute `%q{PMI_RANK}` or `%q{SLURM_PROCID}`.)*

### Synchronous Error Checking
Kernel launches are asynchronous; without checks, errors surface at a later unrelated CUDA/PETSc call.
- Wrap CUDA runtime calls and post-launch checks (`cudaGetLastError()`) in `PetscCallCUDA(...)`.
- During debugging, run with `CUDA_LAUNCH_BLOCKING=1` to force synchronous launches and pinpoint the exact failing kernel:
  ```bash
  CUDA_LAUNCH_BLOCKING=1 ./my_app [petsc_options]
  ```

### Interactive GPU Debugging (`cuda-gdb`)
For stepping through device threads/warps and inspecting registers or device arrays (compile with `-g -G`):
```bash
cuda-gdb --args ./my_app [petsc_options]
```

### Verifying `MatShell` Operator Correctness in PETSc
On small test problems:
- Use `MatComputeOperator()` to materialize the `MatShell` action as an explicit matrix and inspect/compare entries against a reference matrix.
- Use `MatMultEqual()` and `MatMultTransposeEqual()` to verify consistency with a reference CPU or explicit GPU matrix.

---

## 4. PETSc `MatShell` Instrumentation and `-log_view`

### Instrumenting Your `MatShell` Callback
Ensure PETSc allocates GPU vectors for the shell matrix and avoids hidden host copies:

```cpp
// During setup: ensure MatCreateVecs() returns CUDA vectors
PetscCall(MatShellSetVecType(A, VECCUDA));

// Inside MATOP_MULT callback:
PetscErrorCode MyMatMult(Mat A, Vec x, Vec y) {
  const PetscScalar *d_x = nullptr;
  PetscScalar       *d_y = nullptr;
  PetscInt           n;

  PetscFunctionBeginUser;
  PetscCall(VecGetLocalSize(x, &n));
  // Use VecCUDAGetArray* (NOT VecGetArray*) to keep data on the GPU
  PetscCall(VecCUDAGetArrayRead(x, &d_x));
  PetscCall(VecCUDAGetArrayWrite(y, &d_y));

  PetscCall(PetscLogGpuTimeBegin());
  my_matshell_kernel<<<grid, block>>>(d_x, d_y, n);
  PetscCallCUDA(cudaGetLastError());
  PetscCall(PetscLogGpuTimeEnd());

  PetscCall(PetscLogGpuFlops(nflops));

  PetscCall(VecCUDARestoreArrayRead(x, &d_x));
  PetscCall(VecCUDARestoreArrayWrite(y, &d_y));
  PetscFunctionReturn(PETSC_SUCCESS);
}
```

Key pitfalls to avoid:
- Calling `VecGetArray` / `VecGetArrayRead` triggers device-to-host copies. Always use `VecCUDAGetArrayRead` / `VecCUDAGetArrayWrite` / `VecCUDAGetArray`.
- Avoid `cudaDeviceSynchronize()` inside `MatMult`; let PETSc manage synchronization.
- Keep `PetscLogGpuTimeBegin()` / `PetscLogGpuTimeEnd()` tightly around kernel launches (excluding setup and host-device transfers).

### Built-In PETSc Profiling Flags
- **`-log_view`**: Prints call counts, wall times, flop rates, and **GPU↔CPU transfer counts/bytes** (`CpuToGpu`, `GpuToCpu`). This is the quickest check that `MatMult` is not accidentally copying vectors to the CPU.
- **`-log_view_gpu_time`**: Records GPU-side event timings in `-log_view` (otherwise GPU time columns show `NaN`). Because it inserts stream events and synchronizes, use it for per-operation analysis rather than final wall-clock benchmarks—and disable it when running Nsight Compute.

---

## 5. System-Wide Timeline Profiling: NVIDIA Nsight Systems (`nsys`)

Use Nsight Systems to inspect how your `MatShell` kernel interacts with PETSc solvers (KSP/SNES), CPU overhead, memory transfers, and MPI communication.

PETSc automatically enables its NVTX log handler (`PETSCLOGHANDLERNVTX`) when run under `nsys profile` (controllable via `-log_nvtx` / `-log_nvtx 0`). Every PETSc event (`KSPSolve`, `MatMult`, `VecDot`, etc.) appears directly on the timeline.

```bash
nsys profile \
    --trace=cuda,nvtx,mpi,osrt \
    --stats=true \
    -o matshell_timeline \
    mpirun -n 2 ./my_app [petsc_options]
```

*(Optionally add custom NVTX sub-ranges inside your `MatShell` callback using `nvtxRangePushA("name")` / `nvtxRangePop()` from `<nvtx3/nvToolsExt.h>`.)*

Open `matshell_timeline.nsys-rep` in `nsys-ui` and check for:
- **Unexpected H2D / D2H `cudaMemcpy` calls** during `MatMult` or solver iterations.
- **GPU idle gaps** caused by CPU-side work, kernel launch overhead, or synchronous barriers.
- **MPI stalls** (e.g., `MPI_Allreduce` from inner products/norms or halo exchanges blocking kernel launches).

---

## 6. Kernel-Level Profiling: NVIDIA Nsight Compute (`ncu`)

Use Nsight Compute to optimize individual kernels for utilization, memory efficiency, occupancy, and register behavior.

Because PETSc launches many internal vector/reduction kernels, filter by kernel name and skip warm-up launches to keep collection fast:

```bash
ncu --set full \
    -k "regex:my_matshell_kernel" \
    --launch-skip 2 \
    --launch-count 5 \
    -o matshell_ncu \
    ./my_app [petsc_options]
```

Open `matshell_ncu.ncu-rep` in `ncu-ui` (or inspect CLI output with `--print-summary per-kernel`) and focus on:

| Nsight Compute Section | What to Look For |
| --- | --- |
| **GPU Speed of Light & Roofline** | Whether the kernel is DRAM-bandwidth bound, L1/L2 cache bound, or compute bound, and how close it is to hardware ceilings. |
| **Memory Workload Analysis** | Memory coalescing (sectors per request), global load/store efficiency, L1/L2 hit rates, shared-memory bank conflicts, and local-memory traffic (spills). |
| **Launch Statistics & Occupancy** | Registers/thread, shared memory/block, theoretical vs. achieved occupancy, and what limits occupancy (registers, shared memory, or block size). |
| **Warp State Statistics** | Dominant stall reasons—e.g., *Long Scoreboard* (global memory latency), *Barrier* (`__syncthreads()`), *LG Throttle* (local/global queue pressure), *Short Scoreboard* (shared memory / math pipes). |
| **Source / SASS View** *(needs `-lineinfo`)* | Line-by-line stall sampling, uncoalesced accesses, and exact lines causing register spills. |

---

## 7. Practical Workflow Checklist

1. **Validate correctness**: Enable `PetscCallCUDA`, run `compute-sanitizer` (`memcheck`, `racecheck`, `initcheck`), and compare `MatShell` against a reference operator on a small problem.
2. **Verify zero unintended copies**: Run with `-log_view` and confirm `VECCUDA` vectors and zero unexpected `CpuToGpu` / `GpuToCpu` transfers in `MatMult`.
3. **Check system-level bottlenecks**: Capture an `nsys profile` timeline to make sure the GPU stays saturated across KSP/SNES iterations and MPI ranks.
4. **Optimize the kernel**: Inspect `nvcc -Xptxas -v -lineinfo` output and run `ncu --set full` to address register spilling, coalescing, occupancy, and warp stalls.
5. **Re-benchmark cleanly**: Measure final end-to-end solver wall time with `-O3` (no `-G`, no `CUDA_LAUNCH_BLOCKING`, no `-log_view_gpu_time`).
