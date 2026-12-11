"""CUDA execution-strategy, memory-layout, and launch-bounds selection."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from cufc.ir.gpu_ir import KernelIR
from cufc.jit.introspection import DeviceInfo
from cufc.optimize.register_model import ScheduledGraph, schedule_graph


class ExecutionStrategy(Enum):
    """Thread-to-cell mapping strategy for generated CUDA kernels."""

    ONE_THREAD_PER_CELL = "one_thread_per_cell"
    WARP_PER_CELL = "warp_per_cell"
    BLOCK_PER_CELL_SIMPLEX = "block_per_cell_simplex"
    BLOCK_3D_SUMFACT = "block_3d_sumfact"
    BLOCK_2D_ZSWEEP_SUMFACT = "block_2d_zsweep_sumfact"


class DofmapLayout(Enum):
    """Global dofmap memory layout matched to the execution strategy for coalesced loads."""

    SOA = "soa"  # dofmap[local_dof * num_cells + cell_id] (1-thread-per-cell)
    AOS = "aos"  # dofmap[cell_id * num_local_dofs + local_dof] (warp/block-per-cell)


@dataclass(frozen=True, slots=True)
class LaunchPlan:
    """Concrete GPU execution plan connecting a ``KernelIR`` to CUDA codegen."""

    strategy: ExecutionStrategy
    dofmap_layout: DofmapLayout
    block_dim: tuple[int, int, int]
    cells_per_block: int
    min_blocks_per_sm: int
    shared_memory_bytes: int
    shared_pad_stride: int
    use_precomputed_qdata: bool
    use_collocated_gll: bool
    scheduled_graph: ScheduledGraph

    @property
    def threads_per_block(self) -> int:
        return self.block_dim[0] * self.block_dim[1] * self.block_dim[2]


def _padded_stride(n: int) -> int:
    """Pad even inner shared-memory dimensions by +1 to eliminate bank conflicts."""
    return n + 1 if (n > 1 and n % 2 == 0) else n


def _next_pow2_subwarp(n: int) -> int:
    """Smallest power-of-two sub-warp size in ``{4, 8, 16, 32}`` covering ``n``."""
    for s in (4, 8, 16, 32):
        if s >= n:
            return s
    return 32


def _estimate_occupancy(
    est_regs_32bit: int,
    threads_per_block: int,
    shared_bytes_per_block: int,
    device_info: DeviceInfo | None,
) -> float:
    """Analytical hardware SM occupancy estimate (0.0 .. 1.0) using register granules."""
    max_threads_sm = (
        device_info.max_threads_per_multiprocessor if device_info is not None else 1536
    )
    max_regs_sm = (
        device_info.max_registers_per_multiprocessor if device_info is not None else 65536
    )
    max_regs_blk = device_info.max_registers_per_block if device_info is not None else 65536
    max_smem_sm = (
        device_info.max_shared_memory_per_multiprocessor if device_info is not None else 65536
    )

    warp_size = 32
    warps_per_block = max(1, (threads_per_block + warp_size - 1) // warp_size)
    # Ampere/Ada/Hopper allocate registers in 256-register granules per warp.
    clamped_regs = min(255, max(16, est_regs_32bit))
    regs_per_warp = ((clamped_regs * warp_size + 255) // 256) * 256
    regs_per_block = regs_per_warp * warps_per_block
    if regs_per_block > max_regs_blk:
        return 0.0

    max_by_threads = max_threads_sm // max(1, threads_per_block)
    max_by_regs = max_regs_sm // max(1, regs_per_block)
    max_by_smem = (
        max_smem_sm // shared_bytes_per_block
        if shared_bytes_per_block > 0
        else max_by_threads
    )
    active_blocks = min(16, max_by_threads, max_by_regs, max_by_smem)
    return (active_blocks * threads_per_block) / max(1, max_threads_sm)


def _select_simplex_strategy(
    kernel_ir: KernelIR,
    *,
    scalar_bits: int,
    device_info: DeviceInfo | None,
    max_regs_32bit: int,
    strategy_override: ExecutionStrategy | None,
    subwarp_size_override: int | None,
) -> tuple[ExecutionStrategy, DofmapLayout, tuple[int, int, int], int, int, int, ScheduledGraph]:
    """Analytical GPU cost model choosing between 1-thread/cell, sub-warp, and block/cell."""
    scalar_bytes = scalar_bits // 8
    rps = 2 if scalar_bits == 64 else 1
    max_smem_blk = device_info.max_shared_memory_per_block if device_info is not None else 49152

    n_q = kernel_ir.quadrature.num_points
    n_dofs = kernel_ir.test_table.scalar_num_dofs
    bs_test = kernel_ir.test_table.block_size
    out_bs = (bs_test * bs_test) if kernel_ir.mode == "block_diagonal" else bs_test
    n_coord = kernel_ir.coord_table.scalar_num_dofs
    gdim = kernel_ir.gdim
    needs_coords = (
        kernel_ir.geometry.needs_jacobian
        or kernel_ir.geometry.needs_jacobian_inv
        or kernel_ir.geometry.needs_jacobian_det
        or kernel_ir.geometry.needs_spatial_coord
    )
    n_outputs = (
        len(kernel_ir.diagonal_terms)
        if kernel_ir.mode in ("diagonal", "block_diagonal")
        else len(kernel_ir.fluxes)
    )

    # Pre-schedule DAG once (with a conservative baseline) to obtain live register peak
    dag_sched_1tpc = schedule_graph(
        kernel_ir.qpoint_graph,
        kernel_ir.output_roots,
        scalar_bits=scalar_bits,
        max_regs_32bit=max_regs_32bit,
        baseline_regs_32bit=18,
    )
    dag_sched_coop = schedule_graph(
        kernel_ir.qpoint_graph,
        kernel_ir.output_roots,
        scalar_bits=scalar_bits,
        max_regs_32bit=max_regs_32bit,
        baseline_regs_32bit=20,
    )

    def _build_1tpc() -> tuple[
        ExecutionStrategy, DofmapLayout, tuple[int, int, int], int, int, int, ScheduledGraph
    ]:
        return (
            ExecutionStrategy.ONE_THREAD_PER_CELL,
            DofmapLayout.SOA,
            (128, 1, 1),
            128,
            0,
            18,
            dag_sched_1tpc,
        )

    def _build_subwarp(
        tpc: int,
    ) -> tuple[
        ExecutionStrategy, DofmapLayout, tuple[int, int, int], int, int, int, ScheduledGraph
    ]:
        coord_sc = (n_coord * gdim) if needs_coords else 0
        coeff_sc = sum(ce.table.scalar_num_dofs * ce.num_components for ce in kernel_ir.coeff_evals)
        out_sc = n_q * max(1, n_outputs)
        cell_sc = coord_sc + coeff_sc + out_sc
        if cell_sc % 2 == 1 and scalar_bits == 32:
            cell_sc += 1
        smem_per_cell = max(1, cell_sc) * scalar_bytes

        # Pack multiple cells per block so block has 128 threads (4 full warps) when smem permits
        cpb = max(1, 128 // tpc)
        while cpb > 1 and cpb * smem_per_cell > max_smem_blk // 2:
            cpb //= 2
        # Keep threads_per_block a multiple of 32 when possible so warps are never partial
        if cpb * tpc < 32:
            cpb = max(cpb, 32 // tpc)
        shared_bytes = cpb * smem_per_cell
        return (
            ExecutionStrategy.WARP_PER_CELL,
            DofmapLayout.AOS,
            (tpc, cpb, 1),
            cpb,
            shared_bytes,
            20,
            dag_sched_coop,
        )

    def _build_block() -> tuple[
        ExecutionStrategy, DofmapLayout, tuple[int, int, int], int, int, int, ScheduledGraph
    ]:
        threads = min(256, max(32, ((max(n_q, n_dofs) + 31) // 32) * 32))
        coord_sc = (n_coord * gdim) if needs_coords else 0
        coeff_sc = sum(ce.table.scalar_num_dofs * ce.num_components for ce in kernel_ir.coeff_evals)
        out_sc = n_q * max(1, n_outputs)
        shared_bytes = max(1, coord_sc + coeff_sc + out_sc) * scalar_bytes
        return (
            ExecutionStrategy.BLOCK_PER_CELL_SIMPLEX,
            DofmapLayout.AOS,
            (threads, 1, 1),
            1,
            shared_bytes,
            22,
            dag_sched_coop,
        )

    # Honour explicit overrides first
    if strategy_override == ExecutionStrategy.ONE_THREAD_PER_CELL:
        return _build_1tpc()
    if strategy_override == ExecutionStrategy.WARP_PER_CELL:
        tpc = (
            subwarp_size_override
            if subwarp_size_override in (4, 8, 16, 32)
            else _next_pow2_subwarp(max(n_q, n_dofs))
        )
        return _build_subwarp(tpc)
    if strategy_override == ExecutionStrategy.BLOCK_PER_CELL_SIMPLEX:
        return _build_block()

    # High-order simplices exceeding a single warp always use block-per-cell
    if max(n_q, n_dofs) > 32:
        return _build_block()

    # Candidate A: ONE_THREAD_PER_CELL (100% active warp lanes, zero shared memory, zero syncs)
    # Note: dag_sched.peak_live_scalars already accounts for live Stage 2/3 DAG terminals & roots.
    coord_regs = (n_coord * gdim) if needs_coords else 0
    coeff_regs = sum(ce.table.scalar_num_dofs * ce.num_components for ce in kernel_ir.coeff_evals)
    y_acc_regs = n_dofs * out_bs
    est_regs_1tpc = 16 + rps * (
        coord_regs + coeff_regs + y_acc_regs + dag_sched_1tpc.peak_live_scalars
    )
    occ_1tpc = _estimate_occupancy(est_regs_1tpc, 128, 0, device_info)
    # Heavily penalize 1-thread/cell when per-thread state exceeds register file without spilling
    spill_penalty_1tpc = 0.1 if est_regs_1tpc > 224 else 1.0
    score_1tpc = occ_1tpc * 1.0 * spill_penalty_1tpc

    # Candidate B: Sub-warp cooperative WARP_PER_CELL (tpc in {4, 8, 16, 32})
    tpc_opt = (
        subwarp_size_override
        if subwarp_size_override in (4, 8, 16, 32)
        else _next_pow2_subwarp(max(n_q, n_dofs))
    )
    subwarp_cand = _build_subwarp(tpc_opt)
    _, _, sw_bdim, _, sw_smem, _, _ = subwarp_cand
    sw_threads = sw_bdim[0] * sw_bdim[1] * sw_bdim[2]
    est_regs_coop = 18 + rps * (out_bs + n_outputs + dag_sched_coop.peak_live_scalars)
    occ_coop = _estimate_occupancy(est_regs_coop, sw_threads, sw_smem, device_info)
    # Active-lane efficiency across qpoint evaluation (dominant) and DOF scatter
    q_iters = max(1, (n_q + tpc_opt - 1) // tpc_opt)
    d_iters = max(1, (n_dofs + tpc_opt - 1) // tpc_opt)
    eta_q = n_q / (tpc_opt * q_iters)
    eta_d = n_dofs / (tpc_opt * d_iters)
    eta_lanes = 0.7 * eta_q + 0.3 * eta_d
    # Small overhead factor for shared-memory staging + 2 __syncwarp() barriers
    coop_overhead = 0.85
    score_coop = occ_coop * eta_lanes * coop_overhead

    if score_1tpc >= score_coop:
        return _build_1tpc()
    return subwarp_cand


def select_launch_plan(
    kernel_ir: KernelIR,
    *,
    scalar_bits: int = 64,
    device_info: DeviceInfo | None = None,
    max_regs_32bit: int = 64,
    prefer_qdata: bool = False,
    strategy_override: ExecutionStrategy | None = None,
    subwarp_size_override: int | None = None,
) -> LaunchPlan:
    """Choose the GPU execution strategy, memory layout, shared memory, and schedule."""
    scalar_bytes = scalar_bits // 8
    max_smem_per_block = (
        device_info.max_shared_memory_per_block if device_info is not None else 49152
    )
    max_threads_per_sm = (
        device_info.max_threads_per_multiprocessor if device_info is not None else 1536
    )

    test_tp = kernel_ir.test_table.tensor_product
    all_coeffs_tp = all(ce.table.tensor_product is not None for ce in kernel_ir.coeff_evals)
    can_sumfact = (test_tp is not None) and all_coeffs_tp

    use_collocated = bool(
        can_sumfact
        and test_tp is not None
        and test_tp.is_collocated_identity
        and all(
            ce.table.tensor_product is not None and ce.table.tensor_product.is_collocated_identity
            for ce in kernel_ir.coeff_evals
        )
    )

    scheduled: ScheduledGraph | None = None

    if can_sumfact and test_tp is not None and strategy_override is None:
        dim = test_tp.dim
        q1 = test_tp.num_q1d[0]
        p1 = test_tp.num_dofs_1d[0]
        m1 = max(q1, p1)
        pad_m1 = _padded_stride(m1)

        if dim == 2:
            # 2D quad: (m1, m1, K) block with shared-memory staging for x/y contractions
            threads_per_cell = m1 * m1
            smem_per_cell = 2 * m1 * pad_m1 * scalar_bytes
            target_cells = max(1, min(16, 128 // max(1, threads_per_cell)))
            while target_cells > 1 and (
                target_cells * threads_per_cell > 256
                or target_cells * smem_per_cell > max_smem_per_block // 2
            ):
                target_cells //= 2
            strategy = ExecutionStrategy.BLOCK_3D_SUMFACT
            block_dim = (m1, m1, target_cells)
            cells_per_block = target_cells
            shared_bytes = cells_per_block * smem_per_cell
            baseline_regs = 20
        else:
            # 3D hex: 3D block for small m1 <= 3, else 2D slice + z-register sweep for p >= 2..7
            if m1 <= 3:
                threads_per_cell = m1 * m1 * m1
                smem_per_cell = 2 * m1 * m1 * pad_m1 * scalar_bytes
                target_cells = max(1, min(8, 128 // max(1, threads_per_cell)))
                while target_cells > 1 and (
                    target_cells * threads_per_cell > 256
                    or target_cells * smem_per_cell > max_smem_per_block // 2
                ):
                    target_cells //= 2
                strategy = ExecutionStrategy.BLOCK_3D_SUMFACT
                block_dim = (m1, m1, m1 * target_cells)
                cells_per_block = target_cells
                shared_bytes = cells_per_block * smem_per_cell
                baseline_regs = 22
            else:
                # 2D thread slice (m1, m1) sweeping over z in registers!
                threads_per_cell = m1 * m1
                # Two padded 3D scratch slabs (or 2D slices + input/output slabs) per cell
                smem_per_cell = 2 * m1 * m1 * pad_m1 * scalar_bytes
                target_cells = max(1, min(4, 128 // max(1, threads_per_cell)))
                while target_cells > 1 and (
                    target_cells * threads_per_cell > 256
                    or target_cells * smem_per_cell > max_smem_per_block // 2
                ):
                    target_cells //= 2
                strategy = ExecutionStrategy.BLOCK_2D_ZSWEEP_SUMFACT
                block_dim = (m1, m1, target_cells)
                cells_per_block = target_cells
                shared_bytes = cells_per_block * smem_per_cell
                # Account for z-column register array of length m1
                baseline_regs = 18 + m1 * (2 if scalar_bits == 64 else 1)

        dofmap_layout = DofmapLayout.AOS
        pad_stride = pad_m1
    else:
        (
            strategy,
            dofmap_layout,
            block_dim,
            cells_per_block,
            shared_bytes,
            baseline_regs,
            scheduled,
        ) = _select_simplex_strategy(
            kernel_ir,
            scalar_bits=scalar_bits,
            device_info=device_info,
            max_regs_32bit=max_regs_32bit,
            strategy_override=strategy_override,
            subwarp_size_override=subwarp_size_override,
        )
        pad_stride = 1

    if scheduled is None:
        scheduled = schedule_graph(
            kernel_ir.qpoint_graph,
            kernel_ir.output_roots,
            scalar_bits=scalar_bits,
            max_regs_32bit=max_regs_32bit,
            baseline_regs_32bit=baseline_regs,
        )

    threads_per_block = block_dim[0] * block_dim[1] * block_dim[2]
    # Target >=2 active blocks/SM when register & shared-memory budgets allow it.
    max_blocks_by_threads = max(1, max_threads_per_sm // threads_per_block)
    max_blocks_by_smem = (
        max(1, max_smem_per_block // shared_bytes) if shared_bytes > 0 else max_blocks_by_threads
    )
    min_blocks = min(2, max_blocks_by_threads, max_blocks_by_smem)

    use_qdata = bool(prefer_qdata and kernel_ir.geometry.can_precompute_qdata)

    return LaunchPlan(
        strategy=strategy,
        dofmap_layout=dofmap_layout,
        block_dim=block_dim,
        cells_per_block=cells_per_block,
        min_blocks_per_sm=min_blocks,
        shared_memory_bytes=shared_bytes,
        shared_pad_stride=pad_stride,
        use_precomputed_qdata=use_qdata,
        use_collocated_gll=use_collocated,
        scheduled_graph=scheduled,
    )
