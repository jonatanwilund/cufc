"""GPU-resident PETSc MatShell, MatNest, SNES, MPI overlap, and p-multigrid."""

from cufem.petsc.block_jacobi import BlockJacobiPC
from cufem.petsc.block_matshell import BlockMatShell
from cufem.petsc.ghost_scatter import (
    DistributedMatShell,
    GhostPartition,
    partition_cells_for_overlap,
)
from cufem.petsc.matshell import MatShell
from cufem.petsc.pmultigrid import PMultigrid, PTransferMat
from cufem.petsc.snes import SNESProblem
from cufem.petsc.ts import TSProblem
from cufem.petsc.vec_interop import (
    create_cuda_vec,
    get_petsc_stream,
    petsc_scalar_type,
    petsc_vec_buffer,
)

__all__ = [
    "BlockJacobiPC",
    "BlockMatShell",
    "DistributedMatShell",
    "GhostPartition",
    "MatShell",
    "PMultigrid",
    "PTransferMat",
    "SNESProblem",
    "TSProblem",
    "create_cuda_vec",
    "get_petsc_stream",
    "partition_cells_for_overlap",
    "petsc_scalar_type",
    "petsc_vec_buffer",
]
