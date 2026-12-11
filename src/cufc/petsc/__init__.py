"""GPU-resident PETSc MatShell, MatNest, SNES, MPI overlap, and p-multigrid."""

from cufc.petsc.block_jacobi import CufcBlockJacobiPC
from cufc.petsc.block_matshell import CufcBlockMatShell
from cufc.petsc.ghost_scatter import (
    DistributedCufcMatShell,
    GhostPartition,
    partition_cells_for_overlap,
)
from cufc.petsc.matshell import CufcMatShell
from cufc.petsc.pmultigrid import CufcPMultigrid, CufcPTransferMat
from cufc.petsc.snes import CufcSNESProblem
from cufc.petsc.ts import CufcTSProblem
from cufc.petsc.vec_interop import (
    create_cuda_vec,
    get_petsc_stream,
    petsc_scalar_type,
    petsc_vec_buffer,
)

__all__ = [
    "CufcBlockJacobiPC",
    "CufcBlockMatShell",
    "CufcMatShell",
    "CufcPMultigrid",
    "CufcPTransferMat",
    "CufcSNESProblem",
    "CufcTSProblem",
    "DistributedCufcMatShell",
    "GhostPartition",
    "create_cuda_vec",
    "get_petsc_stream",
    "partition_cells_for_overlap",
    "petsc_scalar_type",
    "petsc_vec_buffer",
]
