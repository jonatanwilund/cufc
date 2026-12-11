"""Multi-GPU MPI ghost-exchange overlap with interior/boundary cell dual-stream execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import ufl

from cufc.jit.nvrtc_backend import CompileOptions, compile_cuda_kernel, to_device
from cufc.petsc.vec_interop import (
    _import_petsc,
    create_cuda_vec,
    get_petsc_stream,
    petsc_scalar_type,
    petsc_vec_buffer,
)
from cufc.runtime.mesh_gpu import MeshGPU
from cufc.runtime.operator import MatrixFreeOperator, compile_form

_OWNED_BC_KERNEL = """
extern "C" __global__ void __launch_bounds__(256)
cufc_dist_bc_identity(
    int n_owned,
    const unsigned char* __restrict__ bc_mask,
    const {ctype}* __restrict__ x,
    {ctype}* __restrict__ y
) {{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_owned && bc_mask[i]) {{
        y[i] = x[i];
    }}
}}

extern "C" __global__ void __launch_bounds__(256)
cufc_dist_bc_diag_ones(
    int n_owned,
    const unsigned char* __restrict__ bc_mask,
    {ctype}* __restrict__ d
) {{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_owned && bc_mask[i]) {{
        d[i] = static_cast<{ctype}>(1);
    }}
}}
""".lstrip()


@dataclass(frozen=True, slots=True)
class GhostPartition:
    """Disjoint split of local cells into interior (owned-only) and boundary (ghost-touching)."""

    interior_cells: npt.NDArray[np.int32]
    boundary_cells: npt.NDArray[np.int32]
    num_owned_scalar_dofs: int
    num_ghost_scalar_dofs: int


def partition_cells_for_overlap(
    local_dofmap: npt.NDArray[np.integer[Any]],
    num_owned_scalar_dofs: int,
) -> GhostPartition:
    """Split local cells into owned-only ``interior_cells`` and ghost-touching ``boundary_cells``.

    Local DOF indices ``0 .. num_owned_scalar_dofs - 1`` are locally owned; indices
    ``>= num_owned_scalar_dofs`` are ghost DOFs updated via MPI.
    """
    dm = np.asarray(local_dofmap, dtype=np.int32)
    touches_ghost = np.any(dm >= num_owned_scalar_dofs, axis=1)
    interior = np.where(~touches_ghost)[0].astype(np.int32)
    boundary = np.where(touches_ghost)[0].astype(np.int32)
    max_dof = int(dm.max()) + 1 if dm.size > 0 else num_owned_scalar_dofs
    n_ghost = max(0, max_dof - num_owned_scalar_dofs)
    return GhostPartition(
        interior_cells=interior,
        boundary_cells=boundary,
        num_owned_scalar_dofs=num_owned_scalar_dofs,
        num_ghost_scalar_dofs=n_ghost,
    )


class _DistributedMatContext:
    def __init__(self, owner: DistributedCufcMatShell) -> None:
        self._owner = owner

    def mult(self, mat: Any, x: Any, y: Any) -> None:
        self._owner._mult(x, y)

    def getDiagonal(self, mat: Any, d: Any) -> None:  # noqa: N802
        self._owner._get_diagonal(d)


class DistributedCufcMatShell:
    """MPI-distributed GPU-resident PETSc ``MatShell`` with communication-computation overlap.

    Execution sequence per ``MatMult(x, y)``:
      1. Begin non-blocking PETSc ``VecScatter`` updating ghost DOFs in ``x_local``.
      2. Concurrently launch the compiled ``cufc`` kernel on ``interior_cells`` on a
         dedicated CUDA stream ``stream_interior`` (writes directly into ``y_local``).
      3. Finish forward ghost exchange ``scatter.end(...)``.
      4. Synchronize ``stream_interior`` onto PETSc's stream via a GPU event (no host sync)
         and launch the kernel on ``boundary_cells`` into ``y_local``.
      5. Reverse-scatter-add ghost contributions ``y_local -> y`` via PETSc ``VecScatter``
         and enforce owned Dirichlet BC identity.
    """

    def __init__(
        self,
        form: ufl.Form,
        coords: npt.NDArray[Any],
        coord_dofmap: npt.NDArray[np.integer[Any]],
        local_dofmap: npt.NDArray[np.integer[Any]],
        num_owned_scalar_dofs: int,
        global_dof_indices: npt.NDArray[np.integer[Any]],
        *,
        comm: Any,
        block_size: int = 1,
        owned_bc_dofs: npt.NDArray[np.integer[Any]] | None = None,
        local_bc_dofs: npt.NDArray[np.integer[Any]] | None = None,
        constants: npt.NDArray[Any] | list[float] | None = None,
        device_id: int = 0,
        compile_options: CompileOptions | None = None,
        warn_on_spills: bool = True,
    ) -> None:
        PETSc = _import_petsc()
        scalar_type = petsc_scalar_type()
        self.comm = comm
        self.scalar_type = scalar_type
        self.block_size = block_size
        self.num_owned_dofs = num_owned_scalar_dofs * block_size
        self.partition = partition_cells_for_overlap(local_dofmap, num_owned_scalar_dofs)
        self.num_local_dofs = (
            self.partition.num_owned_scalar_dofs + self.partition.num_ghost_scalar_dofs
        ) * block_size

        # Compile action and diagonal operators once
        self.action_op: MatrixFreeOperator = compile_form(
            form,
            mode="action",
            scalar_type=scalar_type,
            device_id=device_id,
            compile_options=compile_options,
            warn_on_spills=warn_on_spills,
        )
        self.diag_op: MatrixFreeOperator = compile_form(
            form,
            mode="diagonal",
            scalar_type=scalar_type,
            device_id=device_id,
            compile_options=compile_options,
            warn_on_spills=warn_on_spills,
        )

        # Build disjoint interior and boundary MeshGPU partitions
        dm_arr = np.asarray(local_dofmap, dtype=np.int32)
        cdm_arr = np.asarray(coord_dofmap, dtype=np.int32)
        n_loc_scalar = self.partition.num_owned_scalar_dofs + self.partition.num_ghost_scalar_dofs

        self.interior_mesh: MeshGPU | None = None
        if self.partition.interior_cells.size > 0:
            ic = self.partition.interior_cells
            self.interior_mesh = MeshGPU(
                coords,
                cdm_arr[ic],
                dm_arr[ic],
                num_dofs=n_loc_scalar,
                block_size=block_size,
                bc_dofs=local_bc_dofs,
                scalar_type=scalar_type,
                device_id=device_id,
            )

        self.boundary_mesh: MeshGPU | None = None
        if self.partition.boundary_cells.size > 0:
            bc = self.partition.boundary_cells
            self.boundary_mesh = MeshGPU(
                coords,
                cdm_arr[bc],
                dm_arr[bc],
                num_dofs=n_loc_scalar,
                block_size=block_size,
                bc_dofs=local_bc_dofs,
                scalar_type=scalar_type,
                device_id=device_id,
            )

        ref_mesh = self.interior_mesh if self.interior_mesh is not None else self.boundary_mesh
        if ref_mesh is None:
            raise ValueError("Rank has zero local cells.")
        self._device = ref_mesh.device
        self._petsc_stream = get_petsc_stream()
        self._interior_stream = self._device.create_stream()

        # Owned BC mask & helper kernels
        self._owned_bc_mask: Any | None = None
        if owned_bc_dofs is not None and len(owned_bc_dofs) > 0:
            mask = np.zeros(self.num_owned_dofs, dtype=np.uint8)
            mask[np.asarray(owned_bc_dofs, dtype=np.int64)] = 1
            self._owned_bc_mask = to_device(mask, device=self._device, stream=self._petsc_stream)

        ctype = "float" if scalar_type == "float32" else "double"
        bc_src = _OWNED_BC_KERNEL.format(ctype=ctype)
        self._bc_id_ker = compile_cuda_kernel(
            bc_src,
            "cufc_dist_bc_identity",
            device_id=device_id,
            block_size=256,
            warn_on_spills=False,
        )
        self._bc_diag_ker = compile_cuda_kernel(
            bc_src,
            "cufc_dist_bc_diag_ones",
            device_id=device_id,
            block_size=256,
            warn_on_spills=False,
        )

        self._constants_buf: Any | None = None
        if constants is not None:
            arr = np.asarray(constants, dtype=ref_mesh.dtype)
            self._constants_buf = to_device(arr, device=self._device, stream=self._petsc_stream)

        # Persistent global <-> local PETSc VecScatter (VECCUDA <-> VECSEQCUDA)
        g_idx = np.asarray(global_dof_indices, dtype=PETSc.IntType)
        if block_size > 1:
            g_expanded = np.empty(len(g_idx) * block_size, dtype=PETSc.IntType)
            for comp in range(block_size):
                g_expanded[comp::block_size] = g_idx * block_size + comp
            g_idx = g_expanded

        self._x_template = create_cuda_vec(
            self.num_owned_dofs, global_size=None, comm=comm, block_size=block_size
        )
        self._x_local = create_cuda_vec(
            self.num_local_dofs, comm=PETSc.COMM_SELF, block_size=block_size
        )
        self._y_local = create_cuda_vec(
            self.num_local_dofs, comm=PETSc.COMM_SELF, block_size=block_size
        )

        is_from = PETSc.IS().createGeneral(g_idx, comm=PETSc.COMM_SELF)
        is_to = PETSc.IS().createStride(self.num_local_dofs, 0, 1, comm=PETSc.COMM_SELF)
        self._scatter = PETSc.Scatter().create(self._x_template, is_from, self._x_local, is_to)
        is_from.destroy()
        is_to.destroy()

        # Build distributed PETSc MATPYTHON (VECCUDA)
        n_owned = self.num_owned_dofs
        self._ctx = _DistributedMatContext(self)
        self._mat = PETSc.Mat().createPython(((n_owned, None), (n_owned, None)), comm=comm)
        self._mat.setPythonContext(self._ctx)
        self._mat.setVecType(PETSc.Vec.Type.CUDA)
        self._mat.setUp()
        self._destroyed = False

    @property
    def mat(self) -> Any:
        return self._mat

    def create_vecs(self) -> tuple[Any, Any]:
        return self._x_template.duplicate(), self._x_template.duplicate()

    def _mult(self, x: Any, y: Any) -> None:
        PETSc = _import_petsc()
        # 1. Record event on PETSc stream so the non-blocking interior stream waits for
        #    prior PETSc operations on x and y_local before touching them (no host sync).
        ev_start = self._petsc_stream.record() if self.interior_mesh is not None else None

        # 2. Start non-blocking MPI ghost update x -> x_local
        self._scatter.begin(
            x, self._x_local, PETSc.InsertMode.INSERT_VALUES, PETSc.ScatterMode.FORWARD
        )

        # 3. Concurrently evaluate interior cells (reads owned x directly, writes y_local)
        ev_int = None
        if self.interior_mesh is not None:
            assert ev_start is not None
            self._interior_stream.wait(ev_start)
            ev_start.close()
            with petsc_vec_buffer(x, "r") as d_x_owned, petsc_vec_buffer(
                self._y_local, "w"
            ) as d_y_loc:
                self.action_op.apply_device(
                    self.interior_mesh,
                    d_x_owned,
                    d_y_loc,
                    stream=self._interior_stream,
                    constants_buffer=self._constants_buf,
                    zero_output=True,
                    apply_bc_identity=False,
                )
                ev_int = self._interior_stream.record()
        else:
            self._y_local.zeroEntries()

        # 3. Finish forward ghost update
        self._scatter.end(
            x, self._x_local, PETSc.InsertMode.INSERT_VALUES, PETSc.ScatterMode.FORWARD
        )

        # 4. Wait for interior cells on GPU stream (no host sync!) and launch boundary cells
        if ev_int is not None:
            self._petsc_stream.wait(ev_int)
            ev_int.close()

        if self.boundary_mesh is not None:
            with petsc_vec_buffer(self._x_local, "r") as d_x_loc, petsc_vec_buffer(
                self._y_local, "rw"
            ) as d_y_loc:
                self.action_op.apply_device(
                    self.boundary_mesh,
                    d_x_loc,
                    d_y_loc,
                    stream=self._petsc_stream,
                    constants_buffer=self._constants_buf,
                    zero_output=False,
                    apply_bc_identity=False,
                )

        # 5. Reverse-scatter-add ghost contributions into owned PETSc vector y
        y.zeroEntries()
        self._scatter.scatter(
            self._y_local, y, PETSc.InsertMode.ADD_VALUES, PETSc.ScatterMode.REVERSE
        )

        # 6. Apply Dirichlet BC identity on owned BC DOFs
        if self._owned_bc_mask is not None:
            n = self.num_owned_dofs
            grid = (n + 255) // 256
            with petsc_vec_buffer(x, "r") as d_x, petsc_vec_buffer(y, "rw") as d_y:
                self._bc_id_ker.launch(
                    self._petsc_stream, grid, 256, np.int32(n), self._owned_bc_mask, d_x, d_y
                )

    def _get_diagonal(self, d: Any) -> None:
        PETSc = _import_petsc()
        self._y_local.zeroEntries()
        for sub_mesh in (self.interior_mesh, self.boundary_mesh):
            if sub_mesh is None:
                continue
            with petsc_vec_buffer(self._y_local, "rw") as d_loc:
                self.diag_op.apply_device(
                    sub_mesh,
                    None,
                    d_loc,
                    stream=self._petsc_stream,
                    constants_buffer=self._constants_buf,
                    zero_output=False,
                    apply_bc_identity=False,
                )
        d.zeroEntries()
        self._scatter.scatter(
            self._y_local, d, PETSc.InsertMode.ADD_VALUES, PETSc.ScatterMode.REVERSE
        )
        if self._owned_bc_mask is not None:
            n = self.num_owned_dofs
            grid = (n + 255) // 256
            with petsc_vec_buffer(d, "rw") as d_owned:
                self._bc_diag_ker.launch(
                    self._petsc_stream, grid, 256, np.int32(n), self._owned_bc_mask, d_owned
                )

    def destroy(self) -> None:
        if self._destroyed:
            return
        self._mat.destroy()
        self._scatter.destroy()
        self._x_template.destroy()
        self._x_local.destroy()
        self._y_local.destroy()
        if self._owned_bc_mask is not None:
            self._owned_bc_mask.close()
        if self._constants_buf is not None:
            self._constants_buf.close()
        if self.interior_mesh is not None:
            self.interior_mesh.close()
        if self.boundary_mesh is not None:
            self.boundary_mesh.close()
        self._interior_stream.close()
        self._destroyed = True

    def __enter__(self) -> DistributedCufcMatShell:
        return self

    def __exit__(self, *_: object) -> None:
        self.destroy()
