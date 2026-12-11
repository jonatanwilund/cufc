"""GPU-resident mesh geometry, layout-matched DOF maps, and Dirichlet BC masks."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from cufc.codegen.cuda_emitter import ScalarTypeName
from cufc.jit.introspection import _import_cuda_core
from cufc.jit.nvrtc_backend import to_device
from cufc.optimize.strategy import DofmapLayout


def _numpy_scalar_dtype(scalar_type: ScalarTypeName) -> np.dtype[Any]:
    return np.dtype(np.float32 if scalar_type == "float32" else np.float64)


class MeshGPU:
    """Device-resident mesh and DOF-map container for matrix-free CUDA kernels.

    Stores vertex coordinates, coordinate connectivity, test/coefficient DOF maps (lazily
    formatted in either AoS or SoA to guarantee coalesced GPU loads), and an optional
    per-DOF Dirichlet boundary-condition mask.
    """

    def __init__(
        self,
        coords: npt.NDArray[Any],
        coord_dofmap: npt.NDArray[np.integer[Any]],
        test_dofmap: npt.NDArray[np.integer[Any]],
        *,
        num_dofs: int | None = None,
        block_size: int = 1,
        bc_dofs: npt.NDArray[np.integer[Any]] | None = None,
        scalar_type: ScalarTypeName = "float64",
        device_id: int = 0,
    ) -> None:
        cc = _import_cuda_core()
        self.device_id = device_id
        self.device: Any = cc.Device(device_id)
        self.device.set_current()
        self.stream: Any = self.device.create_stream()

        self.scalar_type: ScalarTypeName = scalar_type
        self.dtype = _numpy_scalar_dtype(scalar_type)
        self.block_size = block_size

        coords_arr = np.ascontiguousarray(coords, dtype=self.dtype)
        if coords_arr.ndim != 2:
            raise ValueError(
                f"coords must be 2D (num_vertices, gdim), got shape {coords_arr.shape}."
            )
        coord_dm = np.ascontiguousarray(coord_dofmap, dtype=np.int32)
        test_dm = np.ascontiguousarray(test_dofmap, dtype=np.int32)
        if coord_dm.ndim != 2 or test_dm.ndim != 2:
            raise ValueError("coord_dofmap and test_dofmap must be 2D (num_cells, ndofs_per_cell).")
        if coord_dm.shape[0] != test_dm.shape[0]:
            raise ValueError(
                f"Cell count mismatch: coord_dofmap has {coord_dm.shape[0]}, "
                f"test_dofmap has {test_dm.shape[0]}."
            )

        self.num_cells = int(test_dm.shape[0])
        self.gdim = int(coords_arr.shape[1])
        self.num_scalar_dofs = (
            int(num_dofs) if num_dofs is not None else int(test_dm.max()) + 1
        )
        self.total_dofs = self.num_scalar_dofs * self.block_size

        self._host_coord_dofmap = coord_dm
        self._host_test_dofmap = test_dm
        self._host_coeff_dofmaps: dict[int, npt.NDArray[np.int32]] = {}

        self.d_coords: Any = to_device(coords_arr, device=self.device, stream=self.stream)
        self._d_coord_dofmaps: dict[DofmapLayout, Any] = {}
        self._d_test_dofmaps: dict[DofmapLayout, Any] = {}
        self._d_coeff_dofmaps: dict[tuple[int, DofmapLayout], Any] = {}

        # Optional exterior (ds) and interior (dS) facet entity lists on GPU
        self._host_coords = coords_arr
        self._host_exterior_facets: npt.NDArray[np.int32] | None = None
        self._host_interior_facets: npt.NDArray[np.int32] | None = None
        self.num_exterior_facets: int = 0
        self.num_interior_facets: int = 0
        self.d_exterior_facets: Any | None = None
        self.d_interior_facets: Any | None = None
        self._d_interior_qmaps: dict[int, Any] = {}

        self.d_bc_mask: Any | None = None
        if bc_dofs is not None and len(bc_dofs) > 0:
            mask = np.zeros(self.total_dofs, dtype=np.uint8)
            mask[np.asarray(bc_dofs, dtype=np.int64)] = 1
            self.d_bc_mask = to_device(mask, device=self.device, stream=self.stream)

        self.stream.sync()
        self._closed = False

    def register_coeff_dofmap(
        self,
        coeff_index: int,
        dofmap: npt.NDArray[np.integer[Any]],
    ) -> None:
        """Register a custom DOF map for a coefficient living on a different function space."""
        dm = np.ascontiguousarray(dofmap, dtype=np.int32)
        if dm.ndim != 2 or dm.shape[0] != self.num_cells:
            raise ValueError(
                f"Coefficient {coeff_index} dofmap must have shape ({self.num_cells}, ndofs), "
                f"got {dm.shape}."
            )
        self._host_coeff_dofmaps[coeff_index] = dm
        for layout in (DofmapLayout.AOS, DofmapLayout.SOA):
            buf = self._d_coeff_dofmaps.pop((coeff_index, layout), None)
            if buf is not None:
                buf.close()

    def _upload_dofmap(self, dm_aos: npt.NDArray[np.int32], layout: DofmapLayout) -> Any:
        arr = dm_aos if layout == DofmapLayout.AOS else np.ascontiguousarray(dm_aos.T)
        buf = to_device(arr, device=self.device, stream=self.stream)
        self.stream.sync()
        return buf

    def get_coord_dofmap(self, layout: DofmapLayout) -> Any:
        """Return device buffer for ``coord_dofmap`` in the requested ``DofmapLayout``."""
        if layout not in self._d_coord_dofmaps:
            self._d_coord_dofmaps[layout] = self._upload_dofmap(self._host_coord_dofmap, layout)
        return self._d_coord_dofmaps[layout]

    def get_test_dofmap(self, layout: DofmapLayout) -> Any:
        """Return device buffer for ``test_dofmap`` in the requested ``DofmapLayout``."""
        if layout not in self._d_test_dofmaps:
            self._d_test_dofmaps[layout] = self._upload_dofmap(self._host_test_dofmap, layout)
        return self._d_test_dofmaps[layout]

    def get_coeff_dofmap(self, coeff_index: int, layout: DofmapLayout) -> Any:
        """Return device buffer for coefficient ``coeff_index`` (defaults to ``test_dofmap``)."""
        if coeff_index not in self._host_coeff_dofmaps:
            return self.get_test_dofmap(layout)
        key = (coeff_index, layout)
        if key not in self._d_coeff_dofmaps:
            self._d_coeff_dofmaps[key] = self._upload_dofmap(
                self._host_coeff_dofmaps[coeff_index], layout
            )
        return self._d_coeff_dofmaps[key]

    def set_exterior_facets(self, facets: npt.NDArray[np.integer[Any]]) -> None:
        """Upload exterior facet entities of shape ``(num_facets, 2)`` = ``(cell, local_facet)``."""
        arr = np.ascontiguousarray(facets, dtype=np.int32)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"Exterior facets must have shape (N, 2), got {arr.shape}.")
        if self.d_exterior_facets is not None:
            self.d_exterior_facets.close()
        self._host_exterior_facets = arr
        self.num_exterior_facets = int(arr.shape[0])
        self.d_exterior_facets = (
            to_device(arr, device=self.device, stream=self.stream)
            if self.num_exterior_facets > 0
            else None
        )
        self.stream.sync()

    def set_interior_facets(self, facets: npt.NDArray[np.integer[Any]]) -> None:
        """Upload interior facet entities of shape ``(N, 4)`` = ``(cell_p, lf_p, cell_m, lf_m)``."""
        arr = np.ascontiguousarray(facets, dtype=np.int32)
        if arr.ndim != 2 or arr.shape[1] != 4:
            raise ValueError(f"Interior facets must have shape (N, 4), got {arr.shape}.")
        if self.d_interior_facets is not None:
            self.d_interior_facets.close()
        for qbuf in self._d_interior_qmaps.values():
            qbuf.close()
        self._d_interior_qmaps.clear()
        self._host_interior_facets = arr
        self.num_interior_facets = int(arr.shape[0])
        self.d_interior_facets = (
            to_device(arr, device=self.device, stream=self.stream)
            if self.num_interior_facets > 0
            else None
        )
        self.stream.sync()

    def get_interior_facet_qmap(self, facet_coord_table: Any) -> Any:
        """Return (and cache) GPU ``q_map_minus`` aligning '-' qpoints to '+' physical points."""
        n_qf = int(facet_coord_table.values.shape[1])
        if n_qf in self._d_interior_qmaps:
            return self._d_interior_qmaps[n_qf]
        if self._host_interior_facets is None or self.num_interior_facets == 0:
            raise ValueError(
                "No interior facets registered on MeshGPU; call set_interior_facets()."
            )

        phi = facet_coord_table.values  # (n_facets, n_qf, n_coord)
        qmap = np.empty((self.num_interior_facets, n_qf), dtype=np.int32)
        coords64 = np.asarray(self._host_coords, dtype=np.float64)
        for fid in range(self.num_interior_facets):
            cp, lfp, cm, lfm = self._host_interior_facets[fid]
            xp = phi[lfp] @ coords64[self._host_coord_dofmap[cp]]  # (n_qf, gdim)
            xm = phi[lfm] @ coords64[self._host_coord_dofmap[cm]]  # (n_qf, gdim)
            # Match each '+' physical quadrature point to its nearest '-' physical point
            dists = np.linalg.norm(xp[:, None, :] - xm[None, :, :], axis=-1)
            qmap[fid] = np.argmin(dists, axis=1).astype(np.int32)

        buf = to_device(qmap, device=self.device, stream=self.stream)
        self.stream.sync()
        self._d_interior_qmaps[n_qf] = buf
        return buf

    def close(self) -> None:
        """Release all device buffers owned by this ``MeshGPU``."""
        if self._closed:
            return
        self.d_coords.close()
        if self.d_bc_mask is not None:
            self.d_bc_mask.close()
        if self.d_exterior_facets is not None:
            self.d_exterior_facets.close()
        if self.d_interior_facets is not None:
            self.d_interior_facets.close()
        for qbuf in self._d_interior_qmaps.values():
            qbuf.close()
        for buf in self._d_coord_dofmaps.values():
            buf.close()
        for buf in self._d_test_dofmaps.values():
            buf.close()
        for buf in self._d_coeff_dofmaps.values():
            buf.close()
        self.stream.close()
        self._closed = True

    def __enter__(self) -> MeshGPU:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
