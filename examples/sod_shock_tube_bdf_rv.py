"""2D Compressible Euler Sod Shock-Tube with GPU PETSc TS + Residual-Based Artificial Viscosity.

Solves Part III (Problem 3.2 & Optional Problem 3.5) of the Applied CFD project on
Omega = (0, 1) x (0, 0.2) 100% on the GPU using cufc + PETSc matrix-free TS (CufcTSProblem):

    dU/dt + div(F(U)) = 0,   U = (rho, rho*u, rho*v, E)^T,   gamma = 1.4

Features:
  - PETSc TS implicit time integration (`--ts bdf|beuler|cn|rosw|arkimex|dirk`, default BDF2)
    with CFL stepping (`--adapt none`) or PETSc adaptive error control (`--adapt basic`)
  - Weak boundary conditions (`--bc weak`, default: IBP + Lax-Friedrichs far-field & slip wall)
  - GPU-resident residual-based artificial viscosity eps_K = min(eps_K^L, eps_K^RV)
  - Zero per-step host-device field round-trips (dU/dt, CFL/positivity reductions, nodal fluxes,
    and cellwise RV indicator all execute on GPU)
  - Supports GPU Point-Block Jacobi (`--pc bjacobi`, 4x4 nodal blocks) or scalar Jacobi,
    BiCGSTAB / GMRES, Eisenstat-Walker (`--no-ew`), and fixed `--ksp-rtol`
  - Binary VTK XML (.pvd / .vtu) time-series export for ParaView

Example:
    uv run python examples/sod_shock_tube_bdf_rv.py --nx 200 --ny 40 --cfl 1.414 --ts bdf
"""

from __future__ import annotations

import argparse
import base64
import time
from pathlib import Path
from typing import Any, Literal

import basix.ufl
import numpy as np
import numpy.typing as npt
import ufl
from petsc4py import PETSc  # type: ignore[import-untyped]

from cufc import MeshGPU, compile_cuda_kernel, compile_form
from cufc.jit.nvrtc_backend import from_device, to_device
from cufc.petsc import CufcTSProblem
from cufc.petsc.vec_interop import get_petsc_stream, petsc_vec_buffer

GAMMA = 1.4


# ---------------------------------------------------------------------------
# GPU helper kernels: BDF history, nodal fluxes/reductions, cell RV viscosity
# ---------------------------------------------------------------------------

_GPU_SOD_HELPERS = """
__device__ __forceinline__ double atomicMaxDouble(double* addr, double val) {
    unsigned long long* addr_ull = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old = *addr_ull;
    unsigned long long assumed;
    do {
        assumed = old;
        if (__longlong_as_double(assumed) >= val) break;
        old = atomicCAS(addr_ull, assumed, __double_as_longlong(val));
    } while (assumed != old);
    return __longlong_as_double(old);
}

__device__ __forceinline__ double atomicMinDouble(double* addr, double val) {
    unsigned long long* addr_ull = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old = *addr_ull;
    unsigned long long assumed;
    do {
        assumed = old;
        if (__longlong_as_double(assumed) <= val) break;
        old = atomicCAS(addr_ull, assumed, __double_as_longlong(val));
    } while (assumed != old);
    return __longlong_as_double(old);
}

extern "C" __global__ void __launch_bounds__(256)
cufc_sod_update_dudt(
    int n_dofs,
    double inv_dt,
    const unsigned char* __restrict__ bc_mask,
    double* __restrict__ u_curr,
    double* __restrict__ u_prev,
    double* __restrict__ du_dt
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_dofs) {
        const double un = (bc_mask != nullptr && bc_mask[i]) ? 0.0 : u_curr[i];
        u_curr[i] = un;
        du_dt[i] = (un - u_prev[i]) * inv_dt;
        u_prev[i] = un;
    }
}

// stats layout (16 doubles):
//   [0..3]  sum_U[0..3]
//   [4]     max_speed
//   [5]     min_rho
//   [6]     min_p
//   [7]     max_abs_rho
//   [8]     max_mom_mag
//   [9]     max_abs_E
//   [10..12] max_dev_rho, max_dev_mom, max_dev_E (written in pass 2)
//   [13]    rv_active_count (written in cell viscosity pass)
extern "C" __global__ void __launch_bounds__(256)
cufc_sod_init_stats(double* __restrict__ stats) {
    if (threadIdx.x == 0) {
        for (int k = 0; k < 16; ++k) stats[k] = 0.0;
        stats[5] = 1e300;  // min_rho
        stats[6] = 1e300;  // min_p
    }
}

extern "C" __global__ void __launch_bounds__(256)
cufc_sod_nodal_pass1(
    int n_nodes,
    double gamma,
    const double* __restrict__ U,
    double* __restrict__ Fx,
    double* __restrict__ Fy,
    double* __restrict__ speed,
    double* __restrict__ stats
) {
    __shared__ double s_sum0[256], s_sum1[256], s_sum2[256], s_sum3[256];
    __shared__ double s_mspd[256], s_mrho[256], s_mp[256];
    __shared__ double s_arho[256], s_amom[256], s_aE[256];

    const int tid = threadIdx.x;
    const int i = blockIdx.x * blockDim.x + tid;

    double u0 = 0.0, u1 = 0.0, u2 = 0.0, u3 = 0.0;
    double spd = 0.0, mrho = 1e300, mp = 1e300, arho = 0.0, amom = 0.0, aE = 0.0;

    if (i < n_nodes) {
        const int base = i * 4;
        u0 = U[base + 0];
        u1 = U[base + 1];
        u2 = U[base + 2];
        u3 = U[base + 3];
        const double inv_rho = 1.0 / u0;
        const double vx = u1 * inv_rho;
        const double vy = u2 * inv_rho;
        const double p = (gamma - 1.0) * (u3 - 0.5 * (u1 * vx + u2 * vy));
        const double c2 = gamma * p * inv_rho;
        const double c = sqrt(c2 > 1e-16 ? c2 : 1e-16);
        spd = sqrt(vx * vx + vy * vy) + c;

        speed[i] = spd;
        Fx[base + 0] = u1;
        Fx[base + 1] = u1 * vx + p;
        Fx[base + 2] = u2 * vx;
        Fx[base + 3] = (u3 + p) * vx;
        Fy[base + 0] = u2;
        Fy[base + 1] = u1 * vy;
        Fy[base + 2] = u2 * vy + p;
        Fy[base + 3] = (u3 + p) * vy;

        mrho = u0;
        mp = p;
        arho = fabs(u0);
        amom = sqrt(u1 * u1 + u2 * u2);
        aE = fabs(u3);
    }

    s_sum0[tid] = u0; s_sum1[tid] = u1; s_sum2[tid] = u2; s_sum3[tid] = u3;
    s_mspd[tid] = spd; s_mrho[tid] = mrho; s_mp[tid] = mp;
    s_arho[tid] = arho; s_amom[tid] = amom; s_aE[tid] = aE;
    __syncthreads();

    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            s_sum0[tid] += s_sum0[tid + off];
            s_sum1[tid] += s_sum1[tid + off];
            s_sum2[tid] += s_sum2[tid + off];
            s_sum3[tid] += s_sum3[tid + off];
            if (s_mspd[tid + off] > s_mspd[tid]) s_mspd[tid] = s_mspd[tid + off];
            if (s_mrho[tid + off] < s_mrho[tid]) s_mrho[tid] = s_mrho[tid + off];
            if (s_mp[tid + off] < s_mp[tid]) s_mp[tid] = s_mp[tid + off];
            if (s_arho[tid + off] > s_arho[tid]) s_arho[tid] = s_arho[tid + off];
            if (s_amom[tid + off] > s_amom[tid]) s_amom[tid] = s_amom[tid + off];
            if (s_aE[tid + off] > s_aE[tid]) s_aE[tid] = s_aE[tid + off];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(&stats[0], s_sum0[0]);
        atomicAdd(&stats[1], s_sum1[0]);
        atomicAdd(&stats[2], s_sum2[0]);
        atomicAdd(&stats[3], s_sum3[0]);
        atomicMaxDouble(&stats[4], s_mspd[0]);
        atomicMinDouble(&stats[5], s_mrho[0]);
        atomicMinDouble(&stats[6], s_mp[0]);
        atomicMaxDouble(&stats[7], s_arho[0]);
        atomicMaxDouble(&stats[8], s_amom[0]);
        atomicMaxDouble(&stats[9], s_aE[0]);
    }
}

extern "C" __global__ void __launch_bounds__(256)
cufc_sod_nodal_pass2(
    int n_nodes,
    const double* __restrict__ U,
    double* __restrict__ stats
) {
    __shared__ double s_dr[256], s_dm[256], s_dE[256];
    const int tid = threadIdx.x;
    const int i = blockIdx.x * blockDim.x + tid;

    double dr = 0.0, dm = 0.0, dE = 0.0;
    if (i < n_nodes) {
        const double inv_n = 1.0 / static_cast<double>(n_nodes);
        const double m0 = stats[0] * inv_n;
        const double m1 = stats[1] * inv_n;
        const double m2 = stats[2] * inv_n;
        const double m3 = stats[3] * inv_n;
        const int base = i * 4;
        dr = fabs(U[base + 0] - m0);
        const double dmx = U[base + 1] - m1;
        const double dmy = U[base + 2] - m2;
        dm = sqrt(dmx * dmx + dmy * dmy);
        dE = fabs(U[base + 3] - m3);
    }
    s_dr[tid] = dr; s_dm[tid] = dm; s_dE[tid] = dE;
    __syncthreads();

    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            if (s_dr[tid + off] > s_dr[tid]) s_dr[tid] = s_dr[tid + off];
            if (s_dm[tid + off] > s_dm[tid]) s_dm[tid] = s_dm[tid + off];
            if (s_dE[tid + off] > s_dE[tid]) s_dE[tid] = s_dE[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicMaxDouble(&stats[10], s_dr[0]);
        atomicMaxDouble(&stats[11], s_dm[0]);
        atomicMaxDouble(&stats[12], s_dE[0]);
    }
}

extern "C" __global__ void __launch_bounds__(256)
cufc_sod_cell_viscosity(
    int n_cells,
    int nv,
    int use_rv,
    double c_visc,
    double c_rv,
    const int* __restrict__ cells,
    const double* __restrict__ h_k,
    const double* __restrict__ grad_phi,
    const double* __restrict__ speed,
    const double* __restrict__ Fx,
    const double* __restrict__ Fy,
    const double* __restrict__ du_dt,
    const double* __restrict__ stats,
    double* __restrict__ eps,
    double* __restrict__ eps_low,
    double* __restrict__ eps_rv,
    double* __restrict__ stats_out
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_cells) return;

    double lam = 0.0;
    for (int v = 0; v < nv; ++v) {
        const double sv = speed[cells[c * nv + v]];
        if (sv > lam) lam = sv;
    }
    const double hk = h_k[c];
    const double elow = c_visc * hk * lam;
    eps_low[c] = elow;

    if (!use_rv) {
        eps_rv[c] = elow;
        eps[c] = elow;
        return;
    }

    const double floor_rho = 1e-8 * (stats[7] > 1.0 ? stats[7] : 1.0);
    const double floor_mom = 1e-8 * (stats[8] > 1.0 ? stats[8] : 1.0);
    const double floor_E = 1e-8 * (stats[9] > 1.0 ? stats[9] : 1.0);
    const double norm_c[4] = {
        stats[10] > floor_rho ? stats[10] : floor_rho,
        stats[11] > floor_mom ? stats[11] : floor_mom,
        stats[11] > floor_mom ? stats[11] : floor_mom,
        stats[12] > floor_E ? stats[12] : floor_E
    };

    const double inv_nv = 1.0 / static_cast<double>(nv);
    double max_scaled = 0.0;
    for (int comp = 0; comp < 4; ++comp) {
        double dt_mean = 0.0;
        double div_f = 0.0;
        for (int v = 0; v < nv; ++v) {
            const int node = cells[c * nv + v];
            const int idx4 = node * 4 + comp;
            dt_mean += du_dt[idx4];
            const int gidx = (c * nv + v) * 2;
            div_f = fma(Fx[idx4], grad_phi[gidx + 0], div_f);
            div_f = fma(Fy[idx4], grad_phi[gidx + 1], div_f);
        }
        const double res = fabs(dt_mean * inv_nv + div_f) / norm_c[comp];
        if (res > max_scaled) max_scaled = res;
    }

    const double erv = c_rv * hk * hk * max_scaled;
    eps_rv[c] = erv;
    eps[c] = (erv < elow) ? erv : elow;
    if (erv < elow) {
        atomicAdd(&stats_out[13], 1.0);
    }
}
""".lstrip()


# ---------------------------------------------------------------------------
# Mesh generation on Omega = (0, Lx) x (0, Ly)
# ---------------------------------------------------------------------------


def build_rectangle_mesh(
    nx: int,
    ny: int,
    *,
    lx: float = 1.0,
    ly: float = 0.2,
    cell_type: Literal["triangle", "quadrilateral"] = "triangle",
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int32]]:
    """Build a structured 2D mesh on (0, lx) x (0, ly) with Basix vertex ordering."""
    xs = np.linspace(0.0, lx, nx + 1)
    ys = np.linspace(0.0, ly, ny + 1)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    coords = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float64)

    cells: list[list[int]] = []
    for i in range(nx):
        for j in range(ny):
            v00 = i * (ny + 1) + j
            v10 = (i + 1) * (ny + 1) + j
            v01 = i * (ny + 1) + (j + 1)
            v11 = (i + 1) * (ny + 1) + (j + 1)
            if cell_type == "triangle":
                if (i + j) % 2 == 0:
                    cells.append([v00, v10, v11])
                    cells.append([v00, v11, v01])
                else:
                    cells.append([v00, v10, v01])
                    cells.append([v10, v11, v01])
            else:
                cells.append([v00, v10, v01, v11])

    return coords, np.array(cells, dtype=np.int32)


def precompute_cell_geometry(
    coords: npt.NDArray[np.float64],
    cells: npt.NDArray[np.int32],
    cell_type: Literal["triangle", "quadrilateral"],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return cell mesh sizes ``h_K`` (nc,) and centroid basis gradients ``grad_phi``."""
    X = coords[cells]  # (nc, nv, 2)
    if cell_type == "triangle":
        x0, x1, x2 = X[:, 0], X[:, 1], X[:, 2]
        e1 = x1 - x0
        e2 = x2 - x0
        det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        area = 0.5 * np.abs(det)
        h_k = np.sqrt(2.0 * area)
        inv_det = 1.0 / det
        g1 = np.column_stack([e2[:, 1] * inv_det, -e2[:, 0] * inv_det])
        g2 = np.column_stack([-e1[:, 1] * inv_det, e1[:, 0] * inv_det])
        g0 = -(g1 + g2)
        grad_phi = np.stack([g0, g1, g2], axis=1)
    else:
        dphi_ref = np.array(
            [[-0.5, -0.5], [0.5, -0.5], [-0.5, 0.5], [0.5, 0.5]],
            dtype=np.float64,
        )
        J = np.einsum("cvr,va->cra", X, dphi_ref)
        det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
        h_k = np.sqrt(np.abs(det))
        inv_det = 1.0 / det
        J_inv = np.empty_like(J)
        J_inv[:, 0, 0] = J[:, 1, 1] * inv_det
        J_inv[:, 0, 1] = -J[:, 0, 1] * inv_det
        J_inv[:, 1, 0] = -J[:, 1, 0] * inv_det
        J_inv[:, 1, 1] = J[:, 0, 0] * inv_det
        grad_phi = np.einsum("va,car->cvr", dphi_ref, J_inv)

    return np.ascontiguousarray(h_k, dtype=np.float64), np.ascontiguousarray(
        grad_phi, dtype=np.float64
    )


def extract_exterior_facets(
    cells: npt.NDArray[np.int32],
    cell_type: Literal["triangle", "quadrilateral"],
) -> npt.NDArray[np.int32]:
    """Return all exterior boundary facets ``(cell_idx, local_facet_id)`` of a 2D mesh."""
    if cell_type == "triangle":
        fverts = ((1, 2), (0, 2), (0, 1))
    else:
        fverts = ((0, 1), (0, 2), (1, 3), (2, 3))

    edge_map: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for c_idx in range(cells.shape[0]):
        for f_id, (v0, v1) in enumerate(fverts):
            a, b = int(cells[c_idx, v0]), int(cells[c_idx, v1])
            key = (a, b) if a < b else (b, a)
            edge_map.setdefault(key, []).append((c_idx, f_id))

    ext = [owners[0] for owners in edge_map.values() if len(owners) == 1]
    return np.array(ext, dtype=np.int32).reshape(-1, 2)


# ---------------------------------------------------------------------------
# Euler thermodynamics (host helpers for IC, VTU export & exact verification)
# ---------------------------------------------------------------------------


def prim_to_cons(
    rho: npt.NDArray[np.float64],
    u: npt.NDArray[np.float64],
    v: npt.NDArray[np.float64],
    p: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    mx = rho * u
    my = rho * v
    E = p / (GAMMA - 1.0) + 0.5 * rho * (u * u + v * v)
    return np.column_stack([rho, mx, my, E]).astype(np.float64)


def cons_to_prim(
    U: npt.NDArray[np.float64],
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    """Convert conservative ``U (n, 4)`` to ``(rho, u, v, p, c)``."""
    rho = U[:, 0]
    u = U[:, 1] / rho
    v = U[:, 2] / rho
    p = (GAMMA - 1.0) * (U[:, 3] - 0.5 * (U[:, 1] * u + U[:, 2] * v))
    c = np.sqrt(np.maximum(GAMMA * p / rho, 1e-16))
    return rho, u, v, p, c


# ---------------------------------------------------------------------------
# ParaView VTK XML (.vtu + .pvd) writer (zero external dependencies)
# ---------------------------------------------------------------------------


def _b64_vtk_block(arr: npt.NDArray[np.generic]) -> str:
    raw = np.ascontiguousarray(arr).tobytes()
    header = np.uint32(len(raw)).tobytes()
    return base64.b64encode(header + raw).decode("ascii")


def write_vtu(
    path: Path,
    coords: npt.NDArray[np.float64],
    cells: npt.NDArray[np.int32],
    cell_type: Literal["triangle", "quadrilateral"],
    U: npt.NDArray[np.float64],
    eps: npt.NDArray[np.float64],
    eps_low: npt.NDArray[np.float64],
    eps_rv: npt.NDArray[np.float64],
) -> None:
    """Write a binary base64 VTK XML UnstructuredGrid (.vtu) snapshot for ParaView."""
    n_pts = coords.shape[0]
    n_cells, nv = cells.shape

    pts_3d = np.zeros((n_pts, 3), dtype=np.float64)
    pts_3d[:, :2] = coords

    if cell_type == "triangle":
        conn = cells.astype(np.int32)
        vtk_type_id = 5  # VTK_TRIANGLE
    else:
        conn = cells[:, [0, 1, 3, 2]].astype(np.int32)
        vtk_type_id = 9  # VTK_QUAD

    offsets = (np.arange(1, n_cells + 1, dtype=np.int32) * nv).astype(np.int32)
    types = np.full(n_cells, vtk_type_id, dtype=np.uint8)

    rho, u, v, p, c = cons_to_prim(U)
    mach = np.sqrt(u * u + v * v) / c
    vel_3d = np.column_stack([u, v, np.zeros_like(u)]).astype(np.float64)
    mom_3d = np.column_stack([U[:, 1], U[:, 2], np.zeros_like(u)]).astype(np.float64)
    energy = U[:, 3].astype(np.float64)

    def _da(dtype: str, name: str | None, arr: npt.NDArray[np.generic], ncomp: int = 1) -> str:
        name_attr = f' Name="{name}"' if name is not None else ""
        comp_attr = f' NumberOfComponents="{ncomp}"' if ncomp > 1 else ""
        return (
            f'<DataArray type="{dtype}"{name_attr}{comp_attr} format="binary">'
            f"{_b64_vtk_block(arr)}</DataArray>"
        )

    xml = f"""<?xml version="1.0"?>
<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">
  <UnstructuredGrid>
    <Piece NumberOfPoints="{n_pts}" NumberOfCells="{n_cells}">
      <PointData Scalars="density" Vectors="velocity">
        {_da("Float64", "density", rho)}
        {_da("Float64", "pressure", p)}
        {_da("Float64", "energy", energy)}
        {_da("Float64", "mach", mach)}
        {_da("Float64", "velocity", vel_3d, 3)}
        {_da("Float64", "momentum", mom_3d, 3)}
      </PointData>
      <CellData Scalars="epsilon">
        {_da("Float64", "epsilon", eps)}
        {_da("Float64", "epsilon_low", eps_low)}
        {_da("Float64", "epsilon_rv", eps_rv)}
      </CellData>
      <Points>
        {_da("Float64", None, pts_3d, 3)}
      </Points>
      <Cells>
        {_da("Int32", "connectivity", conn)}
        {_da("Int32", "offsets", offsets)}
        {_da("UInt8", "types", types)}
      </Cells>
    </Piece>
  </UnstructuredGrid>
</VTKFile>
"""
    path.write_text(xml)


def write_pvd(path: Path, entries: list[tuple[float, str]]) -> None:
    """Write a ParaView collection (.pvd) indexing all saved .vtu time snapshots."""
    datasets = "\n".join(
        f'    <DataSet timestep="{t:.8f}" group="" part="0" file="{fname}"/>'
        for t, fname in entries
    )
    xml = f"""<?xml version="1.0"?>
<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">
  <Collection>
{datasets}
  </Collection>
</VTKFile>
"""
    path.write_text(xml)


# ---------------------------------------------------------------------------
# Exact 1D Sod Riemann solution (for quantitative verification at T = 0.2)
# ---------------------------------------------------------------------------


def exact_sod_solution(
    x: npt.NDArray[np.float64],
    t: float,
    *,
    x0: float = 0.5,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return exact ``(rho, u, p)`` of the 1D Sod shock-tube problem at time ``t``."""
    rho_l, u_l, p_l = 1.0, 0.0, 1.0
    rho_r, u_r, p_r = 0.125, 0.0, 0.1
    c_l = np.sqrt(GAMMA * p_l / rho_l)
    c_r = np.sqrt(GAMMA * p_r / rho_r)
    g1 = (GAMMA - 1.0) / (2.0 * GAMMA)
    g2 = (GAMMA + 1.0) / (2.0 * GAMMA)

    p_star = 0.3
    for _ in range(50):
        f_l = (2.0 * c_l / (GAMMA - 1.0)) * ((p_star / p_l) ** g1 - 1.0)
        df_l = (1.0 / (rho_l * c_l)) * (p_star / p_l) ** (-g2)
        A_r = 2.0 / ((GAMMA + 1.0) * rho_r)
        B_r = ((GAMMA - 1.0) / (GAMMA + 1.0)) * p_r
        s_r = np.sqrt(A_r / (p_star + B_r))
        f_r = (p_star - p_r) * s_r
        df_r = s_r * (1.0 - 0.5 * (p_star - p_r) / (p_star + B_r))
        dp = -(f_l + f_r + u_r - u_l) / (df_l + df_r)
        p_star += dp
        if abs(dp) < 1e-13:
            break

    u_star = 0.5 * (u_l + u_r) + 0.5 * (
        (p_star - p_r) * np.sqrt((2.0 / ((GAMMA + 1.0) * rho_r)) / (p_star + B_r))
        - (2.0 * c_l / (GAMMA - 1.0)) * ((p_star / p_l) ** g1 - 1.0)
    )
    rho_star_l = rho_l * (p_star / p_l) ** (1.0 / GAMMA)
    rho_star_r = rho_r * (
        (p_star / p_r + (GAMMA - 1.0) / (GAMMA + 1.0))
        / (((GAMMA - 1.0) / (GAMMA + 1.0)) * (p_star / p_r) + 1.0)
    )
    c_star_l = c_l * (p_star / p_l) ** g1
    s_head = u_l - c_l
    s_tail = u_star - c_star_l
    s_shock = u_r + c_r * np.sqrt(g2 * (p_star / p_r) + g1)

    xi = (x - x0) / max(t, 1e-15)
    rho = np.empty_like(x)
    u = np.empty_like(x)
    p = np.empty_like(x)

    for i, s in enumerate(xi):
        if s <= s_head:
            rho[i], u[i], p[i] = rho_l, u_l, p_l
        elif s <= s_tail:
            u[i] = (2.0 / (GAMMA + 1.0)) * (c_l + 0.5 * (GAMMA - 1.0) * u_l + s)
            c_fan = (2.0 / (GAMMA + 1.0)) * (c_l + 0.5 * (GAMMA - 1.0) * (u_l - s))
            rho[i] = rho_l * (c_fan / c_l) ** (2.0 / (GAMMA - 1.0))
            p[i] = p_l * (c_fan / c_l) ** (2.0 * GAMMA / (GAMMA - 1.0))
        elif s <= u_star:
            rho[i], u[i], p[i] = rho_star_l, u_star, p_star
        elif s <= s_shock:
            rho[i], u[i], p[i] = rho_star_r, u_star, p_star
        else:
            rho[i], u[i], p[i] = rho_r, u_r, p_r

    return rho, u, p


# ---------------------------------------------------------------------------
# Main 100% GPU-Resident PETSc TS + Residual-Viscosity Driver
# ---------------------------------------------------------------------------


def run_sod_simulation(
    *,
    nx: int = 200,
    ny: int = 40,
    cell_type: Literal["triangle", "quadrilateral"] = "triangle",
    t_end: float = 0.2,
    cfl: float = 1.414,
    c_visc: float = 0.1,
    c_rv: float = 0.5,
    q_deg: int = 2,
    viscosity_mode: Literal["rv", "low"] = "rv",
    bc_mode: Literal["weak", "strong"] = "weak",
    ts_type: Literal["bdf", "beuler", "cn", "rosw", "arkimex", "dirk"] = "bdf",
    bdf_order: int = 2,
    adapt_type: Literal["none", "basic"] = "none",
    ksp_type: Literal["bcgs", "gmres"] = "bcgs",
    pc_type: Literal["mass-jacobi", "bjacobi", "jacobi"] = "mass-jacobi",
    snes_rtol: float = 1e-3,
    linesearch: Literal["basic", "bt"] = "basic",
    use_ew: bool = True,
    ksp_rtol: float | None = None,
    autotune: bool = False,
    save_every: int = 10,
    out_dir: Path = Path("output/sod_bdf_rv"),
) -> None:
    if save_every > 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        for old_vtu in out_dir.glob("sod_*.vtu"):
            old_vtu.unlink()

    coords, cells = build_rectangle_mesh(nx, ny, lx=1.0, ly=0.2, cell_type=cell_type)
    n_nodes = coords.shape[0]
    n_cells, nv = cells.shape
    n_dofs = n_nodes * 4
    h_k, grad_phi = precompute_cell_geometry(coords, cells, cell_type)
    h_min = float(np.min(h_k))

    # Boundary conditions:
    #   - 'weak': IBP volume flux + Lax-Friedrichs far-field flux on x=0,1 + weak slip-wall
    #     flux (0, p*nx, p*ny, 0)^T on y=0,0.2 (no strong bc_dofs; well-conditioned at any CFL!)
    #   - 'strong': strong divergence in volume + strong my=0 on y=0,0.2
    ext_facets = extract_exterior_facets(cells, cell_type) if bc_mode == "weak" else None
    if bc_mode == "strong":
        wall_nodes = np.where((coords[:, 1] < 1e-12) | (coords[:, 1] > 0.2 - 1e-12))[0]
        bc_dofs: npt.NDArray[np.int32] | None = (wall_nodes * 4 + 2).astype(np.int32)
    else:
        bc_dofs = None

    # Continuous-time UFL DAE residual F(t, U, U_dot; W) = 0 (time integration via PETSc TS!)
    el_mesh = basix.ufl.element("Lagrange", cell_type, 1, shape=(2,))
    el_u = basix.ufl.element("Lagrange", cell_type, 1, shape=(4,))
    el_eps = basix.ufl.element("DG", cell_type, 0)
    domain = ufl.Mesh(el_mesh)
    V_U = ufl.FunctionSpace(domain, el_u)
    V_eps = ufl.FunctionSpace(domain, el_eps)

    U = ufl.Coefficient(V_U)
    U_dot = ufl.Coefficient(V_U)
    eps_coeff = ufl.Coefficient(V_eps)
    W = ufl.TestFunction(V_U)

    def _euler_flux(q: ufl.Coefficient) -> ufl.tensors.ListTensor:
        rho_q, mx_q, my_q, E_q = q[0], q[1], q[2], q[3]
        u_q, v_q = mx_q / rho_q, my_q / rho_q
        p_q = (GAMMA - 1.0) * (E_q - 0.5 * (mx_q * mx_q + my_q * my_q) / rho_q)
        return ufl.as_matrix(
            [
                [mx_q, my_q],
                [mx_q * u_q + p_q, mx_q * v_q],
                [my_q * u_q, my_q * v_q + p_q],
                [(E_q + p_q) * u_q, (E_q + p_q) * v_q],
            ]
        )

    F_flux = _euler_flux(U)
    dx_q = ufl.dx(metadata={"quadrature_degree": q_deg})

    # Initial condition at t = 0
    x_c = coords[:, 0]
    rho0 = np.where(x_c < 0.5 - 1e-12, 1.0, np.where(x_c > 0.5 + 1e-12, 0.125, 0.5625))
    p0 = np.where(x_c < 0.5 - 1e-12, 1.0, np.where(x_c > 0.5 + 1e-12, 0.1, 0.55))
    U0 = prim_to_cons(rho0, np.zeros_like(rho0), np.zeros_like(rho0), p0)
    dg0_dofmap = np.arange(n_cells, dtype=np.int32)[:, None]

    coeff_arrays_init: dict[int | ufl.Coefficient, npt.NDArray[np.float64]] = {
        eps_coeff: np.zeros(n_cells, dtype=np.float64),
    }
    lam_bc_c: ufl.Constant | None = None
    init_constants: dict[ufl.Constant, float] | None = None
    if bc_mode == "weak":
        U_b = ufl.Coefficient(V_U)
        lam_bc_c = ufl.Constant(domain)
        n = ufl.FacetNormal(domain)
        F_b = _euler_flux(U_b)
        p_u = (GAMMA - 1.0) * (U[3] - 0.5 * (U[1] * U[1] + U[2] * U[2]) / U[0])
        Fn_wall = ufl.as_vector([0.0, p_u * n[0], p_u * n[1], 0.0])
        Fn_far = 0.5 * (F_flux * n + F_b * n) + 0.5 * lam_bc_c * (U - U_b)
        is_wall = ufl.gt(abs(n[1]), 0.5)
        Fn_bc = ufl.as_vector([ufl.conditional(is_wall, Fn_wall[k], Fn_far[k]) for k in range(4)])
        ds_q = ufl.ds(metadata={"quadrature_degree": q_deg})
        ifunction_form = (
            ufl.inner(U_dot, W)
            - ufl.inner(F_flux, ufl.grad(W))
            + eps_coeff * ufl.inner(ufl.grad(U), ufl.grad(W))
        ) * dx_q + ufl.inner(Fn_bc, W) * ds_q
        coeff_arrays_init[U_b] = U0.ravel()
        init_constants = {lam_bc_c: float(np.sqrt(GAMMA))}
    else:
        ifunction_form = (
            ufl.inner(U_dot, W)
            + ufl.inner(ufl.div(F_flux), W)
            + eps_coeff * ufl.inner(ufl.grad(U), ufl.grad(W))
        ) * dx_q

    ts_label = f"BDF{bdf_order}" if ts_type == "bdf" else ts_type.upper()
    eff_ew = use_ew and (ksp_rtol is None)
    tol_label = f"rtol={ksp_rtol:.0e}" if ksp_rtol is not None else ("EW" if eff_ew else "1e-6")
    print(
        f"Sod Shock-Tube (100% GPU PETSc TS={ts_label} + {viscosity_mode.upper()} | "
        f"BC={bc_mode.upper()} | {ksp_type.upper()} + {pc_type.upper()} + {tol_label}) | "
        f"{cell_type} {nx}x{ny} ({n_cells} cells, {n_nodes} nodes, {n_dofs} DOFs)"
    )

    t0_compile = time.perf_counter()
    with MeshGPU(coords, cells, cells, block_size=4, bc_dofs=bc_dofs) as mesh:
        if ext_facets is not None:
            mesh.set_exterior_facets(ext_facets)

        # Precompute consistent mass-matrix diagonal once when using shift*diag(M) PC
        md_np: npt.NDArray[np.float64] | None = None
        if pc_type == "mass-jacobi":
            dU_t = ufl.TrialFunction(V_U)
            op_md = compile_form(ufl.inner(dU_t, W) * dx_q, mode="diagonal", warn_on_spills=False)
            md_np = op_md.apply_numpy(mesh)

        # Rank-0 GPU scalar functionals for exact mass and total-energy conservation checks
        op_total_mass = compile_form(U[0] * dx_q, mode="scalar", warn_on_spills=False)
        op_total_energy = compile_form(U[3] * dx_q, mode="scalar", warn_on_spills=False)
        u_scalar_dm = {
            layout: mesh.get_test_dofmap(layout)
            for layout in {op_total_mass.dofmap_layout, op_total_energy.dofmap_layout}
        }

        with CufcTSProblem(
            ifunction_form,
            U,
            U_dot,
            mesh,
            coeff_arrays=coeff_arrays_init,
            coeff_dofmaps={eps_coeff: dg0_dofmap},
            constants=init_constants,
            ts_type=ts_type,
            bdf_order=bdf_order,
            adapt_type=adapt_type,
            warn_on_spills=False,
            autotune=autotune,
        ) as prob:
            ts = prob.ts
            snes = prob.snes
            snes.setType(PETSc.SNES.Type.NEWTONLS)
            snes.getLineSearch().setType(linesearch)
            snes.setTolerances(rtol=snes_rtol, atol=1e-11, max_it=20)
            if eff_ew:
                snes.setUseEW(True)
            ksp = prob.ksp
            ksp.setType(ksp_type)
            eff_rtol = ksp_rtol if ksp_rtol is not None else (1e-3 if eff_ew else 1e-6)
            ksp.setTolerances(rtol=eff_rtol, atol=1e-12, max_it=120)

            d_mass_vec: Any | None = None
            bj_pc: Any | None = None
            if pc_type == "mass-jacobi":
                assert md_np is not None
                d_mass_vec = prob.create_vec()
                d_mass_vec.setArray(md_np)
                cur_shift = [1.0]
                orig_upd = prob._update_ijacobian

                def _upd_with_shift(
                    ts_o: Any,
                    t_v: float,
                    u_v: Any,
                    ud_v: Any,
                    shift: float,
                    J: Any,
                    P: Any,
                ) -> None:
                    cur_shift[0] = float(shift)
                    orig_upd(ts_o, t_v, u_v, ud_v, shift, J, P)

                def _diag_mass(d_v: Any) -> None:
                    d_mass_vec.copy(d_v)
                    d_v.scale(cur_shift[0])

                prob._jac_diagonal = _diag_mass  # type: ignore[method-assign]
                ts.setIJacobian(_upd_with_shift, prob.jac_mat, prob.jac_mat)
                ksp.getPC().setType(PETSc.PC.Type.JACOBI)
            elif pc_type == "bjacobi":
                bj_pc = prob.attach_block_jacobi(ksp.getPC())
            else:
                ksp.getPC().setType(PETSc.PC.Type.JACOBI)
            if adapt_type != "none":
                ts.setTolerances(rtol=1e-4, atol=1e-6)

            # Compile lightweight GPU RV helper kernels
            ker_dudt = compile_cuda_kernel(
                _GPU_SOD_HELPERS, "cufc_sod_update_dudt", block_size=256, warn_on_spills=False
            )
            ker_init_st = compile_cuda_kernel(
                _GPU_SOD_HELPERS, "cufc_sod_init_stats", block_size=256, warn_on_spills=False
            )
            ker_pass1 = compile_cuda_kernel(
                _GPU_SOD_HELPERS, "cufc_sod_nodal_pass1", block_size=256, warn_on_spills=False
            )
            ker_pass2 = compile_cuda_kernel(
                _GPU_SOD_HELPERS, "cufc_sod_nodal_pass2", block_size=256, warn_on_spills=False
            )
            ker_visc = compile_cuda_kernel(
                _GPU_SOD_HELPERS, "cufc_sod_cell_viscosity", block_size=256, warn_on_spills=False
            )

            def _op_stat(op: Any) -> str:
                s = f"{op.compiled.stats.num_regs}r/{op.compiled.stats.local_size_bytes}B"
                if op.extra_operators:
                    es = op.extra_operators[0].compiled.stats
                    s += f"+ds:{es.num_regs}r/{es.local_size_bytes}B"
                return s

            dt_compile = time.perf_counter() - t0_compile
            bj_info = f", bdiag: {_op_stat(bj_pc.block_diag_op)}" if bj_pc is not None else ""
            print(
                f"Compiled GPU kernels in {dt_compile:.2f}s | "
                f"ifunc: {_op_stat(prob.ifunction_op)} ({prob.ifunction_op.plan.strategy.value}), "
                f"ijac: {_op_stat(prob.ijac_action_op)} "
                f"({prob.ijac_action_op.plan.strategy.value}), "
                f"diag: {_op_stat(prob.ijac_diag_op)}{bj_info}"
            )

            stream = get_petsc_stream()
            dev = mesh.device

            # Persistent GPU buffers (zero per-step allocations or host field copies!)
            d_cells = to_device(cells, device=dev, stream=stream)
            d_hk = to_device(h_k, device=dev, stream=stream)
            d_gphi = to_device(grad_phi, device=dev, stream=stream)
            d_Fx = dev.allocate(n_dofs * 8, stream=stream)
            d_Fy = dev.allocate(n_dofs * 8, stream=stream)
            d_speed = dev.allocate(n_nodes * 8, stream=stream)
            d_du_dt = dev.allocate(n_dofs * 8, stream=stream)
            d_eps_low = dev.allocate(n_cells * 8, stream=stream)
            d_eps_rv = dev.allocate(n_cells * 8, stream=stream)
            d_stats = dev.allocate(16 * 8, stream=stream)
            d_u_prev = to_device(U0.ravel(), device=dev, stream=stream)

            d_eps = prob.get_coefficient_buffer(eps_coeff)
            d_bc_mask: Any = mesh.d_bc_mask if mesh.d_bc_mask is not None else np.uint64(0)

            u_vec = prob.create_vec()
            u_vec.setArray(U0.ravel())

            grid_dofs = (n_dofs + 255) // 256
            grid_nodes = (n_nodes + 255) // 256
            grid_cells = (n_cells + 255) // 256

            def _gpu_compute_viscosities(
                vec: Any, use_rv: bool
            ) -> tuple[float, float, float, float]:
                """Run 100% GPU viscosity & CFL/positivity update; D2H only 16 scalars (128 B)."""
                hu = vec.getCUDAHandle("r")
                try:
                    u_ptr = np.uint64(int(hu))
                    ker_init_st.launch(stream, 1, 1, d_stats)
                    ker_pass1.launch(
                        stream,
                        grid_nodes,
                        256,
                        np.int32(n_nodes),
                        np.float64(GAMMA),
                        u_ptr,
                        d_Fx,
                        d_Fy,
                        d_speed,
                        d_stats,
                    )
                    if use_rv:
                        ker_pass2.launch(
                            stream, grid_nodes, 256, np.int32(n_nodes), u_ptr, d_stats
                        )
                    ker_visc.launch(
                        stream,
                        grid_cells,
                        256,
                        np.int32(n_cells),
                        np.int32(nv),
                        np.int32(1 if use_rv else 0),
                        np.float64(c_visc),
                        np.float64(c_rv),
                        d_cells,
                        d_hk,
                        d_gphi,
                        d_speed,
                        d_Fx,
                        d_Fy,
                        d_du_dt,
                        d_stats,
                        d_eps,
                        d_eps_low,
                        d_eps_rv,
                        d_stats,
                    )
                finally:
                    vec.restoreCUDAHandle(hu, "r")
                prob.jac_mat.stateIncrease()
                st = from_device(d_stats, (16,), np.float64, stream=stream)
                return float(st[4]), float(st[5]), float(st[6]), float(st[13]) / n_cells * 100.0

            pvd_entries: list[tuple[float, str]] = []
            state_box: dict[str, float | int] = {
                "t_prev": 0.0,
                "min_rho": 0.125,
                "min_p": 0.1,
                "frac_rv": 0.0,
                "prev_snes_its": 0,
                "prev_ksp_its": 0,
                "total_ksp_its": 0,
                "vtu_io_s": 0.0,
            }

            def _save_snapshot(step_idx: int, t_val: float, vec: Any) -> None:
                t_io0 = time.perf_counter()
                fname = f"sod_{step_idx:04d}.vtu"
                U_host = vec.getArray(readonly=True).reshape(n_nodes, 4).copy()
                eps_h = from_device(d_eps, (n_cells,), np.float64, stream=stream)
                elow_h = from_device(d_eps_low, (n_cells,), np.float64, stream=stream)
                erv_h = from_device(d_eps_rv, (n_cells,), np.float64, stream=stream)
                write_vtu(out_dir / fname, coords, cells, cell_type, U_host, eps_h, elow_h, erv_h)
                pvd_entries.append((t_val, fname))
                state_box["vtu_io_s"] = float(state_box["vtu_io_s"]) + (
                    time.perf_counter() - t_io0
                )

            def _pre_step(ts_obj: Any) -> None:
                step_num = ts_obj.getStepNumber()
                u_sol = ts_obj.getSolution()
                max_speed, min_rho, min_p, frac_rv = _gpu_compute_viscosities(
                    u_sol, use_rv=(step_num > 0 and viscosity_mode == "rv")
                )
                if min_rho <= 0.0 or min_p <= 0.0:
                    raise RuntimeError(
                        f"Positivity violated before step {step_num + 1}: "
                        f"min(rho)={min_rho}, min(p)={min_p}"
                    )
                state_box["min_rho"] = min_rho
                state_box["min_p"] = min_p
                state_box["frac_rv"] = frac_rv
                t_now = float(ts_obj.getTime())
                state_box["t_prev"] = t_now
                if adapt_type == "none":
                    dt_cfl = min(cfl * h_min / max_speed, max(t_end - t_now, 1e-12))
                    ts_obj.setTimeStep(dt_cfl)
                if lam_bc_c is not None:
                    prob.update_constants({lam_bc_c: max_speed})

            def _post_step(ts_obj: Any) -> None:
                t_now = float(ts_obj.getTime())
                dt_taken = max(t_now - float(state_box["t_prev"]), 1e-15)
                u_sol = ts_obj.getSolution()
                # Use read-only handle when no strong BC mask modifies u_sol; a "rw" handle
                # bumps u_sol's PETSc state, which triggers TSBDF_Restart on every step!
                hmode = "rw" if mesh.d_bc_mask is not None else "r"
                hu = u_sol.getCUDAHandle(hmode)
                try:
                    ker_dudt.launch(
                        stream,
                        grid_dofs,
                        256,
                        np.int32(n_dofs),
                        np.float64(1.0 / dt_taken),
                        d_bc_mask,
                        np.uint64(int(hu)),
                        d_u_prev,
                        d_du_dt,
                    )
                finally:
                    u_sol.restoreCUDAHandle(hu, hmode)
                state_box["total_ksp_its"] = int(ts_obj.getKSPIterations())

            def _monitor(ts_obj: Any, step_idx: int, t_val: float, vec: Any) -> None:
                if save_every <= 0:
                    return
                if step_idx == 0:
                    _gpu_compute_viscosities(vec, use_rv=False)
                    _save_snapshot(0, 0.0, vec)
                    return
                if step_idx % save_every == 0 or t_val >= t_end - 1e-12:
                    if t_val >= t_end - 1e-12:
                        _, min_rho, min_p, frac_rv = _gpu_compute_viscosities(
                            vec, use_rv=(viscosity_mode == "rv")
                        )
                        state_box["min_rho"] = min_rho
                        state_box["min_p"] = min_p
                        state_box["frac_rv"] = frac_rv
                    _save_snapshot(step_idx, t_val, vec)
                    cur_snes = int(ts_obj.getSNESIterations())
                    cur_ksp = int(ts_obj.getKSPIterations())
                    d_snes = cur_snes - int(state_box["prev_snes_its"])
                    d_ksp = cur_ksp - int(state_box["prev_ksp_its"])
                    state_box["prev_snes_its"] = cur_snes
                    state_box["prev_ksp_its"] = cur_ksp
                    dt_val = float(ts_obj.getTimeStep())
                    print(
                        f"  step={step_idx:4d}  t={t_val:.5f}  dt={dt_val:.2e}  "
                        f"SNES+={d_snes:2d} (KSP+={d_ksp:3d})  "
                        f"min(rho)={float(state_box['min_rho']):.4f}  "
                        f"min(p)={float(state_box['min_p']):.4f}  "
                        f"RV-active={float(state_box['frac_rv']):4.1f}%"
                    )

            ts.setPreStep(_pre_step)
            ts.setPostStep(_post_step)
            if save_every > 0:
                ts.setMonitor(_monitor)
            ts.setTime(0.0)
            ts.setMaxTime(t_end)
            ts.setTimeStep(cfl * h_min / float(np.sqrt(GAMMA)))

            stream.sync()
            with petsc_vec_buffer(u_vec, mode="r") as d_u0:
                mass0 = op_total_mass.scalar_numpy(
                    mesh, coeff_buffers={0: d_u0}, coeff_dofmaps={0: u_scalar_dm}
                )
                energy0 = op_total_energy.scalar_numpy(
                    mesh, coeff_buffers={0: d_u0}, coeff_dofmaps={0: u_scalar_dm}
                )

            t_solve_start = time.perf_counter()
            try:
                ts.solve(u_vec)
                reason = ts.getConvergedReason()
                if reason <= 0:
                    raise RuntimeError(
                        f"PETSc TS failed at step {ts.getStepNumber()} "
                        f"(t={ts.getTime():.5f}, reason={reason})"
                    )
                stream.sync()
                total_wall = time.perf_counter() - t_solve_start
                vtu_io_s = float(state_box["vtu_io_s"])
                elapsed = max(total_wall - vtu_io_s, 1e-9)
                t_curr = float(ts.getTime())
                steps_taken = int(ts.getStepNumber())
                total_newton_its = int(ts.getSNESIterations())
                total_ksp_its = int(ts.getKSPIterations())
                mdof_steps_s = (n_dofs * steps_taken) / (elapsed * 1e6)

                with petsc_vec_buffer(u_vec, mode="r") as d_uT:
                    massT = op_total_mass.scalar_numpy(
                        mesh, coeff_buffers={0: d_uT}, coeff_dofmaps={0: u_scalar_dm}
                    )
                    energyT = op_total_energy.scalar_numpy(
                        mesh, coeff_buffers={0: d_uT}, coeff_dofmaps={0: u_scalar_dm}
                    )
                rel_dm = abs(massT - mass0) / max(abs(mass0), 1e-30)
                rel_dE = abs(energyT - energy0) / max(abs(energy0), 1e-30)

                if save_every > 0:
                    pvd_path = out_dir / "sod.pvd"
                    write_pvd(pvd_path, pvd_entries)

                # Final quantitative check vs. exact 1D Sod Riemann solution along centerline y=0.1
                U_final = u_vec.getArray(readonly=True).reshape(n_nodes, 4).copy()
                mid_y = np.abs(coords[:, 1] - 0.1) < (0.2 / ny) * 0.6
                order = np.argsort(coords[mid_y, 0])
                x_line = coords[mid_y, 0][order]
                rho_num, u_num, _, p_num, _ = cons_to_prim(U_final[mid_y][order])
                rho_ex, u_ex, p_ex = exact_sod_solution(x_line, t_curr)

                l1_rho = float(np.trapezoid(np.abs(rho_num - rho_ex), x_line))
                l1_u = float(np.trapezoid(np.abs(u_num - u_ex), x_line))
                l1_p = float(np.trapezoid(np.abs(p_num - p_ex), x_line))

                io_note = (
                    f" | VTU I/O: {vtu_io_s:.2f}s ({len(pvd_entries)} files)"
                    if save_every > 0
                    else ""
                )
                print(
                    f"\nDone in {elapsed:.3f}s ({steps_taken} steps, "
                    f"{total_newton_its} Newton its, {total_ksp_its} {ksp_type.upper()} its | "
                    f"{elapsed * 1e3 / max(steps_taken, 1):.2f} ms/step, "
                    f"{mdof_steps_s:.2f} MDoF-steps/s{io_note})."
                )
                print(
                    f"Centerline L1 error vs. exact Sod Riemann solution at T={t_curr:.4f}: "
                    f"rho={l1_rho:.4e}, u={l1_u:.4e}, p={l1_p:.4e}"
                )
                print(
                    f"Conservation (GPU mode='scalar'): |dM/M0|={rel_dm:.2e}, |dE/E0|={rel_dE:.2e}"
                )
                if save_every > 0:
                    print(f"ParaView time series written to: {pvd_path.resolve()}")
            finally:
                u_vec.destroy()
                if d_mass_vec is not None:
                    d_mass_vec.destroy()
                for buf in (
                    d_cells,
                    d_hk,
                    d_gphi,
                    d_Fx,
                    d_Fy,
                    d_speed,
                    d_du_dt,
                    d_eps_low,
                    d_eps_rv,
                    d_stats,
                    d_u_prev,
                ):
                    buf.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="100% GPU 2D Sod shock-tube Euler solver (PETSc TS + RV via cufc)."
    )
    parser.add_argument("--nx", type=int, default=200, help="Cells in x (default: 200)")
    parser.add_argument("--ny", type=int, default=40, help="Cells in y (default: 40)")
    parser.add_argument(
        "--cell-type",
        choices=("triangle", "quadrilateral"),
        default="triangle",
        help="Element shape (default: triangle)",
    )
    parser.add_argument("--t-end", type=float, default=0.2, help="Final time T (default: 0.2)")
    parser.add_argument("--cfl", type=float, default=1.414, help="CFL number (default: 1.414)")
    parser.add_argument(
        "--c-visc", type=float, default=0.1, help="First-order viscosity C_visc (default: 0.1)"
    )
    parser.add_argument(
        "--c-rv", type=float, default=0.5, help="Residual viscosity C_RV (default: 0.5)"
    )
    parser.add_argument(
        "--q-deg", type=int, default=2, help="Quadrature degree (default: 2, 3 qpts/tri)"
    )
    parser.add_argument(
        "--viscosity",
        choices=("rv", "low"),
        default="rv",
        help="Viscosity model: 'rv' (residual-based) or 'low' (first-order)",
    )
    parser.add_argument(
        "--bc",
        choices=("weak", "strong"),
        default="weak",
        help="Boundary condition formulation: 'weak' (IBP + Lax-Friedrichs & slip wall) "
        "or 'strong' (default: weak)",
    )
    parser.add_argument(
        "--ts",
        choices=("bdf", "beuler", "cn", "rosw", "arkimex", "dirk"),
        default="bdf",
        help="PETSc TS time integrator (default: bdf)",
    )
    parser.add_argument(
        "--bdf-order", type=int, default=2, help="BDF order when --ts bdf (default: 2)"
    )
    parser.add_argument(
        "--adapt",
        choices=("none", "basic"),
        default="none",
        help="PETSc TSAdapt mode: 'none' (CFL-driven, default) or 'basic' (error-controlled)",
    )
    parser.add_argument(
        "--ksp", choices=("bcgs", "gmres"), default="bcgs", help="Krylov solver (default: bcgs)"
    )
    parser.add_argument(
        "--pc",
        choices=("mass-jacobi", "bjacobi", "jacobi"),
        default="mass-jacobi",
        help="Preconditioner: shift*diag(M), 4x4 block Jacobi, or diag(J) (default: mass-jacobi)",
    )
    parser.add_argument(
        "--snes-rtol",
        type=float,
        default=1e-3,
        help="Outer Newton SNES relative tolerance (default: 1e-3)",
    )
    parser.add_argument(
        "--linesearch",
        choices=("basic", "bt"),
        default="basic",
        help="SNES line search: 'basic' (no backtracking, default) or 'bt'",
    )
    parser.add_argument(
        "--no-ew",
        action="store_true",
        help="Disable Eisenstat-Walker inexact Newton forcing terms",
    )
    parser.add_argument(
        "--ksp-rtol",
        type=float,
        default=None,
        help="Fixed inner KSP relative tolerance (disables Eisenstat-Walker when set)",
    )
    parser.add_argument(
        "--autotune",
        action="store_true",
        help="Empirically auto-tune GPU kernel strategies & launch configs (cached on disk)",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=10,
        help="Save .vtu every N steps, or 0 to disable VTU export (default: 10)",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("output/sod_bdf_rv"), help="Output directory"
    )
    args = parser.parse_args()

    run_sod_simulation(
        nx=args.nx,
        ny=args.ny,
        cell_type=args.cell_type,
        t_end=args.t_end,
        cfl=args.cfl,
        c_visc=args.c_visc,
        c_rv=args.c_rv,
        q_deg=args.q_deg,
        viscosity_mode=args.viscosity,
        bc_mode=args.bc,
        ts_type=args.ts,
        bdf_order=args.bdf_order,
        adapt_type=args.adapt,
        ksp_type=args.ksp,
        pc_type=args.pc,
        snes_rtol=args.snes_rtol,
        linesearch=args.linesearch,
        use_ew=not args.no_ew,
        ksp_rtol=args.ksp_rtol,
        autotune=args.autotune,
        save_every=args.save_every,
        out_dir=args.out,
    )


if __name__ == "__main__":
    main()
