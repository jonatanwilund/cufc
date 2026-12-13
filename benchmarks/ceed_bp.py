"""CEED Bake-Off Problems (BP1, BP3, BP5) GPU benchmark suite for cufc.

Usage:
    uv run python benchmarks/ceed_bp.py --bp bp1,bp3,bp5 --degrees 1,2,3,4,5,6,7 --scalar float32
    uv run python benchmarks/ceed_bp.py --bp bp5 --degrees 1,2,3,4,5,6,7 --scalar float64 --autotune
"""

from __future__ import annotations

import argparse
import json
from typing import Literal

import basix
import basix.ufl
import numpy as np
import numpy.typing as npt
import ufl

from cufem import MeshGPU, autotune_form, benchmark_operator, compile_form, get_device_info


def _structured_hex_tp_mesh(
    nc: int, degree: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int32], npt.NDArray[np.int32], int]:
    """Fast vectorized structured (nc x nc x nc) 3D hex mesh + TP Lagrange DOF map."""
    # Vertex coordinates (nc+1)^3
    xs = np.linspace(0.0, 1.0, nc + 1)
    gx, gy, gz = np.meshgrid(xs, xs, xs, indexing="ij")
    coords = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    # Mild smooth distortion so cells are non-trivial trilinear hexes
    coords[:, 0] += 0.03 * np.sin(np.pi * coords[:, 0]) * np.sin(np.pi * coords[:, 1])
    coords[:, 1] += 0.03 * np.sin(np.pi * coords[:, 1]) * np.sin(np.pi * coords[:, 2])

    # Vertex connectivity matching Basix hex order: (0,0,0),(1,0,0),(0,1,0),(1,1,0),(0,0,1)...
    ci, cj, ck = np.meshgrid(np.arange(nc), np.arange(nc), np.arange(nc), indexing="ij")
    ci_f, cj_f, ck_f = ci.ravel(), cj.ravel(), ck.ravel()
    nv = nc + 1

    def vidx(di: int, dj: int, dk: int) -> npt.NDArray[np.int32]:
        return ((ci_f + di) * nv + (cj_f + dj)) * nv + (ck_f + dk)

    coord_dm = np.column_stack(
        [
            vidx(0, 0, 0),
            vidx(1, 0, 0),
            vidx(0, 1, 0),
            vidx(1, 1, 0),
            vidx(0, 0, 1),
            vidx(1, 0, 1),
            vidx(0, 1, 1),
            vidx(1, 1, 1),
        ]
    ).astype(np.int32)

    # Vectorized continuous C0 lexicographic Q_p DOF map matching Basix create_tp_element
    # Note: Basix 1D TP Lagrange points are ordered [0, 1, interior_0, ..., interior_{p-2}],
    # i.e. local grid indices [0, p, 1, 2, ..., p-1]!
    local_1d = np.array([0, degree, *range(1, degree)], dtype=np.int32)
    lx, ly, lz = np.meshgrid(local_1d, local_1d, local_1d, indexing="ij")
    lx_f, ly_f, lz_f = lx.ravel(), ly.ravel(), lz.ravel()

    nd = nc * degree + 1
    gi = ci_f[:, None] * degree + lx_f[None, :]
    gj = cj_f[:, None] * degree + ly_f[None, :]
    gk = ck_f[:, None] * degree + lz_f[None, :]
    dofmap = ((gi * nd + gj) * nd + gk).astype(np.int32)
    return coords, coord_dm, dofmap, nd**3


def _build_bp_form(bp: str, degree: int) -> ufl.Form:
    ct = basix.CellType.hexahedron
    be = basix.create_tp_element(
        basix.ElementFamily.P, ct, degree, basix.LagrangeVariant.gll_warped
    )
    el = basix.ufl.wrap_element(be)
    domain = ufl.Mesh(basix.ufl.element("Lagrange", "hexahedron", 1, shape=(3,)))
    V = ufl.FunctionSpace(domain, el)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)

    if bp == "bp1":
        # BP1: Scalar Mass with Q = p + 2 Gauss-Legendre points (degree = 2p + 2)
        dx_m = ufl.dx(metadata={"quadrature_degree": 2 * degree + 2, "quadrature_rule": "gl"})
        return ufl.inner(u, v) * dx_m
    if bp == "bp3":
        # BP3: Scalar Diffusion with Q = p + 2 Gauss-Legendre points
        dx_m = ufl.dx(metadata={"quadrature_degree": 2 * degree + 2, "quadrature_rule": "gl"})
        return ufl.inner(ufl.grad(u), ufl.grad(v)) * dx_m
    if bp == "bp5":
        # BP5: Scalar Diffusion with collocated GLL (Q = p + 1, exactness 2p - 1)
        dx_m = ufl.dx(
            metadata={"quadrature_degree": max(2 * degree - 1, 1), "quadrature_rule": "gll"}
        )
        return ufl.inner(ufl.grad(u), ufl.grad(v)) * dx_m
    raise ValueError(f"Unknown BP '{bp}'. Expected one of: bp1, bp3, bp5.")


def run_benchmarks(
    bps: list[str],
    degrees: list[int],
    scalar_type: Literal["float32", "float64"],
    target_dofs: int,
    use_autotune: bool,
    repeats: int,
    as_json: bool,
) -> None:
    dev_info = get_device_info(0)
    if not as_json:
        print(
            f"=== cufc CEED Bake-Off Benchmark | {dev_info.name} (sm_{dev_info.arch}, "
            f"SMs={dev_info.multiprocessor_count}, "
            f"Peak BW={dev_info.peak_memory_bandwidth_gbs:.1f} GB/s) "
            f"| {scalar_type} | autotune={use_autotune} ==="
        )
        print(
            f"{'BP':<4} {'p':>2} {'Cells':>7} {'DOFs':>9} {'Block':<11} "
            f"{'Regs':>4} {'Spill':>5} {'Occ%':>5} {'Med(us)':>9} "
            f"{'GDOFs/s':>8} {'GFLOP/s':>8} {'BW(GB/s)':>9}"
        )
        print("-" * 98)

    records = []
    for bp in bps:
        for p in degrees:
            # Choose nc so (nc * p + 1)^3 ~= target_dofs
            nc = max(2, round((target_dofs ** (1.0 / 3.0) - 1.0) / p))
            coords, coord_dm, dofmap, n_dofs = _structured_hex_tp_mesh(nc, p)
            form = _build_bp_form(bp, p)

            with MeshGPU(
                coords, coord_dm, dofmap, num_dofs=n_dofs, scalar_type=scalar_type
            ) as mesh:
                if use_autotune:
                    res = autotune_form(
                        form,
                        mesh,
                        mode="action",
                        scalar_type=scalar_type,
                        warmup=3,
                        repeats=repeats,
                    )
                    rep = res.best_report
                else:
                    op = compile_form(form, mode="action", scalar_type=scalar_type)
                    rep = benchmark_operator(op, mesh, warmup=3, repeats=repeats)

            records.append({"bp": bp, "degree": p, "report": rep.to_dict()})
            if not as_json:
                ks = rep.kernel_stats
                print(
                    f"{bp.upper():<4} {p:>2d} {rep.num_cells:>7d} {rep.total_dofs:>9d} "
                    f"{str(rep.block_dim):<11} {ks.num_regs:>4d} {ks.local_size_bytes:>4d}B "
                    f"{ks.theoretical_occupancy * 100.0:>5.1f} {rep.median_us:>9.1f} "
                    f"{rep.gdofs_per_sec:>8.3f} {rep.achieved_gflops:>8.1f} "
                    f"{rep.achieved_bandwidth_gbs:>9.1f}"
                )

    if as_json:
        print(json.dumps({"device": dev_info.name, "results": records}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run cufc CEED BP1/BP3/BP5 GPU benchmarks.")
    parser.add_argument("--bp", default="bp1,bp3,bp5", help="Comma-separated BPs (bp1,bp3,bp5)")
    parser.add_argument("--degrees", default="1,2,3,4,5,6,7", help="Comma-separated degrees")
    parser.add_argument("--scalar", choices=["float32", "float64"], default="float64")
    parser.add_argument("--target-dofs", type=int, default=200_000)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--autotune", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    bps = [b.strip().lower() for b in args.bp.split(",") if b.strip()]
    degrees = [int(d.strip()) for d in args.degrees.split(",") if d.strip()]
    run_benchmarks(
        bps=bps,
        degrees=degrees,
        scalar_type=args.scalar,
        target_dofs=args.target_dofs,
        use_autotune=args.autotune,
        repeats=args.repeats,
        as_json=args.json,
    )


if __name__ == "__main__":
    main()
