"""Regression tests: Euler forms, sub-warp simplices, BoundOperator, state bumps & BlockJacobi."""

from __future__ import annotations

from pathlib import Path

import basix.ufl
import numpy as np
import pytest
import ufl

from cufc import CompileOptions, ExecutionStrategy, MeshGPU, compile_form
from cufc.jit.nvrtc_backend import from_device, to_device
from cufc.petsc import CufcMatShell, CufcSNESProblem
from tests.correctness.test_simplex_mvp import _unit_square_quads, _unit_square_triangles
from tests.correctness.test_sum_factorization import _build_element_dofmap


def _has_petsc_cuda() -> bool:
    try:
        from petsc4py import PETSc  # type: ignore[import-untyped]

        v = PETSc.Vec().create(comm=PETSc.COMM_SELF)
        v.setType(PETSc.Vec.Type.CUDA)
        v.setSizes(4)
        v.setUp()
        v.destroy()
        return True
    except Exception:
        return False


def _exterior_facets(
    coords: np.ndarray,
    cells: np.ndarray,
    cell_name: str,
) -> np.ndarray:
    """Return all exterior (boundary) facets ``(cell_idx, local_facet_id)`` of a 2D mesh."""
    if cell_name == "triangle":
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
    return np.array(ext, dtype=np.int32)


@pytest.mark.parametrize("cell_name", ["triangle", "quadrilateral"])
def test_euler_div_listtensor_and_ibp_equivalence(cell_name: str, tmp_path: Path) -> None:
    """ufl.div(as_matrix(...)) matches manual divergence & IBP+ds on tri/quad with 0 spills."""
    if cell_name == "triangle":
        coords, cells = _unit_square_triangles(4, 3)
    else:
        coords, cells = _unit_square_quads(4, 3)

    el_u = basix.ufl.element("Lagrange", cell_name, 1, shape=(4,))
    el_eps = basix.ufl.element("DG", cell_name, 0)
    el_mesh = basix.ufl.element("Lagrange", cell_name, 1, shape=(2,))
    domain = ufl.Mesh(el_mesh)
    V_U = ufl.FunctionSpace(domain, el_u)
    V_eps = ufl.FunctionSpace(domain, el_eps)

    U = ufl.Coefficient(V_U)
    eps = ufl.Coefficient(V_eps)
    W = ufl.TestFunction(V_U)
    n = ufl.FacetNormal(domain)

    gamma = 1.4
    rho, mx, my, E = U[0], U[1], U[2], U[3]
    u_vel, v_vel = mx / rho, my / rho
    p = (gamma - 1.0) * (E - 0.5 * (mx * mx + my * my) / rho)
    F_euler = ufl.as_matrix(
        [
            [mx, my],
            [mx * u_vel + p, mx * v_vel],
            [my * u_vel, my * v_vel + p],
            [(E + p) * u_vel, (E + p) * v_vel],
        ]
    )
    divF_manual = ufl.as_vector(
        [ufl.grad(F_euler[i, 0])[0] + ufl.grad(F_euler[i, 1])[1] for i in range(4)]
    )

    dx_q = ufl.dx(metadata={"quadrature_degree": 4})
    ds_q = ufl.ds(metadata={"quadrature_degree": 4})

    L_div = (ufl.inner(ufl.div(F_euler), W) + eps * ufl.inner(ufl.grad(U), ufl.grad(W))) * dx_q
    L_manual = (ufl.inner(divF_manual, W) + eps * ufl.inner(ufl.grad(U), ufl.grad(W))) * dx_q

    F_poly = ufl.as_matrix(
        [
            [mx, my],
            [mx * mx + rho, mx * my],
            [my * mx, my * my + rho],
            [E * mx, E * my],
        ]
    )
    L_poly_strong = ufl.inner(ufl.div(F_poly), W) * dx_q
    L_poly_ibp = -ufl.inner(F_poly, ufl.grad(W)) * dx_q + ufl.inner(F_poly * n, W) * ds_q

    opts = CompileOptions(cache_dir=tmp_path / "cache")
    op_div = compile_form(L_div, mode="residual", compile_options=opts)
    op_man = compile_form(L_manual, mode="residual", compile_options=opts)
    op_ps = compile_form(L_poly_strong, mode="residual", compile_options=opts)
    op_pi = compile_form(L_poly_ibp, mode="residual", compile_options=opts)

    for op in (op_div, op_man, op_ps, op_pi):
        assert op.compiled.stats.local_size_bytes == 0
        assert all(sub.compiled.stats.local_size_bytes == 0 for sub in op.extra_operators)

    dofmap, dof_coords = _build_element_dofmap(coords, cells, el_u.basix_element)
    n_nodes = dof_coords.shape[0]
    n_cells = cells.shape[0]

    rng = np.random.default_rng(7)
    U_host = np.empty((n_nodes, 4), dtype=np.float64)
    U_host[:, 0] = 1.0 + 0.2 * dof_coords[:, 0] + 0.1 * rng.random(n_nodes)
    U_host[:, 1] = 0.3 * np.sin(np.pi * dof_coords[:, 0]) + 0.05 * rng.standard_normal(n_nodes)
    U_host[:, 2] = 0.2 * np.cos(np.pi * dof_coords[:, 1]) + 0.05 * rng.standard_normal(n_nodes)
    U_host[:, 3] = 2.5 + 0.3 * dof_coords[:, 1] + 0.1 * rng.random(n_nodes)
    U_flat = U_host.ravel()
    eps_host = (0.01 + 0.02 * rng.random(n_cells)).astype(np.float64)

    dg0_dofmap = np.arange(n_cells, dtype=np.int32)[:, None]
    ext_facets = _exterior_facets(coords, cells, cell_name)

    with MeshGPU(coords, cells, dofmap, block_size=4) as mesh:
        mesh.register_coeff_dofmap(1, dg0_dofmap)
        mesh.set_exterior_facets(ext_facets)

        r_div = op_div.apply_numpy(mesh, coeff_arrays={0: U_flat, 1: eps_host})
        r_man = op_man.apply_numpy(mesh, coeff_arrays={0: U_flat, 1: eps_host})
        np.testing.assert_allclose(r_div, r_man, rtol=1e-13, atol=1e-13)

        r_ps = op_ps.apply_numpy(mesh, coeff_arrays={0: U_flat})
        r_pi = op_pi.apply_numpy(mesh, coeff_arrays={0: U_flat})
        np.testing.assert_allclose(r_ps, r_pi, rtol=1e-12, atol=1e-12)


def test_subwarp_and_one_thread_per_cell_agreement(tmp_path: Path) -> None:
    """Sub-warp cooperative sizes (4, 8, 16, 32) match 1-thread/cell on partial-warp meshes."""
    # 5x3 grid = 30 triangles (not a multiple of 32 -> tests partial-warp __syncwarp safety!)
    coords, cells = _unit_square_triangles(5, 3)
    el = basix.ufl.element("Lagrange", "triangle", 1, shape=(2,))
    dom = ufl.Mesh(basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)))
    V = ufl.FunctionSpace(dom, el)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = (
        2.0 * ufl.inner(ufl.sym(ufl.grad(u)), ufl.sym(ufl.grad(v)))
        + 3.0 * ufl.div(u) * ufl.div(v)
        + ufl.inner(u, v)
    ) * ufl.dx(metadata={"quadrature_degree": 3})

    opts = CompileOptions(cache_dir=tmp_path / "cache")
    op_1t = compile_form(
        a, mode="action", strategy=ExecutionStrategy.ONE_THREAD_PER_CELL, compile_options=opts
    )
    rng = np.random.default_rng(11)
    x = rng.standard_normal(coords.shape[0] * 2)

    with MeshGPU(coords, cells, cells, block_size=2) as mesh:
        y_ref = op_1t.apply_numpy(mesh, x)
        for sw in (4, 8, 16, 32):
            op_sw = compile_form(
                a,
                mode="action",
                strategy=ExecutionStrategy.WARP_PER_CELL,
                subwarp_size=sw,
                compile_options=opts,
            )
            assert op_sw.block_dim[0] == sw
            assert op_sw.compiled.stats.local_size_bytes == 0
            y_sw = op_sw.apply_numpy(mesh, x)
            np.testing.assert_allclose(y_sw, y_ref, rtol=1e-13, atol=1e-13)


def test_bound_operator_matches_apply_device(tmp_path: Path) -> None:
    """BoundOperator zero-allocation launch matches apply_device to 1e-14 (Buffer & uint64)."""
    coords, cells = _unit_square_triangles(4, 4)
    bc_nodes = np.arange(0, 5)
    bc_dofs = np.concatenate([bc_nodes * 2, bc_nodes * 2 + 1]).astype(np.int32)
    dom = ufl.Mesh(basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)))
    V = ufl.FunctionSpace(dom, basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = (2.0 * ufl.inner(ufl.sym(ufl.grad(u)), ufl.sym(ufl.grad(v))) + ufl.inner(u, v)) * ufl.dx

    opts = CompileOptions(cache_dir=tmp_path / "cache")
    op = compile_form(a, mode="action", compile_options=opts)

    rng = np.random.default_rng(19)
    x_host = rng.standard_normal(coords.shape[0] * 2)
    with MeshGPU(coords, cells, cells, block_size=2, bc_dofs=bc_dofs) as mesh:
        y_ref = op.apply_numpy(mesh, x_host)
        bound = op.bind(mesh)
        d_x = to_device(x_host, device=mesh.device, stream=mesh.stream)
        d_y = to_device(np.zeros_like(x_host), device=mesh.device, stream=mesh.stream)
        try:
            # Launch with Buffer objects
            bound.launch(mesh.stream, x_ptr=d_x, y_ptr=d_y, zero_output=True)
            y_buf = from_device(d_y, x_host.shape, np.float64, stream=mesh.stream)
            np.testing.assert_allclose(y_buf, y_ref, rtol=1e-14, atol=1e-14)

            # Launch with raw integer device pointers
            bound.launch(
                mesh.stream, x_ptr=int(d_x.handle), y_ptr=int(d_y.handle), zero_output=True
            )
            y_ptr = from_device(d_y, x_host.shape, np.float64, stream=mesh.stream)
            np.testing.assert_allclose(y_ptr, y_ref, rtol=1e-14, atol=1e-14)
        finally:
            d_x.close()
            d_y.close()


@pytest.mark.skipif(not _has_petsc_cuda(), reason="CUDA-enabled petsc4py unavailable")
@pytest.mark.parametrize("cell_name", ["triangle", "quadrilateral"])
def test_block_diagonal_and_block_jacobi_pc(cell_name: str, tmp_path: Path) -> None:
    """mode='block_diagonal' matches exact column probing and CufcBlockJacobiPC solves cleanly."""
    from petsc4py import PETSc  # type: ignore[import-untyped]

    coords, cells = (
        _unit_square_triangles(5, 5) if cell_name == "triangle" else _unit_square_quads(5, 5)
    )
    n_nodes = coords.shape[0]
    bc_nodes = np.arange(0, 6)
    bc_dofs = np.concatenate([bc_nodes * 2, bc_nodes * 2 + 1]).astype(np.int32)

    dom = ufl.Mesh(basix.ufl.element("Lagrange", cell_name, 1, shape=(2,)))
    V = ufl.FunctionSpace(dom, basix.ufl.element("Lagrange", cell_name, 1, shape=(2,)))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    eps = lambda w: ufl.sym(ufl.grad(w))  # noqa: E731
    a = (2.0 * ufl.inner(eps(u), eps(v)) + 15.0 * ufl.div(u) * ufl.div(v)) * ufl.dx

    opts = CompileOptions(cache_dir=tmp_path / "cache")
    op_act = compile_form(a, mode="action", compile_options=opts)
    op_bd = compile_form(a, mode="block_diagonal", compile_options=opts)
    assert op_bd.compiled.stats.local_size_bytes == 0

    with MeshGPU(coords, cells, cells, block_size=2, bc_dofs=bc_dofs) as mesh:
        blocks = op_bd.apply_numpy(mesh).reshape(n_nodes, 2, 2)
        for i in range(12):
            for c in range(2):
                e = np.zeros(n_nodes * 2)
                e[i * 2 + c] = 1.0
                col = op_act.apply_numpy(mesh, e)
                np.testing.assert_allclose(blocks[i, :, c], col[i * 2 : i * 2 + 2], atol=1e-12)

        with CufcMatShell(a, mesh, compile_options=opts) as sh:
            x, b = sh.create_vecs()
            sol = x.duplicate()
            rng = np.random.default_rng(23)
            x_ex = rng.standard_normal(n_nodes * 2)
            x_ex[bc_dofs] = 0.0
            x.setArray(x_ex)
            sh.mat.mult(x, b)

            ksp = PETSc.KSP().create(PETSc.COMM_SELF)
            ksp.setOperators(sh.mat)
            ksp.setType(PETSc.KSP.Type.CG)
            ksp.setTolerances(rtol=1e-10, max_it=400)
            sh.attach_block_jacobi(ksp.getPC())
            ksp.solve(b, sol)
            assert ksp.getConvergedReason() > 0
            np.testing.assert_allclose(sol.getArray(readonly=True), x_ex, rtol=1e-8, atol=1e-9)
            ksp.destroy()
            x.destroy()
            b.destroy()
            sol.destroy()


@pytest.mark.skipif(not _has_petsc_cuda(), reason="CUDA-enabled petsc4py unavailable")
def test_snes_state_invalidation_refreshes_pc_diagonal(tmp_path: Path) -> None:
    """CufcSNESProblem bumps Mat state on Newton/coeff/const updates so PCJACOBI refreshes."""
    from petsc4py import PETSc  # type: ignore[import-untyped]

    coords, cells = _unit_square_triangles(4, 4)
    n_nodes = coords.shape[0]
    bc_dofs = np.where(
        (coords[:, 0] < 1e-10)
        | (coords[:, 0] > 1.3 * 1.0 + 0.15 * coords[:, 1] - 1e-6)
        | (coords[:, 1] < 1e-10)
    )[0].astype(np.int32)
    if bc_dofs.size == 0:
        bc_dofs = np.arange(0, 5, dtype=np.int32)

    dom = ufl.Mesh(basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)))
    V = ufl.FunctionSpace(dom, basix.ufl.element("Lagrange", "triangle", 1))
    u = ufl.Coefficient(V)
    f_rhs = ufl.Coefficient(V)
    v = ufl.TestFunction(V)
    c_val = ufl.Constant(dom)
    F = (
        (1.0 + c_val * ufl.inner(ufl.grad(u), ufl.grad(u))) * ufl.inner(ufl.grad(u), ufl.grad(v))
        - f_rhs * v
    ) * ufl.dx

    opts = CompileOptions(cache_dir=tmp_path / "cache")
    with (
        MeshGPU(coords, cells, cells, bc_dofs=bc_dofs) as mesh,
        CufcSNESProblem(
            F,
            u,
            mesh,
            coeff_arrays={1: np.ones(n_nodes)},
            constants=[2.0],
            compile_options=opts,
        ) as prob,
    ):
        s0 = prob.jac_mat.stateGet()
        prob.update_coefficient(1, np.full(n_nodes, 2.0))
        s1 = prob.jac_mat.stateGet()
        prob.update_constants([3.0])
        s2 = prob.jac_mat.stateGet()
        assert s1 > s0 and s2 > s1

        # Count how many times PETSc calls getDiagonal during a multi-iteration Newton solve
        diag_calls = 0
        orig_diag = prob._jac_diagonal

        def _counting_diag(d_vec: object) -> None:
            nonlocal diag_calls
            diag_calls += 1
            orig_diag(d_vec)

        prob._jac_diagonal = _counting_diag  # type: ignore[method-assign]
        snes = prob.snes
        snes.setTolerances(rtol=1e-9, max_it=15)
        ksp = snes.getKSP()
        ksp.setType(PETSc.KSP.Type.CG)
        ksp.getPC().setType(PETSc.PC.Type.JACOBI)

        u_vec = prob.create_vec()
        u_vec.set(0.0)
        snes.solve(None, u_vec)
        n_newt = snes.getIterationNumber()
        u_vec.destroy()
        assert n_newt >= 2
        assert diag_calls >= n_newt, (
            f"Expected PCJACOBI to refresh diagonal on each Newton step "
            f"(n_newt={n_newt}, diag_calls={diag_calls})."
        )
