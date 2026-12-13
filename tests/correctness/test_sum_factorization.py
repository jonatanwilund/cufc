"""Step 6 GPU correctness & MMS convergence tests for two-way sum factorization (quad/hex)."""

from __future__ import annotations

from pathlib import Path

import basix
import basix.ufl
import numpy as np
import numpy.typing as npt
import pytest
import ufl

from cufem import CompileOptions, ExecutionStrategy, MeshGPU, compile_form
from cufem.cufc.frontend import build_quadrature_rule, tabulate_element
from tests.correctness.test_simplex_mvp import _unit_square_quads


def _unit_cube_hexes(
    nx: int, ny: int, nz: int, *, distort: bool = True
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int32]]:
    xs = np.linspace(0.0, 1.0, nx + 1)
    ys = np.linspace(0.0, 1.0, ny + 1)
    zs = np.linspace(0.0, 1.0, nz + 1)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    coords = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    if distort:
        coords[:, 0] += 0.05 * np.sin(np.pi * coords[:, 0]) * np.sin(np.pi * coords[:, 1])
        coords[:, 1] += 0.04 * np.sin(np.pi * coords[:, 1]) * np.sin(np.pi * coords[:, 2])
        coords[:, 2] += 0.06 * coords[:, 0] * np.sin(np.pi * coords[:, 2])

    def vid(i: int, j: int, k: int) -> int:
        return (i * (ny + 1) + j) * (nz + 1) + k

    cells: list[list[int]] = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                # Basix hex vertices: (0,0,0),(1,0,0),(0,1,0),(1,1,0), then z=1 layer
                cells.append(
                    [
                        vid(i, j, k),
                        vid(i + 1, j, k),
                        vid(i, j + 1, k),
                        vid(i + 1, j + 1, k),
                        vid(i, j, k + 1),
                        vid(i + 1, j, k + 1),
                        vid(i, j + 1, k + 1),
                        vid(i + 1, j + 1, k + 1),
                    ]
                )
    return coords, np.array(cells, dtype=np.int32)


def _build_element_dofmap(
    coords: npt.NDArray[np.float64],
    coord_dofmap: npt.NDArray[np.int32],
    be_p: basix.finite_element.FiniteElement,
    coord_degree: int = 1,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float64]]:
    """Build C0 DOF map matching the exact dual-point ordering of ``be_p``."""
    be_c = basix.ufl.element("Lagrange", be_p.cell_type.name, coord_degree).basix_element
    ref_pts = np.asarray(be_p.points, dtype=np.float64)
    phi_c = np.asarray(be_c.tabulate(0, ref_pts), dtype=np.float64)[0, :, :, 0]

    point_to_dof: dict[tuple[int, ...], int] = {}
    dof_coords_list: list[npt.NDArray[np.float64]] = []
    n_cells = coord_dofmap.shape[0]
    ndof = be_p.dim
    dofmap = np.empty((n_cells, ndof), dtype=np.int32)

    for c in range(n_cells):
        phys = phi_c @ coords[coord_dofmap[c]]
        for i in range(ndof):
            key = tuple(int(round(v * 1e9)) for v in phys[i])
            dof = point_to_dof.get(key)
            if dof is None:
                dof = len(dof_coords_list)
                point_to_dof[key] = dof
                dof_coords_list.append(phys[i])
            dofmap[c, i] = dof

    return dofmap, np.array(dof_coords_list, dtype=np.float64)


def _reference_poisson_action_and_diag(
    coords: npt.NDArray[np.float64],
    coord_dofmap: npt.NDArray[np.int32],
    dofmap: npt.NDArray[np.int32],
    el_p: object,
    coord_degree: int,
    *,
    x_vec: npt.NDArray[np.float64],
    kappa_vec: npt.NDArray[np.float64],
    alpha: float,
    quad_degree: int,
    quad_rule: str,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Fast independent NumPy reference for matrix-free action y = A x and diag(A)."""
    be_p = el_p.basix_element  # type: ignore[attr-defined]
    ct = be_p.cell_type
    q = build_quadrature_rule(ct, quad_degree, quad_rule)
    el_c = basix.ufl.element("Lagrange", ct.name, coord_degree)
    tab_p = tabulate_element(el_p, q, extract_tp=False)
    tab_c = tabulate_element(el_c, q, extract_tp=False)

    n_dofs = len(x_vec)
    y = np.zeros(n_dofs, dtype=np.float64)
    diag = np.zeros(n_dofs, dtype=np.float64)
    phi = tab_p.values  # (nq, ndof)
    dphi = tab_p.derivatives  # (tdim, nq, ndof)
    dphi_c = tab_c.derivatives  # (tdim, nq, n_c)
    tdim = dphi.shape[0]

    for c in range(coord_dofmap.shape[0]):
        X = coords[coord_dofmap[c]]  # (n_c, gdim)
        dofs = dofmap[c]
        u_loc = x_vec[dofs]
        k_loc = kappa_vec[dofs]

        # J[q, r, col] = sum_a X[a, r] * dphi_c[col, q, a]
        J = np.einsum("ar,cqa->qrc", X, dphi_c)  # (nq, gdim, tdim)
        detJ = np.abs(np.linalg.det(J))  # (nq,)
        K = np.linalg.inv(J)  # (nq, tdim, gdim)
        w = q.weights * detJ  # (nq,)

        u_q = phi @ u_loc  # (nq,)
        k_q = phi @ k_loc  # (nq,)
        gu_ref = np.einsum("dqi,i->qd", dphi, u_loc)  # (nq, tdim)
        # Physical grad: K^T @ gu_ref -> pullback: G = K @ K^T -> f_grad = w * k_q * (G @ gu_ref)
        G = np.einsum("qdr,qer->qde", K, K)  # (nq, tdim, tdim)
        f_val = w * alpha * u_q  # (nq,)
        f_grad = (w * k_q)[:, None] * np.einsum("qde,qe->qd", G, gu_ref)  # (nq, tdim)

        y_loc = phi.T @ f_val + np.einsum("dqi,qd->i", dphi, f_grad)
        y[dofs] += y_loc

        # Diagonal: sum_q [ w * alpha * phi^2 + w * k_q * sum_{d,e} G_{de} dphi_d dphi_e ]
        d_loc = (w * alpha) @ (phi * phi)
        for d in range(tdim):
            for e in range(tdim):
                d_loc += (w * k_q * G[:, d, e]) @ (dphi[d] * dphi[e])
        diag[dofs] += d_loc

    return y, diag


@pytest.mark.gpu
@pytest.mark.parametrize("degree", [1, 2, 3, 4, 5, 6, 7])
@pytest.mark.parametrize("use_tp_element", [False, True])
@pytest.mark.parametrize("quad_mode", ["gl", "gll_collocated"])
def test_2d_quad_sum_factorization_p1_to_p7(
    tmp_path: Path,
    degree: int,
    use_tp_element: bool,
    quad_mode: str,
) -> None:
    # Keep parametrized runtime fast: test both std & TP on p=1..4, and TP on p=5..7
    if degree >= 5 and not use_tp_element:
        pytest.skip("Standard-element permutation already covered across p=1..4")

    coords, coord_dm = _unit_square_quads(3, 3)
    ct = basix.CellType.quadrilateral
    if use_tp_element:
        be_p = basix.create_tp_element(
            basix.ElementFamily.P, ct, degree, basix.LagrangeVariant.gll_warped
        )
        el_p = basix.ufl.wrap_element(be_p)
    else:
        el_p = basix.ufl.element(
            "Lagrange", "quadrilateral", degree, lagrange_variant=basix.LagrangeVariant.gll_warped
        )
        be_p = el_p.basix_element

    dofmap, dof_coords = _build_element_dofmap(coords, coord_dm, be_p, coord_degree=1)
    n_dofs = dof_coords.shape[0]

    domain = ufl.Mesh(basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,)))
    V = ufl.FunctionSpace(domain, el_p)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    kappa = ufl.Coefficient(V)
    alpha = ufl.Constant(domain)

    if quad_mode == "gll_collocated":
        dx_m = ufl.dx(
            metadata={"quadrature_degree": max(2 * degree - 1, 1), "quadrature_rule": "gll"}
        )
    else:
        dx_m = ufl.dx(metadata={"quadrature_degree": 2 * degree, "quadrature_rule": "gl"})

    a = (kappa * ufl.inner(ufl.grad(u), ufl.grad(v)) + alpha * u * v) * dx_m
    opts = CompileOptions(cache_dir=tmp_path, use_cache=True)
    op_act = compile_form(
        a,
        mode="action",
        scalar_type="float64",
        strategy=ExecutionStrategy.BLOCK_3D_SUMFACT,
        compile_options=opts,
    )
    op_diag = compile_form(
        a,
        mode="diagonal",
        scalar_type="float64",
        strategy=ExecutionStrategy.BLOCK_3D_SUMFACT,
        compile_options=opts,
    )

    assert op_act.sum_factorization is not None
    assert op_diag.sum_factorization is not None
    assert op_act.sum_factorization.test_is_collocated_identity == (quad_mode == "gll_collocated")
    assert op_act.compiled.stats.local_size_bytes == 0, op_act.compiled.stats.summary()
    assert op_diag.compiled.stats.local_size_bytes == 0, op_diag.compiled.stats.summary()

    rng = np.random.default_rng(100 + degree)
    x_vec = rng.standard_normal(n_dofs)
    kappa_vec = 1.4 + 0.3 * np.sin(dof_coords[:, 0]) * np.cos(dof_coords[:, 1])
    alpha_val = 0.6

    y_ref, d_ref = _reference_poisson_action_and_diag(
        coords,
        coord_dm,
        dofmap,
        el_p,
        1,
        x_vec=x_vec,
        kappa_vec=kappa_vec,
        alpha=alpha_val,
        quad_degree=op_act.ir.quadrature.degree,
        quad_rule=op_act.ir.quadrature.rule_name,
    )

    act_idx = op_act.form_spec.action_coefficient_index
    assert act_idx is not None
    kappa_idx = 1 - act_idx

    with MeshGPU(coords, coord_dm, dofmap, num_dofs=n_dofs, scalar_type="float64") as mesh:
        y_gpu = op_act.apply_numpy(
            mesh, x_vec, coeff_arrays={kappa_idx: kappa_vec}, constants=[alpha_val]
        )
        d_gpu = op_diag.diagonal_numpy(mesh, coeff_arrays={0: kappa_vec}, constants=[alpha_val])

    np.testing.assert_allclose(y_gpu, y_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(d_gpu, d_ref, rtol=1e-11, atol=1e-11)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("degree", "use_tp_element", "quad_mode"),
    [
        (1, False, "gl"),
        (1, True, "gll_collocated"),
        (2, False, "gl"),
        (2, True, "gll_collocated"),
        (3, False, "gl"),
        (3, True, "gll_collocated"),
        (4, False, "gl"),
        (4, True, "gll_collocated"),
        (5, True, "gl"),
        (5, True, "gll_collocated"),
        (6, True, "gl"),
        (6, True, "gll_collocated"),
        (7, True, "gll_collocated"),
    ],
)
def test_3d_hex_sum_factorization_p1_to_p7(
    tmp_path: Path,
    degree: int,
    use_tp_element: bool,
    quad_mode: str,
) -> None:
    nc = 2 if degree <= 4 else 1
    coords, coord_dm = _unit_cube_hexes(nc, nc, nc, distort=True)
    ct = basix.CellType.hexahedron
    if use_tp_element:
        be_p = basix.create_tp_element(
            basix.ElementFamily.P, ct, degree, basix.LagrangeVariant.gll_warped
        )
        el_p = basix.ufl.wrap_element(be_p)
    else:
        el_p = basix.ufl.element(
            "Lagrange", "hexahedron", degree, lagrange_variant=basix.LagrangeVariant.gll_warped
        )
        be_p = el_p.basix_element

    dofmap, dof_coords = _build_element_dofmap(coords, coord_dm, be_p, coord_degree=1)
    n_dofs = dof_coords.shape[0]

    domain = ufl.Mesh(basix.ufl.element("Lagrange", "hexahedron", 1, shape=(3,)))
    V = ufl.FunctionSpace(domain, el_p)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    alpha = ufl.Constant(domain)

    if quad_mode == "gll_collocated":
        dx_m = ufl.dx(
            metadata={"quadrature_degree": max(2 * degree - 1, 1), "quadrature_rule": "gll"}
        )
    else:
        dx_m = ufl.dx(metadata={"quadrature_degree": 2 * degree, "quadrature_rule": "gl"})

    a = (ufl.inner(ufl.grad(u), ufl.grad(v)) + alpha * u * v) * dx_m
    opts = CompileOptions(cache_dir=tmp_path, use_cache=True)
    sf_strat = ExecutionStrategy.BLOCK_3D_SUMFACT if degree == 1 else None
    op_act = compile_form(
        a, mode="action", scalar_type="float64", strategy=sf_strat, compile_options=opts
    )
    op_diag = compile_form(
        a, mode="diagonal", scalar_type="float64", strategy=sf_strat, compile_options=opts
    )

    assert op_act.sum_factorization is not None
    assert op_diag.sum_factorization is not None
    assert op_act.sum_factorization.test_is_collocated_identity == (quad_mode == "gll_collocated")
    assert op_act.compiled.stats.local_size_bytes == 0, op_act.compiled.stats.summary()
    assert op_diag.compiled.stats.local_size_bytes == 0, op_diag.compiled.stats.summary()

    rng = np.random.default_rng(200 + degree)
    x_vec = rng.standard_normal(n_dofs)
    alpha_val = 0.35

    y_ref, d_ref = _reference_poisson_action_and_diag(
        coords,
        coord_dm,
        dofmap,
        el_p,
        1,
        x_vec=x_vec,
        kappa_vec=np.ones(n_dofs),
        alpha=alpha_val,
        quad_degree=op_act.ir.quadrature.degree,
        quad_rule=op_act.ir.quadrature.rule_name,
    )

    with MeshGPU(coords, coord_dm, dofmap, num_dofs=n_dofs, scalar_type="float64") as mesh:
        y_gpu = op_act.apply_numpy(mesh, x_vec, constants=[alpha_val])
        d_gpu = op_diag.diagonal_numpy(mesh, constants=[alpha_val])

    np.testing.assert_allclose(y_gpu, y_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(d_gpu, d_ref, rtol=1e-11, atol=1e-11)


@pytest.mark.gpu
def test_curved_quadratic_isoparametric_hex(tmp_path: Path) -> None:
    """Verify 1D-factorized curved geometry (coord_degree=2, P_c=3) on a curved 3D hex mesh."""
    coords_lin, dm_lin = _unit_cube_hexes(2, 2, 2, distort=False)
    be_c2 = basix.ufl.element("Lagrange", "hexahedron", 2).basix_element
    dm_c2, coords_c2 = _build_element_dofmap(coords_lin, dm_lin, be_c2, coord_degree=1)
    # Apply smooth quadratic curvature to all Q2 coordinate nodes (including edge/face midpoints!)
    coords_c2[:, 0] += 0.08 * coords_c2[:, 1] * (1.0 - coords_c2[:, 1])
    coords_c2[:, 1] += 0.07 * coords_c2[:, 2] * (1.0 - coords_c2[:, 2])
    coords_c2[:, 2] += 0.06 * coords_c2[:, 0] * (1.0 - coords_c2[:, 0])

    el_p = basix.ufl.element("Lagrange", "hexahedron", 2)
    domain = ufl.Mesh(basix.ufl.element("Lagrange", "hexahedron", 2, shape=(3,)))
    V = ufl.FunctionSpace(domain, el_p)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx(metadata={"quadrature_degree": 6})

    opts = CompileOptions(cache_dir=tmp_path)
    op_act = compile_form(a, mode="action", scalar_type="float64", compile_options=opts)
    op_diag = compile_form(a, mode="diagonal", scalar_type="float64", compile_options=opts)
    assert op_act.sum_factorization is not None
    assert op_act.sum_factorization.coord_tp.dof_permutation is not None
    assert op_act.compiled.stats.local_size_bytes == 0

    n_dofs = coords_c2.shape[0]
    x_vec = np.random.default_rng(55).standard_normal(n_dofs)
    y_ref, d_ref = _reference_poisson_action_and_diag(
        coords_c2,
        dm_c2,
        dm_c2,
        el_p,
        2,
        x_vec=x_vec,
        kappa_vec=np.ones(n_dofs),
        alpha=0.0,
        quad_degree=op_act.ir.quadrature.degree,
        quad_rule=op_act.ir.quadrature.rule_name,
    )

    with MeshGPU(coords_c2, dm_c2, dm_c2, num_dofs=n_dofs) as mesh:
        y_gpu = op_act.apply_numpy(mesh, x_vec)
        d_gpu = op_diag.diagonal_numpy(mesh)

    np.testing.assert_allclose(y_gpu, y_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(d_gpu, d_ref, rtol=1e-11, atol=1e-11)


@pytest.mark.gpu
@pytest.mark.petsc
def test_3d_hex_q3_mms_convergence_petsc_cg(tmp_path: Path) -> None:
    """Verify optimal O(h^(p+1)) = O(h^4) convergence on 3D Q3 hex Poisson via PETSc MatShell."""
    PETSc = pytest.importorskip("petsc4py.PETSc")
    from cufem.petsc import MatShell

    degree = 3
    ct = basix.CellType.hexahedron
    be_p = basix.create_tp_element(
        basix.ElementFamily.P, ct, degree, basix.LagrangeVariant.gll_warped
    )
    el_p = basix.ufl.wrap_element(be_p)
    domain = ufl.Mesh(basix.ufl.element("Lagrange", "hexahedron", 1, shape=(3,)))
    V = ufl.FunctionSpace(domain, el_p)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx

    # RHS form L(v) = int f * v dx where u_exact = sin(pi x) sin(pi y) sin(pi z), f = 3 pi^2 u
    f_coeff = ufl.Coefficient(V)
    L_form = (f_coeff * v) * ufl.dx

    opts = CompileOptions(cache_dir=tmp_path)
    op_rhs = compile_form(L_form, mode="residual", scalar_type="float64", compile_options=opts)

    errors: list[float] = []
    for nc in (2, 4):
        coords, coord_dm = _unit_cube_hexes(nc, nc, nc, distort=False)
        dofmap, dof_coords = _build_element_dofmap(coords, coord_dm, be_p, coord_degree=1)
        n_dofs = dof_coords.shape[0]

        xc, yc, zc = dof_coords[:, 0], dof_coords[:, 1], dof_coords[:, 2]
        u_exact = np.sin(np.pi * xc) * np.sin(np.pi * yc) * np.sin(np.pi * zc)
        f_nodal = 3.0 * (np.pi**2) * u_exact

        tol = 1e-6
        bc_dofs = np.where(
            (xc <= tol) | (xc >= 1.0 - tol)
            | (yc <= tol) | (yc >= 1.0 - tol)
            | (zc <= tol) | (zc >= 1.0 - tol)
        )[0].astype(np.int32)

        with (
            MeshGPU(coords, coord_dm, dofmap, num_dofs=n_dofs, bc_dofs=bc_dofs) as mesh,
            MatShell(a, mesh, compile_options=opts) as shell,
        ):
            # Assemble RHS on GPU via cufc residual kernel!
            b_np = op_rhs.apply_numpy(mesh, coeff_arrays={0: f_nodal})
            b_np[bc_dofs] = 0.0

            u_gpu, b_gpu = shell.create_vecs()
            b_gpu.setArray(b_np)
            u_gpu.zeroEntries()

            ksp = PETSc.KSP().create(comm=PETSc.COMM_SELF)
            ksp.setOperators(shell.mat)
            ksp.setType(PETSc.KSP.Type.CG)
            ksp.getPC().setType(PETSc.PC.Type.JACOBI)
            ksp.setTolerances(rtol=1e-12, atol=1e-14, max_it=500)
            ksp.setUp()
            ksp.solve(b_gpu, u_gpu)
            assert ksp.getConvergedReason() > 0

            u_sol = u_gpu.getArray(readonly=True)
            err = float(np.max(np.abs(u_sol - u_exact)))
            errors.append(err)

            ksp.destroy()
            u_gpu.destroy()
            b_gpu.destroy()

    rate = float(np.log2(errors[0] / errors[1]))
    assert rate > 3.7, f"Expected Q3 O(h^4) convergence, got rate={rate:.2f} (errors={errors})"
