"""Tests for built-in GPU profiling telemetry, NVTX markers, and persistent auto-tuner."""

from __future__ import annotations

import json
from pathlib import Path

import basix
import basix.ufl
import numpy as np
import pytest
import ufl

from cufc import (
    CompileOptions,
    MeshGPU,
    TuneConfig,
    autotune_form,
    benchmark_operator,
    compile_form,
    nvtx_range,
)
from tests.correctness.test_sum_factorization import _build_element_dofmap, _unit_cube_hexes


def test_nvtx_range_noop_or_active() -> None:
    with nvtx_range("cufc.test.range", color="green"):
        x = 1 + 1
    assert x == 2


@pytest.mark.gpu
def test_benchmark_operator_telemetry_and_json(tmp_path: Path) -> None:
    coords, coord_dm = _unit_cube_hexes(3, 3, 3, distort=True)
    ct = basix.CellType.hexahedron
    be = basix.create_tp_element(
        basix.ElementFamily.P, ct, 3, basix.LagrangeVariant.gll_warped
    )
    dofmap, dof_coords = _build_element_dofmap(coords, coord_dm, be, coord_degree=1)
    n_dofs = dof_coords.shape[0]

    dom = ufl.Mesh(basix.ufl.element("Lagrange", "hexahedron", 1, shape=(3,)))
    V = ufl.FunctionSpace(dom, basix.ufl.wrap_element(be))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx(
        metadata={"quadrature_degree": 5, "quadrature_rule": "gll"}
    )

    op = compile_form(
        a, mode="action", scalar_type="float64", compile_options=CompileOptions(cache_dir=tmp_path)
    )
    with MeshGPU(coords, coord_dm, dofmap, num_dofs=n_dofs, scalar_type="float64") as mesh:
        rep = benchmark_operator(op, mesh, warmup=2, repeats=10)

    assert rep.repeats == 10
    assert 0.0 < rep.min_us <= rep.median_us <= rep.p95_us <= rep.max_us
    assert rep.gdofs_per_sec > 0.0
    assert rep.achieved_gflops > 0.0
    assert rep.achieved_bandwidth_gbs > 0.0
    assert rep.peak_bandwidth_gbs > 0.0
    assert rep.kernel_stats.local_size_bytes == 0
    assert "GDOFs/s" in rep.summary()

    parsed = json.loads(rep.to_json())
    assert parsed["kernel_name"] == op.ir.name
    assert parsed["kernel_stats"]["local_size_bytes"] == 0


@pytest.mark.gpu
def test_autotune_form_searches_caches_and_preserves_numerics(tmp_path: Path) -> None:
    coords, coord_dm = _unit_cube_hexes(3, 3, 3, distort=True)
    ct = basix.CellType.hexahedron
    be = basix.create_tp_element(
        basix.ElementFamily.P, ct, 2, basix.LagrangeVariant.gll_warped
    )
    dofmap, dof_coords = _build_element_dofmap(coords, coord_dm, be, coord_degree=1)
    n_dofs = dof_coords.shape[0]

    dom = ufl.Mesh(basix.ufl.element("Lagrange", "hexahedron", 1, shape=(3,)))
    V = ufl.FunctionSpace(dom, basix.ufl.wrap_element(be))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx(
        metadata={"quadrature_degree": 3, "quadrature_rule": "gll"}
    )

    configs = [
        TuneConfig(cells_per_block=2, min_blocks_per_sm=2),
        TuneConfig(cells_per_block=4, min_blocks_per_sm=2),
        TuneConfig(cells_per_block=8, min_blocks_per_sm=2),
    ]

    with MeshGPU(coords, coord_dm, dofmap, num_dofs=n_dofs, scalar_type="float64") as mesh:
        # First call benchmarks all 3 configs and writes cache
        res1 = autotune_form(
            a,
            mesh,
            mode="action",
            configs=configs,
            warmup=1,
            repeats=5,
            cache_dir=tmp_path,
            use_cache=True,
        )
        assert not res1.from_cache
        assert len(res1.trials) == 3
        assert res1.best_config in configs
        assert res1.best_report.kernel_stats.local_size_bytes == 0
        assert "Winner:" in res1.summary()

        # Second call hits disk cache immediately
        res2 = autotune_form(
            a,
            mesh,
            mode="action",
            configs=configs,
            warmup=1,
            repeats=5,
            cache_dir=tmp_path,
            use_cache=True,
        )
        assert res2.from_cache
        assert res2.best_config == res1.best_config
        assert res2.cache_key == res1.cache_key

        # Auto-tuned operator matches baseline compile_form numerically to machine precision
        base_op = compile_form(a, mode="action", compile_options=CompileOptions(cache_dir=tmp_path))
        x = np.random.default_rng(19).standard_normal(n_dofs)
        np.testing.assert_allclose(
            res2.best_operator.apply_numpy(mesh, x),
            base_op.apply_numpy(mesh, x),
            rtol=1e-12,
            atol=1e-12,
        )
