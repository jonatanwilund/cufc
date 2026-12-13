"""GPU-aware Intermediate Representation (IR) for matrix-free FEM kernels."""

from cufem.cufc.ir.diagonal import DiagonalTermSpec, extract_diagonal_terms
from cufem.cufc.ir.gpu_ir import (
    CoeffEvalSpec,
    GeometryRequirements,
    KernelIR,
    MemorySpace,
    ParallelAxis,
    TestFluxSpec,
    lower_integral_to_ir,
)
from cufem.cufc.ir.graph import (
    DependencyKind,
    OpKind,
    ScalarGraph,
    ScalarNode,
    build_scalar_graph,
    differentiate_wrt_terminal,
    estimate_graph_flops,
    prune_graph,
)
from cufem.cufc.ir.sum_factorization import (
    CoeffSumFactPlan,
    SumFactPlan,
    build_diagonal_1d_tables,
    can_use_sum_factorization,
    plan_sum_factorization,
)

__all__ = [
    "CoeffEvalSpec",
    "CoeffSumFactPlan",
    "DependencyKind",
    "DiagonalTermSpec",
    "GeometryRequirements",
    "KernelIR",
    "MemorySpace",
    "OpKind",
    "ParallelAxis",
    "ScalarGraph",
    "ScalarNode",
    "SumFactPlan",
    "TestFluxSpec",
    "build_diagonal_1d_tables",
    "build_scalar_graph",
    "can_use_sum_factorization",
    "differentiate_wrt_terminal",
    "estimate_graph_flops",
    "extract_diagonal_terms",
    "lower_integral_to_ir",
    "plan_sum_factorization",
    "prune_graph",
]
