"""cufem: GPU-resident matrix-free FEM library powered by the cufc CUDA Form Compiler."""

from importlib.metadata import PackageNotFoundError, version

from cufem.cufc.frontend import (
    ElementTable,
    FormMode,
    FormSpec,
    IntegralSpec,
    QuadratureRule,
    SubdomainId,
    TensorProductTable,
    analyze_form,
    build_quadrature_rule,
    extract_block_forms,
    prepare_action_form,
    prepare_adjoint_action_form,
    prepare_jacobian_action_form,
    tabulate_element,
)
from cufem.cufc.ir import (
    CoeffEvalSpec,
    DependencyKind,
    DiagonalTermSpec,
    GeometryRequirements,
    KernelIR,
    MemorySpace,
    OpKind,
    ParallelAxis,
    ScalarGraph,
    TestFluxSpec,
    lower_integral_to_ir,
)
from cufem.cufc.jit import (
    CompiledKernel,
    CompileOptions,
    DeviceInfo,
    KernelStats,
    compile_cuda_kernel,
    get_device_info,
)
from cufem.cufc.optimize import (
    DofmapLayout,
    ExecutionStrategy,
    LaunchPlan,
    ScheduledGraph,
    schedule_graph,
    select_launch_plan,
)
from cufem.profiling import ProfileReport, benchmark_operator, nvtx_range
from cufem.profiling.autotune import TuneConfig, TuneResult, autotune_form
from cufem.runtime import (
    BoundOperator,
    CapturedOperatorGraph,
    MatrixFreeOperator,
    MeshGPU,
    compile_form,
)

try:
    __version__ = version("cufem")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.1.0"

__all__ = [
    "BoundOperator",
    "CapturedOperatorGraph",
    "CoeffEvalSpec",
    "CompileOptions",
    "CompiledKernel",
    "DependencyKind",
    "DeviceInfo",
    "DiagonalTermSpec",
    "DofmapLayout",
    "ElementTable",
    "ExecutionStrategy",
    "FormMode",
    "FormSpec",
    "GeometryRequirements",
    "IntegralSpec",
    "KernelIR",
    "KernelStats",
    "LaunchPlan",
    "MatrixFreeOperator",
    "MemorySpace",
    "MeshGPU",
    "OpKind",
    "ParallelAxis",
    "ProfileReport",
    "QuadratureRule",
    "ScalarGraph",
    "ScheduledGraph",
    "SubdomainId",
    "TensorProductTable",
    "TestFluxSpec",
    "TuneConfig",
    "TuneResult",
    "__version__",
    "analyze_form",
    "autotune_form",
    "benchmark_operator",
    "build_quadrature_rule",
    "compile_cuda_kernel",
    "compile_form",
    "extract_block_forms",
    "get_device_info",
    "lower_integral_to_ir",
    "nvtx_range",
    "prepare_action_form",
    "prepare_adjoint_action_form",
    "prepare_jacobian_action_form",
    "schedule_graph",
    "select_launch_plan",
    "tabulate_element",
]
