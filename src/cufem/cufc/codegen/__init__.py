"""CUDA C++ code generation backends for cufc."""

from cufem.cufc.codegen.cuda_emitter import (
    ScalarTypeName,
    cpp_scalar_type,
    emit_constant_array,
    emit_geometry_computation,
    emit_scheduled_dag,
    format_literal,
)
from cufem.cufc.codegen.kernel_simplex import (
    generate_bc_identity_source,
    generate_simplex_cuda_source,
)
from cufem.cufc.codegen.kernel_tensor import generate_tensor_cuda_source

__all__ = [
    "ScalarTypeName",
    "cpp_scalar_type",
    "emit_constant_array",
    "emit_geometry_computation",
    "emit_scheduled_dag",
    "format_literal",
    "generate_bc_identity_source",
    "generate_simplex_cuda_source",
    "generate_tensor_cuda_source",
]
