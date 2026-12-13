"""UFL symbolic preprocessing and Basix tabulation frontend."""

from cufem.cufc.frontend.basix_tables import (
    ElementTable,
    QuadratureRule,
    TensorProductTable,
    build_quadrature_rule,
    extract_basix_element,
    tabulate_element,
)
from cufem.cufc.frontend.ufl_analysis import (
    FormMode,
    FormSpec,
    IntegralSpec,
    SubdomainId,
    analyze_form,
    cell_type_from_name,
    extract_block_forms,
    is_simplex_cell,
    is_tensor_product_cell,
    prepare_action_form,
    prepare_adjoint_action_form,
    prepare_jacobian_action_form,
)

__all__ = [
    "ElementTable",
    "FormMode",
    "FormSpec",
    "IntegralSpec",
    "QuadratureRule",
    "SubdomainId",
    "TensorProductTable",
    "analyze_form",
    "build_quadrature_rule",
    "cell_type_from_name",
    "extract_basix_element",
    "extract_block_forms",
    "is_simplex_cell",
    "is_tensor_product_cell",
    "prepare_action_form",
    "prepare_adjoint_action_form",
    "prepare_jacobian_action_form",
    "tabulate_element",
]
