"""Rank-2 bilinear form lowering into rank-1 diagonal contraction terms."""

from __future__ import annotations

from dataclasses import dataclass

from cufem.cufc.ir.graph import (
    OpKind,
    ScalarGraph,
    differentiate_wrt_terminal,
    prune_graph,
)


@dataclass(frozen=True, slots=True)
class DiagonalTermSpec:
    """Single quadrature-point weight multiplying ``phi_a(x_q) * phi_b(x_q)`` on the diagonal.

    ``test_deriv_axis`` and ``trial_deriv_axis`` are ``None`` for basis values ``phi_i``
    or an integer ``0..tdim-1`` for reference partial derivatives ``d(phi_i)/d(x_hat_d)``.
    Symmetric off-diagonal derivative pairs ``(a, b)`` and ``(b, a)`` are merged into one
    canonical term with ``_axis_key(a) <= _axis_key(b)``.
    ``side`` is ``0`` for cell/exterior/``+`` facet terms and ``1`` for ``-`` facet terms.
    """

    component: int
    test_deriv_axis: int | None
    trial_deriv_axis: int | None
    node_id: int
    side: int = 0


def _axis_key(axis: int | None) -> int:
    return -1 if axis is None else axis


def extract_diagonal_terms(
    graph: ScalarGraph,
    root_id: int,
    *,
    block_diagonal: bool = False,
    block_size: int = 1,
) -> tuple[ScalarGraph, tuple[DiagonalTermSpec, ...]]:
    """Factor a bilinear scalar DAG into pruned diagonal or point-block diagonal weights.

    For a bilinear form ``a(u, v)`` on identical test/trial spaces with block size ``b``:
      - ``block_diagonal=False``: extracts scalar diagonal ``d_{i, c}`` (``component = c``)
      - ``block_diagonal=True``: extracts all ``b x b`` nodal coupling entries
        ``D_{i, r, c}`` in row-major order (``component = r * b + c``).
    Supports cell (``dx``), exterior facet (``ds``), and interior facet (``dS``, matching
    same-side ``+``/``+`` and ``-``/``-`` diagonal contributions).
    """
    test_terms: dict[tuple[int, int, int | None], int] = {}
    trial_terms: dict[tuple[int, int, int | None], int] = {}

    for node in graph.nodes:
        if node.op == OpKind.ARG_VAL:
            arg_num, comp = int(node.meta[0]), int(node.meta[1])
            if arg_num == 0:
                test_terms[(node.side, comp, None)] = node.id
            elif arg_num == 1:
                trial_terms[(node.side, comp, None)] = node.id
        elif node.op == OpKind.ARG_GRAD:
            arg_num, comp, axis = int(node.meta[0]), int(node.meta[1]), int(node.meta[2])
            if arg_num == 0:
                test_terms[(node.side, comp, axis)] = node.id
            elif arg_num == 1:
                trial_terms[(node.side, comp, axis)] = node.id

    # Compute W_{(side, comp_t, comp_s), a, b} and merge symmetric derivative pairs (a, b) + (b, a)
    # since both multiply the exact same scalar basis product B_a(x_q, i) * B_b(x_q, i).
    combined: dict[tuple[int, int, int | None, int | None], int] = {}
    for (side_t, comp_t, ax_t), t_id in sorted(
        test_terms.items(), key=lambda kv: (kv[0][0], kv[0][1], _axis_key(kv[0][2]))
    ):
        d1 = differentiate_wrt_terminal(graph, root_id, t_id)
        if graph.is_zero(d1):
            continue
        for (side_s, comp_s, ax_s), s_id in sorted(
            trial_terms.items(), key=lambda kv: (kv[0][0], kv[0][1], _axis_key(kv[0][2]))
        ):
            if side_s != side_t:
                continue
            if not block_diagonal and comp_s != comp_t:
                continue
            w_id = differentiate_wrt_terminal(graph, d1, s_id)
            if graph.is_zero(w_id):
                continue
            out_comp = (comp_t * block_size + comp_s) if block_diagonal else comp_t
            if _axis_key(ax_t) <= _axis_key(ax_s):
                key = (side_t, out_comp, ax_t, ax_s)
            else:
                key = (side_t, out_comp, ax_s, ax_t)
            if key in combined:
                combined[key] = graph.op(OpKind.ADD, combined[key], w_id)
            else:
                combined[key] = w_id

    ordered_keys = sorted(
        combined.keys(),
        key=lambda k: (k[0], k[1], _axis_key(k[2]), _axis_key(k[3])),
    )
    active_keys = [k for k in ordered_keys if not graph.is_zero(combined[k])]
    raw_roots = tuple(combined[k] for k in active_keys)

    pruned_graph, new_roots = prune_graph(graph, raw_roots)
    specs = tuple(
        DiagonalTermSpec(
            component=k[1],
            test_deriv_axis=k[2],
            trial_deriv_axis=k[3],
            node_id=new_id,
            side=k[0],
        )
        for k, new_id in zip(active_keys, new_roots, strict=True)
    )
    return pruned_graph, specs
