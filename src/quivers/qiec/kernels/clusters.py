"""Connected components of masked graphs as a tensor kernel.

``connected_components(mask, source, target)`` labels the connected components of
the subgraph of a graph on ``N`` nodes induced by a Boolean mask. The
graph's undirected edges are ``source[e] -- target[e]``; an edge joins
two nodes only when both are in the mask. Node ``i`` of the mask gets the
least index of a node in its component, so the labels of a component are
one node index and label vectors of the same partition are equal; a node
outside the mask gets its own index. With labels in ``[0, N)``,
``scatter_add`` over the labels gives each component's size or mass, and
``gather`` by the labels reads a component's value back at its nodes,
which is how ``std.clusters`` builds cluster statistics and threshold-free
cluster enhancement.

The labels are the fixed point of min-label hooking with pointer jumping
([Shiloach and Vishkin (1982)](https://doi.org/10.1016/0196-6774(82)90008-6)):
every label is a node of the same component with an index no larger than
the node's own; each round sets the label of the larger endpoint label of
every masked edge to the smaller one, and then replaces each label by its
own label until nothing changes. A round that changes nothing leaves every
masked edge with equal labels at both ends, and the least node of a
component labels itself, so the fixed point is the least-index labeling.
The rounds run on whole tensors, batched over the mask's leading axes
(thresholds, resampled statistics), and over many positions the leading
position axis joins the batch.

The labels are integers, with no derivative. No transpile target declares
a spelling.
"""

from __future__ import annotations

import torch

from quivers._positions import demand, lift
from quivers.qiec.tensor_kernels import (
    KernelAbort,
    KernelCall,
    KernelOutput,
    KernelTypeError,
    KernelTyping,
    OperandSpec,
    TensorKernelSpec,
    broadcast_batch,
    split_tensor,
    tensor,
)
from quivers.qiec.types import BOOL, INT, IndexTerm, TypeExpr, render_static

_FAMILY = "clusters"


def _components_rule(typing: KernelTyping) -> TypeExpr:
    """The type of ``connected_components(mask, source, target)``.

    Parameters
    ----------
    typing : KernelTyping
        The operand types.

    Returns
    -------
    TypeExpr
        ``Int`` over the mask's axes, with batch axes joined across the
        operands.

    Raises
    ------
    KernelTypeError
        If the mask is not a Boolean tensor, the endpoints are not Int
        tensors of one edge axis, or the batch axes differ.
    """
    mask_element, mask_axes = split_tensor(
        "connected_components", "mask", typing.operands[0], rank=1
    )
    if mask_element != BOOL:
        raise KernelTypeError(
            "kernel:connected_components:mask",
            f"connected_components takes a Bool mask, not {render_static(mask_element)}",
        )
    ends: list[tuple[IndexTerm, ...]] = []
    for position, name in ((1, "source"), (2, "target")):
        element, axes = split_tensor(
            "connected_components", name, typing.operands[position], rank=1
        )
        if element != INT:
            raise KernelTypeError(
                "kernel:connected_components:edges",
                f"connected_components takes Int node indices as {name}, not "
                f"{render_static(element)}",
            )
        ends.append(axes)
    if ends[0][-1] != ends[1][-1]:
        raise KernelTypeError(
            "kernel:connected_components:edges",
            "connected_components takes source and target over one edge axis, not "
            f"{render_static(ends[0][-1])} and {render_static(ends[1][-1])}",
        )
    batch = broadcast_batch(
        "connected_components", mask_axes[:-1], ends[0][:-1], ends[1][:-1]
    )
    return tensor(INT, (*batch, mask_axes[-1]))


def _shared_active_edges(
    mask: torch.Tensor, source: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The edges between masked nodes, in each row, of a graph every row shares.

    The edges are read from the masked nodes: each masked node's edges
    leaving it, through the edges ordered by their source, are kept where
    their target is masked too. The work is in the masked nodes and their
    degrees rather than in every edge of every row.

    Parameters
    ----------
    mask : torch.Tensor
        Booleans of shape ``(rows, N)``.
    source, target : torch.Tensor
        ``int64`` node indices of shape ``(E,)``, in range.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        The row and the edge index of every edge whose ends are both masked
        in that row.
    """
    nodes = int(mask.shape[1])
    order = torch.argsort(source, stable=True)
    degree = torch.bincount(source, minlength=nodes)
    start = torch.cumsum(degree, 0) - degree
    row, node = mask.nonzero(as_tuple=True)
    leaving = degree[node]
    owner = torch.repeat_interleave(torch.arange(int(node.shape[0])), leaving)
    before = torch.cumsum(leaving, 0) - leaving
    step = torch.arange(int(owner.shape[0])) - before[owner]
    edge = order[start[node[owner]] + step]
    row = row[owner]
    kept = mask[row, target[edge]]
    return row[kept], edge[kept]


def label_components(
    mask: torch.Tensor, source: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    """The least-index component labels of masked subgraphs.

    Parameters
    ----------
    mask : torch.Tensor
        Booleans of shape ``(..., N)``.
    source, target : torch.Tensor
        Integer node indices of shape ``(..., E)``, the endpoints of the
        undirected edges; their leading axes broadcast with the mask's.

    Returns
    -------
    torch.Tensor
        ``int64`` labels of shape ``(*batch, N)``: for a masked node the
        least index in its component, for any other node its own index.

    Raises
    ------
    KernelAbort
        ``cluster:edge-range`` if an endpoint is not a node, and
        ``cluster:iterations`` if the rounds have not settled after ``N``
        of them, which the hooking rule excludes.
    """
    nodes = int(mask.shape[-1])
    edges = int(source.shape[-1])
    batch = torch.broadcast_shapes(
        mask.shape[:-1], source.shape[:-1], target.shape[:-1]
    )
    rows = batch.numel()
    source = source.to(torch.int64)
    target = target.to(torch.int64)
    in_range = (source >= 0) & (source < nodes) & (target >= 0) & (target < nodes)
    if not bool(in_range.all()):
        raise KernelAbort(
            "cluster:edge-range",
            f"connected_components takes edges between the {nodes} nodes of the mask",
        )
    # the rows' graphs are one disjoint union over rows * nodes nodes, row r
    # holding nodes r * nodes to r * nodes + nodes - 1, so the least index of
    # a component, less its row's offset, is its least node index in the row
    offsets = torch.arange(rows, dtype=torch.int64) * nodes
    labels = torch.arange(rows * nodes, dtype=torch.int64)
    if edges == 0 or nodes == 0:
        return (labels.reshape(rows, nodes) - offsets[:, None]).reshape(*batch, nodes)
    mask = mask.expand(*batch, nodes).reshape(rows, nodes)
    if source.dim() == 1 and target.dim() == 1:
        row, edge = _shared_active_edges(mask, source, target)
        first = offsets[row] + source[edge]
        second = offsets[row] + target[edge]
    else:
        source = source.expand(*batch, edges).reshape(rows, edges)
        target = target.expand(*batch, edges).reshape(rows, edges)
        row, edge = (mask.gather(1, source) & mask.gather(1, target)).nonzero(
            as_tuple=True
        )
        first = offsets[row] + source[row, edge]
        second = offsets[row] + target[row, edge]
    # only the edges between masked nodes join anything, so the rounds run
    # over them and the nodes they touch, numbered in increasing order so
    # that the least number in a component is its least node's
    touched = torch.zeros(rows * nodes, dtype=torch.bool)
    touched[first] = True
    touched[second] = True
    involved = touched.nonzero().squeeze(1)
    number = torch.zeros(rows * nodes, dtype=torch.int64)
    number[involved] = torch.arange(int(involved.shape[0]), dtype=torch.int64)
    first, second = number[first], number[second]
    least = torch.arange(int(involved.shape[0]), dtype=torch.int64)
    for _ in range(nodes + 1):
        ends = (least[first], least[second])
        hooked = least.scatter_reduce(
            0, torch.maximum(*ends), torch.minimum(*ends), "amin", include_self=True
        )
        while True:
            jumped = hooked[hooked]
            if torch.equal(jumped, hooked):
                break
            hooked = jumped
        if torch.equal(hooked, least):
            labels[involved] = involved[least]
            return (labels.reshape(rows, nodes) - offsets[:, None]).reshape(
                *batch, nodes
            )
        least = hooked
    raise KernelAbort(
        "cluster:iterations",
        f"connected_components did not settle in {nodes + 1} rounds",
    )


def _tensor(call: KernelCall, index: int) -> torch.Tensor:
    """An operand of a call, which the typing rule makes a tensor.

    Parameters
    ----------
    call : KernelCall
        The call.
    index : int
        The operand's position.

    Returns
    -------
    torch.Tensor
        The operand.

    Raises
    ------
    ValueError
        If the operand is not a tensor.
    """
    operand = call.operands[index]
    if not isinstance(operand, torch.Tensor):
        raise ValueError(f"operand {index} of connected_components is not a tensor")
    return operand


def _components(call: KernelCall) -> KernelOutput:
    """Run ``connected_components``.

    Parameters
    ----------
    call : KernelCall
        The call.

    Returns
    -------
    KernelOutput
        The labels.

    Raises
    ------
    KernelAbort
        As `label_components` raises.
    ValueError
        If an operand is not a tensor.
    """
    mask, source, target = (_tensor(call, index) for index in range(3))
    nodes = int(mask.shape[-1])
    demand(
        (source >= 0) & (source < nodes) & (target >= 0) & (target < nodes),
        lambda: KernelAbort(
            "cluster:edge-range",
            f"connected_components takes edges between the {nodes} nodes of the mask",
        ),
    )
    return lift(label_components, "connected_components", mask, source, target)


#: The graph kernels.
KERNELS: tuple[TensorKernelSpec, ...] = (
    TensorKernelSpec(
        name="connected_components",
        family=_FAMILY,
        summary="the least node index of each masked node's connected component, "
        "and each other node's own index",
        operands=(
            OperandSpec(name="mask"),
            OperandSpec(name="source"),
            OperandSpec(name="target"),
        ),
        rule=_components_rule,
        implementation=_components,
        gradient="the labels are integers and carry no derivative",
    ),
)


__all__ = ["KERNELS", "label_components"]
