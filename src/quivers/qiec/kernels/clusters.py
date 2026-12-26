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

from collections.abc import Callable
from typing import cast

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
from quivers.qiec.types import BOOL, INT, REAL, IndexTerm, TypeExpr
from quivers.qiec.phrases import mention_static, phrase
from quivers.special._native_library import native_operator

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
            phrase(
                "connected_components takes a Bool mask, not ",
                mention_static(mask_element),
            ),
            expected=BOOL,
            actual=mask_element,
        )
    ends: list[tuple[IndexTerm, ...]] = []
    for position, name in ((1, "source"), (2, "target")):
        element, axes = split_tensor(
            "connected_components", name, typing.operands[position], rank=1
        )
        if element != INT:
            raise KernelTypeError(
                "kernel:connected_components:edges",
                phrase(
                    f"connected_components takes Int node indices as {name}, not ",
                    mention_static(element),
                ),
                expected=INT,
                actual=element,
            )
        ends.append(axes)
    if ends[0][-1] != ends[1][-1]:
        raise KernelTypeError(
            "kernel:connected_components:edges",
            phrase(
                "connected_components takes source and target over one edge axis, not ",
                mention_static(ends[0][-1]),
                " and ",
                mention_static(ends[1][-1]),
            ),
        )
    batch = broadcast_batch(
        "connected_components", mask_axes[:-1], ends[0][:-1], ends[1][:-1]
    )
    return tensor(INT, (*batch, mask_axes[-1]))


def _shared_active_endpoints(
    mask: torch.Tensor, source: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The endpoints of active edges in a graph shared by every row.

    The edges are ordered by source. Each masked node reads its outgoing
    edges, and one selection keeps the edges whose targets are masked too.

    Parameters
    ----------
    mask : torch.Tensor
        Booleans of shape ``(rows, N)``.
    source, target : torch.Tensor
        ``int64`` node indices of shape ``(E,)``, in range.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        The endpoints in the disjoint union, where node ``n`` in row
        ``r`` has index ``r * N + n``.
    """
    nodes = int(mask.shape[1])
    order = torch.argsort(source, stable=True)
    degree = torch.bincount(source, minlength=nodes)
    start = degree.cumsum(0) - degree
    row, node = mask.nonzero(as_tuple=True)
    leaving = degree[node]
    owner = torch.repeat_interleave(leaving)
    # Shift each active node's consecutive slots to its span in the sorted edges.
    shift = start[node] + leaving - leaving.cumsum(0)
    edge = order[torch.arange(owner.numel(), device=owner.device) + shift[owner]]
    destination = target[edge]
    kept = mask[row[owner], destination].nonzero().squeeze(1)
    kept_owner = owner[kept]
    offset = row[kept_owner] * nodes
    return offset + node[kept_owner], offset + destination[kept]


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
    # every node labels itself until a component gives it a lesser label
    labels = torch.arange(nodes, dtype=torch.int64).repeat(rows)
    if edges == 0 or nodes == 0:
        return labels.reshape(*batch, nodes)
    mask = mask.expand(*batch, nodes).reshape(rows, nodes)
    # Join every row's graph in one disjoint union. The least index of a
    # component, less its row's offset, is its least node index in that row.
    if source.dim() == 1 and target.dim() == 1:
        first, second = _shared_active_endpoints(mask, source, target)
    else:
        source = source.expand(*batch, edges).reshape(rows, edges)
        target = target.expand(*batch, edges).reshape(rows, edges)
        row, edge = (mask.gather(1, source) & mask.gather(1, target)).nonzero(
            as_tuple=True
        )
        offset = row * nodes
        first = offset + source[row, edge]
        second = offset + target[row, edge]
    # only the edges between masked nodes join anything, so the rounds run
    # over them and the nodes they touch, numbered in increasing order so
    # that the least number in a component is its least node's
    involved = torch.unique(torch.cat((first, second)))
    first = torch.searchsorted(involved, first)
    second = torch.searchsorted(involved, second)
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
            labels[involved] = involved[least] - involved // nodes * nodes
            return labels.reshape(*batch, nodes)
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


def _cluster_t_rule(typing: KernelTyping) -> TypeExpr:
    """Check the internal cluster maximum's subject and edge axes.

    Parameters
    ----------
    typing : KernelTyping
        The checked data, signs, threshold and endpoints.

    Returns
    -------
    TypeExpr
        The scalar real maximum at one sign vector.

    Raises
    ------
    KernelTypeError
        For a mismatched subject or edge axis or an operand of the wrong type.
    """
    name = "cluster_t_maximum"
    data, axes = split_tensor(name, "data", typing.operands[0], rank=2)
    signs, subject = split_tensor(name, "signs", typing.operands[1], rank=1)
    source, edge = split_tensor(name, "source", typing.operands[3], rank=1)
    target, other = split_tensor(name, "target", typing.operands[4], rank=1)
    if (
        data != REAL
        or signs != REAL
        or len(axes) != 2
        or subject != axes[:1]
        or typing.operands[2] != REAL
        or source != INT
        or target != INT
        or len(edge) != 1
        or edge != other
    ):
        raise KernelTypeError(
            "kernel:cluster_t_maximum:operands",
            "cluster t maximum takes real subject data and signs, a real "
            "threshold, and integer endpoints on one edge axis",
        )
    return REAL


type _ClusterMaximum = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, float],
    torch.Tensor,
]


def _t_maximum_rows(
    data: torch.Tensor,
    signs: torch.Tensor,
    threshold: torch.Tensor,
    source: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Stream cluster maxima from signed sums at one or many positions.

    Parameters
    ----------
    data : torch.Tensor
        Subject rows by graph node, shared across signs.
    signs : torch.Tensor
        One sign vector or one per mapped position.
    threshold : torch.Tensor
        The scalar threshold shared by the sign vectors.
    source, target : torch.Tensor
        Shared integer edge endpoints.

    Returns
    -------
    torch.Tensor
        The maximum at every position. NaNs decline the optimization and
        leave diagnostics and edge behavior to the original checked null.
    """
    operands = (data, signs, threshold, source, target)
    positions = next(
        (
            value.shape[0]
            for value, rank in zip(operands, (2, 1, 0, 1, 1), strict=True)
            if value.ndim > rank
        ),
        None,
    )
    if (
        data.ndim != 2
        or signs.ndim not in (1, 2)
        or threshold.ndim != 0
        or source.ndim != 1
        or target.ndim != 1
        or signs.shape[-1] < 2
        or signs.shape[-1] != data.shape[0]
        or data.shape[-1] == 0
        or source.shape != target.shape
        or torch.autograd.forward_ad._current_level >= 0
        or any(
            type(value) is not torch.Tensor
            or value.device.type != "cpu"
            or value.layout != torch.strided
            or value.is_neg()
            or value.requires_grad
            for value in operands
        )
        or data.dtype != torch.float64
        or signs.dtype != torch.float64
        or threshold.dtype != torch.float64
        or source.dtype != torch.int64
        or target.dtype != torch.int64
    ):
        shape = () if positions is None else (positions,)
        return torch.full(shape, float("nan"), dtype=torch.float64, device="cpu")

    native = cast(_ClusterMaximum, native_operator("quivers_clusters", "t_maximum"))
    scores = (signs.reshape(-1, signs.shape[-1]) @ data).contiguous()
    squares = data.square().sum(0)
    count = data.new_full((), signs.shape[-1])
    degrees = count - 1.0
    # Compute the checked expression with the same tensor operations.
    # Even a last-bit difference in a square root can change the set of
    # active nodes. Reuse the sums and at most one block of scratch.
    block = max(1, (1 << 16) // data.shape[-1])
    buffer = torch.empty_like(scores[:block])
    for tile in scores.split(block):
        tile.div_(count)
        scratch = buffer[: tile.shape[0]]
        torch.square(tile, out=scratch)
        scratch.mul_(count)
        torch.sub(squares, scratch, out=scratch)
        scratch.div_(degrees)
        scratch.div_(count)
        torch.sqrt(scratch, out=scratch)
        tile.div_(scratch)
    maxima = native(scores, source.contiguous(), target.contiguous(), float(threshold))
    return maxima.reshape(signs.shape[:-1])


def _cluster_t_maximum(call: KernelCall) -> KernelOutput:
    """Run the internal cluster maximum underneath the position mapping.

    Parameters
    ----------
    call : KernelCall
        The checked cluster t operands.

    Returns
    -------
    KernelOutput
        One maximum per position, with a NaN requesting checked evaluation.
    """
    data, signs, threshold, source, target = (
        _tensor(call, index) for index in range(5)
    )
    return lift(
        _t_maximum_rows, "cluster_t_maximum", data, signs, threshold, source, target
    )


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
    TensorKernelSpec(
        name="cluster_t_maximum",
        family=_FAMILY,
        summary="streamed maximum cluster mass of a checked one-sample t statistic",
        operands=(
            OperandSpec(name="data"),
            OperandSpec(name="signs"),
            OperandSpec(name="threshold"),
            OperandSpec(name="source"),
            OperandSpec(name="target"),
        ),
        rule=_cluster_t_rule,
        implementation=_cluster_t_maximum,
        surface=False,
    ),
)


__all__ = ["label_components"]
