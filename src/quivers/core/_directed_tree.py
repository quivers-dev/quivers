"""Log partition over the rooted arborescences of one checked graph."""

from math import log1p
from operator import index

import torch

from quivers._positions import anywhere, demand, depends_on_position, lift
from quivers.core.algebras import BOOLEAN
from quivers.core.spanning import _allowed, tree_partition


__all__: tuple[str, ...] = ()


def directed_tree_log_partition(
    scores: torch.Tensor, root: int | torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Sum directed spanning trees in the log semifield.

    Parameters
    ----------
    scores : torch.Tensor
        A square matrix of log weights with parent on the first axis.
    root : int or torch.Tensor
        The distinguished node, as a scalar integer.
    mask : torch.Tensor
        A Boolean matrix of the same shape. A false entry excludes the edge.

    Returns
    -------
    torch.Tensor
        The scalar log partition, including negative infinity for zero mass.

    Raises
    ------
    ValueError
        If a shape, dtype, root, or admitted log score is outside the
        runtime contract, or if finite arithmetic fails at positive support.
    """
    if (
        scores.ndim != 2
        or scores.shape[0] != scores.shape[1]
        or not scores.is_floating_point()
        or not scores.shape[0]
        or mask.shape != scores.shape
        or mask.dtype != torch.bool
    ):
        raise ValueError(
            "expected nonempty square real scores and an equal Boolean mask"
        )
    if isinstance(root, bool) or (
        isinstance(root, torch.Tensor)
        and (root.ndim != 0 or root.dtype == torch.bool or depends_on_position(root))
    ):
        raise ValueError("the root must be a position-independent scalar integer")
    try:
        node = index(root)
    except TypeError as error:
        raise ValueError("the root must be a scalar integer") from error
    n = scores.shape[0]
    if not 0 <= node < n:
        raise ValueError(f"root {node} is not one of {n} nodes")
    return lift(_partition, "a directed tree log partition", scores, node, mask)


def _partition(scores: torch.Tensor, node: int, mask: torch.Tensor) -> torch.Tensor:
    """Eliminate each graph with any inference position axis made explicit."""
    scores, mask = torch.broadcast_tensors(scores, mask.to(device=scores.device))
    n = scores.shape[-1]
    effective = _allowed(n, node, mask, scores)
    # Each effective positive edge has a simple original path through
    # eliminated nodes. A path contains at most n-1 edges and n-2 pivots,
    # and the latter have nonincreasing incoming column sums. This leaves
    # headroom for both the update intermediates and the accumulated pivots.
    bound = torch.finfo(scores.dtype).max / (16 * n * n) - (log1p(n) + 1)
    values = scores.detach()
    demand(
        (~effective | torch.isneginf(values) | (values.abs() <= bound)).all(
            dim=(-2, -1)
        ),
        lambda: ValueError("an admitted edge log score exceeds the finite tree range"),
    )
    result = tree_partition(scores, node, mask=mask)
    demand(
        torch.isfinite(result) | torch.isneginf(result),
        lambda: ValueError(
            "directed tree log partition left the finite numerical range"
        ),
    )
    if anywhere(torch.isneginf(result)):
        # Check the actual support without consulting the rounded log weights.
        demand(
            ~torch.isneginf(result)
            | ~tree_partition(torch.isfinite(values), node, algebra=BOOLEAN, mask=mask),
            lambda: ValueError("directed tree log partition lost positive support"),
        )
    return result
