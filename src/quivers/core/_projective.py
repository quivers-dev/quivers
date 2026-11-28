"""Inside and outside passes for arc-factored projective dependency trees."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

from quivers._positions import demand
from quivers.core.algebras import LOG_PROB


class _Chart(NamedTuple):
    """The four endpoint item types in increasing span width."""

    left: list[torch.Tensor]
    right: list[torch.Tensor]
    link_left: list[torch.Tensor]
    link_right: list[torch.Tensor]


def _splits(
    left: list[torch.Tensor],
    right: list[torch.Tensor],
    width: int,
    cuts: range,
    gap: int,
) -> torch.Tensor:
    """Read the live diagonals as span-by-split lanes."""
    starts = left[0].numel() - width
    return torch.stack(
        [
            left[cut][:starts]
            + right[width - cut - gap][cut + gap : cut + gap + starts]
            for cut in cuts
        ],
        dim=-1,
    )


def _join(terms: torch.Tensor) -> torch.Tensor:
    """Reduce LogProb rows with a stable derivative even at a large common offset."""
    anchor = terms.detach().amax(dim=-1, keepdim=True)
    anchor = torch.where(torch.isneginf(anchor), 0, anchor)
    return LOG_PROB.join(terms - anchor, -1) + anchor.squeeze(-1)


def _roots(weights: torch.Tensor, chart: _Chart) -> torch.Tensor:
    """Attach the external root once, joining complete halves at its child."""
    n = weights.shape[0] - 1
    return (
        torch.stack(
            [chart.left[head][0] + chart.right[n - head - 1][head] for head in range(n)]
        )
        + weights[n, :n]
    )


def _inside(weights: torch.Tensor) -> tuple[torch.Tensor, _Chart]:
    """Fill incomplete before complete items within each span width."""
    n = weights.shape[0] - 1
    unit = weights.new_zeros(n)
    chart = _Chart([unit], [unit], [unit], [unit])
    words = torch.arange(n, device=weights.device)
    for width in range(1, n):
        start, end = words[:-width], words[width:]
        detached = _join(_splits(chart.right, chart.left, width, range(width), 1))
        chart.link_left.append(detached + weights[end, start])
        chart.link_right.append(detached + weights[start, end])
        chart.left.append(
            _join(_splits(chart.left, chart.link_left, width, range(width), 0))
        )
        chart.right.append(
            _join(_splits(chart.link_right, chart.right, width, range(1, width + 1), 0))
        )
    return _join(_roots(weights, chart)), chart


def _probabilities(terms: torch.Tensor) -> torch.Tensor:
    """Local conditional probabilities, zero for an impossible item."""
    impossible = torch.isneginf(terms).all(dim=-1, keepdim=True)
    safe = torch.where(impossible, 0, terms)
    return torch.where(impossible, 0, safe.softmax(dim=-1))


def _push(
    left: list[torch.Tensor],
    right: list[torch.Tensor],
    adj_left: list[torch.Tensor],
    adj_right: list[torch.Tensor],
    width: int,
    cuts: range,
    gap: int,
    total: torch.Tensor,
) -> None:
    """Distribute the adjoint of one width across its immediate premises."""
    lanes = _probabilities(_splits(left, right, width, cuts, gap)) * total[:, None]
    starts = lanes.shape[0]
    for column, cut in enumerate(cuts):
        shifted = cut + gap
        adj_left[cut][:starts] += lanes[:, column]
        adj_right[width - shifted][shifted : shifted + starts] += lanes[:, column]


def _outside(
    weights: torch.Tensor, chart: _Chart, output_gradient: torch.Tensor
) -> torch.Tensor:
    """Accumulate arc adjoints without retaining the inside split lanes."""
    n = weights.shape[0] - 1
    adjoints = _Chart(*(list(map(torch.zeros_like, items)) for items in chart))
    roots = _probabilities(_roots(weights, chart)) * output_gradient
    result = torch.zeros_like(weights)
    result[n, :n] = roots
    for head in range(n):
        adjoints.left[head][0] += roots[head]
        adjoints.right[n - head - 1][head] += roots[head]

    words = torch.arange(n, device=weights.device)
    for width in range(n - 1, 0, -1):
        start, end = words[:-width], words[width:]
        _push(
            chart.left,
            chart.link_left,
            adjoints.left,
            adjoints.link_left,
            width,
            range(width),
            0,
            adjoints.left[width],
        )
        _push(
            chart.link_right,
            chart.right,
            adjoints.link_right,
            adjoints.right,
            width,
            range(1, width + 1),
            0,
            adjoints.right[width],
        )
        left, right = adjoints.link_left[width], adjoints.link_right[width]
        result[end, start] = left
        result[start, end] = right
        _push(
            chart.right,
            chart.left,
            adjoints.right,
            adjoints.left,
            width,
            range(width),
            1,
            left + right,
        )
    return result


class _TreePartition(torch.autograd.Function):
    """Keep endpoint cells for the first reverse pass, not cubic split lanes."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx, weights: torch.Tensor
    ) -> torch.Tensor:
        """Return the inside result and retain its diagonals for reverse."""
        result, chart = _inside(weights)
        ctx.save_for_backward(
            weights, *(item for diagonal in chart for item in diagonal)
        )
        return result

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx, *grad_outputs: torch.Tensor
    ) -> torch.Tensor:
        """Differentiate once by outside, or rebuild a differentiable inside pass."""
        (output_gradient,) = grad_outputs
        weights, *saved = ctx.saved_tensors  # pyright: ignore[reportAttributeAccessIssue]
        if torch.is_grad_enabled():
            result, _ = _inside(weights)
            (gradient,) = torch.autograd.grad(
                result, weights, output_gradient, create_graph=True
            )
            return gradient
        n = weights.shape[0] - 1
        chart = _Chart(
            saved[:n], saved[n : 2 * n], saved[2 * n : 3 * n], saved[3 * n :]
        )
        return _outside(weights, chart, output_gradient)


def projective_tree_partition(weights: torch.Tensor) -> torch.Tensor:
    """Sum the log weights of single-root projective trees.

    ``weights[head, dependent]`` is a log arc score. The rightmost
    position is an artificial root with exactly one child. Self-arcs
    and incoming root arcs are ignored. Negative infinity disables an
    arc, and the empty tree family has negative-infinite mass and zero
    score derivative.

    Parameters
    ----------
    weights
        A nonempty square floating-point tensor of finite log weights or
        negative infinities, including the artificial root.

    Returns
    -------
    torch.Tensor
        A scalar log partition in the input dtype and device.

    Raises
    ------
    ValueError
        If the input is not an admitted matrix or its finite scores lack
        the working-range bound.
    """
    if weights.ndim != 2 or weights.shape[0] != weights.shape[1] or not weights.numel():
        raise ValueError("projective tree partition requires a nonempty square matrix")
    if not weights.is_floating_point():
        raise ValueError("projective tree partition requires floating-point scores")
    bound = torch.finfo(weights.dtype).max / (4 * weights.shape[0])
    if math.log(weights.shape[0]) >= bound:
        raise ValueError("projective tree count exceeds the working range bound")
    fixed = weights.detach()
    demand(
        torch.isneginf(fixed) | (fixed.abs() <= bound),
        lambda: ValueError(
            "projective tree scores require negative infinity or finite values "
            "within the working range"
        ),
    )
    if weights.shape[0] == 1:
        return LOG_PROB.join(weights[0, :0], 0)
    # Each real word has precisely one incoming arc. Remove a common
    # score from its entire column before the inside and outside passes.
    # This leaves the posterior unchanged and keeps tied split counts
    # visible even when the original common offsets are very large.
    positions = torch.arange(weights.shape[0], device=weights.device)
    ignored = (positions[:, None] == positions) | (positions == positions[-1])
    offsets = fixed.masked_fill(ignored, -math.inf).amax(dim=0)
    offsets = torch.where(torch.isneginf(offsets), 0, offsets)
    return _TreePartition.apply(weights - offsets) + offsets.sum()


__all__: list[str] = []
