"""Capture and replay the native incomplete functions without a region guard."""

from __future__ import annotations

import pytest
import torch

from quivers import special
from quivers._traced import TracedGraph, trace
from quivers.special._native_incomplete import beta_cpu, gamma_cpu


def test_gamma_replay_changes_evaluation_region() -> None:
    """A traced shape-one gamma CDF and its point derivative remain exact."""
    a = torch.ones(4, dtype=torch.float64)
    seed = torch.full_like(a, 0.25, requires_grad=True)
    _, graph = trace(special.gammainc, (a, seed))
    assert isinstance(graph, TracedGraph), graph

    # The replay includes both domain boundaries and the upper-tail
    # fraction region, none of which the trace inputs reached.
    x = torch.tensor(
        [0.0, 0.125, 3.0, torch.inf], dtype=torch.float64, requires_grad=True
    )
    result = graph.call([a, x])
    assert isinstance(result, torch.Tensor)
    (slope,) = torch.autograd.grad(result.sum(), x)
    torch.testing.assert_close(result, -torch.expm1(-x.detach()), rtol=2e-15, atol=0)
    torch.testing.assert_close(slope, torch.exp(-x.detach()), rtol=2e-15, atol=0)


def test_beta_replay_uses_both_orientations() -> None:
    """A traced uniform beta CDF and its point derivative are identity and one."""
    a = torch.ones(4, dtype=torch.float64)
    b = a.clone()
    seed = torch.full_like(a, 0.25, requires_grad=True)
    _, graph = trace(special.betainc, (a, b, seed))
    assert isinstance(graph, TracedGraph), graph

    x = torch.tensor(
        [0.125, 0.375, 0.625, 0.875], dtype=torch.float64, requires_grad=True
    )
    result = graph.call([a, b, x])
    assert isinstance(result, torch.Tensor)
    (slope,) = torch.autograd.grad(result.sum(), x)
    torch.testing.assert_close(result, x.detach(), rtol=2e-15, atol=0)
    torch.testing.assert_close(slope, torch.ones_like(x), rtol=2e-15, atol=0)


@pytest.mark.parametrize("shape_dtype", [torch.float32, torch.float64])
def test_beta_cpu_preserves_promotion_and_point_gradient(
    shape_dtype: torch.dtype,
) -> None:
    """Broadcasted shapes promote the value without promoting the leaf gradient.

    Parameters
    ----------
    shape_dtype : torch.dtype
        The dtype of the shared second shape argument.
    """
    x = torch.tensor(
        [[0.125, 0.375], [0.625, 0.875]], dtype=torch.float32, requires_grad=True
    )
    a = torch.ones_like(x)
    b = torch.full((1, 2), 2.0, dtype=shape_dtype)

    result = special.betainc(a, b, x)
    (slope,) = torch.autograd.grad(result.sum(), x)

    point = x.detach().to(shape_dtype)
    torch.testing.assert_close(result, 1 - (1 - point).square(), rtol=2e-15, atol=0)
    torch.testing.assert_close(slope, 2 * (1 - x.detach()), rtol=0, atol=0)


def test_dispatch_operators_capture_with_torch_compile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fake tensors give both native ops the same output metadata as eager mode."""
    # Dynamo can disable distribution validation for the entire pytest worker.
    distribution = torch.distributions.Distribution
    monkeypatch.setattr(distribution, "_validate_args", distribution._validate_args)

    def evaluate(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compose both dispatcher ops at one dynamic, strided input.

        Parameters
        ----------
        x : torch.Tensor
            Points in the unit interval.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor | None]
            The composed value and the second call's point derivative.
        """
        shapes = torch.ones_like(x)
        lower, _ = gamma_cpu(shapes, x, False, False, False)
        return beta_cpu(shapes, shapes, lower, False, False, True)

    run = torch.compile(evaluate, fullgraph=True, backend="eager")
    x = torch.linspace(0.1, 0.9, 6, dtype=torch.float64).reshape(2, 3).T
    result, slope = run(x)
    assert slope is not None
    torch.testing.assert_close(result, -torch.expm1(-x), rtol=2e-15, atol=0)
    torch.testing.assert_close(slope, torch.ones_like(x), rtol=2e-15, atol=0)


def test_dispatch_refuses_unaligned_shapes() -> None:
    """An internal caller must supply equally shaped broadcast operands."""
    a = torch.ones(1, 2, dtype=torch.float64)
    x = torch.ones(2, 1, dtype=torch.float64)
    with pytest.raises((RuntimeError, ValueError), match="equally shaped float64"):
        gamma_cpu(a, x, False, False, False)
    with pytest.raises((RuntimeError, ValueError), match="equally shaped float64"):
        beta_cpu(x, a, x, False, False, False)
