"""Checked last-axis matrix reductions and their gradients."""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import loads


def test_logsumexp_reduces_all_rows_together(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    program = loads(
        """
export define normalizers(x : Real[Fin 3, Fin 3]) : Real[Fin 3] !{} =
    return logsumexp(x)
export define loss(x : Real[Fin 3, Fin 3]) : Real !{} =
    return sum(logsumexp(x))
"""
    )
    absent = -float("inf")
    rows = torch.tensor(
        [
            [1000.0, 999.0, absent],
            [absent, absent, absent],
            [-1000.0, -1002.0, -1001.0],
        ],
        dtype=torch.float64,
    )
    x = rows.T.contiguous().T.requires_grad_()
    observed: list[tuple[int, ...]] = []
    logsumexp = torch.logsumexp

    def record(value: torch.Tensor, dim: int | tuple[int, ...]) -> torch.Tensor:
        observed.append(tuple(value.shape))
        return logsumexp(value, dim)

    monkeypatch.setattr(torch, "logsumexp", record)
    normalizers = program.run("normalizers", x).value
    loss = program.run("loss", x).value
    assert observed == [(3, 3), (3, 3)]
    finite = x[[0, 2]].logsumexp(-1)
    expected = torch.stack((finite[0], x.new_tensor(absent), finite[1]))
    torch.testing.assert_close(normalizers, expected)
    assert loss == absent

    row_weights = x.new_tensor([2.0, 3.0, -1.0])
    (vjp,) = torch.autograd.grad(normalizers, x, row_weights, create_graph=True)
    (reference,) = torch.autograd.grad(
        finite, x, row_weights[[0, 2]], create_graph=True
    )
    torch.testing.assert_close(vjp, reference)
    direction = torch.arange(x.numel(), dtype=x.dtype).reshape_as(x)
    (second,) = torch.autograd.grad(vjp, x, direction)
    (reference_second,) = torch.autograd.grad(reference, x, direction)
    torch.testing.assert_close(second, reference_second)

    (loss_gradient,) = torch.autograd.grad(loss, x)
    (reference_loss_gradient,) = torch.autograd.grad(x[[0, 2]].logsumexp(-1).sum(), x)
    torch.testing.assert_close(loss_gradient, reference_loss_gradient)


@pytest.mark.parametrize("operator", ["sum", "mean", "prod", "min", "max"])
def test_dense_matrix_reducers_agree_with_scalar_rows(operator: str) -> None:
    program = loads(
        f"""
export define rows(x : Real[Fin 2, Fin 4]) : Real[Fin 2] !{{}} =
    return {operator}(x)
export define row(x : Real[Fin 4]) : Real !{{}} =
    return {operator}(x)
"""
    )
    # Tied extrema and two zero factors test the reduction's gradient rules.
    x = torch.tensor(
        [[1.0, 2.0, 1.0, 2.0], [0.0, 2.0, 0.0, 2.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    batched = program.run("rows", x).value
    scalar = torch.stack(tuple(program.run("row", row).value for row in x))
    torch.testing.assert_close(batched, scalar)
    weights = x.new_tensor([2.0, -3.0])
    (batched_vjp,) = torch.autograd.grad(batched, x, weights)
    (scalar_vjp,) = torch.autograd.grad(scalar, x, weights)
    torch.testing.assert_close(batched_vjp, scalar_vjp)


def test_reduction_of_a_row_prefix_keeps_its_extent() -> None:
    program = loads(
        """
export define prefix(x : Real[Fin 3, Fin 2]) : Real[Fin 2] !{} =
    return for i : Fin 2. logsumexp(x[int(i)])
"""
    )
    x = torch.arange(6, dtype=torch.float64).reshape(3, 2).requires_grad_()
    actual = program.run("prefix", x).value
    expected = x[:2].logsumexp(-1)
    torch.testing.assert_close(actual, expected)
    (gradient,) = torch.autograd.grad(actual.sum(), x)
    (reference,) = torch.autograd.grad(expected.sum(), x)
    torch.testing.assert_close(gradient, reference)
