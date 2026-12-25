"""Checked row-wise matrix selections and their gradients."""

from __future__ import annotations

import pytest
import torch

from quivers._positions import map_positions
from quivers.dsl import loads
from quivers.qiec.evaluator import EvaluationError
from quivers.qiec.execution import ExecutionFailure


def test_indexed_categorical_loss_gathers_all_rows_together(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    program = loads(
        """
export define loss[N : Nat, K : Nat](x : Real[Fin N, Fin K], target : Int[Fin N], w : Real[Fin N]) : Real !{} =
    let p = log_softmax(x)
    let selected = for n : Fin N. p[n,target[n]]
    return (0.0 - sum(selected * w)) / max(sum(w), 1.0)
"""
    )
    x = torch.arange(15, dtype=torch.float64).reshape(5, 3).T.requires_grad_()
    target = torch.tensor([3, 0, 3])
    weights = x.new_tensor([1.0, 0.0, 2.0])
    observed: list[tuple[int, tuple[int, ...], tuple[int, ...]]] = []
    gather = torch.Tensor.gather

    def record(value: torch.Tensor, dim: int, index: torch.Tensor) -> torch.Tensor:
        observed.append((dim, tuple(value.shape), tuple(index.shape)))
        return gather(value, dim, index)

    monkeypatch.setattr(torch.Tensor, "gather", record)
    actual = program.run(
        "loss", x, target, weights, static_arguments=("N=3", "K=5")
    ).value
    assert observed == [(1, (3, 5), (3, 1))]
    expected = -(x.log_softmax(-1)[torch.arange(3), target] * weights).sum()
    expected = expected / weights.sum()
    torch.testing.assert_close(actual, expected)
    (gradient,) = torch.autograd.grad(actual, x)
    (reference,) = torch.autograd.grad(expected, x)
    torch.testing.assert_close(gradient, reference)


@pytest.mark.parametrize("invalid", [-1, 3])
def test_dense_row_gather_checks_column_bounds(invalid: int) -> None:
    program = loads(
        """
export define selected(x : Real[Fin 2, Fin 3], columns : Int[Fin 2]) : Real[Fin 2] !{} =
    return for i : Fin 2. x[i,columns[i]]
"""
    )
    with pytest.raises(ExecutionFailure, match="gather index is outside 3 slices"):
        program.run("selected", torch.zeros(2, 3), torch.tensor([0, invalid]))


def test_row_gather_preserves_deferred_column_bounds() -> None:
    program = loads(
        """
export define total(x : Real[Fin 2, Fin 3], columns : Int[Fin 2]) : Real !{} =
    let selected = for i : Fin 2. x[i,columns[i]]
    return sum(selected)
"""
    )
    x = torch.arange(6, dtype=torch.float64).reshape(2, 3)
    with pytest.raises(EvaluationError, match="gather index is outside 3 slices"):
        map_positions(
            lambda columns: program.run("total", x, columns).value,
            torch.tensor([[2, 0], [0, -1]]),
        )


def test_row_gather_of_prefix_preserves_extent() -> None:
    program = loads(
        """
export define prefix(x : Real[Fin 3, Fin 2], columns : Int[Fin 3]) : Real[Fin 2] !{} =
    return for i : Fin 2. x[int(i),columns[int(i)]]
"""
    )
    x = torch.arange(6, dtype=torch.float64).reshape(2, 3).T
    # The last column is invalid but lies outside the selected rows.
    columns = torch.tensor([1, 0, 2])
    actual = program.run("prefix", x, columns).value
    torch.testing.assert_close(actual, x[torch.arange(2), columns[:2]])
