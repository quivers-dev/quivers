"""Check the dense evaluator paths for nested reductions and indexing."""

import pytest
import torch

from quivers.dsl import loads
from quivers.qiec.execution import ExecutionFailure


def test_inline_rank_three_reduction_uses_the_full_tensor(monkeypatch):
    program = loads("""
export define reduce(x : Real[Fin 2, Fin 3, Fin 4], mask : Real[Fin 2, Fin 3, Fin 4]) : Real[Fin 2, Fin 3] !{} =
    return logsumexp(exp(x) * mask)
""")
    x = torch.linspace(-1, 1, 24, dtype=torch.float64).reshape(2, 3, 4)
    x.requires_grad_()
    mask = (x > 0).to(x)
    expected = (x.exp() * mask).logsumexp(-1)
    calls = []
    logsumexp = torch.logsumexp

    def observe(value, dim):
        calls.append(tuple(value.shape))
        return logsumexp(value, dim)

    monkeypatch.setattr(torch, "logsumexp", observe)
    actual = program.run("reduce", x, mask).value
    assert calls == [(2, 3, 4)]
    torch.testing.assert_close(actual, expected)
    (gradient,) = torch.autograd.grad(actual.sum(), x)
    (reference,) = torch.autograd.grad(expected.sum(), x)
    torch.testing.assert_close(gradient, reference)


def test_pointwise_tensor_indices_use_one_operation(monkeypatch):
    program = loads("""
export define select_entries(x : Real[Fin 4, Fin 5, Fin 2], r : Int[Fin 2, Fin 3], c : Int[Fin 2, Fin 3]) : Real[Fin 2, Fin 3, Fin 2] !{} =
    return x[r,c]
""")
    x = torch.arange(40, dtype=torch.float64).reshape(5, 4, 2).transpose(0, 1)
    x.requires_grad_()
    rows = torch.tensor([[1, 2, 1], [2, 1, 3]])
    columns = torch.tensor([[0, 4, 0], [3, 0, 1]])
    expected = x[rows, columns]
    seen = []
    getitem = torch.Tensor.__getitem__

    def observe(value, key):
        if isinstance(key, tuple) and len(key) == 2:
            seen.append(tuple(item.shape for item in key))
        return getitem(value, key)

    monkeypatch.setattr(torch.Tensor, "__getitem__", observe)
    actual = program.run("select_entries", x, rows, columns).value
    assert seen == [(rows.shape, columns.shape)]
    torch.testing.assert_close(actual, expected)
    (gradient,) = torch.autograd.grad(actual.sum(), x)
    (reference,) = torch.autograd.grad(expected.sum(), x)
    torch.testing.assert_close(gradient, reference)


@pytest.mark.parametrize(
    ("rows", "columns", "extent"),
    [
        ([0, 4], [5, 0], 5),
        ([4, 0], [5, 0], 4),
        ([4, 0], [0, 5], 4),
    ],
    ids=["column-first", "row-and-column-tie", "row-first"],
)
def test_pointwise_gather_preserves_the_first_invalid_position(rows, columns, extent):
    program = loads("""
export define select_entries(x : Real[Fin 4, Fin 5], r : Int[Fin 2], c : Int[Fin 2]) : Real[Fin 2] !{} =
    return x[r,c]
""")
    with pytest.raises(
        ExecutionFailure, match=f"gather index is outside {extent} slices"
    ):
        program.run("select_entries", torch.zeros(4, 5), rows, columns)
