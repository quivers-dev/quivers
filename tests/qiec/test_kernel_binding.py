"""Binding a tensor kernel's options once, and rebinding a call record's operands."""

from __future__ import annotations

import pytest
import torch

from quivers._traced import TracedGraph, trace
from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE, ValueModel
from quivers.continuous._sparse_factor import solve as solve_sparse
from quivers.continuous.sparse import sparse_coo
from quivers.qiec.kernel_application import (
    bound_kernel,
    eager_kernel,
    kernel_spec,
    normalize_options,
    run_kernel,
)
from quivers.qiec.terms import KernelOption
from quivers.qiec.tensor_kernels import KernelCall, KernelTypeError, SingularSystem

import didactic.api as dx


class _Held(ValueModel):
    """A model with one field compared by identity and one by value."""

    tensor: torch.Tensor = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    labels: tuple[str, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


def _spd(size: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    square = torch.randn(size, size, generator=generator, dtype=torch.float64)
    return square @ square.T + size * torch.eye(size, dtype=torch.float64)


def test_rebound_replaces_identity_fields_and_keeps_the_rest() -> None:
    first = torch.zeros(2)
    second = torch.ones(3)
    template = _Held(tensor=first, labels=("a", "b"))
    model = template.rebound(tensor=second)
    assert model.tensor is second
    assert model.labels == ("a", "b")
    assert template.tensor is first
    assert model == _Held(tensor=second, labels=("a", "b"))
    assert model != template


def test_rebound_refuses_a_field_compared_by_value() -> None:
    template = _Held(tensor=torch.zeros(2), labels=("a",))
    with pytest.raises(TypeError, match="compared by identity"):
        template.rebound(labels=("b",))


def test_rebound_refuses_an_unknown_field() -> None:
    template = _Held(tensor=torch.zeros(2), labels=("a",))
    with pytest.raises(TypeError, match="not an opaque field"):
        template.rebound(missing=torch.zeros(1))


def test_rebound_call_record_reads_its_operands() -> None:
    operand = torch.eye(2)
    template = KernelCall(operands=(None,), options={"lower": True})
    call = template.rebound(operands=(operand,))
    assert call.operands[0] is operand
    assert dict(call.options) == {"lower": True}


@pytest.mark.parametrize(
    ("name", "operands", "options"),
    [
        ("cholesky", (_spd(5, 0),), {}),
        ("solve", (_spd(5, 1), torch.arange(5.0, dtype=torch.float64)), {}),
        ("eigh", (_spd(4, 2),), {}),
        ("svd", (_spd(4, 3)[:, :3],), {}),
        (
            "triangular_solve",
            (torch.linalg.cholesky(_spd(4, 4)), torch.ones(4, dtype=torch.float64)),
            {"lower": True},
        ),
    ],
)
def test_bound_kernel_agrees_with_run_kernel(
    name: str,
    operands: tuple[torch.Tensor, ...],
    options: dict[str, bool],
) -> None:
    bound = bound_kernel(name, options)
    expected = run_kernel(
        name,
        operands,
        {
            option.name: option.value
            for option in _normalized(name, options)
            if isinstance(option.value, bool | int | float | str)
        },
    )
    actual = bound(*operands)
    if isinstance(expected, tuple):
        assert isinstance(actual, tuple)
        assert len(actual) == len(expected)
        for got, want in zip(actual, expected, strict=True):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
    else:
        assert isinstance(actual, torch.Tensor)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        eager_kernel(name)(*operands, **options),
        actual,
        rtol=0,
        atol=0,
    )


def _normalized(name: str, options: dict[str, bool]) -> tuple[KernelOption, ...]:
    return normalize_options(kernel_spec(name), options)


def test_bound_kernel_refuses_an_unknown_option_when_bound() -> None:
    with pytest.raises(KernelTypeError, match="has no option"):
        bound_kernel("cholesky", {"upper": True})


@pytest.mark.parametrize("count", (0, 2))
def test_kernel_bindings_refuse_missing_or_surplus_operands(count: int) -> None:
    operands = (torch.eye(2),) * count
    for apply in (bound_kernel("cholesky", {}), eager_kernel("cholesky")):
        with pytest.raises(
            KernelTypeError, match=f"takes 1 operands .* not {count}"
        ) as caught:
            apply(*operands)
        assert caught.value.code == "kernel:cholesky:arity"


def test_bound_kernel_admits_an_omitted_optional_operand() -> None:
    lfilter = bound_kernel("lfilter", {})
    b = torch.tensor([0.5, 0.5], dtype=torch.float64)
    a = torch.ones(1, dtype=torch.float64)
    signal = torch.arange(5, dtype=torch.float64)
    initial = torch.zeros(1, dtype=torch.float64)
    torch.testing.assert_close(lfilter(b, a, signal), lfilter(b, a, signal, initial))


def test_eager_kernel_reuses_one_binding_per_option_set() -> None:
    call = eager_kernel("triangular_solve")
    factor = torch.linalg.cholesky(_spd(3, 5))
    rhs = torch.ones(3, dtype=torch.float64)
    lower = call(factor, rhs, lower=True)
    upper = call(factor.mT, rhs, lower=False)
    torch.testing.assert_close(lower, torch.linalg.solve(factor, rhs))
    torch.testing.assert_close(upper, torch.linalg.solve(factor.mT, rhs))


def test_bound_factorizations_refuse_singular_input_with_the_kernel_code() -> None:
    singular = torch.zeros(3, 3, dtype=torch.float64)
    with pytest.raises(SingularSystem) as cholesky_error:
        bound_kernel("cholesky", {})(singular)
    assert cholesky_error.value.code == "linalg:singular-system"
    assert "cholesky" in str(cholesky_error.value)
    with pytest.raises(SingularSystem, match="solve"):
        bound_kernel("solve", {})(singular, torch.ones(3, dtype=torch.float64))
    with pytest.raises(SingularSystem, match="inverse"):
        bound_kernel("inverse", {})(singular)


def test_bound_kernel_resolves_conjugate_views() -> None:
    matrix = torch.tensor([[1 + 2j, 3 - 1j], [0.5j, 2.0]], dtype=torch.complex128)
    result = bound_kernel("adjoint", {})(matrix)
    assert isinstance(result, torch.Tensor)
    assert not result.is_conj()
    torch.testing.assert_close(result, matrix.mH.resolve_conj())


def _tridiagonal(size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    diagonal = torch.arange(size)
    off = torch.arange(size - 1)
    rows = torch.cat([diagonal, off, off + 1])
    cols = torch.cat([diagonal, off + 1, off])
    values = torch.cat(
        [
            torch.full((size,), 4.0, dtype=torch.float64),
            torch.full((2 * size - 2,), -1.0, dtype=torch.float64),
        ]
    )
    return rows, cols, values


def test_a_host_kernel_is_one_call_of_a_traced_graph() -> None:
    rows, cols, values = _tridiagonal(6)
    solve = bound_kernel("sparse_solve", {"positive_definite": True})
    rhs = torch.arange(6.0, dtype=torch.float64)
    result, graph = trace(solve, (rows, cols, values, rhs))
    assert isinstance(graph, TracedGraph)
    shifted = torch.arange(6.0, dtype=torch.float64) + 1.0
    torch.testing.assert_close(
        graph.replay((rows, cols, values * 2.0, shifted)),
        solve(rows, cols, values * 2.0, shifted),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(result, solve(rows, cols, values, rhs), rtol=0, atol=0)


def test_an_undeclared_host_kernel_is_refused_by_the_tracer() -> None:
    rows, cols, values = _tridiagonal(6)

    def unmarked(
        row: torch.Tensor, col: torch.Tensor, entries: torch.Tensor, rhs: torch.Tensor
    ) -> torch.Tensor:
        matrix = sparse_coo(row, col, entries, 6, 6)
        return solve_sparse(matrix, rhs, positive_definite=True)

    _, graph = trace(unmarked, (rows, cols, values, torch.ones(6, dtype=torch.float64)))
    assert isinstance(graph, str)


def test_a_torch_kernel_is_recorded_as_its_torch_calls() -> None:
    matrix = _spd(4, 7)
    _, graph = trace(bound_kernel("cholesky", {}), (matrix,))
    assert isinstance(graph, TracedGraph)
    assert graph.calls == 1
    assert "check_errors=True" in graph.source
    torch.testing.assert_close(
        graph.replay((_spd(4, 8),)), torch.linalg.cholesky(_spd(4, 8))
    )
