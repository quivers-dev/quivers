"""Checked matrix multiplication preserves common precision and gradients."""

from fractions import Fraction

import pytest
import torch

from quivers.core.exact import exact_value
from quivers.dsl import loads
from quivers.dsl.pure_builtins import _tensor_matmul
from quivers.qiec.entries import invoke_entry
from quivers.qiec.numbers import NumberDomain


@pytest.mark.parametrize(
    "left_dtype,right_dtype",
    [
        (torch.float32, torch.float64),
        (torch.float64, torch.float32),
        (torch.float32, torch.float32),
        (torch.float64, torch.float64),
    ],
)
def test_real_matmul_uses_common_precision_and_original_head_gradients(
    left_dtype, right_dtype
):
    left = torch.tensor([[0.1, 0.7], [-0.2, 0.4]], dtype=left_dtype, requires_grad=True)
    right = torch.tensor([[0.2], [-0.3]], dtype=right_dtype, requires_grad=True)
    result = _tensor_matmul(left, right)
    dtype = torch.promote_types(left_dtype, right_dtype)
    expected = left.to(dtype) @ right.to(dtype)
    assert result.dtype == dtype
    torch.testing.assert_close(result, expected)
    actual = torch.autograd.grad(
        result.square().sum(), (left, right), retain_graph=True
    )
    oracle = torch.autograd.grad(expected.square().sum(), (left, right))
    for value, reference in zip(actual, oracle, strict=True):
        torch.testing.assert_close(value, reference)
    assert actual[0].dtype == left_dtype
    assert actual[1].dtype == right_dtype


def test_large_matrix_vector_replay_preserves_derivatives():
    """The two reverse products agree on fresh inputs and higher derivatives."""
    from quivers._traced import TracedGraph, trace

    generator = torch.Generator().manual_seed(750)

    def inputs():
        return tuple(
            torch.randn(
                shape, generator=generator, dtype=torch.float64, requires_grad=True
            )
            for shape in ((4096, 257), (257,))
        )

    def derivatives(value, pair):
        first = torch.autograd.grad(value.square().sum(), pair, create_graph=True)
        second = torch.autograd.grad(first[1].sum(), pair)
        return (*first, *second)

    pair = inputs()
    result, graph = trace(_tensor_matmul, pair)
    assert isinstance(graph, TracedGraph)
    for step in range(2):
        if step:
            pair = inputs()
            result = graph.replay(pair)
        expected = torch.matmul(*pair)
        assert torch.equal(result, expected)
        for got, want in zip(
            derivatives(result, pair), derivatives(expected, pair), strict=True
        ):
            assert torch.equal(got, want)

    matrix, vector = pair
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(vector, torch.ones_like(vector))
        got = graph.replay((matrix, dual))
        want = torch.matmul(matrix, dual)
        assert torch.equal(
            torch.autograd.forward_ad.unpack_dual(got).tangent,
            torch.autograd.forward_ad.unpack_dual(want).tangent,
        )


def test_matmul_does_not_coerce_invalid_integer_real_mixtures():
    with pytest.raises(RuntimeError):
        _tensor_matmul(torch.ones(2, 2, dtype=torch.int64), torch.ones(2, 2))


def _checked_product(left_shape, right_shape):
    def tensor_type(shape):
        return (
            "Real[" + ", ".join(f"Fin {axis}" for axis in shape) + "]"
            if shape
            else "Real"
        )

    batch_shape = right_shape[:-2]
    expression = "matmul(x, y)"
    if batch_shape:
        indices = ", ".join(f"b{axis}" for axis in range(len(batch_shape)))
        binders = "".join(
            f"for b{axis} : Fin {extent}. " for axis, extent in enumerate(batch_shape)
        )
        expression = f"{binders}matmul(x[{indices}], y[{indices}])"
    result_shape = (*left_shape[:-1], *right_shape[len(batch_shape) + 1 :])
    return loads(f"""
export define multiply(x : {tensor_type(left_shape)}, y : {tensor_type(right_shape)}) : {tensor_type(result_shape)} !{{}} =
    return {expression}
""")


@pytest.mark.parametrize(
    ("left_shape", "right_shape"),
    [
        ((32,), (32,)),
        ((32,), (32, 16)),
        ((16, 32), (32,)),
        ((16, 32), (32, 32)),
        ((2, 3, 4, 8), (8, 6)),
        ((3, 4, 8), (3, 8, 6)),
        ((3, 4, 8), (3, 8, 1)),
        ((2, 3, 4, 8), (2, 3, 8, 6)),
    ],
)
def test_checked_matmul_dispatches_one_dense_kernel_and_preserves_gradients(
    monkeypatch, left_shape, right_shape
):
    program = _checked_product(left_shape, right_shape)
    rng = torch.Generator().manual_seed(21)
    # Slicing the last dimension exercises noncontiguous operands.
    inputs = tuple(
        torch.randn((*shape[:-1], 2 * shape[-1]), generator=rng, dtype=torch.float64)[
            ..., ::2
        ].requires_grad_()
        for shape in (left_shape, right_shape)
    )
    matmul = torch.matmul
    calls = []

    def observed(left, right):
        calls.append((tuple(left.shape), tuple(right.shape)))
        return matmul(left, right)

    monkeypatch.setattr(torch, "matmul", observed)
    actual = program.run("multiply", *inputs).value
    expected = matmul(*inputs)
    assert calls == [(left_shape, right_shape)]
    torch.testing.assert_close(actual, expected)
    for observed_grad, expected_grad in zip(
        torch.autograd.grad(actual.square().sum(), inputs),
        torch.autograd.grad(expected.square().sum(), inputs),
        strict=True,
    ):
        torch.testing.assert_close(observed_grad, expected_grad)


def test_checked_matmul_respects_the_float32_domain_under_autocast():
    program = _checked_product((4, 7), (7, 3))
    left = torch.linspace(-1, 1, 28, dtype=torch.float32).reshape(4, 7)
    right = torch.linspace(1, 2, 21, dtype=torch.float32).reshape(7, 3)
    expected = left @ right
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        actual = invoke_entry(
            program.qiec, "multiply", (left, right), numbers=NumberDomain.of(left)
        ).value
    torch.testing.assert_close(actual, expected)


def test_checked_matmul_retains_exact_and_empty_scalar_paths(monkeypatch):
    exact = _checked_product((1, 2), (2, 1))
    empty = _checked_product((3, 0), (0, 2))

    def refused(*_):
        pytest.fail("a scalar contraction reached the dense floating-point kernel")

    monkeypatch.setattr(torch, "matmul", refused)
    result = invoke_entry(
        exact.qiec,
        "multiply",
        ([[Fraction(1, 3), Fraction(1, 2)]], [[Fraction(1, 7)], [Fraction(1, 5)]]),
        numbers=NumberDomain.exact(),
    ).value
    assert exact_value(result) == ((Fraction(31, 210),),)
    left = torch.empty(3, 0, dtype=torch.float64, requires_grad=True)
    right = torch.empty(0, 2, dtype=torch.float64, requires_grad=True)
    result = empty.run("multiply", left, right).value
    torch.testing.assert_close(result, torch.zeros(3, 2, dtype=torch.float64))
    assert not result.requires_grad


def test_checked_partial_contraction_does_not_use_the_full_axis(monkeypatch):
    program = loads("""
export define prefix_dot(x : Real[Fin 3], y : Real[Fin 3]) : Real !{} =
    return sum(for i : Fin 2. x[int(i)] * y[int(i)])
""")

    def refused(*_):
        pytest.fail("a prefix contraction reached the full-axis kernel")

    monkeypatch.setattr(torch, "matmul", refused)
    assert program.run("prefix_dot", [1.0, 2.0, 100.0], [3.0, 4.0, 200.0]).value == 11.0


def test_checked_matmul_falls_back_when_the_dense_kernel_is_unavailable(monkeypatch):
    program = _checked_product((2, 2), (2,))

    def unsupported(*_):
        raise NotImplementedError

    monkeypatch.setattr(torch, "matmul", unsupported)
    result = program.run("multiply", [[2.0, 1.0], [4.0, 3.0]], [1.0, 2.0]).value
    torch.testing.assert_close(result, torch.tensor([4.0, 10.0], dtype=torch.float64))


def test_checked_batched_matmul_preserves_a_batch_prefix():
    program = loads("""
export define prefix(x : Real[Fin 3, Fin 2, Fin 4], y : Real[Fin 3, Fin 4, Fin 2]) : Real[Fin 2, Fin 2, Fin 2] !{} =
    return for i : Fin 2. matmul(x[int(i)], y[int(i)])
""")
    rng = torch.Generator().manual_seed(21)
    x = torch.randn(3, 2, 4, generator=rng, dtype=torch.float64)
    y = torch.randn(3, 4, 2, generator=rng, dtype=torch.float64)
    torch.testing.assert_close(program.run("prefix", x, y).value, x[:2] @ y[:2])


@pytest.mark.parametrize(
    ("left_shape", "right_shape", "result_shape"),
    [
        ((2, 3, 4), (2, 4, 5), (2, 3, 5)),
        ((3, 4), (2, 4, 5), (2, 3, 5)),
        ((4,), (2, 4, 5), (2, 5)),
        ((2, 3, 4, 5), (3, 5, 6), (2, 3, 4, 6)),
    ],
)
def test_checked_complex_batched_matmul_dispatches_and_differentiates(
    monkeypatch, left_shape, right_shape, result_shape
):
    def tensor_type(shape):
        return "Complex[" + ", ".join(f"Fin {size}" for size in shape) + "]"

    program = loads(f"""
export define product(x : {tensor_type(left_shape)}, y : {tensor_type(right_shape)}) : {tensor_type(result_shape)} !{{}} =
    return matmul(x, y)
""")
    rng = torch.Generator().manual_seed(21)
    left = torch.randn(
        left_shape, generator=rng, dtype=torch.complex128, requires_grad=True
    )
    stored = torch.randn(
        (*right_shape[:-2], right_shape[-1], right_shape[-2]),
        generator=rng,
        dtype=torch.complex128,
        requires_grad=True,
    )
    right = stored.mH
    native = torch.matmul
    calls = []

    def observed(a, b):
        calls.append((tuple(a.shape), tuple(b.shape)))
        return native(a, b)

    monkeypatch.setattr(torch, "matmul", observed)
    actual = program.run("product", left, right).value
    expected = native(left, right)
    assert calls == [(left_shape, right_shape)]
    torch.testing.assert_close(actual, expected)
    inputs = (left, stored)
    actual_gradients = torch.autograd.grad(actual.abs().square().sum(), inputs)
    expected_gradients = torch.autograd.grad(expected.abs().square().sum(), inputs)
    torch.testing.assert_close(actual_gradients, expected_gradients)
