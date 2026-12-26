"""The axis-generic tensor kernels against NumPy, SciPy, and finite differences."""

from __future__ import annotations

import itertools
from fractions import Fraction

import numpy as np
import pytest
import scipy.ndimage
from scipy.special import logsumexp
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from quivers._positions import map_positions
from quivers._traced import GraphCache, TracedGraph, signature, trace
from quivers.core.exact import RationalTensor
from quivers.qiec import axis_kernels as K

#: Absolute tolerance for float64 agreement with NumPy and SciPy.
ATOL = 1e-12

_SEGMENT_REDUCTIONS: tuple[K.SegmentReduction, ...] = ("sum", "max", "min")
_PADDINGS: tuple[K.Padding, ...] = ("border", "zeros")


def _data(*shape: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=generator, dtype=torch.float64)


@pytest.mark.parametrize("gradients", [(False, False), (True, True), (True, False)])
def test_worker_product_keeps_fusible_means_visible(monkeypatch, gradients):
    from quivers.core import signal
    from quivers.qiec.primitives import _worker_product

    calls = []
    original = signal._mean_squared_product

    def recording(*args):
        calls.append(True)
        return original(*args)

    def compute(x, h):
        table = _worker_product(x, h)
        return torch.mean(_worker_product(table, table), -1)

    monkeypatch.setattr(signal, "_mean_squared_product", recording)
    monkeypatch.setattr(signal, "_native_squared_product_operator", lambda: None)
    x = _data(1, 8, 1024).requires_grad_(gradients[0])
    h = _data(4, 1, 1024).requires_grad_(gradients[1])
    with torch.set_grad_enabled(any(gradients)):
        _, graph = trace(compute, (x, h))
        assert isinstance(graph, TracedGraph)
        torch.testing.assert_close(graph.call((x, h)), (x * h).square().mean(-1))
    assert calls == [True]


@pytest.mark.parametrize("reverse", [False, True])
def test_tiled_product_keeps_broadcast_reduction_and_two_derivatives(reverse):
    x = _data(1, 7, 5).requires_grad_()
    factor = _data(3, 1, 5)
    operands = (factor, x) if reverse else (x, factor)
    actual = K._bounded_product(*operands, limit=3 * 2 * 5 * 8)
    expected = torch.mul(*operands)
    assert actual.grad_fn is not None
    assert type(actual.grad_fn).__name__ == "_BroadcastProductBackward"

    def check(y):
        (first,) = torch.autograd.grad(y.sin().sum(), x, create_graph=True)
        (second,) = torch.autograd.grad(first.sum(), x)
        return y, first, second

    torch.testing.assert_close(check(actual), check(expected))
    factor.requires_grad_()
    both = K._bounded_product(*operands, limit=1)
    torch.testing.assert_close(
        torch.autograd.grad(both.sum(), operands),
        torch.autograd.grad(torch.mul(*operands).sum(), operands),
    )


def _close(actual: torch.Tensor, expected: np.ndarray) -> None:
    np.testing.assert_allclose(actual.detach().numpy(), expected, rtol=0, atol=ATOL)


@pytest.mark.parametrize("dim", [-1, -2, -3])
@pytest.mark.parametrize(
    ("operator", "reference"),
    [
        ("sum", np.sum),
        ("mean", np.mean),
        ("prod", np.prod),
        ("max", np.max),
        ("min", np.min),
        ("median", np.median),
    ],
)
def test_reductions_match_numpy_on_every_axis(operator, reference, dim):
    for shape in ((3, 4, 5), (3, 4, 6)):
        value = _data(*shape)
        expected = np.asarray(reference(value.numpy(), axis=dim))
        _close(K.reduce_axis(operator, value, dim), expected)


def test_logsumexp_matches_scipy_and_has_zero_gradient_on_empty_mass():
    value = _data(3, 4, 5)
    _close(
        K.reduce_axis("logsumexp", value, -2),
        np.asarray(logsumexp(value.numpy(), axis=-2)),
    )
    dead = torch.full((2, 3), float("-inf"), dtype=torch.float64, requires_grad=True)
    total = K.reduce_axis("logsumexp", dead, -1)
    assert torch.isneginf(total).all()
    total.sum().backward()
    assert dead.grad is not None
    assert torch.equal(dead.grad, torch.zeros_like(dead))


def test_logsumexp_forward_replay_preserves_empty_mass_tangents() -> None:
    weights = torch.tensor([[0.0, 0.0], [-torch.inf, -torch.inf]])
    with torch.no_grad():
        total, graph = trace(
            lambda value: K.reduce_axis("logsumexp", value, -1), (weights,)
        )
        assert isinstance(graph, TracedGraph)
        torch.testing.assert_close(total, torch.logsumexp(weights, dim=-1))
        with torch.autograd.forward_ad.dual_level():
            direction = torch.tensor([[2.0, 4.0], [1.0, 1.0]])
            dual = torch.autograd.forward_ad.make_dual(weights, direction)
            replayed = graph.replay((dual,))
            assert isinstance(replayed, torch.Tensor)
            primal, tangent = torch.autograd.forward_ad.unpack_dual(replayed)
            torch.testing.assert_close(primal, total)
            torch.testing.assert_close(tangent, torch.tensor([3.0, 0.0]))


def test_logsumexp_gradient_replay_rechecks_for_empty_mass() -> None:
    finite = torch.zeros(2, 2, requires_grad=True)
    _, graph = trace(lambda value: K.reduce_axis("logsumexp", value, -1), (finite,))
    assert isinstance(graph, TracedGraph)

    mixed = torch.tensor([[0.0, 0.0], [-torch.inf, -torch.inf]], requires_grad=True)
    total = graph.replay((mixed,))
    assert isinstance(total, torch.Tensor)
    torch.testing.assert_close(total, torch.logsumexp(mixed, dim=-1))
    (gradient,) = torch.autograd.grad(total.sum(), (mixed,))
    torch.testing.assert_close(gradient, torch.tensor([[0.5, 0.5], [0.0, 0.0]]))


def test_median_of_even_axis_is_mean_of_middle_entries():
    value = torch.tensor([[4.0, 1.0, 3.0, 2.0]], dtype=torch.float64)
    assert K.reduce_axis("median", value, -1).item() == 2.5
    with pytest.raises(ValueError, match="real"):
        K.reduce_axis("median", torch.tensor([1, 2, 3]), -1)
    with pytest.raises(ValueError, match="empty"):
        K.reduce_axis("median", torch.zeros(2, 0, dtype=torch.float64), -1)


@pytest.mark.parametrize("dim", [-1, -2])
def test_quantile_matches_numpy_linear(dim):
    value = _data(4, 7)
    for level in (0.0, 0.1, 0.5, 0.73, 1.0):
        expected = np.quantile(value.numpy(), level, axis=dim, method="linear")
        _close(
            K.quantile(value, torch.tensor(level, dtype=torch.float64), dim), expected
        )
    levels = torch.tensor([0.25, 0.5, 0.9], dtype=torch.float64)
    expected = np.quantile(value.numpy(), levels.numpy(), axis=dim, method="linear")
    _close(K.quantile(value, levels, dim), np.moveaxis(expected, 0, value.dim() + dim))


def test_quantile_level_outside_unit_interval_aborts_with_code():
    with pytest.raises(K.TensorKernelAbort) as caught:
        K.quantile(_data(5), torch.tensor(1.5, dtype=torch.float64), -1)
    assert caught.value.code == "tensor-quantile:level"


def test_quantile_gradients():
    value = _data(3, 6).requires_grad_()
    level = torch.tensor(0.37, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda v, q: K.quantile(v, q, -1), (value, level))


@pytest.mark.parametrize("dim", [-1, -2, -3])
def test_scans_match_numpy(dim):
    value = _data(3, 4, 5)
    array = value.numpy()
    _close(K.scan_axis("cumsum", value, dim), np.cumsum(array, axis=dim))
    _close(K.scan_axis("cumprod", value, dim), np.cumprod(array, axis=dim))
    _close(K.scan_axis("cummax", value, dim), np.maximum.accumulate(array, axis=dim))
    _close(K.scan_axis("cummin", value, dim), np.minimum.accumulate(array, axis=dim))
    _close(K.scan_axis("sort", value, dim), np.sort(array, axis=dim, kind="stable"))
    shifted = np.exp(array - array.max(axis=dim, keepdims=True))
    _close(
        K.scan_axis("softmax", value, dim),
        shifted / shifted.sum(axis=dim, keepdims=True),
    )


@pytest.mark.parametrize("dim", [-1, -2])
def test_cumsum_adjoint_for_reduced_axis_uses_one_dense_multiply(dim):
    value = _data(3, 4, 9).requires_grad_()
    compact = _data(*value.sum(dim, keepdim=True).shape, seed=6).requires_grad_()
    cotangent = compact.expand_as(value)
    result = K.scan_axis("cumsum", value, dim)
    oracle = value.cumsum(dim)
    torch.testing.assert_close(result, oracle, atol=0.0, rtol=0.0)
    operations = []

    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            operations.append(func)
            return func(*args, **(kwargs or {}))

    with Observe():
        (gradient,) = torch.autograd.grad(result, value, cotangent, create_graph=True)
    (expected,) = torch.autograd.grad(oracle, value, cotangent, create_graph=True)
    assert torch.ops.aten.mul.Tensor in operations
    assert torch.ops.aten.flip.default not in operations
    assert torch.ops.aten.cumsum.default not in operations
    torch.testing.assert_close(gradient, expected, atol=ATOL, rtol=ATOL)
    derivative = torch.autograd.grad(gradient.square().sum(), compact)
    reference = torch.autograd.grad(expected.square().sum(), compact)
    torch.testing.assert_close(derivative, reference, atol=ATOL, rtol=ATOL)


def test_cumsum_adjoint_accepts_dense_cotangents_and_function_transforms():
    value = _data(3, 4, 9).requires_grad_()
    tangent = _data(3, 4, 9, seed=6)

    def scan(v):
        return K.scan_axis("cumsum", v, -1)

    torch.testing.assert_close(
        torch.autograd.grad(scan(value), value, tangent),
        torch.autograd.grad(value.cumsum(-1), value, tangent),
        atol=0.0,
        rtol=0.0,
    )
    torch.testing.assert_close(
        torch.func.jvp(scan, (value,), (tangent,)),
        torch.func.jvp(lambda v: v.cumsum(-1), (value,), (tangent,)),
        atol=0.0,
        rtol=0.0,
    )
    torch.testing.assert_close(
        torch.vmap(torch.func.grad(lambda v: scan(v).sum()))(value),
        torch.vmap(torch.func.grad(lambda v: v.cumsum(-1).sum()))(value),
        atol=0.0,
        rtol=0.0,
    )


def test_sort_and_argsort_are_stable_in_both_directions():
    value = torch.tensor([2.0, 1.0, 2.0, 1.0, 3.0])
    ascending = K.scan_axis("argsort", value, -1)
    descending = K.scan_axis("argsort", value, -1, descending=True)
    assert ascending.tolist() == np.argsort(value.numpy(), kind="stable").tolist()
    assert descending.tolist() == np.argsort(-value.numpy(), kind="stable").tolist()
    assert K.scan_axis("sort", value, -1, descending=True).tolist() == [
        3.0,
        2.0,
        2.0,
        1.0,
        1.0,
    ]
    with pytest.raises(ValueError, match="no order"):
        K.scan_axis("cumsum", value, -1, descending=True)


def test_topk_keeps_ordered_extremes_and_their_positions():
    value = _data(3, 8)
    values, indices = K.topk(value, 3, -1)
    expected = np.argsort(-value.numpy(), axis=-1, kind="stable")[:, :3]
    assert indices.tolist() == expected.tolist()
    _close(values, np.take_along_axis(value.numpy(), expected, axis=-1))
    low, low_indices = K.topk(value, 2, -2, largest=False)
    expected = np.argsort(value.numpy(), axis=-2, kind="stable")[:2]
    assert low_indices.tolist() == expected.tolist()
    _close(low, np.take_along_axis(value.numpy(), expected, axis=-2))
    with pytest.raises(ValueError, match="keeps 9"):
        K.topk(value, 9, -1)


@pytest.mark.parametrize("dim", [-1, -2])
def test_gather_matches_take_along_axis_and_differentiates(dim):
    value = _data(4, 5).requires_grad_()
    generator = torch.Generator().manual_seed(1)
    shape = (4, 7) if dim == -1 else (9, 5)
    index = torch.randint(0, value.shape[dim], shape, generator=generator)
    expected = np.take_along_axis(value.detach().numpy(), index.numpy(), axis=dim)
    _close(K.gather(value, index, dim), expected)
    assert torch.autograd.gradcheck(lambda v: K.gather(v, index, dim), (value,))


def test_gather_refuses_out_of_range_positions_and_bad_operands():
    value = _data(3, 4)
    with pytest.raises(K.TensorKernelAbort) as caught:
        K.gather(value, torch.tensor([[0], [4], [1]]), -1)
    assert caught.value.code == "tensor-index:range"
    with pytest.raises(K.TensorKernelAbort):
        K.gather(value, torch.tensor([[0], [-1], [1]]), -1)
    with pytest.raises(TypeError, match="Int index"):
        K.gather(value, torch.zeros(3, 1), -1)
    with pytest.raises(ValueError, match="other extents"):
        K.gather(value, torch.zeros(2, 1, dtype=torch.long), -1)
    with pytest.raises(ValueError, match="one rank"):
        K.gather(value, torch.zeros(3, dtype=torch.long), -1)


@pytest.mark.parametrize("dim", [-1, -2])
def test_scatter_add_matches_numpy_and_differentiates(dim):
    target = _data(4, 5).requires_grad_()
    values = _data(4, 5, seed=2)
    values = values.narrow(dim, 0, 3).contiguous().requires_grad_()
    generator = torch.Generator().manual_seed(3)
    index = torch.randint(0, target.shape[dim], values.shape, generator=generator)
    expected = target.detach().numpy().copy()
    for position in itertools.product(*(range(extent) for extent in values.shape)):
        destination = list(position)
        destination[dim] = int(index[position])
        expected[tuple(destination)] += values[position].item()
    _close(K.scatter_add(target, index, values, dim), expected)
    assert torch.autograd.gradcheck(
        lambda t, v: K.scatter_add(t, index, v, dim), (target, values)
    )
    with pytest.raises(K.TensorKernelAbort) as caught:
        K.scatter_add(target, torch.full_like(index, 9), values, dim)
    assert caught.value.code == "tensor-index:range"


@pytest.mark.parametrize("operator", ["sum", "max", "min"])
@pytest.mark.parametrize("dim", [-1, -2])
def test_segment_reductions_match_loops(operator, dim):
    values = _data(6, 7)
    extent = values.shape[dim]
    segments = torch.tensor([0, 2, 0, 3, 2, 0, 3][:extent])
    count = 5
    result = K.segment_reduce(operator, values, segments, count, dim)
    moved = values.movedim(dim, 0).numpy()
    combine = {"sum": np.sum, "max": np.max, "min": np.min}[operator]
    identity = {"sum": 0.0, "max": -np.inf, "min": np.inf}[operator]
    rows = []
    for segment in range(count):
        members = moved[segments.numpy() == segment]
        rows.append(
            combine(members, axis=0)
            if len(members)
            else np.full(moved.shape[1:], identity)
        )
    _close(result, np.moveaxis(np.stack(rows), 0, values.dim() + dim))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_vector_segment_sum_preserves_input_order_and_replay(dtype):
    """Cancellation, signed zeros and exceptional entries survive a scatter."""
    values = torch.tensor(
        [1.0e25, -0.0, 1.0, -1.0e25, 4.5, torch.inf, -torch.inf, torch.nan],
        dtype=dtype,
    )
    ids = torch.tensor([2, 1, 2, 2, 2, 0, 0, 3])

    def segment(x, index):
        return K.segment_reduce("sum", x, index, 5, -1)

    cache = GraphCache()

    def score(x, index):
        args = (x, index)
        return cache.call(segment, signature(args), segment, args)

    with torch.no_grad():
        for x, index in ((values, ids), (values.flip(0), ids.flip(0))):
            result = score(x, index)
            assert isinstance(result, torch.Tensor)
            expected = x.new_zeros(5).index_add(0, index, x)
            torch.testing.assert_close(result, expected, atol=0, rtol=0, equal_nan=True)
            assert torch.equal(torch.signbit(result), torch.signbit(expected))
        (graph,) = cache.entries(segment).values()
        assert isinstance(graph, TracedGraph)
        with pytest.raises(K.TensorKernelAbort) as caught:
            score(values, ids - 1)
        assert caught.value.code == "tensor-index:range"
    finite = torch.arange(ids.numel(), dtype=dtype, requires_grad=True)
    result = segment(finite, ids)
    expected = finite.new_zeros(5).index_add(0, ids, finite)
    assert torch.equal(result, expected)
    assert torch.equal(
        torch.autograd.grad(result.square().sum(), finite)[0],
        torch.autograd.grad(expected.square().sum(), finite)[0],
    )


def test_segment_reductions_differentiate_and_refuse_bad_ids():
    values = _data(3, 6).requires_grad_()
    segments = torch.tensor([1, 0, 1, 2, 2, 0])
    for operator in _SEGMENT_REDUCTIONS:

        def reduced(v: torch.Tensor, op: K.SegmentReduction = operator) -> torch.Tensor:
            return K.segment_reduce(op, v, segments, 3, -1)

        assert torch.autograd.gradcheck(reduced, (values,))
    with pytest.raises(K.TensorKernelAbort) as caught:
        K.segment_reduce("sum", values, torch.tensor([0, 1, 2, 3, 0, 0]), 3, -1)
    assert caught.value.code == "tensor-index:range"
    with pytest.raises(ValueError, match="one segment id per entry"):
        K.segment_reduce("sum", values, torch.tensor([0, 1]), 3, -1)
    integers = torch.tensor([3, 1, 2])
    assert K.segment_reduce(
        "max", integers, torch.tensor([0, 0, 0]), 2, -1
    ).tolist() == [
        3,
        torch.iinfo(torch.int64).min,
    ]


@pytest.mark.parametrize("dim", [-1, -2, -3])
def test_window_matches_slicing_for_computed_starts(dim):
    value = _data(5, 6, 7)
    extent = value.shape[dim]
    for start in range(extent - 3 + 1):
        expected = np.take(value.numpy(), range(start, start + 3), axis=dim)
        _close(K.window(value, torch.tensor(start), 3, dim), expected)
    starts = torch.tensor([[0, 2], [1, extent - 3]])
    stacked = K.window(value, starts, 3, dim)
    assert stacked.shape[:2] == (2, 2)
    for row, column in itertools.product(range(2), range(2)):
        expected = K.window(value, starts[row, column], 3, dim)
        assert torch.equal(stacked[row, column], expected)


def test_window_refuses_out_of_range_bounds_before_indexing():
    value = _data(4, 6)
    for start in (-1, 4, 100):
        with pytest.raises(K.TensorKernelAbort) as caught:
            K.window(value, torch.tensor(start), 3, -1)
        assert caught.value.code == "tensor-slice:range"
    with pytest.raises(ValueError, match="slice of 0"):
        K.window(value, torch.tensor(0), 0, -1)
    with pytest.raises(ValueError, match="slice of 7"):
        K.window(value, torch.tensor(0), 7, -1)
    with pytest.raises(TypeError, match="Int index"):
        K.window(value, torch.tensor(0.0), 2, -1)


def test_window_differentiates():
    value = _data(3, 8).requires_grad_()
    starts = torch.tensor([0, 3, 5])
    assert torch.autograd.gradcheck(lambda v: K.window(v, starts, 3, -1), (value,))


@pytest.mark.parametrize("starts", [[], [0], [[3, 1], [3, 5]]])
def test_vector_windows_accumulate_overlapping_and_repeated_samples(starts):
    signal = _data(16)[::2].requires_grad_()
    index = torch.tensor(starts, dtype=torch.long)
    actual = K.window(signal, index, 3, -1)
    expected = signal[index[..., None] + torch.arange(3)]
    torch.testing.assert_close(actual, expected)
    weights = torch.arange(actual.numel(), dtype=signal.dtype).reshape_as(actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, signal, weights),
        torch.autograd.grad(expected, signal, weights),
    )


def test_concat_along_any_axis():
    parts = (_data(2, 3, 4), _data(2, 5, 4, seed=1))
    _close(K.concat(parts, -2), np.concatenate([p.numpy() for p in parts], axis=-2))
    with pytest.raises(RuntimeError):
        K.concat(parts, -1)
    with pytest.raises(ValueError, match="two or more"):
        K.concat(parts[:1], -1)


@pytest.mark.parametrize(
    ("padding", "mode"), [("border", "nearest"), ("zeros", "grid-constant")]
)
@pytest.mark.parametrize(
    "extents", [(5,), (5, 4), (5, 4, 3), (5, 4, 3, 2), (1,), (1, 4), (3, 1, 2)]
)
def test_multilinear_interpolation_matches_scipy(padding, mode, extents):
    rank = len(extents)
    grid = _data(*extents)
    generator = torch.Generator().manual_seed(4)
    points = torch.rand(17, rank, generator=generator, dtype=torch.float64)
    points = points * (torch.tensor(extents, dtype=torch.float64) + 2) - 1.5
    expected = scipy.ndimage.map_coordinates(
        grid.numpy(), points.numpy().T, order=1, mode=mode, cval=0.0
    )
    _close(K.interpolate(grid, points, padding=padding), expected)


def test_interpolation_carries_channels_and_point_batches():
    grid = _data(4, 5, 3)
    points = torch.tensor([[[0.5, 1.25], [3.0, 4.0]]], dtype=torch.float64)
    result = K.interpolate(grid, points, padding="zeros")
    assert result.shape == (1, 2, 3)
    for channel in range(3):
        expected = scipy.ndimage.map_coordinates(
            grid[..., channel].numpy(),
            points.reshape(-1, 2).numpy().T,
            order=1,
            mode="grid-constant",
        )
        _close(result[..., channel].reshape(-1), expected)


def test_nearest_interpolation_reads_closest_point():
    grid = _data(6)
    points = torch.tensor([[0.2], [2.7], [5.4], [7.0]], dtype=torch.float64)
    result = K.interpolate(grid, points, padding="zeros", order="nearest")
    assert result.tolist() == [grid[0].item(), grid[3].item(), grid[5].item(), 0.0]


@pytest.mark.parametrize("extents", [(6,), (4, 5), (3, 4, 2), (3, 2, 2, 3), (1, 4)])
def test_interpolation_gradients_in_values_and_coordinates(extents):
    grid = _data(*extents).requires_grad_()
    generator = torch.Generator().manual_seed(len(extents))
    points = torch.rand(3, len(extents), generator=generator, dtype=torch.float64)
    points = (
        points * (torch.tensor(extents, dtype=torch.float64) + 1) - 1.0
    ).requires_grad_()
    for padding in _PADDINGS:

        def read(
            g: torch.Tensor, p: torch.Tensor, mode: K.Padding = padding
        ) -> torch.Tensor:
            return K.interpolate(g, p, padding=mode)

        assert torch.autograd.gradcheck(read, (grid, points))


def test_interpolation_refuses_bad_coordinates():
    with pytest.raises(ValueError, match="3 coordinates of a rank-2"):
        K.interpolate(
            _data(3, 3), torch.zeros(2, 3, dtype=torch.float64), padding="zeros"
        )
    with pytest.raises(ValueError, match="last axis"):
        K.interpolate(_data(3), torch.tensor(1.0), padding="zeros")


def test_interpolation_at_one_point_of_a_scalar_grid_returns_a_scalar() -> None:
    grid = torch.tensor([1.0, 3.0], dtype=torch.float64)
    point = torch.tensor([0.25], dtype=torch.float64, requires_grad=True)
    actual = K.interpolate(grid, point, padding="border")
    assert actual.shape == ()
    assert actual.item() == 1.5
    (gradient,) = torch.autograd.grad(actual, point)
    assert gradient.tolist() == [2.0]


def test_compact_equals_python_filter_on_random_masks():
    generator = torch.Generator().manual_seed(5)
    for _ in range(25):
        mask = torch.rand(3, 9, generator=generator) < 0.4
        values = _data(3, 9, 2)
        kept, count, valid = K.compact(mask, values, 9)
        for row in range(3):
            expected = [
                values[row, entry].tolist()
                for entry in range(9)
                if bool(mask[row, entry])
            ]
            assert int(count[row]) == len(expected)
            assert kept[row, : len(expected)].tolist() == expected
            assert not kept[row, len(expected) :].any()
            assert valid[row].tolist() == [slot < len(expected) for slot in range(9)]


def test_compact_overflow_aborts_and_gradient_reaches_kept_values():
    mask = torch.tensor([True, False, True, True])
    values = _data(4).requires_grad_()
    with pytest.raises(K.TensorKernelAbort) as caught:
        K.compact(mask, values, 2)
    assert caught.value.code == "tensor-compact:capacity"
    kept, count, _ = K.compact(mask, values, 6)
    assert kept.shape == (6,) and int(count) == 3
    (kept * torch.arange(1, 7)).sum().backward()
    assert values.grad is not None
    assert values.grad.tolist() == [1.0, 0.0, 2.0, 3.0]
    with pytest.raises(ValueError, match="Boolean"):
        K.compact(mask.long(), values, 4)


def test_runs_equal_groupby():
    generator = torch.Generator().manual_seed(6)
    labels = torch.randint(0, 3, (4, 12), generator=generator)
    starts, lengths, values, count, valid = K.runs(labels, 12)
    for row in range(4):
        expected = []
        position = 0
        for label, group in itertools.groupby(labels[row].tolist()):
            size = len(list(group))
            expected.append((position, size, label))
            position += size
        assert int(count[row]) == len(expected)
        got = list(
            zip(
                starts[row].tolist(),
                lengths[row].tolist(),
                values[row].tolist(),
                strict=True,
            )
        )[: len(expected)]
        assert got == expected
        assert valid[row].tolist() == [slot < len(expected) for slot in range(12)]
    with pytest.raises(K.TensorKernelAbort) as caught:
        K.runs(torch.tensor([0, 1, 0, 1]), 3)
    assert caught.value.code == "tensor-runs:capacity"


def test_kernels_under_many_positions_equal_one_position_at_a_time():
    """Batching: a kernel evaluated at many positions under vmap equals the loop."""
    positions = _data(6, 5, seed=7)
    weights = _data(5, seed=8)

    def statistic(point: torch.Tensor) -> torch.Tensor:
        median = K.reduce_axis("median", point, -1)
        start = (point[0] > 0).long()
        window = K.window(point, start, 3, -1).sum()
        kept, count, _ = K.compact(point > 0, point, 5)
        spread = K.quantile(point, torch.tensor(0.75, dtype=point.dtype), -1)
        surface = K.interpolate(
            point.reshape(5, 1), point[:1].abs().unsqueeze(0), padding="border"
        ).sum()
        return median + window + (kept * weights).sum() + count + spread + surface

    mapped = map_positions(statistic, positions)
    looped = torch.stack([statistic(point) for point in positions])
    assert torch.equal(mapped.accepted, torch.ones(6, dtype=torch.bool))
    torch.testing.assert_close(mapped.values, looped, rtol=0, atol=ATOL)


def test_data_checks_under_many_positions_abort_the_run():
    positions = torch.tensor([[0], [7]])

    def statistic(point: torch.Tensor) -> torch.Tensor:
        return K.window(torch.arange(5.0), point[0], 2, -1).sum()

    with pytest.raises(K.TensorKernelAbort):
        map_positions(statistic, positions)


@pytest.mark.parametrize("outside", [-1, 5])
def test_a_gathered_position_out_of_range_aborts_under_many_positions(outside: int):
    value = torch.arange(5.0)

    def statistic(point: torch.Tensor) -> torch.Tensor:
        return K.gather(value, point, -1).sum()

    inside = map_positions(statistic, torch.tensor([[0, 4], [2, 3]]))
    assert inside.values.tolist() == [4.0, 5.0]
    with pytest.raises(K.TensorKernelAbort):
        map_positions(statistic, torch.tensor([[0, 4], [2, outside]]))


def test_scatter_add_keeps_position_diagnostics():
    """The native CPU path evaluates valid rows and diagnoses invalid rows."""
    target = torch.zeros(5)
    values = torch.tensor([1.0, 3.0])

    def statistic(index: torch.Tensor) -> torch.Tensor:
        return K.scatter_add(target, index, values, -1).square().sum()

    scored = map_positions(statistic, torch.tensor([[0, 0], [1, 2]]))
    assert scored.values.tolist() == [16.0, 10.0]
    with pytest.raises(K.TensorKernelAbort) as caught:
        map_positions(statistic, torch.tensor([[0, 0], [1, 5]]))
    assert caught.value.code == "tensor-index:range"


def test_repeated_median_fixture():
    """Siegel's repeated median: slope 1 and intercept 0 on an outlier."""
    x = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
    y = torch.tensor([0.0, 1.0, 2.0, 3.0, 40.0], dtype=torch.float64)
    count = x.shape[0]
    off_diagonal = ~torch.eye(count, dtype=torch.bool)
    rise = y.unsqueeze(0) - y.unsqueeze(1)
    run = x.unsqueeze(0) - x.unsqueeze(1)
    slopes = torch.where(off_diagonal, rise / torch.where(off_diagonal, run, 1.0), 0.0)
    others, _, _ = K.compact(off_diagonal, slopes, count - 1)
    slope = K.reduce_axis("median", K.reduce_axis("median", others, -1), -1)
    intercept = K.reduce_axis("median", y - slope * x, -1)
    assert slope.item() == 1.0
    assert intercept.item() == 0.0


def _sorted_slope_medians(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The original clock calculation with one full sorted row per point."""
    width = x[None, :] - x[:, None]
    rise = y[None, :] - y[:, None]
    valid = width != 0.0
    slopes = torch.where(valid, rise / torch.where(valid, width, 1.0), float("inf"))
    order = slopes.sort(dim=-1).values
    ranks = (valid.sum(-1, keepdim=True) - 1 + torch.arange(2)) // 2
    return (0.5 * order.gather(-1, ranks)).sum(-1)


def test_slope_medians_native_and_tensor_fallback_keep_the_original_ranks(monkeypatch):
    x = torch.tensor([0.0, -0.0, 1.0, 2.0, 3.0], dtype=torch.float64)
    y = torch.tensor([1.0, 9.0, 3.0, 5.0, 7.0], dtype=x.dtype)
    reference = _sorted_slope_medians(x, y)
    native = K._native_slope_medians()
    calls = []
    if native is not None:

        def recording(source, target):
            calls.append(True)
            return native(source, target)

        monkeypatch.setattr(K, "_native_slope_medians", lambda: recording)
        torch.testing.assert_close(
            K._pairwise_slope_medians(x, y), reference, rtol=0.0, atol=0.0
        )
        assert calls == [True]
    monkeypatch.setattr(K, "_native_slope_medians", lambda: None)
    torch.testing.assert_close(
        K._pairwise_slope_medians(x, y), reference, rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        K._pairwise_slope_medians(x.float(), y.float()),
        _sorted_slope_medians(x.float(), y.float()),
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize("values", ["signed-zero", "overflow"])
def test_slope_median_selection_preserves_ieee_rounding(values):
    limit = torch.finfo(torch.float64).max
    if values == "overflow":
        x = torch.tensor([-limit, 0.0, 4.0, limit], dtype=torch.float64)
        y = torch.tensor([limit, 0.0, 4.0, -limit], dtype=x.dtype)
    else:
        x = torch.arange(4, dtype=torch.float64)
        y = torch.tensor([0.0, 0.0, -0.0, -0.0], dtype=x.dtype)
    result = K._pairwise_slope_medians(x, y)
    expected = _sorted_slope_medians(x, y)
    torch.testing.assert_close(result, expected, rtol=0.0, atol=0.0, equal_nan=True)
    valid = ~expected.isnan()
    assert torch.equal(torch.signbit(result[valid]), torch.signbit(expected[valid]))


def test_slope_medians_keep_the_tensor_adjoint_at_ties():
    x = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([1.0, 3.0, 5.0, 7.0, 9.0], dtype=x.dtype, requires_grad=True)
    seed = torch.tensor([-1.0, 2.0, 0.5, -3.0, 1.0], dtype=x.dtype)
    value = K._pairwise_slope_medians(x, y)
    reference = _sorted_slope_medians(x, y)
    torch.testing.assert_close(value, reference, rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        torch.autograd.grad(value, (x, y), seed),
        torch.autograd.grad(reference, (x, y), seed),
        rtol=0.0,
        atol=0.0,
    )


def test_slope_medians_keep_exact_rows_and_refuse_degenerate_coordinates():
    x = RationalTensor([0, 1, 2])
    y = RationalTensor([0, 0, 4])
    exact = K._pairwise_slope_medians(x, y)
    assert isinstance(exact, RationalTensor)
    assert exact.entries.tolist() == [Fraction(1), Fraction(2), Fraction(3)]
    for degenerate in (torch.zeros(0), torch.zeros(1), torch.zeros(3)):
        with pytest.raises(K.TensorKernelAbort, match="distinct") as error:
            K._pairwise_slope_medians(degenerate, degenerate)
        assert error.value.code == "slope-medians:distinct"
    with pytest.raises(K.TensorKernelAbort, match="finite") as error:
        K._pairwise_slope_medians(
            torch.tensor([0.0, float("inf")]), torch.tensor([1.0, 2.0])
        )
    assert error.value.code == "slope-medians:coordinates"


def test_slope_median_degenerate_mapped_rows_keep_their_diagnostic():
    source = torch.tensor([[0.0, 0.0, 1.0], [2.0, 2.0, 2.0]])
    target = torch.tensor([1.0, 2.0, 3.0])
    with pytest.raises(K.TensorKernelAbort) as error:
        map_positions(lambda x: K._pairwise_slope_medians(x, target), source)
    assert error.value.code == "slope-medians:distinct"
