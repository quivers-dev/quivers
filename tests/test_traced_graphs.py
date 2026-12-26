"""Traced graphs replay a function's torch calls exactly, or defer to it.

Each test states what a graph must keep from the function it replays:
values, gradients, errors, branches on data, random draws, custom
backwards, and updates of the tensors it holds. A trace that cannot keep
them is refused and the function runs as it is.
"""

from __future__ import annotations

import ast
import builtins
import sys
import weakref
from types import FrameType

import pytest
import torch

from collections.abc import Callable, Mapping, Sequence
from typing import cast

from torch.distributions import constraints
from torch.fx.experimental.proxy_tensor import make_fx
from torch.overrides import TorchFunctionMode

from quivers._traced import GraphCache, TracedGraph, opaque_call, signature, trace
from quivers.continuous.inline import _normal_builder, _validated_build
from quivers.continuous.measure import _positive_folded_draw
from quivers.continuous.programs import MonadicProgram
from quivers.core import signal
from quivers.dsl import loads
from quivers.effects import joint_plan


class _Owner:
    """An object graphs are kept with."""


def _call(
    cache: GraphCache,
    owner: _Owner,
    fn: Callable[..., torch.Tensor],
    *args: torch.Tensor,
) -> torch.Tensor:
    """Call ``fn`` through the cache with the key of its arguments."""
    return cache.call(owner, signature(args), fn, args)


def _normal_density(
    loc: torch.Tensor, scale: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """A validated normal log density, summed."""
    return torch.distributions.Normal(loc, scale, validate_args=True).log_prob(y).sum()


def test_replay_matches_function_and_gradient() -> None:
    """The graph's value and gradient are the function's, bit for bit."""
    cache, owner = GraphCache(), _Owner()
    loc = torch.randn(5, dtype=torch.float64, requires_grad=True)
    scale = torch.rand(5, dtype=torch.float64) + 0.5
    y = torch.randn(5, dtype=torch.float64)
    _call(cache, owner, _normal_density, loc, scale, y)
    (graph,) = cache.entries(owner).values()
    assert isinstance(graph, TracedGraph)
    for _ in range(3):
        loc2 = torch.randn(5, dtype=torch.float64, requires_grad=True)
        traced = _call(cache, owner, _normal_density, loc2, scale, y)
        (traced_grad,) = torch.autograd.grad(traced, loc2)
        loc3 = loc2.detach().clone().requires_grad_(True)
        eager = _normal_density(loc3, scale, y)
        (eager_grad,) = torch.autograd.grad(eager, loc3)
        assert torch.equal(traced, eager)
        assert torch.equal(traced_grad, eager_grad)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("size,positions", [(1, 1), (7, 1), (257, 1), (7, 2)])
@pytest.mark.parametrize("loc,scale", [(0.0, 1.0), (-1.5, 0.7)])
def test_fixed_normal_plate_replay(
    dtype: torch.dtype, size: int, positions: int, loc: float, scale: float
) -> None:
    """The vector score retains the broadcast law, derivatives and support."""
    from quivers.continuous.inline import make_fixed_normal
    from quivers.continuous.plate import PlateDraw
    from quivers.continuous.spaces import Euclidean

    cache, owner = GraphCache(), _Owner()
    family = make_fixed_normal(loc, scale, Euclidean(name="scalar", dim=1))
    plate = PlateDraw(size, family)
    x = torch.zeros(positions, 1, dtype=dtype)
    shape = (size,) if positions == 1 else (positions, size)
    for start in (-0.2, 0.3):
        value = (
            torch.linspace(start, 0.8, 2 * size * positions, dtype=dtype)[::2]
            .view(shape)
            .requires_grad_()
        )
        actual = _call(cache, owner, plate.log_prob, x, value)
        normal = torch.distributions.Normal(
            torch.full((1, 1), loc, dtype=dtype),
            torch.full((1, 1), scale, dtype=dtype),
        )
        expected = normal.log_prob(value).sum(dim=-1)
        assert torch.equal(actual, expected)
        got = torch.autograd.grad(actual.sum(), value, create_graph=True)[0]
        want = torch.autograd.grad(expected.sum(), value, create_graph=True)[0]
        assert torch.equal(got, want)
        assert torch.equal(
            torch.autograd.grad(got.sum(), value)[0],
            torch.autograd.grad(want.sum(), value)[0],
        )
    (graph,) = cache.entries(owner).values()
    assert isinstance(graph, TracedGraph)
    with torch.no_grad():
        value.fill_(float("nan"))
    with pytest.raises(ValueError, match="support"):
        _call(cache, owner, plate.log_prob, x, value)


def test_joint_replay_uses_the_layout_of_live_scale() -> None:
    """A broadcast scale does not specialize the graph for independent scales."""
    checked = loads(
        """
object Row : FinSet 4

object Values : Real 1

program model(scale : Real[Fin Row]) : Row -> Values
    observe y : Row <- Normal(loc=0.0, scale=scale)
    return y

export model
"""
    )
    program = cast(MonadicProgram, checked.morphism)
    run = torch.zeros(1, dtype=torch.long)
    y = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float64)
    expanded = torch.tensor(0.7, dtype=y.dtype, requires_grad=True).expand(4)
    scale = torch.tensor([1.0, 2.0, 0.3, 0.8], dtype=y.dtype, requires_grad=True)

    for value in (expanded, scale, expanded, scale):
        values = {"scale": value, "y": y}
        actual = program.log_joint(run, values)
        plan = joint_plan.compiled_joint(program, run, values)
        assert isinstance(plan, joint_plan.JointPlan)
        expected = plan.evaluate(run, values)[1]
        assert torch.equal(actual, expected)
        actual_gradient = torch.autograd.grad(actual.sum(), value, retain_graph=True)
        expected_gradient = torch.autograd.grad(
            expected.sum(), value, retain_graph=True
        )
        torch.testing.assert_close(actual_gradient, expected_gradient, atol=0, rtol=0)


def test_failed_guard_raises_function_error() -> None:
    """A value outside the support traced for raises the function's error."""
    cache, owner = GraphCache(), _Owner()
    loc = torch.zeros(3)
    y = torch.zeros(3)
    _call(cache, owner, _normal_density, loc, torch.ones(3), y)
    with pytest.raises(ValueError, match="scale"):
        _call(cache, owner, _normal_density, loc, -torch.ones(3), y)


def test_branch_on_data_follows_new_data() -> None:
    """A branch on tensor data is guarded: other data takes the other branch."""

    def branch(value: torch.Tensor) -> torch.Tensor:
        if bool(value.sum() > 0):
            return value * 2.0
        return value - 1.0

    cache, owner = GraphCache(), _Owner()
    assert torch.equal(
        _call(cache, owner, branch, torch.ones(2)), torch.full((2,), 2.0)
    )
    assert torch.equal(
        _call(cache, owner, branch, -torch.ones(2)), torch.full((2,), -2.0)
    )
    assert torch.equal(
        _call(cache, owner, branch, torch.ones(2) * 3), torch.full((2,), 6.0)
    )


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_cpu_truth_guards_distinguish_nan_and_infinity(dtype: torch.dtype) -> None:
    """The self-comparison accepts infinity and the finite guard rejects it."""

    def classify(values: torch.Tensor) -> torch.Tensor:
        if not bool(torch._is_all_true(values == values)):
            return torch.tensor(0)
        if not bool(torch.isfinite(values.sum())):
            return torch.tensor(1)
        return torch.tensor(2)

    cache, owner = GraphCache(), _Owner()
    for n in (0.0, torch.inf, torch.nan, -torch.inf, 1.0):
        values = torch.tensor([n, 1.0], dtype=dtype)
        if dtype.is_complex:
            values = torch.complex(torch.zeros_like(values.real), values.real)
        assert _call(cache, owner, classify, values).item() == classify(values).item()


@pytest.mark.parametrize("shape", [(), (1,)])
@pytest.mark.parametrize(
    "left,right",
    [
        (torch.lt, torch.lt),
        (torch.le, torch.lt),
        (torch.lt, torch.le),
        (torch.le, torch.le),
    ],
)
def test_host_interval_guard_reads_promoted_endpoints(shape, left, right) -> None:
    """The bounds round to the entry dtype only for a nonscalar entry."""
    lower = torch.tensor(1.0 - 2.0**-36, dtype=torch.float64)
    upper = torch.tensor(2.0 + 2.0**-36, dtype=torch.float64)

    def branch(x: torch.Tensor) -> torch.Tensor:
        inside = torch.logical_and(left(lower, x), right(x, upper))
        return x * (2 if bool(inside) else 3)

    cache, owner = GraphCache(), _Owner()
    for n in (1.5, 1.75, 1.0, 2.0, torch.inf, -torch.inf, torch.nan):
        value = torch.full(shape, n, requires_grad=True, dtype=torch.float32)
        actual = _call(cache, owner, branch, value)
        expected = branch(value)
        torch.testing.assert_close(actual, expected, equal_nan=True)
        assert torch.equal(
            torch.autograd.grad(actual, value)[0],
            torch.autograd.grad(expected, value)[0],
        )
    # One interval read and the result, plus an explicit bool for a row.
    sample = torch.full(shape, 1.5, requires_grad=True, dtype=torch.float32)
    _, graph = trace(branch, (sample,))
    assert isinstance(graph, TracedGraph)
    assert graph.calls <= 3
    _, nested = trace(lambda x: graph.call((x,)), (sample,))
    assert isinstance(nested, TracedGraph)
    assert nested.calls <= 3
    lower.fill_(1.56)
    changed = torch.full(shape, 1.5, dtype=torch.float32, requires_grad=True)
    assert torch.equal(_call(cache, owner, branch, changed), branch(changed))


def test_host_interval_guard_respects_a_narrower_nonscalar_bound() -> None:
    """A rank-zero input rounds to the bounds' dtype before comparison."""
    lower = torch.tensor([1.0], dtype=torch.float32)
    upper = torch.tensor([2.0], dtype=torch.float32)

    def branch(x: torch.Tensor) -> torch.Tensor:
        inside = torch.logical_and(torch.lt(lower, x), torch.lt(x, upper))
        return x if bool(inside) else -x

    cache, owner = GraphCache(), _Owner()
    for n in (1.5, 1.0 + 2.0**-36, 2.0 - 2.0**-36):
        value = torch.tensor(n, dtype=torch.float64)
        assert torch.equal(_call(cache, owner, branch, value), branch(value))


def test_host_interval_guard_keeps_the_mask_for_tensor_consumers() -> None:
    """A returned predicate stays a tensor with the input's axes."""
    lower, upper = torch.tensor(0.0), torch.tensor(2.0)

    def check(value: torch.Tensor) -> torch.Tensor:
        inside = torch.logical_and(torch.lt(lower, value), torch.lt(value, upper))
        return inside if bool(inside) else ~inside

    cache, owner = GraphCache(), _Owner()
    for x in (0.5, 1.5, 2.0):
        value = torch.tensor([x])
        assert torch.equal(_call(cache, owner, check, value), check(value))


@pytest.mark.parametrize("external", [False, True])
def test_host_interval_guard_retains_the_order_of_a_write(external: bool) -> None:
    """A write between comparisons can change the answer."""
    lower, upper = torch.tensor(0.0), torch.tensor(2.0)

    def check(value: torch.Tensor) -> torch.Tensor:
        if not external:
            value = value.clone()
        first = torch.lt(lower, value)
        value.add_(1)
        inside = torch.logical_and(first, torch.lt(value, upper))
        return value if bool(inside) else -value

    cache, owner = GraphCache(), _Owner()
    for n in (-0.5, -0.75, 0.5, 1.5):
        value = torch.tensor([n])
        actual = value.clone()
        assert torch.equal(_call(cache, owner, check, actual), check(value))
        assert torch.equal(actual, value)


def test_cpu_truth_guards_keep_their_tensor_when_another_call_reads_it() -> None:
    """A scalar used for both branching and arithmetic retains its tensor layout."""

    def choose(values: torch.Tensor) -> torch.Tensor:
        equal = torch._is_all_true(values == values)
        finite = torch.isfinite(values.sum())
        if bool(equal) and bool(finite):
            return torch.stack((equal, finite))
        return torch.stack((finite, equal))

    cache, owner = GraphCache(), _Owner()
    for n in (0.0, 2.0, torch.inf, torch.nan, 1.0):
        values = torch.tensor([n, 2.0])
        assert torch.equal(_call(cache, owner, choose, values), choose(values))


def test_overwritten_factor_loses_its_cholesky_proof() -> None:
    """A write can change a traced factor's constraint from true to false."""

    def read_factor(matrix: torch.Tensor, diagonal: torch.Tensor) -> torch.Tensor:
        factor = torch.linalg.cholesky(matrix)
        factor.diagonal().copy_(diagonal)
        total = factor.diagonal().sum()
        return total if bool(constraints.lower_cholesky.check(factor)) else -total

    cache, owner = GraphCache(), _Owner()
    matrix = torch.eye(2)
    positive = torch.tensor([1.0, 3.0])
    negative = torch.tensor([-1.0, 3.0])
    assert _call(cache, owner, read_factor, matrix, positive) == 4.0
    assert _call(cache, owner, read_factor, matrix, negative) == -2.0
    assert _call(cache, owner, read_factor, matrix, positive) == 4.0


def test_random_draws_are_fresh() -> None:
    """A random call replays as a new draw, not as the traced one."""

    def draw(loc: torch.Tensor) -> torch.Tensor:
        return loc + torch.randn(loc.shape, dtype=loc.dtype)

    cache, owner = GraphCache(), _Owner()
    loc = torch.zeros(4, dtype=torch.float64)
    first = _call(cache, owner, draw, loc)
    torch.manual_seed(7)
    second = _call(cache, owner, draw, loc)
    torch.manual_seed(7)
    assert torch.equal(second, draw(loc))
    assert not torch.equal(first, second)


class _Cube(torch.autograd.Function):
    """Cubes its input with a deliberately wrong backward, to be detected."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx, value: torch.Tensor
    ) -> torch.Tensor:
        """Cube."""
        return value**3

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx, *grad_outputs: torch.Tensor
    ) -> torch.Tensor:
        """A constant gradient, unlike the cube's."""
        return grad_outputs[0] * 7.0


def test_custom_backward_survives() -> None:
    """An autograd function replays as one call with its own backward."""

    def cube(value: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, _Cube.apply(value)).sum()

    cache, owner = GraphCache(), _Owner()
    for _ in range(2):
        value = torch.randn(3, requires_grad=True)
        (grad,) = torch.autograd.grad(_call(cache, owner, cube, value), value)
        assert torch.equal(grad, torch.full((3,), 7.0))
    (graph,) = cache.entries(owner).values()
    assert isinstance(graph, TracedGraph)
    assert "pow" not in graph.source


def test_held_tensors_are_read_by_reference() -> None:
    """A parameter updated in place is read anew by the replay."""
    weight = torch.nn.Parameter(torch.ones(3))

    def affine(value: torch.Tensor) -> torch.Tensor:
        return (weight * value).sum()

    cache, owner = GraphCache(), _Owner()
    value = torch.ones(3)
    assert float(_call(cache, owner, affine, value).detach()) == 3.0
    with torch.no_grad():
        weight.mul_(2.0)
    assert float(_call(cache, owner, affine, value).detach()) == 6.0


def test_grad_mode_switches_replay() -> None:
    """A no-grad region inside the function stays without gradient."""

    def detached(value: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            shift = value * 2.0
        return value + shift

    cache, owner = GraphCache(), _Owner()
    for _ in range(2):
        value = torch.ones(2, requires_grad=True)
        (grad,) = torch.autograd.grad(_call(cache, owner, detached, value).sum(), value)
        assert torch.equal(grad, torch.ones(2))


def test_numpy_refuses_the_trace() -> None:
    """A run that hands data to NumPy is refused and runs as it is."""

    def through_numpy(value: torch.Tensor) -> torch.Tensor:
        return torch.from_numpy(value.numpy() * 2.0)

    _, traced = trace(through_numpy, (torch.ones(2),))
    assert isinstance(traced, str)
    cache, owner = GraphCache(), _Owner()
    for scale in (1.0, 3.0):
        assert torch.equal(
            _call(cache, owner, through_numpy, torch.full((2,), scale)),
            torch.full((2,), 2.0 * scale),
        )


def test_mapped_runs_refuse_the_trace() -> None:
    """A run mapped over positions by torch.func is refused."""

    def mapped(value: torch.Tensor) -> torch.Tensor:
        return torch.func.vmap(lambda row: row.sin().sum())(value)

    _, traced = trace(mapped, (torch.ones(3, 2),))
    assert isinstance(traced, str)


def test_data_dependent_shapes_are_guarded() -> None:
    """A shape read from data is guarded: other data, other shape."""

    def positive(value: torch.Tensor) -> torch.Tensor:
        return value[value > 0].sum()

    cache, owner = GraphCache(), _Owner()
    assert float(_call(cache, owner, positive, torch.tensor([1.0, -1.0, 2.0]))) == 3.0
    assert float(_call(cache, owner, positive, torch.tensor([1.0, 4.0, -2.0]))) == 5.0
    assert float(_call(cache, owner, positive, torch.tensor([5.0, 4.0, 2.0]))) == 11.0


_ELABORATION = ("quivers.dsl", "quivers.qiec")
"""Packages that elaborate, check, or interpret a program, never run by a warm joint."""

_PER_STEP = frozenset(
    {
        "quivers.effects.interpreter",
        "quivers.continuous.program_steps",
        "quivers.continuous.plate",
        "quivers.continuous.inline",
        "quivers.continuous.parameter_parts",
        "quivers.continuous.families",
    }
)
"""Modules whose code a warm joint replays as recorded torch calls instead of running."""


def test_single_row_parameter_keeps_support_checks_on_replay() -> None:
    """A draw used as a vector parameter is checked again after a write."""
    from quivers.continuous.parameter_parts import parameter_rows, stack_parameters

    cache, owner = GraphCache(), _Owner()

    def score(value: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
        row = value.clone().unsqueeze(0)
        prior = torch.distributions.MultivariateNormal(
            torch.zeros_like(row), scale_tril=torch.eye(3), validate_args=True
        ).log_prob(row)
        row.add_(shift)
        _, (location,), _ = parameter_rows((row,), (1,), (3,))
        law = torch.distributions.MultivariateNormal(
            location, scale_tril=torch.eye(3), validate_args=True
        )
        return prior + law.log_prob(torch.zeros_like(row))

    with torch.no_grad():
        source = torch.arange(3.0)
        for offset in (0.0, 1.0):
            shift = torch.full_like(source, offset)
            actual = _call(cache, owner, score, source.clone(), shift)
            assert torch.equal(actual, score(source.clone(), shift))
        (graph,) = cache.entries(owner).values()
        assert isinstance(graph, TracedGraph)
        with pytest.raises(ValueError, match="loc"):
            _call(
                cache, owner, score, source.clone(), torch.full_like(source, torch.nan)
            )

        vector = source.unsqueeze(0)
        parts = ((vector, torch.arange(4.0)), (1, 0), (3, 1))
        _, (row, _), count = parameter_rows(*parts)
        assert row is not vector and row.stride() == vector.stride()
        assert count == 4
        expected = torch.cat((vector.expand(4, 3), torch.arange(4.0)[:, None]), 1)
        assert torch.equal(stack_parameters(*parts), expected)


def test_program_joint_is_traced_and_exact() -> None:
    """A program's log joint runs through a graph equal to its plan."""
    program = loads(
        """
object Resp : FinSet 4

object Values : Real 1

program model(v : Real[Fin 4]) : Resp -> Values
    let s <- sample HalfNormal(scale=1.0)
    let b <- sample Normal(loc=0.0, scale=1.0)
    let m = v * b
    observe y : Resp <- Normal(loc=m, scale=s)
    return y

export model
"""
    )
    program = cast(MonadicProgram, program.morphism)
    x = torch.zeros(1, dtype=torch.long)
    values = {
        "v": torch.randn(4, dtype=torch.float64),
        "y": torch.randn(4, dtype=torch.float64),
        "s": torch.tensor(0.7, dtype=torch.float64),
        "b": torch.tensor(0.3, dtype=torch.float64, requires_grad=True),
    }
    first = program.log_joint(x, values)
    plan = joint_plan.compiled_joint(program, x, dict(values))
    assert isinstance(plan, joint_plan.JointPlan)
    graphs = list(joint_plan._JOINT_GRAPHS.entries(plan).values())
    assert graphs and isinstance(graphs[0], TracedGraph)
    second = program.log_joint(x, values)
    assert torch.equal(first, second)
    (grad,) = torch.autograd.grad(second.sum(), values["b"])
    reference = plan.score(x, values, {})[1]
    (reference_grad,) = torch.autograd.grad(reference.sum(), values["b"])
    assert torch.equal(second, reference)
    assert torch.equal(grad, reference_grad)
    with pytest.raises(ValueError):
        program.log_joint(x, {**values, "s": torch.tensor(-1.0, dtype=torch.float64)})
    modules: set[str] = set()

    def profile(frame: FrameType, event: str, _: object) -> None:
        if event == "call":
            modules.add(str(frame.f_globals.get("__name__", "")))

    sys.setprofile(profile)
    try:
        program.log_joint(x, values)
    finally:
        sys.setprofile(None)
    elaborating = {
        module
        for module in modules
        if module.startswith(_ELABORATION) or module in _PER_STEP
    }
    assert not elaborating


def test_updates_of_values_made_from_constants() -> None:
    """A tensor made from constants and then updated in place is made anew."""

    def accumulate(value: torch.Tensor) -> torch.Tensor:
        total = torch.zeros(())
        before = total * 1.0
        total += value.sum()
        return total + before

    cache, owner = GraphCache(), _Owner()
    for scale in (1.0, 2.0, 5.0):
        assert (
            float(_call(cache, owner, accumulate, torch.full((3,), scale))) == 3 * scale
        )


@pytest.mark.parametrize("use_expansion", [False, True])
def test_partial_broadcast_replays_live_operands_and_gradients(
    use_expansion: bool,
) -> None:
    """The aligned operand keeps its identity even when another operand expands."""

    def pair(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        left, right = torch.broadcast_tensors(x, y)
        return left * right if use_expansion else left

    cache, owner = GraphCache(), _Owner()
    for offset in (0.0, 2.0):
        x = (torch.arange(6.0).reshape(2, 3) + offset).requires_grad_()
        y = torch.full((1, 3), 4.0 - offset, requires_grad=True)
        actual = _call(cache, owner, pair, x, y)
        expected = pair(x, y)
        assert torch.equal(actual, expected)
        if use_expansion:
            gradients = torch.autograd.grad(actual.sum(), (x, y))
            reference = torch.autograd.grad(expected.sum(), (x, y))
            for observed, wanted in zip(gradients, reference, strict=True):
                assert torch.equal(observed, wanted)
        else:
            assert actual is x
    assert isinstance(next(iter(cache.entries(owner).values())), TracedGraph)


def test_dynamic_broadcast_rechecks_the_selected_shape() -> None:
    """A pair that needs no expansion on one path can need it on another."""

    def broadcast(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        left, _ = torch.broadcast_tensors(x[x > 0], y)
        return left

    cache, owner = GraphCache(), _Owner()
    y = torch.ones(2)
    for x in (torch.tensor([1.0, 2.0]), torch.tensor([3.0, -1.0])):
        assert torch.equal(_call(cache, owner, broadcast, x, y), broadcast(x, y))


def test_normal_replay_rechecks_locations_and_restores_the_stream() -> None:
    """A NaN fails validation after the first draw and before the second."""

    def draw(loc: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        prior = torch.randn_like(loc)
        normal = _validated_build(_normal_builder, [loc, scale])
        return prior + normal.rsample()

    cache, owner = GraphCache(), _Owner()
    scale = torch.ones(5)
    loc = torch.arange(5.0)
    with torch.random.fork_rng(devices=[]):
        _call(cache, owner, draw, loc, scale)
        assert isinstance(next(iter(cache.entries(owner).values())), TracedGraph)
        loc[1] = torch.inf
        assert _call(cache, owner, draw, loc, scale)[1] == torch.inf
        loc[-1] = torch.nan
        initial = torch.get_rng_state()
        torch.randn_like(loc)
        expected = torch.get_rng_state()
        torch.set_rng_state(initial)
        with pytest.raises(ValueError, match="parameter loc"):
            _call(cache, owner, draw, loc, scale)
        assert torch.equal(torch.get_rng_state(), expected)


def test_folded_scalar_replay_redraws_only_a_rounded_zero() -> None:
    """Restoring a changed scalar guard consumes the same draws as eager execution."""
    base = torch.distributions.Normal(0.0, 1.0)
    active = torch.tensor(True)

    def fold(offset: torch.Tensor) -> torch.Tensor:
        initial = offset + torch.randn_like(offset)
        return _positive_folded_draw(base, initial, torch.Size(), active)

    cache, owner = GraphCache(), _Owner()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(427)
        cancel = -torch.randn(1)
        for offset in (torch.ones(1), cancel, torch.zeros(1)):
            torch.manual_seed(427)
            expected = fold(offset)
            state = torch.get_rng_state()
            torch.manual_seed(427)
            actual = _call(cache, owner, fold, offset)
            assert torch.equal(actual, expected)
            assert torch.equal(torch.get_rng_state(), state)
            assert bool(actual > 0)
        assert isinstance(next(iter(cache.entries(owner).values())), TracedGraph)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_folded_batch_preserves_nan_and_redraws_rounded_zeros(
    dtype: torch.dtype,
) -> None:
    """A NaN cannot hide a required redraw, including after a guarded replay."""
    base = torch.distributions.Normal(torch.zeros((), dtype=dtype), 1.0)
    active = torch.ones(4101, dtype=torch.bool)
    active[-1] = False

    def fold(offset: torch.Tensor) -> torch.Tensor:
        initial = offset + torch.randn(offset.shape, dtype=dtype, device=offset.device)
        return _positive_folded_draw(base, initial, offset.shape, active)

    cache, owner = GraphCache(), _Owner()
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(427)
        noise = torch.randn(active.shape, dtype=dtype)
        changed = torch.ones_like(noise)
        changed[0] = torch.nan
        changed[1] = torch.inf
        changed[-2:] = -noise[-2:]
        for offset in (torch.ones_like(noise), changed, torch.zeros_like(noise)):
            torch.manual_seed(427)
            expected = fold(offset)
            state = torch.get_rng_state()
            torch.manual_seed(427)
            actual = cache.call_flat(owner, (), fold, (offset,), physical=True)
            torch.testing.assert_close(actual, expected, equal_nan=True, rtol=0, atol=0)
            assert torch.equal(torch.get_rng_state(), state)
            if offset is changed:
                assert actual[0].isnan() and actual[1].isinf()
                assert actual[-2] > 0 and actual[-1] == 0
        assert isinstance(next(iter(cache.entries(owner).values())), TracedGraph)


def test_branch_on_a_draw_redraws_nothing() -> None:
    """A guard on a drawn value hands the function the generator as it was."""

    def reject(loc: torch.Tensor) -> torch.Tensor:
        draw = loc + torch.randn((), dtype=loc.dtype)
        if bool(draw > 0):
            return draw
        return -draw

    cache, owner = GraphCache(), _Owner()
    loc = torch.zeros((), dtype=torch.float64)
    for seed in range(12):
        torch.manual_seed(seed)
        traced = _call(cache, owner, reject, loc)
        torch.manual_seed(seed)
        assert torch.equal(traced, reject(loc))
    (graph,) = cache.entries(owner).values()
    assert isinstance(graph, TracedGraph)
    assert graph.generators == (torch.default_generator,)


def _mapped_draws(loc: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Normal draws at each position of ``loc``, mapped with vmap."""

    def one(position: torch.Tensor) -> torch.Tensor:
        return (position + scale * torch.randn((), dtype=position.dtype)) * 2.0 + 1.0

    return torch.func.vmap(one, randomness="different")(loc)


def test_physical_graphs_replay_mapped_draws() -> None:
    """A mapped run replays as its physical operations, drawing as vmap does."""
    cache, owner = GraphCache(), _Owner()
    scale = torch.tensor(0.5, dtype=torch.float64)
    loc = torch.arange(6, dtype=torch.float64)
    args = (loc, scale)
    cache.call(owner, signature(args), _mapped_draws, args, physical=True)
    (graph,) = cache.entries(owner).values()
    assert isinstance(graph, TracedGraph)
    assert "vmap" not in graph.source
    for seed in range(3):
        moved = (loc + seed, scale)
        torch.manual_seed(seed)
        traced = cache.call(
            owner, signature(moved), _mapped_draws, moved, physical=True
        )
        torch.manual_seed(seed)
        assert torch.equal(traced, _mapped_draws(*moved))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_physical_draw_replays_the_stock_operations(dtype: torch.dtype) -> None:
    """Replay the mapped draw with a new scale and a noncontiguous design."""

    def draw(design: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        noise = torch.empty((12, 1), dtype=design.dtype).normal_()
        width = noise.abs() * scale
        if not int(width.count_nonzero()):
            return width
        shift = torch.ops.aten.expand.default(scale, [12, 1], implicit=True)
        loc = (noise + shift).view(4, 3) @ design.transpose(0, 1)
        if bool(loc.amin().isnan()):
            raise ValueError("invalid location")
        eps = torch.empty_like(loc).normal_()
        eps.mul_(width.view(4, 3)[:, :1].expand(4, 5))
        values = torch.add(loc, eps, out=eps)
        return values.unsqueeze(0).squeeze((0,)).permute(1, 0)

    cache, owner = GraphCache(), _Owner()
    design = torch.arange(15, dtype=dtype).reshape(3, 5).T
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        for seed in (1, 2, 3):
            scale = torch.tensor(float(seed), dtype=dtype)
            args = (design, scale)
            torch.manual_seed(seed)
            expected = draw(*args)
            state = torch.get_rng_state()
            torch.manual_seed(seed)
            actual = cache.call_flat(owner, (), draw, args, physical=True)
            torch.testing.assert_close(
                actual, expected, rtol=0, atol=0, check_stride=True
            )
            assert actual._version == expected._version
            assert torch.equal(torch.get_rng_state(), state)
        assert isinstance(next(iter(cache.entries(owner).values())), TracedGraph)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_physical_draw_keeps_factory_options_under_capture(dtype: torch.dtype) -> None:
    """A dispatched factory keeps its explicit device and dtype on a warm replay."""

    def draw(offset: torch.Tensor) -> torch.Tensor:
        noise = torch.ops.aten.randn.default(
            [9, 1, 3], dtype=dtype, device=torch.device("cpu"), pin_memory=False
        )
        values = (noise + offset).detach()
        return torch.ops.aten.squeeze_.dims(values, [1])

    offset = torch.ones(3, dtype=dtype)
    default = torch.get_default_dtype()
    try:
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            _, graph = trace(draw, (offset,), physical=True)
            assert isinstance(graph, TracedGraph)
            torch.set_default_dtype(
                torch.float64 if dtype == torch.float32 else torch.float32
            )
            with torch.device("meta"), torch.autocast("cpu"):
                captured = make_fx(lambda x: graph.call((x,)))(offset)
                for replay in (lambda: graph.call((offset,)), lambda: captured(offset)):
                    torch.manual_seed(427)
                    expected = draw(offset)
                    state = torch.get_rng_state()
                    torch.manual_seed(427)
                    actual = replay()
                    torch.testing.assert_close(
                        actual, expected, rtol=0, atol=0, check_stride=True
                    )
                    assert actual._version == expected._version
                    assert torch.equal(torch.get_rng_state(), state)
    finally:
        torch.set_default_dtype(default)


def test_physical_graphs_refuse_gradients() -> None:
    """A physical trace of a run whose operations carry gradients is refused."""
    loc = torch.zeros(3, requires_grad=True)
    _, traced = trace(_mapped_draws, (loc, torch.tensor(1.0)), physical=True)
    assert isinstance(traced, str)


def test_flat_calls_match_the_function() -> None:
    """A call of tensors alone replays without flattening, and defers alike."""
    cache, owner = GraphCache(), _Owner()
    for scale in (1.0, 2.0, -1.0, 3.0):
        arguments = (torch.zeros(3), torch.full((3,), scale), torch.ones(3))
        key = signature(arguments)
        if scale < 0:
            with pytest.raises(ValueError, match="scale"):
                cache.call_flat(owner, key, _normal_density, arguments)
            continue
        assert torch.equal(
            cache.call_flat(owner, key, _normal_density, arguments),
            _normal_density(*arguments),
        )


def test_opaque_calls_replay_whole() -> None:
    """A function called opaquely is one line of the graph, called afresh."""
    calls: list[int] = []

    def loop(value: torch.Tensor) -> torch.Tensor:
        calls.append(1)
        total = value
        for _ in range(50):
            total = total * 0.5 + value
        return total

    def outer(value: torch.Tensor) -> torch.Tensor:
        return opaque_call(loop, value).sum()

    cache, owner = GraphCache(), _Owner()
    for scale in (1.0, 2.0):
        value = torch.full((3,), scale, requires_grad=True)
        result = _call(cache, owner, outer, value)
        (grad,) = torch.autograd.grad(result, value)
        reference = value.detach().clone().requires_grad_(True)
        (expected,) = torch.autograd.grad(loop(reference).sum(), reference)
        assert torch.equal(result, loop(value).sum())
        assert torch.equal(grad, expected)
    (graph,) = cache.entries(owner).values()
    assert isinstance(graph, TracedGraph)
    assert graph.calls <= 3


def test_squared_product_can_mix_function_and_method_on_replay(monkeypatch):
    """A small worker broadcast and the caller's square use different spellings."""
    from quivers.qiec.primitives import _worker_product

    def reduce(rows, weights):
        product = _worker_product(rows, weights)
        return torch.mean(product * product, -1)

    fused = []
    original = signal._mean_squared_product

    def recording(*args):
        fused.append(True)
        return original(*args)

    monkeypatch.setattr(signal, "_mean_squared_product", recording)
    rows = torch.ones(1, 3, 4, dtype=torch.float64)
    weights = torch.ones(3, 1, 4, dtype=torch.float64)
    with torch.no_grad():
        _, graph = trace(reduce, (rows, weights))
        assert isinstance(graph, TracedGraph)
        changed = (rows + 1, weights * 3)
        torch.testing.assert_close(graph.call(changed), reduce(*changed))
    assert fused == [True]


@pytest.mark.parametrize("access", ["escape", "read", "write", "physical"])
def test_squared_product_mean_keeps_read_or_exposed_intermediates(
    monkeypatch: pytest.MonkeyPatch, access: str
) -> None:
    fused = []
    original = signal._mean_squared_product

    def recording(*args):
        fused.append(True)
        return original(*args)

    monkeypatch.setattr(signal, "_mean_squared_product", recording)

    def reduce(rows, weights):
        product = torch.mul(rows, weights)
        squared = torch.mul(product, product)
        mean = torch.mean(squared, -1)
        if access == "escape":
            return mean, product[..., :1]
        if access == "read":
            return mean if squared[0, 0, 0] > 0 else -mean
        if access == "write":
            squared[..., 0].zero_()
            return mean, squared
        return mean

    rows = torch.ones(1, 3, 4, dtype=torch.float64)
    weights = torch.ones(3, 1, 4, dtype=torch.float64)
    with torch.no_grad():
        _, graph = trace(reduce, (rows, weights), physical=access == "physical")
        assert isinstance(graph, TracedGraph)
        arguments = (rows * 2, weights * 3)
        torch.testing.assert_close(
            graph.call(arguments), reduce(*arguments), rtol=0.0, atol=0.0
        )
    assert not fused


def test_running_totals_replay_keeps_full_tensor_reductions() -> None:
    """Replay preserves the two Torch reductions on large, complete tensors."""

    def totals(rows: torch.Tensor) -> torch.Tensor:
        return torch.sum(torch.cumsum(rows, dim=-1), dim=-1)

    generator = torch.Generator().manual_seed(549)
    rows = torch.randn(131, 8193, dtype=torch.float64, generator=generator)
    with torch.no_grad():
        _, graph = trace(totals, (rows,))
        assert isinstance(graph, TracedGraph)
        assert graph.calls == 2
        rows[0, 0] = torch.inf
        rows[15, 1] = torch.nan
        rows[-1].fill_(-0.0)
        actual = graph.call((rows,))
        assert isinstance(actual, torch.Tensor)
        expected = totals(rows)
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        assert actual.stride() == expected.stride()
        assert actual._version == expected._version


def test_running_totals_replay_compiles_as_a_full_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dynamo traces the differentiable reductions through the eager backend."""
    # Dynamo may change the global distribution validation default on import.
    distribution = torch.distributions.Distribution
    monkeypatch.setattr(distribution, "_validate_args", distribution._validate_args)

    def totals(rows: torch.Tensor) -> torch.Tensor:
        return torch.sum(torch.cumsum(rows, dim=-1), dim=-1)

    rows = torch.randn(7, 53, dtype=torch.float64, requires_grad=True)
    _, graph = trace(totals, (rows,))
    assert isinstance(graph, TracedGraph)
    compiled = torch.compile(
        lambda x: graph.call((x,)), fullgraph=True, backend="eager"
    )
    with torch.no_grad():
        rows[0, 0] += 1.0
    actual = compiled(rows)
    assert isinstance(actual, torch.Tensor)
    expected = totals(rows)
    assert torch.equal(actual.view(torch.int64), expected.view(torch.int64))
    assert torch.equal(
        torch.autograd.grad(actual.sum(), rows)[0],
        torch.autograd.grad(expected.sum(), rows)[0],
    )


@pytest.mark.parametrize("access", ["return", "read", "physical"])
def test_running_totals_keep_read_or_exposed_prefix_sums(access: str) -> None:
    """The prefix sums have to stay available to a second reader."""

    def totals(rows: torch.Tensor):
        prefix = torch.cumsum(rows, dim=-1)
        total = torch.sum(prefix, dim=-1)
        if access == "return":
            return total, prefix
        if access == "read":
            return total + prefix[:, -1]
        return total

    rows = torch.randn(5, 9, dtype=torch.float64)
    with torch.no_grad():
        _, graph = trace(totals, (rows,), physical=access == "physical")
        assert isinstance(graph, TracedGraph)
        moved = rows + 1.0
        torch.testing.assert_close(graph.call((moved,)), totals(moved), rtol=0, atol=0)


def test_opaque_provenance_keeps_only_live_intermediates() -> None:
    """Dead temporaries are released, and a live alias still refuses replay."""
    escaped: list[torch.Tensor] = []

    def inside(value: torch.Tensor) -> torch.Tensor:
        temporary = value * 3
        reference = weakref.ref(temporary)
        del temporary
        assert reference() is None
        escaped.append((value * 2).view_as(value))
        return value + 1

    def outer(value: torch.Tensor) -> torch.Tensor:
        result = opaque_call(inside, value)
        return result + escaped.pop()

    value = torch.tensor([3.0])
    actual, reason = trace(outer, (value,))
    torch.testing.assert_close(actual, torch.tensor([10.0]))
    assert isinstance(reason, str)
    assert "outside the recorded calls" in reason


def test_unread_draws_still_draw() -> None:
    """A draw nothing reads advances its generator on replay as it did eagerly."""

    def wasteful(loc: torch.Tensor) -> torch.Tensor:
        torch.randn(5)
        return loc + torch.randn(())

    cache, owner = GraphCache(), _Owner()
    loc = torch.zeros(())
    torch.manual_seed(3)
    traced = [_call(cache, owner, wasteful, loc) for _ in range(3)]
    torch.manual_seed(3)
    eager = [wasteful(loc) for _ in range(3)]
    assert all(torch.equal(a, b) for a, b in zip(traced, eager, strict=True))


def test_sizes_stay_sizes() -> None:
    """A size argument replays as a size, not as the data of a new tensor."""

    def fresh(rate: torch.Tensor) -> torch.Tensor:
        return rate.new(torch.Size((4,))).fill_(1.0) * rate

    cache, owner = GraphCache(), _Owner()
    for scale in (1.0, 2.0):
        rate = torch.full((1,), scale)
        assert torch.equal(_call(cache, owner, fresh, rate), fresh(rate))


def _factored_density(covariance: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """A multivariate normal density at a Cholesky factor of a covariance."""
    lower = torch.linalg.cholesky(covariance)
    law = torch.distributions.MultivariateNormal(
        torch.zeros(value.shape[-1], dtype=value.dtype), scale_tril=lower
    )
    return law.log_prob(value).sum()


def test_checks_implied_by_a_factorization_are_dropped() -> None:
    """A Cholesky factor's validation is settled by the factorization."""
    cache, owner = GraphCache(), _Owner()
    covariance = torch.eye(3, dtype=torch.float64) * 2.0
    value = torch.ones(4, 3, dtype=torch.float64)
    _call(cache, owner, _factored_density, covariance, value)
    (graph,) = cache.entries(owner).values()
    assert isinstance(graph, TracedGraph)
    assert not any(
        getattr(value, "__name__", "") == "tril"
        for value in graph.graph.__globals__.values()
    )
    moved = covariance * 3.0
    assert torch.equal(
        _call(cache, owner, _factored_density, moved, value),
        _factored_density(moved, value),
    )
    with pytest.raises(torch.linalg.LinAlgError):
        _call(cache, owner, _factored_density, -covariance, value)


def test_unsettled_factors_stay_checked() -> None:
    """A factor given as an argument is still checked on every call."""

    def density(lower: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        law = torch.distributions.MultivariateNormal(
            torch.zeros(value.shape[-1]), scale_tril=lower
        )
        return law.log_prob(value).sum()

    cache, owner = GraphCache(), _Owner()
    value = torch.ones(2, 3)
    _call(cache, owner, density, torch.eye(3), value)
    with pytest.raises(ValueError, match="scale_tril"):
        _call(cache, owner, density, torch.ones(3, 3), value)


def test_writes_through_views_of_made_tensors() -> None:
    """A tensor made from constants and written through its views is made anew."""

    def pack(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        out = torch.empty(2, 6, dtype=first.dtype)
        out[:, 0:2].copy_(first)
        out[:, 2:6].unflatten(-1, (2, 2)).copy_(second)
        return out * 1.0

    cache, owner = GraphCache(), _Owner()
    for scale in (1.0, 2.0, 3.0):
        first = torch.full((2, 2), scale, requires_grad=True)
        second = torch.full((2, 2), -scale).mT
        traced = _call(cache, owner, pack, first, second)
        assert torch.equal(traced, pack(first, second))
        (grad,) = torch.autograd.grad(traced.sum(), first)
        assert torch.equal(grad, torch.ones(2, 2))
    (graph,) = cache.entries(owner).values()
    assert isinstance(graph, TracedGraph)


def _packed_density(
    covariance: torch.Tensor, value: torch.Tensor, overwrite: bool
) -> torch.Tensor:
    """A density at a Cholesky factor written into and read back from memory."""
    lower = torch.linalg.cholesky(covariance)
    size = lower.shape[-1]
    packed = torch.empty(1, size * size, dtype=lower.dtype)
    packed.unflatten(-1, lower.shape).copy_(lower)
    if overwrite:
        packed[:, :1].fill_(-1.0)
    law = torch.distributions.MultivariateNormal(
        torch.zeros(size, dtype=value.dtype),
        scale_tril=packed.reshape(1, size, size),
    )
    return law.log_prob(value).sum()


def test_facts_follow_copies_until_overwritten() -> None:
    """A factor copied into memory keeps its fact until the memory is written."""
    covariance = torch.eye(3, dtype=torch.float64) * 2.0
    value = torch.ones(2, 3, dtype=torch.float64)
    _, kept = trace(_packed_density, (covariance, value, False))
    assert isinstance(kept, TracedGraph)
    assert not any(
        getattr(held, "__name__", "") == "tril"
        for held in kept.graph.__globals__.values()
    )
    with pytest.raises(ValueError, match="scale_tril"):
        trace(_packed_density, (covariance, value, True))


def test_constant_updates_fold() -> None:
    """Updates of constants by constants are computed once, not replayed."""

    def shifted(value: torch.Tensor) -> torch.Tensor:
        base = torch.ones(3)
        base.mul_(2.0)
        base[0] = 5.0
        mask = ~torch.isnan(base)
        return value * base * mask

    cache, owner = GraphCache(), _Owner()
    for scale in (1.0, 2.0):
        value = torch.full((3,), scale)
        assert torch.equal(_call(cache, owner, shifted, value), shifted(value))
    (graph,) = cache.entries(owner).values()
    assert isinstance(graph, TracedGraph)
    assert graph.calls == 2


def _whitened(covariance: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
    """A squared whitened mean, whose factorization reads the covariance alone."""
    lower = torch.linalg.cholesky(covariance)
    solved = torch.linalg.solve_triangular(lower, mean.unsqueeze(-1), upper=False)
    return (solved**2).sum()


def test_steady_arguments_reuse_their_lines() -> None:
    """Lines of unchanged arguments are reused, and recomputed once they change."""
    cache, owner = GraphCache(), _Owner()
    covariance = torch.eye(3, dtype=torch.float64) * 4.0
    for step in range(3):
        mean = torch.full((3,), float(step), dtype=torch.float64, requires_grad=True)
        traced = _call(cache, owner, _whitened, covariance, mean)
        assert torch.equal(traced, _whitened(covariance, mean))
        (grad,) = torch.autograd.grad(traced, mean)
        assert torch.equal(grad, mean.detach() / 2.0)
    (graph,) = cache.entries(owner).values()
    assert isinstance(graph, TracedGraph)
    assert "_version" in graph.source
    mean = torch.ones(3, dtype=torch.float64, requires_grad=True)
    covariance.mul_(4.0)
    assert torch.equal(
        _call(cache, owner, _whitened, covariance, mean), _whitened(covariance, mean)
    )
    fresh = torch.eye(3, dtype=torch.float64)
    assert torch.equal(
        _call(cache, owner, _whitened, fresh, mean), _whitened(fresh, mean)
    )
    with pytest.raises(torch.linalg.LinAlgError):
        _call(cache, owner, _whitened, -fresh, mean)


class _Calls(TorchFunctionMode):
    """The names of the torch functions a block calls."""

    def __init__(self) -> None:
        super().__init__()
        self.names: set[str] = set()

    def __torch_function__(
        self,
        func: Callable[..., torch.Tensor],
        types: Sequence[type],
        args: Sequence[torch.Tensor] = (),
        kwargs: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        self.names.add(getattr(func, "__name__", ""))
        return func(*args, **(kwargs or {}))


def test_steady_lines_reuse_only_unchanged_dependencies() -> None:
    """Replay reuses independent values and checks when another input changes."""

    def score(
        data: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor
    ) -> torch.Tensor:
        totals = data.cumsum(0)
        if bool(totals[-1] < 0):
            raise ValueError("the final cumulative sum is negative")
        return ((totals + offset) * scale.square()).sum()

    cache, owner = GraphCache(), _Owner()
    data = torch.arange(1.0, 4.0, dtype=torch.float64)
    scale = torch.tensor(2.0, dtype=torch.float64)
    offset = torch.ones_like(data, requires_grad=True)
    _call(cache, owner, score, data, scale, offset)
    _call(cache, owner, score, data, scale, offset)
    new_scale = scale + 1.0
    with _Calls() as calls:
        replay = _call(cache, owner, score, data, new_scale, offset)
    assert "cumsum" not in calls.names
    assert "square" in calls.names
    assert "__bool__" not in calls.names
    assert torch.equal(replay, score(data, new_scale, offset))
    (gradient,) = torch.autograd.grad(replay, offset)
    assert torch.equal(gradient, new_scale.square().expand_as(data))

    data.add_(1.0)
    with _Calls() as calls:
        replay = _call(cache, owner, score, data, new_scale, offset)
    assert "cumsum" in calls.names
    assert "square" not in calls.names
    assert "__bool__" in calls.names
    assert torch.equal(replay, score(data, new_scale, offset))

    replacement = torch.full_like(data, 4.0)
    assert torch.equal(
        _call(cache, owner, score, replacement, new_scale, offset),
        score(replacement, new_scale, offset),
    )
    with pytest.raises(ValueError, match="final cumulative sum"):
        _call(cache, owner, score, -replacement, new_scale, offset)
    assert torch.equal(
        _call(cache, owner, score, replacement, new_scale, offset),
        score(replacement, new_scale, offset),
    )


def test_steady_cache_releases_same_mask_temporaries() -> None:
    """A graph retains the values needed after or across dirty groups."""
    shared: list[weakref.ReferenceType[torch.Tensor]] = []
    temporary: list[weakref.ReferenceType[torch.Tensor]] = []

    def square(left: torch.Tensor) -> torch.Tensor:
        result = left.square()
        shared.append(weakref.ref(result))
        return result

    def add(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        result = left + right
        temporary.append(weakref.ref(result))
        return result

    def score(
        left: torch.Tensor, right: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        square_left = opaque_call(square, left)
        total_parts = opaque_call(add, square_left, right)
        square_right = right.square().sum()
        return total_parts.sum() + square_right * weight

    left = torch.tensor([2.0, 3.0])
    right = torch.tensor([1.0, 2.0])
    weight = torch.tensor(2.0, requires_grad=True)
    first, graph = trace(score, (left, right, weight))
    assert isinstance(graph, TracedGraph)
    assert torch.equal(graph.replay((left, right, weight)), first)
    saved = shared[-1]
    assert saved() is not None
    assert temporary[-1]() is None
    count = len(shared)

    right.add_(1.0)
    expected = (left.square() + right).sum() + right.square().sum() * weight
    assert torch.equal(graph.replay((left, right, weight)), expected)
    assert len(shared) == count
    assert saved() is not None
    assert temporary[-1]() is None


def test_an_enclosing_trace_records_cached_dependencies() -> None:
    """Replaying an inner graph under capture exposes each input dependency."""
    inner_cache, inner_owner = GraphCache(), _Owner()

    def inner(data: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return (data.cumsum(0) * scale.square()).sum()

    def outer(data: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return _call(inner_cache, inner_owner, inner, data, scale) + 1.0

    data = torch.arange(1.0, 4.0, dtype=torch.float64)
    scale = torch.tensor(2.0, dtype=torch.float64)
    outer(data, scale)
    outer(data, scale)
    varied_scale = scale + 1.0
    _, graph = trace(outer, (data, varied_scale))
    assert isinstance(graph, TracedGraph)
    replacement = torch.full_like(data, 5.0)
    assert torch.equal(
        cast(torch.Tensor, graph.replay((replacement, varied_scale))),
        inner(replacement, varied_scale) + 1.0,
    )


def _packed(loc: torch.Tensor, scale: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """A squared standardized value read from a buffer its parameters fill."""
    buffer = torch.empty(loc.shape + (2,), dtype=loc.dtype)
    buffer[..., 0] = loc.exp()
    buffer[..., 1].copy_(scale)
    return ((x - buffer[..., 0]) / buffer[..., 1]).square().sum()


def test_steady_buffers_reuse_their_updates() -> None:
    """A buffer that unchanged arguments fill is filled once, and again once they change."""
    cache, owner = GraphCache(), _Owner()
    loc = torch.zeros(4, dtype=torch.float64)
    scale = torch.full((4,), 2.0, dtype=torch.float64)
    for step in range(3):
        x = torch.full((4,), float(step), dtype=torch.float64, requires_grad=True)
        traced = _call(cache, owner, _packed, loc, scale, x)
        assert torch.equal(traced, _packed(loc, scale, x))
        (grad,) = torch.autograd.grad(traced, x)
        assert torch.equal(grad, (x.detach() - 1.0) / 2.0)
    (graph,) = cache.entries(owner).values()
    assert isinstance(graph, TracedGraph)
    x = torch.ones(4, dtype=torch.float64, requires_grad=True)
    with _Calls() as calls:
        _call(cache, owner, _packed, loc, scale, x)
    assert not calls.names & {"empty", "exp", "copy_", "__setitem__"}
    loc.add_(1.0)
    assert torch.equal(
        _call(cache, owner, _packed, loc, scale, x), _packed(loc, scale, x)
    )
    other = torch.full((4,), 3.0, dtype=torch.float64)
    assert torch.equal(
        _call(cache, owner, _packed, loc, other, x), _packed(loc, other, x)
    )


def _factored_without_grad(covariance: torch.Tensor) -> torch.Tensor:
    """A sum whose factorization runs with gradients off."""
    with torch.no_grad():
        lower = torch.linalg.cholesky(covariance * 2.0)
    return covariance.sum() + lower.sum()


def test_failed_replays_leave_the_grad_mode_they_began_in() -> None:
    """A replay that raises inside a no-grad region restores the grad mode."""
    cache, owner = GraphCache(), _Owner()
    covariance = torch.eye(3, dtype=torch.float64, requires_grad=True)
    _call(cache, owner, _factored_without_grad, covariance)
    assert torch.is_grad_enabled()
    indefinite = -torch.eye(3, dtype=torch.float64, requires_grad=True)
    with pytest.raises(torch.linalg.LinAlgError):
        _call(cache, owner, _factored_without_grad, indefinite)
    assert torch.is_grad_enabled()
    traced = _call(cache, owner, _factored_without_grad, covariance)
    (grad,) = torch.autograd.grad(traced, covariance)
    assert torch.equal(grad, torch.ones(3, 3, dtype=torch.float64))


class _Counted:
    """A function that counts the runs of its Python body."""

    def __init__(self, fn: Callable[..., torch.Tensor]) -> None:
        self.fn = fn
        self.runs = 0

    def __call__(self, *args: torch.Tensor) -> torch.Tensor:
        self.runs += 1
        return self.fn(*args)


def _branch(value: torch.Tensor) -> torch.Tensor:
    """Double a value of positive sum, or step it down."""
    if bool(value.sum() > 0):
        return value * 2.0
    return value - 1.0


def test_each_path_of_a_key_is_recorded_once() -> None:
    """Runs on another path record a graph of it, then replay it."""
    cache, owner = GraphCache(), _Owner()
    counted = _Counted(_branch)
    for value in (torch.ones(2), -torch.ones(2), 3 * torch.ones(2), -2 * torch.ones(2)):
        assert torch.equal(_call(cache, owner, counted, value), _branch(value))
    assert counted.runs == 2
    assert len(cache.paths(owner, signature((torch.ones(2),)))) == 2


def test_errors_on_the_recorded_path_are_raised_without_rerunning() -> None:
    """A replayed call that raises on the recorded path raises its own error."""
    cache, owner = GraphCache(), _Owner()
    counted = _Counted(_factored_without_grad)
    covariance = torch.eye(3, dtype=torch.float64, requires_grad=True)
    _call(cache, owner, counted, covariance)
    indefinite = -torch.eye(3, dtype=torch.float64, requires_grad=True)
    with pytest.raises(torch.linalg.LinAlgError):
        _call(cache, owner, counted, indefinite)
    assert counted.runs == 1
    assert torch.is_grad_enabled()


def test_replay_errors_can_read_a_guard_from_an_unchanged_group() -> None:
    """A failed dirty group still has the preceding cached guard's value."""

    def score(flag: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
        if bool(flag.sum() > 0):
            return torch.linalg.cholesky(matrix).sum()
        return matrix.sum()

    cache, owner = GraphCache(), _Owner()
    counted = _Counted(score)
    flag = torch.ones(2)
    matrix = torch.eye(2)
    _call(cache, owner, counted, flag, matrix)
    _call(cache, owner, counted, flag, matrix)
    with pytest.raises(torch.linalg.LinAlgError):
        _call(cache, owner, counted, flag, -matrix)
    assert counted.runs == 1
    assert torch.equal(_call(cache, owner, counted, -flag, -matrix), -matrix.sum())
    assert counted.runs == 2


def _scaled_by_count(value: torch.Tensor) -> torch.Tensor:
    """Scale a value by its sum read as an integer: one path per sum."""
    return value * int(value.sum().item())


def test_a_fifth_path_replaces_the_least_recently_run() -> None:
    """A key keeps four paths; a new one replaces the least recently run."""
    cache, owner = GraphCache(), _Owner()
    counted = _Counted(_scaled_by_count)
    key = signature((torch.ones(2),))

    def run(total: float) -> None:
        value = torch.tensor([total, 0.0])
        assert torch.equal(_call(cache, owner, counted, value), value * int(total))

    for total in (0.0, 1.0, 2.0, 3.0):
        run(total)
    run(0.0)
    assert counted.runs == 4
    run(4.0)
    assert counted.runs == 5
    assert len(cache.paths(owner, key)) == 4
    run(0.0)
    assert counted.runs == 5
    run(1.0)
    assert counted.runs == 6
    assert len(cache.paths(owner, key)) == 4


def _noisy_branch(value: torch.Tensor) -> torch.Tensor:
    """A draw at constant parameters, then a branch on the argument."""
    noise = torch.normal(torch.zeros(1), torch.ones(1))
    if bool(value.sum() > 0):
        return value + noise
    return value - noise


def test_draws_at_constants_update_no_memory() -> None:
    """An out-of-place draw at constant parameters lets later reads be traced."""
    cache, owner = GraphCache(), _Owner()
    torch.manual_seed(0)
    first = _call(cache, owner, _noisy_branch, torch.ones(2))
    (graph,) = cache.entries(owner).values()
    assert isinstance(graph, TracedGraph)
    torch.manual_seed(0)
    assert torch.equal(_call(cache, owner, _noisy_branch, torch.ones(2)), first)


def _inner(value: torch.Tensor) -> torch.Tensor:
    """A function traced on its own, inside another's opaque call."""
    return value.exp() + 1.0


_INNER = GraphCache()


def _outer(value: torch.Tensor) -> torch.Tensor:
    """A traced function whose opaque call runs another traced function."""
    owner = _INNER_OWNER
    inner = opaque_call(
        lambda entry: _INNER.call_flat(owner, signature((entry,)), _inner, (entry,)),
        value,
    )
    return inner * 2.0


_INNER_OWNER = _Owner()


def test_graphs_record_inside_an_opaque_call() -> None:
    """A function an opaque call runs records its own graph within the recording."""
    cache, owner = GraphCache(), _Owner()
    for scale in (1.0, 2.0, 3.0):
        value = torch.full((3,), scale)
        assert torch.equal(_call(cache, owner, _outer, value), _outer(value))
    (graph,) = _INNER.entries(_INNER_OWNER).values()
    assert isinstance(graph, TracedGraph)


def _shifted_and_scaled(value: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """A weighted sum whose shift by zero and scale by one change nothing."""
    centred = (value - torch.zeros(3)) * torch.ones(3)
    return (centred / 1.0 * weight).sum()


def test_exact_identities_read_their_operand() -> None:
    """Subtracting zero and scaling by one leave the graph, values intact."""
    cache, owner = GraphCache(), _Owner()
    weight = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    for value in (torch.tensor([-0.0, 1.0, -2.0]), torch.tensor([0.5, -0.0, 4.0])):
        traced = _call(cache, owner, _shifted_and_scaled, value, weight)
        assert torch.equal(traced, _shifted_and_scaled(value, weight))
        (grad,) = torch.autograd.grad(traced, weight)
        assert torch.equal(grad, value)
    (graph,) = cache.entries(owner).values()
    assert isinstance(graph, TracedGraph)
    assert graph.calls == 2


def _views_in(value: torch.Tensor) -> int:
    """How many views a value's gradient goes back through."""
    seen: set[torch.autograd.graph.Node] = set()
    pending = [value.grad_fn]
    count = 0
    while pending:
        node = pending.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        count += type(node).__name__ in {
            "ViewBackward0",
            "ReshapeAliasBackward0",
            "UnsqueezeBackward0",
        }
        pending.extend(parent for parent, _ in node.next_functions)
    return count


def _summed_rows(
    access: str, x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """Three scalars, each viewed as a row, added."""
    scalar = x.sum()
    first, second = scalar.unsqueeze(0), (x * y).sum().reshape(1)
    total = first + second
    if access == "read by a term":
        total = total + (first * y).sum().reshape(1)
    if access == "write":
        scalar.mul_(2.0)
    total = total + y.exp().sum().reshape(1)
    if access == "return":
        return total, first
    if access == "read again":
        return (total * second,)
    if access == "backward":
        (inner,) = torch.autograd.grad(total, first, create_graph=True)
        return (total * inner,)
    return (total,)


@pytest.mark.parametrize(
    ("access", "views"),
    [
        ("none", 1),
        ("return", 3),
        ("read again", 3),
        ("read by a term", 4),
        ("write", None),
        ("backward", 3),
    ],
)
def test_scalars_viewed_as_rows_to_be_added_are_viewed_once(
    access: str, views: int | None
) -> None:
    """The sum is viewed once, unless a view is read for something else."""
    generator = torch.Generator().manual_seed(7)

    def draw() -> tuple[torch.Tensor, torch.Tensor]:
        x, y = torch.randn(2, 4, generator=generator, dtype=torch.float64)
        return x.clone().requires_grad_(), y.clone().requires_grad_()

    def run(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return _summed_rows(access, x, y)

    _, graph = trace(run, draw())
    assert isinstance(graph, TracedGraph)
    given = draw()
    replayed = cast(tuple[torch.Tensor, ...], graph.call(given))
    direct = run(*given)
    for actual, expected in zip(replayed, direct, strict=True):
        assert torch.equal(actual, expected)
        assert actual.shape == expected.shape
        assert actual.stride() == expected.stride()
    actual_grads = torch.autograd.grad(replayed[0], given)
    expected_grads = torch.autograd.grad(direct[0], given)
    assert all(map(torch.equal, actual_grads, expected_grads))
    if access == "return":
        (through,) = torch.autograd.grad(graph.call(given)[0], given[0])
        assert torch.equal(through, expected_grads[0])
    if views is not None:
        assert _views_in(replayed[0]) == views


def test_a_sum_of_rows_without_a_gradient_is_not_a_view() -> None:
    """A replay under ``no_grad`` returns memory its caller may update."""

    def run(x: torch.Tensor) -> torch.Tensor:
        return x.sum().unsqueeze(0) + x.exp().sum().reshape(1)

    x = torch.randn(3)
    with torch.no_grad():
        _, graph = trace(run, (x,))
        assert isinstance(graph, TracedGraph)
        value = graph.call((x,))
    assert isinstance(value, torch.Tensor)
    assert not value._is_view()


def _unbound(graph: TracedGraph) -> set[str]:
    """The names a graph's source reads without binding them."""
    (function,) = ast.parse(graph.source).body
    assert isinstance(function, ast.FunctionDef)
    bound = {argument.arg for argument in function.args.args}
    bound |= {
        node.id
        for node in ast.walk(function)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }
    bound |= set(graph.graph.__globals__) | set(dir(builtins))
    return {
        node.id
        for node in ast.walk(function)
        if isinstance(node, ast.Name)
        and isinstance(node.ctx, ast.Load)
        and node.id not in bound
    }


def _branched_peaks(value: torch.Tensor) -> torch.Tensor:
    """Branch on the column peaks of a value, read through a scale by one."""
    peaks = torch.max(value, 0).values * 1.0
    if bool(peaks.sum() > 0):
        return peaks.exp() * 2.0
    return peaks.exp() - 1.0


def test_identities_on_items_of_results_keep_the_call_that_binds_them() -> None:
    """A graph whose identity reads an item of a call's results binds the call.

    Each path of the key is recorded, replayed, and every name its source
    reads is one it binds, takes as an argument, or holds as a constant.
    """
    cache, owner = GraphCache(), _Owner()
    values = (
        torch.tensor([[1.0, -2.0], [0.5, 3.0]]),
        torch.tensor([[-1.0, -2.0], [-0.5, -3.0]]),
    )
    for _ in range(2):
        for value in values:
            assert torch.equal(
                _call(cache, owner, _branched_peaks, value), _branched_peaks(value)
            )
    graphs = cache.paths(owner, signature((values[0],)))
    assert len(graphs) == 2
    for graph in graphs:
        assert isinstance(graph, TracedGraph)
        assert graph.calls < 6
        assert _unbound(graph) == set()


def _shifted_scaled_and_reshaped(value: torch.Tensor) -> torch.Tensor:
    """A sum whose shift by zero, scale by one, and reshape change nothing."""
    centred = (value - torch.zeros(3)) * torch.ones(3)
    return (centred.reshape(3) / 1.0).exp().sum()


def test_exact_identities_read_their_operand_beneath_transforms() -> None:
    """Graphs of the operations beneath transforms drop identities too."""
    cache, owner = GraphCache(), _Owner()
    for value in (torch.tensor([-0.0, 1.0, -2.0]), torch.tensor([0.5, -0.0, 4.0])):
        arguments = (value,)
        replayed = cache.call(
            owner,
            signature(arguments),
            _shifted_scaled_and_reshaped,
            arguments,
            physical=True,
        )
        assert torch.equal(replayed, _shifted_scaled_and_reshaped(value))
    (graph,) = cache.entries(owner).values()
    assert isinstance(graph, TracedGraph)
    assert graph.calls == 2


def _twice_exponentiated(value: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """A sum that exponentiates and transposes the same value twice."""
    first = (value.exp().t() * weight).sum()
    second = (value.exp().t() * 2.0).sum()
    return first + second


def test_repeated_calls_on_the_same_values_are_made_once() -> None:
    """A call the run repeats on unchanged values reads its first result."""
    cache, owner = GraphCache(), _Owner()
    weight = torch.tensor([[1.0, 2.0]], requires_grad=True)
    for value in (torch.tensor([[0.5], [-1.0]]), torch.tensor([[2.0], [0.0]])):
        traced = _call(cache, owner, _twice_exponentiated, value, weight)
        assert torch.equal(traced, _twice_exponentiated(value, weight))
        (grad,) = torch.autograd.grad(traced, weight)
        assert torch.equal(grad, value.exp().t())
    (graph,) = cache.entries(owner).values()
    assert isinstance(graph, TracedGraph)
    assert graph.calls == 7


def _summed_around_an_update(value: torch.Tensor) -> torch.Tensor:
    """Sum a made tensor, double it in place, and sum it again."""
    made = value.exp()
    before = made.sum()
    made.mul_(2.0)
    return before + made.sum()


def test_calls_after_an_update_of_what_they_read_are_made_again() -> None:
    """A call repeated after an update of the memory it reads is replayed."""
    cache, owner = GraphCache(), _Owner()
    for value in (torch.tensor([0.5, -1.0]), torch.tensor([2.0, 0.0])):
        traced = _call(cache, owner, _summed_around_an_update, value)
        assert torch.equal(traced, _summed_around_an_update(value))
    (graph,) = cache.entries(owner).values()
    assert isinstance(graph, TracedGraph)
    assert graph.calls == 5


def _less_negative_zero(value: torch.Tensor) -> torch.Tensor:
    """Subtract a negative zero, which turns a negative-zero entry positive."""
    return value - torch.tensor([-0.0])


def test_negative_zero_subtrahends_stay() -> None:
    """Subtracting negative zero is not an identity and is replayed."""
    cache, owner = GraphCache(), _Owner()
    _call(cache, owner, _less_negative_zero, torch.tensor([1.0]))
    replayed = _call(cache, owner, _less_negative_zero, torch.tensor([-0.0]))
    assert not bool(torch.signbit(replayed).any())
