"""Computations written for one position, evaluated at many.

`quivers._positions` runs a computation once over many positions on
values whose position axis is no part of their shape. The tests state
each of its operations against one call per position: checks that refuse
a position or raise, reductions that steer an iteration, routines over
arrays, conditionals, and functions of an explicit leading axis.
"""

from __future__ import annotations

import types
from collections.abc import Callable, Iterator

import pytest
import torch
from torch.distributions import (
    Distribution,
    Geometric,
    MultivariateNormal,
    Normal,
    Wishart,
)

from quivers import _positions
from quivers._positions import (
    PositionLayoutError,
    UnreadRefusalError,
    anywhere,
    branch,
    demand,
    depends_on_position,
    elementwise,
    entry_count,
    everywhere,
    largest,
    lift,
    map_positions,
    reject_unless,
    rejects_position,
)
from quivers._aten_graph import record_graph
from quivers._parameter_domains import demand_parameter
from quivers._traced import GraphCache
from quivers.continuous.inline import _normal_builder, _validated_build
from quivers.continuous.param_transforms import positive_parameter


@pytest.fixture(autouse=True)
def _double() -> Iterator[None]:
    """Compare in double precision."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def _rows(*values: float) -> torch.Tensor:
    """One coordinate per position."""
    return torch.tensor(values).unsqueeze(-1)


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_stock_normal_factory_preserves_draw_layout_and_gradient(
    dtype: torch.dtype,
) -> None:
    """Private Normal noise preserves the draw, its version, and its stream."""
    loc = torch.arange(20, dtype=dtype).reshape(4, 5).T.requires_grad_()
    scale = torch.full_like(loc, 2.0).requires_grad_()
    normal = Normal(loc, scale)
    shape = torch.Size([3])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2027)
        expected = normal.rsample(shape)
        state = torch.get_rng_state()
        torch.manual_seed(2027)
        actual = _positions.rsample_distribution(normal, shape)
        assert torch.equal(torch.get_rng_state(), state)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, check_stride=True)
    assert actual._version == expected._version
    actual_grads = torch.autograd.grad(actual.sum(), (loc, scale))
    expected_grads = torch.autograd.grad(expected.sum(), (loc, scale))
    torch.testing.assert_close(actual_grads, expected_grads, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_mapped_normal_replay_guards_broadcast_unit_scale(dtype: torch.dtype) -> None:
    locations = torch.linspace(-0.5, 0.5, 64, dtype=dtype).unsqueeze(-1)
    scale = torch.ones(100, dtype=dtype)
    cache = GraphCache()

    def draw(loc: torch.Tensor, width: torch.Tensor) -> torch.Tensor:
        return _positions.map_runs(
            lambda row: Normal(row, width, validate_args=False).rsample(), loc
        )

    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        draw(locations, scale)
        for index, final_width in enumerate((1.0, 0.75, 1.0, 1.25, 1.0)):
            scale[-1] = final_width
            seed = 805 + index
            torch.manual_seed(seed)
            expected = Normal(locations, scale, validate_args=False).rsample()
            expected_state = torch.get_rng_state()
            torch.manual_seed(seed)
            actual = cache.call_flat(draw, (), draw, (locations, scale), physical=True)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert torch.equal(torch.get_rng_state(), expected_state)
            graphs = cache._graphs[draw][()]
            assert isinstance(graphs, list)
            assert len(graphs) == min(index + 1, 2)


@pytest.mark.parametrize("check", [demand, reject_unless])
@pytest.mark.parametrize("shape", [(), (1,), (1, 1)])
def test_a_scalar_check_passes_or_raises(
    check: Callable[[torch.Tensor, Callable[[], Exception]], None],
    shape: tuple[int, ...],
) -> None:
    """Preserve the result of a scalar check without reducing its tensor.

    Parameters
    ----------
    check
        The kind of check, a demand or a position refusal.
    shape : tuple of int
        A shape with exactly one entry.
    """
    check(torch.full(shape, True), lambda: ValueError("scalar check"))
    with pytest.raises(ValueError, match="scalar check"):
        check(torch.full(shape, False), lambda: ValueError("scalar check"))


@pytest.mark.parametrize("explicit", [False, True])
def test_real_parameter_checks_keep_the_position_axis(explicit: bool) -> None:
    """Both infinities pass, and a NaN refuses its first position."""
    locations = torch.zeros(64, 20)
    locations[7, 10] = -torch.inf
    locations[11, 3] = torch.inf
    scale = torch.tensor(1.0)

    def checked(values: torch.Tensor) -> torch.Tensor:
        """Return the Normal locations after the real support check."""
        normal = _validated_build(_normal_builder, [values, scale])
        assert isinstance(normal, Normal)
        return normal.loc

    def evaluate(values: torch.Tensor) -> torch.Tensor:
        """Use the selected representation of the position axis."""
        return (
            lift(checked, "explicit locations", values) if explicit else checked(values)
        )

    actual = _positions.map_runs(evaluate, locations)
    torch.testing.assert_close(actual, locations, rtol=0, atol=0)
    locations[37, 19] = torch.nan
    locations[56, 0] = torch.nan
    with pytest.raises(_positions.RefusedRunError, match="at position 37 of 64"):
        _positions.map_runs(evaluate, locations)


@pytest.mark.parametrize("mapped", [False, True])
def test_aten_replay_guards_normal_locations(mapped: bool) -> None:
    """A changed location can invalidate a recorded real-parameter check."""
    scale = torch.tensor(1.0)

    def checked(values: torch.Tensor) -> torch.Tensor:
        normal = _validated_build(_normal_builder, [values, scale])
        assert isinstance(normal, Normal)
        return normal.loc

    def evaluate(values: torch.Tensor) -> tuple[torch.Tensor]:
        return (_positions.map_runs(checked, values) if mapped else checked(values),)

    locations = torch.zeros((64, 20) if mapped else (2,))
    with torch.no_grad():
        graph, _ = record_graph(evaluate, [locations])
        changed = torch.full_like(locations, torch.inf)
        replayed = graph.run([changed])
        assert replayed is not None
        assert torch.equal(replayed[0], changed)
        changed.flatten()[-1] = torch.nan
        assert graph.run([changed]) is None


@pytest.mark.parametrize("bad", [0.0, -0.0, -1.0, -torch.inf, torch.nan])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_mapped_positive_replay_reports_the_first_invalid_position(
    bad: float, dtype: torch.dtype
) -> None:
    """One bulk check accepts positive infinity and rechecks any changed scale."""
    cache = GraphCache()
    scales = torch.ones(2048, 1, dtype=dtype)
    scales[7] = torch.inf

    def check(values: torch.Tensor) -> torch.Tensor:
        return _positions.map_runs(lambda x: positive_parameter(x.expand(8)), values)

    with torch.no_grad():
        for _ in range(2):
            actual = cache.call_flat(check, (), check, (scales,), physical=True)
            assert torch.equal(actual, scales.expand(2048, 8))
        assert isinstance(cache._graphs[check][()], list)
        scales[500] = bad
        scales[701] = 0.0
        with pytest.raises(_positions.RefusedRunError, match="at position 500 of 2048"):
            cache.call_flat(check, (), check, (scales,), physical=True)


@pytest.mark.parametrize(
    "constraint, bad",
    [
        ("real", -torch.inf),
        ("real", torch.inf),
        ("real", torch.nan),
        ("positive", 0.0),
        ("positive", torch.nan),
        ("positive", torch.inf),
        ("unit_interval_half_open", 1.0),
        ("unit_interval_open_left", 0.0),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_mapped_interval_replay_rechecks_the_extrema(
    constraint: str, bad: float, dtype: torch.dtype
) -> None:
    """A replay that no longer passes the bulk check finds the first bad run."""
    cache = GraphCache()
    rows = torch.full((128, 16), 0.5, dtype=dtype)

    def checked(row: torch.Tensor) -> torch.Tensor:
        demand_parameter(row, "law", "value", constraint, rejects=True)
        return row * 2

    def check(values: torch.Tensor) -> torch.Tensor:
        return _positions.map_runs(checked, values)

    with torch.no_grad():
        for _ in range(2):
            actual = cache.call_flat(check, (), check, (rows,), physical=True)
            assert torch.equal(actual, rows * 2)
        assert isinstance(cache._graphs[check][()], list)
        rows[63, 7] = bad
        rows[90, 2] = bad
        with pytest.raises(_positions.RefusedRunError, match="at position 63 of 128"):
            cache.call_flat(check, (), check, (rows,), physical=True)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.5])
def test_single_run_interval_replay_rechecks_interior_entries(bad: float) -> None:
    """A scalar guard against extrema still detects an invalid interior value."""
    cache = GraphCache()
    series = torch.ones(2048, dtype=torch.float64)

    def check(values: torch.Tensor) -> torch.Tensor:
        demand_parameter(values, "law", "scale", "positive")
        return values * 2

    with torch.no_grad():
        for _ in range(2):
            actual = cache.call_flat(check, (), check, (series,), physical=True)
            assert torch.equal(actual, series * 2)
        assert isinstance(cache._graphs[check][()], list)
        series[733] = bad
        with pytest.raises(ValueError, match="scale"):
            cache.call_flat(check, (), check, (series,), physical=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_short_series_replays_a_boolean_finiteness_guard(dtype: torch.dtype) -> None:
    """Changing a finite sum reuses the graph even when the entries require grad."""
    cache = GraphCache()

    def check(values: torch.Tensor) -> torch.Tensor:
        demand_parameter(values, "law", "loc", "real")
        return values.clone()

    series = torch.ones(20, dtype=dtype, requires_grad=True)
    for number in (1.0, 0.5, torch.finfo(dtype).max, 2.0):
        with torch.no_grad():
            series.fill_(number)
        actual = cache.call_flat(check, (), check, (series,))
        assert torch.equal(actual, series)
        (gradient,) = torch.autograd.grad(actual.sum(), series)
        assert torch.equal(gradient, torch.ones_like(series))
        if number == 0.5:
            graphs = cache._graphs[check][()]
            assert isinstance(graphs, list) and len(graphs) == 1
    for invalid in (torch.nan, torch.inf, -torch.inf):
        with torch.no_grad():
            series[8] = invalid
        with pytest.raises(ValueError, match="loc"):
            cache.call_flat(check, (), check, (series,))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_a_finite_batch_can_overflow_its_sum(dtype: torch.dtype) -> None:
    """An overflow requires an exact check even when replaying a different batch."""
    cache = GraphCache()

    def checked(row: torch.Tensor) -> torch.Tensor:
        demand_parameter(row, "law", "loc", "real", rejects=True)
        return row.clone()

    def check(rows: torch.Tensor) -> torch.Tensor:
        return _positions.map_runs(checked, rows)

    rows = torch.ones(128, 16, dtype=dtype)
    with torch.no_grad():
        for number in (1.0, 0.5, torch.finfo(dtype).max, 2.0):
            rows.fill_(number)
            assert torch.equal(check(rows), rows)
            actual = cache.call_flat(check, (), check, (rows,), physical=True)
            assert torch.equal(actual, rows)
            if number == 0.5:
                # A changed, still finite sum leaves the guarded branch intact.
                graphs = cache._graphs[check][()]
                assert isinstance(graphs, list) and len(graphs) == 1
        rows[21, 4] = torch.inf
        with pytest.raises(_positions.RefusedRunError, match="at position 21 of 128"):
            check(rows)
        with pytest.raises(_positions.RefusedRunError, match="at position 21 of 128"):
            cache.call_flat(check, (), check, (rows,), physical=True)


def test_mixed_precision_interval_checks_preserve_live_gradients() -> None:
    """Guard reductions inspect detached data and leave the original operands live."""
    cache = GraphCache()

    def apply(location: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        demand_parameter(location, "law", "loc", "real")
        demand_parameter(scale, "law", "scale", "positive")
        return location * scale

    for multiplier in (1.0, 2.0):
        location = torch.full(
            (2048,), multiplier, dtype=torch.float64, requires_grad=True
        )
        scale = torch.full((2048,), 0.5, dtype=torch.float32, requires_grad=True)
        args = location, scale
        result = cache.call_flat(apply, (), apply, args)
        torch.testing.assert_close(result, apply(*args))
        actual = torch.autograd.grad(result.sum(), args)
        torch.testing.assert_close(actual, (scale.double(), location.float()))


def test_mapped_integer_interval_does_not_certify_fractional_entries() -> None:
    """The two extrema cannot witness integrality of the entries in between."""
    rows = torch.zeros((128, 16))
    rows[0, 0] = 1.0
    rows[55, 7] = 0.5

    def checked(row: torch.Tensor) -> torch.Tensor:
        demand_parameter(row, "law", "value", "nonnegative_integer", rejects=True)
        return row.sum()

    assert (~map_positions(checked, rows).accepted).nonzero().tolist() == [[55]]


def test_a_scalar_demand_is_checked_at_each_position() -> None:
    """A scalar predicate can fail at one position in a mapped call."""

    def checked(z: torch.Tensor) -> torch.Tensor:
        """Read the coordinate once its position passes the demand.

        Parameters
        ----------
        z
            The coordinate as a length-one row.

        Returns
        -------
        torch.Tensor
            The coordinate.

        Raises
        ------
        ArithmeticError
            If the coordinate is nonpositive.
        """
        value = z[0]
        demand(value > 0, lambda: ArithmeticError("nonpositive coordinate"))
        return value

    assert map_positions(checked, _rows(1.0, 2.0)).values.tolist() == [1.0, 2.0]
    with pytest.raises(ArithmeticError, match="nonpositive coordinate"):
        map_positions(checked, _rows(1.0, 0.0, 2.0))


def test_a_rejected_position_is_marked_and_the_others_run() -> None:
    def density(z: torch.Tensor) -> torch.Tensor:
        reject_unless(z > 0, lambda: ValueError("not positive"))
        return z.log().sum()

    found = map_positions(density, _rows(1.0, -1.0, 2.0))
    assert found.accepted.tolist() == [True, False, True]
    assert found.values[2] == torch.tensor(2.0).log()
    with pytest.raises(ValueError, match="not positive"):
        density(torch.tensor([-1.0]))


def test_a_check_of_a_shared_value_raises_for_the_call() -> None:
    def density(z: torch.Tensor) -> torch.Tensor:
        reject_unless(torch.tensor(False), lambda: ValueError("shared"))
        return z.sum()

    with pytest.raises(ValueError, match="shared"):
        map_positions(density, _rows(1.0, 2.0))


def test_a_demand_raises_unless_its_positions_were_rejected_before() -> None:
    def density(z: torch.Tensor) -> torch.Tensor:
        reject_unless(z < 10, lambda: ValueError("large"))
        demand(z < 5, lambda: ArithmeticError("defect"))
        return z.sum()

    found = map_positions(density, _rows(1.0, 20.0))
    assert found.accepted.tolist() == [True, False]
    with pytest.raises(ArithmeticError, match="defect"):
        map_positions(density, _rows(1.0, 7.0))


@pytest.mark.parametrize(
    "build",
    [
        lambda z: Normal(0.0, z[0]).log_prob(torch.tensor(0.3)),
        lambda z: MultivariateNormal(
            torch.zeros(2), covariance_matrix=z[0] * torch.eye(2)
        ).log_prob(torch.ones(2)),
        lambda z: torch.linalg.cholesky(z[0] * torch.eye(2)).sum(),
        lambda z: torch.linalg.inv((z[0] + 1.0) * torch.eye(2)).sum(),
        lambda z: torch.linalg.solve((z[0] + 1.0) * torch.eye(2), torch.ones(2)).sum(),
    ],
)
def test_validators_and_factorizations_refuse_their_positions(
    build: Callable[[torch.Tensor], torch.Tensor],
) -> None:
    rows = _rows(1.0, -1.0, 2.0)
    found = map_positions(build, rows)
    assert found.accepted.tolist() == [True, False, True]
    for index in (0, 2):
        torch.testing.assert_close(
            found.values[index], build(rows[index]), rtol=1e-13, atol=0.0
        )
    with pytest.raises((ValueError, torch.linalg.LinAlgError)):
        build(rows[1])


@pytest.mark.parametrize(
    "build",
    [
        lambda z: Geometric(z[0]).mean,
        lambda z: Wishart(z[0], scale_tril=torch.eye(2)).log_prob(torch.eye(2)),
    ],
)
def test_a_validator_that_marks_a_defect_raises(
    build: Callable[[torch.Tensor], torch.Tensor],
) -> None:
    """Their constructors raise from their own frame, which no sampler reads
    as a position."""
    with pytest.raises(ValueError):
        build(torch.tensor([0.0]))
    with pytest.raises(ValueError):
        map_positions(build, _rows(0.0, 0.0))


# ---------------------------------------------------------------------------
# Reductions over the positions
# ---------------------------------------------------------------------------


def test_reductions_read_every_position() -> None:
    read: list[tuple[bool, bool, float, int]] = []

    def density(z: torch.Tensor) -> torch.Tensor:
        read.append(
            (everywhere(z > 0), anywhere(z > 2), largest(z, 0.0), entry_count(z))
        )
        return z.sum()

    map_positions(density, torch.tensor([[1.0, 2.0], [0.5, 3.0]]))
    map_positions(density, torch.tensor([[1.0, 2.0], [-0.5, 1.0]]))
    assert read == [(True, True, 3.0, 4), (False, False, 2.0, 4)]
    assert everywhere(torch.tensor([True, True]))
    assert entry_count(torch.zeros(2, 3)) == 6
    assert largest(torch.zeros(0), 1.5) == 1.5


def test_reductions_leave_out_rejected_positions() -> None:
    """An iteration stops when the positions still accepted have converged."""
    read: list[tuple[bool, float]] = []

    def density(z: torch.Tensor) -> torch.Tensor:
        reject_unless(z > 0, lambda: ValueError("not positive"))
        read.append((everywhere(z > 0), largest(z, -1.0)))
        return z.sum()

    map_positions(density, _rows(1.0, -7.0))
    map_positions(density, _rows(-1.0, -7.0))
    assert read == [(True, 1.0), (True, -1.0)]


def test_dependence_on_the_position() -> None:
    read: list[tuple[bool, bool]] = []

    def density(z: torch.Tensor) -> torch.Tensor:
        shared = torch.arange(3.0)
        read.append((depends_on_position(z + shared[0]), depends_on_position(shared)))
        return z.sum()

    map_positions(density, _rows(1.0, 2.0))
    assert read == [(True, False)]
    assert not depends_on_position(torch.zeros(2))


# ---------------------------------------------------------------------------
# Routines over arrays, explicit axes, and conditionals
# ---------------------------------------------------------------------------


@elementwise
def _selected(a: torch.Tensor, b: torch.Tensor, *, shift: float) -> torch.Tensor:
    """A routine that selects its entries by value."""
    a, b = torch.broadcast_tensors(a, b)
    out = a * b + shift
    chosen = a > 0
    if bool(chosen.any()):
        out = out.index_put((chosen,), a[chosen].log() + b[chosen])
    return out


@pytest.mark.parametrize("rows", [1, 3, 4])
def test_an_elementwise_routine_aligns_the_positions_ahead_of_its_axes(
    rows: int,
) -> None:
    """A scalar of the position against a vector of the same length as the
    batch is broadcast along the vector, not along the positions."""
    table = torch.arange(3.0)

    def density(z: torch.Tensor) -> torch.Tensor:
        return (
            _selected(z[0], table, shift=0.5).sum()
            + _selected(table, z, shift=0.0).square().sum()
        )

    positions = torch.randn(rows, 3, generator=torch.Generator().manual_seed(0))
    found = map_positions(density, positions)
    single = torch.stack([density(row) for row in positions])
    torch.testing.assert_close(found.values, single, rtol=1e-13, atol=0.0)


def test_an_elementwise_routine_is_differentiated() -> None:
    positions = torch.randn(4, 3, generator=torch.Generator().manual_seed(0))

    def density(z: torch.Tensor) -> torch.Tensor:
        return _selected(z, z.flip(0), shift=0.0).sum()

    leaf = positions.clone().requires_grad_()
    (together,) = torch.autograd.grad(map_positions(density, leaf).values.sum(), leaf)
    for index, row in enumerate(positions):
        own = row.clone().requires_grad_()
        (alone,) = torch.autograd.grad(density(own), own)
        torch.testing.assert_close(together[index], alone, rtol=1e-13, atol=0.0)


def test_a_lifted_function_gets_the_axis_and_must_return_it() -> None:
    seen: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def total(values: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        seen.append((tuple(values["z"].shape), tuple(values["shared"].shape)))
        return {"sum": (values["z"] * values["shared"]).sum(-1)}

    def density(z: torch.Tensor) -> torch.Tensor:
        return lift(total, "total", {"z": z, "shared": torch.ones(2)})["sum"]

    positions = torch.randn(5, 2)
    found = map_positions(density, positions)
    assert seen == [((5, 2), (2,))]
    assert torch.equal(found.values, positions.sum(-1))
    assert lift(total, "total", {"z": torch.ones(2), "shared": torch.ones(2)})[
        "sum"
    ] == torch.tensor(2.0)
    with pytest.raises(PositionLayoutError, match="reduction"):
        map_positions(lambda z: lift(torch.sum, "reduction", z), positions)


def test_a_check_inside_a_lifted_function_is_read_per_position() -> None:
    def inner(z: torch.Tensor) -> torch.Tensor:
        reject_unless(z > 0, lambda: ValueError("inner"))
        return Normal(0.0, z + 1.0).log_prob(torch.tensor(0.2)).sum(-1)

    found = map_positions(lambda z: lift(inner, "inner", z), _rows(1.0, -0.5, 2.0))
    assert found.accepted.tolist() == [True, False, True]


def test_a_branch_is_computed_only_where_it_is_taken() -> None:
    """The square root is differentiated at no position below zero."""

    def above(z: torch.Tensor) -> torch.Tensor:
        reject_unless(z < 10, lambda: ValueError("large"))
        return z.sqrt().sum()

    def below(z: torch.Tensor) -> torch.Tensor:
        return z.square().sum() * torch.tensor(3.0)

    def density(z: torch.Tensor) -> torch.Tensor:
        return branch((z > 0).all(), above, below, z)

    rows = _rows(4.0, -1.0, 0.0, 9.0, -50.0, 20.0)
    leaf = rows.clone().requires_grad_()
    found = map_positions(density, leaf)
    assert found.accepted.tolist() == [True, True, True, True, True, False]
    assert found.values[:5].tolist() == [2.0, 3.0, 0.0, 3.0, 7500.0]
    (grad,) = torch.autograd.grad(found.values[:5].sum(), leaf)
    assert grad[:5].squeeze(-1).tolist() == [0.25, -6.0, 0.0, 1 / 6, -300.0]
    assert map_positions(density, _rows(1.0, 4.0)).values.tolist() == [1.0, 2.0]


@pytest.mark.parametrize("pass_shared", [False, True])
def test_branch_without_position_dependent_arguments(pass_shared: bool) -> None:
    shared = torch.tensor(3.0, requires_grad=True)

    def density(row: torch.Tensor) -> torch.Tensor:
        chosen = (row > 0).all()
        if pass_shared:
            return branch(chosen, torch.square, torch.neg, shared)
        return branch(chosen, lambda _: shared.square(), lambda _: -shared, ())

    result = map_positions(density, _rows(1.0, -1.0, 2.0)).values
    torch.testing.assert_close(result, torch.tensor([9.0, -3.0, 9.0]))
    (gradient,) = torch.autograd.grad(result.sum(), shared)
    torch.testing.assert_close(gradient, torch.tensor(11.0))


def test_branches_of_different_shapes_have_no_common_array() -> None:
    def density(z: torch.Tensor) -> torch.Tensor:
        return branch((z > 0).all(), lambda v: v, lambda v: torch.cat([v, v]), z).sum()

    assert density(torch.tensor([1.0])) == 1.0
    with pytest.raises(PositionLayoutError, match="different shapes"):
        map_positions(density, _rows(1.0, -1.0))


def test_a_function_runs_once_whatever_the_number_of_positions() -> None:
    calls: list[int] = []

    def density(z: torch.Tensor) -> torch.Tensor:
        calls.append(1)
        return z.square().sum()

    map_positions(density, torch.zeros(1000, 2))
    assert calls == [1]


def test_a_shared_operand_returned_as_it_was_is_not_taken_for_a_row() -> None:
    """Converting a datum to a row's type returns the datum itself, whose
    check is then the datum's and not the rows'."""
    datum = torch.tensor([1.0, 2.0])

    def inner(z: torch.Tensor) -> torch.Tensor:
        converted = datum.type_as(z)
        assert converted is datum
        return Normal(converted, 1.0).log_prob(z.unsqueeze(-1)).sum(-1)

    rows = torch.tensor([0.5, -0.5])
    found = map_positions(lambda z: lift(inner, "inner", z), rows)
    assert found.accepted.all()
    assert not vars(datum)
    in_place = torch.zeros(2)

    def changed(z: torch.Tensor) -> torch.Tensor:
        own = in_place.clone()
        own.add_(z)
        reject_unless(own > 0, lambda: ValueError("own"))
        return own

    found = map_positions(lambda z: lift(changed, "changed", z), rows)
    assert found.accepted.tolist() == [True, False]


# ---------------------------------------------------------------------------
# One refused position never affects another
# ---------------------------------------------------------------------------


@pytest.fixture
def _unchecked(monkeypatch: pytest.MonkeyPatch) -> None:
    """Evaluate without the contract check, to reach the guard behind it."""
    monkeypatch.setattr(_positions, "_check_contract", lambda: None)


def _scale(z: torch.Tensor) -> torch.Tensor:
    """A density whose scale validator refuses a nonpositive position."""
    return Normal(0.0, z, validate_args=True).log_prob(torch.tensor(0.3)).sum()


def test_a_validator_asking_from_a_helper_is_read_per_position(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Torch may move a validator's question into a function it calls."""
    namespace: dict[str, object] = {
        "__name__": "torch.distributions.distribution",
        "torch": torch,
    }
    exec(  # noqa: S102 - the helper has to live in torch's namespace
        """
def all_true(valid, message):
    return bool(torch._is_all_true(valid))


def validate(self, value):
    valid = self.support.check(value)
    if not all_true(valid, "outside"):
        raise ValueError("outside the support")
""",
        namespace,
    )
    validate = namespace["validate"]
    assert isinstance(validate, types.FunctionType)
    verdicts = {
        **_positions._VALIDATORS,
        validate.__code__: _positions._Verdict(accepts=True, refuses=True),
    }
    monkeypatch.setattr(_positions, "_VALIDATORS", verdicts)
    monkeypatch.setattr(Distribution, "_validate_sample", validate)
    found = map_positions(
        lambda z: (
            torch.distributions.Exponential(1.0, validate_args=True).log_prob(z).sum()
        ),
        _rows(1.0, -1.0, 2.0),
    )
    assert found.accepted.tolist() == [True, False, True]


def test_an_unknown_validator_stops_the_evaluation(
    monkeypatch: pytest.MonkeyPatch, _unchecked: None
) -> None:
    """A question no verdict covers is not answered once for every position."""
    verdicts = dict(_positions._VALIDATORS)
    del verdicts[Distribution.__init__.__code__]
    monkeypatch.setattr(_positions, "_VALIDATORS", verdicts)
    with pytest.raises(UnreadRefusalError, match=torch.__version__.split("+")[0]):
        map_positions(_scale, _rows(1.0, -1.0))


@pytest.mark.parametrize(
    "verdict",
    [
        pytest.param(
            _positions._Verdict(accepts=False, refuses=True),
            id="refuses-every-position",
        ),
        pytest.param(
            _positions._Verdict(
                accepts=True,
                valid=lambda frame: torch.ones_like(frame.f_locals["valid"]),
                refuses=True,
            ),
            id="refuses-none",
        ),
        pytest.param(
            _positions._Verdict(
                accepts=True, valid=lambda frame: ~frame.f_locals["valid"], refuses=True
            ),
            id="refuses-the-others",
        ),
    ],
)
def test_a_wrong_verdict_fails_the_contract(
    monkeypatch: pytest.MonkeyPatch, verdict: _positions._Verdict
) -> None:
    """Refusing the wrong positions names the torch version."""
    verdicts = {**_positions._VALIDATORS, Distribution.__init__.__code__: verdict}
    monkeypatch.setattr(_positions, "_VALIDATORS", verdicts)
    _positions._check_contract.cache_clear()
    try:
        with pytest.raises(UnreadRefusalError, match=torch.__version__.split("+")[0]):
            map_positions(_scale, _rows(1.0, 2.0))
    finally:
        _positions._check_contract.cache_clear()


def test_the_contract_is_checked_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def counted(z: torch.Tensor) -> torch.Tensor:
        calls.append(1)
        return _scale(z)

    monkeypatch.setattr(_positions, "_CONTRACT", (("counted", counted),))
    _positions._check_contract.cache_clear()
    try:
        map_positions(_scale, _rows(1.0, 2.0))
        checked = len(calls)
        map_positions(_scale, _rows(1.0, 2.0))
        assert checked and len(calls) == checked
    finally:
        _positions._check_contract.cache_clear()


@pytest.mark.parametrize("merge", [torch._is_all_true, torch._is_any_true])
def test_a_reduction_over_the_positions_is_not_read_as_one_answer(
    merge: Callable[[torch.Tensor], torch.Tensor],
) -> None:
    with pytest.raises(UnreadRefusalError, match="every position"):
        map_positions(lambda z: z.sum() * merge(z > 0), _rows(1.0, -1.0))


def test_an_unread_factorization_stops_the_evaluation(
    monkeypatch: pytest.MonkeyPatch, _unchecked: None
) -> None:
    """A factorization that raises for the batch is not every row's refusal."""
    monkeypatch.setattr(_positions, "_FACTORIZATIONS", {})
    with pytest.raises((UnreadRefusalError, RuntimeError)) as stopped:
        map_positions(
            lambda z: torch.linalg.cholesky(z * torch.eye(2)).sum(), _rows(1.0, -1.0)
        )
    assert not rejects_position(stopped.value)


def test_a_refusal_raised_for_the_call_is_not_every_positions() -> None:
    """An error that marks a position, raised for all of them by a check no
    position accounts for."""

    def density(z: torch.Tensor) -> torch.Tensor:
        raise torch.linalg.LinAlgError("one of the matrices")

    with pytest.raises(UnreadRefusalError, match="one of the matrices"):
        map_positions(density, _rows(1.0, 2.0))


def test_an_unread_refusal_is_never_a_position_outside_the_support() -> None:
    assert not rejects_position(UnreadRefusalError("a check"))

    def inner(z: torch.Tensor) -> torch.Tensor:
        values = torch.tensor(z.detach().tolist())
        reject_unless(values > 0, lambda: ValueError("inner"))
        return z

    with pytest.raises(PositionLayoutError) as stopped:
        map_positions(lambda z: lift(inner, "inner", z).sum(), _rows(1.0, -1.0))
    assert not rejects_position(stopped.value)


def test_a_value_every_position_shares_refuses_them_all() -> None:
    with pytest.raises(ValueError) as shared:
        map_positions(lambda z: z.sum() + _scale(torch.tensor(-1.0)), _rows(1.0, 2.0))
    assert rejects_position(shared.value)


def test_a_shared_refusal_in_a_branch_refuses_the_positions_that_take_it() -> None:
    def density(z: torch.Tensor) -> torch.Tensor:
        return branch(
            (z > 0).all(),
            lambda v: v.sum(),
            lambda v: v.sum() + _scale(torch.tensor(-1.0)),
            z,
        )

    found = map_positions(density, _rows(1.0, -1.0, 3.0))
    assert found.accepted.tolist() == [True, False, True]
    assert found.values[found.accepted].tolist() == [1.0, 3.0]
    with pytest.raises(ValueError) as everyone:
        map_positions(density, _rows(-1.0, -2.0))
    assert rejects_position(everyone.value)


def test_a_refused_position_does_not_reach_a_routine_over_the_array() -> None:
    """The routine raises, and iterates, on the values it is given."""

    @elementwise
    def routine(value: torch.Tensor) -> torch.Tensor:
        if bool((value < 0).any()) or bool(value.isnan().any()):
            raise ArithmeticError("outside the routine's domain")
        return value.sqrt()

    def density(z: torch.Tensor) -> torch.Tensor:
        reject_unless(z >= 0, lambda: ValueError("negative"))
        return routine(z).sum()

    rows = _rows(4.0, -1.0, float("nan"), 9.0).requires_grad_()
    found = map_positions(density, rows)
    assert found.accepted.tolist() == [True, False, False, True]
    assert found.values[found.accepted].tolist() == [2.0, 3.0]
    (grad,) = torch.autograd.grad(found.values[found.accepted].sum(), rows)
    assert grad.flatten().tolist()[:1] == [0.25] and grad[3].item() == 1 / 6
    none = map_positions(lambda z: lift(torch.neg, "neg", z).sum(), _rows(1.0, -1.0))
    assert none.values.tolist() == [-1.0, 1.0]


def test_a_defect_of_a_refused_position_does_not_raise() -> None:
    def density(z: torch.Tensor) -> torch.Tensor:
        reject_unless(z > 0, lambda: ValueError("negative"))
        demand(z > 0, lambda: ArithmeticError("defect"))
        return z.sum()

    assert map_positions(density, _rows(1.0, -1.0)).accepted.tolist() == [True, False]


@pytest.mark.parametrize(
    "decompose",
    [
        lambda m: torch.linalg.eigvalsh(m),
        lambda m: torch.linalg.eigh(m).eigenvalues,
        lambda m: torch.linalg.svdvals(m),
        lambda m: torch.linalg.svd(m).S,
    ],
)
def test_a_matrix_that_is_not_finite_has_no_decomposition_of_another(
    decompose: Callable[[torch.Tensor], torch.Tensor],
) -> None:
    def density(z: torch.Tensor) -> torch.Tensor:
        return decompose(z[0] * torch.diag(torch.tensor([1.0, 2.0]))).sum()

    found = map_positions(density, _rows(1.0, float("nan"), 3.0))
    assert found.values.isnan().tolist() == [False, True, False]
    torch.testing.assert_close(found.values[[0, 2]], torch.tensor([3.0, 9.0]))


def test_the_gradient_of_one_position_holds_nothing_of_another() -> None:
    """A row whose derivative is not finite leaves the others' derivatives."""

    def density(z: torch.Tensor) -> torch.Tensor:
        return (_scale(z[:1].abs()) + z[1:].log().sum()) + torch.linalg.cholesky(
            z[:1] * torch.eye(2)
        ).diagonal().log().sum()

    rows = torch.tensor([[1.0, 2.0], [-1.0, -2.0], [2.0, 0.0], [3.0, 1.0]])
    leaf = rows.clone().requires_grad_()
    found = map_positions(density, leaf)
    kept = found.accepted & torch.isfinite(found.values)
    assert kept.tolist() == [True, False, False, True]
    (grad,) = torch.autograd.grad(found.values[kept].sum(), leaf)
    for index in (0, 3):
        own = rows[index].clone().requires_grad_()
        (alone,) = torch.autograd.grad(density(own), own)
        torch.testing.assert_close(grad[index], alone, rtol=1e-13, atol=0.0)
