"""A site performed in a loop is one stacked site on every machine.

A scan's step program and an effectful fold both run as a QIEC ``Loop``.
A site the loop's body performs is one site whose leading occurrence axes
index the iterations in order, one axis per enclosing loop. These tests
check that (i) the compiled joint, the reference machine, and an
independent oracle agree on the log joint and its gradient at float64 for
a scanned random walk, an effectful fold, and a nested fold; (ii) traces
lay the occurrences out as stacked sites and bindings; (iii) one kernel
serves a run-time trip count of any length; (iv) the reference machine's
cost is linear in the trip count; (v) sampling a stacked site draws the
moments the program implies; and (vi) values whose occurrence axes
disagree with the occurrences reached are refused.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch
import torch.distributions as D

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.effects.forward_plan import ForwardPlan, prepare_forward
from quivers.effects.joint_plan import JointPlan, prepare_joint
from quivers.inference import forward_runs
from quivers.inference.trace import trace
from quivers.qiec.evaluator import Evaluator, InvalidHandlerError

_DTYPE = torch.float64

#: A scan whose step program draws one state per position.
_WALK = """
object Val : Real 1

program cell(u_t, h_prev) : Val * Val -> Val
    let m = 0.8 * h_prev + u_t
    let h <- sample Normal(loc=m, scale=0.5)
    return h

define deep = scan(cell)

program prog : Val -> Val
    let last <- apply deep
    return last

export prog
"""

#: An effectful fold whose step performs a ``shock`` site per element.
_FOLD = """
instance random : Random

object One : FinSet 1

define walk_step(x : Real, u : Real) : Real !{random} =
    let e <- perform random.sample[Real](site("shock"), Normal(loc=0.5 * x, scale=1.0))
    return e + u

object Values : Real 1

program walk(us : Real[Fin 5]) : One -> Values
    let level <- fold(us, 0.0, x -> u -> walk_step(x, u))
    let w <- sample Normal(loc=level, scale=1.0)
    return w

export walk
"""

#: A fold over rows whose step folds the row, performing ``shock`` per entry.
_GRID = """
instance random : Random

object One : FinSet 1

define inner_step(x : Real, u : Real) : Real !{random} =
    let e <- perform random.sample[Real](site("shock"), Normal(loc=0.5 * x, scale=1.0))
    return e + u

define row(x : Real, us : Real[Fin 3]) : Real !{random} =
    fold(us, x, y -> u -> inner_step(y, u))

object Values : Real 1

program grid(uss : Real[Fin 2, Fin 3]) : One -> Values
    let level <- fold(uss, 0.0, x -> us -> row(x, us))
    let w <- sample Normal(loc=level, scale=1.0)
    return w

export grid
"""


@pytest.fixture(autouse=True)
def _double() -> Iterator[None]:
    """Run every test at float64."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(_DTYPE)
    yield
    torch.set_default_dtype(previous)


def _walk() -> MonadicProgram:
    """The scanned random walk.

    Returns
    -------
    MonadicProgram
        The compiled program.
    """
    program = loads(_WALK).morphism
    assert isinstance(program, MonadicProgram)
    return program


def _walk_oracle(x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """The scanned walk's log joint, written as a plain recursion.

    Parameters
    ----------
    x : torch.Tensor
        The inputs, ``(1, T, 1)``.
    h : torch.Tensor
        The states, ``(1, T, 1)``.

    Returns
    -------
    torch.Tensor
        The log joint, a scalar.
    """
    previous = torch.zeros(1, 1, dtype=_DTYPE)
    total = torch.zeros((), dtype=_DTYPE)
    for position in range(int(x.shape[1])):
        mean = 0.8 * previous + x[:, position]
        total = total + D.Normal(mean, 0.5).log_prob(h[:, position]).sum()
        previous = h[:, position]
    return total


def _fold_oracle(
    shocks: torch.Tensor, us: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    """An effectful fold's log joint over its rows, as a plain recursion.

    Parameters
    ----------
    shocks : torch.Tensor
        The shocks, laid out as the elements ``us`` are.
    us : torch.Tensor
        The folded elements.
    w : torch.Tensor
        The final draw's value.

    Returns
    -------
    torch.Tensor
        The log joint, a scalar.
    """
    level = torch.zeros((), dtype=_DTYPE)
    total = torch.zeros((), dtype=_DTYPE)
    for shock, u in zip(shocks.reshape(-1), us.reshape(-1), strict=True):
        total = total + D.Normal(0.5 * level, 1.0).log_prob(shock)
        level = shock + u
    return total + D.Normal(level, 1.0).log_prob(w.reshape(()))


def _reference_joint(
    program: torch.nn.Module, x: torch.Tensor, values: dict[str, torch.Tensor]
) -> torch.Tensor:
    """The reference machine's joint: the sum of a replayed trace's densities.

    Parameters
    ----------
    program : torch.nn.Module
        The program.
    x : torch.Tensor
        The input.
    values : dict[str, torch.Tensor]
        Every site's value and the host data.

    Returns
    -------
    torch.Tensor
        The joint, a scalar.
    """
    recorded = trace(program, x, values)
    return sum(
        (site.log_prob.sum() for site in recorded.sites.values()),
        start=torch.zeros((), dtype=_DTYPE),
    )


@pytest.mark.parametrize("steps", [1, 5, 9])
def test_scanned_walk_agrees_on_every_machine(steps: int) -> None:
    """The compiled joint, the reference machine, and the oracle agree."""
    program = _walk()
    generator = torch.Generator().manual_seed(steps)
    x = torch.randn(1, steps, 1, generator=generator)
    h = torch.randn(1, steps, 1, generator=generator, requires_grad=True)
    plan = prepare_joint(program, x, {"h": h})
    assert isinstance(plan, JointPlan), plan
    compiled = program.log_joint(x, {"h": h}).sum()
    reference = _reference_joint(program, x, {"h": h})
    oracle = _walk_oracle(x, h)
    (compiled_slope,) = torch.autograd.grad(compiled, h)
    (reference_slope,) = torch.autograd.grad(reference, h)
    (oracle_slope,) = torch.autograd.grad(oracle, h)
    for value in (compiled, reference):
        assert float(value) == pytest.approx(float(oracle), rel=1e-12, abs=1e-12)
    for slope in (compiled_slope, reference_slope):
        torch.testing.assert_close(slope, oracle_slope, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("shared", [False, True])
def test_a_batch_observes_stacked_trajectories(shared: bool) -> None:
    """Each run reads its own trajectory or the single shared trajectory.

    Parameters
    ----------
    shared : bool
        Whether the same trajectory is conditioned on in both runs.
    """
    program = _walk()
    x = torch.tensor([[[0.1], [0.5], [-0.3]], [[1.3], [-0.2], [0.7]]])
    h = torch.tensor([[[0.0], [-0.2], [1.0]], [[0.7], [0.8], [-0.6]]])
    if shared:
        h = h[:1]
    recorded = trace(program, x, {"h": h})
    expected = h.expand_as(x)
    torch.testing.assert_close(recorded.sites["h"].value, expected)
    oracle = torch.stack(
        [_walk_oracle(x_run[None], h_run[None]) for x_run, h_run in zip(x, expected)]
    )
    torch.testing.assert_close(recorded.sites["h"].log_prob, oracle)
    torch.testing.assert_close(program.log_joint(x, {"h": h}), oracle)


def test_a_stacked_trajectory_refuses_an_incompatible_run_axis() -> None:
    """Three trajectories cannot condition two runs."""
    program = _walk()
    x = torch.zeros(2, 4, 1)
    h = torch.zeros(3, 4, 1)
    with pytest.raises(ValueError, match="leading run axis of length 1 or 2"):
        trace(program, x, {"h": h})


def test_a_scan_records_stacked_sites_and_bindings() -> None:
    """A scanned site and a scanned let are each one stacked entry."""
    x = torch.randn(1, 4, 1)
    recorded = trace(_walk(), x)
    assert set(recorded.sites) == {"m", "h"}
    for name in ("m", "h"):
        assert tuple(recorded.sites[name].value.shape) == (1, 4, 1)
    # Each entry of the stacked let is the mean its position computed.
    h = recorded.sites["h"].value
    previous = torch.cat([torch.zeros(1, 1, 1), h[:, :-1]], dim=1)
    torch.testing.assert_close(
        recorded.sites["m"].value, 0.8 * previous + x, rtol=1e-15, atol=1e-15
    )


def test_one_kernel_serves_a_run_time_trip_count() -> None:
    """A scan's trip count is read when it runs, so lengths share a kernel."""
    program = _walk()
    for steps in (3, 6):
        x = torch.randn(1, steps, 1)
        h = torch.randn(1, steps, 1)
        joint = program.log_joint(x, {"h": h}).sum()
        assert float(joint) == pytest.approx(
            float(_walk_oracle(x, h)), rel=1e-12, abs=1e-12
        )


def test_the_reference_machine_is_linear_in_the_trip_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The frames the machine walks per request do not grow with the position.

    Every request walks the machine's stack to address itself; a stack
    that grows by a frame per answered request makes the walk quadratic
    in the trip count. A tenfold longer scan may walk at most twelve times
    as many frames.
    """
    walked = [0]
    original = Evaluator._dynamic_path

    def counting(stack: list[object]) -> object:
        walked[0] += len(stack)
        return original(stack)

    monkeypatch.setattr(Evaluator, "_dynamic_path", staticmethod(counting))
    program = _walk()
    counts: list[int] = []
    for steps in (40, 400):
        walked[0] = 0
        trace(program, torch.randn(1, steps, 1), {"h": torch.randn(1, steps, 1)})
        counts.append(walked[0])
    assert counts[1] <= 12 * counts[0], counts


def test_an_effectful_fold_is_one_stacked_site() -> None:
    """A fold's step performing a site gives one site over the iterations."""
    program = loads(_FOLD).morphism
    us = torch.arange(5.0)
    recorded = trace(program, torch.zeros(1, 1), {"us": us})
    assert set(recorded.sites) == {"shock", "w"}
    assert tuple(recorded.sites["shock"].value.shape) == (1, 5)
    shocks = torch.tensor([0.3, -0.2, 0.5, 1.0, -1.1], requires_grad=True)
    w = torch.zeros(1)
    values = {"us": us, "w": w, "shock": shocks}
    joint = program.log_joint(torch.zeros(1, 1), values).sum()
    reference = _reference_joint(program, torch.zeros(1, 1), values)
    oracle = _fold_oracle(shocks, us, w)
    (slope,) = torch.autograd.grad(joint, shocks)
    (reference_slope,) = torch.autograd.grad(reference, shocks)
    (oracle_slope,) = torch.autograd.grad(oracle, shocks)
    for value in (joint, reference):
        assert float(value) == pytest.approx(float(oracle), rel=1e-12, abs=1e-12)
    for each in (slope, reference_slope):
        torch.testing.assert_close(each, oracle_slope, rtol=1e-12, atol=1e-12)


def test_a_nested_fold_stacks_one_axis_per_level() -> None:
    """A fold within a fold gives the site an occurrence axis per level."""
    program = loads(_GRID).morphism
    uss = torch.arange(6.0).reshape(2, 3)
    recorded = trace(program, torch.zeros(1, 1), {"uss": uss})
    assert tuple(recorded.sites["shock"].value.shape) == (1, 2, 3)
    shocks = torch.randn(2, 3, generator=torch.Generator().manual_seed(3))
    shocks.requires_grad_()
    w = torch.zeros(1)
    values = {"uss": uss, "w": w, "shock": shocks}
    joint = program.log_joint(torch.zeros(1, 1), values).sum()
    oracle = _fold_oracle(shocks, uss, w)
    (slope,) = torch.autograd.grad(joint, shocks)
    (oracle_slope,) = torch.autograd.grad(oracle, shocks)
    assert float(joint) == pytest.approx(float(oracle), rel=1e-12, abs=1e-12)
    torch.testing.assert_close(slope, oracle_slope, rtol=1e-12, atol=1e-12)


def test_sampling_a_nested_fold_draws_its_moments() -> None:
    """Each occurrence's draws have the mean and variance the recursion implies.

    With ``x`` the running level, ``shock[i, j] ~ Normal(x / 2, 1)`` and
    ``x <- shock[i, j] + uss[i, j]``, so the means are half the previous
    level's mean and the variances ``1 + v / 4`` of the previous ``v``.
    The tolerances are four standard errors at 20000 draws.
    """
    torch.manual_seed(20261215)
    program = loads(_GRID).morphism
    uss = torch.arange(6.0).reshape(2, 3)
    runs = 20000
    draws = trace(program, torch.zeros(runs, 1), {"uss": uss}).sites["shock"].value
    assert tuple(draws.shape) == (runs, 2, 3)
    mean, variance = 0.0, 0.0
    level_mean, level_variance = 0.0, 0.0
    for position, u in enumerate(uss.reshape(-1).tolist()):
        mean = 0.5 * level_mean
        variance = 1.0 + 0.25 * level_variance
        column = draws.reshape(runs, -1)[:, position]
        error = (variance / runs) ** 0.5
        assert float(column.mean()) == pytest.approx(mean, abs=4 * error)
        assert float(column.var()) == pytest.approx(
            variance, abs=4 * variance * (2 / runs) ** 0.5
        )
        level_mean, level_variance = mean + u, variance


def test_compiled_forward_runs_draw_a_scan_s_moments() -> None:
    """Forward runs of a scan compile and draw the recursion's moments.

    With ``h_t ~ Normal(0.8 h_{t-1} + u_t, 0.5)`` from ``h_{-1} = 0``, the
    means follow ``0.8 m + u_t`` and the variances ``0.64 v + 0.25``. The
    tolerances are four standard errors at 20000 runs.
    """
    torch.manual_seed(20261216)
    program = _walk()
    steps, runs = 6, 20000
    x = torch.randn(1, steps, 1)
    assert isinstance(prepare_forward(program, x, {}), ForwardPlan)
    drawn = forward_runs(program, x, repeats=runs)
    assert tuple(drawn.sites["h"].shape) == (runs, steps, 1)
    assert tuple(drawn.bindings["m"].shape) == (runs, steps, 1)
    h = drawn.sites["h"].reshape(runs, steps)
    mean, variance = 0.0, 0.0
    for position in range(steps):
        mean = 0.8 * mean + float(x[0, position, 0])
        variance = 0.64 * variance + 0.25
        column = h[:, position]
        assert float(column.mean()) == pytest.approx(
            mean, abs=4 * (variance / runs) ** 0.5
        )
        assert float(column.var()) == pytest.approx(
            variance, abs=4 * variance * (2 / runs) ** 0.5
        )


def test_a_stacked_value_of_the_wrong_extent_is_refused() -> None:
    """A value with fewer occurrences than the fold reaches is refused."""
    program = loads(_FOLD).morphism
    values = {"us": torch.arange(5.0), "w": torch.zeros(1), "shock": torch.zeros(4)}
    with pytest.raises(InvalidHandlerError, match="occurrence 4"):
        program.log_joint(torch.zeros(1, 1), values)


def test_a_scanned_value_with_an_extra_occurrence_is_refused() -> None:
    """Compiled execution and tracing refuse the same over-long trajectory."""
    program = _walk()
    x = torch.zeros(1, 3, 1)
    values = {"h": torch.zeros(1, 4, 1)}
    assert isinstance(prepare_joint(program, x, values), JointPlan)
    assert isinstance(prepare_forward(program, x, values), ForwardPlan)
    with pytest.raises(InvalidHandlerError, match="gives 4 occurrences"):
        program.log_joint(x, values)
    with pytest.raises(InvalidHandlerError, match="gives 4 occurrences"):
        program.rsample(x, observations=values)
    with pytest.raises(InvalidHandlerError, match="gives 4 occurrences"):
        trace(program, x, values)


def test_a_nested_fold_refuses_an_extra_inner_occurrence() -> None:
    """The reference handler checks the inner as well as the outer axis."""
    program = loads(_GRID).morphism
    x = torch.zeros(1, 1)
    values = {"uss": torch.zeros(2, 3), "w": torch.zeros(1), "shock": torch.zeros(2, 4)}
    with pytest.raises(
        InvalidHandlerError, match="gives 4 occurrences along loop level 2"
    ):
        trace(program, x, values)


def test_reference_replay_accepts_legacy_occurrence_labels() -> None:
    """Reference replay accepts explicit keys in nested loop visit order."""
    program = loads(_GRID)
    data = {"uss": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]}
    shocks = [[0.1, 0.4, -0.2], [0.8, 0.3, 0.2]]
    explicit = {
        f"shock@{i}": value
        for i, value in enumerate(value for row in shocks for value in row)
    }
    stacked_run = program.run(
        "grid", data=data, sites={"shock": shocks, "w": 0.4}, seed=0
    )
    explicit_run = program.run("grid", data=data, sites={**explicit, "w": 0.4}, seed=0)
    torch.testing.assert_close(explicit_run.value, stacked_run.value)
    torch.testing.assert_close(explicit_run.log_joint, stacked_run.log_joint)


def test_an_occurrence_label_for_a_compiled_scanned_site_is_refused() -> None:
    """A compiled scanned site is given as one stacked value."""
    program = _walk()
    x = torch.randn(1, 3, 1)
    with pytest.raises(ValueError, match="stacked"):
        program.log_joint(x, {"h": torch.randn(1, 3, 1), "h@0": torch.randn(1, 1)})
