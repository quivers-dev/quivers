"""A program's named domain parameters hold their factors on both runtimes.

The reference machine is given each parameter by name; the runtime inference
uses is given one input with the factors side by side. Expected densities are
computed with torch from the model's definition.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from torch.distributions import Normal

from quivers.continuous.programs import MonadicProgram
from quivers.continuous.tensor_backend import TensorBackend
from quivers.effects.checked_program import CheckedProgram
from quivers.effects.forward_plan import forward_runs
from quivers.effects.interpreter import REFERENCE_EVALUATOR, run_repeated
from quivers.inference.trace import Trace, trace
from quivers.modeling import Model
from quivers.qiec.execution import ExecutionFailure
from quivers.qiec.program_runtime import run_program

_HEAD = """\
object Label : FinSet 4
object Pair : FinSet 2
object Line : Real 1
object Plane : Real 2
object Values : Real 1

"""
_D = torch.float64
_MEANS = torch.tensor([0.5, -1.0, 2.0, 0.25], dtype=_D)
_Y = torch.tensor(0.7, dtype=_D)
_TOLERANCE = 1e-12

type _Datum = torch.Tensor | float | int


def _normal(value: torch.Tensor, loc: torch.Tensor | float) -> float:
    location = torch.as_tensor(loc, dtype=_D)
    return Normal(location, 1.0).log_prob(value).sum().item()


def _machine(
    model: Model, data: dict[str, _Datum], sites: dict[str, torch.Tensor]
) -> float:
    run = run_program(
        model.checked_module,
        model.schema.entry.name,
        data=data,
        sites=sites,
        distributions=TensorBackend(),
    )
    return run.log_joint.item()


def _compiled(
    model: Model,
    data: dict[str, _Datum],
    row: torch.Tensor,
    sites: dict[str, torch.Tensor],
) -> float:
    bound = model.bind(data, input=row)
    scored = bound.program.log_joint(bound.input, {**bound.tensor_data(), **sites})
    return scored.sum().item()


LET = """program p(n) : Line -> Line
    let shifted = n + 1.0
    score s = 2.0 * shifted[0]
    return shifted
"""
DRAW = """program p(n) : Line -> Line
    let z <- sample Normal(loc=n, scale=1.0)
    return z
"""
COORDINATES = """program p(n) : Plane -> Values
    score s = n[0] - 3.0 * n[1]
    return s
"""
FINITE = """program p(n) : Label -> Values
    observe y <- Normal(loc=means[n], scale=1.0)
    let r = 0.0
    return r
"""
RETURNED = """program p(n) : Line -> Line
    return n
"""


@pytest.mark.parametrize(
    ("source", "row", "argument", "data", "sites", "expected"),
    [
        pytest.param(LET, [1.5], torch.tensor([1.5], dtype=_D), {}, {}, 5.0, id="let"),
        pytest.param(
            DRAW,
            [1.5],
            torch.tensor([1.5], dtype=_D),
            {},
            {"z": torch.tensor([0.3], dtype=_D)},
            _normal(torch.tensor(0.3, dtype=_D), 1.5),
            id="draw",
        ),
        pytest.param(
            COORDINATES,
            [1.5, 0.25],
            torch.tensor([1.5, 0.25], dtype=_D),
            {},
            {},
            0.75,
            id="coordinates",
        ),
        pytest.param(
            FINITE,
            [2],
            2,
            {"means": _MEANS, "y": _Y},
            {},
            _normal(_Y, 2.0),
            id="finite",
        ),
        pytest.param(
            RETURNED, [1.5], torch.tensor([1.5], dtype=_D), {}, {}, 0.0, id="returned"
        ),
    ],
)
def test_the_only_parameter_is_the_input(
    source: str,
    row: list[float],
    argument: _Datum,
    data: dict[str, _Datum],
    sites: dict[str, torch.Tensor],
    expected: float,
) -> None:
    model = Model(_HEAD + source, entry="p")
    given = torch.tensor([row])
    given = given.to(_D) if given.is_floating_point() else given
    assert _machine(model, {**data, "n": argument}, sites) == pytest.approx(
        expected, abs=_TOLERANCE
    )
    assert _compiled(model, data, given, sites) == pytest.approx(
        expected, abs=_TOLERANCE
    )


def test_the_only_parameter_carries_a_gradient() -> None:
    model = Model(_HEAD + LET, entry="p")
    row = torch.tensor([[1.5]], dtype=_D, requires_grad=True)
    bound = model.bind({}, input=row)
    (gradient,) = torch.autograd.grad(bound.program.log_joint(row, {}).sum(), row)
    assert gradient.tolist() == [[2.0]]


def test_the_returned_parameter_is_the_input() -> None:
    model = Model(_HEAD + RETURNED, entry="p")
    row = torch.tensor([[1.5]], dtype=_D)
    output = model.bind({}, input=row).program.rsample(row)
    assert torch.as_tensor(output).reshape(-1).tolist() == [1.5]


MIXED = """program p(k, u) : Label * Plane -> Line
    score s = 10.0 * u[0] - u[1]
    let z <- sample Normal(loc=means[k], scale=1.0)
    return z
"""
FINITE_FACTORS = """program p(k, j) : Label * Pair -> Values
    let m = means[k]
    observe y <- Normal(loc=m + 10.0 * int(j), scale=1.0)
    let r = 0.0
    return r
"""


@pytest.mark.parametrize("label", [0, 1, 2, 3])
def test_a_finite_factor_beside_a_real_one_indexes(label: int) -> None:
    """The input's one floating dtype does not reach the position."""
    model = Model(_HEAD + MIXED, entry="p")
    z = torch.tensor(0.3, dtype=_D)
    expected = _normal(z, _MEANS[label]) + 1.75
    argument = {"means": _MEANS, "k": label, "u": torch.tensor([0.25, 0.75], dtype=_D)}
    assert _machine(model, argument, {"z": z}) == pytest.approx(
        expected, abs=_TOLERANCE
    )
    row = torch.tensor([[label, 0.25, 0.75]], dtype=_D)
    assert _compiled(model, {"means": _MEANS}, row, {"z": z}) == pytest.approx(
        expected, abs=_TOLERANCE
    )


def test_each_run_reads_its_own_factors() -> None:
    program = (
        Model(_HEAD + MIXED, entry="p")
        .bind({"means": _MEANS}, input=torch.tensor([[2.0, 0.25, 0.75]], dtype=_D))
        .program
    )
    rows = torch.tensor([[2.0, 0.25, 0.75], [1.0, -0.5, 1.0]], dtype=_D)
    z = torch.tensor([[0.3], [0.4]], dtype=_D)
    scored = program.log_joint(rows, {"means": _MEANS, "z": z})
    expected = [_normal(z[0], 2.0) + 1.75, _normal(z[1], -1.0) - 6.0]
    assert scored.tolist() == pytest.approx(expected, abs=_TOLERANCE)


@pytest.mark.parametrize(("label", "second"), [(0, 1), (3, 0), (2, 1)])
def test_two_finite_factors_index(label: int, second: int) -> None:
    model = Model(_HEAD + FINITE_FACTORS, entry="p")
    expected = _normal(_Y, _MEANS[label].item() + 10.0 * second)
    data: dict[str, _Datum] = {"means": _MEANS, "y": _Y}
    assert _machine(model, {**data, "k": label, "j": second}, {}) == pytest.approx(
        expected, abs=_TOLERANCE
    )
    row = torch.tensor([[label, second]])
    assert _compiled(model, data, row, {}) == pytest.approx(expected, abs=_TOLERANCE)


@pytest.mark.parametrize("position", [-1, 4, 1.5])
@pytest.mark.parametrize("source", [FINITE, FINITE_FACTORS, MIXED])
def test_a_position_outside_its_factor_is_refused(source: str, position: float) -> None:
    """Both runtimes refuse it, with one account of the entry."""
    model = Model(_HEAD + source, entry="p")
    name = "n" if source is FINITE else "k"
    data: dict[str, _Datum] = {"means": _MEANS}
    arguments: dict[str, _Datum] = {name: position}
    sites: dict[str, torch.Tensor] = {}
    if source is MIXED:
        arguments["u"] = torch.tensor([0.25, 0.75], dtype=_D)
        sites["z"] = torch.tensor(0.3, dtype=_D)
    else:
        data["y"] = _Y
    if source is FINITE_FACTORS:
        arguments["j"] = 0
    values = {FINITE: [position], FINITE_FACTORS: [position, 0]}.get(
        source, [position, 0.25, 0.75]
    )
    row = torch.tensor([values])
    row = row.to(_D) if source is MIXED or row.is_floating_point() else row
    reason = (
        "1.5 is not an integer"
        if position == 1.5
        else f"{position} is outside Fin 4, whose 4 elements are the positions 0 to 3"
    )
    with pytest.raises(ExecutionFailure) as machine:
        _machine(model, {**data, **arguments}, sites)
    with pytest.raises(ExecutionFailure) as compiled:
        _compiled(model, data, row, sites)
    account = f"does not inhabit Fin[4]: ${name} does not read as Fin 4: {reason}"
    assert machine.value.diagnostic.message == f"argument 0 ({name}) {account}"
    assert (
        compiled.value.diagnostic.message
        == f"parameter {name!r} of program 'p' {account}"
    )
    assert compiled.value.diagnostic.code == machine.value.diagnostic.code
    places = [
        (origin.file, origin.line, origin.column)
        for origin in (
            compiled.value.diagnostic.origin,
            machine.value.diagnostic.origin,
        )
        if origin is not None
    ]
    assert places == [("<source>", 7, 0)] * 2


def _runs(position: float) -> torch.Tensor:
    """Three runs over a product of finite factors, one of them given."""
    return torch.tensor([[2, 0], [0, 1], [position, 0]])


def _fresh(source: str) -> tuple[MonadicProgram, dict[str, torch.Tensor]]:
    """A bound program over a product of finite factors, and its data."""
    model = Model(_HEAD + source, entry="p")
    data = {"means": _MEANS, "y": _Y}
    return model.bind(data, input=torch.tensor([[2, 0]])).program, data


# The recursive call makes the program run as its checked computation.
CHECKED = """define shift(x : Real) : Real !{} =
    if x <= 0.0 then
        return 0.0
    else
        let rest <- shift(x - 1.0)
        return x + rest

program p(k, j) : Label * Pair -> Values
    let s <- shift(2.0)
    let m = means[k]
    observe y <- Normal(loc=m + s * int(j), scale=1.0)
    let r = 0.0
    return r
"""

type _Route = Callable[
    [MonadicProgram, torch.Tensor, dict[str, torch.Tensor]], torch.Tensor | Trace
]
_ROUTES: dict[str, _Route] = {
    "log_joint": lambda program, x, data: program.log_joint(x, data),
    "rsample": lambda program, x, data: torch.as_tensor(
        program.rsample(x, observations=data)
    ),
    "samples": lambda program, x, data: torch.as_tensor(
        program.rsample(x, torch.Size([2]), observations=data)
    ),
    "trace": lambda program, x, data: trace(program, x, data),
    "machine joint": lambda program, x, data: REFERENCE_EVALUATOR.log_joint(
        program, x, data
    ),
    "machine sample": lambda program, x, data: torch.as_tensor(
        REFERENCE_EVALUATOR.sample_program(program, x, torch.Size(), data)
    ),
    "repeats": lambda program, x, data: torch.as_tensor(
        run_repeated(program, x, 2, data)
    ),
}


@pytest.mark.parametrize("calls", [0, 3])
@pytest.mark.parametrize("position", [-1, 4, 1.5])
@pytest.mark.parametrize("route", sorted(_ROUTES))
@pytest.mark.parametrize("source", [FINITE_FACTORS, CHECKED])
def test_a_refusal_among_several_runs_names_the_run(
    source: str, route: str, position: float, calls: int
) -> None:
    """Also once calls of the same layout have recorded a graph."""
    program, data = _fresh(source)
    assert isinstance(program, CheckedProgram) == (source is CHECKED)
    call = _ROUTES[route]
    good, bad = _runs(1).to(_runs(position).dtype), _runs(position)
    for _ in range(calls):
        call(program, good, data)
    reason = "is not an integer" if position == 1.5 else "is outside Fin 4"
    with pytest.raises(ExecutionFailure) as refusal:
        call(program, bad, data)
    assert (
        f"parameter 'k' of program 'p' does not inhabit Fin[4]: $k does not read "
        f"as Fin 4: {position}, the input of run 2, {reason}"
    ) in refusal.value.diagnostic.message


def test_simulated_runs_name_the_run_too() -> None:
    program, data = _fresh(FINITE_FACTORS)
    for _ in range(3):
        assert not isinstance(forward_runs(program, _runs(1), data, 2), str)
    with pytest.raises(ExecutionFailure, match="4, the input of run 2, is outside"):
        forward_runs(program, _runs(4), data, 2)


@pytest.mark.parametrize("position", [-1, 4])
def test_one_runs_recorded_score_refuses_too(position: int) -> None:
    program, data = _fresh(FINITE_FACTORS)
    for _ in range(3):
        program.log_joint(torch.tensor([[2, 0]]), data)
    with pytest.raises(ExecutionFailure, match=f"Fin 4: {position} is outside Fin 4"):
        program.log_joint(torch.tensor([[position, 0]]), data)
