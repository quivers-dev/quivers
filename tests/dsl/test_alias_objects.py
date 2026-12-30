"""An alias in an object position of a program names the type it denotes.

A program's domain, codomain and step indices name objects. A type alias
written there, a parameter family such as ``O.State`` included, names one
object per type it denotes: every occurrence of one type in one program
is one object, two applications at different types give two objects, and
two aliases of one type give one. A marginalized chain's cell typed
``O.State * O.State -> O.State`` thus reads and returns one state object
at each application.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from quivers.cli.check import check_file
from quivers.continuous.programs import MonadicProgram
from quivers.dsl import load, loads
from quivers.dsl.ast_nodes import MarginalizeStep, ProgramDecl
from quivers.dsl.ast_nodes.objects import ObjectExpr, ObjectProduct, TypeName
from quivers.dsl.markov_chains import markov_cell
from quivers.dsl.modules import ModuleError, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.modeling import Model
from quivers.testing.runner import run_module

ORDER = """\
import std.weights as weights

instance score : Score

signature Order
    family State : Type

module Two : Order
    export family State : Type = Real[Fin 2]

module Three : Order
    export family State : Type = Real[Fin 3]

module ArChain(O : Order)
    program cell(entry, previous) : O.State * O.State -> O.State
        let shifted = for i : O.State. select(int(i) == 0, sum(entry * previous), previous[max(int(i) - 1, 0)])
        let spread = for i : O.State, j : O.State. select(int(i) == 0 && int(j) == 0, 1.0, select(i == j, 0.000001, 0.0))
        marginalize state : O.State <- MultivariateNormal(loc=shifted, scale_tril=spread)
            let level = state[0]
            observe residual <- Normal(loc=level, scale=0.0)
        return state
    export cell
    define chain = scan(cell, init=start)
    program law(start : O.State) : O.State -> O.State
        let path <- apply chain [start]
        return start
    export law
"""

APPLIED = ORDER + "\nmodule ArTwo = ArChain(Two)\nmodule ArThree = ArChain(Three)\n"

OPAQUE_RUN = (
    ORDER
    + """
define second() : Real[Fin 2] * LogWeight !{} =
    handle score with weights.weigh in
        ArTwo.law([[0.5, 0.2], [0.5, 0.2]], [0.0, 0.0], [1.0, 0.5])

module ArTwo = ArChain(Two)
"""
)

LAGGED = """\
import std.weights as weights

instance score : Score

signature Order
    family Lag : FinSet

module Two : Order
    export family Lag : Type = Fin 2

module Three : Order
    export family Lag : Type = Fin 3

module ArChain(O : Order)
    export family State : Type = Real[O.Lag]
    program cell(entry, previous) : State * State -> State
        let shifted = for i : O.Lag. select(int(i) == 0, sum(entry * previous), previous[from_int[O.Lag](max(int(i) - 1, 0))])
        let spread = for i : O.Lag, j : O.Lag. select(int(i) == 0 && int(j) == 0, 1.0, select(i == j, 0.000001, 0.0))
        marginalize state : State <- MultivariateNormal(loc=shifted, scale_tril=spread)
            let level = state[from_int[O.Lag](0)]
            observe residual <- Normal(loc=level, scale=0.0)
        return state
    export cell
    define chain = scan(cell, init=start)
    program law(start : Real[O.Lag]) : State -> State
        let path <- apply chain [start]
        return start
    export law

module ArTwo = ArChain(Two)
module ArThree = ArChain(Three)

define weigh_second() : Real[Fin 2] * LogWeight !{} =
    handle score with weights.weigh in
        ArTwo.law([[0.5, 0.2], [0.5, 0.2], [0.5, 0.2], [0.5, 0.2]], [0.0, 0.0], [1.0, 0.5, -0.25, 0.3])

define second() : Real !{} =
    let out <- weigh_second()
    return weight_value(out[1])

define weigh_third() : Real[Fin 3] * LogWeight !{} =
    handle score with weights.weigh in
        ArThree.law([[0.5, 0.2, 0.1], [0.5, 0.2, 0.1], [0.5, 0.2, 0.1], [0.5, 0.2, 0.1]], [0.0, 0.0, 0.0], [1.0, 0.5, -0.25, 0.3])

define third() : Real !{} =
    let out <- weigh_third()
    return weight_value(out[1])
"""

RUN = (
    LAGGED
    + """
test "an autoregressive chain generic over an order module" [numbers=float64] =
    expect second() == SECOND within 1e-9
    expect third() == THIRD within 1e-9
"""
)


def _autoregression(coefficients: tuple[float, ...]) -> float:
    """The log density of the levels under the autoregression itself.

    The levels are observed without noise and the state's other entries
    move with a spread of ``1e-6``, so each level is Normal about the
    combination of the levels before it, with variance ``1`` up to
    ``1e-12``.
    """
    levels = (1.0, 0.5, -0.25, 0.3)
    total = 0.0
    for place, level in enumerate(levels):
        center = sum(
            weight * levels[place - lag - 1]
            for lag, weight in enumerate(coefficients)
            if place - lag - 1 >= 0
        )
        total -= 0.5 * (math.log(2.0 * math.pi) + (level - center) ** 2)
    return total


ALIASES = """\
family Pair : Type = Real[Fin 2]
family Couple : Type = Real[Fin 2]
family Triple : Type = Real[Fin 3]

program same(entry, previous) : Pair * Couple -> Pair
    return previous

program other(entry, previous) : Pair * Triple -> Pair
    return entry
"""


def _program(source: str, name: str) -> ProgramDecl:
    """The run-time program a flat name names."""
    (found,) = [
        statement
        for statement in interpret_source(source).module.statements
        if isinstance(statement, ProgramDecl) and statement.name == name
    ]
    return found


def _named(expr: ObjectExpr) -> str:
    assert isinstance(expr, TypeName)
    return expr.name


def _factors(program: ProgramDecl) -> tuple[str, ...]:
    domain = program.domain
    assert isinstance(domain, ObjectProduct)
    return (*(_named(item) for item in domain.components), _named(program.codomain))


def test_every_occurrence_of_a_parameter_family_is_one_object() -> None:
    cell = _program(APPLIED, "main.ArChain(main.Two)#main.ArTwo:cell")
    assert _factors(cell) == ("main.Two:State",) * 3
    (block,) = [step for step in cell.draws if isinstance(step, MarginalizeStep)]
    assert block.index is not None and _named(block.index) == "main.Two:State"


def test_two_applications_at_different_types_are_two_objects() -> None:
    two = _program(APPLIED, "main.ArChain(main.Two)#main.ArTwo:cell")
    three = _program(APPLIED, "main.ArChain(main.Three)#main.ArThree:cell")
    assert _factors(two) == ("main.Two:State",) * 3
    assert _factors(three) == ("main.Three:State",) * 3


def test_two_aliases_of_one_type_are_one_object() -> None:
    assert _factors(_program(ALIASES, "same")) == ("main:Pair",) * 3
    assert _factors(_program(ALIASES, "other")) == (
        "main:Pair",
        "main:Triple",
        "main:Pair",
    )


@pytest.mark.parametrize(
    "name",
    [
        "main.ArChain(main.Two)#main.ArTwo:cell",
        "main.ArChain(main.Three)#main.ArThree:cell",
    ],
)
def test_the_chain_cell_reads_and_returns_one_state(name: str) -> None:
    cell = markov_cell(_program(APPLIED, name))
    assert (cell.previous, cell.latent) == ("previous", "state")
    assert _named(cell.state_object) == name.split("(")[1].split(")")[0] + ":State"


def _run_source(second: float, third: float) -> str:
    return RUN.replace("SECOND", repr(second)).replace("THIRD", repr(third))


def test_a_chain_generic_over_an_order_module_runs_at_each_order(
    tmp_path: Path,
) -> None:
    second, third = _autoregression((0.5, 0.2)), _autoregression((0.5, 0.2, 0.1))
    assert abs(second - third) > 1e-3
    path = tmp_path / "main.qvr"
    path.write_text(_run_source(second, third), encoding="utf-8")
    load(path, roots=(tmp_path,))
    assert [
        diagnostic
        for diagnostic in check_file(path, roots=(tmp_path,))
        if diagnostic.severity == "error"
    ] == []
    report = run_module(path)
    assert report.error == ""
    assert [result.status for result in report.results] == ["passed"]
    path.write_text(_run_source(third, second), encoding="utf-8")
    assert [result.status for result in run_module(path).results] == ["failed"]


@pytest.mark.parametrize(
    ("order", "coefficients"), [("Two", (0.5, 0.2)), ("Three", (0.5, 0.2, 0.1))]
)
def test_the_compiled_chain_of_an_order_module_is_native(
    order: str, coefficients: tuple[float, ...]
) -> None:
    source = LAGGED[: LAGGED.index("define weigh_second")]
    entries = torch.tensor([coefficients] * 4, dtype=torch.float64)
    observations = {
        "start": torch.zeros(len(coefficients), dtype=torch.float64),
        "residual": torch.tensor([1.0, 0.5, -0.25, 0.3], dtype=torch.float64),
    }
    program = (
        Model(source, entry=f"main.ArChain(main.{order})#main.Ar{order}:law")
        .bind(observations, input=entries[None])
        .program
    )
    assert type(program) is MonadicProgram
    assert float(program.log_joint(entries[None], observations)[0]) == pytest.approx(
        _autoregression(coefficients), abs=1e-9
    )


def test_a_chain_over_an_opaque_state_is_refused_in_the_generic_body() -> None:
    # `family State : Type` admits a type that is not a real vector, so the
    # body cannot range over its coordinates.
    with pytest.raises(QiecDiagnosticError) as caught:
        loads(OPAQUE_RUN)
    assert caught.value.code == "qiec-axis"
    assert (
        "O.State cannot index a tensor axis: its signature does not state that its "
        "values are finitely many"
    ) in caught.value.message


OPAQUE = """\
import std.weights as weights

instance score : Score
object Entry : Real 1
signature Order
    family State : Type
module Chain(O : Order)
    export program cell(entry, previous) : Entry * O.State -> O.State
        marginalize state : O.State <- MultivariateNormal(loc=previous, scale_tril=eye)
            let level = state[0]
            observe residual <- Normal(loc=level, scale=1.0)
        return state
    define chain = scan(cell, init=start)
    export program law(start : O.State) : Entry -> O.State
        let path <- apply chain [start]
        return start
module Two : Order
    export family State : Type = Real[Fin 2]
module C2 = Chain(Two)
"""


def test_a_chain_over_an_opaque_state_is_told_to_declare_its_axis() -> None:
    """A type without declared coordinates has no entry to read; the refusal
    says what the signature has to state, as `LAGGED` does."""
    with pytest.raises(ModuleError) as raised:
        loads(OPAQUE)
    assert raised.value.code == "module-abstraction"
    assert "its axis as `family Axis : FinSet`" in str(raised.value)
    assert "`Real[Axis]`" in str(raised.value)
