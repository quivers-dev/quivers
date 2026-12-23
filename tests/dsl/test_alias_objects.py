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

from pathlib import Path

import pytest

from quivers.cli.check import check_file
from quivers.dsl import load, loads
from quivers.dsl.ast_nodes import MarginalizeStep, ProgramDecl
from quivers.dsl.ast_nodes.objects import ObjectExpr, ObjectProduct, TypeName
from quivers.dsl.markov_chains import markov_cell
from quivers.dsl.modules import interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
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

RUN = (
    ORDER.replace(
        "module Three : Order\n    export family State : Type = Real[Fin 3]\n\n", ""
    )
    + """\
    export define run[n : Nat](entries : Real[Fin n, Fin 2], residual : Real[Fin n]) : O.State * LogWeight !{} =
        handle score with weights.weigh in
            law(entries, [0.0, 0.0], residual)

module ArTwo = ArChain(Two)

define gap() : Real !{} =
    let entries = [[0.5, 0.2], [0.5, 0.2], [0.5, 0.2]]
    let residual = [1.0, 0.5, -0.25]
    let out <- ArTwo.run[3](entries, residual)
    return weight_value(out[1])

test "an autoregressive chain generic over an order module" [numbers=float64] =
    expect gap() == 0.0 within 1e-4
"""
)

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


GAP_CODE = "qiec-program-gap"
GAP = "scan:marginal:affine:main.ArChain:cell; Gaussian messages need the location"


def test_the_chain_reaches_the_gaussian_transition_on_every_entry_point(
    tmp_path: Path,
) -> None:
    # The cell's state objects agree; what stops the chain is the Gaussian
    # reading of a transition that shifts the previous state by an index.
    with pytest.raises(QiecDiagnosticError) as caught:
        loads(RUN)
    assert caught.value.code == GAP_CODE
    assert caught.value.message.startswith(GAP)
    path = tmp_path / "main.qvr"
    path.write_text(RUN, encoding="utf-8")
    with pytest.raises(QiecDiagnosticError) as loaded:
        load(path, roots=(tmp_path,))
    assert loaded.value.code == GAP_CODE
    assert loaded.value.message.startswith(GAP)
    diagnostics = [
        diagnostic
        for diagnostic in check_file(path, roots=(tmp_path,))
        if diagnostic.severity == "error"
    ]
    assert [diagnostic.code for diagnostic in diagnostics] == [GAP_CODE]
    assert GAP in diagnostics[0].message
    report = run_module(path, None, roots=(tmp_path,))
    assert f"[{GAP_CODE}] {GAP}" in report.error
