"""Structural laws a deduction signature takes through a view.

A view named on a signature's ``extends`` line is one of the signature's
parts: every deduction including the signature is taken modulo the view's
laws. These tests check that such a deduction composes to the same rules
and laws as one naming the view itself, and finds and replays the same
certificate after serialization; that a law reached along several paths
is taken once; that a bound naming the signature admits only deductions
carrying its laws, refusing another with the laws it lacks; that generic
code over the bound searches modulo them; and that a signature naming a
view whose codomain it does not extend is refused where it names it.
"""

from __future__ import annotations

import pytest

from quivers.dsl import loads, parse
from quivers.dsl.ast_nodes import DeductionDecl
from quivers.dsl.deduction_composition import CompositionError, compose_deductions
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, ModuleError, interpret_source
from quivers.qiec import RuntimeConstructor, run_named
from quivers.qiec.execution import RuntimeConfiguration, RuntimeSelection
from quivers.qiec.module import QiecModule, reached_handlers
from quivers.qiec.program_runtime import foreign_handler_configuration
from quivers.qiec.serialization import dumps
from quivers.qiec.serialization import loads as load_core
from quivers.testing.runner import check_module
from tests._qvr_outcomes import qvr_outcomes

PARTS = """import std.semiring

object Domain : FinSet 1

theory Pairs
    sorts Structure
    operations
        fork : Structure, Structure -> Structure
    equations
        exchange : fork(x, y) = fork(y, x)

deduction signature S
    atoms a, b, s, done
    constructor fork : Item, Item -> Item
    rule seed : |- s(fork(a, b))
    rule finish : s(fork(b, a)) |- done

view swapped : Pairs -> S
    Structure => Item
    fork(x, y) => fork(x, y)

deduction signature Swapped
    extends S, swapped
"""

QUERIES = """
define query() : D.WitnessResult !{} =
    D.Certificate.search(D.weighted_nil, D.done, 100, 1000, D.SearchOrder.Earliest)

define replay(proof : D.Certificate) : D.WitnessResult !{} =
    D.Certificate.check(D.weighted_nil, D.done, proof)
"""


def deduction(extends: str) -> str:
    """The parts and one deduction ``D`` with the given ``extends`` line."""
    return (
        PARTS
        + f"""
deduction D[W = std.semiring.Boolean] : Domain -> Domain
    extends {extends}
"""
        + QUERIES
    )


def composed(text: str) -> DeductionDecl:
    (found,) = [
        statement
        for statement in compose_deductions(parse(text)).statements
        if isinstance(statement, DeductionDecl)
    ]
    return found


def _outcomes(text: str) -> dict[str, str]:
    """Each test's outcome in a source, by title."""
    flat = interpret_source(text, loader=MappingLoader({}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    return qvr_outcomes(checked, expansion.module.tests)


def _module(text: str) -> QiecModule:
    checked = loads(text).qiec
    assert checked is not None
    module = load_core(dumps(checked))
    assert isinstance(module, QiecModule)
    assert module == checked
    return module


def _run(
    module: QiecModule, name: str, *args: RuntimeConstructor
) -> RuntimeConstructor:
    root = next(item for item in module.computations if item.name == name)
    handlers = foreign_handler_configuration(
        module, reached=reached_handlers(module, root.id)
    )
    runtime = RuntimeConfiguration(
        selections=(RuntimeSelection(provider="core", options={"handlers": handlers}),)
    )
    value = run_named(module, name, args, runtime=runtime, record_trace=False).value
    assert isinstance(value, RuntimeConstructor)
    return value


def _label(module: QiecModule, value: RuntimeConstructor) -> str:
    return next(
        item.name for item in module.constructors if item.id == value.constructor
    )


def test_a_signature_carries_its_view_s_laws_into_its_extenders() -> None:
    through = composed(deduction("Swapped"))
    named = composed(deduction("S, swapped"))
    assert [law.name for item in through.structure for law in item.laws] == [
        "Pairs.exchange"
    ]
    assert through.structure == named.structure
    assert through.rules == named.rules


def test_the_signature_s_laws_give_the_same_certificate_after_serialization() -> None:
    proofs = []
    for extends in ("Swapped", "S, swapped"):
        module = _module(deduction(extends))
        found = _run(module, "query")
        assert _label(module, found) == "D.WitnessResult.Proved"
        (proof,) = found.fields
        assert isinstance(proof, RuntimeConstructor)
        assert _label(module, _run(module, "replay", proof)) == "D.WitnessResult.Valid"
        proofs.append(proof)
    assert proofs[0] == proofs[1]


def test_without_the_signature_s_laws_the_goal_is_refuted() -> None:
    module = _module(deduction("S"))
    assert _label(module, _run(module, "query")) == "D.WitnessResult.Refuted"


@pytest.mark.parametrize(
    "extends",
    ["Swapped, swapped", "Swapped, Again", "Again, Swapped"],
    ids=["named-again", "two-paths", "two-paths-reversed"],
)
def test_a_law_reached_along_several_paths_is_taken_once(extends: str) -> None:
    text = deduction(extends).replace(
        "\ndeduction D[",
        "\ndeduction signature Again\n    extends Swapped\n\ndeduction D[",
    )
    assert [law.name for item in composed(text).structure for law in item.laws] == [
        "Pairs.exchange"
    ]


def test_a_signature_naming_a_view_it_does_not_extend_is_refused_there() -> None:
    text = PARTS.replace("    extends S, swapped", "    extends swapped")
    with pytest.raises(CompositionError) as caught:
        compose_deductions(parse(text))
    assert str(caught.value) == (
        "deduction signature Swapped: `extends swapped` takes laws on the items "
        "of 'S', which it does not extend; add `extends S`"
    )
    assert (caught.value.line, caught.value.col) == (23, 12)


BOUND = (
    PARTS
    + """
deduction Lawful[W = std.semiring.Boolean] : Domain -> Domain
    extends Swapped

deduction Plain[W = std.semiring.Boolean] : Domain -> Domain
    extends S

define proves(module K : Deduction[W = std.semiring.Boolean] extends Swapped) : Bool !{} =
    let r <- K.Certificate.search(K.weighted_nil, K.done, 10, 100, K.SearchOrder.Earliest)
    case r
        K.WitnessResult.Proved(p) =>
            return true
        _ =>
            return false

test "generic code over the bound searches modulo its laws" =
    expect proves(Lawful)
"""
)


def test_generic_code_over_the_bound_searches_modulo_its_laws() -> None:
    assert _outcomes(BOUND) == {
        "generic code over the bound searches modulo its laws": "passed"
    }


def test_the_bound_refuses_a_deduction_without_its_laws_naming_them() -> None:
    with pytest.raises(ModuleError) as caught:
        _outcomes(BOUND.replace("expect proves(Lawful)", "expect proves(Plain)"))
    assert (
        "deduction Plain does not extend deduction signature Swapped, and is not "
        "taken modulo the structural laws exchange of view swapped that deductions "
        "extending Swapped carry"
    ) in str(caught.value)
