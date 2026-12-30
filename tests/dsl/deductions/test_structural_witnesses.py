"""Finite witnesses of deductions taken modulo structural laws.

A certificate records each structural step it takes: the law, its
direction, the substitution of the law's variables and the position the
step rewrites. These tests check that the search finds such a
certificate, that replay accepts it before and after serialization,
and that replay rejects every field changed on its own, as well as a
certificate that takes the step without recording it.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from quivers.dsl import loads
from quivers.qiec import (
    RuntimeConstructor,
    deduction_certificate_value,
    deduction_item,
    run_named,
)
from quivers.qiec.checking import CheckContext, infer_value
from quivers._values import HeldValue as RuntimeValue
from quivers.qiec.evaluator import Evaluator
from quivers.qiec.execution import RuntimeConfiguration, RuntimeSelection
from quivers.qiec.module import QiecModule, declaration_registry, reached_handlers
from quivers.qiec.numbers import host_index
from quivers.qiec.program_runtime import foreign_handler_configuration
from quivers.qiec.serialization import dumps
from quivers.qiec.serialization import loads as load_core
from quivers.qiec.terms import ConstructorValue, Return


def source(theory: str) -> str:
    """A deduction whose ``split`` rule needs ``hyp(b)`` on the left.

    Parameters
    ----------
    theory : str
        ``NL`` or ``NLP``: the theory the view reads, so that the seed's
        ``hyp(b)`` is on the right and only exchange moves it.

    Returns
    -------
    str
        The program.
    """
    return f"""import std.semiring

theory NL
    sorts Structure
    operations
        fork : Structure, Structure -> Structure

theory NLP
    include NL
    equations
        exchange : fork(x, y) = fork(y, x)

deduction signature Base
    atoms plain, fork, hyp, s, pair, done, a, b

view plain_view : {theory} -> Base
    Structure => Item
    fork(x, y) => fork(plain, x, y)

object Domain : FinSet 1

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    extends Base, plain_view
    rule seed : |- s(fork(plain, hyp(a), hyp(b)))
    rule split : s(fork(plain, hyp(b), Y)) |- pair(Y)
    rule finish : pair(hyp(a)) |- done

define query(items : Int, work : Int) : D.WitnessResult !{{}} =
    D.Certificate.search(D.weighted_nil, D.done, items, work, D.SearchOrder.Earliest)

define replay(proof : D.Certificate) : D.WitnessResult !{{}} =
    D.Certificate.check(D.weighted_nil, D.done, proof)
"""


def _load(text: str) -> QiecModule:
    checked = loads(text).qiec
    assert checked is not None
    module = load_core(dumps(checked))
    assert isinstance(module, QiecModule)
    assert module == checked
    return module


@pytest.fixture(scope="module")
def nlp() -> QiecModule:
    return _load(source("NLP"))


@pytest.fixture(scope="module")
def nl() -> QiecModule:
    return _load(source("NL"))


def _run(module: QiecModule, name: str, *args: RuntimeValue) -> RuntimeValue:
    root = next(item for item in module.computations if item.name == name)
    handlers = foreign_handler_configuration(
        module, reached=reached_handlers(module, root.id)
    )
    runtime = RuntimeConfiguration(
        selections=(RuntimeSelection(provider="core", options={"handlers": handlers}),)
    )
    return run_named(module, name, args, runtime=runtime, record_trace=False).value


def _label(module: QiecModule, value: RuntimeValue) -> str:
    assert isinstance(value, RuntimeConstructor)
    return next(
        item.name for item in module.constructors if item.id == value.constructor
    )


def _proof(module: QiecModule) -> RuntimeConstructor:
    found = _run(module, "query", 100, 1000)
    assert _label(module, found) == "D.WitnessResult.Proved"
    assert isinstance(found, RuntimeConstructor)
    (proof,) = found.fields
    assert isinstance(proof, RuntimeConstructor)
    return proof


def _nodes(value: RuntimeValue) -> list[RuntimeConstructor]:
    if not isinstance(value, RuntimeConstructor):
        return []
    found = [value]
    for field in value.fields:
        found.extend(_nodes(field))
    return found


def _replace(
    value: RuntimeValue,
    target: RuntimeConstructor,
    change: Callable[[RuntimeConstructor], RuntimeValue],
) -> RuntimeValue:
    """A copy of ``value`` with the node ``target`` replaced by ``change(target)``.

    Parameters
    ----------
    value : RuntimeValue
        The tree.
    target : RuntimeConstructor
        The node to replace, found by identity.
    change : Callable
        Its replacement.

    Returns
    -------
    RuntimeValue
        The changed tree.
    """
    if value is target:
        return change(target)
    if not isinstance(value, RuntimeConstructor):
        return value
    return value.with_(
        fields=tuple(_replace(field, target, change) for field in value.fields)
    )


def _step(module: QiecModule, proof: RuntimeConstructor) -> RuntimeConstructor:
    (step,) = [
        node
        for node in _nodes(proof)
        if _label(module, node) == "D.StructuralConversion.next"
    ]
    return step


def _verdict(module: QiecModule, proof: RuntimeValue) -> str:
    return _label(module, _run(module, "replay", proof))


def test_the_certificate_records_the_law_direction_substitution_and_position(
    nlp: QiecModule,
) -> None:
    proof = _proof(nlp)
    law, direction, substitution, position, tail = _step(nlp, proof).fields
    assert law == "NLP.exchange"
    assert direction == "backward"
    bound = {
        node.fields[0]: _label(nlp, node.fields[1].fields[0])
        for node in _nodes(substitution)
        if _label(nlp, node) == "D.StructuralSubstitution.next"
        and isinstance(node.fields[1], RuntimeConstructor)
        and isinstance(node.fields[1].fields[0], RuntimeConstructor)
    }
    assert bound == {"X1": "D.b", "Y1": "D.a"}
    indices = [
        host_index(node.fields[0], "a position index")
        for node in _nodes(position)
        if _label(nlp, node) == "D.StructuralPosition.next"
    ]
    assert indices == [0, 0]
    assert _label(nlp, tail) == "D.StructuralConversion.end"
    assert _verdict(nlp, proof) == "D.WitnessResult.Valid"


def test_the_certificate_survives_serialization(nlp: QiecModule) -> None:
    proof = _proof(nlp)
    term = load_core(dumps(deduction_certificate_value(nlp, proof)))
    assert isinstance(term, ConstructorValue)
    registry = declaration_registry(nlp)
    assert infer_value(term, registry, CheckContext()) == proof.result_type
    restored = Evaluator().evaluate(Return(value=term))
    assert isinstance(restored, RuntimeConstructor)
    assert _step(nlp, restored).fields[:2] == ("NLP.exchange", "backward")
    assert _verdict(nlp, restored) == "D.WitnessResult.Valid"


def _swap_entries(module: QiecModule, step: RuntimeConstructor) -> RuntimeValue:
    substitution = step.fields[2]
    assert isinstance(substitution, RuntimeConstructor)
    first, rest = substitution.fields[1], substitution.fields[2]
    assert isinstance(rest, RuntimeConstructor)
    second = rest.fields[1]
    swapped = substitution.with_(
        fields=(
            substitution.fields[0],
            second,
            rest.with_(fields=(rest.fields[0], first, rest.fields[2])),
        )
    )
    return step.with_(fields=(*step.fields[:2], swapped, *step.fields[3:]))


def _deeper(module: QiecModule, step: RuntimeConstructor) -> RuntimeValue:
    position = step.fields[3]
    assert isinstance(position, RuntimeConstructor)
    moved = position.with_(fields=(position.fields[0], position))
    return step.with_(fields=(*step.fields[:3], moved, step.fields[4]))


def _unrecorded(module: QiecModule, step: RuntimeConstructor) -> RuntimeValue:
    return step.fields[4]


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(
            lambda module, step: step.with_(fields=("NLP.associate", *step.fields[1:])),
            id="law",
        ),
        pytest.param(
            lambda module, step: step.with_(
                fields=(step.fields[0], "forward", *step.fields[2:])
            ),
            id="direction",
        ),
        pytest.param(_swap_entries, id="substitution"),
        pytest.param(_deeper, id="position"),
        pytest.param(_unrecorded, id="unrecorded-step"),
    ],
)
def test_replay_rejects_each_changed_field(
    nlp: QiecModule,
    change: Callable[[QiecModule, RuntimeConstructor], RuntimeValue],
) -> None:
    proof = _proof(nlp)
    forged = _replace(proof, _step(nlp, proof), lambda step: change(nlp, step))
    assert forged != proof
    assert _verdict(nlp, forged) == "D.WitnessResult.Invalid_certificate"


def test_without_exchange_the_goal_is_refuted_not_incomplete(
    nl: QiecModule, nlp: QiecModule
) -> None:
    assert _label(nl, _run(nl, "query", 100, 1000)) == "D.WitnessResult.Refuted"
    assert _label(nlp, _run(nlp, "query", 1, 1)) == "D.WitnessResult.Incomplete"
    goal = deduction_item(nl, "D", "done")
    assert _label(nl, goal) == "D.done"


@pytest.fixture(scope="module")
def unsorted() -> QiecModule:
    return _load(
        source("NLP").replace(
            "rule seed : |- s(fork(plain, hyp(a), hyp(b)))",
            "rule seed : |- s(fork(plain, hyp(b), hyp(a)))",
        )
    )


def _conclusion(module: QiecModule, proof: RuntimeConstructor) -> RuntimeConstructor:
    (seed,) = [
        node
        for node in _nodes(proof)
        if _label(module, node) == "D.Certificate.rule.seed"
    ]
    _, normal = seed.fields
    assert isinstance(normal, RuntimeConstructor)
    return normal


def test_a_rule_node_records_the_steps_from_its_conclusion_to_its_item(
    unsorted: QiecModule,
) -> None:
    proof = _proof(unsorted)
    normal = _conclusion(unsorted, proof)
    assert _label(unsorted, normal) == "D.StructuralConversion.next"
    law, _, _, position, tail = normal.fields
    assert law == "NLP.exchange"
    assert _label(unsorted, tail) == "D.StructuralConversion.end"
    assert _verdict(unsorted, proof) == "D.WitnessResult.Valid"
    forged = _replace(proof, normal, lambda step: step.fields[4])
    assert _verdict(unsorted, forged) == "D.WitnessResult.Invalid_certificate"
