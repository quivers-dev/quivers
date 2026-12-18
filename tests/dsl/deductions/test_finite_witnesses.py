"""Checked proof discovery and replay for finite Boolean deductions."""

from collections.abc import Iterator

import pytest

from quivers.dsl import QiecDiagnosticError, loads
from quivers.qiec import (
    RuntimeConstructor,
    deduction_certificate_value,
    deduction_item,
    run_named,
)
from quivers.qiec.checking import CheckContext, KernelError, infer_value
from quivers.qiec.evaluator import Evaluator
from quivers.qiec.execution import (
    ExecutionFailure,
    RuntimeConfiguration,
    RuntimeSelection,
)
from quivers.qiec.module import (
    QiecModule,
    declaration_registry,
    reached_handlers,
    validate_module,
)
from quivers.qiec.numbers import host_index
from quivers.qiec.program_runtime import foreign_handler_configuration
from quivers.qiec.serialization import dumps
from quivers.qiec.serialization import loads as load_core
from quivers.qiec.terms import ConstructorValue, Return
from quivers.qiec.foreign import DeductionWitness
from quivers.transpile.qiec_ir import (
    outcome_capability_diagnostics,
    outcome_target_scope,
)


SOURCE = """import std.semiring

object Token : FinSet 4

deduction D[W = std.semiring.Boolean] : Token -> Token [start=done]
    atoms need, ready, done, dormant, dead, a, b
    rule seed : |- need(a)
    rule prepare : need(X) |- ready(X)
    rule finish : need(X), ready(X) |- done(X)
    rule loop : done(X) |- need(X)
    rule sleep : dormant(X) |- dead(X)
    rule wait : dead(X) |- dormant(X)

define query(item : D.Item, items : Int, work : Int) : D.WitnessResult !{} =
    D.witness(D.weighted_nil, item, items, work)

define evidence() : D.Certificate !{} =
    let seed = D.certificate_rule_seed(D.need(D.a))
    let prep = D.certificate_rule_prepare(D.ready(D.a), D.a, seed)
    let first = D.certificate_rule_finish(D.done(D.a), D.a, seed, prep)
    let around = D.certificate_rule_loop(D.need(D.a), D.a, first)
    return D.certificate_rule_finish(D.done(D.a), D.a, around, prep)

define forged() : D.WitnessResult !{} =
    let seed = D.certificate_rule_seed(D.need(D.a))
    let fake = D.certificate_fact(D.need(D.a), 5)
    let prep = D.certificate_rule_prepare(D.ready(D.a), D.a, fake)
    let goal = D.done(D.a)
    let proof = D.certificate_rule_finish(goal, D.a, seed, prep)
    D.check_certificate(D.weighted_nil, goal, proof)

define replay(item : D.Item, proof : D.Certificate) : D.WitnessResult !{} =
    D.check_certificate(D.weighted_nil, item, proof)

define step(item : D.Item, name : String, premises : D.Item[Fin 2]) : D.WitnessResult !{} =
    D.check_step(item, name, premises)

define fact_proof() : D.WitnessResult !{} =
    let with_true = D.weighted_cons(D.need(D.b), true, D.weighted_nil)
    let facts = D.weighted_cons(D.need(D.b), false, with_true)
    D.witness(facts, D.done(D.b), 1000, 1000)

define facts_replay(index : Int) : D.WitnessResult !{} =
    let with_true = D.weighted_cons(D.need(D.b), true, D.weighted_nil)
    let facts = D.weighted_cons(D.need(D.b), false, with_true)
    let proof = D.certificate_fact(D.need(D.b), index)
    D.check_certificate(facts, D.need(D.b), proof)

define distinct_children(proof : D.Certificate) : Bool !{} =
    case proof
        D.certificate_rule_finish(_, _, left, right) =>
            case (left, right)
                (D.certificate_rule_seed(_), D.certificate_rule_prepare(_, _, _)) =>
                    return true
                _ =>
                    return false
        _ =>
            return false
"""

LEXICAL = """import std.semiring

object Token : FinSet 4

deduction D[W = std.semiring.Boolean] : Token -> Token [start=answer, depth=3]
    atoms span, leaf, state, answer, nil
    constructor hold : Int * Int * Item -> Item
    rule push : span(I,J,leaf) |- state(hold(I,J,nil))
    rule grow : state(hold(I,J,X)), span(J,K,leaf) |- state(hold(J,K,hold(I,J,X)))
    rule finish : state(X) |- answer(X) #[guard=two]
    lexicon
        "x" : leaf = leaf
        "x" : leaf = leaf

define two(x : D.Item) : Bool !{} =
    case x motive => Bool
        D.hold(i, j, stored) =>
            return i == 1 && j == 2
        _ =>
            return false

define lexical(tokens : String[Fin 2], goal : D.Item) : D.WitnessResult !{} =
    D.witness(tokens, D.weighted_nil, goal, 1000, 1000)

define chart(tokens : String[Fin 2]) : D.WeightedItems !{} =
    D.goals(tokens, D.weighted_nil)

define proof(entry : Int, position : Int) : D.Certificate !{} =
    return D.certificate_lexical(D.span(0, 1, D.leaf), position, entry)

define replay(tokens : String[Fin 2], goal : D.Item, proof : D.Certificate) : D.WitnessResult !{} =
    D.check_certificate(tokens, D.weighted_nil, goal, proof)

define step(goal : D.Item, premise : D.Item) : D.WitnessResult !{} =
    D.check_step(goal, "finish", [premise])

define silent() : D.WitnessResult !{} =
    let input = D.span(0, 0, D.leaf)
    let facts = D.weighted_cons(input, true, D.weighted_nil)
    let goal = D.state(D.hold(0, 0, D.nil))
    let found <- D.witness[0]([], facts, goal, 100, 100)
    case found
        D.Proved(proof) =>
            let checked <- D.check_certificate[0]([], facts, goal, proof)
            case checked
                D.Valid =>
                    return found
                _ =>
                    return checked
        _ =>
            return found

define authored(tokens : String[Fin 2], term : D.Item) : D.WitnessResult !{} =
    let premise = D.state(term)
    let facts = D.weighted_cons(premise, true, D.weighted_nil)
    let child = D.certificate_fact(premise, 0)
    let goal = D.answer(term)
    let proof = D.certificate_rule_finish(goal, term, child)
    D.check_certificate(tokens, facts, goal, proof)
"""


def _load(source: str) -> QiecModule:
    checked = loads(source).qiec
    assert checked is not None
    module = load_core(dumps(checked))
    assert isinstance(module, QiecModule)
    assert module == checked
    return module


@pytest.fixture(scope="module")
def core() -> QiecModule:
    return _load(SOURCE)


@pytest.fixture(scope="module")
def lexical() -> QiecModule:
    return _load(LEXICAL)


def _run(
    module: QiecModule, name: str, *args: object, fuel: int | None = None
) -> object:
    root = next(item for item in module.computations if item.name == name)
    handlers = foreign_handler_configuration(
        module, reached=reached_handlers(module, root.id)
    )
    runtime = RuntimeConfiguration(
        selections=(RuntimeSelection(provider="core", options={"handlers": handlers}),)
    )
    return run_named(
        module, name, args, runtime=runtime, fuel=fuel, record_trace=False
    ).value


def _label(module: QiecModule, value: object) -> str:
    assert isinstance(value, RuntimeConstructor)
    return next(
        item.name for item in module.constructors if item.id == value.constructor
    )


def _children(value: RuntimeConstructor) -> Iterator[RuntimeConstructor]:
    yield value
    for field in value.fields:
        if isinstance(field, RuntimeConstructor):
            yield from _children(field)


def _item(module: QiecModule, symbol: str, *args: object) -> RuntimeConstructor:
    return deduction_item(module, "D", symbol, *args)


def test_productive_and_unseeded_cycles(core):
    a = _item(core, "a")
    result = _run(core, "query", _item(core, "done", a), 100, 100)
    assert _label(core, result) == "D.Proved"
    assert isinstance(result, RuntimeConstructor)
    (certificate,) = result.fields
    assert isinstance(certificate, RuntimeConstructor)
    assert _label(core, certificate) == "D.certificate_rule_finish"
    assert all(
        _label(core, node) != "D.certificate_rule_loop"
        for node in _children(certificate)
    )
    assert bool(_run(core, "distinct_children", certificate))
    result = _run(core, "query", _item(core, "dead", a), 100, 100)
    assert _label(core, result) == "D.Refuted"


def test_incomplete_versus_absence_and_host_fuel(core):
    goal = _item(core, "done", _item(core, "a"))
    for items, work, reason in ((1, 100, "item limit"), (100, 1, "work limit")):
        result = _run(core, "query", goal, items, work)
        assert _label(core, result) == "D.Incomplete"
        assert isinstance(result, RuntimeConstructor) and result.fields == (reason,)
    assert _label(core, _run(core, "query", goal, -1, 100)) == "D.Invalid_query"
    with pytest.raises(ExecutionFailure, match="within .* steps"):
        _run(core, "query", goal, 100, 100, fuel=1)


def test_fact_leaf_identity_and_false_inputs(core):
    result = _run(core, "fact_proof")
    assert _label(core, result) == "D.Proved"
    assert isinstance(result, RuntimeConstructor)
    (certificate,) = result.fields
    assert isinstance(certificate, RuntimeConstructor)
    leaves = [
        node
        for node in _children(certificate)
        if _label(core, node) == "D.certificate_fact"
    ]
    assert len(leaves) == 2
    assert leaves[0] is leaves[1]
    assert host_index(leaves[0].fields[1], "occurrence") == 1
    assert _label(core, _run(core, "facts_replay", 1)) == "D.Valid"
    assert _label(core, _run(core, "facts_replay", 0)) == "D.Invalid_certificate"


def test_nonpreferred_proof_and_checked_certificate_value_round_trip(core, lexical):
    a, b = _item(core, "a"), _item(core, "b")
    goal = _item(core, "done", a)
    evidence = _run(core, "evidence")
    assert isinstance(evidence, RuntimeConstructor)
    registry = declaration_registry(core)
    term = load_core(dumps(deduction_certificate_value(core, evidence)))
    assert isinstance(term, ConstructorValue)
    assert infer_value(term, registry, CheckContext()) == evidence.result_type
    restored = Evaluator().evaluate(Return(value=term))
    assert _label(core, _run(core, "replay", goal, restored)) == "D.Valid"
    assert (
        _label(core, _run(core, "replay", _item(core, "done", b), restored))
        == "D.Invalid_certificate"
    )
    with pytest.raises(KernelError):
        infer_value(term, declaration_registry(lexical), CheckContext())


def test_wire_recheck_rejects_a_changed_nominal_item_bridge(core):
    handlers = []
    for handler in core.handlers:
        adapter = handler.foreign
        if isinstance(adapter, DeductionWitness) and adapter.mode == "witness":
            handler = handler.with_(
                foreign=adapter.with_(item_constructors=adapter.item_constructors[:-1])
            )
        handlers.append(handler)
    changed = load_core(dumps(core.with_(handlers=tuple(handlers))))
    assert isinstance(changed, QiecModule)
    with pytest.raises(KernelError, match="invalid finite witness item family"):
        validate_module(changed)


def test_order_shared_substitution_and_stale_certificate(core):
    a, b = _item(core, "a"), _item(core, "b")
    goal = _item(core, "done", a)
    need = _item(core, "need", a)
    ready = _item(core, "ready", a)
    assert _label(core, _run(core, "step", goal, "finish", (need, ready))) == "D.Valid"
    for rule, premises in (
        ("finish", (ready, need)),
        ("finish", (need, _item(core, "ready", b))),
        ("seed", (need, ready)),
        ("outside", (need, ready)),
    ):
        assert (
            _label(core, _run(core, "step", goal, rule, premises))
            == "D.Invalid_certificate"
        )
    newer = _load(SOURCE.replace("rule seed : |- need(a)", "rule seed : |- need(b)"))
    evidence = _run(core, "evidence")
    new_goal = _item(newer, "done", _item(newer, "a"))
    assert (
        _label(newer, _run(newer, "replay", new_goal, evidence))
        == "D.Invalid_certificate"
    )


def test_failure_path_names_the_nested_unlicensed_occurrence(core):
    result = _run(core, "forged")
    assert _label(core, result) == "D.Invalid_certificate"
    assert isinstance(result, RuntimeConstructor)
    first, reason = result.fields
    assert reason == "missing, false, or different fact occurrence"
    assert (
        isinstance(first, RuntimeConstructor) and _label(core, first) == "D.path_child"
    )
    index, second = first.fields
    assert host_index(index, "first path component") == 1
    assert (
        isinstance(second, RuntimeConstructor)
        and _label(core, second) == "D.path_child"
    )
    index, root = second.fields
    assert host_index(index, "second path component") == 0
    assert _label(core, root) == "D.path_root"


def test_lexical_duplicate_entries_and_token_positions(lexical):
    tokens = ("x", "x")
    span = _item(lexical, "span", 0, 1, _item(lexical, "leaf"))
    found = _run(lexical, "lexical", tokens, span)
    assert _label(lexical, found) == "D.Proved"
    assert isinstance(found, RuntimeConstructor)
    (leaf,) = found.fields
    assert isinstance(leaf, RuntimeConstructor)
    assert tuple(
        host_index(field, "lexical occurrence") for field in leaf.fields[1:]
    ) == (0, 0)
    for entry, position in ((0, 0), (1, 0), (2, 0), (0, 1)):
        offered = _run(lexical, "proof", entry, position)
        checked = _run(lexical, "replay", tokens, span, offered)
        assert _label(lexical, checked) == (
            "D.Valid" if entry < 2 and position == 0 else "D.Invalid_certificate"
        )
    checked = _run(lexical, "replay", ("other", "x"), span, leaf)
    assert _label(lexical, checked) == "D.Invalid_certificate"


def test_zero_width_runtime_fact_on_empty_sentence(lexical):
    found = _run(lexical, "silent")
    assert _label(lexical, found) == "D.Proved"
    assert isinstance(found, RuntimeConstructor)
    (certificate,) = found.fields
    assert isinstance(certificate, RuntimeConstructor)
    assert _label(lexical, certificate) == "D.certificate_rule_push"
    leaf = certificate.fields[-1]
    assert (
        isinstance(leaf, RuntimeConstructor)
        and _label(lexical, leaf) == "D.certificate_fact"
    )
    assert host_index(leaf.fields[1], "fact occurrence") == 0


def test_guard_and_nested_coordinates(lexical):
    nil = _item(lexical, "nil")
    hold = _item(lexical, "hold", 1, 2, _item(lexical, "hold", 0, 1, nil))
    answer = _item(lexical, "answer", hold)
    result = _run(lexical, "lexical", ("x", "x"), answer)
    assert _label(lexical, result) == "D.Proved"
    assert isinstance(result, RuntimeConstructor)
    (certificate,) = result.fields
    assert (
        _label(lexical, _run(lexical, "replay", ("x", "x"), answer, certificate))
        == "D.Valid"
    )
    invalid = _item(lexical, "hold", 1, 3, _item(lexical, "hold", 0, 0, nil))
    assert (
        _label(
            lexical,
            _run(
                lexical,
                "step",
                _item(lexical, "answer", invalid),
                _item(lexical, "state", invalid),
            ),
        )
        == "D.Invalid_certificate"
    )
    wrong_guard = _run(lexical, "authored", ("x", "x"), invalid)
    assert _label(lexical, wrong_guard) == "D.Invalid_certificate"
    assert isinstance(wrong_guard, RuntimeConstructor)
    path, reason = wrong_guard.fields
    assert _label(lexical, path) == "D.path_root"
    assert isinstance(reason, str) and "fails its guard" in reason
    negative = _item(lexical, "span", -1, 0, _item(lexical, "leaf"))
    assert (
        _label(lexical, _run(lexical, "lexical", ("x", "x"), negative))
        == "D.Invalid_query"
    )
    rows = _run(lexical, "chart", ("x", "x"))
    assert isinstance(rows, RuntimeConstructor) and answer in _children(rows)
    bounded = _load(LEXICAL.replace("depth=3", "depth=2"))
    rows = _run(bounded, "chart", ("x", "x"))
    assert isinstance(rows, RuntimeConstructor) and answer not in _children(rows)

    assert (
        _label(bounded, _run(bounded, "lexical", ("x", "x"), answer)) == "D.Incomplete"
    )
    assert (
        _label(bounded, _run(bounded, "replay", ("x", "x"), answer, certificate))
        == "D.Valid"
    )


def test_target_scope_removes_unused_witnesses_and_reports_reached_queries(core):
    diagnostics = outcome_capability_diagnostics(core, "pyro")
    assert any("finite deduction certificates" in item.detail for item in diagnostics)

    unused = _load(SOURCE.split("\ndefine query", 1)[0])
    assert any(
        isinstance(handler.foreign, DeductionWitness) for handler in unused.handlers
    )
    staged = outcome_target_scope(unused)
    assert not any(
        isinstance(handler.foreign, DeductionWitness) for handler in staged.handlers
    )
    assert not outcome_capability_diagnostics(staged, "pyro")


@pytest.mark.parametrize(
    "addition",
    (
        "    atoms Proved\n",
        (
            "    atoms span\n"
            "    rule span_link : span(0,1,a) |- span(0,1,a)\n"
            "    rule shape : X |- X\n"
            "    rule shape__span : need(X) |- need(X)\n"
        ),
    ),
)
def test_generated_witness_names_do_not_displace_existing_deduction_names(addition):
    source = SOURCE.split("\ndefine query", 1)[0].rstrip() + "\n" + addition
    source += "\ndefine legacy() : D.Item !{} =\n    return D.a\n"
    module = _load(source)
    assert _label(module, _run(module, "legacy")) == "D.a"
    assert not any(
        isinstance(handler.foreign, DeductionWitness) for handler in module.handlers
    )


def test_weighted_deduction_cannot_use_boolean_certificate_surface():
    source = SOURCE.split("\ndefine query", 1)[0].replace(
        "semiring.Boolean", "semiring.Counting"
    )
    with pytest.raises(QiecDiagnosticError, match="WitnessResult"):
        loads(
            source
            + "\ndefine unavailable() : D.WitnessResult !{} =\n    return D.Refuted\n"
        )
