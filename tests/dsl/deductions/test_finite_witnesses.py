"""Checked proof discovery and replay for finite Boolean deductions."""

from collections.abc import Iterator

import pytest

from quivers.dsl import QiecDiagnosticError, deduction_elaboration, loads
from quivers.qiec import (
    RuntimeConstructor,
    deduction_certificate_value,
    deduction_item,
    run_named,
)
from quivers.qiec._deduction_witness import witness_refusal
from quivers.qiec.checking import CheckContext, KernelError, infer_value
from quivers.qiec.discharge import discharge_module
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
from quivers.qiec.kinds import NAT, IndexBinder
from quivers.qiec.numbers import host_index
from quivers.qiec.rules import RuleError, RulePresentation
from quivers.qiec.program_runtime import foreign_handler_configuration
from quivers.qiec.serialization import dumps, fingerprint
from quivers.qiec.serialization import loads as load_core
from quivers.qiec.terms import ConstructorValue, Return
from quivers.qiec.foreign import DeductionChart, DeductionWitness
from quivers.transpile import UnsupportedConstruct
from quivers.transpile.qiec_ir import (
    host_runtime_capability_diagnostics,
    outcome_capability_diagnostics,
    outcome_target_scope,
    project_for_target,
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
    D.Certificate.search(D.weighted_nil, item, items, work, D.SearchOrder.Earliest)

define evidence() : D.Certificate !{} =
    let seed = D.Certificate.rule.seed(D.need(D.a))
    let prep = D.Certificate.rule.prepare(D.ready(D.a), D.a, seed)
    let first = D.Certificate.rule.finish(D.done(D.a), D.a, seed, prep)
    let around = D.Certificate.rule.loop(D.need(D.a), D.a, first)
    return D.Certificate.rule.finish(D.done(D.a), D.a, around, prep)

define forged() : D.WitnessResult !{} =
    let seed = D.Certificate.rule.seed(D.need(D.a))
    let fake = D.Certificate.fact(D.need(D.a), 5)
    let prep = D.Certificate.rule.prepare(D.ready(D.a), D.a, fake)
    let goal = D.done(D.a)
    let proof = D.Certificate.rule.finish(goal, D.a, seed, prep)
    D.Certificate.check(D.weighted_nil, goal, proof)

define replay(item : D.Item, proof : D.Certificate) : D.WitnessResult !{} =
    D.Certificate.check(D.weighted_nil, item, proof)

define step(item : D.Item, name : String, premises : D.Item[Fin 2]) : D.WitnessResult !{} =
    D.Certificate.check_step(item, name, premises)

define fact_proof() : D.WitnessResult !{} =
    let with_true = D.weighted_cons(D.need(D.b), true, D.weighted_nil)
    let facts = D.weighted_cons(D.need(D.b), false, with_true)
    D.Certificate.search(facts, D.done(D.b), 1000, 1000, D.SearchOrder.Earliest)

define facts_replay(index : Int) : D.WitnessResult !{} =
    let with_true = D.weighted_cons(D.need(D.b), true, D.weighted_nil)
    let facts = D.weighted_cons(D.need(D.b), false, with_true)
    let proof = D.Certificate.fact(D.need(D.b), index)
    D.Certificate.check(facts, D.need(D.b), proof)

define distinct_children(proof : D.Certificate) : Bool !{} =
    case proof
        D.Certificate.rule.finish(_, _, left, right) =>
            case (left, right)
                (D.Certificate.rule.seed(_), D.Certificate.rule.prepare(_, _, _)) =>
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
    constructor hold : Nat, Nat, Item -> Item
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
    D.Certificate.search(tokens, D.weighted_nil, goal, 1000, 1000, D.SearchOrder.Earliest)

define chart(tokens : String[Fin 2]) : D.WeightedItems !{} =
    D.goals(tokens, D.weighted_nil)

define proof(entry : Int, position : Int) : D.Certificate !{} =
    return D.Certificate.lexical(D.span(0, 1, D.leaf), position, entry)

define replay(tokens : String[Fin 2], goal : D.Item, proof : D.Certificate) : D.WitnessResult !{} =
    D.Certificate.check(tokens, D.weighted_nil, goal, proof)

define step(goal : D.Item, premise : D.Item) : D.WitnessResult !{} =
    D.Certificate.check_step(goal, "finish", [premise])

define silent() : D.WitnessResult !{} =
    let input = D.span(0, 0, D.leaf)
    let facts = D.weighted_cons(input, true, D.weighted_nil)
    let goal = D.state(D.hold(0, 0, D.nil))
    let found <- D.Certificate.search[0]([], facts, goal, 100, 100, D.SearchOrder.Earliest)
    case found
        D.WitnessResult.Proved(proof) =>
            let checked <- D.Certificate.check[0]([], facts, goal, proof)
            case checked
                D.WitnessResult.Valid =>
                    return found
                _ =>
                    return checked
        _ =>
            return found

define authored(tokens : String[Fin 2], term : D.Item) : D.WitnessResult !{} =
    let premise = D.state(term)
    let facts = D.weighted_cons(premise, true, D.weighted_nil)
    let child = D.Certificate.fact(premise, 0)
    let goal = D.answer(term)
    let proof = D.Certificate.rule.finish(goal, term, child)
    D.Certificate.check(tokens, facts, goal, proof)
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
    assert _label(core, result) == "D.WitnessResult.Proved"
    assert isinstance(result, RuntimeConstructor)
    (certificate,) = result.fields
    assert isinstance(certificate, RuntimeConstructor)
    assert _label(core, certificate) == "D.Certificate.rule.finish"
    assert all(
        _label(core, node) != "D.Certificate.rule.loop"
        for node in _children(certificate)
    )
    assert bool(_run(core, "distinct_children", certificate))
    result = _run(core, "query", _item(core, "dead", a), 100, 100)
    assert _label(core, result) == "D.WitnessResult.Refuted"


def test_incomplete_versus_absence_and_host_fuel(core):
    goal = _item(core, "done", _item(core, "a"))
    for items, work, reason in ((1, 100, "item limit"), (100, 1, "work limit")):
        result = _run(core, "query", goal, items, work)
        assert _label(core, result) == "D.WitnessResult.Incomplete"
        assert isinstance(result, RuntimeConstructor) and result.fields == (reason,)
    assert (
        _label(core, _run(core, "query", goal, -1, 100))
        == "D.WitnessResult.Invalid_query"
    )
    with pytest.raises(ExecutionFailure, match="within .* steps"):
        _run(core, "query", goal, 100, 100, fuel=1)


def test_fact_leaf_identity_and_false_inputs(core):
    result = _run(core, "fact_proof")
    assert _label(core, result) == "D.WitnessResult.Proved"
    assert isinstance(result, RuntimeConstructor)
    (certificate,) = result.fields
    assert isinstance(certificate, RuntimeConstructor)
    leaves = [
        node
        for node in _children(certificate)
        if _label(core, node) == "D.Certificate.fact"
    ]
    assert len(leaves) == 2
    assert leaves[0] is leaves[1]
    assert host_index(leaves[0].fields[1], "occurrence") == 1
    assert _label(core, _run(core, "facts_replay", 1)) == "D.WitnessResult.Valid"
    assert (
        _label(core, _run(core, "facts_replay", 0))
        == "D.WitnessResult.Invalid_certificate"
    )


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
    assert _label(core, _run(core, "replay", goal, restored)) == "D.WitnessResult.Valid"
    assert (
        _label(core, _run(core, "replay", _item(core, "done", b), restored))
        == "D.WitnessResult.Invalid_certificate"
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
    with pytest.raises(
        KernelError, match="the deduction's item labels must be its whole family"
    ):
        validate_module(changed)


def test_order_shared_substitution_and_stale_certificate(core):
    a, b = _item(core, "a"), _item(core, "b")
    goal = _item(core, "done", a)
    need = _item(core, "need", a)
    ready = _item(core, "ready", a)
    assert (
        _label(core, _run(core, "step", goal, "finish", (need, ready)))
        == "D.WitnessResult.Valid"
    )
    for rule, premises in (
        ("finish", (ready, need)),
        ("finish", (need, _item(core, "ready", b))),
        ("seed", (need, ready)),
        ("outside", (need, ready)),
    ):
        assert (
            _label(core, _run(core, "step", goal, rule, premises))
            == "D.WitnessResult.Invalid_certificate"
        )
    newer = _load(SOURCE.replace("rule seed : |- need(a)", "rule seed : |- need(b)"))
    evidence = _run(core, "evidence")
    new_goal = _item(newer, "done", _item(newer, "a"))
    assert (
        _label(newer, _run(newer, "replay", new_goal, evidence))
        == "D.WitnessResult.Invalid_certificate"
    )


def test_failure_path_names_the_nested_unlicensed_occurrence(core):
    result = _run(core, "forged")
    assert _label(core, result) == "D.WitnessResult.Invalid_certificate"
    assert isinstance(result, RuntimeConstructor)
    first, reason = result.fields
    assert reason == "missing, false, or different fact occurrence"
    assert (
        isinstance(first, RuntimeConstructor)
        and _label(core, first) == "D.CertificatePath.child"
    )
    index, second = first.fields
    assert host_index(index, "first path component") == 1
    assert (
        isinstance(second, RuntimeConstructor)
        and _label(core, second) == "D.CertificatePath.child"
    )
    index, root = second.fields
    assert host_index(index, "second path component") == 0
    assert _label(core, root) == "D.CertificatePath.root"


def test_lexical_duplicate_entries_and_token_positions(lexical):
    tokens = ("x", "x")
    span = _item(lexical, "span", 0, 1, _item(lexical, "leaf"))
    found = _run(lexical, "lexical", tokens, span)
    assert _label(lexical, found) == "D.WitnessResult.Proved"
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
            "D.WitnessResult.Valid"
            if entry < 2 and position == 0
            else "D.WitnessResult.Invalid_certificate"
        )
    checked = _run(lexical, "replay", ("other", "x"), span, leaf)
    assert _label(lexical, checked) == "D.WitnessResult.Invalid_certificate"


def test_zero_width_runtime_fact_on_empty_sentence(lexical):
    found = _run(lexical, "silent")
    assert _label(lexical, found) == "D.WitnessResult.Proved"
    assert isinstance(found, RuntimeConstructor)
    (certificate,) = found.fields
    assert isinstance(certificate, RuntimeConstructor)
    assert _label(lexical, certificate) == "D.Certificate.rule.push"
    leaf = certificate.fields[-1]
    assert (
        isinstance(leaf, RuntimeConstructor)
        and _label(lexical, leaf) == "D.Certificate.fact"
    )
    assert host_index(leaf.fields[1], "fact occurrence") == 0


def test_guard_and_nested_coordinates(lexical):
    nil = _item(lexical, "nil")
    hold = _item(lexical, "hold", 1, 2, _item(lexical, "hold", 0, 1, nil))
    answer = _item(lexical, "answer", hold)
    result = _run(lexical, "lexical", ("x", "x"), answer)
    assert _label(lexical, result) == "D.WitnessResult.Proved"
    assert isinstance(result, RuntimeConstructor)
    (certificate,) = result.fields
    assert (
        _label(lexical, _run(lexical, "replay", ("x", "x"), answer, certificate))
        == "D.WitnessResult.Valid"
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
        == "D.WitnessResult.Invalid_certificate"
    )
    wrong_guard = _run(lexical, "authored", ("x", "x"), invalid)
    assert _label(lexical, wrong_guard) == "D.WitnessResult.Invalid_certificate"
    assert isinstance(wrong_guard, RuntimeConstructor)
    path, reason = wrong_guard.fields
    assert _label(lexical, path) == "D.CertificatePath.root"
    assert isinstance(reason, str) and "fails its guard" in reason
    negative = _item(lexical, "span", -1, 0, _item(lexical, "leaf"))
    assert (
        _label(lexical, _run(lexical, "lexical", ("x", "x"), negative))
        == "D.WitnessResult.Invalid_query"
    )
    rows = _run(lexical, "chart", ("x", "x"))
    assert isinstance(rows, RuntimeConstructor) and answer in _children(rows)
    bounded = _load(LEXICAL.replace("depth=3", "depth=2"))
    rows = _run(bounded, "chart", ("x", "x"))
    assert isinstance(rows, RuntimeConstructor) and answer not in _children(rows)


def test_depth_bound_is_part_of_the_deduction(lexical):
    """A goal the depth bound excludes is refuted, and a proof of it is invalid.

    Mutation caught: a search that reports a completed bounded closure as
    incomplete, or a replay that ignores the declared depth.
    """
    nil = _item(lexical, "nil")
    hold = _item(lexical, "hold", 1, 2, _item(lexical, "hold", 0, 1, nil))
    answer = _item(lexical, "answer", hold)
    found = _run(lexical, "lexical", ("x", "x"), answer)
    assert isinstance(found, RuntimeConstructor)
    (certificate,) = found.fields
    bounded = _load(LEXICAL.replace("depth=3", "depth=2"))
    assert (
        _label(bounded, _run(bounded, "lexical", ("x", "x"), answer))
        == "D.WitnessResult.Refuted"
    )
    replayed = _run(bounded, "replay", ("x", "x"), answer, certificate)
    assert _label(bounded, replayed) == "D.WitnessResult.Invalid_certificate"
    assert isinstance(replayed, RuntimeConstructor)
    path, reason = replayed.fields
    assert _label(bounded, path) == "D.CertificatePath.root"
    assert isinstance(reason, str) and "depth bound of 2" in reason
    stepped = _run(bounded, "step", answer, _item(bounded, "state", hold))
    assert _label(bounded, stepped) == "D.WitnessResult.Invalid_certificate"
    assert isinstance(stepped, RuntimeConstructor)
    reason = stepped.fields[1]
    assert isinstance(reason, str) and "depth bound of 2" in reason


PLAIN = """import std.semiring

object Token : FinSet 4

deduction D[W = std.semiring.Boolean] : Token -> Token [start=done]
    atoms need, ready, done, a, b
    rule prepare : need(X) |- ready(X)
    rule finish : need(X), ready(X) |- done(X)
    rule loop : done(X) |- need(X)

define legacy() : D.Item !{} =
    return D.done(D.a)
"""

CHART = """import std.semiring

object Token : FinSet 4

deduction D[W = std.semiring.Boolean] : Token -> Token [start=answer, depth=3]
    atoms span, leaf, state, answer
    rule push : span(I,J,leaf) |- state(leaf)
    rule finish : state(X) |- answer(X)
    rule back : answer(X) |- state(X)
    lexicon
        "x" : leaf = leaf

define chart(tokens : String[Fin 2]) : D.WeightedItems !{} =
    D.goals(tokens, D.weighted_nil)
"""


@pytest.mark.parametrize(
    ("source", "expected"),
    (
        (PLAIN, "faa9e2562cba1139c2e824bbeb5a1415e0e204fb471261b1f9ccb4fd8bbd5b37"),
        (CHART, "265f14961e04251ed1954d4df11298bfcf65079f28aa0eb7b44a3d147053767d"),
    ),
    ids=("facts", "lexical"),
)
def test_unreferenced_witness_surface_leaves_the_checked_core_unchanged(
    source: str, expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A deduction whose witness surface no one names elaborates without it.

    Its core is the core of the same source when no deduction has a
    certificate query. Mutation caught: generating the surface for every
    eligible Boolean deduction.
    """
    module = _load(source)
    assert fingerprint(module) == expected
    monkeypatch.setattr(deduction_elaboration, "witness_queries", lambda *_, **__: ())
    assert fingerprint(module) == fingerprint(_load(source))
    assert not any(
        isinstance(handler.foreign, DeductionWitness) for handler in module.handlers
    )
    assert not any(".Certificate" in family.name for family in module.families)


def test_a_fact_builder_can_be_checked_without_a_certificate_query():
    """A separately checked fact builder uses the same list as the query."""
    builder = (
        PLAIN
        + """
export define seed(facts : D.WeightedItems) : D.WeightedItems !{} =
    return D.weighted_cons(D.need(D.a), true, facts)
"""
    )
    standalone = _load(builder)
    assert not any(
        isinstance(handler.foreign, DeductionWitness) for handler in standalone.handlers
    )
    assert not any(".Certificate" in family.name for family in standalone.families)
    with_query = _load(
        builder
        + """
define query() : D.WitnessResult !{} =
    let facts <- seed(D.weighted_nil)
    D.Certificate.search(facts, D.done(D.a), 100, 1000, D.SearchOrder.Earliest)
"""
    )
    family = next(
        item for item in standalone.families if item.name == "D.WeightedItems"
    )
    assert family == next(
        item for item in with_query.families if item.name == "D.WeightedItems"
    )
    assert _label(with_query, _run(with_query, "query")) == "D.WitnessResult.Proved"


@pytest.mark.parametrize(
    "use",
    [
        "define ordinary() : D.Item !{} =\n    return D.weighted_nil\n",
        "define seed(facts : D.WeightedItems) : D.WeightedItems !{} =\n"
        "    return D.weighted_cons(D.need(D.a), true, facts)\n",
        "",
    ],
)
def test_an_atom_named_as_the_fact_list_is_refused_where_declared(use: str):
    """An atom ``weighted_nil`` would leave a program reaching only one of the
    atom and the fact list's constructor, so it is refused where the
    deduction declares it, whether or not a rule or a program uses it."""
    source = PLAIN.replace("atoms need,", "atoms weighted_nil, need,") + use
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source)
    assert raised.value.code == "qiec-program"
    assert raised.value.message == (
        "deduction 'D' declares 'weighted_nil', which is the name of the "
        "empty weighted fact list `weighted_nil` a deduction "
        "provides; both are values below the deduction, so rename the symbol"
    )


def test_target_scope_removes_unreached_witnesses_and_reports_reached_queries(core):
    diagnostics = outcome_capability_diagnostics(core, "pyro")
    assert any("finite deduction certificates" in item.detail for item in diagnostics)

    unreached = _load(
        SOURCE.split("\ndefine query", 1)[0]
        + SOURCE[SOURCE.index("define evidence") : SOURCE.index("define forged")]
    )
    assert any(
        isinstance(handler.foreign, DeductionWitness) for handler in unreached.handlers
    )
    staged = outcome_target_scope(unreached)
    assert not any(
        isinstance(handler.foreign, DeductionWitness) for handler in staged.handlers
    )
    assert not outcome_capability_diagnostics(staged, "pyro")


def test_a_target_scope_keeps_a_charted_entry_and_drops_an_unreached_query() -> None:
    """Without a program the deduction's `run` is a root, and its chart stays.

    Mutations caught: dropping what the chart of a root depends on, keeping
    every native query once a root calls the entry, and projecting the entry
    without a refusal.
    """
    module = _load(
        SOURCE.split("\ndefine query", 1)[0]
        + SOURCE[SOURCE.index("define evidence") : SOURCE.index("define forged")]
        + "define reached() : Bool !{} =\n    D.run[1]([D.need(D.b)], [true])\n"
    )
    kinds = {type(handler.foreign) for handler in module.handlers}
    assert {DeductionChart, DeductionWitness} <= kinds
    staged = outcome_target_scope(module)
    validate_module(staged)
    assert "D.run" in {computation.name for computation in staged.computations}
    kinds = {type(handler.foreign) for handler in staged.handlers}
    assert DeductionChart in kinds and DeductionWitness not in kinds
    (refusal,) = host_runtime_capability_diagnostics(staged, "pyro")
    assert refusal.kind == "qiec:capability:search:D.run"
    with pytest.raises(UnsupportedConstruct, match="`D.run` is a deduction.s entry"):
        project_for_target(module, discharge_module(module), "pyro")


def test_generated_names_cannot_coincide_with_source_names():
    """User atoms and rule names never collide with the generated members.

    Mutation caught: generated constructors or computations spelled as a
    single member of the deduction, or a rule-name encoding that maps two
    rules to one constructor.
    """
    source = (
        SOURCE.replace(
            "atoms need, ready, done, dormant, dead, a, b",
            "atoms need, ready, done, dormant, dead, a, b, Proved, search, span",
        )
        .replace(
            "rule wait : dead(X) |- dormant(X)",
            "rule wait : dead(X) |- dormant(X)\n"
            "    rule span_link : span(0,1,a) |- span(0,1,a)\n"
            "    rule shape : X |- X\n"
            "    rule shape__span : need(X) |- need(X)",
        )
        .rstrip()
        + "\n\ndefine atom() : D.Item !{} =\n    return D.done(D.Proved)\n"
    )
    module = _load(source)
    assert _label(module, _run(module, "atom")) == "D.done"
    names = {item.name for item in module.constructors}
    assert {
        "D.Proved",
        "D.search",
        "D.WitnessResult.Proved",
        "D.Certificate.rule.shape.span",
        "D.Certificate.rule.shape__span",
    } <= names
    result = _run(module, "query", _item(module, "done", _item(module, "a")), 100, 100)
    assert _label(module, result) == "D.WitnessResult.Proved"


@pytest.mark.parametrize(
    ("change", "reason"),
    (
        (
            ("semiring.Boolean", "semiring.Counting"),
            "require the Boolean semiring",
        ),
        (
            ("rule seed : |- need(a)", "rule seed : |- need(f(2))"),
            "embed the numeral or binder level '2'",
        ),
    ),
)
def test_a_referenced_surface_the_deduction_cannot_provide_is_diagnosed(change, reason):
    """Naming the surface of an ineligible deduction is a located diagnostic.

    Mutation caught: silently omitting the surface, which leaves the
    reference unresolved or resolves it to a user declaration.
    """
    source = SOURCE.split("\ndefine query", 1)[0].replace(*change)
    addition = (
        "\ndefine unavailable() : D.WitnessResult !{} =\n"
        "    return D.WitnessResult.Refuted\n"
    )
    with pytest.raises(QiecDiagnosticError, match=reason) as raised:
        loads(source + addition)
    assert "'D.WitnessResult'" in str(raised.value)
    line = (source + addition).count(
        "\n", 0, (source + addition).index("define unavailable")
    )
    assert f":{line + 1}:" in str(raised.value)


def test_kernel_names_why_a_presentation_has_no_witnesses(core):
    adapter = next(
        handler.foreign
        for handler in core.handlers
        if isinstance(handler.foreign, DeductionWitness)
    )
    presentation = adapter.presentation
    assert isinstance(presentation, RulePresentation)
    assert witness_refusal(presentation) is None
    seed = next(rule for rule in presentation.rules if rule.name == "seed")
    loose = seed.with_(telescope=(IndexBinder(name="X", sort=NAT),))
    changed = presentation.with_(
        rules=tuple(loose if rule is seed else rule for rule in presentation.rules)
    )
    assert witness_refusal(changed) == "no premise of rule 'seed' binds 'X'"
    with pytest.raises(KernelError, match="no premise of rule 'seed' binds 'X'"):
        validate_module(
            core.with_(
                handlers=tuple(
                    handler.with_(foreign=handler.foreign.with_(presentation=changed))
                    if isinstance(handler.foreign, DeductionWitness)
                    else handler
                    for handler in core.handlers
                )
            )
        )


FORGERIES = """
define bad_binding() : D.WitnessResult !{} =
    let seed = D.Certificate.rule.seed(D.need(D.a))
    let prep = D.Certificate.rule.prepare(D.ready(D.a), D.b, seed)
    let goal = D.done(D.a)
    D.Certificate.check(D.weighted_nil, goal, D.Certificate.rule.finish(goal, D.a, seed, prep))

define swapped() : D.WitnessResult !{} =
    let seed = D.Certificate.rule.seed(D.need(D.a))
    let prep = D.Certificate.rule.prepare(D.ready(D.a), D.a, seed)
    let goal = D.done(D.a)
    D.Certificate.check(D.weighted_nil, goal, D.Certificate.rule.finish(goal, D.a, prep, seed))

define duplicated() : D.WitnessResult !{} =
    let seed = D.Certificate.rule.seed(D.need(D.a))
    let goal = D.done(D.a)
    D.Certificate.check(D.weighted_nil, goal, D.Certificate.rule.finish(goal, D.a, seed, seed))

define wrong_rule() : D.WitnessResult !{} =
    let seed = D.Certificate.rule.seed(D.need(D.a))
    let goal = D.ready(D.a)
    D.Certificate.check(D.weighted_nil, goal, D.Certificate.rule.loop(goal, D.a, seed))

define child_claims_other() : D.WitnessResult !{} =
    let seed = D.Certificate.rule.seed(D.need(D.b))
    let prep = D.Certificate.rule.prepare(D.ready(D.a), D.a, seed)
    D.Certificate.check(D.weighted_nil, D.ready(D.a), prep)

define unsupported_fact() : D.WitnessResult !{} =
    D.Certificate.check(D.weighted_nil, D.dead(D.a), D.Certificate.fact(D.dead(D.a), 0))

define fact_list() : D.WeightedItems !{} =
    return D.weighted_cons(D.need(D.b), true, D.weighted_nil)

define seed_proof() : D.Certificate !{} =
    return D.Certificate.rule.seed(D.need(D.a))

define replay_with(facts : D.WeightedItems, item : D.Item, proof : D.Certificate) : D.WitnessResult !{} =
    D.Certificate.check(facts, item, proof)
"""


@pytest.fixture(scope="module")
def forgeries() -> QiecModule:
    return _load(SOURCE + FORGERIES)


@pytest.mark.parametrize(
    ("name", "path", "reason"),
    (
        ("bad_binding", (1,), "changes binding 'X'"),
        ("swapped", (), "rejects premise 0"),
        ("duplicated", (), "rejects premise 1"),
        ("wrong_rule", (), "rejects premise 0"),
        ("child_claims_other", (), "concludes a different item"),
        ("unsupported_fact", (), "missing, false, or different fact occurrence"),
    ),
)
def test_forged_certificates_are_invalid(forgeries, name, path, reason):
    """Each forged node is rejected at its own path with its own reason.

    Mutation caught: replay that skips binding checks, ignores premise
    order or multiplicity, trusts a node's rule label, a child's claimed
    item, or an unlicensed fact leaf.
    """
    result = _run(forgeries, name)
    assert _label(forgeries, result) == "D.WitnessResult.Invalid_certificate"
    assert isinstance(result, RuntimeConstructor)
    found, message = result.fields
    assert _path(forgeries, found) == path
    assert isinstance(message, str) and reason in message


def _path(module: QiecModule, value: object) -> tuple[int, ...]:
    indices: list[int] = []
    while _label(module, value) == "D.CertificatePath.child":
        assert isinstance(value, RuntimeConstructor)
        index, value = value.fields
        indices.append(host_index(index, "path index"))
    assert _label(module, value) == "D.CertificatePath.root"
    return tuple(reversed(indices))


def test_python_built_cycles_and_foreign_values_are_rejected(forgeries):
    """Replay and certificate freezing refuse cyclic or foreign runtime data.

    Mutation caught: following a cyclic certificate or fact list until fuel
    runs out, or freezing a value of another family as a certificate.
    """
    goal = _item(forgeries, "done", _item(forgeries, "a"))
    evidence = _run(forgeries, "evidence")
    assert isinstance(evidence, RuntimeConstructor)
    around = evidence.fields[2]
    assert isinstance(around, RuntimeConstructor)
    cyclic = around.with_(fields=around.fields)
    top = evidence.with_(fields=(*evidence.fields[:2], cyclic, evidence.fields[3]))
    object.__setattr__(cyclic, "fields", (*around.fields[:2], top))
    result = _run(forgeries, "replay", goal, top)
    assert _label(forgeries, result) == "D.WitnessResult.Invalid_certificate"
    assert isinstance(result, RuntimeConstructor)
    assert result.fields[1] == "cyclic certificate data"
    with pytest.raises(RuleError, match="cyclic certificate data"):
        deduction_certificate_value(forgeries, top)
    with pytest.raises(RuleError, match="declared in this QIEC module"):
        deduction_certificate_value(forgeries, goal)

    row = _run(forgeries, "fact_list")
    assert isinstance(row, RuntimeConstructor)
    looped = row.with_(fields=row.fields)
    object.__setattr__(looped, "fields", (*row.fields[:2], looped))
    seed = _run(forgeries, "seed_proof")
    result = _run(forgeries, "replay_with", looped, goal, seed)
    assert _label(forgeries, result) == "D.WitnessResult.Invalid_query"
    assert isinstance(result, RuntimeConstructor)
    assert result.fields == ("cyclic deduction fact list",)
    with pytest.raises(ExecutionFailure, match="does not inhabit D.WeightedItems"):
        _run(forgeries, "replay_with", goal, goal, seed)
