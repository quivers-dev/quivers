"""Bounds on the number of uses of a rule per derivation branch: ``#[uses = budget]``.

A rule that names a budget spends one unit of it per application, and the
count of a derivation is read per branch: the maximum of its premises'
counts, plus the unit its last rule spends. The certificate queries take
each budget's value. The calculus below is the core of a Lambek calculus
with contraction (`copy`), whose closure is infinite without the bound;
each verdict is worked out by hand from that reading:

- ``a |- a * a`` needs one copy, so it is incomplete at budget 0 and
  proved at budget 1;
- ``b |- (b * (a * a)) / a`` copies a hypothesis that the derivation
  itself introduces, below the root, once;
- ``a . b |- (a * a) * (b * b)`` copies on two branches, once on each, so
  a per-branch count proves it at budget 1 where a total count would need
  budget 2;
- ``a |- b`` has no derivation at any budget. The bound cuts new items at
  every budget, so the closure alone does not decide the goal. `copy` keeps the
  atoms of the structure it doubles, and no rule concludes a formula with
  the one atom `b` from a structure with the one atom `a`, so a model that
  reads a term as its set of atoms refutes the goal at every budget. A deduction whose bounded rule cuts only items it already holds
  is refuted by its closure.
"""

from __future__ import annotations

import pytest

from quivers.dsl import QiecDiagnosticError, load_deduction, loads
from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.loading import check_module_language
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, ModuleError, interpret_source
from quivers.qiec import RuntimeConstructor, deduction_item, run_named
from quivers.qiec.execution import RuntimeConfiguration, RuntimeSelection
from quivers.qiec.module import QiecModule, reached_handlers
from quivers.qiec.program_runtime import foreign_handler_configuration
from quivers.qiec.serialization import dumps
from quivers.qiec.serialization import loads as load_core
from quivers.testing.runner import check_module

CONTRACTING = """import std.semiring

object Domain : FinSet 1

family Formula : Type deriving (Eq, Show)
    constructor Atom : String -> Formula
    constructor Over : Formula, Formula -> Formula
    constructor Times : Formula, Formula -> Formula

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    atoms need, sub, done
    constructor hyp : Formula -> Item
    constructor node : Item, Item -> Item
    constructor alt : Item, Item -> Item
    rule demand : need(G, C) |- sub(G)
    rule left_part : sub(node(X, Y)) |- sub(X)
    rule right_part : sub(node(X, Y)) |- sub(Y)
    rule axiom : sub(hyp(A)) |- done(hyp(A), A)
    rule over_open : need(G, Over(A, B)) |- need(node(G, hyp(B)), A)
    rule over_intro : need(G, Over(A, B)), done(node(G, hyp(B)), A) |- done(G, Over(A, B))
    rule times_open_left : need(node(X, Y), Times(A, B)) |- need(X, A)
    rule times_open_right : need(node(X, Y), Times(A, B)) |- need(Y, B)
    rule times_intro : need(node(X, Y), Times(A, B)), done(X, A), done(Y, B) |- done(node(X, Y), Times(A, B))
    rule alt_left : alt(X, Z), sub(node(X, Y)) |- alt(node(X, Y), node(Z, Y))
    rule alt_right : alt(Y, Z), sub(node(X, Y)) |- alt(node(X, Y), node(X, Z))
    rule alt_demand : alt(X, Z) |- sub(Z)
    rule alt_goal : need(G, C), alt(G, Z) |- need(Z, C)
    rule alt_done : alt(X, Z), done(Z, C) |- done(X, C)
    rule copy : sub(X) |- alt(X, node(X, X)) #[uses = copies]

define facts(g : D.Item, c : Formula) : D.WeightedItems !{} =
    return D.weighted_cons(D.need(g, c), true, D.weighted_nil)

define search(g : D.Item, c : Formula, copies : Int) : D.WitnessResult !{} =
    let given <- facts(g, c)
    D.Certificate.search(given, D.done(g, c), 4000, 4000000, copies, D.SearchOrder.Earliest)

define check(g : D.Item, c : Formula, proof : D.Certificate, copies : Int) : D.WitnessResult !{} =
    let given <- facts(g, c)
    D.Certificate.check(given, D.done(g, c), proof, copies)

define copy(copies : Int) : D.WitnessResult !{} =
    let found <- search(D.hyp(Atom("a")), Times(Atom("a"), Atom("a")), copies)
    return found

define copy_check(proof : D.Certificate, copies : Int) : D.WitnessResult !{} =
    let found <- check(D.hyp(Atom("a")), Times(Atom("a"), Atom("a")), proof, copies)
    return found

define inner(copies : Int) : D.WitnessResult !{} =
    let b = Atom("b")
    let a = Atom("a")
    let found <- search(D.hyp(b), Over(Times(b, Times(a, a)), a), copies)
    return found

define twice(copies : Int) : D.WitnessResult !{} =
    let b = Atom("b")
    let a = Atom("a")
    let found <- search(D.node(D.hyp(a), D.hyp(b)), Times(Times(a, a), Times(b, b)), copies)
    return found

define absent(copies : Int) : D.WitnessResult !{} =
    let found <- search(D.hyp(Atom("a")), Atom("b"), copies)
    return found
"""

LOOPING = """import std.semiring

object Domain : FinSet 1

deduction L[W = std.semiring.Boolean] : Domain -> Domain
    atoms p, q
    rule seed : |- p
    rule again : p |- p #[uses = rounds]

define search(goal : L.Item, rounds : Int) : L.WitnessResult !{} =
    L.Certificate.search(L.weighted_nil, goal, 100, 1000, rounds, L.SearchOrder.Earliest)
"""

INCOMPLETE_AT_ZERO = (
    "the search stopped at the budget copies = 0: the bound on the uses of a "
    "rule cut a derivation of an item the closure does not otherwise reach, so "
    "a larger budget may decide the goal"
)


def _load(source: str) -> QiecModule:
    checked = loads(source).qiec
    assert checked is not None
    module = load_core(dumps(checked))
    assert isinstance(module, QiecModule)
    assert module == checked
    return module


@pytest.fixture(scope="module")
def contracting() -> QiecModule:
    return _load(CONTRACTING)


@pytest.fixture(scope="module")
def looping() -> QiecModule:
    return _load(LOOPING)


def _run(module: QiecModule, name: str, *args: object) -> RuntimeConstructor:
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


def _verdict(module: QiecModule, value: RuntimeConstructor) -> tuple[str, ...]:
    label = next(
        item.name for item in module.constructors if item.id == value.constructor
    )
    return (
        label.rsplit(".", 1)[1],
        *(field for field in value.fields if isinstance(field, str)),
    )


@pytest.mark.parametrize(
    ("query", "budget", "expected"),
    [
        ("copy", 0, ("Incomplete", INCOMPLETE_AT_ZERO)),
        ("copy", 1, ("Proved",)),
        ("inner", 0, ("Incomplete", INCOMPLETE_AT_ZERO)),
        ("inner", 1, ("Proved",)),
        ("twice", 0, ("Incomplete", INCOMPLETE_AT_ZERO)),
        ("twice", 1, ("Proved",)),
        ("absent", 0, ("Refuted",)),
    ],
)
def test_the_bound_counts_uses_per_branch(contracting, query, budget, expected):
    assert _verdict(contracting, _run(contracting, query, budget)) == expected


def test_a_goal_without_derivations_is_refuted_while_the_bound_cuts(contracting):
    """The closure at budget 1 reaches the item limit; the model does
    not depend on what the closure reached."""
    assert _verdict(contracting, _run(contracting, "absent", 1)) == ("Refuted",)


def test_a_negative_budget_makes_the_query_invalid(contracting):
    assert _verdict(contracting, _run(contracting, "copy", -1)) == (
        "Invalid_query",
        "the budget copies = -1 is negative, and a bound on the uses of a rule "
        "is a number of uses",
    )


def test_a_certificate_beyond_the_budget_is_refused(contracting):
    found = _run(contracting, "copy", 1)
    (certificate,) = found.fields
    assert _verdict(contracting, _run(contracting, "copy_check", certificate, 1)) == (
        "Valid",
    )
    refused = _run(contracting, "copy_check", certificate, 0)
    assert _verdict(contracting, refused) == (
        "Invalid_certificate",
        "the derivation below this node counts the uses of its bounded rules as "
        "copies = 1 on one branch, beyond the budget copies = 0",
    )
    path = refused.fields[0]
    assert isinstance(path, RuntimeConstructor)
    # The copy sits below the root: the failure is located at it, not at
    # the root, whose count is inherited.
    assert path.fields


def test_a_closure_the_bound_cuts_nothing_new_from_is_refuted(looping):
    p, q = (deduction_item(looping, "L", atom) for atom in ("p", "q"))
    for budget in (0, 1):
        assert _verdict(looping, _run(looping, "search", p, budget)) == ("Proved",)
        assert _verdict(looping, _run(looping, "search", q, budget)) == ("Refuted",)


def test_the_queries_take_one_value_per_budget(contracting):
    search = next(
        item for item in contracting.computations if item.name == "D.Certificate.search"
    )
    check = next(
        item for item in contracting.computations if item.name == "D.Certificate.check"
    )
    assert len(search.parameters) == 6
    assert len(check.parameters) == 4


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            ("#[uses = copies]", "#[uses = 2]"),
            "rule 'copy': `uses` names the budget that bounds the rule's uses per "
            "derivation branch, as `#[uses = budget]`, and a query supplies its value",
        ),
        (
            ("#[uses = copies]", "#[uses = copies, uses = copies]"),
            "rule 'copy' counts toward the budget 'copies' twice",
        ),
        (
            (
                "D.Certificate.search(given, D.done(g, c), 4000, 4000000, copies, D.SearchOrder.Earliest)",
                "D.Certificate.search(given, D.done(g, c), 4000, 4000000, D.SearchOrder.Earliest)",
            ),
            "call to 'D.Certificate.search' passes 5 argument(s); the declaration "
            "takes 6",
        ),
        (
            (
                "define facts(",
                "define chart() : D.WeightedItems !{} =\n    D.closure(D.weighted_nil)\n\ndefine facts(",
            ),
            "rule 'copy' bounds its uses per derivation branch by the budget "
            "'copies', whose value a query supplies; a chart run supplies no "
            "budget, so only its certificate queries, which take one, run it",
        ),
        (
            ("std.semiring.Boolean", "std.semiring.Counting"),
            "finite witnesses require the Boolean semiring",
        ),
    ],
    ids=["not-a-name", "twice", "missing-budget", "chart", "weighted"],
)
def test_a_bound_is_refused_where_it_cannot_run(change, message):
    old, new = change
    assert old in CONTRACTING
    with pytest.raises((CompileError, QiecDiagnosticError)) as raised:
        loads(CONTRACTING.replace(old, new))
    assert message in str(raised.value)


def test_a_chart_run_of_a_bounded_deduction_is_refused(tmp_path):
    path = tmp_path / "looping.qvr"
    path.write_text(LOOPING)
    system = load_deduction(path, "L")
    with pytest.raises(ValueError, match="a chart run supplies no budget"):
        system.run([])


BOUNDED_INSTANCE = """import std.semiring

object Domain : FinSet 1

deduction signature Steps
    atoms need, done, a
    rule finish : need(a) |- done(a)

deduction B[W = std.semiring.Boolean] : Domain -> Domain
    extends Steps
    rule again : done(X) |- done(X) #[uses = rounds]

define proved(module K : Deduction[W = std.semiring.Boolean] extends Steps) : Bool !{} =
    return true

test "an instance" =
    expect proved(B)
"""


def test_code_over_a_bound_refuses_an_instance_whose_queries_take_budgets():
    with pytest.raises((ModuleError, QiecDiagnosticError)) as raised:
        flat = interpret_source(BOUNDED_INSTANCE, loader=MappingLoader({}))
        check_module_language(flat, module_name="main", file_path="main.qvr")
        expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
        check_module(expansion.module, "main.qvr")
    assert (
        "rule 'again' of deduction B bounds its uses per derivation branch by the "
        "budget 'rounds', so only its certificate queries run it, each taking the "
        "budget's value, and code over Deduction[W = std.semiring.Boolean] extends "
        "Steps supplies none"
    ) in str(raised.value)


SCHEMATIC = """import std.semiring

object Domain : FinSet 1

deduction S[W = std.semiring.Boolean] : Domain -> Domain
    atoms p, q
    constructor hold : Item -> Item
    rule anything : |- hold(X) #[uses = rounds]
    rule close : hold(p) |- q

define search(rounds : Int) : S.WitnessResult !{} =
    S.Certificate.search(S.weighted_nil, S.q, 100, 1000, rounds, S.SearchOrder.Earliest)
"""


def test_the_schematic_search_refuses_a_bound():
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(SCHEMATIC)
    assert (
        "the search over schematic rules, which conclude variables no premise "
        "binds, does not count the uses of a rule"
    ) in str(raised.value)
