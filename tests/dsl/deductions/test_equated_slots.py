"""Item slots over a syntax sort that an equation of the syntax acts on.

An equation makes terms built differently equal, and a slot tells items
apart by its terms, so an item constructor whose slot reaches such a sort
states how it tells them apart: ``[terms=built]`` reads the terms as built,
in the free term algebra, and ``[terms=normalized]`` replaces each term
entering the slot by its normal form under the syntax's oriented equations.
These tests check an annotated lambda calculus as built, against the
syntax that states beta reduction, through certificate search and its
checker; count the items two spellings of one term make under each
reading; run a label algebra with Hepple's equation ``L(m) R(m) = m`` under
the normalized reading; and pin every refusal by its diagnostic.
"""

from __future__ import annotations

import pytest

from quivers.dsl import loads
from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import serialization
from quivers.testing.runner import check_module
from tests._qvr_outcomes import qvr_outcomes

LAMBDA = """import std.semiring

object Domain : FinSet 1

syntax Lambda
    sorts
        Term : object
        Type : object
        Name : data
    constructors
        Base : Name -> Type
        Arrow : Type, Type -> Type
        Const : Name -> Term
        Lam : Type, (x : Term).Term -> Term
        App : Term, Term -> Term
    equations [strategy=outermost]
        beta : App(Lam(A, x. M[x]), N) ~> M[N]
        assume terminating
"""

CHURCH = (
    LAMBDA
    + """
deduction Church[W = std.semiring.Boolean] : Domain -> Domain
    atoms done
    constructor check : Lambda.Term -> Item{check}
    constructor typed : Lambda.Term, Lambda.Type -> Item{typed}
    rule constant : check(Const(C)) |- typed(Const(C), Base("o"))
    rule application_open : check(App(F, N)) |- check(F)
    rule argument_open : check(App(F, N)) |- check(N)
    rule application : check(App(F, N)), typed(F, Arrow(A, B)), typed(N, A) |- typed(App(F, N), B)

define searched(term : Lambda.Term, type : Lambda.Type) : Church.WitnessResult !{} =
    let facts = Church.weighted_cons(Church.check(term), true, Church.weighted_nil)
    Church.Certificate.search(facts, Church.typed(term, type), 50, 10000, Church.SearchOrder.Earliest)

define proved(term : Lambda.Term, type : Lambda.Type) : Bool !{} =
    let facts = Church.weighted_cons(Church.check(term), true, Church.weighted_nil)
    let result <- searched(term, type)
    case result
        Church.WitnessResult.Proved(certificate) =>
            let checked <- Church.Certificate.check(facts, Church.typed(term, type), certificate)
            case checked
                Church.WitnessResult.Valid =>
                    return true
                _ =>
                    return false
        _ =>
            return false

define refuted(term : Lambda.Term, type : Lambda.Type) : Bool !{} =
    let result <- searched(term, type)
    case result
        Church.WitnessResult.Refuted =>
            return true
        _ =>
            return false

define holds(rows : Church.WeightedItems, wanted : Church.Item) : Bool !{} =
    case rows
        Church.weighted_nil =>
            return false
        Church.weighted_cons(item, weight, tail) =>
            let same = item == wanted
            if same then
                return weight
            else
                holds(tail, wanted)

define redex() : Lambda.Term !{} =
    return App(Lam(Base("o"), Lambda.Term.var(0)), Const("c"))

define opened(term : Lambda.Term, wanted : Lambda.Term) : Bool !{} =
    let facts = Church.weighted_cons(Church.check(term), true, Church.weighted_nil)
    let rows <- Church.closure(facts)
    holds(rows, Church.check(wanted))

test "a constant has the base type and an application of a constant has none" =
    expect proved(Const("c"), Base("o"))
    expect refuted(App(Const("f"), Const("c")), Base("o"))

test "a rule matches the redex as built and opens its parts" =
    expect opened(redex(), Lam(Base("o"), Lambda.Term.var(0)))
    expect opened(redex(), Const("c"))
"""
)

BUILT = {"check": " [terms=built]", "typed": " [terms=built]"}


def _church(check: str, typed: str) -> str:
    return CHURCH.replace("{check}", check).replace("{typed}", typed)


def _outcomes(source: str) -> dict[str, str]:
    """Each test's outcome in a source, by title.

    Parameters
    ----------
    source : str
        The module.

    Returns
    -------
    dict[str, str]
        Each test's status.
    """
    flat = interpret_source(source, loader=MappingLoader({}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    checked = check_module(expansion.module, "main.qvr")
    return qvr_outcomes(checked, expansion.module.tests)


def test_a_checker_reads_annotated_terms_as_built():
    """Beta does not reflect typability, so checking reads each term as it
    is built: a constant has ``Base("o")``, an application of one constant
    to another has no type, and the certificate search finds replays
    through ``Certificate.check``; the rules match the redex itself."""
    assert _outcomes(_church(**BUILT)) == dict.fromkeys(
        (
            "a constant has the base type and an application of a constant has none",
            "a rule matches the redex as built and opens its parts",
        ),
        "passed",
    )


def test_a_slot_without_a_reading_is_refused_naming_both():
    """Mutation caught: accepting an equated slot with no reading, or a
    diagnostic that omits a reading."""
    with pytest.raises(CompileError) as raised:
        loads(_church("", " [terms=built]"))
    message = str(raised.value)
    assert (
        "slot 1 of item constructor 'check' has type Lambda.Term, which a slot "
        "cannot hold as it stands: its terms contain terms of Lambda.Term, on "
        "which an equation of syntax 'Lambda' acts, so terms built differently "
        "may be equal"
    ) in message
    assert "`[terms=built]` tells them apart by how they are built" in message
    assert (
        "`[terms=normalized]` tells them apart by their normal forms under the "
        "syntax's oriented equations"
    ) in message


def test_a_family_holding_equated_terms_needs_a_reading():
    """A declared family whose constructor holds terms of an equated sort
    reaches the equation through its field. Mutation caught: looking only
    at the slot's own type."""
    source = (
        LAMBDA
        + """
family Boxed : Type deriving (Eq, Show)
    constructor Box : Lambda.Term -> Boxed

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    atoms done
    constructor held : Boxed -> Item{reading}
    rule r : held(X) |- done
"""
    )
    with pytest.raises(CompileError) as raised:
        loads(source.replace("{reading}", ""))
    assert (
        "slot 1 of item constructor 'held' has type Boxed, which a slot cannot "
        "hold as it stands: its terms contain terms of Lambda.Term"
    ) in str(raised.value)
    loads(source.replace("{reading}", " [terms=built]"))


COUNTED = (
    LAMBDA
    + """
deduction Seen[W = std.semiring.Counting] : Domain -> Domain [start=done]
    atoms done
    constructor seen : Lambda.Term -> Item [terms={reading}]
    rule twice : seen(A), seen(A) |- done

define weight() : Int !{} =
    let redex = App(Lam(Base("o"), Lambda.Term.var(0)), Const("c"))
    let facts = Seen.weighted_cons(Seen.seen(redex), 2, Seen.weighted_cons(Seen.seen(Const("c")), 3, Seen.weighted_nil))
    let rows <- Seen.goals(facts)
    case rows
        Seen.weighted_cons(_, w, _) =>
            return w
        Seen.weighted_nil =>
            return 0

test "two spellings of one term" =
    expect weight() == {expected}
"""
)


@pytest.mark.parametrize(
    ("reading", "expected"),
    [("built", 13), ("normalized", 25)],
)
def test_two_spellings_are_two_items_as_built_and_one_normalized(
    reading: str, expected: int
):
    """The redex ``(λx:o. x) c`` and its reduct ``c`` hold weights 2 and 3.
    As built they are two items, and ``twice`` pairs each with itself:
    2 * 2 + 3 * 3 = 13. Normalized, both enter as ``c``, one item of
    weight 5, and ``twice`` gives 5 * 5 = 25. Mutation caught: normalizing
    under ``built``, or not normalizing a fact under ``normalized``."""
    source = COUNTED.replace("{reading}", reading).replace("{expected}", str(expected))
    assert _outcomes(source) == {"two spellings of one term": "passed"}


#: A label algebra with Hepple's equation: a left and a right projection of
#: one marker cancel, so labels are compared by their normal forms.
LABELS = """import std.semiring

object Domain : FinSet 1

syntax Labelled
    sorts
        Label : object
        Name : data
    constructors
        Word : Name -> Label
        Left : Label -> Label
        Right : Label -> Label
        Join : Label, Label -> Label
    equations
        hepple : Join(Left(m), Right(m)) ~> m

deduction Spans[W = std.semiring.Boolean] : Domain -> Domain
    atoms done
    constructor span : Labelled.Label -> Item [terms=normalized]
    constructor wanted : Labelled.Label -> Item [terms=normalized]
    constructor half : Labelled.Label -> Item [terms=normalized]
    rule close : half(M) |- span(Join(Left(M), Right(M)))
    rule wrap : span(M) |- span(Join(Left(M), Right(M)))
    rule found : span(M), wanted(M) |- done

define reached(start : Labelled.Label, goal : Labelled.Label) : Bool !{} =
    proved(Spans.span(start), goal)

define proved(start : Spans.Item, goal : Labelled.Label) : Bool !{} =
    let facts = Spans.weighted_cons(start, true, Spans.weighted_cons(Spans.wanted(goal), true, Spans.weighted_nil))
    let result <- Spans.Certificate.search(facts, Spans.done, 50, 10000, Spans.SearchOrder.Earliest)
    case result
        Spans.WitnessResult.Proved(certificate) =>
            let checked <- Spans.Certificate.check(facts, Spans.done, certificate)
            case checked
                Spans.WitnessResult.Valid =>
                    return true
                _ =>
                    return false
        _ =>
            return false

define closed(start : Labelled.Label) : Int !{} =
    let facts = Spans.weighted_cons(Spans.span(start), true, Spans.weighted_nil)
    let rows <- Spans.closure(facts)
    count(rows)

define count(rows : Spans.WeightedItems) : Int !{} =
    case rows
        Spans.weighted_nil =>
            return 0
        Spans.weighted_cons(_, _, tail) =>
            let rest <- count(tail)
            return rest + 1

test "a label and its cancelled projections are one label" =
    expect reached(Word("a"), Join(Left(Word("a")), Right(Word("a"))))
    expect reached(Join(Left(Word("a")), Right(Word("a"))), Word("a"))
    expect not reached(Word("a"), Word("b"))

test "wrapping a label adds no item" =
    expect closed(Word("a")) == 1

test "a certificate replays a step that concludes a normal form" =
    expect proved(Spans.half(Word("a")), Word("a"))
    expect not proved(Spans.half(Word("a")), Word("b"))
"""


def test_labels_are_compared_modulo_hepple():
    """``wrap`` builds ``Join(Left(m), Right(m))``, which normalizes to
    ``m``, so the closure of one span is that span alone (it would be
    infinite as built), and a wanted label matches its cancelled
    projections whichever side is written unnormalized; certificates
    replay. The span of ``half(m)`` is reached only through ``close``, whose
    conclusion the checker must normalize to use it as the premise of
    ``found``. Mutation caught: not normalizing a conclusion in the chart
    (the closure does not end) or in the checker (the last test), or not
    normalizing a fact (the second expectation)."""
    assert _outcomes(LABELS) == {
        "a label and its cancelled projections are one label": "passed",
        "wrapping a label adds no item": "passed",
        "a certificate replays a step that concludes a normal form": "passed",
    }


def test_normalized_over_an_unoriented_equation_is_refused():
    """``=`` states an equation with no orientation, so a term has no
    normal form to read. Mutation caught: accepting ``normalized`` over
    an unoriented equation."""
    source = LABELS.replace(
        "equations\n        hepple : Join(Left(m), Right(m)) ~> m",
        "equations [cost=size]\n        swap : Join(a, b) = Join(b, a)",
    )
    with pytest.raises(CompileError) as raised:
        loads(source)
    assert (
        "item constructor 'span' states `terms=normalized`, and syntax "
        "'Labelled' states the equation(s) 'swap' with `=`, which give a term "
        "no normal form"
    ) in str(raised.value)
    loads(source.replace("[terms=normalized]", "[terms=built]"))


@pytest.mark.parametrize(
    ("constructor", "diagnostic"),
    [
        (
            "constructor typed : Lambda.Type -> Item [terms=built]",
            "item constructor 'typed' states `terms=built`, and no slot of it "
            "holds terms of a sort an equation of its syntax reaches",
        ),
        (
            "constructor typed : Lambda.Term -> Item [terms=modulo]",
            "item constructor 'typed': `terms` is one of built, normalized",
        ),
        (
            "constructor typed : Lambda.Term -> Item [reading=built]",
            "item constructor 'typed': unknown option 'reading'; an item "
            "constructor takes `terms`",
        ),
        (
            "constructor typed : Lambda.Term -> Item [terms=built, terms=built]",
            "item constructor 'typed' states `terms` twice",
        ),
    ],
)
def test_a_malformed_reading_is_refused(constructor: str, diagnostic: str):
    """Mutation caught: accepting a reading on a constructor whose slots no
    equation reaches, an unknown reading, an unknown option, or two."""
    source = (
        LAMBDA
        + f"""
deduction D[W = std.semiring.Boolean] : Domain -> Domain
    atoms done
    {constructor}
    rule r : typed(X) |- done
"""
    )
    with pytest.raises(CompileError) as raised:
        loads(source)
    assert diagnostic in str(raised.value)


#: The label algebra modulo cancellation and associativity, completed by the
#: rule that cancels two projections at the head of a longer label.
ASSOCIATIVE = (
    "hepple : Join(Left(m), Right(m)) ~> m",
    """hepple : Join(Left(m), Right(m)) ~> m
        associate : Join(Join(a, b), c) ~> Join(a, Join(b, c))
        cancel : Join(Left(m), Join(Right(m), c)) ~> Join(m, c)""",
)


def test_labels_are_compared_modulo_hepple_and_associativity():
    """A label written with either bracketing, or with cancelled projections
    inside a longer label, is one label. Mutation caught: normalizing only
    the root of a term, or stopping after one step."""
    head, _ = LABELS.replace(*ASSOCIATIVE).split('test "a label and', 1)
    source = (
        head
        + """test "bracketings and cancellations are one label" =
    let left = Join(Join(Word("a"), Word("b")), Word("c"))
    let right = Join(Word("a"), Join(Join(Left(Word("b")), Right(Word("b"))), Word("c")))
    expect reached(left, right)
    expect reached(right, left)
    expect not reached(left, Join(Word("a"), Join(Word("c"), Word("b"))))
"""
    )
    assert _outcomes(source) == {
        "bracketings and cancellations are one label": "passed"
    }


def test_an_interpretation_folds_a_proof_with_a_normalized_step():
    """The proof of ``done`` from ``half(m)`` and ``wanted(m)`` has two rules
    and two facts, so its size is 4: ``found``, ``close`` and the two facts.
    Mutation caught: reading a rule's instance where its stored conclusion
    is the premise of the next rule."""
    source = (
        LABELS
        + """
interpret size : Spans -> Int
    rule close = unary
    rule wrap = unary
    rule found = binary
    axiom fact = given

define unary(child : Int) : Int !{} =
    return child + 1

define binary(left : Int, right : Int) : Int !{} =
    return left + right + 1

define given(item : Spans.Item) : Int !{} =
    return 1

define measured() : Int !{} =
    let facts = Spans.weighted_cons(Spans.half(Word("a")), true, Spans.weighted_cons(Spans.wanted(Word("a")), true, Spans.weighted_nil))
    let result <- Spans.Certificate.search(facts, Spans.done, 50, 10000, Spans.SearchOrder.Earliest)
    case result
        Spans.WitnessResult.Proved(certificate) =>
            size(certificate)
        _ =>
            return 0

test "a proof through a normal form has a size" =
    expect measured() == 4
"""
    )
    assert _outcomes(source)["a proof through a normal form has a size"] == "passed"


#: Items modulo an exchange of two of them, over labels read by normal form.
EXCHANGED = (
    LABELS.split("deduction Spans", 1)[0]
    + """
theory Exchange
    sorts Structure
    operations
        fork : Structure, Structure -> Structure
    equations
        exchange : fork(x, y) = fork(y, x)

deduction signature Base
    atoms fork, goal
    constructor leaf : Labelled.Label -> Item [terms=normalized]
    constructor half : Labelled.Label -> Item [terms=normalized]

view commuting : Exchange -> Base
    Structure => Item
    fork(x, y) => fork(x, y)

deduction Pairs[W = std.semiring.Boolean] : Domain -> Domain [start=goal]
    extends Base, commuting
    rule close : half(M), half(N) |- fork(leaf(Join(Left(M), Right(M))), leaf(Join(Left(N), Right(N))))
    rule stop : fork(leaf(Word("b")), leaf(Word("a"))) |- goal

define proved(left : Labelled.Label, right : Labelled.Label) : Bool !{} =
    let facts = Pairs.weighted_cons(Pairs.half(left), true, Pairs.weighted_cons(Pairs.half(right), true, Pairs.weighted_nil))
    let result <- Pairs.Certificate.search(facts, Pairs.goal, 50, 10000, Pairs.SearchOrder.Earliest)
    case result
        Pairs.WitnessResult.Proved(certificate) =>
            let checked <- Pairs.Certificate.check(facts, Pairs.goal, certificate)
            case checked
                Pairs.WitnessResult.Valid =>
                    return true
                _ =>
                    return false
        _ =>
            return false

test "exchange relates normal forms" =
    expect proved(Word("a"), Word("b"))
    expect proved(Join(Left(Word("b")), Right(Word("b"))), Word("a"))
    expect not proved(Word("a"), Word("a"))
"""
)


def test_structural_laws_relate_items_whose_slots_are_normalized():
    """``close`` concludes a pair of labels that both cancel, and ``stop``
    reads the pair in the other order, so the replay needs the normal forms
    and then the exchange. Mutation caught: starting the certificate's
    structural steps at the rule's instance as built."""
    assert _outcomes(EXCHANGED) == {"exchange relates normal forms": "passed"}


NESTED = (
    LAMBDA
    + """
family Boxed : Type deriving (Eq, Show)
    constructor Box : Lambda.Term, Int -> Boxed

deduction Held[W = std.semiring.Counting] : Domain -> Domain [start=done]
    atoms done
    constructor plain : Lambda.Term -> Item [terms=built]
    constructor held : Boxed -> Item [terms=normalized]
    constructor both : Item, Boxed -> Item [terms=normalized]
    rule pair : held(A), plain(B) |- both(plain(B), A)
    rule stop : both(plain(App(F, N)), Box(Const("c"), 1)) |- done

define weight(boxed : Lambda.Term) : Int !{} =
    let redex = App(Lam(Base("o"), Lambda.Term.var(0)), Const("c"))
    let facts = Held.weighted_cons(Held.held(Box(boxed, 1)), 2, Held.weighted_cons(Held.plain(redex), 3, Held.weighted_nil))
    let rows <- Held.goals(facts)
    case rows
        Held.weighted_cons(_, w, _) =>
            return w
        Held.weighted_nil =>
            return 0

test "each constructor reads its own slots" =
    expect weight(App(Lam(Base("o"), Lambda.Term.var(0)), Const("c"))) == 6
    expect weight(Const("d")) == 0
"""
)


def test_each_constructor_reads_its_own_slots():
    """``held`` normalizes the term a declared family holds, and ``both``
    keeps the redex its inner ``plain`` item holds as built, so ``stop``
    matches ``App(F, N)`` beside a boxed normal form. Mutation caught:
    skipping a declared family's fields, or normalizing an inner item by
    the outer constructor's reading."""
    assert _outcomes(NESTED) == {"each constructor reads its own slots": "passed"}


def test_the_agenda_engine_refuses_normalized_slots():
    """The agenda engine holds no normalizer, so it refuses at its run and
    never counts two spellings as two items. Mutation caught: running the
    chart with terms as built."""
    source = COUNTED.replace("{reading}", "normalized").replace("{expected}", "25")
    program = loads(source)
    with pytest.raises(ValueError, match="its item slots read terms by normal form"):
        program.deductions["Seen"]([])


def test_normalized_with_a_schematic_rule_is_refused():
    """Mutation caught: letting unification find instances of a rule whose
    slots hold normal forms."""
    source = LABELS.replace(
        "rule wrap : span(M) |- span(Join(Left(M), Right(M)))",
        "rule wrap : span(M) |- span(Join(M, K))",
    )
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source)
    assert (
        "item constructor 'span' states `terms=normalized`, and rule 'wrap' "
        "concludes a term its premises do not bind"
    ) in str(raised.value)


def test_normalized_slots_cross_the_wire():
    """The presentation states its normalized slots in stable QIEC, and a
    deduction read as built states nothing. Mutation caught: dropping the
    record when a module is written."""
    normalized = loads(LABELS).qiec
    text = serialization.dumps(normalized)
    assert serialization.loads(text) == normalized
    assert "normal_forms" in text
    built = serialization.dumps(loads(LABELS.replace("=normalized]", "=built]")).qiec)
    assert "normal_forms" not in built
