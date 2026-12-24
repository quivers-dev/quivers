"""Item slots over a syntax sort that an equation of the syntax acts on.

An equation makes terms built differently equal, and a slot tells items
apart by its terms, so an item constructor whose slot reaches such a sort
states how it tells them apart: ``[terms=built]`` reads the terms as built,
in the free term algebra. These tests check an annotated lambda calculus as
built, against the syntax that states beta reduction, through certificate
search and its checker; count the items two spellings of one term make;
and pin every refusal by its diagnostic.
"""

from __future__ import annotations

import pytest

from quivers.dsl import loads
from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.meta import expand_meta
from quivers.dsl.modules import MappingLoader, interpret_source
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
    Church.Certificate.search(facts, Church.typed(term, type), 50, 10000)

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


def test_a_slot_without_a_reading_is_refused_naming_it():
    """Mutation caught: accepting an equated slot with no reading, or a
    diagnostic that omits the reading."""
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
    constructor seen : Lambda.Term -> Item [terms=built]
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
    expect weight() == 13
"""
)


def test_two_spellings_are_two_items_as_built():
    """The redex ``(λx:o. x) c`` and its reduct ``c`` hold weights 2 and 3.
    They are two items, and ``twice`` pairs each with itself: 2 * 2 + 3 * 3
    = 13. One item of weight 5 would give 25. Mutation caught: identifying
    terms the equation equates under ``built``."""
    assert _outcomes(COUNTED) == {"two spellings of one term": "passed"}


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
            "item constructor 'typed': `terms` is one of built",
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
