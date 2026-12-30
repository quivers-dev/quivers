"""A judgment's search is bounded by its input or by the budget it states."""

import re

import pytest

from quivers.dsl import loads
from quivers.qiec.elimination import first_order_module
from quivers.qiec.entries import HostValue, invoke_entry
from quivers.qiec.module import QiecModule
from quivers.qiec.serialization import dumps, loads as deserialize

SYNTAX = """syntax Lambda
    sorts
        Term : object
        Type : object
    constructors
        Star : Term
        App : Term, Term -> Term
        Lam : (x : Term).Term -> Term
        O : Type
        Arr : Type, Type -> Type

"""

TYPING = """judgment Ty(ctx : Context[Type] in, t : Term in, ty : Type out)
    rule star : |- Ty(ctx, Star, O)
    rule var : lookup(ctx, i, A) |- Ty(ctx, Term.var(i), A)
    rule lam : Ty((ctx, x : A), M[x], B) |- Ty(ctx, Lam(x. M[x]), Arr(A, B))
    rule app : Ty(ctx, F, Arr(A, B)), Ty(ctx, N, A) |- Ty(ctx, App(F, N), B)
"""

# Values: a redex is contracted, so the argument of `Val` need not shrink.
CONTRACTION = """judgment Val(t : Term in, v : Term out){budget}
    rule star : |- Val(Star, Star)
    rule beta : Val(M[N], V) |- Val(App(Lam(x. M[x]), N), V)
"""

VALUE = """
define value(t : Lambda.Term) : String !{} =
    let r <- Val.infer(t)
    case r
        Ok(Star) =>
            return "Star"
        Ok(_) =>
            return "another"
        Err(failure) =>
            Val.Failure.show(failure)
"""


def _compile(source: str) -> QiecModule:
    """The checked module of a source.

    Parameters
    ----------
    source : str
        The source.

    Returns
    -------
    QiecModule
        The module.
    """
    module = loads(source).qiec
    assert module is not None
    return module


def _contraction(budget: int | None) -> str:
    """The contraction rules over the syntax, with a budget.

    Parameters
    ----------
    budget : int or None
        The budget, or none stated.

    Returns
    -------
    str
        The source.
    """
    return SYNTAX + CONTRACTION.replace(
        "{budget}", "" if budget is None else f" [budget={budget}]"
    )


IDENTITY: HostValue = {"Lam": ({"var": (0,)},)}


def test_a_term_of_ten_thousand_applications_is_typed():
    """The identity applied ten thousand times to `Star` is a base value.

    The program builds the term, so its depth is the judgment's alone.
    """
    module = _compile(
        SYNTAX
        + TYPING
        + """
define applied(n : Int, t : Lambda.Term) : Lambda.Term !{} =
    if n == 0 then
        return t
    else
        applied(n - 1, App(Lam(Lambda.Term.var(0)), t))

define typed(n : Int) : Bool !{} =
    let t <- applied(n, Star)
    Ty.check(t, O)

define mistyped(n : Int) : Bool !{} =
    let t <- applied(n, App(Star, Star))
    Ty.check(t, O)
"""
    )
    assert bool(invoke_entry(module, "typed", (10_000,)).value)
    assert not bool(invoke_entry(module, "mistyped", (10_000,)).value)


def test_an_exhausted_budget_is_an_error_value():
    """`I (I Star)` has height three: two contractions, then the value."""
    redex: HostValue = {"App": (IDENTITY, {"Star": ()})}
    twice: HostValue = {"App": (IDENTITY, redex)}
    omega: HostValue = {"Lam": ({"App": ({"var": (0,)}, {"var": (0,)})},)}
    looping: HostValue = {"App": (omega, omega)}
    compiled = _compile(_contraction(3) + VALUE)
    lowered = deserialize(dumps(first_order_module(compiled)))
    assert isinstance(lowered, QiecModule)
    for module in (compiled, lowered):
        assert invoke_entry(module, "value", (redex,)).value == "Star"
        assert invoke_entry(module, "value", (twice,)).value == "Star"
        for term in ({"App": (IDENTITY, twice)}, looping):
            assert (
                invoke_entry(module, "value", (term,)).value
                == "no derivation of Val within its budget of height 3"
            )


def test_a_query_without_a_bound_is_refused_with_its_loop():
    """The declaration alone is accepted, and a call of it is not."""
    _compile(_contraction(None))
    with pytest.raises(ValueError) as refused:
        _compile(_contraction(None) + VALUE)
    message = str(refused.value)
    assert "no input becomes smaller along the premises Val -> Val" in message
    assert "`budget`" in message


def test_a_check_that_could_end_at_a_budget_is_refused():
    """A Bool cannot say that the search stopped."""
    with pytest.raises(ValueError, match="cannot say that a search ended"):
        _compile(
            _contraction(3)
            + "\ndefine is_value() : Bool !{} =\n    Val.check(Star, Star)\n"
        )


@pytest.mark.parametrize(
    "option", ["budget=0", "budget=1.5", "budget=many", "budget", "budget=1, budget=2"]
)
def test_a_budget_is_one_positive_integer(option: str):
    """Every other spelling is refused at the option."""
    source = _contraction(1).replace("budget=1", option)
    with pytest.raises(ValueError, match="budget is one positive integer"):
        _compile(source)


LEXICON = """
object Word : FinSet 3

deduction G : Word -> Word [start=S, depth=2]
    atoms S, NP, Star
    rule app : span(I, K, NP), span(K, J, S) |- span(I, J, S)
    lexicon
        "c" : NP = Star
"""


def test_a_lexicon_is_not_checked_by_a_search_without_a_bound():
    """The refusal is the judgment's, and one typing suffices with a budget."""
    typing = TYPING + "    rule conv : Ty(ctx, t, A) |- Ty(ctx, t, A)\n"
    checked = SYNTAX + typing.replace("out)\n", "out) [{}lexicon=G]\n") + LEXICON
    loads(checked.format("budget=9, "))
    with pytest.raises(ValueError, match=re.escape("premises Ty -> Ty")) as refused:
        loads(checked.format(""))
    line = checked.splitlines().index(
        "judgment Ty(ctx : Context[Type] in, t : Term in, ty : Type out) [{}lexicon=G]"
    )
    assert getattr(refused.value, "line") == line + 1
