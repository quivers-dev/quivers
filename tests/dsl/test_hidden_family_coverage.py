"""A case over a family a module hides is exhaustive only with a catch-all.

Generic code reads the items of a deduction through a signature that names
some of their constructors. The items' family is hidden: its values
include those built by constructors no client can name, so a case covers
it exactly when a wildcard or variable arm, at the top or under a known
constructor, reaches those values. The same family is an abstract axis,
which no client can enumerate.
"""

from __future__ import annotations

import pytest

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

GRAMMAR = """import std.grammar.ccg as C
import std.semiring

object Word : FinSet 4

deduction signature English
    extends C.Application
    atoms NP

deduction Grammar[W = std.semiring.Counting] : Word -> Word [start=S, depth=4]
    extends English
    atoms kim, sleeps
    lexicon
        "Kim" : NP = kim
        "sleeps" : Bwd(S, NP) = sleeps

"""


def _reader(arms: str, scrutinee: str = "item", parameters: str = "item : D.Item") -> str:
    return (
        GRAMMAR
        + f"define read(module D : Deduction extends English, {parameters}) : Bool !{{}} =\n"
        + f"    case {scrutinee}\n"
        + arms
        + "\ntest \"generic code reads the items of a grammar\" =\n"
        + "    expect read(Grammar, "
        + ("Grammar.span(0, 2, Grammar.S)" if scrutinee == "item" else "(Grammar.span(0, 2, Grammar.S), true)")
        + ")\n"
    )


TOP_WILDCARD = (
    "        D.span(i, j, D.S) =>\n            return true\n"
    "        _ =>\n            return false\n"
)
TOP_VARIABLE = (
    "        D.span(i, j, D.S) =>\n            return true\n"
    "        other =>\n            return false\n"
)
NO_CATCH_ALL = "        D.span(i, j, D.S) =>\n            return true\n"
PAIR_WILDCARD_AT_DEPTH = (
    "        (D.span(i, j, D.S), true) =>\n            return true\n"
    "        (_, true) =>\n            return false\n"
    "        (_, false) =>\n            return false\n"
)
PAIR_NO_CATCH_ALL = (
    "        (D.span(i, j, D.S), true) =>\n            return true\n"
    "        (_, false) =>\n            return false\n"
)


@pytest.mark.parametrize("arms", [TOP_WILDCARD, TOP_VARIABLE])
def test_a_catch_all_arm_covers_the_constructors_no_client_names(arms: str) -> None:
    loads(_reader(arms))


def test_a_case_without_a_catch_all_is_refused_naming_the_hidden_family() -> None:
    with pytest.raises(QiecDiagnosticError) as refused:
        loads(_reader(NO_CATCH_ALL))
    assert refused.value.code == "qiec-coverage"
    message = str(refused.value)
    assert "case is not exhaustive" in message
    assert ": D.Item, " in message
    assert "are abstract here" in message
    assert "main.read#" not in message
    assert "add a wildcard or variable arm" in message


def test_a_wildcard_under_a_known_constructor_covers_the_inner_hidden_family() -> None:
    loads(
        _reader(
            PAIR_WILDCARD_AT_DEPTH,
            scrutinee="pair",
            parameters="pair : D.Item * Bool",
        )
    )


def test_a_hidden_family_at_depth_without_a_catch_all_is_refused() -> None:
    with pytest.raises(QiecDiagnosticError) as refused:
        loads(_reader(PAIR_NO_CATCH_ALL, scrutinee="pair", parameters="pair : D.Item * Bool"))
    message = str(refused.value)
    assert ": D.Item, " in message
    assert "are abstract here" in message
    assert "main.read#" not in message
    assert "add a wildcard or variable arm" in message


def test_a_hidden_family_is_an_abstract_axis() -> None:
    """Selecting ``Side`` past ``D.Item`` is an axis-order refusal, so ``D.Item`` is an abstract axis."""
    with pytest.raises(QiecDiagnosticError, match="after passing") as caught:
        loads(
            GRAMMAR
            + "index Side = Left | Right\n\n"
            + "define pick(module D : Deduction extends English, "
            + "t : Real[D.Item, Side]) : Real[D.Item] !{} =\n"
            + "    return for d : D.Item. sum over s : Side. t[s, d]\n"
        )
    assert caught.value.code == "qiec-axis"
    assert caught.value.message == (
        "the index selects the axis Side of this tensor's axes [D.Item, Side] after "
        "passing D.Item, which may be the same type once modules are supplied for a "
        "functor's parameters, and would then be selected instead; write the indices "
        "in the order of the tensor's axes"
    )
