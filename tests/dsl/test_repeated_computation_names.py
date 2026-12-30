"""Two computations of one name, refused where the second one is written."""

from __future__ import annotations

import pytest

from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from tests.dsl.deductions.test_constructors_in_rules import _outcomes

PLAIN = """define f(n : Int) : Int !{} =
    return n
"""

LOCAL = """define f(n : Int) : Int !{} =
    g(n)
where
    define g(k : Int) : Int !{} =
        return k
"""

OTHER_LOCAL = LOCAL.replace("g(", "h(")

PAIRS = {
    "plain": (PLAIN, PLAIN),
    "first-with-a-local-definition": (LOCAL, PLAIN),
    "second-with-a-local-definition": (PLAIN, LOCAL),
    "different-local-definitions": (LOCAL, OTHER_LOCAL),
}

FUNCTOR = """signature Empty
    define zero() : Int !{}

module M(A : Empty)
BODY
module Zero : Empty
    export define zero() : Int !{} =
        return 0

module N = M(Zero)
"""


def _indented(text: str) -> str:
    """The text as the body of a module."""
    return "".join(f"    {line}\n" if line else "\n" for line in text.splitlines())


@pytest.mark.parametrize("pair", PAIRS)
@pytest.mark.parametrize("place", ["file", "functor"])
def test_a_repeated_computation_is_refused_at_the_second(place: str, pair: str) -> None:
    """The diagnostic names the computation and the second declaration's line."""
    first, second = PAIRS[pair]
    source = f"{first}\n{second}"
    line = len(first.splitlines()) + 2
    if place == "functor":
        source = FUNCTOR.replace("BODY", _indented(source))
        line += FUNCTOR[: FUNCTOR.index("BODY")].count("\n")
    with pytest.raises(QiecDiagnosticError) as caught:
        _outcomes(source)
    assert caught.value.code == "qiec-duplicate"
    assert "duplicate computation" in str(caught.value)
    assert caught.value.line == line
