"""A hidden family is named however many values the case misses before it.

The refusal of a non-exhaustive case lists at most three missed values, but
it names every hidden family whose unnamed values reach no branch, from all
the missed values, including those past the three it lists. Here the first
three missed values leave the record component unmatched, so no hidden
family is read in them; the families appear only in the values after them.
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
READER = (
    GRAMMAR
    + "define read(module D : Deduction extends English, "
    + "t : Bool * Bool * Bool * {flag : Bool, item : D.Item}) : Bool !{} =\n"
    + "    case t\n"
    + "        (true, true, true, {flag = true, item = D.span(i, j, D.S)}) =>\n"
    + "            return true\n"
)


def test_hidden_families_past_the_listed_values_are_named() -> None:
    with pytest.raises(QiecDiagnosticError) as refused:
        loads(READER)
    assert refused.value.code == "qiec-coverage"
    assert refused.value.message == (
        "case is not exhaustive: D.Item, the type of slot 1 of D.span are abstract "
        "here, so a value built by a constructor no client can name reaches no "
        "branch; add a wildcard or variable arm (no branch matches "
        "(false, _, _, _), (true, false, _, _), (true, true, false, _))"
    )
