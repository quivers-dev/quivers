"""Refusals of patterns that compute, and of slots that cannot hold a value.

A rule's patterns name values by constructors, variables, literals and a
variable plus a numeral; they do not compute. A pattern that sums two
variables, applies a computation, or writes something other than a string
in a string slot is refused where the rule is written, naming what it
writes as written. An item slot holds `Int`, `String` or a declared family,
and a function type is refused with the reason: a function has no
decidable equality.
"""

import pytest

from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.meta import expand_meta
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.testing.runner import check_module

HEADER = """import std.semiring

object Point : FinSet 1
"""

SUM = """
deduction Sums[W = std.semiring.Boolean] : Point -> Point
    constructor number : Int -> Item
    constructor total : Int -> Item
    rule start : number(I) |- total(I)
    rule add : total(I), number(J) |- total(I + J)
"""

STRING_SUM = """
deduction Yield[W = std.semiring.Boolean] : Point -> Point
    atoms ok, d, v
    constructor said : String * Item -> Item
    rule merge : said(S, v), said(T, d) |- said(S + T, ok)
"""

CALL = """
family Pattern : Type deriving (Eq)
    constructor Slot : Int -> Pattern
    constructor Fork : Pattern * Pattern -> Pattern

define rewrite_with(target : Pattern, structure : Pattern) : Pattern !{} =
    return structure

deduction Postulated[W = std.semiring.Boolean] : Point -> Point
    constructor node : Pattern -> Item
    constructor postulate : Pattern * Pattern -> Item
    constructor rewrite : Pattern * Pattern -> Item
    rule apply_postulate : postulate(P, Q), node(T) |- rewrite(T, rewrite_with(Q, T))
"""

FUNCTION = """
deduction Licensed[W = std.semiring.Boolean] : Point -> Point
    atoms S, NP, Bwd
    constructor span : Int * Int * Item -> Item
    constructor permit : (String -> Bool !{}) -> Item
    rule backward : permit(P), span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X)
"""


def _load(source: str) -> None:
    """Check a module.

    Parameters
    ----------
    source : str
        The module.
    """
    flat = interpret_source(source, loader=MappingLoader({}))
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    check_module(expansion.module, "main.qvr")


@pytest.mark.parametrize(
    ("deduction", "location", "message"),
    (
        (SUM, ":9:4:", "`I + J` is written in a pattern, which names values"),
        (STRING_SUM, ":8:4:", "`S + T` is written where a string is expected; a"),
        (CALL, ":16:4:", "'rewrite_with' is a computation, applied where a Pattern"),
        (FUNCTION, ":8:4:", "an item cannot hold `String -> Bool !{}`"),
    ),
    ids=("integer-sum", "string-sum", "computation", "function"),
)
def test_a_pattern_that_computes_is_refused_where_it_is_written(
    deduction: str, location: str, message: str
):
    with pytest.raises(QiecDiagnosticError) as refusal:
        _load(HEADER + deduction)
    assert location in str(refusal.value)
    assert message in str(refusal.value)
