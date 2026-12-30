"""Local names in the computations a rule calls, beside equal module names.

A computation a rule calls is lowered before the deduction's own members
exist, together with every computation it reaches. A name that a parameter,
a step, a pattern or a function binds reaches none, though the program may
define a computation of that name which asks the deduction itself. Each
source below gives a rule's condition such a local name, ``found``, and
defines a computation ``found`` that runs the deduction's search.
"""

from __future__ import annotations

import pytest

from quivers.dsl import parse
from quivers.dsl.ast_nodes.qiec import QiecComputationDecl
from quivers.dsl.qiec_lowering import written_callees
from tests.dsl.deductions.test_constructors_in_rules import _outcomes

FUNCTOR = """import std.semiring

object Domain : FinSet 1

signature Limit
    define limit() : Int !{}

family Pair : Type
    constructor Both : Int, Int -> Pair

module Search(K : Limit)
    deduction D[W = std.semiring.Boolean] : Domain -> Domain [start=got]
        constructor have : Int -> Item
        constructor got : Int -> Item
        rule grow : have(N) |- got(N) when small(N)

    define apply(f : (Int) -> Int !{}, n : Int) : Int !{} =
        f(n)

    define raised(n : Int) : Int !{} =
        return n + 0

CONDITION
    export define prove(n : Int) : Bool !{} =
        let facts = D.weighted_cons(D.have(n), true, D.weighted_nil)
        let result <- D.Certificate.search(facts, D.got(n), 10, 100, D.SearchOrder.Earliest)
        case result
            D.WitnessResult.Proved(_) =>
                return true
            _ =>
                return false

module Three : Limit
    export define limit() : Int !{} =
        return 3

module S = Search(Three)

define found(n : Int) : Bool !{} =
    S.prove(n)

test "admitted" =
    expect found(2)

test "barred" =
    expect not found(3)
"""

#: Ways a condition binds ``found``; each computes whether ``n < 3``.
CONDITIONS = {
    "a-step": """
    define small(n : Int) : Bool !{} =
        let found <- K.limit()
        return n < found
""",
    "a-pure-step": """
    define small(n : Int) : Bool !{} =
        let found = n + 1
        let k <- K.limit()
        return found <= k
""",
    "a-parameter": """
    define small(found : Int) : Bool !{} =
        let k <- K.limit()
        return found < k
""",
    "a-case-pattern": """
    define small(n : Int) : Bool !{} =
        let k <- K.limit()
        case Both(n, k)
            Both(found, m) if found < m =>
                return found < m
            _ =>
                return false
""",
    "a-binding-pattern": """
    define small(n : Int) : Bool !{} =
        let k <- K.limit()
        let (found, m) = (n, k)
        return found < m
""",
    "a-called-parameter": """
    define small(n : Int) : Bool !{} =
        let k <- K.limit()
        let m <- through(raised, n)
        return m < k

    define through(found : (Int) -> Int !{}, n : Int) : Int !{} =
        found(n)
""",
    "a-parameter-a-local-definition-reads": """
    define small(found : Int) : Bool !{} =
        below()
    where
        define below() : Bool !{} =
            let k <- K.limit()
            return found < k
""",
}


@pytest.mark.parametrize("condition", CONDITIONS)
def test_a_local_name_reaches_no_computation(condition: str) -> None:
    """The deduction loads and its condition reads the local value."""
    source = FUNCTOR.replace("CONDITION", CONDITIONS[condition])
    assert _outcomes(source) == {"admitted": "passed", "barred": "passed"}


CALLS = {
    "a-callee": ("    f(n)", {"f"}),
    "a-computation-as-a-value": ("    apply(f, n)", {"apply", "f"}),
    "before-its-binding": (
        "    let f <- f(n)\n    return f",
        {"f"},
    ),
    "outside-the-branch-that-binds-it": (
        "    case n\n        0 =>\n            f(n)\n        f =>\n            return f",
        {"f"},
    ),
    "a-function-parameter": ("    return f -> f + g", {"g"}),
    "a-tabulated-index": ("    return for f : Fin 3. g[f]", {"g"}),
    "a-reduced-index": ("    return sum over f : Fin 3. g[f]", {"g"}),
    "a-factor-index": ("    return factor f : FinSet 3 in g[f]", {"g"}),
    "a-first-class-case": ("    return case { left(f) => f, right(g) => f }", {"f"}),
    "a-field-of-a-binding": ("    let f = g\n    return f.left", {"g"}),
    "after-its-binding": ("    let f = 1\n    return f + n", set()),
}


@pytest.mark.parametrize("body", CALLS)
def test_the_free_names_of_a_computation_are_what_it_may_call(body: str) -> None:
    """A name counts exactly where no binding of it is in scope."""
    text, expected = CALLS[body]
    (declaration,) = (
        item
        for item in parse(f"define main(n : Int) : Int !{{}} =\n{text}\n").statements
        if isinstance(item, QiecComputationDecl)
    )
    assert written_callees(declaration) == expected
