"""Walking one declaration reads only the names inside it.

A functor whose parameter is bounded by a deduction signature declared in
the same module reads that signature's declaration when it is checked. The
walk of that one declaration reads the names inside it alone, so it does not
evaluate a module the rest of the region names, such as an application of
the functor itself, which would read as a recursion.
"""

from __future__ import annotations

import pytest

from quivers.dsl.modules import ModuleError, interpret_source

SOURCE = """import std.semiring

object Domain : FinSet 1

deduction signature S
    atoms a, b, c
    rule start : |- a
    rule next : a |- b

deduction A[W = std.semiring.Boolean] : Domain -> Domain
    extends S

module Proves(K : Deduction[W = std.semiring.Boolean] extends S)
    export define proves() : Bool !{} =
        let r <- K.Certificate.search(K.weighted_nil, K.b, 10, 100)
        case r
            K.WitnessResult.Proved(p) =>
                return true
            _ =>
                return false

module PA = Proves(A)

test "a functor over a deduction bound, applied beside the bound" =
    expect PA.proves()
"""


def test_a_functor_applied_beside_its_bound_is_not_a_recursion() -> None:
    """Mutation caught: a walk of the bound's declaration that reads the
    whole region evaluates ``PA`` while ``PA`` is being evaluated, and the
    program is refused as ``PA -> Proves -> PA``. The refusal that remains is
    of the application itself, at its argument."""
    with pytest.raises(ModuleError) as raised:
        interpret_source(SOURCE)
    assert raised.value.code == "module-application"
    assert "'A' is a deduction, not a module" in str(raised.value)
