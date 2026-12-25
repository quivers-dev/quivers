"""A rule's item may compute the number, string or value it holds.

An argument of a conclusion's item may be a difference, a sum of more than a
variable and a numeral, a negative numeral, or a call of a pure computation:
``total(I - J)``, ``total(I + J - 1)``, ``said(S + "s")``. v0.97.0 refused
each: a difference did not parse, and a sum of two names was read as a
coproduct of categories, which no pattern of a rule covered. The one form it
accepted, a variable plus a numeral, keeps its spelling and its reading, so
the hop has nothing to rewrite.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

FEATURE = Feature(
    name="item_arithmetic",
    probes=(
        IdentityProbe(
            name="a-position-plus-a-numeral",
            source=b"""import std.semiring

object Domain : FinSet 1

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    atoms at, more, done
    rule step : at(I), more(I) |- at(I + 1)
    rule stop : at(3) |- done

define found(goal : D.Item) : Bool !{} =
    let facts = D.weighted_cons(D.at(1), true, D.weighted_cons(D.more(1), true, D.weighted_cons(D.more(2), true, D.weighted_nil)))
    let result <- D.Certificate.search(facts, goal, 100, 1000)
    case result
        D.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "two steps" =
    expect found(D.done) == true

test "no third step" =
    expect found(D.at(4)) == false
""",
        ),
    ),
)
