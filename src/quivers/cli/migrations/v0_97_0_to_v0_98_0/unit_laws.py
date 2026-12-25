"""A view may take the unit laws of an operation.

v0.97.0 refused a view whose theory has an equation with a variable as a
side, so no released deduction is taken modulo a unit law. Such an equation
that makes a constant a unit of a binary operation is now a structural law.
The laws v0.97.0 accepted, with an operation on both sides, keep their
meaning, so the hop has nothing to rewrite.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

FEATURE = Feature(
    name="unit_laws",
    probes=(
        IdentityProbe(
            name="a-law-with-operations-on-both-sides",
            source=b"""import std.semiring

object Domain : FinSet 1

theory Commutative
    sorts S
    operations
        join : S, S -> S
    equations
        comm : join(x, y) = join(y, x)

deduction signature Core
    atoms join, a, b, done

view swapped : Commutative -> Core
    S => Item
    join(x, y) => join(x, y)

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    extends Core, swapped
    rule finish : join(join(a, b), X) |- done

define found(goal : D.Item) : Bool !{} =
    let facts = D.weighted_cons(D.join(D.b, D.join(D.b, D.a)), true, D.weighted_nil)
    let result <- D.Certificate.search(facts, goal, 100, 1000)
    case result
        D.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "inside another" =
    expect found(D.done) == true
""",
        ),
    ),
)
