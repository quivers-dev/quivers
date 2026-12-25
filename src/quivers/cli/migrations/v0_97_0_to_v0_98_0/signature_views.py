"""A deduction signature may take a view's laws.

A view on the ``extends`` line of a deduction signature was refused at
v0.97.0, which asked for it on the line of the deduction. It is now a part of
the signature, and every deduction that extends the signature is taken modulo
its laws. A view named by a deduction keeps its spelling and its laws, so the
hop has nothing to rewrite.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

FEATURE = Feature(
    name="signature_views",
    probes=(
        IdentityProbe(
            name="a-view-of-a-deduction",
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
    rule finish : join(a, b) |- done

define found(goal : D.Item) : Bool !{} =
    let facts = D.weighted_cons(D.join(D.b, D.a), true, D.weighted_nil)
    let result <- D.Certificate.search(facts, goal, 100, 1000)
    case result
        D.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "either order" =
    expect found(D.done) == true

test "another item" =
    expect found(D.join(D.a, D.a)) == false
""",
        ),
    ),
)
