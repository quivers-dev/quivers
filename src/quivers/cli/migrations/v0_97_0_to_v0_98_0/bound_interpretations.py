"""An interpretation names a functor's deduction parameter.

``interpret n : K -> T`` over ``K : Deduction[W = I] extends S`` is checked at
the functor and gives each application the interpretation of its argument.
v0.97.0 refused the parameter, so no released file holds one, and one written
now has the tree v0.97.0 gave it. An interpretation over a deduction keeps
its text and its values.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

FEATURE = Feature(
    name="bound_interpretations",
    probes=(
        IdentityProbe(
            name="interpretation-over-a-deduction-parameter",
            source=b"""import std.semiring

object Domain : FinSet 1

deduction signature Core
    atoms a, b, c
    rule start : |- a
    rule next : a |- b

deduction Longer[W = std.semiring.Boolean] : Domain -> Domain
    extends Core
    rule more : b |- c

module Sizes(K : Deduction[W = std.semiring.Boolean] extends Core)
    interpret size : K -> Int
        rule start = one
        rule next = grown
        rule more = grown
        axiom fact = one

    define one() : Int !{} =
        return 1

    define grown(n : Int) : Int !{} =
        return n + 1

    export define measure(goal : K.Item) : Int !{} =
        let result <- K.Certificate.search(K.weighted_nil, goal, 10, 100)
        case result
            K.WitnessResult.Proved(proof) =>
                size(proof)
            _ =>
                return 0

module Applied = Sizes(Longer)

test "measured" =
    expect Applied.measure(Longer.c) == 3
""",
        ),
        IdentityProbe(
            name="interpretation-over-a-deduction",
            source=b"""import std.semiring

object Domain : FinSet 1

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    atoms a, b
    rule start : |- a
    rule next : a |- b

interpret size : D -> Int
    rule start = one
    rule next = grown
    axiom fact = one

define one() : Int !{} =
    return 1

define grown(n : Int) : Int !{} =
    return n + 1

define measure(goal : D.Item) : Int !{} =
    let result <- D.Certificate.search(D.weighted_nil, goal, 10, 100)
    case result
        D.WitnessResult.Proved(proof) =>
            size(proof)
        _ =>
            return 0

test "measured" =
    expect measure(D.b) == 2
""",
        ),
    ),
)
