"""A functor takes a deduction where its parameter is a deduction bound.

``module F(K : Deduction extends S)`` is a functor over the deductions that
extend ``S``, checked at its parameter and applied to a deduction by name.
v0.97.0 refused the parameter at its declaration, so no released file holds
such a functor, and one written now has the tree v0.97.0 gave it. A functor
over a module signature and its applications keep their text and meaning.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

FEATURE = Feature(
    name="deduction_functors",
    probes=(
        IdentityProbe(
            name="functor-over-a-deduction-bound",
            source=b"""import std.semiring

object Domain : FinSet 1

deduction signature Core
    atoms a, b
    rule start : |- a

deduction Plain[W = std.semiring.Boolean] : Domain -> Domain
    extends Core

module Proves(K : Deduction[W = std.semiring.Boolean] extends Core)
    export define proves(goal : K.Item) : Bool !{} =
        let result <- K.Certificate.search(K.weighted_nil, goal, 10, 100)
        case result
            K.WitnessResult.Proved(proof) =>
                return true
            _ =>
                return false

module Applied = Proves(Plain)

test "applied" =
    expect Applied.proves(Plain.a)
""",
        ),
        IdentityProbe(
            name="functor-over-a-module",
            source=b"""signature Sized
    define size(n : Int) : Int !{}

module Halves : Sized
    export define size(n : Int) : Int !{} =
        return n / 2

module Twice(K : Sized)
    export define size(n : Int) : Int !{} =
        let once <- K.size(n)
        return once + once

module Applied = Twice(Halves)

test "applied" =
    expect Applied.size(7) == 6
""",
        ),
    ),
)
