"""A test in a functor's body runs at each application of the functor.

A ``test`` or ``property`` was declared at the top level of a file only,
and v0.97.0 refused one in the body of a module or a signature. The body of
a module with parameters now declares one too, and each application of the
module gives it a result. Released source states such a law at the top
level, over the application; that form keeps its text, its tree and its one
result, and the probe pins it.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

FEATURE = Feature(
    name="functor_tests",
    probes=(
        IdentityProbe(
            name="test-of-an-application-at-the-top-level",
            source=b"""signature Rate
    define rate() : Int !{}

module Base : Rate
    export define rate() : Int !{} =
        return 1

module Twice(L : Rate) : Rate
    export define rate() : Int !{} =
        let r <- L.rate()
        return 2 * r

module Doubled = Twice(Base)

test "a doubled rate" =
    expect Doubled.rate() == 2

property "a rate is its own" [cases=4, seed=1] forall (b : Bool) =
    expect Doubled.rate() == Doubled.rate()
""",
        ),
    ),
)
