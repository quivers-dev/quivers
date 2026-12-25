"""A functor application is a module argument of a call.

A computation with module parameters takes, for each, a module
expression: a module's name, or a functor applied to module arguments,
nested to any depth (``run(Recorded(L), ...)``). At v0.97.0 a module
argument was a name only, so released source applied the functor in a
named module (``module M = F(L)``) and passed the name. That form keeps
its text and its tree, and an applicative application at the same
arguments is the same module whether it is named or written inline, so
the call means what it did; the probe pins it.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

FEATURE = Feature(
    name="module_application_arguments",
    probes=(
        IdentityProbe(
            name="named-application-passed-by-name",
            source=b"""signature Rate
    define rate() : Real !{}

module Base : Rate
    export define rate() : Real !{} =
        return 1.0

module Twice(L : Rate) : Rate
    export define rate() : Real !{} =
        let r <- L.rate()
        return 2.0 * r

module Doubled = Twice(Base)

define read(module R : Rate) : Real !{} =
    R.rate()

define value() : Real !{} =
    read(Doubled)
""",
        ),
    ),
)
