"""A signature's ``family T : Type`` item is matched by an enumerated object.

A family item without parameters asks for a type, any type. An enumerated
object is one, the type of its symbols, so it matches the item as a
family does; an object that is not a type of values (a space, a
``FinSet n`` object) is refused at the match. At v0.97.0 only a family
matched the item, so released source matched it with a variant family,
which keeps its text, its tree and its meaning; the probe pins it.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

FEATURE = Feature(
    name="family_item_objects",
    probes=(
        IdentityProbe(
            name="variant-family-matches-the-item",
            source=b"""signature Joined
    family Component : Type
    define rest() : Real[Component] !{}

module Plain : Joined
    export family Component : Type = <x : Unit, y : Unit, z : Unit>
    export define rest() : Real[Component] !{} =
        return for k : Component. 1.0

module Count(J : Joined)
    export define total() : Real !{} =
        let r <- J.rest()
        return sum(r)

module Counted = Count(Plain)

define total() : Real !{} =
    Counted.total()
""",
        ),
    ),
)
