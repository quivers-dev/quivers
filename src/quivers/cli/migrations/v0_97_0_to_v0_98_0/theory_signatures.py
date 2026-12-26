"""A theory states a signature, and a model is a module that matches it.

v0.97.0 refused a theory where a signature is named, a view whose codomain
is a signature, and a member named below a model. Each now has a meaning,
and none changes what accepted source meant: a theory and the signature
beside it that repeats its laws, a view between theories, a model whose
operations code calls by the computations that interpret them, and a
reduct keep their text and their trees. The probe pins them.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

FEATURE = Feature(
    name="theory_signatures",
    probes=(
        IdentityProbe(
            name="theories-views-and-models-beside-signatures",
            source=b"""theory Swap
    sorts Site
    operations
        exchange : Site -> Site
    equations
        restore : exchange(exchange(y)) = y

theory Renamed = Swap renaming (exchange => turn)

view turned : Swap -> Renamed
    Site => Site
    exchange => turn

signature Turning
    family Site : Type
    define turn(x : Site) : Site !{}
    equations
        restore : turn(turn(y)) = y

module Flip : Turning
    export family Site : Type = Bool
    export define turn(x : Site) : Site !{} =
        return x == false

define flip(x : Bool) : Bool !{} =
    return x == false

model Flipped of Renamed
    Site = Bool
    turn = flip

model Exchanged = reduct Flipped along turned

define twice(x : Bool) : Bool !{} =
    let once <- flip(x)
    flip(once)
""",
        ),
    ),
)
