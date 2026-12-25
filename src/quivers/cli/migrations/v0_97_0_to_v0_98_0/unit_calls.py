"""``unit()`` calls a computation of that name wherever a call may stand.

``unit`` is the value of type ``Unit``. A file may also declare a computation
``unit``, which v0.97.0 called where a step binds a call and refused inside an
expression. Both released forms keep their meaning, so the hop has nothing to
rewrite.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

FEATURE = Feature(
    name="unit_calls",
    probes=(
        IdentityProbe(
            name="the-value-and-the-computation",
            source=b"""define unit() : Int !{} =
    return 7

define value() : Int !{} =
    let u : Unit = unit
    return 3

define called() : Int !{} =
    let u <- unit()
    return u

test "the value" =
    expect value() == 3 exactly

test "the computation" =
    expect called() == 7 exactly
""",
        ),
    ),
)
