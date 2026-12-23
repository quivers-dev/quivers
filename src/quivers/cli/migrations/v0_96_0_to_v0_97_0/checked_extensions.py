"""Checks that accept more released forms, each with its released meaning.

The grammar is unchanged, and two checks of released forms are relaxed.

``int(v)`` of a value of a finite type (an enumerated object, an index
sort, a closed family, or a product, record or variant of finite types) is
its position on the type's axis, the position at which ``xs[v]`` reads a
tensor over the type, and ``int`` of an ``Int`` is that integer, in exact
numbers too. The numeric and truth conversions are unchanged, so where the
released conversion accepted a value the working one gives the integer it
gave; only a value it refused gains a position.

A ``property`` variable may have a closed record type, its values
generated, enumerated and shrunk field by field. At v0.96.0 a record type
had no generated values, so a property quantifying over one was refused;
the variables of every other type range over the values they did.

No released source that checked changes meaning. A search of the
repository's released ``.qvr`` files found 16 calls of ``int`` in 7 files,
each in a file that checked at v0.96.0, and the repository corpus, its
fenced documentation blocks and test sources, and the package workspaces
have no property over a record. The probes pin ``int`` of a real and of an
integer, and a property over the finite and enumerated supports the
released checker generated.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

FEATURE = Feature(
    name="checked_extensions",
    probes=(
        IdentityProbe(
            name="numeric-conversions",
            source=b"""define floor_of(x : Real, n : Int) : Int !{} =
    let whole = int(x)
    return whole + int(n)
""",
        ),
        IdentityProbe(
            name="property-over-finite-supports",
            source=b"""define both(a : Bool, b : Bool) : Bool !{} =
    if a then
        return b
    else
        return false

property "conjunction commutes" forall (x : Bool, y : Bool, n : Int in [0, 1]) =
    expect both(x, y) == both(y, x)
""",
        ),
    ),
)
