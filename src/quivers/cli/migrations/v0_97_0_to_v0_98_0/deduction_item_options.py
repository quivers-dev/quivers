"""Options on a deduction's item constructor.

The grammar extends one rule and drops nothing. An item constructor may
close with a bracketed option block, ``constructor check : Lambda.Term ->
Item [terms=built]``, which at v0.97.0 was a syntax error. A released item
constructor has no option block, parses to the same tree at both
revisions and keeps its meaning, as the probe shows, whatever its slot
holds: a position, an item, or a value such as a string. The option
words stand only inside the brackets, so no released identifier becomes
a keyword, and the hop has nothing to rewrite.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

_RELEASED = b"""import std.semiring

object Domain : FinSet 1

deduction Checked[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms need, done
    constructor leaf : String -> Item
    constructor at : Int -> Item
    constructor wrap : Item -> Item
"""


FEATURE = Feature(
    name="deduction_item_options",
    probes=(
        IdentityProbe(name="item-constructors-without-options", source=_RELEASED),
    ),
)
