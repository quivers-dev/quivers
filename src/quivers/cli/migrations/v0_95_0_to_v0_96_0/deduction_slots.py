"""Item slots that hold data and strings, and rules that match them.

The grammar gains two alternatives and drops nothing. An item constructor's
slot may be written with a first-order data type (``Formula``,
``F.Formula``) or ``String`` beside ``Int`` and ``Item``, and an argument of
an applied term in a rule may be a string literal (``Atom("p")``). At
v0.95.0 both were syntax errors, so no released file writes either, and
the ``Int`` and ``Item`` slots and every released rule argument parse to
the same tree at both revisions, as the probes below show.

Two checks of released forms are relaxed, each of a form the released
checker refused, so no released source that checked changes meaning: a
rule may conclude a variable no premise binds (a schematic rule, searched
by unification), and a query or interpretation of a deduction without a
lexicon (``goals``, ``closure``, an ``interpret`` over its certificates)
is generated. A rule argument that spells a data constructor names that
constructor only in a slot the data inference types; such a slot exists
only in a deduction that declares a data-typed slot, which did not parse
at v0.95.0.
"""

from quivers.cli.migrations._features import Feature, IdentityProbe

FEATURE = Feature(
    name="deduction_slots",
    probes=(
        IdentityProbe(
            name="position-and-item-slots",
            source=b"""import std.semiring

object Token : FinSet 2

deduction G[W = std.semiring.Boolean] : Token -> Token [start=done]
    atoms done, a
    constructor at : Int * Item -> Item
    constructor pair : Item * Item -> Item
    rule step : at(I, pair(a, X)) |- at(I, X)
    rule finish : at(0, a) |- done
""",
        ),
        IdentityProbe(
            name="implicit-terms-with-numerals",
            source=b"""import std.semiring

object Domain : FinSet 1

deduction G[W = std.semiring.Boolean] : Domain -> Domain [start=done]
    atoms need, done
    rule close : need(comp(1, F, G)) |- done
""",
        ),
    ),
)

__all__: list[str] = []
