"""A deduction's items have a fold with the cases of a signature it extends.

``D.Item.fold.S`` has a case for each constructor ``S`` fixes and one for
every other item, at a deduction and at a parameter ``K`` bounded by ``S``.
v0.97.0 had no computation of the name, so no released file holds a call of
one, and one written now has the tree v0.97.0 gave it.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

FEATURE = Feature(
    name="signature_folds",
    probes=(
        IdentityProbe(
            name="fold-with-a-signature-s-cases",
            source=b"""import std.semiring

object Domain : FinSet 1

deduction signature Core deriving (Fold)
    atoms a, pair
    rule left : pair(a, a) |- a

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    extends Core
    atoms extra
    rule more : a |- extra

define size(module K : Deduction[W = std.semiring.Boolean] extends Core, g : K.Item) : Int !{} =
    K.Item.fold.Core[Int](one, sum, none, g)
where
    define one(u : Unit) : Int !{} =
        return 1
    define sum(x : Int, y : Int) : Int !{} =
        return x + y
    define none(i : K.Item) : Int !{} =
        return 0

test "sizes" =
    expect size(D, D.pair(D.a, D.pair(D.a, D.extra))) == 2
""",
        ),
    ),
)
