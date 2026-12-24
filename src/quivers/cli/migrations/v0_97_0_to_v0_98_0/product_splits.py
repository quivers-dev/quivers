"""A product axis splits into its first factor and the rest.

``unflatten`` splits an axis over a product of three or more types into
its first factor and the product of the rest, splits a product of ``Fin``
types into positional axes, and takes a literal factor such as
``inner=2``. Each form was refused at v0.97.0, which split only a
positional axis by ``inner`` or ``outer`` and a named product of two
types, so no released file writes one. A positional axis split by its
inner extent keeps its meaning, as the probe shows; a split of a flattened
pair of positional axes is the flatten row's, whose rewrite makes the
operand positional again.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

FEATURE = Feature(
    name="product_splits",
    probes=(
        IdentityProbe(
            name="positional-split",
            source=b"""define split[n : Nat, m : Nat](y : Real[Fin nat_mul(n, m)]) : Real[Fin n, Fin m] !{} =
    return unflatten(y, inner=m)

define run() : Real[Fin 2, Fin 3] !{} =
    split([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

test "a positional axis splits into rows of its inner extent" [numbers=float64] =
    expect run() == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]] within 1e-12
""",
        ),
    ),
)
