"""``map`` and ``logsumexp_over`` of a function value apply at any extent.

``map(xs, f)`` with ``f`` a named computation, a ``where``-local or a lambda
is one checked traversal of ``f`` over the leading axis of ``xs``, at a
literal extent, a static binder or an extent the data fix, in a program
let as in a computation body. Released source could apply a function value
only at a literal extent, where the traversal computes what the expanded
applications did, so it migrates unchanged; a function that performs an
effect is refused, naming ``traverse``, as it was. No name is added.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

LITERAL_MAPS = b"""define half(e : Real) : Real !{} =
    return e / 2.0

define rate(e : Real, left : Real, right : Real) : Real !{} =
    return e * left + right

define rates_literal() : Real[Fin 2, Fin 2] !{} =
    let characters = [[0.0, 1.0], [3.0, 4.0]]
    return map(characters - 1.0, row -> map(row, e -> rate(e, 2.0, 5.0)))

define halves_literal() : Real[Fin 3] !{} =
    return map([2.0, 4.0, 6.0], half)
"""

FEATURE = Feature(
    name="function_value_maps",
    probes=(
        IdentityProbe(
            name="literal-extent-maps",
            source=LITERAL_MAPS,
            reshaped=(
                "a map of a function value at a literal extent is one checked "
                "traversal, computing what the released expansion computed"
            ),
        ),
    ),
)
