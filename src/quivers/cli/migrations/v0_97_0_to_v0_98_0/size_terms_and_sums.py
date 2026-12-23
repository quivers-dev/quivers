"""Sum types, infix size arithmetic, and the atomic extent of ``Fin``.

The grammar gains forms and drops none that released source wrote. A type
may be a sum ``A + B`` of finite types, in every type position and as an
arity entry, with ``*`` binding tighter than ``+`` and both tighter than
``->``. An index term may be written with infix ``+`` and ``*`` and
parentheses, ``n + 1`` for ``nat_add(n, 1)``. A constructor pattern and a
case-function branch may name a constructor by position, ``inj[1](p)``,
and an application with static arguments may take named arguments,
``reindex_axis[Fin 6](x, axis=0)``. At v0.97.0 each of these was a syntax
error, since no type position held ``+`` and index terms had no infix
operator, so no released file writes them.

The extent of ``Fin`` is atomic: a literal, a name, an application, a
shape or a parenthesized term, so that ``Fin (n + 1)`` has ``n + 1``
positions while ``Fin n + Fin m`` is a sum of two types. Every released
extent was one of the first four, the index terms of v0.97.0 having no
infix operator, so each keeps its tree; the probe pins them. A product
type outside an arity, such as the parameter of a function type, keeps
its tree as well.
"""

from quivers.cli.migrations._features import Feature, IdentityProbe

FEATURE = Feature(
    name="size_terms_and_sums",
    probes=(
        IdentityProbe(
            name="fin-extents",
            source=b"""define first[k : Nat, n : Nat](ts : Real[Fin nat_add(k, 1), Fin n, Fin 3]) : Real !{} =
    return ts[0, 0, 0]
""",
        ),
        IdentityProbe(
            name="product-parameter-of-a-function-type",
            source=b"""define apply[n : Nat](f : Real * Real[Fin n] -> Real[Fin n] !{}, t : Real, x : Real[Fin n]) : Real[Fin n] !{} =
    return f(t, x)
""",
        ),
    ),
)

__all__: list[str] = []
