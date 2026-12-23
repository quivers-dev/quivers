"""A number at a ``Type`` binder is refused: a number is a size.

A literal static argument filling a binder of kind ``Type`` is refused
with the advice to write ``Fin 3``. The grammar is unchanged. At v0.97.0
the same source parsed with the same tree and was refused as well: the
kind check reported "index literal 3 fills the 'A' binder, which takes a
type or an effect" for a family argument, a computation's static argument
and an effect's argument, and a literal tensor axis was refused with "a
positional axis of 3 positions is written `Fin 3`". No released program
that loads writes one, so the hop has nothing to rewrite; the probe pins
the shared tree.
"""

from quivers.cli.migrations._features import Feature, IdentityProbe

FEATURE = Feature(
    name="type_binder_literals",
    probes=(
        IdentityProbe(
            name="literal-at-a-type-binder",
            source=b"""family Box[A : Type] : Type
    constructor Wrap : A -> Box[A]

define f(x : Box[3]) : Int !{} =
    return 0
""",
        ),
    ),
)

__all__: list[str] = []
