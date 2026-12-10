"""Keep released relation recipes intact while recipes nest as operands.

The working grammar lets a recipe operand be another recipe
(``concatenate(closure(concatenate(go, pieces)), halt)``). A released
operand is always a relation name, which parses to the same identifier
node; an operand spelled like a recipe operation (a relation named
``trim``) is read as a name before ``,`` or ``)`` and as a nested recipe
only before ``(``, which no released source writes there.
"""

from quivers.cli.migrations._features import Feature, IdentityProbe

FEATURE = Feature(
    name="nested_relation_recipes",
    probes=(
        IdentityProbe(
            name="released-recipes-over-names",
            source=b"""relation chain = compose(first, second)
relation star = closure(chain)
relation joined = join(chain, star, 1, 0, keep_shared=true)
relation picked = project(joined, (0, 1))
""",
        ),
        IdentityProbe(
            name="relations-named-like-recipes-as-operands",
            source=b"""relation both = union(trim, closure)
relation through = compose(invert, project)
relation star = closure(join)
""",
        ),
    ),
)

__all__: list[str] = []
