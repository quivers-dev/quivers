"""Preserve identifiers named ``support`` in the released grammar.

Only ``support(`` in a relation recipe introduces a support operation.
As a relation operand before a comma or closing parenthesis, or as the
name of a computation, ``support`` keeps its released spelling and tree.
"""

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword

FEATURE = Feature(
    name="positive_support",
    keywords=(Keyword(word="support", policy="contextual"),),
    probes=(
        IdentityProbe(
            name="relation-named-support",
            source=b"""relation both = union(support, support)
relation star = closure(support)
""",
        ),
        IdentityProbe(
            name="computation-named-support",
            source=b"""define support(x : Real) : Real !{} =
    return x

define use(x : Real) : Real !{} =
    return support(x)
""",
        ),
    ),
)

__all__: list[str] = []
