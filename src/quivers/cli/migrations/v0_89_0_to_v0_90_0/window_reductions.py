"""The ordered window builtin adds a contextual name with an identity hop.

The grammar keeps the name an identifier. Existing lexical bindings and
module computations take precedence over the builtin, including a locally
bound function used in value position and a computation invoked with ``<-``.
"""

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword

FEATURE = Feature(
    name="window_reductions",
    keywords=(Keyword(word="ordered_window_sum", policy="contextual"),),
    probes=(
        IdentityProbe(
            name="computation-named-like-window-builtin",
            source=b"""define ordered_window_sum(value : Real) : Real !{} =
    return value * 2.0

define use(value : Real) : Real !{} =
    let doubled <- ordered_window_sum(value)
    return doubled
""",
        ),
        IdentityProbe(
            name="local-function-named-like-window-builtin",
            source=b"""define use(value : Real) : Real !{} =
    let ordered_window_sum = item -> item * 2.0
    return ordered_window_sum(value)
""",
        ),
    ),
)

__all__: list[str] = []
