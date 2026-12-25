"""Distributions as signature items, and records as draw arguments.

A signature may state a distribution by its header, with the headers of the
members it needs in an indented block, and a draw's argument may be a
record, ``Flip(p={bias = 0.25})``. v0.97.0 has neither form: there a
``distribution`` without a member body is a syntax error wherever it stands,
and so is a brace in an argument list. Both are extensions, so every
declaration and draw v0.97.0 parses keeps its tree and its meaning. The
probe holds a signature that states a distribution in full, a declaration
whose body starts after a blank line, and draws with a name, a number, a
list, and a nested distribution as arguments. No word becomes a keyword,
and the hop has nothing to rewrite.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

_RELEASED = b"""object Row : FinSet 3

distribution Flat(loc : Real) : Real

    define log_density(y : Real) : Real !{} =
        return 0.0 - (y - loc) * (y - loc)

signature Scored
    distribution Unit(loc : Real) : Real
        define log_density(y : Real) : Real !{} =
            return 0.0 - (y - loc) * (y - loc)

program score(y : Real[Fin Row], x : Real) : Row -> Row
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- Flat(loc=mu)
    observe x <- Mixture([0.5, 0.5], [Normal(loc=mu, scale=1.0), Normal(loc=0.0, scale=2.0)])
    return y

export score
"""


FEATURE = Feature(
    name="distribution_items",
    probes=(IdentityProbe(name="full-distributions-and-draws", source=_RELEASED),),
)
"""The hop keeps every declaration and draw, since both new forms are additions."""
