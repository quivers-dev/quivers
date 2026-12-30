"""Static families extend the choice of extents and terms in a relation."""

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

_RELEASED = b"""relation r [algebra=markov]
    input Sigma
    output Sigma
    state s[k : 0..3]
    for k : 0..2
        arc s[k] -> s[k + 1] [labels=(a, a), weight=w]
"""

FEATURE = Feature(
    name="relations",
    probes=(IdentityProbe(name="literal-range-and-offset", source=_RELEASED),),
)
