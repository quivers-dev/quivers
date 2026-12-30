"""Weights and bounds of an observation with a clause extend those of its rows."""

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

_HEADER = b"""object N : FinSet 2
object C : FinSet 3
object T : FinSet 1
object R : Real 1

"""

FEATURE = Feature(
    name="entry_weights",
    probes=(
        IdentityProbe(
            name="a-weight-for-each-row",
            source=_HEADER
            + b"""program p(w : Real[Fin N], y : Real[Fin N, Fin C]) : T -> R
    observe y : N <- Normal(loc=0.0, scale=1.0) [over=C, weights=w]
    let r = sum(y)
    return r

export p
""",
        ),
        IdentityProbe(
            name="a-bound-on-each-row",
            source=_HEADER
            + b"""program p(y : Real[Fin N]) : T -> R
    observe y : N <- Normal(loc=0.0, scale=1.0) [trunc_lower=0.0]
    let r = sum(y)
    return r

export p
""",
        ),
    ),
)
