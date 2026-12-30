"""The new terminal patterns leave a program's ordinary steps intact."""

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

_RELEASED = b"""program p : A -> B
    let x <- sample f
    return x
"""

FEATURE = Feature(
    name="program_patterns",
    probes=(IdentityProbe(name="sample-and-return", source=_RELEASED),),
)
