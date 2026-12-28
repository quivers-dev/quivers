"""A site annotated with a real space extends the sites over finite objects."""

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

FEATURE = Feature(
    name="coordinate_sites",
    probes=(
        IdentityProbe(
            name="a-site-over-an-object",
            source=b"""object N : FinSet 3
object T : FinSet 1
object R : Real 1

program p(m : Real[Fin N]) : T -> R
    let x : N <- sample Normal(loc=m, scale=1.0)
    let r = sum(x)
    return r

export p
""",
        ),
    ),
)
