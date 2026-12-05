"""Keep prepare available as a name outside the new experiment clause."""

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword


FEATURE = Feature(
    name="experiment_preparation",
    probes=(
        IdentityProbe(
            name="prepare-as-a-computation-and-parameter",
            source=b"""define prepare(prepare : Real) : Real !{} =
    return prepare

experiment current
    program prepare
    fix prepare = 2.0
    infer sample
    seed 1
""",
        ),
    ),
    keywords=(Keyword(word="prepare", policy="contextual"),),
)


__all__: list[str] = []
