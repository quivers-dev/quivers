"""Preserve released computations and experiments when adding let clauses."""

from quivers.cli.migrations._features import Feature, IdentityProbe


FEATURE = Feature(
    name="experiment_bindings",
    probes=(
        IdentityProbe(
            name="computation-bindings-and-literal-experiment",
            source=b"""define predict(raw : Real) : Real !{} =
    let x = raw + 1.0
    return x

experiment current
    program predict
    fix raw = 2.0
    infer sample
    seed 1
""",
        ),
    ),
)

__all__: list[str] = []
