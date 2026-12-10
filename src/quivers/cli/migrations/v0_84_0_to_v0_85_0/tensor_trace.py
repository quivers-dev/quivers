"""Preserve matrix traces while giving them a checked elaboration.

The released evaluator sums the main diagonal of a rank-two tensor. The
checked trace lowers to gathers of those same entries and a sum, so the
method keeps its spelling and the value of every numeric matrix trace.
"""

from quivers.cli.migrations._features import Feature, IdentityProbe

FEATURE = Feature(
    name="tensor_trace",
    probes=(
        IdentityProbe(
            name="main-diagonal-of-a-rectangular-matrix",
            source=b"""object Input : FinSet 1
object Out : Real 1
export program scalar(matrix : Real[Fin 2, Fin 3]) : Input -> Out
    let total = matrix.trace()
    return total
""",
        ),
    ),
)

__all__: list[str] = []
