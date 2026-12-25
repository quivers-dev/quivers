"""A program's domain and codomain may be a type at its arguments.

``program p[R : Nat](x : Real) : Line -> Weights[R, 3]`` names the type
``Weights`` at a size of the program and a number. A released header names
objects only, and keeps its spelling and its meaning, as the probe shows,
its options included: a bracket holding ``key=value`` entries is an option
block at both revisions.

A bare flag in that bracket, ``program p : A -> B [flag]``, parsed as an
option and is now the type ``B`` at the argument ``flag``. v0.97.0 has no
program option that is a flag, so it refused every such program.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

FEATURE = Feature(
    name="program_header_types",
    probes=(
        IdentityProbe(
            name="released-program-header",
            source=b"""object Row : FinSet 2
object Out : Real 1

program fit(x : Real) : Row * Row -> Out [effects = [Sample]]
    let y <- sample Normal(loc=x, scale=1.0)
    return y

program again(x : Real) : Row -> Out
    let y <- sample Normal(loc=x, scale=1.0)
    return y
""",
        ),
    ),
)
