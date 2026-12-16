"""The GroupLaplace family and the proximal and simulation-based estimators.

The release registers one distribution family, ``GroupLaplace``, and four
experiment methods, ``proximal_map``, ``abc``, ``abc_smc`` and
``synthetic_likelihood``. None is a keyword: a family name is an identifier
the compiler resolves against the family registry at a draw, and a method
name is an identifier ``infer`` resolves against the method registry, so the
grammar is unchanged and every released file parses identically. What
changes is resolution: at v0.89.0 a draw from ``GroupLaplace(...)`` and an
``infer`` of any of the four methods were refused as unknown, so no released
source that compiled uses them, and the release changes the meaning of no
such source.

The keyword collision probe over the corpus and the fenced documentation
blocks finds none of the five spellings used as a name. A user definition
spelled like a family resolves as it does for every existing family. The
probes below parse identically at both revisions: computations, parameters
and locals spelled like the new names, and an experiment whose method name
is one of them.
"""

from quivers.cli.migrations._features import Feature, IdentityProbe

FEATURE = Feature(
    name="proximal_and_simulation_estimators",
    probes=(
        IdentityProbe(
            name="names-spelled-like-the-new-family-and-methods",
            source=b"""define GroupLaplace(abc : Real) : Real !{} =
    let abc_smc = abc
    return abc_smc

define proximal_map(synthetic_likelihood : Real) : Real !{} =
    let z <- GroupLaplace(synthetic_likelihood)
    return z
""",
        ),
        IdentityProbe(
            name="experiment-inferring-by-a-new-method-name",
            source=b"""object Row : FinSet _
object Out : Real 1
program fit(y : Real[Fin Row]) : Row -> Out
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- Normal(loc=mu, scale=1.0)
    report ybar = mean(y)
    return y
export fit

experiment simulated
    program fit
    infer abc_smc(summary = "ybar", particles = 200)
    seed 1
""",
        ),
    ),
)

__all__: list[str] = []
