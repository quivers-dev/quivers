"""The connected-components builtin and the cluster and resampling modules.

The release adds no grammar rule. A call such as
``connected_components(mask, source, target)`` parses at both revisions as
a call in value position, which at v0.89.0 named no builtin and was refused
by the checked lowering: the release gives a meaning only to source that
did not check. The standard library gains ``std.clusters`` (cluster mass,
extent, and threshold-free cluster enhancement over a graph) and
``std.resampling`` (finite groups of sign flips, permutations, permutations
within blocks, and cyclic shifts), which an ``import`` names and which add
no syntax.

Builtin names resolve after every name the source binds, so a computation,
parameter, local binding or lambda parameter named ``connected_components``
keeps its meaning. The word stays an identifier everywhere, so it is a
contextual keyword, and the probes below parse identically at both
revisions. The keyword collision probe over the corpus and the fenced
documentation blocks finds the word nowhere outside ``std.clusters``.
"""

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword

FEATURE = Feature(
    name="connected_components",
    keywords=(Keyword(word="connected_components", policy="contextual"),),
    probes=(
        IdentityProbe(
            name="computation-named-connected-components",
            source=b"""define connected_components(x : Real) : Real !{} =
    return 2.0 * x

define use(x : Real) : Real !{} =
    let a <- connected_components(x)
    return a
""",
        ),
        IdentityProbe(
            name="parameter-named-connected-components",
            source=b"""define use(connected_components : Real[Fin 3]) : Real !{} =
    return sum(connected_components)
""",
        ),
        IdentityProbe(
            name="connected-components-call",
            source=b"""define labels(mask : Bool[Fin 4], source : Int[Fin 3], target : Int[Fin 3]) : Int[Fin 4] !{} =
    return connected_components(mask, source, target)
""",
        ),
        IdentityProbe(
            name="cluster-and-resampling-imports",
            source=b"""import std.clusters
import std.resampling
open std.clusters

define heaviest(t : Real[Fin 4], source : Int[Fin 3], target : Int[Fin 3]) : Real !{} =
    let m <- max_cluster_mass[4, 3](t, 2.0, source, target)
    return m
""",
        ),
    ),
)

__all__: list[str] = []
