"""Keep released experiment data clauses and the word ``dependency`` intact.

``data NAME <- dependency "DATUM"`` adds a second alternative to the
``experiment_data`` rule. The released alternative, a string path with an
optional content pin, keeps its fields, so every released data clause parses
to the same tree and binds the same file. ``dependency`` is a keyword only
after ``<-`` in a data clause, where no released source can write an
identifier, so a released name spelled ``dependency`` (a data parameter, a
local, a definition) still lexes as an identifier.
"""

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword


FEATURE = Feature(
    name="experiment_data_dependencies",
    probes=(
        IdentityProbe(
            name="pinned-and-unpinned-file-data",
            source=b"""experiment fit_counts
    program M.model
    data counts <- "counts.json" @blake3:9f2c00ab
    data responses <- "responses.csv"
    infer sample
""",
        ),
        IdentityProbe(
            name="dependency-as-a-name",
            source=b"""define dependency(seed : Int) : Int !{} =
    let dependency = seed
    return dependency

experiment fit_dependency
    program M.model
    data dependency <- "dependency.json" @blake3:00ff
    infer sample
""",
        ),
    ),
    keywords=(Keyword(word="dependency", policy="contextual"),),
)

__all__: list[str] = []
