"""Keep released relation declarations, enumerated objects, and options intact.

The working grammar extends relation declarations (named states, schemata,
symbolic labels, indexed and constant weights, table sources), enumerated
objects (quoted symbols), and option values (parenthesized tuples). Every
released form parses to the same tree: the optional header parts are hidden
rules, the widened positions are inline choices whose released alternative
is unchanged, and the new keywords ``state``, ``entries``, and ``arcs`` are
keywords only where a relation entry starts, so a released identifier
spelled like one keeps its meaning.
"""

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword

FEATURE = Feature(
    name="relation_declarations",
    probes=(
        IdentityProbe(
            name="released-relation-with-interleaved-entries",
            source=b"""object Letters : {a, b}

relation lex [algebra=markov, states=2]
    input Letters
    output Letters
    arc 0 -> 1 [labels=(0, eps), weight=emit]
    initial 0 [weight=one]
    final 1 [weight=one]
    arc 1 -> 1 [labels=(eps, 1), weight=loop]
""",
        ),
        IdentityProbe(
            name="state-entries-and-arcs-as-names",
            source=b"""define step(state : Real, entries : Real, arcs : Real) : Real !{} =
    let total = state + entries + arcs
    return total
""",
        ),
        IdentityProbe(
            name="released-options",
            source=b"""object Letters : {a, b}

define pick(x : Real) : Real !{} =
    return x
""",
        ),
    ),
    keywords=(
        Keyword(word="state", policy="contextual"),
        Keyword(word="entries", policy="contextual"),
        Keyword(word="arcs", policy="contextual"),
    ),
)

__all__: list[str] = []
