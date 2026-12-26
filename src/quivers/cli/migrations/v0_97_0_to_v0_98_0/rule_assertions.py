"""A deduction may state an obligation of its rules.

``static assert condition(rules)`` in the body of a deduction or of a
deduction signature reads the composed rules as data. At v0.97.0 the form did
not parse there. An atom named ``rules`` keeps its meaning, and so does a
``static assert`` at the top of a file, so the hop has nothing to rewrite. The
meta library's new declarations are those of `meta_library_names`.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

FEATURE = Feature(
    name="rule_assertions",
    probes=(
        IdentityProbe(
            name="an-atom-named-rules",
            source=b"""import std.semiring

object Domain : FinSet 1

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    atoms rules, keeps, done
    rule finish : keeps(rules) |- done

define found(goal : D.Item) : Bool !{} =
    let facts = D.weighted_cons(D.keeps(D.rules), true, D.weighted_nil)
    let result <- D.Certificate.search(facts, goal, 100, 1000)
    case result
        D.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "the atom" =
    expect found(D.done) == true
""",
        ),
    ),
)
