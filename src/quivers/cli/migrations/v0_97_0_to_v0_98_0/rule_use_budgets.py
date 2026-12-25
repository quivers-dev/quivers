"""A rule may bound its uses on a branch of a derivation.

``#[uses = budget]`` on a rule names a budget its applications spend, and the
deduction's certificate queries take one more argument for each budget.
v0.97.0 refused the option by name. A deduction without budgets has the
queries it had, so the hop has nothing to rewrite.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

FEATURE = Feature(
    name="rule_use_budgets",
    probes=(
        IdentityProbe(
            name="a-search-without-budgets",
            source=b"""import std.semiring

object Domain : FinSet 1

deduction D[W = std.semiring.Boolean] : Domain -> Domain
    atoms need, pair, copies, done
    rule copy : need(X) |- pair(X, X)
    rule stop : pair(copies, copies) |- done

define found(goal : D.Item) : Bool !{} =
    let facts = D.weighted_cons(D.need(D.copies), true, D.weighted_nil)
    let result <- D.Certificate.search(facts, goal, 100, 1000)
    case result
        D.WitnessResult.Proved(_) =>
            return true
        _ =>
            return false

test "copied once" =
    expect found(D.done) == true

test "not given" =
    expect found(D.need(D.done)) == false
""",
        ),
    ),
)
