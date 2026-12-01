"""Equations on syntax declarations: an ``equations`` block and ``~>``.

A ``syntax`` body may contain an ``equations`` block of second-order
equations ``name : lhs = rhs`` and oriented rules ``name : lhs ~> rhs``,
with an optional ``assume terminating`` line and an option block.

Hop kind: identity. The block is a new alternative of the declaration
body and starts with the word ``equations``, which a released signature
body never contains (the ``binding_arities`` feature respells released
signatures ``syntax``); ``~>`` is a new token, and no released rule accepts ``~``
followed by ``>``.

Probe: ``equations``, ``assume``, and ``terminating`` used as names (a
computation, its parameters and locals, deduction atoms, a program and its
bindings) parse at v0.72.0 and at HEAD to identical trees, and the hop
leaves them unchanged. tree-sitter extracts these keywords from the
``identifier`` word rule only where the equations block can start or
continue, so a name spelled like one is still a name.

Keywords: ``equations``, ``assume``, ``terminating``, all contextual;
``keyword_collisions.py`` reports no corpus hits for any of them
(logs/object-languages/keywords-*.txt).

Cuts: none.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword

_COMPUTATION = b"""define equations(assume : Real, terminating : Real) : Real !{} =
    let total = assume + terminating
    return total
"""

_DEDUCTION = b"""object Term : FinSet 4

deduction Words : Term -> Term [semiring=Boolean, start=S, depth=2]
    atoms S, NP, equations, assume, terminating
    rule app : span(I, K, NP), span(K, J, S) |- span(I, J, S)
    lexicon
        "x" : NP = equations
        "y" : S = assume
"""

FEATURE = Feature(
    name="equations",
    probes=(
        IdentityProbe(name="computation", source=_COMPUTATION),
        IdentityProbe(name="deduction", source=_DEDUCTION),
    ),
    keywords=(
        Keyword(word="equations", policy="contextual"),
        Keyword(word="assume", policy="contextual"),
        Keyword(word="terminating", policy="contextual"),
    ),
)

__all__: list[str] = []
