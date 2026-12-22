"""An interpretation of a lexical span deduction folds its span proofs.

The grammar is unchanged. The working compiler folds an ``interpret``
declaration over one of two kinds of proof. A deduction with a lexicon
whose one judgment is the span, Boolean or weighted, has indexed span
proofs, and its interpretation takes one clause per rule and ``axiom
span``, as at v0.96.0. Any other deduction's interpretation folds its
finite certificates, with ``axiom fact`` and, for a deduction with a
lexicon, ``axiom lexical``.

The test deciding between them is the one v0.96.0 applied to every
interpretation: a lexicon, and the span as the only judgment. At v0.96.0 an
interpretation of a deduction failing it was refused ("proof types require
a lexical span deduction"), so every released interpretation that checked
is of a lexical span deduction, which still folds its span proofs, its
clauses read as they were, under any semiring. The certificate fold is an
extension to deductions whose interpretations did not check. The feature's
tests check that a Boolean lexical span deduction's interpretation is the
fold over its span proofs, indexed by span and category, and that ``axiom
lexical`` is no clause of it. The probe pins such a released
interpretation. A search of the repository corpus, its fenced
documentation blocks and test sources found 15 released ``axiom span``
clauses in 10 files, and the package workspaces 2; each names the span
axiom, which only a lexical span deduction has, so the hop rewrites
nothing.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

BOOLEAN_SPAN_INTERPRETATION = b"""import std.semiring

object Token : FinSet 2

deduction Mix[W = std.semiring.Boolean] : Token -> Token [start=S]
    atoms span, A, D, S, lex
    rule first : span(I, K, A, lex), span(K, J, D, lex) |- span(I, J, S, lex)
    lexicon
        "x" : A = lex
        "y" : D = lex

interpret evidence : Mix -> Bool
    rule first = both
    axiom span = is_x

define is_x(word : String) : Bool !{} =
    return word == "x"

define both(left : Bool, right : Bool) : Bool !{} =
    return left && right
"""
"""A released interpretation of a Boolean lexical span deduction."""

FEATURE = Feature(
    name="lexical_interpretations",
    probes=(
        IdentityProbe(
            name="boolean-span-interpretation", source=BOOLEAN_SPAN_INTERPRETATION
        ),
    ),
)
