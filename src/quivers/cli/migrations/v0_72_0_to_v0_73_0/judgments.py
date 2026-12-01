"""Moded ``judgment`` declarations.

A new top-level declaration ``judgment J(a : S in, b : T out, ...)`` with
``rule`` lines in the deduction rule form over second-order terms, and
context arguments ``ctx : Context[T] in`` extended by ``(ctx, x : A)``.

Hop kind: identity. The declaration starts with the word ``judgment``; a
mode is the keyword ``in`` (already reserved) or ``out`` after an
argument's sort.

Probe: ``judgment`` and ``out`` used as names where released source uses
them (a program named ``judgment`` and its ``export``, a ``let out``
binding, and both as computation parameters and deduction atoms) parse at
v0.72.0 and at HEAD to identical trees, and the hop leaves them unchanged.
Both words are keywords only in the states where a judgment declaration or
an argument mode can start, so these names are still names.

Keywords: ``judgment`` (2 corpus hits, both in
docs/examples/source/referent_judgments.qvr, a program name and its
export) and ``out`` (6 hits, ``let out`` bindings in the transformer
example and the declarations guide); both contextual, per
logs/object-languages/keywords-judgment.txt and keywords-out.txt.

Cuts: none.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword

_PROGRAM = b"""object Question : FinSet 2
object Probability : Real 1

program judgment(rate : Real) : Question -> Probability
    let out = rate * 2.0
    observe truth <- Bernoulli(probs=0.5)
    return out

export judgment
"""

_COMPUTATION = b"""define scaled(judgment : Real, out : Real) : Real !{} =
    let total = judgment * out
    return total
"""

_DEDUCTION = b"""object Term : FinSet 4

deduction Modes : Term -> Term [semiring=Boolean, start=S, depth=2]
    atoms S, NP, judgment, out
    rule app : span(I, K, NP), span(K, J, S) |- span(I, J, S)
    lexicon
        "a" : NP = judgment
        "b" : S = out
"""

FEATURE = Feature(
    name="judgments",
    probes=(
        IdentityProbe(name="program_named_judgment", source=_PROGRAM),
        IdentityProbe(name="computation", source=_COMPUTATION),
        IdentityProbe(name="deduction", source=_DEDUCTION),
    ),
    keywords=(
        Keyword(word="judgment", policy="contextual"),
        Keyword(word="out", policy="contextual"),
    ),
)

__all__: list[str] = []
