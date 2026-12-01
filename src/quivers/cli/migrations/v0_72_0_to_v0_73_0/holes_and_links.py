"""Mixin linking: ``hole``, ``link``, and ``share`` statements.

The release adds three top-level statements: ``hole P : S`` declares the
module path ``P`` a hole of the package with signature ``S``, ``link P = M``
fills it with module ``M``, and ``share x with y`` ties the sample sites and
learnable parameters at path ``x`` to those at ``y``. Sample sites and
learnable parameters of an imported or instantiated module are addressed by
module-qualified paths, which changes no source form: a v0.72.0 file is one
root module, whose sites keep their names.

Hop kind: identity. Each rule is new and reachable only from a statement
start (``hole``, ``link``, ``share``); ``with`` and ``=`` inside them are
existing tokens. No v0.72.0 form changes its parse or its meaning.

Probe: each word used as an ordinary name in the places v0.72.0 admits one
(a computation and its parameters, pure and monadic ``let`` binders, calls,
a deduction's atoms and lexical logical forms, a program and its binders, an
effect's operations and its instances, morphisms and a morphism ``define``,
and an exported name) parses at v0.72.0 and at HEAD to identical trees, and
the hop leaves the file unchanged. tree-sitter extracts keywords from the
``identifier`` word rule only in parse states where the keyword can occur,
and no v0.72.0 statement starts with an identifier, so a name spelled like
one of these words is still read as a name.

Keywords: ``hole``, ``link``, ``share``, all contextual; ``keyword_collisions.py``
reports zero corpus hits for each (logs/mixins/keywords-<word>.txt).

Cuts: none.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword

_COMPUTATION = b"""define link(hole : Real, share : Real) : Real !{} =
    let total = hole * share
    let link_total <- link(total, share)
    return link_total + 1.0
"""

_DEDUCTION = b"""object Term : FinSet 4

deduction Linked : Term -> Term [semiring=Boolean, start=S, depth=3]
    atoms S, NP, hole, link, share
    rule app : span(I, K, NP), span(K, J, S) |- span(I, J, S)
    lexicon
        "every" : NP = hole
        "some" : NP = link
        "runs" : S = share
"""

_PROGRAM = b"""object Item : FinSet 3
object Score : Real 1

program share(link : Real) : Item -> Score
    let hole <- sample Normal(loc=link, scale=1.0)
    let share = hole * 2.0
    return share

export share
"""

_EFFECTS = b"""effect Probe
    hole : Unit -> Bool
    link : Bool -> Unit

instance share : Probe
"""

_MORPHISMS = b"""object A : FinSet 2
object B : FinSet 3

morphism hole : A -> B
morphism link : B -> A

define share = hole >> link
export link
"""

FEATURE = Feature(
    name="holes_and_links",
    probes=(
        IdentityProbe(name="computation-names", source=_COMPUTATION),
        IdentityProbe(name="deduction-atoms", source=_DEDUCTION),
        IdentityProbe(name="program-names", source=_PROGRAM),
        IdentityProbe(name="effect-names", source=_EFFECTS),
        IdentityProbe(name="morphism-names", source=_MORPHISMS),
    ),
    keywords=tuple(
        Keyword(word=word, policy="contextual") for word in ("hole", "link", "share")
    ),
)
"""The identity contribution of mixin linking to the release hop."""

__all__: list[str] = []
