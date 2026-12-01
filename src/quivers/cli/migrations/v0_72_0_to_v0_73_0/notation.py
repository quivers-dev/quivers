"""Scoped notation, mixfix operators, and typed quotation.

The release adds three forms. ``notation N for Sig`` declares mixfix
productions over a binding signature (a ``_declaration``, so ``export`` may
precede it); ``open notation N`` activates notations for the rest of a
module (a top-level statement); and ``[| ... |]`` quotes a term in the
active notations, in a value position (``_let_atom``) or a case pattern
(``_qiec_pattern_atom``), with ``$x`` and ``$(e)`` antiquotations inside.

Hop kind: identity. ``notation`` starts a statement, where no v0.72.0
statement starts with an identifier; ``open notation`` starts with ``open``,
which v0.72.0 does not have; and a quotation starts with the token ``[|``,
which no v0.72.0 form contains: every ``[`` of v0.72.0 (static arguments,
list literals, indexing, option blocks, pragmas) is followed by an argument,
an index, an option key, or ``]``, never by ``|``. tree-sitter's lexer takes
the longest token valid in each parse state, so ``[`` followed by any other
character still lexes as ``[``. No v0.72.0 form changes its parse or its
meaning.

Probe: ``notation`` used as an ordinary name (a computation, its parameters,
``let`` binders, calls; an effect, its operations and instances; a
morphism and a ``define``; deduction atoms and lexical forms; a name after
``export``) parses at v0.72.0 and at HEAD to identical trees and is left
unchanged; ``export notation`` keeps its tree because ``notation`` is one of
the declaration words ``export_decl`` reads as a name. Every v0.72.0 use of
``[`` next to ``|``-free brackets (static arguments, list literals,
indexing, option blocks, pragmas, effect rows) keeps its tree. The corpus
and the fenced doc blocks contain no ``[|``.

Keywords: ``notation`` (contextual; ``keyword_collisions.py`` reports no
corpus hit). ``for`` was already a keyword of ``handler`` declarations.

Cuts: none.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword

_COMPUTATION = b"""define notation(open : Real, quotation : Real) : Real !{} =
    let notation = open * quotation
    let result <- notation(notation, open)
    return result

export notation
"""

_EFFECTS = b"""effect Notation
    notation : Unit -> Bool

instance notation : Notation
"""

_MORPHISMS = b"""object A : FinSet 2
object B : FinSet 3

morphism notation : A -> B

define open = notation
"""

_DEDUCTION = b"""object Term : FinSet 4

deduction G : Term -> Term [semiring=Boolean, start=S, depth=3]
    atoms S, NP, notation
    rule app : span(I, K, NP), span(K, J, S) |- span(I, J, S)
    lexicon
        "notation" : NP = notation #[learnable]
"""

_BRACKETS = b"""index Nat = Z | S(Nat)

family Vec[A : Type](n : Nat) : Type
    constructor Nil : Vec[A](Z)
    constructor Cons[m : Nat] : A * Vec[A](m) -> Vec[A](S(m))

define same[A : Type](x : A) : A !{} =
    return x

define use(x : Int) : Int !{} =
    let y <- same[Int](x)
    return y

define pick(xs : Real, i : Int) : Real !{} =
    let ys = [xs, xs]
    return ys[i]

object Item : FinSet 3
object Resp : Real 1

morphism mu : Item -> Resp ~ Normal(0.0, 1.0)

program fit(idx : Int) : Item -> Resp
    let z <- sample mu
    observe r : Resp <- Normal(loc=z, scale=1.0) [via=idx]
    return r

export fit
"""

FEATURE = Feature(
    name="notation",
    probes=(
        IdentityProbe(name="computation-names", source=_COMPUTATION),
        IdentityProbe(name="effect-names", source=_EFFECTS),
        IdentityProbe(name="morphism-names", source=_MORPHISMS),
        IdentityProbe(name="deduction-atoms", source=_DEDUCTION),
        IdentityProbe(name="brackets", source=_BRACKETS),
    ),
    keywords=(Keyword(word="notation", policy="contextual"),),
)
"""The identity contribution of scoped notation and quotation to the release hop."""

__all__: list[str] = []
