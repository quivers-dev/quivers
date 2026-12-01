"""In-language ``test``, ``property`` and ``example`` declarations.

The release adds three top-level declarations whose bodies are ``let`` and
``expect`` steps over let expressions: ``test "title" = ...``,
``example "title" = ...``, and ``property "title" forall (x : T, ...) = ...``,
each with an optional option block after its title. An ``expect`` step may
end in ``exactly`` or ``within <tolerance>``. Doc comments may carry
``example "title":`` blocks; a doc comment is free text to the grammar, so
those change nothing the parser reads.

Hop kind: identity. Every rule is new and reachable only from a declaration
start (``test``, ``property``, ``example``) or from inside the new bodies
(``expect``, ``exactly``, ``within``, ``forall``), so no v0.72.0 form changes
its parse or its meaning.

Probe: each word used as an ordinary name in the places v0.72.0 admits one
(a computation and its parameters, pure and monadic ``let`` binders, calls,
a deduction's atoms and lexical logical forms, a program's parameters and
binders, a morphism and a morphism ``define``, an effect's operations and
its instances) parses at v0.72.0 and at HEAD to identical trees, and the
hop leaves the file unchanged. tree-sitter extracts keywords from the ``identifier`` word rule
only in parse states where the keyword can occur, and no v0.72.0 statement
starts with an identifier, so a name spelled like one of these words is
still read as a name.

Keywords: ``test``, ``property``, ``example``, ``expect``, ``exactly``,
``within``, ``forall``, all contextual; ``keyword_collisions.py`` reports
zero corpus hits for each (logs/testing/keywords-<word>.txt).

Cuts: none.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword

_COMPUTATION = b"""define test(expect : Real, exactly : Real) : Real !{} =
    let within = expect * exactly
    let property = within + 1.0
    let forall <- test(property, within)
    let example = forall - 1.0
    return example
"""

_DEDUCTION = b"""object Term : FinSet 4

deduction Quantifiers : Term -> Term [semiring=Boolean, start=S, depth=3]
    atoms S, NP, forall, example, test, property
    rule app : span(I, K, NP), span(K, J, S) |- span(I, J, S)
    lexicon
        "every" : NP = forall
        "some" : NP = example
        "runs" : S = test
"""

_PROGRAM = b"""object Item : FinSet 3
object Score : Real 1

program within(expect : Real) : Item -> Score
    let test <- sample Normal(loc=expect, scale=1.0)
    let example = test * 2.0
    return example

export within
"""

_EFFECTS = b"""effect Probe
    test : Unit -> Bool
    expect : Bool -> Unit

instance example : Probe
instance forall : Probe
"""

_MORPHISMS = b"""object A : FinSet 2
object B : FinSet 3

morphism test : A -> B
morphism expect : B -> A

define example = test >> expect
"""

FEATURE = Feature(
    name="in_language_tests",
    probes=(
        IdentityProbe(name="computation-names", source=_COMPUTATION),
        IdentityProbe(name="deduction-atoms", source=_DEDUCTION),
        IdentityProbe(name="program-names", source=_PROGRAM),
        IdentityProbe(name="effect-names", source=_EFFECTS),
        IdentityProbe(name="morphism-names", source=_MORPHISMS),
    ),
    keywords=tuple(
        Keyword(word=word, policy="contextual")
        for word in (
            "test",
            "property",
            "example",
            "expect",
            "exactly",
            "within",
            "forall",
        )
    ),
)
"""The identity contribution of in-language tests to the release hop."""

__all__: list[str] = []
