"""Composable deductions and parametric rule schemata.

The release adds deduction signatures (``deduction signature S`` with atoms,
binders, rules, and schemata, and no lexicon), lexicon modules typed against
a signature (``lexicon L for S``), three body lines of ``deduction``
(``extends S, T[n <= 1]``, ``lexicon L, M``, and ``rules r[n <= 2, e in Dir]
where c``), an optional static telescope after a rule's name
(``rule r[n : Nat, e : Dir] : ...``, a rule schema), a slash spine in rule
patterns (``Y |e Z ... n``), and the module signature ``Deduction extends S``
for module parameters.

Hop kind: identity. Every new rule is reachable only at a statement start
(``lexicon`` before a name and ``for``, ``deduction signature``), at the start
of a deduction body line (``extends``, ``rules``, ``lexicon`` before a name),
after a rule's name (``[`` opening a telescope, where v0.72.0 admits only
``:``), after an object expression followed by ``|`` and a name (no v0.72.0
form puts ``|`` after an object expression; ``|-`` lexes as one token), or in
a module parameter's signature (a construct new in this release). A
deduction header and every rule, lexicon, ``lexicon from``, ``atoms``, and
``binders`` line keeps its tree. Composition (`quivers.dsl.deduction_composition`)
returns a module with no signature, lexicon module, extension, or schema
unchanged, so every v0.72.0 deduction means what it meant.

Generated names: the item constructors of a deduction ``G`` are spelled
``G.span``; the ``modules`` feature rewrites every mangled generated name of
a deduction the file declares (``G__span``, ``G__Item``) to its qualified
spelling, constructors included; the ``generated-constructors`` example below
pins that for item constructors in patterns and values.

Probe: each new word used as an ordinary name where v0.72.0 admits one
(computation and parameter names, ``let`` binders, deduction atoms and
logical forms, rule names, object and deduction names, among them a
deduction named ``signature``), and every deduction body form of v0.72.0,
parse to identical trees at both revisions and pass through unchanged.

Keywords: ``extends``, ``rules``, ``Deduction``, all contextual
(``keyword_collisions.py`` reports no corpus hit; logs/deductions/keywords-*.txt);
``lexicon`` was a keyword of deduction bodies and is now also one at a
statement start, where v0.72.0 admits no identifier (its three
``keyword_collisions.py`` hits are deduction-body ``lexicon`` lines). After
``deduction`` the word ``signature`` starts a signature only when a name
follows it; ``deduction signature : A -> B`` is still a deduction named
``signature`` (an alias of the name rule), and ``Deduction`` alone is still a
signature name in a module parameter.

Cuts: none.
"""

from __future__ import annotations

from quivers.cli.migrations._features import (
    Feature,
    IdentityProbe,
    Keyword,
    RewriteExample,
)

_NAMES = b"""define extends(rules : Real, lexicon : Real) : Real !{} =
    let Deduction = rules * lexicon
    let signature = Deduction + 1.0
    let result <- extends(signature, Deduction)
    return result

object Deduction : FinSet 2
"""

_ATOMS = b"""object Word : FinSet 4

deduction signature : Word -> Word [start=S, depth=3]
    atoms S, NP, extends, rules, lexicon, Deduction
    rule extends : span(I, K, NP), span(K, J, S) |- span(I, J, S)
    rule rules : span(I, J, rules) |- span(I, J, S)
    lexicon
        "every" : NP = extends
        "rules" : rules = Deduction
        "runs" : S = lexicon
"""

_FORMS = b"""object Term : FinSet 8

deduction CCG : Term -> Term [start=S, depth=6, tolerance=0.0]
    atoms NP, S, N, Fwd, Bwd, span, Lam, the, dog
    binders Lam
    rule fwd_app : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X) #[learnable]
    rule bwd_app : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X) #[parent = fwd_app]
    rule lift : |- span(0, 0, S)
    lexicon
        "the", "a" : Fwd(NP, N) = the #[learnable]
        "dog" : {N, NP} = dog
        "it" : * = dog

deduction Filed : Term -> Term [start=S]
    atoms S
    lexicon from "lexicon.tsv" [columns=3]
"""

_SLASHES = b"""object Atoms : {N, NP, S}
object Cat : FreeResiduated(Atoms)

schema fwd_app[X, Y : Cat] : (X / Y) * Y -> X
schema bwd_app[X, Y : Cat] : Y * (X \\ Y) -> X

category S, NP, VP
rule combine[X, Y] : NP, VP |- S

index Dir = Fwd | Bwd
"""

_GENERATED_SOURCE = b"""object Term : FinSet 4

deduction G : Term -> Term [start=S, depth=3]
    atoms S, NP, span
    rule join : span(I, K, NP), span(K, J, S) |- span(I, J, S)
    lexicon
        "a" : NP = NP
        "b" : S = S

define width(item : G__Item) : Int !{} =
    case item motive => Int
        G__span(i, j, c) =>
            return j - i
        G__S =>
            return 0
        G__NP =>
            return 0
"""

_GENERATED_EXPECTED = b"""object Term : FinSet 4

deduction G : Term -> Term [start=S, depth=3]
    atoms S, NP, span
    rule join : span(I, K, NP), span(K, J, S) |- span(I, J, S)
    lexicon
        "a" : NP = NP
        "b" : S = S

define width(item : G.Item) : Int !{} =
    case item motive => Int
        G.span(i, j, c) =>
            return j - i
        G.S =>
            return 0
        G.NP =>
            return 0
"""

FEATURE = Feature(
    name="composable_deductions",
    probes=(
        IdentityProbe(name="words-as-names", source=_NAMES),
        IdentityProbe(
            name="words-as-atoms-and-a-deduction-named-signature", source=_ATOMS
        ),
        IdentityProbe(name="deduction-body-forms", source=_FORMS),
        IdentityProbe(name="slashes-and-bars", source=_SLASHES),
    ),
    rewrites=(
        RewriteExample(
            name="generated-constructors",
            source=_GENERATED_SOURCE,
            expected=_GENERATED_EXPECTED,
        ),
    ),
    keywords=tuple(
        Keyword(word=word, policy="contextual")
        for word in ("extends", "rules", "Deduction")
    ),
)
"""The identity contribution of composable deductions to the release hop."""

__all__: list[str] = []
