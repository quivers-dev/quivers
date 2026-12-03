"""Category sets, polymorphic entries, templates, lexical rules, and refinements.

The release adds five deduction body lines, ``categories Conj = S, ...``,
``semantics Ty`` with indented ``category => type`` clauses,
``template name(p) : C = M``, ``lexical rule r : premise |- conclusion``,
and ``refines Base``; atoms with features in an ``atoms`` line
(``NP[num : Num]``); categories at feature values (``NP[sg]``); and
polymorphic lexicon categories ``∀ X in Conj. C``. A lexicon entry may name
a weight family with ``#[shared = F]``.

Hop kind: identity. Every new rule is reachable only from the start of a
deduction body line, from a lexicon category that starts with ``∀``, from an
``atoms`` item followed by ``[``, or from an atom followed by ``[`` in an
object expression. Reshaped survivors, found by diffing the grammars:
``deduction_atoms`` (its ``atoms`` field also admits ``atom_features``),
``_lexicon_category`` (also ``lexicon_polymorphic_category``), and
``_object_expr`` (also ``object_features``); v0.72.0 has no ``[`` after an
``atoms`` item, no ``∀``, and no ``[`` directly after an atom in a category,
so each old form keeps its tree. Where an option block may follow an
object, ``B [learnable]``, the grammar prefers the option block
(``object_features`` has negative dynamic precedence), so program,
morphism, and deduction headers parse as before; the probe pins this.

Probe: every tracked ``.qvr`` file parses to the identical tree with and
without the new rules (369 files, logs/lexicon); the probes below use each
new word as an atom, a rule name, a logical form, and a program name, and
headers with option blocks after an object.

Keywords: ``categories``, ``semantics``, ``template``, ``lexical``,
``refines``, all contextual (deduction body line start only);
``keyword_collisions.py``: ``categories``, ``template``, ``refines`` 0
hits; ``semantics`` 1 hit (a Markdown include path, not code); ``lexical``
hits in docs/guides/deduction.md, an atom ``lexical`` in rule patterns and
logical forms, which stays a name (probe ``lexical-atom``). The binder is
the token ``∀``, which no v0.72.0 source contains, rather than ``forall``:
a lexicon category atom spelled ``forall`` right after ``:`` would
otherwise be read as the binder.

Cuts: none.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword

_ATOMS = b"""object Term : FinSet 4

deduction Reading : Term -> Term [start=S]
    atoms span, A, S, lexical, categories, template, refines, semantics
    rule first : span(I, K, A, lexical), span(K, J, A, template) |- span(I, J, S, refines)
    lexicon
        "item" : A = semantics
        "other" : A = categories #[learnable]
"""

_RULE_NAMES = b"""object Term : FinSet 4

deduction Names : Term -> Term [start=S, depth=3, tolerance=0.0]
    atoms S, NP, Fwd, span
    rule categories : span(I, K, Fwd(S, NP)), span(K, J, NP) |- span(I, J, S)
    rule lexical : span(I, K, NP), span(K, J, Fwd(S, NP)) |- span(I, J, S)
    rule template : span(I, J, S) |- span(I, J, S) #[learnable]
    lexicon
        "a" : NP = NP
        "b" : Fwd(S, NP) = Fwd
"""

_HEADERS = b"""object A : FinSet 2
object B : FinSet 3

morphism lexical : A -> B [learnable]
morphism refines : A -> B [scale=0.5]

program semantics : A -> B [learnable]
    return lexical

deduction template : A -> B [start=S, tolerance=0.0]
    atoms S
    rule r : S |- S
"""

FEATURE = Feature(
    name="lexical_entries",
    probes=(
        IdentityProbe(name="lexical-atom", source=_ATOMS),
        IdentityProbe(name="rule-names", source=_RULE_NAMES),
        IdentityProbe(name="option-blocks-after-objects", source=_HEADERS),
    ),
    keywords=tuple(
        Keyword(word=word, policy="contextual")
        for word in ("categories", "semantics", "template", "lexical", "refines")
    ),
)
"""The identity contribution of lexical expansion and refinements to the release hop."""

__all__: list[str] = []
