"""``theory``, ``view``, and ``model`` declarations and theory expressions.

The release adds three top-level declarations. ``theory T[P : S] = e``
declares a presentation with a body of ``include e [options]`` lines, a
``sorts`` line, an ``operations`` block of ``f : A, B -> C`` lines, and an
``equations`` block (the ``syntax_equations`` rule of binding signatures,
reused). A theory expression is a name, a sum ``A + B over C``, an
instantiation ``G[P := X via v]``, a renaming ``e renaming (a => b)``, or a
hiding ``e hiding (a)``. ``view v : S -> T`` has a body of ``source =>
target`` mappings over second-order terms and ``assume e`` lines. ``model
M of T`` has a body of ``symbol = name`` lines; ``model N = reduct M along
v`` and ``model N = free M along v`` construct one. New rules: theory_decl,
theory_parameter, theory_include, theory_sorts, theory_operations,
theory_operation, theory_sum, theory_instantiation, theory_argument,
theory_renaming, theory_rename, theory_hiding, view_decl, view_mapping,
view_assumption, model_decl, model_interpretation, model_construction.

Hop kind: identity. Every new rule is reachable only from a declaration
start (``theory``, ``view``, ``model``) or from inside the new bodies, and no
v0.72.0 statement starts with an identifier, so no v0.72.0 form changes its
parse or its meaning. The one reshaped survivor is ``export_decl``: after
``export``, the words ``theory``, ``view``, and ``model`` start an exported
declaration, so its ``value`` also admits each of them alone as a name
(``_declaration_word``), parsed to the v0.72.0 tree ``(export_decl value:
(expr_ident (identifier)))``.

Probe: each word used as an ordinary name where v0.72.0 admits one (a
computation and its parameters, pure and monadic ``let`` binders and calls,
a program named ``model`` and exported by name as the transpile fixtures
and ``regression.qvr`` do, a ``define`` named ``model``, a deduction's atoms
and logical forms, an effect's operations and instances, and morphisms)
parses at v0.72.0 and at HEAD to identical trees, and the hop leaves the
file unchanged.

Keywords: ``theory``, ``view``, ``model``, ``include``, ``operations``,
``over``, ``renaming``, ``of``, ``along``, ``reduct``, and ``free``, all
contextual; ``hiding`` is the modules feature's contextual word, which a
theory expression reuses. ``keyword_collisions.py`` reports zero corpus
hits for ``theory``, ``view``, and ``include`` and 55 for ``model`` (every
one a program or ``define`` named ``model`` and its ``export model``;
logs/theories/keywords-<word>.txt); each still parses as a name.

Cuts: none.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword

_COMPUTATION = b"""define theory(view : Real, model : Real) : Real !{} =
    let include = view * model
    let operations = include + 1.0
    let over <- theory(operations, include)
    let renaming = over - 1.0
    let hiding = renaming * 2.0
    let along = hiding + over
    let reduct = along * 2.0
    return reduct

define free(of : Real) : Real !{} =
    return of + 1.0
"""

_PROGRAM = b"""object X : Real 1

program model : X -> X
    observe y <- Normal(loc=0.0, scale=1.0)
    return y

export model
"""

_DEFINE = b"""object A : FinSet 2

morphism view : A -> A
morphism theory : A -> A

define model = view >> theory

export model
export view
export theory
"""

_DEDUCTION = b"""object Term : FinSet 4

deduction Semantics : Term -> Term [semiring=Boolean, start=S, depth=3]
    atoms S, NP, theory, view, model
    rule app : span(I, K, NP), span(K, J, S) |- span(I, J, S)
    lexicon
        "every" : NP = theory
        "some" : NP = view
        "runs" : S = model
"""

_EFFECTS = b"""effect Probe
    model : Unit -> Bool
    include : Bool -> Unit

instance view : Probe
instance theory : Probe
"""

FEATURE = Feature(
    name="theories",
    probes=(
        IdentityProbe(name="computation-names", source=_COMPUTATION),
        IdentityProbe(name="program-named-model", source=_PROGRAM),
        IdentityProbe(name="exported-names", source=_DEFINE),
        IdentityProbe(name="deduction-atoms", source=_DEDUCTION),
        IdentityProbe(name="effect-names", source=_EFFECTS),
    ),
    keywords=tuple(
        Keyword(word=word, policy="contextual")
        for word in (
            "theory",
            "view",
            "model",
            "include",
            "operations",
            "over",
            "renaming",
            "of",
            "along",
            "reduct",
            "free",
        )
    ),
)
"""The identity contribution of theories, views, and models to the release hop."""

__all__: list[str] = []
