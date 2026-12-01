"""Module signatures, structures, functors, ascription, sealing, and sharing.

The release adds the module language. ``signature S`` declares a module
type whose items are declarations; a family without constructors
(``family T : Type``, abstract, or ``family T : Type = U``, manifest), a
``define`` without a body, and a ``deduction`` header without rules state
an item by its kind or type alone. ``module M`` with an indented body
declares a structure, with parameters a functor, and ``module M = E``
binds a module expression: a path, an application ``F(A, B)``, or a
sealing ``E :> S``. ``: S`` ascribes a signature transparently and ``:> S``
seals; ``S with family T = U`` refines a signature by sharing. In a module,
``family T : Type = U`` names a type.

Hop kind: identity. Every rule is new and reachable only from a
declaration start (``signature``, ``module``, ``family ... =``, a
``define`` header ending at its effect row, a ``deduction`` header ending
at its codomain) or from inside the new bodies and expressions, so no
v0.72.0 form changes its parse or its meaning. ``source_file`` gained an
optional dedent before its end, and a module or signature body may close at
the end of input; the scanner emits a dedent for every open block before
the end of input and none at the top level, so neither alternative is ever
taken and no v0.72.0 tree changes. The binding-signature declaration that
v0.72.0 spelled ``signature`` is ``syntax`` at HEAD and is rewritten by the
``binding_arities`` feature, so no v0.72.0 declaration reaches HEAD as a
module signature.

Probe: each new word used as an ordinary name where v0.72.0 admits one (a
computation and its parameters, pure and monadic ``let`` binders, calls, an
effect and its operations and instances, a morphism and a morphism
``define``, a program and its parameters, a deduction's atoms and logical
forms, and a family with its constructors) parses at v0.72.0 and at HEAD
to identical trees, and the hop leaves the file unchanged. The token ``:>``
occurs in no v0.72.0 source: v0.72.0 has no rule in which ``:`` is
followed by ``>``.

Keywords: ``module``, ``signature``, ``with``, all contextual;
``keyword_collisions.py`` reports zero corpus hits for ``module`` and
``with``, and for ``signature`` only the v0.72.0 binding-signature
declarations that ``binding_arities`` rewrites to ``syntax``
(logs/functors/keywords-<word>.txt). New token: ``:>``.

Cuts: none.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword

_COMPUTATION = b"""define module(signature : Int, with : Int) : Int !{} =
    let total = signature + with
    let module_value <- module(total, with)
    return module_value
"""

_FAMILY = b"""family Signature : Type
    constructor module : Int -> Signature
    constructor signature : Signature

define with(n : Int) : Signature !{} =
    return module(n)
"""

_EFFECTS = b"""effect Module
    module : Int -> Bool
    signature : Unit -> Int

instance with : Module
"""

_MORPHISMS = b"""object A : FinSet 2
object B : FinSet 3

morphism module : A -> B
morphism signature : B -> A

define with = module >> signature
"""

_PROGRAM = b"""object Item : FinSet 3
object Score : Real 1

program signature(module : Real) : Item -> Score
    let with <- sample Normal(loc=module, scale=1.0)
    return with

export signature
"""

_DEDUCTION = b"""object Term : FinSet 4

deduction Modules : Term -> Term [semiring=Boolean, start=S, depth=3]
    atoms S, NP, module, signature, with
    rule app : span(I, K, NP), span(K, J, S) |- span(I, J, S)
    lexicon
        "every" : NP = module
        "some" : NP = signature
        "runs" : S = with
"""

FEATURE = Feature(
    name="module_signatures",
    probes=(
        IdentityProbe(name="computation-names", source=_COMPUTATION),
        IdentityProbe(name="family-names", source=_FAMILY),
        IdentityProbe(name="effect-names", source=_EFFECTS),
        IdentityProbe(name="morphism-names", source=_MORPHISMS),
        IdentityProbe(name="program-names", source=_PROGRAM),
        IdentityProbe(name="deduction-atoms", source=_DEDUCTION),
    ),
    keywords=tuple(
        Keyword(word=word, policy="contextual")
        for word in ("module", "signature", "with")
    ),
)
"""The identity contribution of the module language to the release hop."""

__all__: list[str] = []
