"""The meta phase and deriving.

The release adds four top-level statements and one header clause: ``meta``
before a computation, family, or index declaration places it in the meta
phase; ``static assert VALUE`` checks a Boolean while the module is checked;
``$generator(args)`` splices the declarations a meta computation returns;
``deriving (C, ...) for FAMILY`` derives classes for a named family; and an
optional ``deriving (...)`` clause ends the header of a ``family`` and of a
``deduction``, after its options. A class may carry static arguments and, after
``via``, the meta computations its handler receives: ``Quote[Term via q]``.

Hop kind: identity. Every new rule is reachable only from a statement start
(``meta``, ``static``, ``$``, ``deriving``) or from the end of a family or
deduction header, where v0.72.0 admits only a newline; ``via`` is reachable
only inside a deriving class's brackets. No v0.72.0 form changes its parse or
its meaning, and a family or deduction header without the clause has the same
tree at both revisions.

Probe: each word used as an ordinary name where v0.72.0 admits one (a
computation, its parameters, pure and monadic ``let`` binders, and calls; a
deduction's atoms and lexical forms; a program's parameters and binders and an
``[via=...]`` option of an observation; an effect's operations and instances;
a morphism and a morphism ``define``) parses at v0.72.0 and at HEAD to
identical trees, and the hop leaves the file unchanged. A family header and a
deduction header with options keep their trees. tree-sitter extracts keywords
from the ``identifier`` word rule only in parse states where the keyword can
occur, and no v0.72.0 statement starts with an identifier, so a name spelled
like one of these words is still read as a name. ``export meta`` (a name
after ``export``) is rewritten to ``export (meta)`` by the ``modules`` feature,
which handles every word that starts a declaration.

Keywords: ``meta``, ``static``, ``assert``, ``deriving``, ``via``, all
contextual. ``keyword_collisions.py`` reports no corpus hit for the first four
and 13 hits for ``via``, each an option key such as ``[via=idx]``, which the
``observation-via`` probe covers.

Cuts: none.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword

_COMPUTATION = b"""define meta(static : Real, assert : Real) : Real !{} =
    let deriving = static * assert
    let via = deriving + 1.0
    let result <- meta(via, deriving)
    return result
"""

_DEDUCTION = b"""object Term : FinSet 4

deduction Phases : Term -> Term [semiring=Boolean, start=S, depth=3]
    atoms S, NP, meta, static, assert, deriving, via
    rule app : span(I, K, NP), span(K, J, S) |- span(I, J, S)
    lexicon
        "every" : NP = meta
        "some" : NP = deriving
        "runs" : S = via
"""

_OBSERVATION = b"""object Item : FinSet 3
object Resp : Real 1

morphism mu : Item -> Resp ~ Normal(0.0, 1.0)

program static(idx : Int) : Item -> Resp
    let deriving <- sample mu
    observe r : Resp <- Normal(loc=deriving, scale=1.0) [via=idx]
    return r

export static
"""

_EFFECTS = b"""effect Phase
    meta : Unit -> Bool
    assert : Bool -> Unit

instance static : Phase
instance via : Phase
"""

_MORPHISMS = b"""object A : FinSet 2
object B : FinSet 3

morphism meta : A -> B
morphism assert : B -> A

define deriving = meta >> assert
"""

_HEADERS = b"""index Nat = Z | S(Nat)

family Vec[A : Type](n : Nat) : Type
    constructor Nil : Vec[A](Z)
    constructor Cons[m : Nat] : A * Vec[A](m) -> Vec[A](S(m))

object Word : FinSet 3

deduction G : Word -> Word [semiring=LogProb, start=S]
    atoms S, a
    lexicon
        "a" : S = a
"""

FEATURE = Feature(
    name="meta_phase",
    probes=(
        IdentityProbe(name="computation-names", source=_COMPUTATION),
        IdentityProbe(name="deduction-atoms", source=_DEDUCTION),
        IdentityProbe(name="observation-via", source=_OBSERVATION),
        IdentityProbe(name="effect-names", source=_EFFECTS),
        IdentityProbe(name="morphism-names", source=_MORPHISMS),
        IdentityProbe(name="family-and-deduction-headers", source=_HEADERS),
    ),
    keywords=tuple(
        Keyword(word=word, policy="contextual")
        for word in ("meta", "static", "assert", "deriving", "via")
    ),
)
"""The identity contribution of the meta phase and deriving to the release hop."""

__all__: list[str] = []
