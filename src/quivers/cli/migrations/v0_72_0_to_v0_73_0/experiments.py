"""``experiment`` declarations and literate ``.qvr.md`` modules.

The release adds one top-level statement, ``experiment NAME``, whose
indented body is a sequence of clauses: ``program E``, ``data x <- "PATH"
@blake3:HEX``, ``fix x = V``, ``infer M(k = v, ...)``, ``seed N``, ``sweep x
in [V, ...]``, ``reference "PATH" @blake3:HEX``, ``tolerance k = v, ...``,
``link P = M``, and ``handle I with H``. The content pin ``@blake3:HEX`` is
one new token, valid only after a ``data`` or ``reference`` clause's path.
Literate ``.qvr.md`` modules add no grammar: a document's fenced blocks
tangle to ordinary source, which this hop migrates like any other (``qvr
migrate`` migrates the blocks of a ``.qvr.md`` file in context).

Hop kind: identity. Every new rule is reachable only from a statement start
(``experiment``) or from inside an experiment's body (the clause words), and
the pin token only after a clause's path string, so no v0.72.0 form changes
its parse or its meaning.

Probe: each clause word used as an ordinary name where v0.72.0 admits one (a
computation, its parameters, pure and monadic ``let`` binders, and calls; a
program, its parameters and binders; an effect's operations and instances; a
morphism), and the existing ``@`` operator between morphisms, parse at
v0.72.0 and at HEAD to identical trees and pass through unchanged. tree-sitter
extracts a keyword from the ``identifier`` word rule only in parse states
where the keyword can occur, and no v0.72.0 statement starts with an
identifier, so ``data``, ``seed``, and the other words stay names.

Keywords: ``experiment``, ``data``, ``fix``, ``infer``, ``seed``,
``sweep``, ``reference``, ``tolerance``, all contextual
(``keyword_collisions.py``: experiment, fix, infer, sweep 0 hits; data 10, in
structural-compression docs that do not parse at the current grammar; seed 4,
in effects and testing docs; reference 1, observe_alr_reference.qvr;
tolerance 1, guides/effects.md; logs/experiments/keywords-<word>.txt).
``program``, ``link``, ``handle``, ``with``, and ``in`` were keywords before.

Cuts: none.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword

_COMPUTATION = b"""define data(seed : Real, fix : Real) : Real !{} =
    let infer = seed * fix
    let sweep = infer + 1.0
    let experiment <- data(sweep, infer)
    let reference = experiment - 1.0
    let tolerance = reference * 2.0
    return tolerance
"""

_PROGRAM = b"""object Item : FinSet 3
object Score : Real 1

program experiment(seed : Real) : Item -> Score
    let data <- sample Normal(loc=seed, scale=1.0)
    let sweep = data * 2.0
    return sweep

export experiment
"""

_EFFECTS = b"""effect Store
    data : Unit -> Real
    seed : Real -> Unit

instance reference : Store
instance tolerance : Store
"""

_MORPHISMS = b"""object A : FinSet 2
object B : FinSet 3

morphism data : A -> B
morphism seed : B -> A

define fix = data @ seed
"""

FEATURE = Feature(
    name="experiments",
    probes=(
        IdentityProbe(name="computation-names", source=_COMPUTATION),
        IdentityProbe(name="program-names", source=_PROGRAM),
        IdentityProbe(name="effect-names", source=_EFFECTS),
        IdentityProbe(name="morphism-tensor", source=_MORPHISMS),
    ),
    keywords=tuple(
        Keyword(word=word, policy="contextual")
        for word in (
            "experiment",
            "data",
            "fix",
            "infer",
            "seed",
            "sweep",
            "reference",
            "tolerance",
        )
    ),
)
"""The identity contribution of experiments to the release hop."""

__all__: list[str] = []
