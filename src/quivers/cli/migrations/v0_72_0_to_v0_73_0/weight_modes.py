"""Weight modes on the ``extends`` and ``lexicon`` entries of a deduction.

The release lets an extending deduction choose how it weighs what it takes
from a deduction signature or a lexicon module: ``extends M.Application
shared, M.Composition[n <= 2] per instance`` and ``lexicon Nominal per
instance``. An entry with no mode is unweighted, as before.

Hop kind: identity. The ``extends`` and ``lexicon L`` lines are themselves
new in this release (`composable_deductions`), so no v0.72.0 file writes a
weight mode; the mode is reachable only after an ``extends`` or ``lexicon``
entry's name or constraints, where v0.72.0 admits nothing. A ``lexicon``
module entry is now a ``lexicon_reference`` node holding the name, which no
v0.72.0 tree has.

Probe: ``shared``, ``per``, and ``instance`` used as ordinary names (a
computation's parameters, ``let`` binders, deduction atoms, and a rule
named ``shared``) and the ``#[shared = F]`` rule option parse to identical
trees at both revisions and pass through unchanged.

Keywords: ``per`` and ``shared``, contextual: each is a keyword only after
an ``extends`` or ``lexicon`` entry, where no identifier may stand, and
``instance`` was already a keyword at a statement start.

Cuts: none.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword

_NAMES = b"""define weigh(shared : Real, per : Real) : Real !{} =
    let instance = shared * per
    return instance

object Word : FinSet 4

deduction G : Word -> Word [start=S, depth=3]
    atoms S, NP, shared, per
    rule shared : span(I, K, NP), span(K, J, S) |- span(I, J, S) #[learnable, shared = per]
    lexicon
        "per" : NP = per
        "shared" : S = shared
"""

FEATURE = Feature(
    name="weight_modes",
    probes=(IdentityProbe(name="words-as-names-and-the-shared-option", source=_NAMES),),
    keywords=tuple(
        Keyword(word=word, policy="contextual") for word in ("per", "shared")
    ),
)
"""The identity contribution of weight modes to the release hop."""

__all__: list[str] = []
