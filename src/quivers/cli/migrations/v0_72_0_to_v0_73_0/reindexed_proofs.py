"""Preserve ordinary index declarations beside authored index maps.

The release adds ``index map NAME : SOURCE -> TARGET``, followed by a
clause for each source constructor. The contextual ``map`` leaves the
released form ``index map = ...`` available as an ordinary declaration.
The equals sign distinguishes that declaration from the new map header.
Named lexical entries can omit their logical form. Released entries
that give a logical form retain their parse tree.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe, Keyword

FEATURE = Feature(
    name="reindexed_proofs",
    probes=(
        IdentityProbe(
            name="index-sort-named-map",
            source=b"index map = Stop | Next(map)\nobject map_value : FinSet 5\n",
        ),
        IdentityProbe(
            name="explicit-lexical-form",
            source=b"""object Word : FinSet 3
deduction G : Word -> Word [start=NP]
    atoms NP, span, jo
    rule start : |- span(0, 0, NP)
    lexicon
        "jo" : NP = jo #[learnable]
""",
        ),
    ),
    keywords=(Keyword(word="map", policy="contextual"),),
)
"""The identity contribution of authored index maps to the release hop."""

__all__: list[str] = []
