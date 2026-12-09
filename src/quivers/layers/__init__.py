"""Layers snapshots: validated, content-pinned Layers records.

`quivers.layers.snapshot` reads Layers records through Lairs into a portable
`LayersSnapshot` and exposes their token spaces and alignments. Reading
needs the optional Lairs dependency (``pip install 'quivers[layers]'``).
Experiments and packages both build on this package, and it depends on
neither.
"""

from __future__ import annotations

from quivers.layers.snapshot import (
    LayersSnapshot,
    LayersSnapshotError,
    TokenAlignment,
    TokenAxis,
    TokenCoordinate,
    TokenizationView,
    TokenSpace,
    UnresolvedLayersReference,
)

__all__ = [
    "LayersSnapshot",
    "LayersSnapshotError",
    "TokenAlignment",
    "TokenAxis",
    "TokenCoordinate",
    "TokenSpace",
    "TokenizationView",
    "UnresolvedLayersReference",
]
