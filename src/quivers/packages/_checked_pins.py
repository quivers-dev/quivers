"""Signed core hashes for checked dependency modules.

Resolution, linking, visibility, interface and hole checks run in the current
workspace. Only the successful core hash can cross into another workspace.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import re
from typing import NamedTuple

from quivers.dsl._imported_bodies import ProcessBodies, using_held_bodies
from quivers.dsl.compiler._checked_lowerings import (
    DirectLowerings,
    using_checked_lowerings,
)
from quivers.dsl.compiler._checked_verdicts import (
    DirectVerdicts,
    using_checked_verdicts,
)
from quivers.dsl.ast_nodes.qiec import QiecRelationDecl
from quivers.dsl.loading import verdict_key
from quivers.dsl.modules import FlatProgram, ModuleGraph
from quivers.incremental._signing import sign, verified
from quivers.incremental.engine import engine_identity
from quivers.incremental.store import ArtifactStore, StoreError
from quivers.packages.lockfile import LockedModule
from quivers.qiec.content_hash import CoreJson, content_digest, tagged_digest

_NAMESPACE = "checked-pin"
_FORMAT = "checked-pin/v1"


class LockCheck(NamedTuple):
    """The parts of a checked module that enter the lock."""

    holes: tuple[str, ...]
    pin: LockedModule


def _program_key(module: str, graph: ModuleGraph, flat: FlatProgram) -> str:
    """Drop diagnostic filenames, retaining the base for external tables."""
    if any(
        isinstance(statement, QiecRelationDecl) and isinstance(statement.source, str)
        for program in (flat.module, flat.checking)
        if program is not None
        for statement in program.statements
    ):
        # lowering_key resolves relative table names at the real file and
        # digests their contents. Keep its conservative path sensitivity.
        return verdict_key(
            flat, module_name=module, file_path=graph.loaded[graph.root].source.label
        )
    spans = tuple(span.with_(label="") for span in flat.source_map.spans)
    logical = flat.with_(source_map=flat.source_map.with_(spans=spans))
    return verdict_key(logical, module_name=module, file_path=module)


class CheckedPins:
    """Read and write dependency pins for a single lock or build."""

    def __init__(self, root: Path) -> None:
        self.store: ArtifactStore | None
        try:
            self.store = ArtifactStore.for_project(root)
        except StoreError:
            self.store = None
        self.engine: str | None = None
        self.bodies = ProcessBodies()

    def core(
        self,
        module: str,
        graph: ModuleGraph,
        flat: FlatProgram,
        interface: str,
        features: tuple[str, ...],
        root_features: tuple[str, ...],
        check: Callable[[], str],
    ) -> str:
        """Return the core digest, checking on a miss and propagating failures."""
        if self.store is None:
            return check()
        if self.engine is None:
            self.engine = engine_identity()
        sources: list[CoreJson] = [
            content_digest(graph.loaded[item].source.text.encode())
            for item in graph.order
            if item in graph.loaded
        ]
        key = tagged_digest(
            _FORMAT,
            {
                "engine": self.engine,
                "program": _program_key(module, graph, flat),
                "interface": interface,
                "sources": sources,
                "features": list[CoreJson](features),
                "root_features": list[CoreJson](root_features),
            },
        )
        # Authenticate the address as well as the value. An entry copied
        # from a different key must never authorize skipping this check.
        prefix = f"{_FORMAT}\0{key}\0".encode("ascii")
        try:
            entry = self.store.get(_NAMESPACE, key)
            payload = verified(entry) if entry is not None else None
            if payload is not None and payload.startswith(prefix):
                digest = payload[len(prefix) :]
                if re.fullmatch(rb"[0-9a-f]{64}", digest):
                    return digest.decode("ascii")
        except OSError, StoreError:
            pass
        # A signed pin can skip a check. Never mint one from an unsigned
        # persisted verdict, lowering or imported body. Share bodies checked
        # during this operation across the dependency modules instead.
        with (
            using_checked_verdicts(DirectVerdicts()),
            using_checked_lowerings(DirectLowerings()),
            using_held_bodies(self.bodies),
        ):
            core = check()
        try:
            self.store.put(
                _NAMESPACE, key, sign(prefix + core.encode("ascii")), label=module
            )
        except OSError, StoreError:
            pass
        return core


__all__: list[str] = []
