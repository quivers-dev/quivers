"""The project cache every command that checks modules works inside.

A command run on a file of a project (a directory with ``qvr.toml``,
``.qvr``, or ``.git``, or any file when ``$QVR_CACHE_DIR`` is set) keeps the
checked meta-phase library and every derived declaration in the project's
artifact store ([`ArtifactStore`][quivers.incremental.store.ArtifactStore]),
keyed by their sources and the engine identity
([`engine_identity`][quivers.incremental.engine.engine_identity]), so a later
command reuses them. A module that imports ``std.data`` derives its
instances once per project and engine instead of once per process.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from quivers.dsl.meta import persisting_meta_library
from quivers.incremental.bodies import StoredBodies
from quivers.incremental.engine import engine_identity
from quivers.incremental.store import ArtifactStore, StoreError
from quivers.cli._module_cache import (
    StoredCheckedLowerings,
    StoredCheckedVerdicts,
    StoredExperimentModules,
    StoredLowerings,
)
from quivers.dsl._imported_bodies import using_held_bodies
from quivers.dsl.compiler._checked_lowerings import using_checked_lowerings
from quivers.dsl.compiler._checked_verdicts import using_checked_verdicts
from quivers.experiments.plan import using_experiment_modules
from quivers.modeling.model import using_program_lowerings


_CURRENT: ContextVar[tuple[ArtifactStore, str] | None] = ContextVar(
    "project_cache", default=None
)


def current_store() -> tuple[ArtifactStore, str] | None:
    """The store and engine identity of the command being run.

    Returns
    -------
    tuple[ArtifactStore, str] or None
        The project's store and the engine identity, or ``None`` outside
        a project.
    """
    return _CURRENT.get()


def _paths(args: argparse.Namespace) -> Iterator[Path]:
    """The existing files and directories among a command's arguments."""
    for value in vars(args).values():
        items = value if isinstance(value, list | tuple) else (value,)
        for item in items:
            if isinstance(item, str | Path):
                candidate = Path(str(item).partition(":")[0] or str(item))
                if candidate.exists():
                    yield candidate


@contextmanager
def project_cache(args: argparse.Namespace) -> Iterator[ArtifactStore | None]:
    """Persist checked meta-phase artifacts in the project of the arguments.

    Compilers' checked lowerings, the verdicts of checked flat programs, and
    the lowered bodies of imported modules are kept for the command and in the store, except under ``--no-cache``,
    which keeps them for the command only.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed command line; its first existing path selects the
        project, the working directory otherwise.

    Yields
    ------
    ArtifactStore or None
        The store, or ``None`` when no project root is found and no cache
        directory is set, in which case nothing persists.
    """
    start = next(_paths(args), None)
    engine = engine_identity()
    try:
        store = ArtifactStore.for_project(start)
    except StoreError:
        with (
            using_checked_lowerings(StoredCheckedLowerings(None, engine)),
            using_checked_verdicts(StoredCheckedVerdicts(None, engine)),
            using_held_bodies(StoredBodies(None, engine)),
        ):
            yield None
        return
    kept = None if getattr(args, "no_cache", False) else store
    lowerings = StoredCheckedLowerings(kept, engine)
    verdicts = StoredCheckedVerdicts(kept, engine)
    token = _CURRENT.set((store, engine))
    try:
        with (
            persisting_meta_library(store, engine=engine),
            using_program_lowerings(StoredLowerings(store, engine)),
            using_experiment_modules(StoredExperimentModules(store, engine)),
            using_checked_lowerings(lowerings),
            using_checked_verdicts(verdicts),
            using_held_bodies(StoredBodies(kept, engine)),
        ):
            yield store
    finally:
        _CURRENT.reset(token)


__all__ = ["current_store", "project_cache"]
