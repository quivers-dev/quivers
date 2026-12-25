"""Check independent lockfile modules in spawned interpreters."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager, nullcontext
from multiprocessing import get_context
from pathlib import Path
from typing import NamedTuple

import torch

from quivers.dsl._imported_bodies import (
    HeldBodies,
    ProcessBodies,
    using_held_bodies,
)
from quivers.dsl.compiler import CompileError
from quivers.dsl.meta import persisting_meta_library
from quivers.dsl.modules import ModuleError
from quivers.dsl.parser import ParseError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.incremental.bodies import StoredBodies
from quivers.incremental.engine import engine_identity
from quivers.incremental.store import ArtifactStore, StoreError
from quivers.packages.lockfile import LockedModule
from quivers.packages.resolve import Resolution
from quivers.packages.workspace import PackageError, Workspace


class LockCheck(NamedTuple):
    """The parts of a checked module that enter the lock."""

    holes: tuple[str, ...]
    pin: LockedModule


_workspace: Workspace
_resolution: Resolution
_bodies: HeldBodies = ProcessBodies()


def _initialize(root: Path, stdlib: Path, resolution: str) -> None:
    global _workspace, _resolution, _bodies
    torch.set_num_threads(1)
    _workspace = Workspace(root, standard_library_root=stdlib)
    _resolution = Resolution.model_validate_json(resolution)
    try:
        store = ArtifactStore.for_project(root)
    except StoreError:
        return
    _bodies = StoredBodies(store, engine_identity())


def _check(path: str) -> tuple[tuple[str, ...], str] | None:
    persistence = nullcontext()
    try:
        store = ArtifactStore.for_project(_workspace.root)
    except StoreError:
        pass
    else:
        persistence = persisting_meta_library(store, engine=engine_identity())

    try:
        with persistence, using_held_bodies(_bodies):
            built = _workspace.build_module(path, _resolution)
    except (
        CompileError,
        ModuleError,
        OSError,
        PackageError,
        ParseError,
        QiecDiagnosticError,
    ):
        # Some diagnostics cannot cross a process boundary. Reproduce the first
        # one in the parent so callers receive the original exception and location.
        return None
    return built.holes, built.pin().model_dump_json()


@contextmanager
def lock_workers(
    workspace: Workspace,
    resolution: Resolution,
    paths: tuple[str, ...],
    jobs: int,
) -> Iterator[Callable[[str], LockCheck]]:
    """Queue independent checks and expose their results in the caller's order."""
    workers = min(jobs, len(paths))
    if sys.platform == "win32":
        workers = min(workers, 61)  # ProcessPoolExecutor's Windows limit.
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=get_context("spawn"),
        initializer=_initialize,
        initargs=(
            workspace.root,
            workspace.standard_library_root,
            resolution.model_dump_json(),
        ),
    ) as pool:
        pending = {path: pool.submit(_check, path) for path in dict.fromkeys(paths)}

        def read(path: str) -> LockCheck:
            future = pending.get(path)
            try:
                result = future.result() if future is not None else None
            except BrokenProcessPool:
                result = None
            if result is None:
                built = workspace.build_module(path, resolution)
                return LockCheck(built.holes, built.pin())
            holes, pin = result
            return LockCheck(holes, LockedModule.model_validate_json(pin))

        try:
            yield read
        except BaseException:
            pool.terminate_workers()
            raise


__all__: list[str] = []
