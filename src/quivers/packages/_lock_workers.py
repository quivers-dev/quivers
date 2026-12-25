"""Check independent lockfile modules in spawned interpreters."""

from __future__ import annotations

import base64
import json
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


def _check_snapshot(snapshot: str, assignment: str) -> str:
    """Run one browser worker's share of the ordinary lock checks."""
    data = json.loads(snapshot)
    for name, content in data["files"].items():
        target = Path(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(base64.b64decode(content))
    _initialize(Path(data["root"]), Path(data["stdlib"]), data["resolution"])
    return json.dumps({path: _check(path) for path in json.loads(assignment)})


def _browser_checks(
    workspace: Workspace, resolution: Resolution, paths: tuple[str, ...], workers: int
) -> dict[str, tuple[tuple[str, ...], str] | None]:
    """Copy the resolved modules into isolated interpreters, once per assignment."""
    from importlib import import_module

    from quivers.dsl.modules.loader import MODULE_SUFFIXES, STANDARD_LIBRARY_ROOT
    from quivers.packages.manifest import MANIFEST_NAME

    files = {}
    for package in (resolution.root, *resolution.packages):
        root = package.module_root()
        if (
            package.source == "builtin"
            and root.resolve() == STANDARD_LIBRARY_ROOT.resolve()
        ):
            continue
        candidates = [Path(package.directory) / MANIFEST_NAME]
        for module in package.module_paths():
            stem = root.joinpath(*module.split("."))
            candidates.extend(stem.with_suffix(suffix) for suffix in MODULE_SUFFIXES)
        for file in candidates:
            if file.is_file():
                files[str(file)] = base64.b64encode(file.read_bytes()).decode("ascii")
    snapshot = json.dumps(
        {
            "root": str(workspace.root),
            "stdlib": str(workspace.standard_library_root),
            "resolution": resolution.model_dump_json(),
            "files": files,
        }
    )
    pending = tuple(dict.fromkeys(paths))
    request = json.dumps(
        {
            "snapshot": snapshot,
            "recipes": [
                json.dumps(pending[i::workers])
                for i in range(min(workers, len(pending)))
            ],
        }
    )
    run_sync = import_module("pyjs").run_sync
    reply = json.loads(run_sync(import_module("js").quiversLockChecks(request)))
    if "error" in reply:
        raise RuntimeError(f"lock worker {reply['index']} failed: {reply['error']}")
    results = {}
    for records in reply["results"]:
        for path, result in json.loads(records).items():
            results[path] = None if result is None else (tuple(result[0]), result[1])
    if set(results) != set(pending):
        raise RuntimeError("Incomplete browser lock check results")
    return results


@contextmanager
def lock_workers(
    workspace: Workspace,
    resolution: Resolution,
    paths: tuple[str, ...],
    jobs: int,
) -> Iterator[Callable[[str], LockCheck]]:
    """Queue independent checks and expose their results in the caller's order."""
    workers = min(jobs, len(paths))

    def checked(path: str, result: tuple[tuple[str, ...], str] | None) -> LockCheck:
        if result is None:
            built = workspace.build_module(path, resolution)
            return LockCheck(built.holes, built.pin())
        holes, pin = result
        return LockCheck(holes, LockedModule.model_validate_json(pin))

    if sys.platform == "emscripten":
        results = _browser_checks(workspace, resolution, paths, workers)
        yield lambda path: checked(path, results.get(path))
        return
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
            return checked(path, result)

        try:
            yield read
        except BaseException:
            pool.terminate_workers()
            raise


__all__: list[str] = []
