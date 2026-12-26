"""Serialize access to worker-local resources across suspended Python calls."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from importlib import import_module


# A worker owns its modules and MEMFS. While one Python call is suspended
# in pyjs.run_sync, another can enter the same interpreter on the same OS
# thread. Neither flock nor a thread's reentrant import lock sees that race.
_active: dict[tuple[str, str], asyncio.Event] = {}
_imports: ContextVar[frozenset[str]] = ContextVar("imports", default=frozenset())


@contextmanager
def worker_lock(kind: str, name: str) -> Iterator[None]:
    """Wait for the current owner only if another call has yielded mid-operation."""
    if kind == "import" and name in _imports.get():
        # Let importlib handle cycles in this call as usual.
        yield
        return

    key = kind, name
    while (busy := _active.get(key)) is not None:
        import_module("pyjs").run_sync(busy.wait())
    done = _active[key] = asyncio.Event()
    token = _imports.set(_imports.get() | {name}) if kind == "import" else None
    try:
        yield
    finally:
        if token is not None:
            _imports.reset(token)
        del _active[key]
        done.set()
