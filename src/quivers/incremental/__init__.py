"""Incremental compilation, persistent caches, and fit caching.

Three layers share one project cache directory:

- [`ArtifactStore`][quivers.incremental.store.ArtifactStore]: a persistent,
  size-limited, content-addressed store, ``.qvr/cache`` at the project root;
- [`QueryEngine`][quivers.incremental.queries.QueryEngine]: memoized
  compiler queries with red-green invalidation and early cutoff, optionally
  persisted in the store;
- [`FitCache`][quivers.incremental.fits.FitCache]: fits and runs keyed by
  content hashes, so a refactor that leaves the checked core unchanged
  reuses an earlier fit.

Every key that depends on the engine includes
[`engine_identity`][quivers.incremental.engine.engine_identity].
"""

from quivers.incremental.engine import engine_identity
from quivers.incremental.queries import (
    Input,
    Query,
    QueryAction,
    QueryCodec,
    QueryEngine,
    QueryError,
    QueryEvent,
    QueryTable,
    bytes_fingerprint,
)
from quivers.incremental.store import (
    CACHE_DIRECTORY_VARIABLE,
    DEFAULT_MAX_BYTES,
    ArtifactStore,
    StoreEntry,
    StoreError,
    StoreUsage,
    default_cache_directory,
    find_project_root,
)

from quivers.incremental.store import (
    CACHE_FORMAT,
    PROJECT_MARKERS,
    NamespaceUsage,
)

__all__ = [
    "CACHE_DIRECTORY_VARIABLE",
    "DEFAULT_MAX_BYTES",
    "ArtifactStore",
    "Input",
    "Query",
    "QueryAction",
    "QueryCodec",
    "QueryEngine",
    "QueryError",
    "QueryEvent",
    "StoreEntry",
    "StoreError",
    "StoreUsage",
    "bytes_fingerprint",
    "default_cache_directory",
    "engine_identity",
    "find_project_root",
]
__all__ += [
    "CACHE_FORMAT",
    "PROJECT_MARKERS",
    "NamespaceUsage",
    "QueryTable",
]
