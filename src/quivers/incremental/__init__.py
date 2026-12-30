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

from quivers.incremental.engine import (
    backend_identities,
    compiler_identity,
    dependency_identities,
    engine_identity,
    required_distributions,
    source_fingerprint,
)
from quivers.incremental.fits import (
    ArrayLike,
    CachedRun,
    ExternalValue,
    FitCache,
    FitCacheError,
    FitCacheEvent,
    FitKey,
    FitKind,
    KeyedDigest,
    entry_source_digest,
    program_source_digest,
    value_digest,
)
from quivers.incremental.identity import (
    IdentityError,
    ProgramIdentity,
    SourceHash,
    StatementHash,
    check_source,
    entry_statements,
    entry_statements_digest,
    head_grammar,
    identify,
    source_hash,
    statement_hashes,
    statements_digest,
)
from quivers.incremental.migration_gate import (
    CORPUS_ROOTS,
    GateHop,
    HopOutcome,
    HopStatus,
    InvarianceReport,
    check_migration_invariance,
    corpus_files,
    default_hops,
)
from quivers.incremental.pipeline import (
    ImportEdges,
    ModuleBuild,
    Specialization,
    specialization_key,
)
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
    "ArrayLike",
    "CACHE_DIRECTORY_VARIABLE",
    "CACHE_FORMAT",
    "CORPUS_ROOTS",
    "DEFAULT_MAX_BYTES",
    "PROJECT_MARKERS",
    "ArtifactStore",
    "CachedRun",
    "ExternalValue",
    "FitCache",
    "FitCacheError",
    "FitCacheEvent",
    "FitKey",
    "FitKind",
    "GateHop",
    "HopOutcome",
    "HopStatus",
    "IdentityError",
    "ImportEdges",
    "Input",
    "InvarianceReport",
    "KeyedDigest",
    "ModuleBuild",
    "NamespaceUsage",
    "ProgramIdentity",
    "Query",
    "QueryAction",
    "QueryCodec",
    "QueryEngine",
    "QueryError",
    "QueryEvent",
    "QueryTable",
    "SourceHash",
    "Specialization",
    "StatementHash",
    "StoreEntry",
    "StoreError",
    "StoreUsage",
    "bytes_fingerprint",
    "check_migration_invariance",
    "check_source",
    "corpus_files",
    "entry_statements",
    "entry_statements_digest",
    "default_cache_directory",
    "default_hops",
    "backend_identities",
    "compiler_identity",
    "dependency_identities",
    "engine_identity",
    "required_distributions",
    "source_fingerprint",
    "find_project_root",
    "head_grammar",
    "identify",
    "source_hash",
    "specialization_key",
    "statement_hashes",
    "statements_digest",
    "entry_source_digest",
    "program_source_digest",
    "value_digest",
]
