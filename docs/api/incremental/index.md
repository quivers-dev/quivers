# Incremental compilation and caching

`quivers.incremental` keeps a project's caches in one persistent directory and runs compilation
and fitting against it: the [store](store.md) holds content-addressed artifacts with a size limit,
the [query engine](queries.md) memoizes compiler stages with red-green invalidation, the
[module build](pipeline.md) checks a module graph incrementally, the [fit cache](fits.md) reuses
fits and runs, [source identity](identity.md) hashes source text, and the
[migration gate](migration_gate.md) checks that migrations preserve core hashes. The semantics is
stated in [Content identity](../../semantics/content-identity.md).

::: quivers.incremental
