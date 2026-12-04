# Incremental compilation and caching

The [artifact store](store.md) gives a project one size-limited directory for persistent caches.
Compilation uses the [query engine](queries.md) to memoize individual stages and the
[module build](pipeline.md) to check the graph of imports. Fitting reuses prior runs through the
[fit cache](fits.md). [Source identity](identity.md) records the hashes of the source, and the
[migration gate](migration_gate.md) verifies that migrations keep the core hashes. See
[Content identity](../../semantics/content-identity.md) for the corresponding semantics.

::: quivers.incremental
