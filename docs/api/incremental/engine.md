# Engine identity

The digest of the engine that computes cached artifacts. The [fit cache](fits.md) and the
persisted [meta-phase library](../dsl/meta.md) key their entries by it, so an artifact is reused
only by the engine that computed it.

::: quivers.incremental.engine
