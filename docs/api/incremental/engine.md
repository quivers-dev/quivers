# Engine identity

An engine digest records which version of the engine computed an artifact. The
[fit cache](fits.md) and the persisted [meta-phase library](../dsl/meta.md) include it in their
keys, so a different engine computes its own entries.

::: quivers.incremental.engine
