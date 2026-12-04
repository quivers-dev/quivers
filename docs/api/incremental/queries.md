# Query engine

The query engine memoizes intermediate results and uses red-green verification to determine
which entries an edit invalidates. Early cutoff stops propagation when a recomputed result
agrees with its previous value. The cache persists results and logs the steps of a run.

::: quivers.incremental.queries
