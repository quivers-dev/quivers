# `quivers.qiec`

Every executable QVR declaration elaborates to a computation in the Quivers Indexed Effect Core
(QIEC). Since its [types, index constraints, and effect requests](../../semantics/typing.md#4-qiec-kinds-and-types)
are explicit, [execution and transpilation](../../reference/qvr/index.md#compilation-and-execution-map)
can read the same checked term. This package defines those terms and re-exports the checker, the
serialization codec, and the [reference machine](../../developer/qiec.md#reference-evaluator).

::: quivers.qiec
