# Kernel IR

`IRQiecModule` preserves a checked [Quivers Indexed Effect Core](../qiec/index.md) (QIEC) module
in typed [intermediate form](../../semantics/transpile-architecture.md#2-the-ir). Because the
computations retain their dependencies, each renderer can inspect the effects and indexed
operations reachable from the program.

::: quivers.transpile.qiec_ir
