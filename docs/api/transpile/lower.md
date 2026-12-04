# Lowering support

To build a plan, the
[lowering pass](../../semantics/transpile-architecture.md#4-lower-module-ir) reads tables of
object shapes and bounds, distribution family sentinels, and argument constraints and resolves
them to wire forms. [`Lower`][quivers.transpile.Lower] is the public entry point for the pass.

::: quivers.transpile.lower
