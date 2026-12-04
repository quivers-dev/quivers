# Resolution

The compiler resolves an `ObjectExpr` to a runtime `SetObject` or `ContinuousSpace` in
[one traversal](../../semantics/types-and-spaces.md#6-resolution-in-code). A mixed
[product](../../guides/core.md#productset-and-coproductset) such as `Real 3 * Token` becomes a
`ProductSpace` whose real component and finite index stay distinct.

!!! note "Internal module"
    This module is an implementation detail of the compiler and its
    tooling. Its `__all__` is empty, so none of the names below are
    part of the public API, and they may change without notice.

::: quivers.dsl.compiler.resolution
