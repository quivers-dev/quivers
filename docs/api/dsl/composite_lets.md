# Composite lets

Before lowering a program to the [checked core](../../guides/dsl-overview.md#one-checked-core),
these helpers give supported composite let-expressions a common AST form. The normalized form
exposes their dependencies to later stages.

!!! note "Internal module"
    This module is an implementation detail of the compiler and its
    tooling. Its `__all__` is empty, so none of the names below are
    part of the public API, and they may change without notice.

::: quivers.dsl.composite_lets

::: quivers.dsl.plated_programs
