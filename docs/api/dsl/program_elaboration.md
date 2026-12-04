# Program elaboration

When a source program [elaborates](../../semantics/typing.md#8-program-elaboration) to a
[Quivers Indexed Effect Core](../qiec/index.md) (QIEC) computation, these functions resolve its
names and dependencies. The clauses here determine how
[draws, observations, and deterministic bindings](../../reference/qvr/probabilistic-programs.md#step-reference)
become core operations.

!!! note "Internal module"
    This module is an implementation detail of the compiler and its
    tooling. Its `__all__` is empty, so none of the names below are
    part of the public API, and they may change without notice.

::: quivers.dsl.program_elaboration
