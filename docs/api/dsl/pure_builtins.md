# Pure builtins

The lowering to the [Quivers Indexed Effect Core](../qiec/index.md) (QIEC) chooses a
[pure builtin](../../reference/qvr/types-and-indexed-families.md#pure-expressions) from its
argument types. This choice fixes the operation to execute or translate. The builtin computes
from its arguments without requesting an effect, so a call with random inputs can still produce
a random value.

!!! note "Internal module"
    This module is an implementation detail of the compiler and its
    tooling. Its `__all__` is empty, so none of the names below are
    part of the public API, and they may change without notice.

::: quivers.dsl.pure_builtins
