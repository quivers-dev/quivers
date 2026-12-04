# Deduction elaboration

Elaborating a
[deduction declaration](../../reference/qvr/generated-computations.md#deduction-declarations)
produces [Quivers Indexed Effect Core](../qiec/index.md) (QIEC) families, handlers, and
computations. The
[generated effects](../../tutorials/qvr/11-parsing-and-search.md#3-see-the-generated-effects)
are part of that interface. The [developer note](../../developer/qiec.md#qvr-surface) enumerates
the resulting core declarations.

!!! note "Internal module"
    This module is an implementation detail of the compiler and its
    tooling. Its `__all__` is empty, so none of the names below are
    part of the public API, and they may change without notice.

::: quivers.dsl.deduction_elaboration
