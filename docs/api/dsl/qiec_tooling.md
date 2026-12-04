# QIEC tooling

A checker or editor can use a source location to look up a corresponding declaration, name, or
type in the [Quivers Indexed Effect Core](../qiec/index.md) (QIEC). This metadata connects
checks to their
[diagnostics](../../tutorials/qvr/13-release-workflow.md#4-use-target-diagnostics-while-editing)
and supports
[language server queries](../../reference/qvr/execution-and-tooling.md#language-server-features).

!!! note "Internal module"
    This module is an implementation detail of the compiler and its
    tooling. Its `__all__` is empty, so none of the names below are
    part of the public API, and they may change without notice.

::: quivers.dsl.qiec_tooling
