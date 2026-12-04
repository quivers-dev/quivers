# QIEC diagnostics

A rejected elaboration raises `QiecDiagnosticError` with its source location and a
[stable diagnostic code](../../reference/qvr/execution-and-tooling.md#stable-diagnostic-families).
The code distinguishes an error in the source from a valid construction that the
[requested path](../../tutorials/qvr/13-release-workflow.md#4-use-target-diagnostics-while-editing)
cannot run. These diagnostics come from the [Quivers Indexed Effect Core](../qiec/index.md)
(QIEC) elaboration.

::: quivers.dsl.qiec_diagnostics
