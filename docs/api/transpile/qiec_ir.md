# Kernel IR

`lower_qiec_ir` retains a checked [Quivers Indexed Effect Core](../qiec/index.md)
(QIEC) module in `IRQiecCheckedModule`. Its `module` is a typed graph that the
reference evaluator can run. The graph has the same form before and after a
round-trip through `to_data` and `from_data`, or their JSON equivalents.

`project_for_target` builds the renderer's `IRQiecModule`. This projection may
discharge handlers and omit native-only declarations outside the selected program's
scope. The checked IR keeps those declarations and their dependencies.

::: quivers.transpile.qiec_ir
