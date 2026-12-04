# Plan

[`Lower`](../../semantics/transpile-architecture.md#4-lower-module-ir) starts from a checked
[Quivers Indexed Effect Core](../qiec/index.md) (QIEC) module and collects the declarations and
dependencies needed to render it. Before emitting any source, the target checks that it supports
the plan and names the responsible operation if it rejects the model.

::: quivers.transpile.plan
