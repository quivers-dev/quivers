# Renderer registry

The backend and IR node determine which emit function the
[renderer registry](../../semantics/transpile-architecture.md#8-adding-a-new-backend) selects. A
new emitter must produce valid target syntax and
[agree in log density](../../semantics/transpile-correctness/index.md#2-correctness-criterion)
at fixed values.

::: quivers.transpile.renderer_registry
