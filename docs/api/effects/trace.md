# Traces

For each [sample site](../../guides/inference-foundations.md#trace-and-sample-sites) a run
reaches, `TraceHandler` saves the value used at that site and its log density. Inspect these
values or
[replay them in another run](../../tutorials/python/05-variational-inference.md#tracing-the-model).
A different input or handler stack may change the trace.

::: quivers.effects.trace_handler
