# Execution

[Running a module](../../reference/qvr/execution-and-tooling.md#run-an-entry) begins by looking up
a checked entry and binding its arguments. A `RuntimeProvider` attaches the process-local handlers
and type validators before the evaluator runs the body. If a checked module cannot run, compare
the [entry signature](../../tutorials/qvr/13-release-workflow.md#2-inspect-the-public-boundary)
with the available providers to identify the required services.

::: quivers.qiec.execution
