# Program runtime

Both `sample_program` and `run_program` [invoke an entry](../../reference/qvr/execution-and-tooling.md#run-an-entry)
on the [reference machine](../../developer/qiec.md#reference-evaluator) and return its
[value and log joint density](../../reference/qvr/probabilistic-programs.md#running-and-scoring).
`sample_program` draws values at sites the caller leaves unset. `run_program` replays a value
at every site.

::: quivers.qiec.program_runtime
