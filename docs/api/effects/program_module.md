# Program encoding

In the [Quivers Indexed Effect Core](../qiec/index.md) (QIEC), a Python part of a
`MonadicProgram` step is a `Compute` request on the values that step reads. Its result at a draw
becomes the sampleable argument to `Random.sample`. With the corresponding
[runtime providers](../../reference/qvr/execution-and-tooling.md#runtime-providers), the
[reference machine](../../developer/qiec.md#reference-evaluator) interprets this encoding to
collect the program's
[results and scores](../../reference/qvr/probabilistic-programs.md#running-and-scoring).

::: quivers.effects.program_module
