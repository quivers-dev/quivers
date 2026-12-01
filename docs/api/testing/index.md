# Testing

`quivers.testing` runs the [in-language tests](../../reference/qvr/testing.md) of QVR modules:
their `test`, `property` and `example` declarations and the examples written in their doc
comments. [`run_paths`](#quivers.testing.runner.run_paths) discovers modules and packages and runs
every test on the reference machine; [`mutate_module`](mutation.md#quivers.testing.mutation.mutate_module)
runs a module's tests against every mutant of its code. The meaning of a test, an exact run, and a
mutation run is stated in [Tests and exact evaluation](../../semantics/testing.md).

::: quivers.testing.runner
