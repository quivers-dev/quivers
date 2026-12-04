# Testing

QVR modules can declare [tests, properties, and examples](../../reference/qvr/testing.md),
including examples in doc comments. [`run_paths`](#quivers.testing.runner.run_paths) finds
modules and packages and executes their tests on the reference machine. To determine which
changes the tests detect, [`mutate_module`](mutation.md#quivers.testing.mutation.mutate_module)
repeats the suite for each mutant of a module.
[Tests and exact evaluation](../../semantics/testing.md) defines the ordinary and mutation runs.

::: quivers.testing.runner
