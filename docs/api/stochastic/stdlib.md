# Deduction Library

A DSL call `parse(NAME)` first searches `STDLIB_DEDUCTIONS`, then the module's
declared deductions. The registry holds `DeductionSystem` instances for
[weighted deduction](../../guides/deduction.md#pre-registered-stdlib) tasks
including categorial grammar recognition, type checking,
[Datalog](https://en.wikipedia.org/wiki/Datalog) closure, shortest paths,
hidden Markov models, and edit distance. The
[semiring](https://en.wikipedia.org/wiki/Semiring) of each registered system
determines the interpretation of its result, for instance reachability, path
cost, or log weight.

::: quivers.stochastic.stdlib
