# Deduction Primitives

In a [deductive computation](../../../semantics/grammar.md#6-chart-denotation),
`Axiom` introduces initial facts, `Deduction` describes rule applications,
`Goal` identifies the target conclusions, and `Schedule` determines the processing
order [@shieber1995principles]. The `DeductiveSystem` protocol brings those
choices together. This lets a caller change scheduling or weighting while
retaining the same rules and goal.

The DSL compiler uses the agenda-based `DeductionSystem` in
[`quivers.stochastic.agenda`](../agenda.md). Custom deductions and the
[inside algorithm](../inside.md) use the same primitives.

::: quivers.stochastic.deduction.primitives
