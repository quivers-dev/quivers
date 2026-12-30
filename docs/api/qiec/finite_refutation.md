# Finite refutations

A [`FiniteRefutation`][quivers.qiec.finite_refutation.FiniteRefutation] is a certificate that a
deduction derives a goal from no number of rule uses. It holds a finite model of the terms and a
set of judgment states that contains the inputs, is closed under every rule, and lacks the goal.
[`refutation_defect`][quivers.qiec.finite_refutation.refutation_defect] checks one against the
rules. The [reference for budgets](../../reference/qvr/composable-deductions.md#refutation-by-a-finite-model)
describes when a query is answered this way.

::: quivers.qiec.finite_refutation
