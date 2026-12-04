# Productions

A grammar written as a deduction has rules and lexical entries. Each is a
production whose left-hand side is the category in its conclusion. With
`normalize=lhs`, all productions for one left-hand side form a probability
distribution, as in a
[probabilistic context-free grammar](https://en.wikipedia.org/wiki/Probabilistic_context-free_grammar)
[@booth1973applying; @chi1998estimation]. The
[deduction guide](../../guides/deduction.md#production-probabilities-per-left-hand-side)
defines those groups for each rule form and states when normalization is refused.

[`DeductionSystem.production_groups`](agenda.md#quivers.stochastic.agenda.DeductionSystem.production_groups)
returns the groups.
[`DeductionSystem.production_log_probs`](agenda.md#quivers.stochastic.agenda.DeductionSystem.production_log_probs)
returns the log probability within its group for each production.

::: quivers.stochastic.productions
