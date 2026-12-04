# Unit likelihoods

For each posterior draw, `UnitLogLikelihood` records a log likelihood for each independent
[unit](../../semantics/programs.md#271-units-and-row-scores). It also records which unit
contains each response row.
[`ModelFit.unit_log_likelihood`](../modeling.md#quivers.modeling.model.ModelFit.unit_log_likelihood)
returns a record for each set of responses that share this grouping.

::: quivers.inference.units
