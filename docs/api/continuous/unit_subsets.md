# Subsampled units

When a score sums contributions over [units](../../semantics/programs.md#271-units-and-row-scores),
a weighted subset of whole units gives an unbiased estimate
([subsampled units](../../semantics/programs.md#274-subsampled-units)).
`unit_coefficients` obtains each weight from the run's subsampled plates.
It rejects a selection that splits a unit.

::: quivers.continuous.unit_subsets
