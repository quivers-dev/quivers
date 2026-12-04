# Conditional effects

[`prediction_grid`](#quivers.diagnostics.conditional.prediction_grid) combines effect
coordinates with explicit conditions or empirical reference rows.
`BayesianFit.conditional_effects` evaluates the resulting grid in one posterior
prediction request. If draws are already available, pass them to `PredictionGrid.result`
with their chain, draw, and row axes and provenance.

`ConditionalEffects.draws` retains joint point dependence. Conditional grids
have `(chain, draw, point, condition, *event)` axes; empirical grids reduce the
reference rows within each draw and have `(chain, draw, point, *event)` axes.
`summary` and `analysis` delegate to the common posterior diagnostics. Neither
creates convergence statistics for variational or independent prior draws.
The [guide](../../guides/conditional-effects.md) explains conditioning,
empirical weights, grouping policies, and allocation limits.

::: quivers.diagnostics.conditional
