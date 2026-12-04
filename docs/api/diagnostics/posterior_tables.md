# `quivers.diagnostics.posterior_tables`

These functions implement brms's `posterior_summary`, `posterior_interval`,
`predictive_interval`, and `posterior_table` for retained `(chain, draw, ...)`
draws [@burkner2017brms]. They pool draws across chains and discard missing values
separately for each coordinate, as in R's `na.rm = TRUE`. Quantiles use type 7
linear interpolation between order statistics. Robust dispersion uses the median
absolute deviation scaled by 1.4826, as in R's `mad`.

Each `SummaryTable` labels the rows and statistic columns and retains a component
axis for three-way arrays. The
[analysis guide](../../guides/analysis-fitting-and-diagnostics.md#brms-summaries-residuals-and-predictive-criteria)
shows the fit methods that call these functions.

::: quivers.diagnostics.posterior_tables
