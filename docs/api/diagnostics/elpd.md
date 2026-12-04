# `quivers.diagnostics.elpd`

An `ELPDEstimate` follows R's `loo` representation for expected log pointwise
predictive density (ELPD) [@vehtari2017loo]. It records the estimate, effective
parameter count, and deviance-scale criterion with standard errors, pointwise
terms, and the Pareto diagnostics of PSIS-based estimates [@vehtari2024psis].

ArviZ computes PSIS, comparisons, and stacking weights [@yao2018stacking].
The functions here add the difference estimator for subsampled PSIS-LOO
[@magnusson2020leave], expectations from precomputed PSIS weights, and the
leave-one-out R-squared used by brms [@gelman2019rsquared]. The
[analysis guide](../../guides/analysis-fitting-and-diagnostics.md#leave-one-out-criteria)
shows how to obtain these estimates from a fit.

::: quivers.diagnostics.elpd
