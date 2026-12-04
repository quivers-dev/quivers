# `quivers.diagnostics.comparison`

[Leave-one-out (LOO) comparison](../../tutorials/python/08-analysis-pipelines.md#model-comparison-with-psis-loo)
evaluates the prediction for each observation from a fit to the other observations
[@vehtari2017loo]. Pareto-smoothed importance sampling (PSIS) approximates that calculation
with the existing [posterior draws](../../tutorials/qvr/08-diagnostics-and-comparison.md#convergence-diagnostics)
and flags unstable weights [@vehtari2024psis]. Stacking uses the predictions to estimate
weights for combining several models [@yao2018stacking].

`compare` uses ArviZ to compute the pointwise scores and compare named
`PosteriorAnalysis` objects or DataTrees. Retained analyses reuse their raw
likelihoods. Analyses in one comparison must agree on observed responses and
score units. Variational analyses retain their provenance and use relative
efficiency one. The approximation error of the guide remains in the result.
The [shared analysis API](posterior.md) describes the retained tensors.

::: quivers.diagnostics.comparison

## Bridge sampling

`quivers.diagnostics.bridge` estimates marginal likelihoods by bridge sampling
[@meng1996simulating] as the R `bridgesampling` package does
[@gronau2017tutorial; @gronau2020bridgesampling], with the normal and warp-3
[@meng2002warp] proposals, the package's effective sample size, iteration and
restart, and the approximate relative mean-squared error of
@fruhwirth2004estimating. The fit methods are described in the
[analysis guide](../../guides/analysis-fitting-and-diagnostics.md#marginal-likelihoods-by-bridge-sampling).

::: quivers.diagnostics.bridge
