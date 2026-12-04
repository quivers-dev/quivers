# `quivers.diagnostics.convergence`

Pass a tensor shaped `(num_chains, num_draws, *event_shape)` to apply the
[convergence diagnostics](../../guides/analysis-fitting-and-diagnostics.md#convergence-diagnostics-for-any-draws)
to any quantity derived from a Markov chain. The same estimators appear on
[`MCMCResult`](../inference/mcmc.md). The implementation follows Vehtari et al. for
rank-normalized split [R-hat](https://mc-stan.org/docs/reference-manual/analysis.html#potential-scale-reduction),
bulk and tail [effective sample size](https://mc-stan.org/docs/reference-manual/analysis.html#effective-sample-size.section),
and Monte Carlo standard errors of the mean, standard deviation, and quantiles
[@vehtari2021rhat]. It uses PyTorch and is tested against ArviZ.

::: quivers.diagnostics.convergence
