# Predictive

`Predictive` draws latents from a fitted guide or a Markov chain Monte Carlo (MCMC) chain, then
[runs the model forward](../../guides/inference-svi.md#predictive-sampling) from each draw and
records every site. A predicted
[regression response](../../tutorials/python/05-variational-inference.md#building-a-model), for
instance, reflects both uncertainty in the coefficients and variation around the regression mean
[@gelman2013bayesian]. Compare these draws with observed values or summarize them with
predictive intervals.

`posterior_expectations` instead reads each response's native conditional law
at the retained joint posterior draws. Recorded chains keep separate chain and
draw axes; categorical and ordinal responses return category probabilities.
Other responses use the shared analytic or explicitly budgeted finite-mean
policy. Upstream observed and lexical values remain conditioned, and observed
densities are disabled during this replay. Exact Scan occurrences and their
execution order follow the raw likelihood collector's addressing convention.
See [source conditional effects](../../guides/conditional-effects.md#expected-responses-from-qvr-source)
for the checked model adapter and row-axis contract.

::: quivers.inference.predictive
