# Transforms

To condition a stochastic morphism on evidence, `condition` multiplies its
row by the output likelihoods and renormalizes. The related
[transforms](../../guides/stochastic.md#conditioning-and-bayesian-updates)
form mixtures (`mix`), change weights (`factor`), and renormalize rows
(`normalize`). If the input is unknown, use
[Bayesian inversion](https://en.wikipedia.org/wiki/Bayes%27_theorem) with a
prior over inputs, weighting each by the likelihood of the evidence at that
input [@cho2019disintegration].

::: quivers.stochastic.transforms
