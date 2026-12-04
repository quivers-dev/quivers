# Bayesian Wrap

The `MonadicProgram` returned by `nuts_program_from_deduction` scores the chart
weight $Z(s_n; \mathbf{w})$ of each sentence $s_n$ and puts an isotropic Normal
prior on the learnable log weights $\mathbf{w}$. Its log joint is
$-\tfrac{1}{2\sigma^2}\lVert \mathbf{w} \rVert^2 + \sum_n \log Z(s_n; \mathbf{w})$.
Fit it with [`MCMC`](../../inference/mcmc.md#quivers.inference.mcmc.MCMC) or a
[guide](../../../guides/inference-svi.md#guides-variational-families) for stochastic variational
inference.

For a globally normalized log-linear model, the joint gives the posterior
$p(\mathbf{w} \mid S)$ after normalization. For a locally normalized PCFG, the
module docstring identifies the sentence normalizer by which the joint differs
from the posterior. In either case the joint must have finite, positive total
mass to define a posterior.

::: quivers.stochastic.deduction.bayes
