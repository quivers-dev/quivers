# `quivers.diagnostics`

For a retained tensor shaped `(num_chains, num_draws, *event_shape)`, the
[convergence estimators](convergence.md) measure mixing and sampling precision.
To check the inference procedure against simulated data from its target program,
use [simulation-based calibration](calibration.md) [@talts2018sbc]. These estimators
require only PyTorch.

Posterior predictive checks compare simulated responses with the observations
[@gelman2013bayesian], and
[model comparison](../../tutorials/python/08-analysis-pipelines.md#model-comparison-with-psis-loo)
scores predictions on held-out observations. The ArviZ adapters in the `diagnostics`
extra turn Quivers records into `xarray.DataTree` objects for `plot_trace`,
`plot_forest`, `plot_ppc`, `loo`, `compare`, and `hdi`.

[Shared posterior analysis](posterior.md) retains draws and raw response scores
from either source or formula fits. Its uncertainty summaries and empirical WAIC
need only PyTorch; MCMC convergence diagnostics require recorded chains.
DataTree conversion and PSIS-LOO use the optional ArviZ dependency.

[Refit cross-validation](cross_validation.md) retains explicit random, grouped, or
stratified partitions and scores held-out likelihoods from existing fitters.
It supports selected folds and joint response, fold, or group prediction units
without requiring ArviZ.

[Contrast summaries](hypothesis.md) analyze derived retained draws, reporting
strict-region probabilities and posterior odds separately from prior-corrected
region Bayes factors. Equality frequencies remain descriptive.

[Density ordinates](density.md) estimate Gaussian KDE log densities from retained
continuous contrasts. Posterior-to-prior ratios have a point-null Bayes-factor
interpretation only under explicit proper-prior and compatible-null declarations.

::: quivers.diagnostics
