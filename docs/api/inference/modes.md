# Posterior modes and Laplace approximations

[`posterior_mode`][quivers.inference.modes.posterior_mode] maximizes a
program's log joint over its latents by L-BFGS in their unconstrained
coordinates, and
[`laplace_approximation`][quivers.inference.modes.laplace_approximation]
expands the log density of those coordinates to second order about its
maximum, giving a Gaussian approximation of the posterior and the
[Laplace estimate](https://en.wikipedia.org/wiki/Laplace%27s_approximation)
of the log evidence. The experiment methods `infer map` and `infer laplace`
and the `laplace` evidence estimator
([`quivers.experiments.evidence`][quivers.experiments.evidence]) are built on
them.

::: quivers.inference.modes
