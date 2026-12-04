# Log-Space Families

A [Beta](https://en.wikipedia.org/wiki/Beta_distribution) or
[Gamma](https://en.wikipedia.org/wiki/Gamma_distribution) with a small shape parameter
can put most of its mass close enough to zero that an ordinary floating-point
transformation loses the tails. [`LogitBeta`](#quivers.continuous.log_space.LogitBeta)
represents the [logit](https://en.wikipedia.org/wiki/Logit) of a Beta variable.
[`LogGamma`](#quivers.continuous.log_space.LogGamma) represents the log of a Gamma
variable. Both have exact densities on the real line and draw directly in log space.
See the [continuous families guide](../../guides/continuous-families.md#log-space-families-for-small-shapes)
for the parameter ranges these families address.

::: quivers.continuous.log_space
