# Reparameterization

Under a
[location and scale transform](../../tutorials/qvr/03-hierarchical.md#non-centered-parameterization),
a Normal draw is represented by a standard Normal draw multiplied by the scale and shifted by
the location [@papaspiliopoulos2007parametrization]. To preserve the target distribution,
express the prior and observation scores in the new coordinates and include any
[Jacobian correction](../continuous/bijectors.md). Neural transport learns coordinates intended
to simplify the posterior geometry before Markov chain Monte Carlo (MCMC) [@hoffman2019neutra].

Reparameterization strategies for individual sample sites.

::: quivers.effects.reparam
