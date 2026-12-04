# Bijectors

Exponentiation maps a real coordinate to a positive one. This changes the volume associated with
a unit of the coordinate, so the density in the new coordinates includes a
[Jacobian correction](https://mc-stan.org/docs/stan-users-guide/reparameterization.html)
[@rezende2015flows; @stanReparameterization]. A bijector implements a differentiable invertible map
and its log absolute Jacobian determinant
([normalizing flows](../../guides/continuous-spaces.md#normalizing-flows)).

Families use bijectors to map unconstrained parameters to their support.
[`TransformReparam`](../effects/reparam.md) uses the same interface to change a site's
parameterization.

::: quivers.continuous.bijectors
