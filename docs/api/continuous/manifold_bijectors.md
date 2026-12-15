# Manifold Bijectors

Bijectors from real coordinates onto the Stiefel manifold, the rotation group and the cone of
symmetric positive-definite matrices, with the constraints that inference reads to sample a
latent on them. They implement the [`Bijector`][quivers.continuous.bijectors.Bijector] interface,
so a [`Pushforward`][quivers.continuous.measure.Pushforward] accepts them.

::: quivers.continuous.manifold_bijectors

## Positive-definite transform

::: quivers.continuous._matrix.PositiveDefiniteTransform
    options:
      heading_level: 3
