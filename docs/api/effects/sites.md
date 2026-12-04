# Sampleables

A `MonadicProgram` step carries a `ContinuousMorphism` and its input tensor. `TorchSampleable`
packages this pair as the argument to the [Quivers Indexed Effect Core](../qiec/index.md) (QIEC)
request `Random.sample`. Prelude handlers use it to sample and score at a
[site](../../guides/inference-foundations.md#trace-and-sample-sites). A strategy or a
[trace](../../tutorials/python/05-variational-inference.md#tracing-the-model) can also read the
underlying morphism and input.

::: quivers.effects.sites
