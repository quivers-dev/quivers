# Flows

To score a value under a
[normalizing flow](https://en.wikipedia.org/wiki/Flow-based_generative_model), pass it back
through the invertible maps, evaluate the base density, and multiply by the absolute Jacobian
determinants of the inverse maps [@rezende2015flows]
([normalizing flows](../../guides/continuous-spaces.md#normalizing-flows)). `ConditionalFlow`
uses `AffineCouplingLayer` maps for a conditional distribution [@dinh2017realnvp].

::: quivers.continuous.flows
