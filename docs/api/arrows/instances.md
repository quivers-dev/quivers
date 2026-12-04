# Arrow Instances

The [arrow](https://en.wikipedia.org/wiki/Arrow_(computer_science)) instances apply the same
[type class operations](../../guides/effects.md#typeclass-hierarchy) to functions (`Function`),
finite weighted relations (`VRel`), and stochastic transitions (`Stochastic`)
[@hughes2000arrows]. Function composition passes a single result to the next function. For
stochastic transitions, composition averages the next output distribution over the intermediate
values and thus requires normalized kernels.

::: quivers.arrows.instances
