# Continuous Morphisms

A [`ContinuousMorphism`](../../guides/continuous-spaces.md#continuousmorphism)
represents a conditional distribution over discrete or continuous spaces. It draws
an output given an input, and `log_prob` evaluates the mass or density of a given
output. To sample a composite, draw the intermediate value and then the final
one. The output density sums or integrates over the intermediate value, as in
the composition of [Markov kernels](https://en.wikipedia.org/wiki/Markov_kernel)
[@giry1982categorical; @fritz2020synthetic].

::: quivers.continuous.morphisms
