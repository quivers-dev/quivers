# Conjugate marginals

For a [Beta prior and Bernoulli observations](../../examples/beta-binomial-ab-test.md), the two
Beta shape parameters increase by the counts of successes and failures. A
[conjugate prior](https://en.wikipedia.org/wiki/Conjugate_prior) has this general property of
leaving the posterior in the prior's family [@bernardo1994bayesian].
[`CollapseHandler`](collapse.md) uses the closed-form marginals defined here.

::: quivers.effects.conjugate
