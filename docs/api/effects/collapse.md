# Collapse

With a [Beta prior and Bernoulli observations](../../examples/beta-binomial-ab-test.md),
inference can integrate out the success probability and score the observations directly.
`CollapseHandler` carries out that marginalization [@bernardo1994bayesian]. The parent
contributes no separate term to the joint. The observation receives the log density of the
closed-form marginal given by the pair's [conjugacy](conjugate.md).

::: quivers.effects.collapse
