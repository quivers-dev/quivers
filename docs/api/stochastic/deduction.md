# Deduction Systems

A [weighted deduction system](../../guides/deduction.md#the-framework) applies
inference rules to weighted premises and combines derivation weights in a
[semiring](https://en.wikipedia.org/wiki/Semiring) [@shieber1995principles; @goodman1999semiring].
The package re-exports the deduction model and abstract primitives. Fitting
optimizes rule weights, the Bayesian wrapper places priors on those weights,
and forward sampling uses the normalized distribution over sentences of a fixed
length.

| Submodule | Job |
|---|---|
| [`primitives`](deduction/primitives.md) | Abstract building blocks (`Axiom`, `Deduction`, `Goal`, `Schedule`, `DeductiveSystem`), used mainly to write new deduction classes. |
| [`fit`](deduction/fit.md) | Gradient fitting of point estimates (MAP or MLE) of the learnable log weights. |
| [`bayes`](deduction/bayes.md) | A `MonadicProgram` over the learnable log weights whose posterior No-U-Turn Sampler (NUTS) or stochastic variational inference (SVI) can target. |
| [`sample`](deduction/sample.md) | Exact forward sampling of yields of a given length from the chart's distribution. |

::: quivers.stochastic.deduction
