# Inline Distribution Builders

For an [inline family call](../../guides/dsl-programs-and-lets.md#inline-distributions)
with literal arguments, the compiler calls a `make_fixed_*` factory to build a
[`FixedDistribution`](#quivers.continuous.inline.FixedDistribution). If at least one
argument depends on a binding, as `loc=beta * x` does, it builds a
[`MixedInlineDistribution`](#quivers.continuous.inline.MixedInlineDistribution). For
instance, in `let x <- sample Normal(loc=mu, scale=1.0)` the morphism reads `mu`
from its stacked input and retains the literal scale.
This is how [a later draw reads a value from an earlier one](../../reference/qvr/probabilistic-programs.md#step-reference).
Both types can also be constructed directly in Python.

::: quivers.continuous.inline

::: quivers.continuous.inline.ParameterDomain

::: quivers.continuous.supports
