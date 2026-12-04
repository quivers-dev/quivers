# Ordered and Zero-Inflated Families

For an ordered response such as low, medium, and high, thresholds on a linear predictor
determine the category probabilities
([ordered families](../../guides/analysis-data-and-formulas.md#ordinal-mixed-models-and-neural-predictors))
[@mccullagh1980regression]. The zero-inflated and hurdle families assign probability to
an [extra zero branch](../../examples/zip-regression.md) and define a distribution for the
other branch [@mullahy1986specification; @mclachlan2000finite]. Their log probabilities use
the stable computations of [@maechler2012log1mexp].

For a proportion that may equal zero or one, an inflated beta distribution
combines point masses at the endpoints with a density between them
[@ospina2010inflated]. An endpoint probability and an interior density are
different quantities, and each contribution is scored against its own measure, discrete or
continuous.

Discrimination defaults to one and must be finite and strictly positive.
The formula frontend additionally provides cumulative, adjacent-category,
stopping-ratio, continuation-ratio, and hurdle-cumulative constructions
through a shared log-probability kernel. Their
[ordinal guide](../../guides/analysis-data-and-formulas.md#ordinal-families-thresholds-and-category-specific-effects)
and [formal laws](../../semantics/programs.md#ordinal-probability-constructions)
distinguish cumulative threshold ordering from unconstrained noncumulative
thresholds and identify the hurdle response codes.

The module gives ordered categorical families, conditional and inline, and the zero-inflated,
hurdle, and mixture distributions that PyTorch does not include.

::: quivers.continuous.ordered

::: quivers.continuous._ordered

::: quivers.continuous._zip_hurdle
