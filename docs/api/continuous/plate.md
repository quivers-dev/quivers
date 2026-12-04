# Plates

A [plate](https://en.wikipedia.org/wiki/Plate_notation) indexes draws or observations
that are conditionally independent given their parameters [@koller2009probabilistic; @pyroTensorShapes]
([indexed draws](../../guides/dsl-programs-and-lets.md#indexed-bind-plate)). If the rows
share an uncertain parameter, integrating out that parameter can make the rows dependent.

[`PlateDraw`](#quivers.continuous.plate.PlateDraw) draws one value per element as in
`let v : A <- sample F(...)`. An indexed `observe` uses
[`VectorisedObserve`](#quivers.continuous.plate.VectorisedObserve) to score a column of
responses. Its plate axes identify repeated responses and its
[event axes](../../reference/qvr/probabilistic-programs.md#step-reference) identify components
of one response.

::: quivers.continuous.plate
