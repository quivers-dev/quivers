# Traced Monoidal

To feed one output component of a morphism back to a matching input, take its
[trace](https://ncatlab.org/nlab/show/traced+monoidal+category) [@joyal1996traced].
`CompactClosedTrace` takes the trace induced by compact closure. On a finite tensor, it
[identifies the two axes](../../guides/categorical.md#traced-monoidal-structure) and reduces the
diagonal with the `Algebra` 's $\oplus$. The trace axioms hold for a `Semiring`, which the
constructor requires. The functions are `trace` and `partial_trace`.

[`KleeneStarTrace`](#quivers.categorical.traced.KleeneStarTrace) takes [coproducts](https://ncatlab.org/nlab/show/coproduct)
as its monoidal product and sums paths through a feedback block. It is a
[partial trace](../../guides/categorical.md#coproduct-feedback): its method is
defined only when the entire feedback closure is finite
[@malherbe2012partially]. It accepts a [semiring](https://en.wikipedia.org/wiki/Semiring) by its capability: any
[`Semiring`][quivers.core.algebras.Semiring] with a [`Star`][quivers.core.algebras.Star] that establishes the
least-solution law, which includes the Boolean, Gödel, tropical, max-plus, log,
counting, and Markov semirings. Matrices are float32 or float64 in the
algebra's carrier. An undefined closure raises
[`DivergentClosureError`](#quivers.categorical.traced.DivergentClosureError),
and a loop that rounding cannot decide raises
[`UndecidedClosureError`][quivers.core.algebras.UndecidedClosureError].

::: quivers.categorical.traced
