# Kan Extensions

For a finite `ObjectMap`, the fiber over a point consists of all inputs that map to it.
[`left_kan`](../../guides/enriched.md#kan-extensions) joins the values over each fiber in the
[lattice](https://en.wikipedia.org/wiki/Lattice_(order)) of an `IdempotentSemiring), and `
right_kan` takes their meet. Along a `Projection`, the left extension thus reduces over the
forgotten coordinate. This implements
[Kan extensions](https://ncatlab.org/nlab/show/Kan+extension) along a
[functor](https://ncatlab.org/nlab/show/functor) between discrete categories, including
projections and inclusions [@maclane1998categories; @kelly1982basic].

::: quivers.enriched.kan_extensions
