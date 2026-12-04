# Day Convolution

To evaluate [Day convolution](https://ncatlab.org/nlab/show/Day+convolution) at an output
object, combine the contributions from all pairs of objects whose tensor product maps to that
output [@kelly1982basic]. As a special case, ordinary convolution sums over the ways to split an
index in a discrete [monoid](https://en.wikipedia.org/wiki/Monoid). The
[finite tensor implementation](../../semantics/setting.md#2-v-enriched-relations) uses the join
of the chosen `IdempotentSemiring` to perform this reduction. See
[Day convolution](../../guides/enriched.md#day-convolution) for the construction.

::: quivers.enriched.day_convolution
