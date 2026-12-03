# Day Convolution

[Day convolution](https://ncatlab.org/nlab/show/Day+convolution) combines two presheaves over a
monoidal category by summing, for each requested output object, the contributions of every pair of
objects whose tensor product maps to it [@kelly1982basic]
([Day convolution](../../guides/enriched.md#day-convolution)). Ordinary convolution, which sums
over every way of splitting an index, is the case of a discrete [monoid](https://en.wikipedia.org/wiki/Monoid). Here presheaves and
morphisms are [finite tensors](../../semantics/setting.md#2-v-enriched-relations), and the chosen
`IdempotentSemiring` fixes how the contributions combine, through its join.

::: quivers.enriched.day_convolution
