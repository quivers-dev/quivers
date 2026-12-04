# Weighted Limits

A [weighted limit](https://ncatlab.org/nlab/show/weighted+limit) describes compatible maps into
a diagram, with weights controlling the contribution of each object [@kelly1982basic]. For
parallel morphisms $f_j : A \to B$ indexed by a finite set $J$ and weights $W$, the limit takes
the pointwise meet of the residua $\bigwedge_j [W(j), f_j]$. The weighted
[colimit](https://ncatlab.org/nlab/show/colimit) takes the pointwise join
$\bigvee_j W(j) \otimes f_j$. `weighted_limit_morphisms` and `weighted_colimit_morphisms`
compute these [constructions](../../guides/enriched.md#weighted-limits) over an
`IdempotentSemiring`, whose values form a
[complete lattice](https://en.wikipedia.org/wiki/Complete_lattice). The resulting limit and
colimit satisfy the corresponding universal properties.

::: quivers.enriched.weighted_limits
