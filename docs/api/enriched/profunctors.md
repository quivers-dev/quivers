# Profunctors

A [profunctor](https://ncatlab.org/nlab/show/profunctor) allows multiple outputs for an input
[@kelly1982basic]. The finite implementation represents it as a
[table with source and target axes](../../guides/enriched.md#profunctors) over an
`IdempotentSemiring`. Composition
[matches and reduces the common axis](../../semantics/setting.md#2-v-enriched-relations). In the
general definition, both categories must also act compatibly on the profunctor.

::: quivers.enriched.profunctors
