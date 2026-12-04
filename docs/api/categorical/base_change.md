# Change of Base

A [change of base](../../guides/categorical.md#base-change) keeps the finite input and output
objects fixed and applies a map to their weights. In `BoolToFuzzy`, for instance, Boolean
weights become fuzzy scores with the same values 0 and 1. A `BaseChange` commutes with
composition if it
[preserves the operations composition uses](../../semantics/algebras.md#3-base-change)
[@kelly1982basic].

::: quivers.categorical.base_change
