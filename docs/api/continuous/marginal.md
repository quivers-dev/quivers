# Marginalized responses

`MarginalizedResponse` describes the law of a response in one run after summing out the
latent variable of its `marginalize` block. The score of the block gives the marginal
density of its responses, and a run that leaves a response unobserved draws it from this
law ([response laws](../../semantics/programs.md#272-laws-of-marginalized-responses)).
For nested grouped blocks, `draw_classes` draws the latent classes jointly using each
block's `GroupLevel`.

::: quivers.continuous.marginal
