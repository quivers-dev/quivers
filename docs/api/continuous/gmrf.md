# Gaussian Markov Random Fields

[`GaussianMarkov`][quivers.continuous.gmrf.GaussianMarkov] is the Gaussian law with a sparse
precision matrix: proper fields, intrinsic fields whose precision has a declared null space, and
fields conditioned on linear constraints. CAR, ICAR, BYM, SAR and random-walk priors are
instances whose precisions [`quivers.continuous.sparse`][quivers.continuous.sparse] builds. The
[guide on structured Gaussian laws](../../guides/structured-gaussian-laws.md) derives the
densities.

::: quivers.continuous.gmrf
