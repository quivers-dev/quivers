# Initialization recipes

The choice of `Algebra` affects the scale of a composition. A sum of positive terms grows as the
chain lengthens, while noisy-OR approaches one.
[`recommend_init` and `apply_init_spec`](../../guides/analysis-fitting-and-diagnostics.md#recommend_init-and-apply_init_spec)
choose initial parameter values so that the composite of $k$ steps stays in a region with large
gradients. Under noisy-OR, for instance, an initial value near $\ln 2 / k$ in each entry puts
the composite near one half.

::: quivers.analysis.init_spec
