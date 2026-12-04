# Saturation diagnostics

As a bounded value approaches an endpoint, its gradient may vanish. This is *saturation*.
[`saturation_warnings`](../../guides/analysis-fitting-and-diagnostics.md#saturation_warnings)
reports the source location of each step for which the `Algebra` 's recipe differs enough from
`Normal(0, 1)` to predict saturation. A long noisy-OR chain, for instance, approaches one in
every entry under the default
[initialization](../../guides/analysis-fitting-and-diagnostics.md#recommend_init-and-apply_init_spec).

::: quivers.analysis.saturation
