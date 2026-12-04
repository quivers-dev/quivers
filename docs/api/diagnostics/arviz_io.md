# `quivers.diagnostics.arviz_io`

The ArviZ adapters convert `MCMCResult`, stochastic variational inference (SVI) draws,
and predictive draws to `xarray.DataTree` objects
([diagnostics](../../guides/analysis-fitting-and-diagnostics.md#diagnostics-quiversdiagnostics)).
Dimensions identify chains, draws, observations, and components of one value. The
tree stores latent coefficients and replicated responses in
[separate groups](../../tutorials/qvr/08-diagnostics-and-comparison.md#the-datatree-bridge).

::: quivers.diagnostics.arviz_io
