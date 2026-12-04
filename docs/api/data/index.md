# `quivers.data`

A model reads the row indices, category codes, and observation tensors produced by the
[data frame tools](../../guides/analysis-data-and-formulas.md#dataframes-quiversdata). The tools
accept `IntoDataFrame`, which includes pandas, polars, and the other backends of
[Narwhals](https://narwhals-dev.github.io/narwhals/). The recorded schema fixes the order of
categories and the missing-value policy, so an encoded integer has the same interpretation
wherever the model reads its
[data inputs](../../guides/inference-foundations.md#host-data-per-row-covariates-and-index-arrays).

::: quivers.data
