# `quivers.data.encoding`

A participant name can become an integer index and a numeric response can become a tensor.
[Column encoding](../../guides/analysis-data-and-formulas.md#dataframes-quiversdata) makes these
conversions. `ColumnRole` records how the model reads the column, and `MissingPolicy` records
how to treat missing values. These decisions and the category mapping determine how to interpret
the resulting
[data inputs](../../guides/inference-foundations.md#host-data-per-row-covariates-and-index-arrays)
when fitting the model or inspecting its predictions.

::: quivers.data.encoding
