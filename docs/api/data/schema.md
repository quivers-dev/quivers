# `quivers.data.schema`

Build the QVR declarations and pack their data from the same `DatasetSchema`. It records which
[data frame columns](../../guides/analysis-data-and-formulas.md#dataframes-quiversdata)
represent model inputs or observations and how their values are organized. `compose` uses this
schema to align the model's finite index sets with the table's
[category codes](../../guides/inference-foundations.md#host-data-per-row-covariates-and-index-arrays).

::: quivers.data.schema
