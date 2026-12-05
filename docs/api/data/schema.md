# `quivers.data.schema`

Build the QVR declarations and pack their data from the same `DatasetSchema`. It records which
[data frame columns](../../guides/analysis-data-and-formulas.md#dataframes-quiversdata)
represent model inputs or observations and how their values are organized. `compose` uses this
schema to align the model's finite index sets with the table's
[category codes](../../guides/inference-foundations.md#host-data-per-row-covariates-and-index-arrays).

::: quivers.data.schema

## Layers projections

`project_layers` runs a checked computation on a pinned snapshot. The
result contains Didactic rows and their source coordinates in projection
order. Its `dataset_schema` method maps the rows to the existing model
encoders. [Python example](../../guides/analysis-data-and-formulas.md#layers-snapshots-quiversdata)

::: quivers.data.layers
