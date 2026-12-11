"""Dataframe-side surface: schema inference, observation packing, and
DSL composition helpers.

Bridges between user dataframes (pandas, polars, or any
[Narwhals](https://narwhals-dev.github.io/narwhals/)-compatible
backend) and the QVR DSL: derives object cardinalities from
``df[col].n_unique()``, builds the per-row plate-index tensors from
deterministic categorical orderings, and emits the ``object``
declarations + ``observations`` dict consumed by inference.

``DatasetSchema`` accepts pandas, Polars, PyArrow, and other
Narwhals-supported dataframes. With the Layers extra, `project_layers`
uses a checked QVR computation to derive typed rows and their provenance.
Its dataset schema uses PyArrow to preserve the types of the projected
columns, including when the projection returns no rows.
"""

from typing import TYPE_CHECKING

from quivers._lazy import lazy_package

if TYPE_CHECKING:
    from quivers.data.encoding import ColumnRole, MissingPolicy, encode_column
    from quivers.data.layers import (
        LayersProjectionProvenance,
        LayersRowProvenance,
        ProjectedLayers,
        project_layers,
    )
    from quivers.data.schema import DatasetSchema, compose

__all__ = [
    "ColumnRole",
    "MissingPolicy",
    "DatasetSchema",
    "LayersProjectionProvenance",
    "LayersRowProvenance",
    "ProjectedLayers",
    "compose",
    "encode_column",
    "project_layers",
]

__getattr__, __dir__ = lazy_package(__name__)
