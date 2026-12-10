"""Turn a checked QVR projection of a Layers snapshot into model rows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import cast

import didactic.api as dx

from quivers.data.encoding import MissingPolicy
from quivers.data.schema import DatasetSchema
from quivers.dsl import lower_flat_to_qiec
from quivers.dsl.modules import interpret, load_file_graph
from quivers.dsl.qiec_tooling import qiec_module_name
from quivers.experiments._data_sources import CHECKED_READERS
from quivers.experiments._layers_data import checked_snapshot_value, layers_type
from quivers.layers import (
    SNAPSHOT_SUFFIX,
    LayersSnapshot,
    LayersSnapshotError,
    TokenAlignment,
    TokenCoordinate,
    TokenSpace,
    TokenizationView,
    UnresolvedLayersReference,
)
from quivers.incremental.engine import engine_identity
from quivers.incremental.fits import value_digest
from quivers.packages.workspace import load_package_file
from quivers.qiec.content_hash import ModuleContent, tagged_digest
from quivers.qiec.effects import EMPTY_ROW
from quivers.qiec.entries import HostValue, invoke_entry
from quivers.qiec.evaluator import RuntimeConstructor, RuntimeRecord
from quivers.qiec.module import QiecModule
from quivers.qiec.names import module_qualified
from quivers.qiec.numbers import host_value
from quivers.qiec.types import (
    BOOL,
    INT,
    REAL,
    STRING,
    RecordType,
    TypeApplication,
    TypeExpr,
)

type _Scalar = bool | int | float | str
type _Column = tuple[str, type[_Scalar], bool]
type RowKey = tuple[bool | int | str, ...]


@dataclass(frozen=True)
class LayersProjectionProvenance:
    """Identities of the input snapshot, checked computation, and row schema.

    ``identity`` identifies this projection request, including its checked
    arguments and row-key columns. It does not imply that results are cached.
    """

    snapshot: str
    revision: str | None
    lexicon: str
    computation: str
    output_schema: str
    identity: str


@dataclass(frozen=True)
class LayersRowProvenance:
    """Source records, explicit alignments, and role-labeled token coordinates for one row."""

    key: RowKey
    records: tuple[str, ...]
    alignments: tuple[str, ...]
    coordinates: tuple[tuple[str, TokenCoordinate], ...]


@dataclass(frozen=True)
class ProjectedLayers:
    """Typed model rows in projection order, with provenance in the same order."""

    rows: tuple[dx.Model, ...]
    provenance: LayersProjectionProvenance
    row_provenance: tuple[LayersRowProvenance, ...]
    _columns: tuple[_Column, ...] = field(repr=False)

    def dataset_schema(
        self,
        *,
        objects: Mapping[str, str] | None = None,
        observations: Mapping[str, str] | None = None,
        plate_indices: Mapping[str, str] | None = None,
        covariates: Mapping[str, str] | None = None,
        missing_policy: MissingPolicy = MissingPolicy.RAISE,
    ) -> DatasetSchema:
        """Encode the projected model columns as a `DatasetSchema`.

        The named mappings have the same meanings as in `DatasetSchema`.
        Choose which rows to retain in the projection so that dropping an
        observation also drops its indices and provenance. Remaining nulls
        follow ``missing_policy`` when the schema encodes the columns.
        """
        import pyarrow as pa

        types = {
            bool: pa.bool_(),
            int: pa.int64(),
            float: pa.float64(),
            str: pa.string(),
        }
        schema = pa.schema(
            [
                pa.field(name, types[type_], nullable=optional)
                for name, type_, optional in self._columns
            ]
        )
        table = pa.Table.from_pylist(
            [row.model_dump() for row in self.rows], schema=schema
        )
        return DatasetSchema(
            df=table,
            objects=dict(objects or {}),
            observations=dict(observations or {}),
            plate_indices=dict(plate_indices or {}),
            covariates=dict(covariates or {}),
            missing_policy=missing_policy,
        )


_SCALARS: dict[TypeExpr, type[_Scalar]] = {
    BOOL: bool,
    INT: int,
    REAL: float,
    STRING: str,
}
_DATA = "std.data"


def _record_type(value: TypeExpr, name: str) -> dict[str, TypeExpr]:
    if not isinstance(value, RecordType) or value.row.tail is not None:
        raise LayersSnapshotError(f"the projection's {name} must be a closed record")
    return {field.label: field.type for field in value.row.fields}


@lru_cache(maxsize=64)
def _row_model(columns: tuple[_Column, ...]) -> type[dx.Model]:
    schema = tagged_digest(
        "layers-row-columns/v1",
        [[name, kind.__name__, optional] for name, kind, optional in columns],
    )
    return type(
        f"LayersRow_{schema[:16]}",
        (dx.Model,),
        {
            "__module__": __name__,
            "__annotations__": {
                name: (kind | None if optional else kind)
                for name, kind, optional in columns
            },
        },
    )


class _Rows:
    """Check the projected table contract and convert its first-order values."""

    def __init__(self, module: QiecModule, result: TypeExpr) -> None:
        self.types = {
            family.name: family.type_constructor for family in module.families
        }
        self.constructors = {
            constructor.id: constructor.name for constructor in module.constructors
        }
        result_args = self.arguments(result, "Result")
        self.fallible = result_args is not None
        rows_type = result if result_args is None else result_args[1]
        arguments = self.arguments(rows_type, "List")
        if arguments is None:
            raise LayersSnapshotError(
                "a projection must return std.data.List of rows, or a Result containing that list"
            )
        fields = _record_type(arguments[0], "row")
        if set(fields) != {"values", "records", "alignments", "coordinates"}:
            raise LayersSnapshotError(
                "a projection row needs values, records, alignments, and coordinates"
            )
        for name in ("records", "alignments"):
            if self.arguments(fields[name], "List") != (STRING,):
                raise LayersSnapshotError(
                    f"row {name} must have type std.data.List[String]"
                )
        coordinates = self.arguments(fields["coordinates"], "List")
        if coordinates is None or _record_type(coordinates[0], "coordinate") != {
            "role": STRING,
            "record_id": STRING,
            "tokenization": STRING,
            "index": INT,
        }:
            raise LayersSnapshotError(
                "row coordinates must be a list of {role, record_id, tokenization, index} records"
            )

        columns: list[_Column] = []
        for name, column in _record_type(fields["values"], "row values").items():
            optional = self.arguments(column, "Option")
            scalar = _SCALARS.get(column if optional is None else optional[0])
            if scalar is None:
                raise LayersSnapshotError(
                    f"row column {name!r} must be scalar or an Option of a scalar"
                )
            columns.append((name, scalar, optional is not None))
        self.columns = tuple(columns)
        self.model = _row_model(self.columns)

    def arguments(self, value: TypeExpr, name: str) -> tuple[TypeExpr, ...] | None:
        if isinstance(value, TypeApplication) and value.constructor == self.types.get(
            module_qualified(_DATA, name)
        ):
            return cast(tuple[TypeExpr, ...], value.arguments)
        return None

    def constructor(self, value: object) -> str:
        assert isinstance(value, RuntimeConstructor)
        return self.constructors[value.constructor]

    def items(self, value: object) -> list[object]:
        items = []
        while isinstance(value, RuntimeConstructor) and self.constructor(
            value
        ) == module_qualified(_DATA, "Cons"):
            item, value = value.fields
            items.append(item)
        if self.constructor(value) != module_qualified(_DATA, "Nil"):
            raise LayersSnapshotError(
                "the checked projection did not return a standard list"
            )
        return items

    def _problem(self, value: object) -> str:
        if isinstance(value, RuntimeConstructor):
            fields = ", ".join(self._problem(field) for field in value.fields)
            return f"{self.constructor(value)}({fields})"
        if isinstance(value, RuntimeRecord):
            return ", ".join(
                f"{label}={self._problem(field)}"
                for label, field in zip(value.labels, value.values, strict=True)
            )
        return str(host_value(value))

    def read(
        self, output: object, snapshot: LayersSnapshot, row_key: tuple[str, ...]
    ) -> tuple[tuple[dx.Model, ...], tuple[LayersRowProvenance, ...]]:
        if self.fallible:
            assert isinstance(output, RuntimeConstructor)
            (output_value,) = output.fields
            if self.constructor(output) == module_qualified(_DATA, "Err"):
                raise LayersSnapshotError(
                    f"Layers projection failed: {self._problem(output_value)}"
                )
            output = output_value
        rows = []
        provenance = []
        keys: set[RowKey] = set()
        spaces: dict[tuple[str, str], TokenizationView] = {}
        resolved_alignments: dict[
            tuple[str, str | None], TokenAlignment | UnresolvedLayersReference | None
        ] = {}
        for item in self.items(output):
            assert isinstance(item, RuntimeRecord)
            values = item.field("values")
            assert isinstance(values, RuntimeRecord)
            row_data = {}
            for name, _, optional in self.columns:
                scalar = values.field(name)
                if optional:
                    assert isinstance(scalar, RuntimeConstructor)
                    scalar = (
                        None
                        if self.constructor(scalar) == module_qualified(_DATA, "None")
                        else scalar.fields[0]
                    )
                row_data[name] = cast(_Scalar | None, host_value(scalar))
            key = cast(RowKey, tuple(row_data[name] for name in row_key))
            if key in keys:
                raise LayersSnapshotError(f"duplicate projection row key {key!r}")
            keys.add(key)
            rows.append(self.model.model_validate(row_data))

            records = tuple(cast(str, uri) for uri in self.items(item.field("records")))
            alignments = tuple(
                cast(str, uri) for uri in self.items(item.field("alignments"))
            )
            for uri in (*records, *alignments):
                if uri not in snapshot.records:
                    raise LayersSnapshotError(
                        f"row {key!r} refers to {uri!r}, which is absent from the pinned snapshot"
                    )
            for uri in alignments:
                if uri.split("/")[-2] != "pub.layers.alignment.alignment":
                    raise LayersSnapshotError(
                        f"row {key!r} cites {uri!r} as an alignment"
                    )
            coordinates = []
            for coordinate in self.items(item.field("coordinates")):
                assert isinstance(coordinate, RuntimeRecord)
                record = cast(str, coordinate.field("record_id"))
                tokenization = cast(str, coordinate.field("tokenization"))
                index = cast(int, host_value(coordinate.field("index")))
                role = cast(str, coordinate.field("role"))
                if (record, tokenization) not in spaces:
                    view = snapshot.tokenization(record, tokenization)
                    if isinstance(view, UnresolvedLayersReference):
                        raise LayersSnapshotError(
                            f"row {key!r} refers to unresolved tokenization {record}#{tokenization}"
                        )
                    spaces[record, tokenization] = view
                coordinates.append(
                    (role, spaces[record, tokenization].coordinate(index))
                )
            coordinate_spaces = {coordinate.space for _, coordinate in coordinates}
            if len(coordinate_spaces) > 1 and not _connects_spaces(
                snapshot, coordinate_spaces, alignments, resolved_alignments
            ):
                raise LayersSnapshotError(
                    f"row {key!r} cites no resolved alignment connecting its coordinate spaces"
                )
            provenance.append(
                LayersRowProvenance(key, records, alignments, tuple(coordinates))
            )
        return tuple(rows), tuple(provenance)


def _connects_spaces(
    snapshot: LayersSnapshot,
    spaces: set[TokenSpace],
    alignments: tuple[str, ...],
    resolved: dict[
        tuple[str, str | None], TokenAlignment | UnresolvedLayersReference | None
    ],
) -> bool:
    """Check the cited alignment endpoints without projecting any token indices."""
    records = {space.record for space in spaces}
    context = next(iter(records)) if len(records) == 1 else None
    edges: dict[TokenSpace, set[TokenSpace]] = {}
    for uri in alignments:
        key = uri, context
        if key not in resolved:
            resolved[key] = snapshot.token_alignment(uri, segmentation_context=context)
        alignment = resolved[key]
        if isinstance(alignment, TokenAlignment):
            source, target = alignment.source.space, alignment.target.space
            edges.setdefault(source, set()).add(target)
            edges.setdefault(target, set()).add(source)
    reached: set[TokenSpace] = set()
    pending = [next(iter(spaces))]
    while pending:
        space = pending.pop()
        if space not in reached:
            reached.add(space)
            pending.extend(edges.get(space, set()) - reached)
    return spaces <= reached


def project_layers(
    snapshot: LayersSnapshot,
    source: str | Path | QiecModule,
    entry: str,
    *,
    row_key: Sequence[str],
    arguments: Mapping[str, HostValue] | None = None,
    fuel: int | None = None,
) -> ProjectedLayers:
    """Run a checked Layers-to-rows computation from Python.

    ``entry`` names a pure, monomorphic computation with exactly one
    ``std.layers.Snapshot`` parameter. Pass any other parameters by name
    in ``arguments``. The same computation can be called from a QVR
    experiment's ``let`` binding.

    The computation returns a ``std.data.List`` of records, optionally
    wrapped in ``std.data.Result``. Each record has ``values`` (scalar or
    optional scalar model columns), ``records`` and ``alignments`` (lists
    of AT-URIs), and ``coordinates`` (a list of records with ``role``,
    ``record_id``, ``tokenization``, and integer ``index``). ``row_key``
    names discrete, non-null columns that together identify a unique row.
    The checked value type gives the Python rows their Didactic schema.
    """
    if isinstance(source, QiecModule):
        module = source
    else:
        path = Path(source)
        package = load_package_file(path)
        graph = package if package is not None else load_file_graph(path)
        module = lower_flat_to_qiec(
            interpret(graph), module_name=qiec_module_name(path), file_path=str(path)
        )
    computation = next(
        (item for item in module.computations if item.name == entry), None
    )
    if (
        computation is None
        or computation.telescope
        or computation.type.effects != EMPTY_ROW
    ):
        raise LayersSnapshotError(
            f"{entry!r} must name a pure, monomorphic projection computation"
        )
    snapshot_error = f"{entry!r} needs exactly one std.layers.Snapshot parameter"
    try:
        snapshot_type = layers_type(module)
    except ValueError as error:
        raise LayersSnapshotError(snapshot_error) from error
    parameters = computation.parameters
    inputs = {
        parameter.name for parameter in parameters if parameter.type == snapshot_type
    }
    if len(inputs) != 1:
        raise LayersSnapshotError(snapshot_error)
    ordinary = [
        parameter.name for parameter in parameters if parameter.name not in inputs
    ]
    args = dict(arguments or {})
    missing, unexpected = set(ordinary) - args.keys(), args.keys() - set(ordinary)
    if missing or unexpected:
        raise LayersSnapshotError(
            f"{entry!r} arguments: missing {sorted(missing)}, unexpected {sorted(unexpected)}"
        )

    decoder = _Rows(module, computation.type.result)
    columns = dict((name, (kind, optional)) for name, kind, optional in decoder.columns)
    key = tuple(row_key)
    if (
        isinstance(row_key, str)
        or not key
        or len(set(key)) != len(key)
        or any(
            columns.get(name) not in ((bool, False), (int, False), (str, False))
            for name in key
        )
    ):
        raise LayersSnapshotError(
            "row_key must name distinct, non-null Bool, Int, or String columns"
        )
    content = ModuleContent(module)
    computation_hash = content.hashes.declaration("computation", entry).hash
    schema = dx.schema_uri(decoder.model)
    identity = tagged_digest(
        "layers-projection/v1",
        [
            engine_identity(),
            CHECKED_READERS[SNAPSHOT_SUFFIX].identity(),
            snapshot.digest,
            snapshot.schema,
            snapshot.revision,
            computation_hash,
            schema,
            [[name, value_digest(args[name])] for name in ordinary],
            list(key),
        ],
    )
    snapshot_value = checked_snapshot_value(snapshot, module)
    result = invoke_entry(
        module,
        entry,
        tuple(
            snapshot_value if parameter.name in inputs else args[parameter.name]
            for parameter in parameters
        ),
        fuel=fuel,
    )
    rows, row_provenance = decoder.read(result.value, snapshot, key)
    provenance = LayersProjectionProvenance(
        snapshot.digest,
        snapshot.revision,
        snapshot.schema,
        computation_hash,
        schema,
        identity,
    )
    return ProjectedLayers(rows, provenance, row_provenance, decoder.columns)


__all__ = [
    "LayersProjectionProvenance",
    "LayersRowProvenance",
    "ProjectedLayers",
    "project_layers",
]
