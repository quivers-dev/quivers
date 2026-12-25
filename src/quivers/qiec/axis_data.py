"""Binding labeled data to tensors indexed by finite types.

A value for a tensor type with named axes is matched to the axes by label,
never by position. It may be given as

- a labeled array: an [xarray](https://docs.xarray.dev) ``DataArray``, or its
  dictionary form ``{"dims": [...], "coords": {...}, "data": [...]}`` (what
  ``DataArray.to_dict()`` writes, and what ``qvr run --data`` reads as JSON),
  whose dimension names are the tensor's axis names and whose coordinates
  along a named axis are that axis's coordinate labels;
- a columnar table: a data frame (any object with ``columns`` whose columns
  convert with ``to_numpy()``), or ``{"columns": {name: [...], ...}}``, with
  one column per axis holding each row's coordinate and one more column
  holding the value. A record axis may instead be given by one column per
  field.

An axis's name is its type's rendering (``World``, ``Bool``,
``{knows : Bool, linguist : Bool}``) or ``Fin n`` for a positional axis; a
name repeated within one tensor type is suffixed ``#1``, ``#2``
([`tensor_axes`][quivers.qiec.axes.tensor_axes]). A coordinate is an element's
label: ``true``, ``Linguist``, ``{knows = true, linguist = false}``, or a
position for ``Fin n``.

Alignment checks the dimension names and the coordinate set of every axis
and refuses a missing, an unknown, or a repeated coordinate with the
coordinate named; it reorders labeled data into the layout the type fixes,
its axes in the order written and each axis's elements in their order, and
never reorders positional data. The aligned value is the nested tuple of the
entries in that layout, so two inputs that state the same
entries (in any row order, as an array or a table) align to equal values and
equal data digests. Positional data (nested lists or a tensor) is accepted
for a tensor whose axes are all positional.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from itertools import product as cartesian
from typing import TYPE_CHECKING, Protocol, cast, runtime_checkable

from quivers._lazy import lazy_module
from quivers.qiec.axes import (
    Declarations,
    TensorAxis,
    named_dimensions,
    tensor_axes,
)
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.identifiers import ConstructorId, FamilyId
from quivers.qiec.index_sort_types import index_sort_families
from quivers.qiec.module import QiecModule
from quivers.qiec.kinds import NAT
from quivers.qiec.types import (
    AxisExtent,
    IndexLiteral,
    IndexTerm,
    RecordType,
    TypeExpr,
)

if TYPE_CHECKING:
    import torch
else:
    torch = lazy_module("torch")

type Scalar = bool | int | float | str
"""One entry or one coordinate of a labeled value."""

type Entries = Scalar | tuple[Entries, ...]
"""Entries nested by axis, outermost first."""


class AxisDataError(ValueError):
    """Data whose labels do not match the axes of its tensor type.

    The message names the axis and the coordinate that do not match.
    """


@runtime_checkable
class LabeledArray(Protocol):
    """An array with named dimensions and coordinate labels, as xarray's."""

    @property
    def dims(self) -> tuple[str, ...]:
        """The dimension names, in the array's layout order."""
        ...

    @property
    def coords(self) -> Mapping[str, object]:
        """The coordinate arrays, by dimension name."""
        ...

    @property
    def values(self) -> object:
        """The entries, as an array in layout order."""
        ...


@runtime_checkable
class ColumnarTable(Protocol):
    """A table of named columns, as a pandas or polars data frame."""

    @property
    def columns(self) -> Iterable[str]:
        """The column names."""
        ...

    def __getitem__(self, name: str, /) -> object:
        """Read one column by name.

        Parameters
        ----------
        name : str
            The column's name.

        Returns
        -------
        object
            The column in the table's native representation.
        """
        ...


class ModuleDeclarations:
    """The family and constructor declarations of a checked module.

    They include the family of each finite index sort's elements
    (`index_sort_family`).

    Parameters
    ----------
    module : QiecModule
        The module.
    """

    def __init__(self, module: QiecModule) -> None:
        self._families = {family.id: family for family in module.families}
        self._constructors = {
            constructor.id: constructor for constructor in module.constructors
        }
        # a finite index sort is the type of its elements wherever the
        # module names it, whether or not its code has used it as one
        for item in index_sort_families(module.index_sorts):
            self._families.setdefault(item.family.id, item.family)
            for constructor in item.constructors:
                self._constructors.setdefault(constructor.id, constructor)

    @property
    def families(self) -> Mapping[FamilyId, FamilyDecl]:
        """The module's families, by identity.

        Returns
        -------
        Mapping[FamilyId, FamilyDecl]
            The families.
        """
        return self._families

    @property
    def constructors(self) -> Mapping[ConstructorId, ConstructorDecl]:
        """The module's constructors, by identity.

        Returns
        -------
        Mapping[ConstructorId, ConstructorDecl]
            The constructors.
        """
        return self._constructors


def _plain(item: object) -> Scalar:
    """A host scalar from a library scalar.

    Parameters
    ----------
    item : object
        A Python, NumPy, or torch scalar.

    Returns
    -------
    Scalar
        The plain Python value.

    Raises
    ------
    AxisDataError
        If the item is not a scalar.
    """
    if isinstance(item, bool | int | float | str):
        return item
    converted = getattr(item, "item", None)
    if callable(converted):
        value = converted()
        if isinstance(value, bool | int | float | str):
            return value
    raise AxisDataError(f"{item!r} is not a scalar entry or coordinate")


def _items(column: object) -> list[Scalar]:
    """The scalars of a column or coordinate array.

    Parameters
    ----------
    column : object
        A sequence, an array, a tensor, a series, or an xarray coordinate.

    Returns
    -------
    list[Scalar]
        Its items, in order.

    Raises
    ------
    AxisDataError
        If the column cannot be read as a sequence of scalar entries.
    """
    data = getattr(column, "values", column)
    convert = getattr(data, "tolist", None)
    if callable(convert):
        listed = convert()
        if isinstance(listed, list):
            return [_plain(item) for item in listed]
    to_numpy = getattr(column, "to_numpy", None)
    if callable(to_numpy):
        return _items(to_numpy())
    if isinstance(data, Sequence) and not isinstance(data, str):
        return [_plain(item) for item in data]
    raise AxisDataError(f"{column!r} is not a column of coordinates or entries")


def _nested(data: object) -> Entries:
    """Entries nested as tuples.

    Parameters
    ----------
    data : object
        Nested sequences, an array, or a tensor.

    Returns
    -------
    Entries
        The same entries, as nested tuples of plain scalars.
    """
    convert = getattr(data, "tolist", None)
    if callable(convert):
        data = convert()
    if isinstance(data, Sequence) and not isinstance(data, str):
        return tuple(_nested(item) for item in data)
    return _plain(data)


def coordinate_label(item: Scalar) -> str:
    """The label a data coordinate denotes.

    Parameters
    ----------
    item : Scalar
        A coordinate as data holds it.

    Returns
    -------
    str
        ``true``/``false`` for a Boolean, the decimal text of an integer,
        the text itself otherwise.

    Raises
    ------
    AxisDataError
        If the coordinate is a non-integral number.
    """
    if isinstance(item, bool):
        return "true" if item else "false"
    if isinstance(item, int):
        return str(item)
    if isinstance(item, float):
        if not item.is_integer():
            raise AxisDataError(f"coordinate {item!r} is not a label or a position")
        return str(int(item))
    return item


def _check_coordinates(axis: TensorAxis, given: Sequence[str]) -> dict[str, int]:
    """Check one axis's coordinates and map each to its position.

    Parameters
    ----------
    axis : TensorAxis
        The axis.
    given : Sequence[str]
        The labels the data states, in its order.

    Returns
    -------
    dict[str, int]
        Each label's position in its axis's element order.

    Raises
    ------
    AxisDataError
        If a label repeats, is not a coordinate of the axis, or a
        coordinate of the axis is missing.
    """
    positions = {label: index for index, label in enumerate(axis.coordinates)}
    seen: set[str] = set()
    for label in given:
        if label not in positions:
            raise AxisDataError(
                f"axis {axis.name} has no coordinate {label!r}; its coordinates "
                f"are {', '.join(axis.coordinates)}"
            )
        if label in seen:
            raise AxisDataError(f"axis {axis.name} states coordinate {label!r} twice")
        seen.add(label)
    missing = [label for label in axis.coordinates if label not in seen]
    if missing:
        raise AxisDataError(
            f"axis {axis.name} is missing coordinate {missing[0]!r}"
            + (f" and {len(missing) - 1} more" if len(missing) > 1 else "")
        )
    return positions


def _from_cells(
    cells: Mapping[tuple[int, ...], Scalar], extents: tuple[int, ...]
) -> Entries:
    """Nest entries addressed by their positions in the type's layout.

    Parameters
    ----------
    cells : Mapping[tuple[int, ...], Scalar]
        Each entry by its position on every axis.
    extents : tuple[int, ...]
        The axes' extents, outermost first.

    Returns
    -------
    Entries
        The nested entries.
    """

    def build(prefix: tuple[int, ...]) -> Entries:
        """Build the nested entries below a sequence of axis positions.

        Parameters
        ----------
        prefix : tuple[int, ...]
            The positions selected so far.

        Returns
        -------
        Entries
            The entry at a complete position or the entries along the next axis.
        """
        if len(prefix) == len(extents):
            return cells[prefix]
        return tuple(build((*prefix, index)) for index in range(extents[len(prefix)]))

    return build(())


def _align_array(
    name: str,
    axes: tuple[TensorAxis, ...],
    dims: Sequence[str],
    coords: Mapping[str, Sequence[Scalar]],
    data: Entries,
) -> Entries:
    """Align a labeled array to its type's layout.

    Parameters
    ----------
    name : str
        The datum's name, for the diagnostics.
    axes : tuple[TensorAxis, ...]
        The tensor's axes, in the order its type writes them.
    dims : Sequence[str]
        The array's dimension names, in its layout order.
    coords : Mapping[str, Sequence[Scalar]]
        Its coordinate labels by dimension; a positional axis may omit
        them, and then its positions are its coordinates.
    data : Entries
        Its entries, nested in layout order.

    Returns
    -------
    Entries
        The entries in the type's layout.

    Raises
    ------
    AxisDataError
        If the dimensions are not the axes, or an axis's coordinates do
        not match.
    """
    expected = [axis.name for axis in axes]
    if sorted(dims) != sorted(expected) or len(set(dims)) != len(dims):
        raise AxisDataError(
            f"{name}: the data's dimensions [{', '.join(dims)}] are not the axes "
            f"[{', '.join(expected)}] of its type"
        )
    by_name = {axis.name: axis for axis in axes}
    positions: list[dict[str, int]] = []
    labels: list[list[str]] = []
    for dim in dims:
        axis = by_name[dim]
        stated = coords.get(dim)
        if stated is None:
            if axis.named:
                raise AxisDataError(
                    f"{name}: axis {dim} is named by a type, so the data must "
                    "label its coordinates"
                )
            stated = list(axis.coordinates)
        given = [coordinate_label(item) for item in stated]
        positions.append(_check_coordinates(axis, given))
        labels.append(given)
    cells: dict[tuple[int, ...], Scalar] = {}
    order = [expected.index(dim) for dim in dims]
    for index in cartesian(*(range(len(given)) for given in labels)):
        entry: Entries = data
        for step in index:
            if not isinstance(entry, tuple) or step >= len(entry):
                raise AxisDataError(
                    f"{name}: the data's entries do not have the extents of its "
                    "coordinates"
                )
            entry = entry[step]
        if isinstance(entry, tuple):
            raise AxisDataError(
                f"{name}: the data's entries have more axes than its dimensions"
            )
        placed = [0] * len(axes)
        for layout, step in enumerate(index):
            placed[order[layout]] = positions[layout][labels[layout][step]]
        cells[tuple(placed)] = entry
    return _from_cells(cells, tuple(len(axis.coordinates) for axis in axes))


def _record_labels(
    axis_type: RecordType, columns: Mapping[str, list[Scalar]], rows: int
) -> list[str] | None:
    """Coordinates of a record axis given by one column per field.

    Parameters
    ----------
    axis_type : RecordType
        The record type.
    columns : Mapping[str, list[Scalar]]
        The table's columns.
    rows : int
        The number of rows.

    Returns
    -------
    list[str] or None
        Each row's record label, or None when a field has no column.
    """
    labels = axis_type.row.labels
    if not all(label in columns for label in labels):
        return None
    return [
        "{"
        + ", ".join(
            f"{label} = {coordinate_label(columns[label][row])}" for label in labels
        )
        + "}"
        for row in range(rows)
    ]


def _align_columns(
    name: str,
    axes: tuple[TensorAxis, ...],
    dimensions: tuple[IndexTerm, ...],
    columns: Mapping[str, list[Scalar]],
) -> Entries:
    """Align a columnar table to its type's layout.

    Parameters
    ----------
    name : str
        The datum's name, for the diagnostics.
    axes : tuple[TensorAxis, ...]
        The tensor's axes, in the order its type writes them.
    dimensions : tuple[IndexTerm, ...]
        Their dimensions, for record axes given by field columns.
    columns : Mapping[str, list[Scalar]]
        The table's columns.

    Returns
    -------
    Entries
        The entries in the type's layout.

    Raises
    ------
    AxisDataError
        If an axis has no column, there is not exactly one value column,
        the columns differ in length, or a row's coordinates repeat or
        a cell is missing.
    """
    lengths = {len(column) for column in columns.values()}
    if len(lengths) > 1:
        raise AxisDataError(f"{name}: the table's columns differ in length")
    rows = lengths.pop() if lengths else 0
    used: set[str] = set()
    per_axis: list[list[str]] = []
    for axis, dimension in zip(axes, dimensions, strict=True):
        if axis.name in columns:
            per_axis.append([coordinate_label(item) for item in columns[axis.name]])
            used.add(axis.name)
            continue
        if isinstance(dimension, AxisExtent) and isinstance(dimension.axis, RecordType):
            record = _record_labels(dimension.axis, columns, rows)
            if record is not None:
                per_axis.append(record)
                used.update(dimension.axis.row.labels)
                continue
        raise AxisDataError(f"{name}: the table has no column for axis {axis.name}")
    values = [column for column in columns if column not in used]
    if len(values) != 1:
        raise AxisDataError(
            f"{name}: a table has one column per axis and one value column; "
            f"the other columns are {', '.join(values) or 'none'}"
        )
    entries = columns[values[0]]
    position_maps = [
        {label: index for index, label in enumerate(axis.coordinates)} for axis in axes
    ]
    cells: dict[tuple[int, ...], Scalar] = {}
    for row in range(rows):
        address: list[int] = []
        for axis, labels, positions in zip(axes, per_axis, position_maps, strict=True):
            label = labels[row]
            if label not in positions:
                raise AxisDataError(
                    f"{name}: axis {axis.name} has no coordinate {label!r}; its "
                    f"coordinates are {', '.join(axis.coordinates)}"
                )
            address.append(positions[label])
        key = tuple(address)
        if key in cells:
            repeated = ", ".join(
                f"{axis.name} = {axis.coordinates[index]}"
                for axis, index in zip(axes, key, strict=True)
            )
            raise AxisDataError(f"{name}: the table states the cell {repeated} twice")
        cells[key] = entries[row]
    for key in cartesian(*(range(len(axis.coordinates)) for axis in axes)):
        if key not in cells:
            missing = ", ".join(
                f"{axis.name} = {axis.coordinates[index]}"
                for axis, index in zip(axes, key, strict=True)
            )
            raise AxisDataError(f"{name}: the table is missing the cell {missing}")
    return _from_cells(cells, tuple(len(axis.coordinates) for axis in axes))


def labeled(value: object) -> bool:
    """Whether a value carries axis labels.

    Parameters
    ----------
    value : object
        A datum.

    Returns
    -------
    bool
        True for a labeled array or table, or their dictionary forms.
    """
    if isinstance(value, Mapping):
        keys = set(value)
        return keys == {"columns"} or {"dims", "data"} <= keys <= {
            "dims",
            "coords",
            "data",
            "attrs",
            "name",
        }
    return isinstance(value, LabeledArray | ColumnarTable)


def align_value(
    value: object, type_: TypeExpr, declarations: Declarations, *, name: str
) -> object:
    """Align one datum to the layout of its tensor type.

    Parameters
    ----------
    value : object
        The datum: labeled (an array, a table, or their dictionary forms),
        or positional.
    type_ : TypeExpr
        The parameter's type.
    declarations : Declarations
        The declarations its axis types refer to.
    name : str
        The parameter's name, for the diagnostics.

    Returns
    -------
    object
        The entries in the type's layout as nested tuples, for labeled data;
        a tensor of them, for labeled data whose entries are a tensor, so
        a gradient reaches the given tensor; the datum itself for
        positional data of a tensor with positional axes only, or of a
        type that is not a tensor.

    Raises
    ------
    AxisDataError
        If labeled data does not match the axes, or positional data is
        given for a tensor with a named axis.
    """
    split = tensor_shape(type_)
    if split is None:
        if labeled(value):
            raise AxisDataError(
                f"{name}: labeled data for a value that is not a tensor"
            )
        return value
    dimensions = tuple(split[1])
    if not labeled(value):
        if named_dimensions(dimensions):
            raise AxisDataError(
                f"{name}: a tensor with axes named by types is bound to labeled "
                'data (an xarray DataArray, a table, or {"dims", "coords", '
                '"data"}), never by position'
            )
        return value
    axes = tensor_axes(dimensions, declarations)
    if any(axis.extent is None for axis in axes):
        raise AxisDataError(
            f"{name}: labeled data needs every axis's extent fixed by the type"
        )
    if isinstance(value, Mapping) and isinstance(
        entries := cast(Mapping[str, object], value).get("data"), torch.Tensor
    ):
        # align the positions of the entries, then gather the entries by
        # them, so the result is a function of the given tensor
        positions = torch.arange(entries.numel()).reshape(entries.shape)
        aligned = align_axes(
            {**cast(Mapping[str, object], value), "data": positions},
            axes,
            name=name,
            dimensions=dimensions,
        )
        return entries.reshape(-1)[torch.tensor(aligned, dtype=torch.long)]
    return align_axes(value, axes, name=name, dimensions=dimensions)


def align_axes(
    value: object,
    axes: tuple[TensorAxis, ...],
    *,
    name: str,
    dimensions: tuple[IndexTerm, ...] | None = None,
) -> Entries:
    """Align labeled data to axes given by name and coordinates.

    Parameters
    ----------
    value : object
        A labeled array or table, or their dictionary forms.
    axes : tuple[TensorAxis, ...]
        The axes in layout order, each with its name and coordinates.
    name : str
        The datum's name, for the diagnostics.
    dimensions : tuple[IndexTerm, ...] or None
        The axes' dimensions, which let a record axis be read from one
        column per field; None when the axes are not named by types.

    Returns
    -------
    Entries
        The entries in the axes' order, nested as tuples.

    Raises
    ------
    AxisDataError
        If the data's dimensions are not the axes, or an axis's
        coordinates do not match.
    """
    if dimensions is None:
        dimensions = tuple(
            IndexLiteral(value=axis.extent or 0, sort=NAT) for axis in axes
        )
    if isinstance(value, Mapping) and set(value) == {"columns"}:
        raw = cast(Mapping[str, object], value["columns"])
        return _align_columns(
            name, axes, dimensions, {key: _items(column) for key, column in raw.items()}
        )
    if isinstance(value, Mapping):
        dims = [str(dim) for dim in cast(Sequence[object], value["dims"])]
        raw_coords = cast(Mapping[str, object], value.get("coords") or {})
        coords = {
            key: _items(
                coordinate["data"] if isinstance(coordinate, Mapping) else coordinate
            )
            for key, coordinate in raw_coords.items()
        }
        return _align_array(name, axes, dims, coords, _nested(value["data"]))
    if isinstance(value, LabeledArray):
        coords = {
            str(key): _items(coordinate)
            for key, coordinate in value.coords.items()
            if str(key) in value.dims
        }
        return _align_array(
            name, axes, [str(dim) for dim in value.dims], coords, _nested(value.values)
        )
    table = cast(ColumnarTable, value)
    return _align_columns(
        name,
        axes,
        dimensions,
        {str(column): _items(table[str(column)]) for column in table.columns},
    )


def axis_coordinates(
    type_: TypeExpr, declarations: Declarations
) -> tuple[TensorAxis, ...]:
    """The axes a datum of a tensor type is labeled with.

    Parameters
    ----------
    type_ : TypeExpr
        A tensor type.
    declarations : Declarations
        The declarations its axis types refer to.

    Returns
    -------
    tuple[TensorAxis, ...]
        Its axes in the order its type writes them, with names and
        coordinates; empty for a type that is not a tensor.
    """
    split = tensor_shape(type_)
    return () if split is None else tensor_axes(tuple(split[1]), declarations)


__all__ = [
    "AxisDataError",
    "ColumnarTable",
    "Entries",
    "LabeledArray",
    "ModuleDeclarations",
    "Scalar",
    "align_axes",
    "align_value",
    "axis_coordinates",
    "coordinate_label",
    "labeled",
]
