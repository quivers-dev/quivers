"""How a host datum is laid out over the runs of a call.

A datum is one value every run shares or, for a call over an input batch,
one value per run along a leading axis of the batch's length. A datum of
numbers is a tensor, and its shape tells which. A datum of records,
variants, products, families or sums has no tensor form: it is nested
arrays of their host forms, laid out by the shape of the arrays and, where
two layouts fit that shape, by a read at the type of each. Both runtimes
of a compiled program decide a datum's layout here.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from weakref import WeakKeyDictionary

import torch

from quivers.continuous.programs import GivenValue, HostDatum, MonadicProgram
from quivers.effects._input_components import check_components
from quivers.qiec.canonical import tensor_shape, tensor_type
from quivers.qiec.execution import (
    ExecutionFailure,
    host_argument,
    host_value_failure,
    refuse_host_argument,
)
from quivers.qiec.host_values import HostValueError
from quivers.qiec.kinds import NAT
from quivers.qiec.module import KernelRegistry, NamedComputation
from quivers.qiec.numbers import NumberDomain, number_kind
from quivers.qiec.types import (
    BOOL,
    COMPLEX,
    INT,
    REAL,
    STRING,
    IndexLiteral,
    IndexTerm,
    TypeExpr,
    fin_extent,
    render_static,
)

type Reading = tuple[bool, tuple[IndexTerm, ...]]
"""Whether a datum is given one value per run, and the layout of one value."""


def host_entry(
    program: MonadicProgram,
) -> tuple[NamedComputation, KernelRegistry]:
    """The checked computation and declarations a program's data are read at.

    Parameters
    ----------
    program : MonadicProgram
        The program.

    Returns
    -------
    tuple[NamedComputation, KernelRegistry]
        Its ``host_entry`` and ``host_registry``.

    Raises
    ------
    ValueError
        If it has checked host data types but no checked computation,
        which a program the DSL compiler builds always has.
    """
    entry, registry = program.host_entry, program.host_registry
    if entry is None or registry is None:
        raise ValueError(
            "the program has checked host data types but no checked "
            "computation to read its data at"
        )
    return entry, registry


def input_refusal(
    program: MonadicProgram, name: str, error: HostValueError
) -> Exception:
    """The error of an input entry that is no element of its parameter's set.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    name : str
        The parameter.
    error : HostValueError
        What did not read.

    Returns
    -------
    Exception
        The located failure the program's checked computation raises for the
        same argument; ``error`` itself for a program built without one.
    """
    if program.host_entry is None:
        return error
    declared = next(
        parameter.type
        for parameter in program.host_entry.parameters
        if parameter.name == name
    )
    return host_value_failure(program.host_entry, name, declared, error, "program")


def check_input(program: MonadicProgram, x: torch.Tensor) -> None:
    """Refuse a call's input that is no element of the program's domain.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    x : torch.Tensor
        The call's whole input, one row per run.

    Raises
    ------
    ValueError
        If the input's width is not the domain's.
    ExecutionFailure
        If an entry of a named finite parameter is none of its positions.
    """
    names = program.input_names
    if names is not None:
        check_components(
            x,
            program.domain,
            names,
            input_owner(program),
            partial(input_refusal, program),
        )


def input_owner(program: MonadicProgram) -> str:
    """What a refusal of a program's input calls the program.

    Parameters
    ----------
    program : MonadicProgram
        The program.

    Returns
    -------
    str
        The program by its name, if it has one.
    """
    contract = program.input_contract
    return "the program" if contract is None else f"program {contract.name!r}"


def structured_layout(
    entry: NamedComputation,
    registry: KernelRegistry,
    name: str,
    element: TypeExpr,
    value: GivenValue,
    layouts: list[tuple[IndexTerm, ...]],
    runs: int | None,
) -> Reading:
    """The layout of a datum of records, variants, products, families or sums.

    A layout is one of the checked shapes the datum may take, read as one
    value every run shares or, for a call of ``runs`` runs, as an array of
    one value per run. The two readings whose shape the datum's nested
    arrays fit are read at their types: an element of such a type may
    itself be an array, so the shape alone does not tell them apart. The
    datum is in the one reading it inhabits, and a datum that inhabits
    both is refused, naming both. The first layout is the type's own, and
    a later one is read only when the datum does not inhabit it.
    Such a value has no tensor form and so no run axis to map over: a
    datum given one value per run is the value it holds for a call of one
    run, and is refused for a call of several, naming what to give
    instead.

    Parameters
    ----------
    entry : NamedComputation
        The checked computation the datum is a parameter of.
    registry : KernelRegistry
        The module's declarations.
    name : str
        The datum's name.
    element : TypeExpr
        Its element type.
    value : GivenValue
        The datum.
    layouts : list[tuple[IndexTerm, ...]]
        The checked shapes it may take, in order.
    runs : int or None
        The length of the input batch; None admits no run axis.

    Returns
    -------
    Reading
        Whether it is given one value per run, and its layout.

    Raises
    ------
    ValueError
        If its shape fits no layout.
    ExecutionFailure
        With code ``qiec-run-argument``, at the program, if it inhabits no
        reading its shape fits, inhabits two, or is given one value per
        run for a call of several runs.
    """
    rendered = render_static(element)

    def fits(reading: Reading) -> bool:
        axes = reading_axes(reading, runs)
        try:
            shape = structured_shape(name, value, len(axes), rendered)
        except ValueError:
            return False
        return len(shape) == len(axes) and all(
            not isinstance(axis, IndexLiteral) or axis.value == extent
            for axis, extent in zip(axes, shape, strict=True)
        )

    def read(reading: Reading) -> None:
        axes = reading_axes(reading, runs)
        host_argument(
            entry,
            name,
            tensor_type(element, axes) if axes else element,
            value,
            registry,
            NumberDomain(),
            entry="program",
        )

    fitting: list[Reading] = []
    inhabited: list[Reading] = []
    for layout in layouts:
        for reading in (
            ((False, layout),) if runs is None else ((False, layout), (True, layout))
        ):
            if not fits(reading):
                continue
            fitting.append(reading)
            try:
                read(reading)
            except ExecutionFailure:
                continue
            inhabited.append(reading)
        if inhabited:
            break
    if not fitting:
        deepest = max(len(layout) for layout in layouts) + (1 if runs else 0)
        supplied = structured_shape(name, value, deepest, rendered)
        admissible = " or ".join(rendered_shape(layout) for layout in layouts)
        raise ValueError(
            f"host datum {name!r} has shape {supplied}, but the checked "
            f"program reads it at type {rendered}, of shape {admissible}; "
            "supply data of that shape"
        )
    if not inhabited:
        read(fitting[0])
    if len(inhabited) > 1:
        shared = render_static(
            tensor_type(element, inhabited[0][1]) if inhabited[0][1] else element
        )
        refuse_host_argument(
            entry,
            name,
            f"reads both as one value every run shares, at {shared}, and as one "
            f"value per run, {runs} of {shared}; give it to a call without an "
            "input batch, where it is the one value",
        )
    per_run, layout = inhabited[0]
    if per_run and runs != 1:
        shared = render_static(tensor_type(element, layout) if layout else element)
        refuse_host_argument(
            entry,
            name,
            f"is given as one value per run, {runs} of {shared}; a value of "
            f"{shared} has no tensor form and so no run axis, and every run of "
            "a call reads the one value given: give one value, or make one call "
            "per run",
        )
    return per_run, layout


def reading_axes(reading: Reading, runs: int | None) -> tuple[IndexTerm, ...]:
    """The axes of a datum at one reading.

    Parameters
    ----------
    reading : Reading
        The reading.
    runs : int or None
        The length of the input batch; None admits no run axis.

    Returns
    -------
    tuple[IndexTerm, ...]
        The run axis, when the reading is one value per run, and the
        layout's axes.
    """
    per_run, layout = reading
    if not per_run or runs is None:
        return layout
    return (IndexLiteral(value=runs, sort=NAT), *layout)


def structured_element(type_: TypeExpr) -> TypeExpr | None:
    """The element type of a datum with no tensor form.

    Parameters
    ----------
    type_ : TypeExpr
        The datum's checked type.

    Returns
    -------
    TypeExpr or None
        The type of its records, variants, products, families or sums; None
        for numbers, whose datum is a tensor, and for text.
    """
    split = tensor_shape(type_)
    element = type_ if split is None else split[0]
    if element == STRING or number_kind(element) is not None:
        return None
    return element


def nested_arrays(value: GivenValue) -> GivenValue:
    """A datum with no tensor form as the nested arrays a tensor of it spells.

    A tensor given for such a datum spells the numbers in its elements'
    host forms, as the positions of a finite type, so it is laid out and
    read as the nested arrays of those numbers are.

    Parameters
    ----------
    value : GivenValue
        The datum.

    Returns
    -------
    GivenValue
        The nested lists of a tensor's entries (`_entries`); a datum that
        is not a tensor is itself.
    """
    return _entries(value) if isinstance(value, torch.Tensor) else value


def _entries(value: torch.Tensor) -> HostDatum:
    """A tensor's entries as nested lists.

    Parameters
    ----------
    value : torch.Tensor
        The tensor.

    Returns
    -------
    HostDatum
        Integers as Python numbers, and any other entry as a tensor with
        no axis, which keeps its gradient; the one entry of a tensor with
        no axis is not in a list.
    """
    if not (value.is_floating_point() or value.is_complex()) and (
        value.dtype != torch.bool
    ):
        return value.tolist()
    if value.dim() == 0:
        return value
    return [_entries(item) for item in value.unbind(0)]


def untensored_value(
    program: MonadicProgram, values: Mapping[str, GivenValue]
) -> str | None:
    """Why given values have no layout of tensors, which a plan is compiled for.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    values : Mapping[str, GivenValue]
        The values given at sites and the host data, by name.

    Returns
    -------
    str or None
        A reason naming the first value that is not a tensor, or that is a
        datum of a type with no tensor form whatever it is given as; None
        when every value is a tensor the program reads as one.
    """
    untensored = _host_declarations(program).untensored
    for name, value in values.items():
        if not isinstance(value, torch.Tensor):
            return f"{name!r} is a {type(value).__name__}, not a tensor"
        if name in untensored:
            return (
                f"{name!r} is read at {render_static(untensored[name])}, "
                "not as a tensor"
            )
    return None


class _HostDeclarations:
    """What a program's declared host data settle for every call.

    A program is given its declarations whole, each a new object, so what
    they settle holds for as long as the program has the same objects.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    """

    def __init__(self, program: MonadicProgram) -> None:
        self._types = program.host_data_types
        self._bounds = program.host_index_bounds
        self._contract = program.input_contract
        self.untensored = {
            name: expected
            for name, expected in program.host_data_types.items()
            if structured_element(expected) is not None
        }
        """The types of the data with no tensor form, by name."""
        self.guarded = self._guarded_names(program)
        """The data a check of which reads their values."""
        self.unranged = frozenset(
            name
            for name, expected in program.host_data_types.items()
            if not _ranged_element(expected)
        )
        """The data whose element type no range of integers describes."""

    def describe(self, program: MonadicProgram) -> bool:
        """Whether these are the program's declarations.

        Parameters
        ----------
        program : MonadicProgram
            The program.

        Returns
        -------
        bool
            False once the program is given others.
        """
        return (
            self._types is program.host_data_types
            and self._bounds is program.host_index_bounds
            and self._contract is program.input_contract
        )

    @staticmethod
    def _guarded_names(program: MonadicProgram) -> frozenset[str]:
        """The data whose layout does not settle whether a call may give them.

        Parameters
        ----------
        program : MonadicProgram
            The program.

        Returns
        -------
        frozenset[str]
            The names with an index bound, held nonnegative, or of an
            element type some of whose tensors hold no element, as
            ``Fin n``.
        """
        names = set(program.host_index_bounds)
        if program.input_contract is not None:
            names |= {
                parameter.name
                for parameter in program.input_contract.parameters
                if parameter.constraint == "nonnegative"
            }
        for name, expected in program.host_data_types.items():
            split = tensor_shape(expected)
            element = expected if split is None else split[0]
            if element not in _SETTLED:
                names.add(name)
        return frozenset(names)


_SETTLED = (REAL, INT, BOOL, COMPLEX, STRING)
"""The element types every datum of a checked layout inhabits."""


def _ranged_element(type_: TypeExpr) -> bool:
    """Whether a range of integers decides which data of a layout inhabit a type.

    Parameters
    ----------
    type_ : TypeExpr
        A datum's checked type.

    Returns
    -------
    bool
        True where the layout settles the element type, and for ``Fin n``
        at a number ``n``.
    """
    split = tensor_shape(type_)
    element = type_ if split is None else split[0]
    if element in _SETTLED:
        return True
    extent = fin_extent(element)
    return isinstance(extent, IndexLiteral) and isinstance(extent.value, int)


_DECLARATIONS: WeakKeyDictionary[MonadicProgram, _HostDeclarations] = (
    WeakKeyDictionary()
)
"""What each program's host data declarations settle."""


def _host_declarations(program: MonadicProgram) -> _HostDeclarations:
    """What a program's host data declarations settle, read once per program.

    Parameters
    ----------
    program : MonadicProgram
        The program.

    Returns
    -------
    _HostDeclarations
        The reading of the declarations the program has now.
    """
    held = _DECLARATIONS.get(program)
    if held is None or not held.describe(program):
        held = _HostDeclarations(program)
        _DECLARATIONS[program] = held
    return held


class ValueRanges:
    """The integers a layout of host data may hold, for a plan kept by layout.

    A check of host data reads their layout and, for data with an index
    bound, held nonnegative, or of ``Fin n``, their values. Data of a
    layout that was checked before differ only in their values, and
    integers are in their types and bounds exactly when they lie in a
    range.

    Parameters
    ----------
    program : MonadicProgram
        The program.
    data : Mapping[str, GivenValue]
        Host data `check_host_data` accepts, by name.
    sizes : Mapping[str, int]
        For each integer datum held to an extent, the least one: its
        values are from zero and below it.
    """

    def __init__(
        self,
        program: MonadicProgram,
        data: Mapping[str, GivenValue],
        sizes: Mapping[str, int],
    ) -> None:
        declared = _host_declarations(program)
        guarded = declared.guarded & data.keys()
        self._sizes = tuple((name, sizes.get(name)) for name in sorted(guarded))
        self._ranged = declared.unranged.isdisjoint(guarded) and all(
            _integers(data[name]) for name in guarded
        )

    def hold(self, values: Mapping[str, GivenValue]) -> bool:
        """Whether values of the layout are known to pass the check.

        Parameters
        ----------
        values : Mapping[str, GivenValue]
            Values of the layout, by name.

        Returns
        -------
        bool
            True when every integer lies in its range. False sends the
            values to `check_host_data`, which refuses them with their
            diagnostic or accepts data no range describes.
        """
        if not self._ranged:
            return False
        for name, size in self._sizes:
            value = values.get(name)
            if not isinstance(value, torch.Tensor):
                return False
            if value.numel() == 0:
                continue
            if value.dim() == 0:
                number = value.item()
                if number < 0 or (size is not None and number >= size):
                    return False
                continue
            least, greatest = value.aminmax()
            if least.item() < 0 or (size is not None and greatest.item() >= size):
                return False
        return True


def _integers(value: GivenValue) -> bool:
    """Whether a datum is a tensor of integers.

    Parameters
    ----------
    value : GivenValue
        The datum.

    Returns
    -------
    bool
        False for a tensor of truth values, reals or complex numbers, and
        for a datum that is no tensor.
    """
    return isinstance(value, torch.Tensor) and not (
        value.is_floating_point() or value.is_complex() or value.dtype == torch.bool
    )


def numbers_tensor(value: GivenValue) -> torch.Tensor:
    """A datum of numbers as the tensor a run reads, its run axis leading.

    Parameters
    ----------
    value : GivenValue
        The datum, a tensor or numbers or nested arrays of them.

    Returns
    -------
    torch.Tensor
        The datum as a tensor.

    Raises
    ------
    TypeError
        If the datum is a runtime value, which no datum of numbers is.
    """
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, int | float | bool | list | tuple):
        return torch.as_tensor(value)
    raise TypeError(f"a datum of numbers has no tensor form: {value!r}")


def structured_shape(
    name: str, value: object, depth: int, rendered: str
) -> tuple[int, ...]:
    """The shape of nested sequences of structured elements.

    Parameters
    ----------
    name : str
        The datum's name, for the diagnostic.
    value : object
        The datum: an element, or a sequence (list or tuple) of data of one
        shape.
    depth : int
        The most levels of nesting the checked type can account for; an
        element that is itself a sequence (a list) lies below them.
    rendered : str
        The checked type, for the diagnostic.

    Returns
    -------
    tuple[int, ...]
        The lengths of its nesting levels, at most ``depth`` of them.

    Raises
    ------
    ValueError
        If the sequences at one level differ in length.
    """
    if depth == 0 or not isinstance(value, list | tuple):
        return ()
    shapes = {structured_shape(name, item, depth - 1, rendered) for item in value}
    if len(shapes) > 1:
        raise ValueError(
            f"host datum {name!r} holds sequences of different lengths, but the "
            f"checked program reads it at type {rendered}; a ragged collection is "
            "a list of records or a tensor of options"
        )
    inner = shapes.pop() if shapes else ()
    return (len(value), *inner)


def rendered_shape(dimensions: tuple[IndexTerm, ...]) -> str:
    """Render a checked shape as a tuple of extents.

    Parameters
    ----------
    dimensions : tuple[IndexTerm, ...]
        The checked dimensions.

    Returns
    -------
    str
        The shape, as ``(3, 2)``, an extent variable by its name.
    """
    parts = [render_static(dimension) for dimension in dimensions]
    if len(parts) == 1:
        return f"({parts[0]},)"
    return f"({', '.join(parts)})"


__all__: list[str] = []
