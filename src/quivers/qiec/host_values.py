"""Read JSON-shaped host data at a checked type.

A run's argument, an experiment's data, or a fit's input arrives as
parsed JSON: numbers, strings, booleans, ``null``, arrays, and objects.
`typed_host_value` reads it at the parameter's checked type into the
values the reference machine holds:

| Checked type | JSON form | Machine value |
| --- | --- | --- |
| ``Unit`` | ``null`` | ``None`` |
| a tensor of numbers or truth values | nested arrays | left to the number domain |
| a tensor of any other element (``String[Fin n]``, records, families) | nested arrays of the elements' forms | nested tuples |
| a record ``{a : A, b : B}`` | an object with exactly those keys | `RuntimeRecord` |
| a variant ``<a : A | b : B>`` | an object with one key, a label | `RuntimeVariant` |
| a product ``A * B`` | an array, one item per component | a tuple |
| a sum ``A + B`` | an object with one key, ``inj[k]`` for the summand at position ``k`` | `RuntimeInjection` |
| a list-shaped family (a nullary constructor and one taking an element and the family itself, as ``std.data.List``) | an array of elements | the constructor chain |
| an option-shaped family (a nullary constructor and a unary one, as ``std.data.Option``) | ``null`` for the nullary one, the payload's form otherwise | the constructor |
| any other family without indices | ``{"Constructor": [field, ...]}`` | the constructor |

The shape of a family is read off its declared constructors, never its
name. A value already in machine form passes through. A value that does
not read is refused with the path into the JSON value (``$.refs[2].who``)
and the type it was read at.

A stored run gives its value in the machine's own rendering, in which a
family value names its constructor's identity and an exact number is a
string. `stored_host_value` reads that rendering at the value's checked
type back into the form above, so a run's value can be the data of
another run.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from fractions import Fraction
from numbers import Complex, Integral, Rational, Real
from typing import cast

import torch

from quivers._positions import everywhere
from quivers._values import HeldValue
from quivers.qiec._json import JsonValue
from quivers.qiec.checking import KernelRegistry
from quivers.qiec.declarations import ConstructorDecl
from quivers.qiec.axes import FiniteAxisError, axis_size, element_at
from quivers.qiec.evaluator import (
    RuntimeConstructor,
    RuntimeInjection,
    RuntimeRecord,
    RuntimeVariant,
    held_element,
)
from quivers.qiec.numbers import (
    NumberDomain,
    host_leaf_types,
    machine_value,
    number_kind,
)
from quivers.qiec.substitution import instantiate_telescope, substitute_type
from quivers.qiec.types import (
    BOOL,
    IndexLiteral,
    RecordType,
    StaticArgument,
    TypeApplication,
    TypeExpr,
    VariantType,
    STRING,
    UNIT,
    is_type,
    fin_extent,
    render_static,
    sum_summands,
)
from quivers.qiec.canonical import tensor_shape


class HostValueError(ValueError):
    """A JSON value that does not read at its checked type.

    Parameters
    ----------
    path : str
        The path into the JSON value, as ``$.refs[2].who``.
    expected : str
        The type the value was read at.
    detail : str
        What did not read.
    """

    def __init__(self, path: str, expected: str, detail: str) -> None:
        self.path = path
        self.expected = expected
        self.detail = detail
        super().__init__(f"{path}: {detail}; expected {expected}")


_KIND_NAMES = {
    "truth": "a Boolean",
    "integer": "an integer",
    "real": "a number",
    "complex": "a complex number",
}

_MACHINE = (
    RuntimeRecord,
    RuntimeConstructor,
    RuntimeVariant,
    RuntimeInjection,
    torch.Tensor,
)


def _json(value: object) -> str:
    """Name a host value in a refusal.

    Parameters
    ----------
    value : object
        The value that did not read.

    Returns
    -------
    str
        ``null``, ``an object``, ``an array``, or the value's repr.
    """
    if value is None:
        return "null"
    if isinstance(value, Mapping):
        return "an object"
    if isinstance(value, list | tuple):
        return "an array"
    return repr(value)


def host_array(value: object, path: str, expected: str) -> tuple[object, ...]:
    """Read the entries of a host array, before its type gives their number.

    Parameters
    ----------
    value : object
        The host value: any iterable but a mapping.
    path : str
        The value's path, for refusals.
    expected : str
        What the value is read as.

    Returns
    -------
    tuple[object, ...]
        The entries, as given.

    Raises
    ------
    HostValueError
        If the value has no entries to read in order.
    """
    if isinstance(value, Iterable) and not isinstance(value, Mapping):
        try:
            return tuple(value)
        except TypeError:
            # a tensor or array without axes is iterable by class alone
            pass
    raise HostValueError(path, expected, f"{_json(value)} is not an array")


def host_observations[V](observations: Mapping[str, V] | None) -> dict[str, V]:
    """Read the values a program is run with, by the names it gives them.

    Every entry that takes observations reads them here, so a value that
    is no mapping of names is refused the same way by each. What a name's
    value may be is the entry's to say.

    Parameters
    ----------
    observations : Mapping[str, V] or None
        The values by name, or None for no values.

    Returns
    -------
    dict[str, V]
        A new mapping of the values.

    Raises
    ------
    HostValueError
        If the observations are not a mapping keyed by strings.
    """
    if observations is None:
        return {}
    _hold_to_names(observations, "$observations", "values by name")
    return dict(observations)


def host_mapping[V](
    value: object, path: str, expected: str, read: Callable[[object, str], V]
) -> dict[str, V]:
    """Read a host object that gives values by name.

    Parameters
    ----------
    value : object
        The host value.
    path : str
        The value's path, for refusals.
    expected : str
        What the value is read as.
    read : Callable[[object, str], V]
        Reads one value, given its path.

    Returns
    -------
    dict[str, V]
        The values read, by name.

    Raises
    ------
    HostValueError
        If the value is not a mapping, a key is not a string, or a value
        does not read.
    """
    named = _hold_to_names(value, path, expected)
    return {name: read(item, f"{path}.{name}") for name, item in named.items()}


def _hold_to_names(value: object, path: str, expected: str) -> Mapping[str, object]:
    """Hold a host value to a mapping keyed by strings.

    Parameters
    ----------
    value : object
        The host value.
    path : str
        The value's path, for refusals.
    expected : str
        What the value is read as.

    Returns
    -------
    Mapping[str, object]
        The value.

    Raises
    ------
    HostValueError
        If it is not a mapping, or a key is not a string.
    """
    if not isinstance(value, Mapping):
        raise HostValueError(path, expected, f"{_json(value)} is not an object")
    for name in value:
        if not isinstance(name, str):
            raise HostValueError(path, expected, f"the key {name!r} is not a name")
    return value


def host_name(value: object, path: str) -> str:
    """Read a name.

    Parameters
    ----------
    value : object
        The host value.
    path : str
        The value's path, for refusals.

    Returns
    -------
    str
        The name.

    Raises
    ------
    HostValueError
        If the value is not a string.
    """
    if not isinstance(value, str):
        raise HostValueError(path, "a name", f"{_json(value)} is not a string")
    return value


def host_weighted_items(
    value: object, path: str
) -> list[tuple[tuple[HeldValue, ...], torch.Tensor]]:
    """Read the items a deduction starts from, each with its weight.

    Parameters
    ----------
    value : object
        The host value: an iterable of pairs of an item, which is a tuple,
        and a tensor.
    path : str
        The value's path, for refusals.

    Returns
    -------
    list[tuple[tuple[HeldValue, ...], torch.Tensor]]
        The items and weights, in order.

    Raises
    ------
    HostValueError
        If the value is not such an iterable.
    """
    expected = "pairs of an item and its weight"
    found: list[tuple[tuple[HeldValue, ...], torch.Tensor]] = []
    for index, entry in enumerate(host_array(value, path, expected)):
        where = f"{path}[{index}]"
        if not isinstance(entry, list | tuple) or len(entry) != 2:
            raise HostValueError(
                where,
                "an item and its weight",
                f"{_json(entry)} is not a pair"
                if not isinstance(entry, list | tuple)
                else f"an array of {len(entry)} is not a pair",
            )
        item, weight = entry
        if not isinstance(item, tuple):
            raise HostValueError(
                f"{where}[0]", "an item", f"{_json(item)} is not a tuple"
            )
        if not isinstance(weight, torch.Tensor):
            raise HostValueError(
                f"{where}[1]", "a weight", f"{_json(weight)} is not a tensor"
            )
        found.append((item, weight))
    return found


def _tensor_reads_as(item: torch.Tensor, kind: str) -> bool:
    """Whether a tensor's entries are numbers of a kind.

    Parameters
    ----------
    item : torch.Tensor
        The tensor, which may carry a gradient.
    kind : str
        ``truth``, ``integer``, ``real``, or ``complex``.

    Returns
    -------
    bool
        Whether its dtype holds that kind: Booleans for a truth, integers
        for an integer, integers or floating point for a real, and any of
        those or complex for a complex number.
    """
    if item.dtype == torch.bool:
        return kind == "truth"
    if item.is_complex():
        return kind == "complex"
    if kind == "integer":
        return not item.is_floating_point()
    return kind in ("real", "complex")


def _complex_entries(value: object) -> object:
    """Read the JSON form of complex numbers in a value.

    JSON has no complex number, so a complex entry is written as the
    object ``{"re": x, "im": y}`` of two real numbers; a real number is
    the complex number with zero imaginary part as it stands. Arrays are
    read entry by entry, and anything else is left for the kind check to
    refuse.

    Parameters
    ----------
    value : object
        The host value at a complex type.

    Returns
    -------
    object
        The value with each ``{"re", "im"}`` object read as a Python
        ``complex``.
    """
    if isinstance(value, list | tuple):
        return tuple(_complex_entries(item) for item in value)
    if (
        isinstance(value, Mapping)
        and set(value) == {"re", "im"}
        and all(
            isinstance(value[part], Real) and not isinstance(value[part], bool)
            for part in ("re", "im")
        )
    ):
        return complex(float(value["re"]), float(value["im"]))
    return value


_PLAIN_TYPES: dict[str, frozenset[type]] = {
    "truth": frozenset({bool}),
    "integer": frozenset({int}),
    "real": frozenset({int, float}),
    "complex": frozenset({int, float, complex}),
}
"""The built-in types whose every value is a number of each kind."""


def _number(
    type_: TypeExpr,
    kind: str,
    value: object,
    path: str,
    expected: str,
    numbers: NumberDomain | None,
) -> object:
    """Check a number, or an array of numbers, and convert it.

    Parameters
    ----------
    type_ : TypeExpr
        The number type, or a tensor type of numbers.
    kind : str
        The type's number kind: ``truth``, ``integer``, ``real``, or
        ``complex``.
    value : object
        The host value: a number, an array of numbers, or a tensor, whose
        entries may carry a gradient.
    path : str
        The value's path, for refusals.
    expected : str
        The type as a refusal names it.
    numbers : NumberDomain or None
        The run's number domain, or None to keep the value as given.

    Returns
    -------
    object
        The value, or its machine form in the number domain.

    Raises
    ------
    HostValueError
        If an entry is not a number of the kind.
    """

    def check(item: object, where: str) -> None:
        """Refuse an entry, or an entry of an array, of another kind.

        Parameters
        ----------
        item : object
            The entry.
        where : str
            Its path.

        Raises
        ------
        HostValueError
            If the entry is not a number of the kind.
        """
        if isinstance(item, list | tuple):
            for index, entry in enumerate(item):
                check(entry, f"{where}[{index}]")
            return
        if isinstance(item, torch.Tensor):
            # an entry computed by the machine keeps its graph; its dtype
            # is its kind
            valid = _tensor_reads_as(item, kind)
        elif kind == "truth":
            valid = isinstance(item, bool)
        elif kind == "integer":
            # an exact run gives whole numbers as fractions
            valid = (
                isinstance(item, Integral)
                or isinstance(item, Rational)
                and item.denominator == 1
            ) and not isinstance(item, bool)
        elif kind == "complex":
            valid = isinstance(item, Complex) and not isinstance(item, bool)
        else:
            valid = isinstance(item, Real) and not isinstance(item, bool)
        if not valid:
            raise HostValueError(
                where, expected, f"{_json(item)} is not {_KIND_NAMES[kind]}"
            )

    shape = tensor_shape(type_)
    if shape is not None and shape[1]:
        # an entry is refused at its own type, the tensor's element
        expected = render_static(shape[0])
    if kind == "complex" and not isinstance(value, torch.Tensor):
        value = _complex_entries(value)
    if not isinstance(value, torch.Tensor):
        leaves = host_leaf_types(value)
        # entries of the built-in types of the kind are read by their types
        # at once; any other entry is read on its own, and refused at its path
        if leaves is None or not leaves <= _PLAIN_TYPES[kind]:
            check(value, path)
    return value if numbers is None else machine_value(type_, value, numbers)


def _hold_to_extent(type_: TypeExpr, value: object, path: str) -> None:
    """Refuse a position outside ``Fin n``, entrywise on a tensor.

    Parameters
    ----------
    type_ : TypeExpr
        The number type, or a tensor type of numbers.
    value : object
        The host value; an entry that is not an integer is left to the
        reading of the number kind.
    path : str
        The value's path, for refusals.

    Raises
    ------
    HostValueError
        If the type is ``Fin n`` with a known ``n``, or a tensor of it, and
        an entry is outside ``0`` to ``n - 1``.
    """
    shape = tensor_shape(type_)
    element = type_ if shape is None else shape[0]
    extent = fin_extent(element)
    if not isinstance(extent, IndexLiteral) or not isinstance(extent.value, int):
        return
    size = extent.value
    expected = render_static(element)

    def hold(item: object, where: str) -> None:
        """Refuse an entry, or an entry of an array, outside the extent.

        Parameters
        ----------
        item : object
            The entry.
        where : str
            Its path.

        Raises
        ------
        HostValueError
            If an entry is outside the extent.
        """
        if isinstance(item, list | tuple):
            for index, entry in enumerate(item):
                hold(entry, f"{where}[{index}]")
            return
        if isinstance(item, torch.Tensor):
            outside = (
                not item.is_floating_point()
                and not item.is_complex()
                and item.dtype != torch.bool
                and not everywhere((item >= 0) & (item < size))
            )
        else:
            outside = (
                isinstance(item, Integral)
                and not isinstance(item, bool)
                and not 0 <= int(item) < size
            )
        if outside:
            raise HostValueError(
                where,
                expected,
                f"{_json(item)} is outside {expected}, whose {size} elements are "
                f"the positions 0 to {size - 1}",
            )

    hold(value, path)


def _family_shape(
    registry: KernelRegistry, type_: TypeApplication
) -> tuple[str, tuple[ConstructorDecl, ...]] | None:
    """The JSON reading of a family: list-shaped, option-shaped, or tagged.

    Parameters
    ----------
    registry : KernelRegistry
        The module's declarations.
    type_ : TypeApplication
        The family type.

    Returns
    -------
    tuple or None
        The reading and the constructors it uses (the empty and extending
        constructors of a list, the empty and full ones of an option, every
        constructor of a tagged family), or None when the type is not a
        declared family.
    """
    try:
        family = registry.family_for_type(type_)
    except KeyError, ValueError, TypeError:
        return None
    constructors = tuple(
        item for item in registry.constructors.values() if item.family == family.id
    )
    nullary = [item for item in constructors if not item.fields]
    others = [item for item in constructors if item.fields]
    if len(constructors) == 2 and len(nullary) == 1 and len(others) == 1:
        (other,) = others
        recursive = [
            field
            for field in other.fields
            if isinstance(field.type, TypeApplication)
            and field.type.constructor.id == type_.constructor.id
        ]
        if (
            len(other.fields) == 2
            and len(recursive) == 1
            and other.fields[1] in recursive
        ):
            return "list", (nullary[0], other)
        if len(other.fields) == 1 and not recursive:
            return "option", (nullary[0], other)
    return "tagged", constructors


def _construct(
    type_: TypeApplication,
    constructor: ConstructorDecl,
    fields: list[object],
) -> RuntimeConstructor:
    """Build a family value from its constructor and read fields.

    Parameters
    ----------
    type_ : TypeApplication
        The family type, whose arguments are the value's static arguments.
    constructor : ConstructorDecl
        The constructor.
    fields : list
        The fields, each already read at its type.

    Returns
    -------
    RuntimeConstructor
        The value.
    """
    statics = tuple(type_.arguments)
    return RuntimeConstructor(
        constructor=constructor.id,
        static_arguments=statics,
        fields=tuple(fields),
        result_type=type_,
    )


def _field_types(
    registry: KernelRegistry,
    constructor: ConstructorDecl,
    type_: TypeApplication,
    path: str,
) -> tuple[TypeExpr, ...]:
    """The field types of a constructor at a family type's arguments.

    Parameters
    ----------
    registry : KernelRegistry
        The module's declarations.
    constructor : ConstructorDecl
        The constructor.
    type_ : TypeApplication
        The family type.
    path : str
        The value's path, for refusals.

    Returns
    -------
    tuple of TypeExpr
        Each field's type with the family's parameters substituted.

    Raises
    ------
    HostValueError
        If the family is indexed, which has no JSON form.
    """
    family = registry.family_for_type(type_)
    if family.indices or constructor.telescope:
        raise HostValueError(
            path,
            render_static(type_),
            f"constructor {constructor.name} of an indexed family has no JSON form",
        )
    substitution = instantiate_telescope(family.parameters, tuple(type_.arguments))
    return tuple(
        substitute_type(field.type, substitution) for field in constructor.fields
    )


def _injected(
    summands: tuple[StaticArgument, ...], value: object, path: str, expected: str
) -> tuple[int, TypeExpr, object]:
    """Read which summand an element of a sum comes from.

    Parameters
    ----------
    summands : tuple[StaticArgument, ...]
        The sum's summands, in written order.
    value : object
        The element, an object with one key ``inj[k]``, as the element
        ``inj[k](x)`` is written.
    path : str
        The path of ``value`` in the whole value, for refusals.
    expected : str
        The rendered sum type, for refusals.

    Returns
    -------
    tuple[int, TypeExpr, object]
        The summand's position, its type, and the payload.

    Raises
    ------
    HostValueError
        If the value is not an object whose one key names a summand.
    """
    names = [f"inj[{position}]" for position in range(len(summands))]
    if not isinstance(value, Mapping) or len(value) != 1:
        raise HostValueError(
            path,
            expected,
            "an element of a sum is a JSON object with one key, "
            f"{' or '.join(names)}, whose value is the summand's element",
        )
    ((key, payload),) = value.items()
    if key not in names:
        raise HostValueError(
            path, expected, f"{key!r} names no summand; they are {', '.join(names)}"
        )
    position = names.index(key)
    summand = summands[position]
    assert is_type(summand)
    return position, summand, payload


def host_sum(registry: KernelRegistry, type_: TypeExpr) -> TypeApplication | None:
    """The sum a host value at a type would hold an element of.

    A host value reaches the elements of its type's records, variants,
    products and tensors, and the fields of its families' constructors.
    A tensor's axes are positions, not values, so an axis over a sum
    holds no element of it.

    Parameters
    ----------
    registry : KernelRegistry
        The module's declarations, which give each family's constructors.
    type_ : TypeExpr
        The checked type.

    Returns
    -------
    TypeApplication or None
        The first sum the value reaches, in the order the value is read,
        or None when it reaches none.
    """
    return _reached_sum(registry, type_, frozenset())


def _reached_sum(
    registry: KernelRegistry, type_: TypeExpr, visiting: frozenset[TypeApplication]
) -> TypeApplication | None:
    """The first sum a host value at a type reaches.

    Parameters
    ----------
    registry : KernelRegistry
        The module's declarations.
    type_ : TypeExpr
        The type.
    visiting : frozenset[TypeApplication]
        The family types enclosing this one, so a recursive family is read
        once.

    Returns
    -------
    TypeApplication or None
        The sum, or None.
    """
    if isinstance(type_, TypeApplication) and sum_summands(type_) is not None:
        return type_
    if isinstance(type_, RecordType | VariantType):
        parts: tuple[TypeExpr, ...] = tuple(field.type for field in type_.row.fields)
    elif (shape := tensor_shape(type_)) is not None and shape[1]:
        parts = (shape[0],)
    elif isinstance(type_, TypeApplication) and type_ not in visiting:
        reading = _family_shape(registry, type_)
        if reading is None:
            parts = tuple(item for item in type_.arguments if is_type(item))
        else:
            parts = tuple(
                field
                for constructor in reading[1]
                for field in _declared_field_types(registry, constructor, type_)
            )
            visiting = visiting | {type_}
    else:
        parts = ()
    for part in parts:
        found = _reached_sum(registry, part, visiting)
        if found is not None:
            return found
    return None


def _declared_field_types(
    registry: KernelRegistry, constructor: ConstructorDecl, type_: TypeApplication
) -> tuple[TypeExpr, ...]:
    """A constructor's field types, at the family type's arguments where it has them.

    Parameters
    ----------
    registry : KernelRegistry
        The module's declarations.
    constructor : ConstructorDecl
        The constructor.
    type_ : TypeApplication
        The family type.

    Returns
    -------
    tuple of TypeExpr
        Each field's type with the family's parameters substituted, or as
        declared for an indexed family, whose fields are typed under its
        indices.
    """
    family = registry.family_for_type(type_)
    if family.indices or constructor.telescope:
        return tuple(field.type for field in constructor.fields)
    return _field_types(registry, constructor, type_, "$")


def position_count(registry: KernelRegistry, type_: TypeExpr) -> int | None:
    """The number of elements of a type a host may give by their positions.

    Every finite type has one enumeration, fixed by its declaration, and
    a host may give an element of it as its position in that enumeration
    (`element_at`, the ordinal ``from_int`` reads), besides its JSON form.
    The two forms are told apart by the type alone: a position is an
    integer, and the JSON form of these types writes no integer. ``Fin n``
    is excluded, as its elements are its positions and read as numbers,
    and so is an option whose payload is written as a number, whose JSON
    form is that number.

    Parameters
    ----------
    registry : KernelRegistry
        The module's declarations.
    type_ : TypeExpr
        A type.

    Returns
    -------
    int or None
        The number of elements of a finite type read by position; None for
        any other type.
    """
    if (type_ != BOOL and number_kind(type_) is not None) or _writes_numbers(
        registry, type_
    ):
        return None
    try:
        size = axis_size(type_, registry)
    except FiniteAxisError:
        return None
    if isinstance(size, IndexLiteral) and isinstance(size.value, int):
        return size.value
    return None


def _writes_numbers(registry: KernelRegistry, type_: TypeExpr) -> bool:
    """Whether a type's JSON form writes its values as numbers.

    Parameters
    ----------
    registry : KernelRegistry
        The module's declarations.
    type_ : TypeExpr
        A type.

    Returns
    -------
    bool
        True for a number type other than ``Bool``, and for an option whose
        payload writes numbers, which it is written as.
    """
    if number_kind(type_) is not None:
        return type_ != BOOL
    if not isinstance(type_, TypeApplication):
        return False
    reading = _family_shape(registry, type_)
    if reading is None or reading[0] != "option":
        return False
    (payload,) = _field_types(registry, reading[1][1], type_, "$")
    return _writes_numbers(registry, payload)


def _read_positions(
    registry: KernelRegistry,
    type_: TypeExpr,
    value: object,
    path: str,
    numbers: NumberDomain | None,
) -> object:
    """Read the elements a host gives by position, at a type or its entries.

    Parameters
    ----------
    registry : KernelRegistry
        The module's declarations.
    type_ : TypeExpr
        The checked type: an element type, or a tensor type of one.
    value : object
        The host value.
    path : str
        The value's path, for refusals.
    numbers : NumberDomain or None
        The run's numbers.

    Returns
    -------
    object
        The value with each position at the element depth read as its
        element (`held_element`); the value as given when its type is not
        read by position.

    Raises
    ------
    HostValueError
        If a position is not an integer or is outside the type's positions.
    """
    shape = tensor_shape(type_)
    element, rank = (type_, 0) if shape is None else (shape[0], len(shape[1]))
    size = position_count(registry, element)
    if size is None:
        return value
    if isinstance(value, torch.Tensor):
        if element == BOOL and value.dtype == torch.bool:
            return value
        if value.dim() != rank:
            return value
        return _positions_at(
            registry, element, size, value.tolist(), rank, path, numbers
        )
    return _positions_at(registry, element, size, value, rank, path, numbers)


def _positions_at(
    registry: KernelRegistry,
    element: TypeExpr,
    size: int,
    value: object,
    rank: int,
    path: str,
    numbers: NumberDomain | None,
) -> object:
    """Read the positions at the element depth of nested arrays.

    Parameters
    ----------
    registry : KernelRegistry
        The module's declarations.
    element : TypeExpr
        The element type, read by position.
    size : int
        Its number of elements.
    value : object
        The host value at this depth.
    rank : int
        The number of axes still above the elements.
    path : str
        The value's path, for refusals.
    numbers : NumberDomain or None
        The run's numbers; a ``Bool`` is kept as a Python Boolean for the
        number reading that follows.

    Returns
    -------
    object
        The value with each position read as its element.

    Raises
    ------
    HostValueError
        If an entry at the element depth is a number that is not a
        position of the type.
    """
    if rank > 0:
        if not isinstance(value, list | tuple):
            return value
        return [
            _positions_at(
                registry, element, size, item, rank - 1, f"{path}[{index}]", numbers
            )
            for index, item in enumerate(value)
        ]
    if isinstance(value, bool) or not isinstance(value, Real):
        return value
    if not isinstance(value, Integral) or not 0 <= int(value) < size:
        raise HostValueError(
            path,
            render_static(element),
            f"{_json(value)} is not a position of {render_static(element)}, "
            + (
                "whose one element is at the integer position 0"
                if size == 1
                else f"whose {size} elements are at the integer positions 0 to "
                f"{size - 1}"
            ),
        )
    return held_element(
        element,
        element_at(element, int(value), registry),
        registry,
        None if element == BOOL else numbers,
    )


def typed_host_value(
    registry: KernelRegistry,
    type_: TypeExpr,
    value: object,
    path: str = "$",
    numbers: NumberDomain | None = None,
) -> object:
    """Read a JSON-shaped host value at a checked type.

    Parameters
    ----------
    registry : KernelRegistry
        The module's declarations, which give each family's constructors.
    type_ : TypeExpr
        The checked type.
    value : object
        The host value: parsed JSON (with arrays as tuples or lists), or a
        value already in machine form.
    path : str
        The path of ``value`` in the whole argument, for refusals.
    numbers : NumberDomain or None
        The run's numbers, which a number inside a record, a variant, a
        product, or a family is converted to; without it numbers are left
        as given.

    Returns
    -------
    object
        The machine value, or ``value`` itself where the number domain or
        the type's validator reads it.

    Raises
    ------
    HostValueError
        Naming the path, the expected type, and what did not read.
    """
    value = _read_positions(registry, type_, value, path, numbers)
    _hold_to_extent(type_, value, path)
    if isinstance(value, _MACHINE):
        return value
    if type_ == UNIT:
        if value is not None:
            raise HostValueError(path, "Unit", f"{_json(value)} is not null")
        return None
    expected = render_static(type_)
    summands = sum_summands(type_)
    if summands is not None:
        position, summand, payload = _injected(summands, value, path, expected)
        return RuntimeInjection(
            position=position,
            payload=typed_host_value(  # type: ignore[arg-type]
                registry, summand, payload, f"{path}.inj[{position}]", numbers
            ),
        )
    kind = number_kind(type_)
    if kind is not None:
        return _number(type_, kind, value, path, expected, numbers)
    if type_ == STRING:
        if not isinstance(value, str):
            raise HostValueError(path, expected, f"{_json(value)} is not a string")
        return value
    if isinstance(type_, RecordType):
        if not isinstance(value, Mapping):
            raise HostValueError(path, expected, "a record is a JSON object")
        labels = [field.label for field in type_.row.fields]
        missing = [label for label in labels if label not in value]
        extra = sorted(str(key) for key in value if key not in labels)
        if missing or extra:
            parts = []
            if missing:
                parts.append("missing " + ", ".join(missing))
            if extra:
                parts.append("unknown " + ", ".join(extra))
            raise HostValueError(path, expected, "; ".join(parts))
        return RuntimeRecord(
            labels=tuple(labels),
            values=tuple(
                typed_host_value(
                    registry,
                    field.type,
                    value[field.label],
                    f"{path}.{field.label}",
                    numbers,
                )
                for field in type_.row.fields
            ),
        )
    if isinstance(type_, VariantType):
        labels = {field.label: field.type for field in type_.row.fields}
        if not isinstance(value, Mapping) or len(value) != 1:
            raise HostValueError(
                path, expected, "a variant is a JSON object with one key, its label"
            )
        ((label, payload),) = value.items()
        if label not in labels:
            raise HostValueError(path, expected, f"{label!r} is not a label")
        return RuntimeVariant(
            label=label,
            payload=typed_host_value(
                registry, labels[label], payload, f"{path}.{label}", numbers
            ),
        )
    shape = tensor_shape(type_)
    if shape is not None and shape[1] and number_kind(shape[0]) is None:
        return _tensor(
            registry, shape[0], len(shape[1]), value, path, expected, numbers
        )
    if isinstance(type_, TypeApplication) and number_kind(type_) is None:
        if type_.constructor.name.startswith("Product") and isinstance(
            value, list | tuple
        ):
            if len(value) != len(type_.arguments):
                raise HostValueError(
                    path,
                    expected,
                    f"a product of {len(type_.arguments)} has as many items",
                )
            return tuple(
                typed_host_value(registry, item, component, f"{path}[{index}]", numbers)  # type: ignore[arg-type]
                for index, (item, component) in enumerate(
                    zip(type_.arguments, value, strict=True)
                )
            )
        reading = _family_shape(registry, type_)
        if reading is not None:
            return _family(registry, type_, reading, value, path, expected, numbers)
    if value is None:
        raise HostValueError(
            path, expected, "null reads only as an option's empty case"
        )
    return value


def _tensor(
    registry: KernelRegistry,
    element: TypeExpr,
    rank: int,
    value: object,
    path: str,
    expected: str,
    numbers: NumberDomain | None,
) -> object:
    """Read a tensor given as nested arrays of its entries.

    Parameters
    ----------
    registry : KernelRegistry
        The module's declarations.
    element : TypeExpr
        The entry type.
    rank : int
        The number of axes still to read.
    value : object
        The host value at this depth.
    path : str
        The value's path, for refusals.
    expected : str
        The tensor type as a refusal names it.
    numbers : NumberDomain or None
        The run's number domain, or None to keep entries as given.

    Returns
    -------
    object
        The entry, or nested tuples of entries.

    Raises
    ------
    HostValueError
        If an axis is not an array or an entry does not read.
    """
    if rank == 0:
        return typed_host_value(registry, element, value, path, numbers)
    if not isinstance(value, list | tuple):
        raise HostValueError(path, expected, "a tensor is a JSON array")
    return tuple(
        _tensor(
            registry, element, rank - 1, item, f"{path}[{index}]", expected, numbers
        )
        for index, item in enumerate(value)
    )


def _family(
    registry: KernelRegistry,
    type_: TypeApplication,
    reading: tuple[str, tuple[ConstructorDecl, ...]],
    value: object,
    path: str,
    expected: str,
    numbers: NumberDomain | None,
) -> object:
    """Read a family value in its family's JSON form.

    A list is a JSON array, an option is null or its payload, and any
    other family is an object with one key, a constructor, whose value is
    the array of its fields.

    Parameters
    ----------
    registry : KernelRegistry
        The module's declarations.
    type_ : TypeApplication
        The family type.
    reading : tuple
        The family's reading and constructors (`_family_shape`).
    value : object
        The host value.
    path : str
        The value's path, for refusals.
    expected : str
        The type as a refusal names it.
    numbers : NumberDomain or None
        The run's number domain.

    Returns
    -------
    object
        The family value.

    Raises
    ------
    HostValueError
        If the value is not in the family's form or a field does not read.
    """
    kind, constructors = reading
    if kind == "list":
        empty, cons = constructors
        if not isinstance(value, list | tuple):
            raise HostValueError(path, expected, "a list is a JSON array")
        element = _field_types(registry, cons, type_, path)[0]
        result: object = _construct(type_, empty, [])
        items = [
            typed_host_value(registry, element, item, f"{path}[{index}]", numbers)
            for index, item in enumerate(value)
        ]
        for item in reversed(items):
            result = _construct(type_, cons, [item, result])
        return result
    if kind == "option":
        empty, some = constructors
        if value is None:
            return _construct(type_, empty, [])
        (payload,) = _field_types(registry, some, type_, path)
        return _construct(
            type_, some, [typed_host_value(registry, payload, value, path, numbers)]
        )
    by_name = {item.name.rpartition(".")[2]: item for item in constructors}
    if not isinstance(value, Mapping) or len(value) != 1:
        raise HostValueError(
            path,
            expected,
            "a family value is a JSON object with one key, a constructor: "
            + ", ".join(sorted(by_name)),
        )
    ((name, fields),) = value.items()
    constructor = by_name.get(str(name))
    if constructor is None:
        raise HostValueError(path, expected, f"{name!r} is not a constructor")
    types = _field_types(registry, constructor, type_, path)
    if not isinstance(fields, list | tuple) or len(fields) != len(types):
        raise HostValueError(
            f"{path}.{name}", expected, f"{name} takes an array of {len(types)} fields"
        )
    return _construct(
        type_,
        constructor,
        [
            typed_host_value(registry, item, field, f"{path}.{name}[{index}]", numbers)
            for index, (item, field) in enumerate(zip(types, fields, strict=True))
        ],
    )


type ExactJson = JsonValue | Fraction | list[ExactJson] | dict[str, ExactJson]
"""A JSON input form whose exact numbers are `fractions.Fraction` values."""


def _exact(item: JsonValue, path: str, expected: str) -> ExactJson:
    """A number, or an array of numbers, of a stored run, read back exactly.

    Parameters
    ----------
    item : JsonValue
        The stored number or array: an exact number is stored as a string.
    path : str
        The path of ``item`` in the whole value, for refusals.
    expected : str
        The rendered type the value is read at, for refusals.

    Returns
    -------
    ExactJson
        The number, an exact one as a `fractions.Fraction`, or the array of
        them.

    Raises
    ------
    HostValueError
        If a string does not spell a number.
    """
    if isinstance(item, list):
        return [
            _exact(entry, f"{path}[{index}]", expected)
            for index, entry in enumerate(item)
        ]
    if isinstance(item, str):
        try:
            return Fraction(item)
        except ValueError as error:
            raise HostValueError(path, expected, f"{item!r} is not a number") from error
    if isinstance(item, dict):
        raise HostValueError(path, expected, "a stored number is not an object")
    return item


def stored_host_value(
    registry: KernelRegistry,
    type_: TypeExpr,
    value: JsonValue,
    path: str = "$",
) -> ExactJson:
    """Read a stored run's value at its checked type into its JSON input form.

    Parameters
    ----------
    registry : KernelRegistry
        The declarations of the module the run checked in, which give each
        family's constructors by identity.
    type_ : TypeExpr
        The value's checked type.
    value : JsonValue
        The value as the run stored it: a record as an object, a variant as
        an object with one key, a product or tensor as an array, a family
        value as an object naming its constructor's identity and fields,
        and an exact number as a string.
    path : str
        The path of ``value`` in the whole value, for refusals.

    Returns
    -------
    ExactJson
        The value in the form `typed_host_value` reads: a family value in
        its list, option, or tagged form, and an exact number as a
        `fractions.Fraction`.

    Raises
    ------
    HostValueError
        If the value does not have the stored form of its type, or is the
        value of a run that stopped at a hole.
    """
    expected = render_static(type_)
    if isinstance(value, dict) and (
        "indeterminate" in value or "hole" in value or "python_type" in value
    ):
        raise HostValueError(
            path, expected, "the run stopped before it gave a value of this type"
        )
    summands = sum_summands(type_)
    if summands is not None:
        position, summand, payload = _injected(summands, value, path, expected)
        return {
            f"inj[{position}]": stored_host_value(
                registry, summand, cast(JsonValue, payload), f"{path}.inj[{position}]"
            )
        }
    if type_ == UNIT or type_ == STRING:
        return value
    if number_kind(type_) is not None:
        return _exact(value, path, expected)
    if isinstance(type_, RecordType):
        if not isinstance(value, dict):
            raise HostValueError(path, expected, "a stored record is an object")
        return {
            field.label: stored_host_value(
                registry, field.type, value.get(field.label), f"{path}.{field.label}"
            )
            for field in type_.row.fields
        }
    if isinstance(type_, VariantType):
        labels = {field.label: field.type for field in type_.row.fields}
        if not isinstance(value, dict) or len(value) != 1:
            raise HostValueError(
                path, expected, "a stored variant is an object with one key"
            )
        ((label, payload),) = value.items()
        if label not in labels:
            raise HostValueError(path, expected, f"{label!r} is not a label")
        return {
            label: stored_host_value(
                registry, labels[label], payload, f"{path}.{label}"
            )
        }
    shape = tensor_shape(type_)
    if shape is not None and shape[1]:
        return _stored_tensor(registry, shape[0], len(shape[1]), value, path, expected)
    if isinstance(type_, TypeApplication):
        if type_.constructor.name.startswith("Product") and isinstance(value, list):
            return [
                stored_host_value(
                    registry, cast(TypeExpr, item), component, f"{path}[{index}]"
                )
                for index, (item, component) in enumerate(
                    zip(type_.arguments, value, strict=True)
                )
            ]
        reading = _family_shape(registry, type_)
        if reading is not None:
            return _stored_family(registry, type_, reading, value, path, expected)
    return value


def _stored_tensor(
    registry: KernelRegistry,
    element: TypeExpr,
    rank: int,
    value: JsonValue,
    path: str,
    expected: str,
) -> ExactJson:
    """A stored tensor read element by element at its element type.

    Parameters
    ----------
    registry : KernelRegistry
        The declarations of the run's module.
    element : TypeExpr
        The tensor's element type.
    rank : int
        How many axes remain to be read.
    value : JsonValue
        The stored nested arrays, or an element when ``rank`` is 0.
    path : str
        The path of ``value`` in the whole value, for refusals.
    expected : str
        The rendered tensor type, for refusals.

    Returns
    -------
    ExactJson
        The nested arrays of the elements' input forms.

    Raises
    ------
    HostValueError
        If an axis is not stored as an array, or an element does not read.
    """
    if rank == 0:
        return stored_host_value(registry, element, value, path)
    if not isinstance(value, list):
        raise HostValueError(path, expected, "a stored tensor is an array")
    return [
        _stored_tensor(registry, element, rank - 1, item, f"{path}[{index}]", expected)
        for index, item in enumerate(value)
    ]


def _stored_constructor(
    registry: KernelRegistry,
    type_: TypeApplication,
    constructors: tuple[ConstructorDecl, ...],
    value: JsonValue,
    path: str,
    expected: str,
) -> tuple[ConstructorDecl, list[ExactJson]]:
    """The constructor a stored family value names, with its fields read.

    Parameters
    ----------
    registry : KernelRegistry
        The declarations of the run's module.
    type_ : TypeApplication
        The family type the value has.
    constructors : tuple[ConstructorDecl, ...]
        The family's constructors.
    value : JsonValue
        The stored object naming a constructor's identity and its fields.
    path : str
        The path of ``value`` in the whole value, for refusals.
    expected : str
        The rendered family type, for refusals.

    Returns
    -------
    tuple[ConstructorDecl, list[ExactJson]]
        The constructor and each field's input form.

    Raises
    ------
    HostValueError
        If the value names no constructor of the family, or has another
        number of fields than the constructor takes.
    """
    if not isinstance(value, dict) or "constructor" not in value:
        raise HostValueError(
            path, expected, "a stored family value is an object naming its constructor"
        )
    by_id = {str(item.id): item for item in constructors}
    constructor = by_id.get(str(value["constructor"]))
    if constructor is None:
        raise HostValueError(
            path, expected, f"{value['constructor']!r} is not one of its constructors"
        )
    types = _field_types(registry, constructor, type_, path)
    fields = value.get("fields")
    if not isinstance(fields, list) or len(fields) != len(types):
        raise HostValueError(
            path, expected, f"{constructor.name} has {len(types)} stored fields"
        )
    return constructor, [
        stored_host_value(registry, item, field, f"{path}.{constructor.name}[{index}]")
        for index, (item, field) in enumerate(zip(types, fields, strict=True))
    ]


def _stored_family(
    registry: KernelRegistry,
    type_: TypeApplication,
    reading: tuple[str, tuple[ConstructorDecl, ...]],
    value: JsonValue,
    path: str,
    expected: str,
) -> ExactJson:
    """A stored family value read into its list, option, or tagged form.

    Parameters
    ----------
    registry : KernelRegistry
        The declarations of the run's module.
    type_ : TypeApplication
        The family type the value has.
    reading : tuple[str, tuple[ConstructorDecl, ...]]
        The family's shape (``"list"``, ``"option"``, or ``"tagged"``) and
        its constructors, as `_family_shape` reads them.
    value : JsonValue
        The stored constructor object, or the head of a stored list chain.
    path : str
        The path of ``value`` in the whole value, for refusals.
    expected : str
        The rendered family type, for refusals.

    Returns
    -------
    ExactJson
        A list's elements as an array, an option's payload or ``None``, or
        another family value as ``{"Constructor": [field, ...]}``.

    Raises
    ------
    HostValueError
        If the value is not a chain or an object of the family's
        constructors.
    """
    kind, constructors = reading
    if kind == "list":
        # the chain is walked, not recursed into, so a long list reads
        empty, cons = constructors
        (element,) = _field_types(registry, cons, type_, path)[:1]
        items: list[ExactJson] = []
        at = value
        while True:
            where = f"{path}[{len(items)}]"
            if not isinstance(at, dict) or "constructor" not in at:
                raise HostValueError(
                    where, expected, "a stored list is a chain of its constructors"
                )
            fields = at.get("fields")
            if str(at["constructor"]) == str(empty.id) and fields == []:
                return items
            if (
                str(at["constructor"]) != str(cons.id)
                or not isinstance(fields, list)
                or len(fields) != 2
            ):
                raise HostValueError(
                    where, expected, "a stored list is a chain of its constructors"
                )
            items.append(stored_host_value(registry, element, fields[0], where))
            at = fields[1]
    constructor, fields = _stored_constructor(
        registry, type_, constructors, value, path, expected
    )
    if kind == "option":
        return None if not fields else fields[0]
    return {constructor.name.rpartition(".")[2]: fields}


__all__ = [
    "ExactJson",
    "HostValueError",
    "stored_host_value",
    "typed_host_value",
]
