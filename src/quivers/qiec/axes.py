"""Finite types as the index sets of tensor axes.

A tensor's dimensions are extents. A dimension that is an
[`AxisExtent`][quivers.qiec.types.AxisExtent] is also named: it ranges over
the elements of a finite type, in the order that type fixes, so a tensor
``Real[World]`` is a function from ``World`` to ``Real`` laid out as an array
[@paszke2021getting]. A positional dimension is the ``Fin n`` case: it
ranges over the positions ``0`` to ``n - 1``.

This module answers what such an axis is:

- whether a type is finite, and its elements in canonical order
  ([`axis_elements`][quivers.qiec.axes.axis_elements]) with their
  coordinate labels;
- its cardinality ([`axis_cardinality`][quivers.qiec.axes.axis_cardinality])
  and the extent that names it
  ([`axis_extent`][quivers.qiec.axes.axis_extent]);
- whether two dimensions are apart
  ([`apart`][quivers.qiec.axes.apart]): equal under no realization of a
  functor's abstract families, which is what lets an index select an axis
  by its type past earlier axes. A tensor type's axes are a sequence, in
  the order the type writes them, and that order is the layout;
- the axis map of a tensor type, which data binding and transpile targets
  read ([`tensor_axes`][quivers.qiec.axes.tensor_axes]);
- the erasure of names at the first-order boundary
  ([`erase_axes`][quivers.qiec.axes.erase_axes]), after which every
  compiled or exported reader sees positional arrays in the order of the
  type's axes.

The canonical order of a finite type's elements:

| Type | Elements, in order |
| --- | --- |
| ``Bool`` | ``false``, ``true`` |
| ``Unit`` | ``unit`` |
| ``Fin n`` | ``0`` to ``n - 1`` |
| a closed family | its constructors in declaration order, each with its fields varying lexicographically, the first field slowest |
| a product ``A * B`` | lexicographic, ``A`` slowest |
| a record ``{a : A, b : B}`` | lexicographic over the fields in label order |
| a variant ``<a : A, b : B>`` | the labels in order, each with its payload's elements |
| a sum ``A + B`` | the summands in written order, each with its elements |

The axis over ``Fin n`` is the positional axis of extent ``n``; every other
finite type names its axis. The order of a product is the one that lets
``flatten`` move no entry, and the order of a sum the one that lets
``concat`` move none.

Every other type is not finite, and naming an axis by it is refused with the
property that fails: an infinite primitive, a recursive family, a family
with indices or with a constructor that binds its own statics, a function
type, an open row, an abstract type variable.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextvars import ContextVar
from itertools import product as cartesian
from typing import Protocol, cast

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE
from quivers.qiec._models import QiecModel
from quivers.qiec.abstract_families import (
    enumerable,
    hides_constructors,
    stated_finite,
)
from quivers.qiec.canonical import tensor_shape, tensor_type
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.identifiers import ConstructorId, FamilyId, TypeId
from quivers.qiec.kinds import NAT, IndexBinder, TypeBinder
from quivers.qiec.substitution import StaticSubstitution, substitute_type
from quivers.qiec.terms import (
    Comprehension,
    FromOrdinal,
    Gather,
    Local,
    Ordinal,
    Value,
    Var,
)
from quivers.qiec.types import (
    BOOL,
    INT,
    UNIT,
    AxisExtent,
    AbstractAxisExtent,
    AxisType,
    EqualityType,
    FunctionType,
    IndexLiteral,
    IndexVariable,
    IndexTerm,
    RecordType,
    ShapeIndex,
    StaticArgument,
    TypeApplication,
    TypeExpr,
    TypeVariable,
    VariantType,
    add_indices,
    fin_extent,
    is_type,
    multiply_indices,
    axis_name,
    render_axis,
    render_static,
    size_atom,
    size_atoms,
    sum_summands,
)
from quivers.qiec.phrases import (
    Mention,
    Phrase,
    mention_axis,
    mention_dimension,
    mention_size,
    mention_static,
    phrase,
)


class Declarations(Protocol):
    """The declarations enumerating a finite type reads.

    [`KernelRegistry`][quivers.qiec.checking.KernelRegistry] and the
    elaborator's tables both provide them.
    """

    @property
    def families(self) -> Mapping[FamilyId, FamilyDecl]:
        """The declared families, by identity."""
        ...

    @property
    def constructors(self) -> Mapping[ConstructorId, ConstructorDecl]:
        """The declared constructors, by identity."""
        ...


class FiniteAxisError(TypeError):
    """A type named as an axis is not finite, or an extent misnames it.

    Parameters
    ----------
    message : str | Phrase
        What was refused and the property that fails: text, or a phrase
        that keeps the types it mentions so that the reporter writes them
        as its user spells them.
    code : str
        The diagnostic code, ``qiec-axis``.
    """

    def __init__(self, message: str | Phrase, code: str = "qiec-axis") -> None:
        self.phrase = message if isinstance(message, Phrase) else None
        self.message = message if isinstance(message, str) else message.render()
        super().__init__(self.message)
        self.code = code


class ElementTree(QiecModel):
    """The structure of one element of a finite type.

    Parameters
    ----------
    kind
        ``"bool"``, ``"unit"``, ``"position"`` (an element of ``Fin n``),
        ``"constructor"`` (a family constructor), ``"tuple"``, ``"record"``,
        ``"variant"``, or ``"injection"`` (an element of a positional sum).
    head
        The Boolean's spelling, the constructor's name, the variant's
        label, the position in decimal, or the summand's position in
        decimal; empty for a tuple, a record, or unit.
    labels
        The record's field labels in order, aligned with ``parts``.
    parts
        The trees of the element's components, in order.
    """

    kind: str
    head: str = ""
    labels: tuple[str, ...] = ()
    parts: tuple[ElementTree, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )


class AxisElement(QiecModel):
    """One element of a finite type, as an axis coordinate.

    Parameters
    ----------
    label
        The element's coordinate label: ``true``, ``Linguist``,
        ``{knows = true, linguist = false}``, ``(Red, 2)``.
    tree
        The element's structure: a constructor, label, or literal name at
        the head with the trees of its parts, which the elaborator turns
        into a value or a static index.
    """

    label: str
    tree: ElementTree = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class TensorAxis(QiecModel):
    """One axis of a tensor type, as data and targets see it.

    Parameters
    ----------
    name
        The axis's name: the rendering of its finite type, or ``Fin n``
        for a positional axis, with ``#k`` appended to the ``k``-th
        repeat of a name within one tensor type.
    extent
        Its extent, when static.
    coordinates
        The coordinate labels in canonical order; for a positional axis,
        the positions ``0`` to ``n - 1`` as text.
    named
        Whether the axis is named by a finite type.
    """

    name: str
    extent: int | None
    coordinates: tuple[str, ...] = ()
    named: bool = False


_PRODUCT_PREFIX = "Product"


def product_components(type_: TypeExpr) -> tuple[TypeExpr, ...] | None:
    """The components of a builtin product type.

    Parameters
    ----------
    type_ : TypeExpr
        A type.

    Returns
    -------
    tuple[TypeExpr, ...] or None
        The component types, or ``None`` when the type is not a product of
        two or more components.

    Raises
    ------
    TypeError
        If the type applies a product constructor to an argument that is
        not a type: every binder of a product's telescope is a type binder,
        so such an application is malformed.
    """
    if not isinstance(type_, TypeApplication):
        return None
    arity = len(type_.arguments)
    if arity < 2 or type_.constructor.id != TypeId.derive(
        "builtin", _PRODUCT_PREFIX, arity
    ):
        return None
    components: list[TypeExpr] = []
    for position, argument in enumerate(type_.arguments):
        if not isinstance(
            argument,
            TypeVariable
            | TypeApplication
            | FunctionType
            | EqualityType
            | RecordType
            | VariantType,
        ):
            raise TypeError(
                f"component {position} of {type_.constructor.name} is not a type: "
                f"{argument!r}"
            )
        components.append(argument)
    return tuple(components)


def family_of(type_: TypeApplication, registry: Declarations) -> FamilyDecl | None:
    """The declared family a type application applies, if any.

    Parameters
    ----------
    type_ : TypeApplication
        A type application.
    registry : KernelRegistry
        The declarations in scope.

    Returns
    -------
    FamilyDecl or None
        The family, or ``None`` for a builtin constructor.
    """
    for family in registry.families.values():
        if family.type_constructor.id == type_.constructor.id:
            return family
    return None


def constructor_field_types(
    family: FamilyDecl,
    constructor: ConstructorDecl,
    type_: TypeApplication,
) -> tuple[TypeExpr, ...]:
    """A constructor's field types at the family's static arguments.

    Parameters
    ----------
    family : FamilyDecl
        The family.
    constructor : ConstructorDecl
        One of its constructors.
    type_ : TypeApplication
        The family applied to its parameters.

    Returns
    -------
    tuple[TypeExpr, ...]
        The field types with the parameters substituted.
    """
    types: list[tuple[str, TypeExpr]] = []
    indices: list[tuple[str, IndexTerm]] = []
    for binder, argument in zip(family.parameters, type_.arguments, strict=True):
        if isinstance(binder, TypeBinder):
            types.append((binder.name, cast(TypeExpr, argument)))
        elif isinstance(binder, IndexBinder):
            indices.append((binder.name, cast(IndexTerm, argument)))
    substitution = StaticSubstitution(types=tuple(types), indices=tuple(indices))
    return tuple(
        substitute_type(field.type, substitution) for field in constructor.fields
    )


def _not_finite(axis: AxisType, *reason: str | Mention) -> FiniteAxisError:
    """The refusal of an axis type that is not finite.

    Parameters
    ----------
    axis : AxisType
        The type.
    *reason : str | Mention
        The property that fails, as the pieces of a phrase.

    Returns
    -------
    FiniteAxisError
        The diagnostic, code ``qiec-axis``.
    """
    return FiniteAxisError(
        phrase(mention_axis(axis), " cannot index a tensor axis: ", *reason)
    )


def _literal_size(axis: AxisType, extent: IndexTerm) -> int:
    """The number of elements of ``Fin n`` when ``n`` is a number.

    Parameters
    ----------
    axis : AxisType
        The ``Fin`` type, for the diagnostic.
    extent : IndexTerm
        Its extent.

    Returns
    -------
    int
        The extent.

    Raises
    ------
    FiniteAxisError
        If the extent is not a number, so the elements are not listed
        until a static variable is instantiated.
    """
    if (
        isinstance(extent, IndexLiteral)
        and not isinstance(extent, AxisExtent)
        and isinstance(extent.value, int)
    ):
        return extent.value
    raise _not_finite(
        axis,
        "its size ",
        mention_size(extent),
        " is not a number until its static variables are instantiated",
    )


def _summand_types(axis: AxisType) -> tuple[TypeExpr, ...] | None:
    """The summands of a positional sum, checked to be types.

    Parameters
    ----------
    axis : AxisType
        A type.

    Returns
    -------
    tuple[TypeExpr, ...] or None
        The summand types, or ``None`` when the type is not a sum.

    Raises
    ------
    TypeError
        If a summand is not a type, which no well-formed sum has.
    """
    summands = sum_summands(axis)
    if summands is None:
        return None
    types: list[TypeExpr] = []
    for position, summand in enumerate(summands):
        if not is_type(summand):
            raise TypeError(f"summand {position} of a sum is not a type: {summand!r}")
        types.append(summand)
    return tuple(types)


def axis_size(axis: AxisType, registry: Declarations) -> IndexTerm:
    """The size of a finite type, as a size polynomial.

    The size of ``Fin e`` is ``e``; of a product, record, or family
    constructor the product of its parts' sizes; of a sum, variant, or
    family the sum over its alternatives. A type whose ``Fin`` extents
    are numbers has a number; one with an extent that is a static variable
    has a polynomial in it, such as ``nat_mul(2, n)`` for ``Fin n * Bool``.
    The size of an abstract alphabet is its atom (`size_atom`), so a type
    built from one has a polynomial in that atom: ``nat_add(|W|, 2)`` for
    ``W + Bool``.

    Parameters
    ----------
    axis : AxisType
        A finite type, or a type built from abstract
        alphabets.
    registry : Declarations
        The declarations in scope.

    Returns
    -------
    IndexTerm
        The size in the normal form of the size semiring.

    Raises
    ------
    FiniteAxisError
        If the type is not finite.
    """
    return _size(axis, registry, frozenset())


def _size(
    axis: AxisType, registry: Declarations, visiting: frozenset[TypeId]
) -> IndexTerm:
    """The size polynomial of a finite type.

    Parameters
    ----------
    axis : AxisType
        The type.
    registry : Declarations
        The declarations in scope.
    visiting : frozenset[TypeId]
        The families enclosing this one.

    Returns
    -------
    IndexTerm
        The size.

    Raises
    ------
    FiniteAxisError
        If the type is not finite.
    """
    if is_abstract_alphabet(axis, registry):
        return size_atom(cast(TypeApplication, axis))
    extent = fin_extent(axis)
    if extent is not None:
        return extent
    summands = _summand_types(axis)
    if summands is not None:
        return add_indices(*(_size(item, registry, visiting) for item in summands))
    components = product_components(axis)
    if components is not None:
        return multiply_indices(
            *(_size(item, registry, visiting) for item in components)
        )
    if isinstance(axis, RecordType) and axis.row.closed:
        return multiply_indices(
            *(_size(field.type, registry, visiting) for field in axis.row.fields)
        )
    if isinstance(axis, VariantType) and axis.row.closed:
        return add_indices(
            *(_size(field.type, registry, visiting) for field in axis.row.fields)
        )
    if isinstance(axis, TypeApplication):
        family = family_of(axis, registry)
        if family is not None and enumerable(family) and not family.indices:
            if family.type_constructor.id in visiting:
                raise _not_finite(axis, "a recursive family has infinitely many values")
            inner = visiting | {family.type_constructor.id}
            alternatives: list[IndexTerm] = []
            for identity in family.constructors:
                constructor = registry.constructors[identity]
                if constructor.telescope:
                    raise _not_finite(
                        axis,
                        f"constructor {constructor.name!r} binds static variables "
                        "of its own",
                    )
                alternatives.append(
                    multiply_indices(
                        *(
                            _size(field, registry, inner)
                            for field in constructor_field_types(
                                family, constructor, axis
                            )
                        )
                    )
                )
            return add_indices(*alternatives)
    return IndexLiteral(value=_cardinality(axis, registry, visiting), sort=NAT)


def _trees(
    axis: AxisType, registry: Declarations, visiting: frozenset[TypeId]
) -> Iterator[ElementTree]:
    """Enumerate the element trees of a finite type in canonical order.

    Parameters
    ----------
    axis : AxisType
        The type.
    registry : KernelRegistry
        The declarations in scope.
    visiting : frozenset[TypeId]
        The families being enumerated around this one, to refuse
        recursion.

    Yields
    ------
    ElementTree
        Each element.

    Raises
    ------
    FiniteAxisError
        If the type is not finite.
    """
    if axis == BOOL:
        yield ElementTree(kind="bool", head="false")
        yield ElementTree(kind="bool", head="true")
        return
    if axis == UNIT:
        yield ElementTree(kind="unit")
        return
    extent = fin_extent(axis)
    if extent is not None:
        for position in range(_literal_size(axis, extent)):
            yield ElementTree(kind="position", head=str(position))
        return
    summands = _summand_types(axis)
    if summands is not None:
        for position, summand in enumerate(summands):
            for payload in _trees(summand, registry, visiting):
                yield ElementTree(
                    kind="injection", head=str(position), parts=(payload,)
                )
        return
    components = product_components(axis)
    if components is not None:
        for parts in cartesian(
            *(tuple(_trees(component, registry, visiting)) for component in components)
        ):
            yield ElementTree(kind="tuple", parts=tuple(parts))
        return
    if isinstance(axis, RecordType):
        if not axis.row.closed:
            raise _not_finite(axis, "an open record row has unknown fields")
        for parts in cartesian(
            *(
                tuple(_trees(field.type, registry, visiting))
                for field in axis.row.fields
            )
        ):
            yield ElementTree(kind="record", labels=axis.row.labels, parts=tuple(parts))
        return
    if isinstance(axis, VariantType):
        if not axis.row.closed:
            raise _not_finite(axis, "an open variant row has unknown alternatives")
        for field in axis.row.fields:
            for payload in _trees(field.type, registry, visiting):
                yield ElementTree(kind="variant", head=field.label, parts=(payload,))
        return
    if isinstance(axis, TypeApplication):
        family = family_of(axis, registry)
        if family is None:
            raise _not_finite(axis, "its values are not finitely many")
        if not family.closed:
            raise _not_finite(axis, "an opaque family has no constructor list")
        if hides_constructors(family):
            if stated_finite(family):
                raise _not_finite(
                    axis, "its signature states that it is finite and lists no values"
                )
            if len(family.constructors) > 1:
                raise _not_finite(
                    axis, "its signature leaves some of its constructors open"
                )
            raise _not_finite(
                axis,
                "its signature does not state that its values are finitely many; "
                "a signature states that with `family "
                f"{family.name.rpartition(':')[2]} : FinSet`",
            )
        if family.indices:
            raise _not_finite(
                axis, "an indexed family's constructors depend on its indices"
            )
        if family.type_constructor.id in visiting:
            raise _not_finite(axis, "a recursive family has infinitely many values")
        inner = visiting | {family.type_constructor.id}
        for identity in family.constructors:
            constructor = registry.constructors[identity]
            if constructor.telescope:
                raise _not_finite(
                    axis,
                    f"constructor {constructor.name!r} binds static variables of "
                    "its own",
                )
            fields = constructor_field_types(family, constructor, axis)
            for parts in cartesian(
                *(tuple(_trees(field, registry, inner)) for field in fields)
            ):
                yield ElementTree(
                    kind="constructor", head=constructor.name, parts=tuple(parts)
                )
        return
    raise _not_finite(axis, "only finite data types index an axis")


def element_label(tree: ElementTree) -> str:
    """The coordinate label of one element.

    Parameters
    ----------
    tree : ElementTree
        The element.

    Returns
    -------
    str
        Its surface spelling: ``true``, ``Red``, ``2``, ``Pair(Red, true)``,
        ``(Red, true)``, ``{a = Red, b = true}``, ``<a = Red>``, ``<a>``,
        ``inj[1](Red)``.
    """
    parts = [element_label(part) for part in tree.parts]
    if tree.kind in {"bool", "position"}:
        return tree.head
    if tree.kind == "injection":
        return f"inj[{tree.head}]({parts[0]})"
    if tree.kind == "unit":
        return "unit"
    if tree.kind == "constructor":
        return tree.head if not parts else f"{tree.head}({', '.join(parts)})"
    if tree.kind == "tuple":
        return f"({', '.join(parts)})"
    if tree.kind == "record":
        inner = ", ".join(
            f"{label} = {part}" for label, part in zip(tree.labels, parts, strict=True)
        )
        return "{" + inner + "}"
    payload = tree.parts[0]
    if payload.kind == "unit":
        return f"<{tree.head}>"
    return f"<{tree.head} = {parts[0]}>"


def axis_elements(axis: AxisType, registry: Declarations) -> tuple[AxisElement, ...]:
    """The elements of a finite type, in canonical order.

    Parameters
    ----------
    axis : AxisType
        A finite type.
    registry : KernelRegistry
        The declarations in scope.

    Returns
    -------
    tuple[AxisElement, ...]
        Each element with its coordinate label.

    Raises
    ------
    FiniteAxisError
        If the type is not finite, naming the property that fails.
    """
    return tuple(
        AxisElement(label=element_label(tree), tree=tree)
        for tree in _trees(axis, registry, frozenset())
    )


def axis_cardinality(axis: AxisType, registry: Declarations) -> int:
    """The number of elements of a finite type.

    Parameters
    ----------
    axis : AxisType
        A finite type.
    registry : KernelRegistry
        The declarations in scope.

    Returns
    -------
    int
        Its cardinality.

    Raises
    ------
    FiniteAxisError
        If the type is not finite.
    """
    return _cardinality(axis, registry, frozenset())


def _cardinality(
    axis: AxisType, registry: Declarations, visiting: frozenset[TypeId]
) -> int:
    """Count a finite type's elements without listing them.

    Parameters
    ----------
    axis : AxisType
        The type.
    registry : KernelRegistry
        The declarations in scope.
    visiting : frozenset[TypeId]
        The families enclosing this one.

    Returns
    -------
    int
        The count.

    Raises
    ------
    FiniteAxisError
        If the type is not finite.
    """
    extent = fin_extent(axis)
    if extent is not None:
        return _literal_size(axis, extent)
    summands = _summand_types(axis)
    if summands is not None:
        return sum(_cardinality(item, registry, visiting) for item in summands)
    if isinstance(axis, VariantType) or axis in (BOOL, UNIT):
        if isinstance(axis, VariantType) and axis.row.closed:
            return sum(
                _cardinality(field.type, registry, visiting)
                for field in axis.row.fields
            )
        return sum(1 for _ in _trees(axis, registry, visiting))
    components = product_components(axis)
    if components is not None:
        return _product(_cardinality(item, registry, visiting) for item in components)
    if isinstance(axis, RecordType) and axis.row.closed:
        return _product(
            _cardinality(field.type, registry, visiting) for field in axis.row.fields
        )
    if isinstance(axis, TypeApplication):
        family = family_of(axis, registry)
        if family is not None and enumerable(family) and not family.indices:
            if family.type_constructor.id in visiting:
                raise _not_finite(axis, "a recursive family has infinitely many values")
            inner = visiting | {family.type_constructor.id}
            total = 0
            for identity in family.constructors:
                constructor = registry.constructors[identity]
                if constructor.telescope:
                    raise _not_finite(
                        axis,
                        f"constructor {constructor.name!r} binds static variables "
                        "of its own",
                    )
                total += _product(
                    _cardinality(field, registry, inner)
                    for field in constructor_field_types(family, constructor, axis)
                )
            return total
    return sum(1 for _ in _trees(axis, registry, visiting))


def _product(counts: Iterator[int]) -> int:
    """The product of counts.

    Parameters
    ----------
    counts : Iterator[int]
        The factors.

    Returns
    -------
    int
        Their product; one for none.
    """
    total = 1
    for count in counts:
        total *= count
    return total


def element_ordinal(axis: AxisType, tree: ElementTree, registry: Declarations) -> int:
    """The position of one element in its type's canonical order.

    Parameters
    ----------
    axis : AxisType
        A finite type.
    tree : ElementTree
        An element of it.

    registry : Declarations
        The declarations in scope.

    Returns
    -------
    int
        The element's ordinal, computed by mixed radix without listing
        the type's elements.

    Raises
    ------
    FiniteAxisError
        If the type is not finite or the tree is not one of its elements.
    """
    return _ordinal(axis, tree, registry, frozenset())


def _ordinal(
    axis: AxisType,
    tree: ElementTree,
    registry: Declarations,
    visiting: frozenset[TypeId],
) -> int:
    """Rank one element tree within a finite type.

    Parameters
    ----------
    axis : AxisType
        The type.
    tree : ElementTree
        The element.
    registry : Declarations
        The declarations in scope.
    visiting : frozenset[TypeId]
        The families enclosing this one.

    Returns
    -------
    int
        The rank.

    Raises
    ------
    FiniteAxisError
        If the tree is not an element of the type.
    """
    if axis == BOOL and tree.kind == "bool":
        return 1 if tree.head == "true" else 0
    if axis == UNIT and tree.kind == "unit":
        return 0
    extent = fin_extent(axis)
    if extent is not None and tree.kind == "position":
        position = int(tree.head)
        if not 0 <= position < _literal_size(axis, extent):
            raise _not_element(axis, tree)
        return position
    summands = _summand_types(axis)
    if summands is not None and tree.kind == "injection" and tree.parts:
        chosen = int(tree.head)
        if not 0 <= chosen < len(summands):
            raise _not_element(axis, tree)
        offset = sum(
            _cardinality(item, registry, visiting) for item in summands[:chosen]
        )
        return offset + _ordinal(summands[chosen], tree.parts[0], registry, visiting)
    components = product_components(axis)
    if components is not None and tree.kind == "tuple":
        return _mixed(components, tree, registry, visiting, axis)
    if (
        isinstance(axis, RecordType)
        and tree.kind == "record"
        and tree.labels == axis.row.labels
    ):
        return _mixed(
            tuple(field.type for field in axis.row.fields),
            tree,
            registry,
            visiting,
            axis,
        )
    if isinstance(axis, VariantType) and tree.kind == "variant" and tree.parts:
        offset = 0
        for field in axis.row.fields:
            if field.label == tree.head:
                return offset + _ordinal(field.type, tree.parts[0], registry, visiting)
            offset += _cardinality(field.type, registry, visiting)
    if isinstance(axis, TypeApplication) and tree.kind == "constructor":
        family = family_of(axis, registry)
        if family is not None:
            _cardinality(axis, registry, visiting)
            inner = visiting | {family.type_constructor.id}
            offset = 0
            for identity in family.constructors:
                constructor = registry.constructors[identity]
                fields = constructor_field_types(family, constructor, axis)
                if constructor.name == tree.head:
                    return offset + _mixed(fields, tree, registry, inner, axis)
                offset += _product(
                    _cardinality(field, registry, inner) for field in fields
                )
    raise _not_element(axis, tree)


def _mixed(
    types: tuple[TypeExpr, ...],
    tree: ElementTree,
    registry: Declarations,
    visiting: frozenset[TypeId],
    axis: AxisType,
) -> int:
    """Rank the parts of a compound element lexicographically.

    Parameters
    ----------
    types : tuple[TypeExpr, ...]
        The parts' types: a constructor's fields, a product's components,
        or a record's fields in label order.
    tree : ElementTree
        The compound element.
    registry : Declarations
        The declarations in scope.
    visiting : frozenset[TypeId]
        The families enclosing the parts.
    axis : AxisType
        The compound type, for the diagnostic.

    Returns
    -------
    int
        The rank, the first part varying slowest.

    Raises
    ------
    FiniteAxisError
        If the parts do not match the types.
    """
    if len(types) != len(tree.parts):
        raise _not_element(axis, tree)
    rank = 0
    for type_, part in zip(types, tree.parts, strict=True):
        rank = rank * _cardinality(type_, registry, visiting) + _ordinal(
            type_, part, registry, visiting
        )
    return rank


def element_at(axis: AxisType, position: int, registry: Declarations) -> ElementTree:
    """The element at a position in a finite type's canonical order.

    The inverse of [`element_ordinal`][quivers.qiec.axes.element_ordinal]:
    the position is split by mixed radix without listing the type's
    elements.

    Parameters
    ----------
    axis : AxisType
        A finite type.
    position : int
        A position, from ``0`` to the type's cardinality less one.
    registry : Declarations
        The declarations in scope.

    Returns
    -------
    ElementTree
        The element.

    Raises
    ------
    FiniteAxisError
        If the type is not finite or the position is outside it.
    """
    count = _cardinality(axis, registry, frozenset())
    if not 0 <= position < count:
        raise FiniteAxisError(
            phrase(
                f"position {position} is outside ",
                mention_axis(axis),
                f", whose positions are 0 to {count - 1}",
            )
        )
    return _element_at(axis, position, registry, frozenset())


def _element_at(
    axis: AxisType,
    position: int,
    registry: Declarations,
    visiting: frozenset[TypeId],
) -> ElementTree:
    """Find the element at a position known to be in range.

    Parameters
    ----------
    axis : AxisType
        The type.
    position : int
        The position.
    registry : Declarations
        The declarations in scope.
    visiting : frozenset[TypeId]
        The families enclosing this one.

    Returns
    -------
    ElementTree
        The element.

    Raises
    ------
    FiniteAxisError
        If the type is not finite.
    """
    if axis == BOOL:
        return ElementTree(kind="bool", head="true" if position else "false")
    if axis == UNIT:
        return ElementTree(kind="unit")
    if fin_extent(axis) is not None:
        return ElementTree(kind="position", head=str(position))
    summands = _summand_types(axis)
    if summands is not None:
        for chosen, summand in enumerate(summands):
            size = _cardinality(summand, registry, visiting)
            if position < size:
                return ElementTree(
                    kind="injection",
                    head=str(chosen),
                    parts=(_element_at(summand, position, registry, visiting),),
                )
            position -= size
    components = product_components(axis)
    if components is not None:
        return ElementTree(
            kind="tuple", parts=_digits_at(components, position, registry, visiting)
        )
    if isinstance(axis, RecordType):
        return ElementTree(
            kind="record",
            labels=axis.row.labels,
            parts=_digits_at(
                tuple(field.type for field in axis.row.fields),
                position,
                registry,
                visiting,
            ),
        )
    if isinstance(axis, VariantType):
        for field in axis.row.fields:
            size = _cardinality(field.type, registry, visiting)
            if position < size:
                return ElementTree(
                    kind="variant",
                    head=field.label,
                    parts=(_element_at(field.type, position, registry, visiting),),
                )
            position -= size
    if isinstance(axis, TypeApplication):
        family = family_of(axis, registry)
        if family is not None:
            inner = visiting | {family.type_constructor.id}
            for identity in family.constructors:
                constructor = registry.constructors[identity]
                fields = constructor_field_types(family, constructor, axis)
                size = _product(
                    _cardinality(field, registry, inner) for field in fields
                )
                if position < size:
                    return ElementTree(
                        kind="constructor",
                        head=constructor.name,
                        parts=_digits_at(fields, position, registry, inner),
                    )
                position -= size
    raise _not_finite(axis, "only finite data types have positioned elements")


def _digits_at(
    types: tuple[TypeExpr, ...],
    position: int,
    registry: Declarations,
    visiting: frozenset[TypeId],
) -> tuple[ElementTree, ...]:
    """The parts of a compound element at a position, the first slowest.

    Parameters
    ----------
    types : tuple[TypeExpr, ...]
        The parts' types.
    position : int
        The compound element's position.
    registry : Declarations
        The declarations in scope.
    visiting : frozenset[TypeId]
        The families enclosing the parts.

    Returns
    -------
    tuple[ElementTree, ...]
        Each part's element.
    """
    digits: list[int] = []
    for type_ in reversed(types):
        size = _cardinality(type_, registry, visiting)
        digits.append(position % size)
        position //= size
    return tuple(
        _element_at(type_, digit, registry, visiting)
        for type_, digit in zip(types, reversed(digits), strict=True)
    )


def _not_element(axis: AxisType, tree: ElementTree) -> FiniteAxisError:
    """The refusal of a value that is not an element of an axis type.

    Parameters
    ----------
    axis : AxisType
        The type.
    tree : ElementTree
        The value.

    Returns
    -------
    FiniteAxisError
        The diagnostic.
    """
    return FiniteAxisError(
        phrase(f"{element_label(tree)} is not an element of ", mention_axis(axis))
    )


FAMILY_ITEM_AXIS_OBSERVER: ContextVar[Callable[[FamilyDecl], None] | None] = ContextVar(
    "FAMILY_ITEM_AXIS_OBSERVER", default=None
)
"""The observer of axes over the ``family`` items of signatures, if any.

A migration sets it around a check to read source whose signatures state no
finiteness. Each axis over an item ``family T : Type`` or
``family T : FinSet`` is then reported, and either is read as an abstract
alphabet; without an observer an axis over the first is refused."""


def _family_item_axis(family: FamilyDecl) -> bool:
    """Report an axis over a signature's family, and say whether it is one.

    Parameters
    ----------
    family : FamilyDecl
        The family an axis ranges over.

    Returns
    -------
    bool
        True when its signature states that the family is finite, or an
        observer reads it so; False for a family with any named constructor.
    """
    if not hides_constructors(family) or len(family.constructors) != 1:
        return False
    observer = FAMILY_ITEM_AXIS_OBSERVER.get()
    if observer is not None:
        observer(family)
    return observer is not None or stated_finite(family)


def is_abstract_alphabet(axis: AxisType, registry: Declarations) -> bool:
    """Whether a type is an abstract alphabet.

    An abstract alphabet is a finite type whose elements are not all known
    where it is used: the ``alphabet`` item of a functor's parameter, or a
    ``family T : FinSet`` item at its static arguments, in the functor's
    body (`quivers.qiec.abstract_families`). A ``family T : Type`` item is
    none, since its signature does not state that ``T`` is finite.

    Parameters
    ----------
    axis : AxisType
        A type.
    registry : Declarations
        The declarations in scope.

    Returns
    -------
    bool
        True for an abstract alphabet.
    """
    if not isinstance(axis, TypeApplication):
        return False
    family = family_of(axis, registry)
    return (
        family is not None
        and not family.indices
        and (not family.closed or _family_item_axis(family))
    )


def abstract_alphabets(
    axis: AxisType, registry: Declarations
) -> tuple[TypeApplication, ...]:
    """The abstract alphabets a finite type is built from.

    A type built from abstract alphabets by the constructions that keep a
    type finite (families of finite fields, records, variants, products)
    has finitely many elements once each alphabet is known, so it indexes
    an axis whose extent is fixed when the alphabets are.

    Parameters
    ----------
    axis : AxisType
        A type.
    registry : Declarations
        The declarations in scope.

    Returns
    -------
    tuple[TypeApplication, ...]
        Each abstract alphabet the type reaches, once, in the order its
        elements are laid out; empty for a finite type.

    Raises
    ------
    FiniteAxisError
        If the type is finite neither as it is nor once its alphabets are
        known.
    """
    found: dict[TypeApplication, None] = {}
    _reach_alphabets(axis, registry, frozenset(), found)
    return tuple(found)


def _reach_alphabets(
    axis: AxisType,
    registry: Declarations,
    visiting: frozenset[TypeId],
    found: dict[TypeApplication, None],
) -> None:
    """Record the abstract alphabets a type reaches, checking it finite.

    Parameters
    ----------
    axis : AxisType
        The type.
    registry : Declarations
        The declarations in scope.
    visiting : frozenset[TypeId]
        The families enclosing this one, to refuse recursion.
    found : dict[TypeApplication, None]
        Receives each alphabet once.

    Raises
    ------
    FiniteAxisError
        If the type is not finite modulo its abstract alphabets.
    """
    if is_abstract_alphabet(axis, registry):
        found[cast(TypeApplication, axis)] = None
        return
    if fin_extent(axis) is not None:
        return
    components = product_components(axis) or _summand_types(axis)
    if components is not None:
        for component in components:
            _reach_alphabets(component, registry, visiting, found)
        return
    if isinstance(axis, RecordType | VariantType):
        if not axis.row.closed:
            what = "record row has unknown fields"
            if isinstance(axis, VariantType):
                what = "variant row has unknown alternatives"
            raise _not_finite(axis, f"an open {what}")
        for field in axis.row.fields:
            _reach_alphabets(field.type, registry, visiting, found)
        return
    if isinstance(axis, TypeApplication):
        family = family_of(axis, registry)
        if family is not None and enumerable(family) and not family.indices:
            if family.type_constructor.id in visiting:
                raise _not_finite(axis, "a recursive family has infinitely many values")
            inner = visiting | {family.type_constructor.id}
            for identity in family.constructors:
                constructor = registry.constructors[identity]
                if constructor.telescope:
                    raise _not_finite(
                        axis,
                        f"constructor {constructor.name!r} binds static variables "
                        "of its own",
                    )
                for field in constructor_field_types(family, constructor, axis):
                    _reach_alphabets(field, registry, inner, found)
            return
    # Every other type is finite exactly when it can be counted, and the
    # count refuses it with the property that fails.
    _cardinality(axis, registry, visiting)


def axis_dimension(axis: AxisType, registry: Declarations) -> IndexTerm:
    """The dimension of an axis over a finite type.

    One finite type has one dimension. The axis over ``Fin e`` is the plain
    extent ``e``, the positional axis; every other finite type names its
    axis (`axis_extent`).

    Parameters
    ----------
    axis : AxisType
        A finite type, or a type built from abstract
        alphabets.
    registry : Declarations
        The declarations in scope.

    Returns
    -------
    IndexTerm
        The dimension.

    Raises
    ------
    FiniteAxisError
        If the type is not finite, even once its alphabets are known.
    """
    extent = fin_extent(axis)
    if extent is not None:
        return extent
    return axis_extent(axis, registry)


def axis_extent(
    axis: AxisType, registry: Declarations
) -> AxisExtent | AbstractAxisExtent:
    """The dimension of an axis named by a finite type.

    The axis is named by an [`AxisExtent`][quivers.qiec.types.AxisExtent]
    when the type's size is a number, and by an
    [`AbstractAxisExtent`][quivers.qiec.types.AbstractAxisExtent] when it
    is not: when the type reaches an abstract alphabet, whose size is an
    atom until the alphabet is realized, or a ``Fin`` whose extent is a
    static variable. Either way the abstract extent carries the size
    polynomial (`axis_size`).

    Parameters
    ----------
    axis : AxisType
        A finite type other than ``Fin e``, or a type built
        from abstract alphabets.
    registry : Declarations
        The declarations in scope.

    Returns
    -------
    AxisExtent or AbstractAxisExtent
        The named extent.

    Raises
    ------
    FiniteAxisError
        If the type is not finite, even once its alphabets are known.
    TypeError
        If the type is ``Fin e``, whose axis is positional, not named
        (`axis_dimension`).
    """
    return named_extent(axis, axis_size(axis, registry))


def named_extent(axis: AxisType, size: IndexTerm) -> AxisExtent | AbstractAxisExtent:
    """The dimension of an axis named by a finite type of a given size.

    Parameters
    ----------
    axis : AxisType
        A finite type other than ``Fin e``, or a type built
        from abstract alphabets.
    size : IndexTerm
        Its size polynomial, as `axis_size` gives it. A rule that forms
        the type from parts of known dimensions, such as a sum from its
        summands, gives the size from theirs without the declarations.

    Returns
    -------
    AxisExtent or AbstractAxisExtent
        The closed extent of a size that is a number; the abstract extent
        carrying the size otherwise.

    Raises
    ------
    TypeError
        If the size is a number and the axis is ``Fin e``, whose axis is
        positional; or the size is not a number and the axis is not a
        family, record, variant, product, or sum.
    """
    if fin_extent(axis) is not None:
        raise TypeError(
            f"{render_axis(axis)} is a positional axis; its dimension is its extent"
        )
    if (
        isinstance(size, IndexLiteral)
        and not isinstance(size, AxisExtent)
        and isinstance(size.value, int)
    ):
        return AxisExtent(value=size.value, sort=NAT, axis=axis)
    if not isinstance(axis, TypeApplication | RecordType | VariantType):
        raise TypeError(
            f"{render_axis(axis)} has the size {render_static(size)}, which is "
            "not a number, but it is not a type built from parts"
        )
    return AbstractAxisExtent(axis=axis, size=size)


def dimension_size(dimension: IndexTerm) -> IndexTerm:
    """The number of positions of a tensor dimension, as a size polynomial.

    Parameters
    ----------
    dimension : IndexTerm
        A tensor dimension: a positional extent, or an axis named by a
        finite type.

    Returns
    -------
    IndexTerm
        The literal of a closed named axis; the size polynomial of an
        abstract one, in its static variables and its families' size
        atoms; a positional extent itself.
    """
    if isinstance(dimension, AxisExtent):
        return IndexLiteral(value=dimension.value, sort=NAT)
    if isinstance(dimension, AbstractAxisExtent):
        return dimension.size
    return dimension


def registration_order(
    families: Iterable[FamilyDecl], constructors: Iterable[ConstructorDecl]
) -> tuple[ConstructorDecl, ...]:
    """Order constructors so each follows those its fields' axes enumerate.

    A constructor field of type ``Real[T]`` has an axis whose extent is the
    number of values of ``T``, which the constructors of the families ``T``
    reaches determine, so checking the field reads them. Families keep
    their given order where no axis relates them, and each family's
    constructors keep theirs; the order depends only on the declarations,
    not on the order a lowering produced them in.

    Parameters
    ----------
    families : Iterable[FamilyDecl]
        The families the constructors belong to.
    constructors : Iterable[ConstructorDecl]
        The constructors, grouped by family in their declared order.

    Returns
    -------
    tuple[ConstructorDecl, ...]
        The constructors, each family's after those of every family its
        fields' axes reach.

    Raises
    ------
    FiniteAxisError
        If a field of a family's constructors indexes a tensor by a type
        that reaches the family itself.
    """
    declared = tuple(families)
    by_type = {family.type_constructor.id: family for family in declared}
    names = {family.id: family.name for family in declared}
    grouped: dict[FamilyId, list[ConstructorDecl]] = {}
    for constructor in constructors:
        grouped.setdefault(constructor.family, []).append(constructor)

    def reach(type_: AxisType, seen: dict[FamilyId, None]) -> None:
        """Record families reached by the finite type, in discovery order.

        Parameters
        ----------
        type_ : AxisType
            The type being enumerated.
        seen : dict[FamilyId, None]
            Receives each family once, including those in its fields.
        """
        components = product_components(type_)
        if components is not None:
            for component in components:
                reach(component, seen)
            return
        if isinstance(type_, (RecordType, VariantType)):
            for field in type_.row.fields:
                reach(field.type, seen)
            return
        if not isinstance(type_, TypeApplication):
            return
        family = by_type.get(type_.constructor.id)
        if family is None or family.id in seen:
            return
        seen[family.id] = None
        for constructor in grouped.get(family.id, ()):
            for field in constructor_field_types(family, constructor, type_):
                reach(field, seen)

    def dependencies(family: FamilyId) -> tuple[FamilyId, ...]:
        """Find the families a constructor's tensor axes enumerate.

        Parameters
        ----------
        family : FamilyId
            The owner of the constructors whose fields are inspected.

        Returns
        -------
        tuple[FamilyId, ...]
            The families reached from the owner's named axes.
        """
        seen: dict[FamilyId, None] = {}
        for constructor in grouped[family]:
            for field in constructor.fields:
                for shape in named_extents(field.type):
                    for dimension in shape.dimensions:
                        if isinstance(dimension, AxisExtent):
                            reach(dimension.axis, seen)
        return tuple(seen)

    ordered: list[ConstructorDecl] = []
    finished: set[FamilyId] = set()
    open_: set[FamilyId] = set()

    def visit(family: FamilyId) -> None:
        """Append a family's constructors after those of its axis dependencies.

        Parameters
        ----------
        family : FamilyId
            The family being ordered.

        Raises
        ------
        FiniteAxisError
            If a tensor axis dependency returns to an open family.
        """
        if family in finished:
            return
        if family in open_:
            raise FiniteAxisError(
                f"{names[family]} cannot index a tensor axis: "
                "a field of its constructors indexes a tensor by a type that "
                "reaches it, so its values are not finitely many"
            )
        open_.add(family)
        for dependency in dependencies(family):
            if dependency in grouped:
                visit(dependency)
        open_.discard(family)
        finished.add(family)
        ordered.extend(grouped[family])

    for family in tuple(grouped):
        visit(family)
    return tuple(ordered)


def named_extents(root: object) -> Iterator[ShapeIndex]:
    """Every shape under a static term or kernel node that names an axis.

    Parameters
    ----------
    root : object
        A type, a static term, or any kernel node.

    Yields
    ------
    ShapeIndex
        Each shape with at least one named dimension, once per occurrence.
    """
    stack: list[object] = [root]
    while stack:
        node = stack.pop()
        if isinstance(node, tuple):
            stack.extend(node)
        elif isinstance(node, ShapeIndex):
            if named_dimensions(node.dimensions):
                yield node
            stack.extend(node.dimensions)
        elif isinstance(node, AxisExtent | AbstractAxisExtent):
            stack.append(node.axis)
        elif isinstance(node, QiecModel):
            stack.extend(getattr(node, name) for name in type(node).__field_specs__)


def check_axes(root: object, registry: Declarations) -> None:
    """Check every named shape and every abstract family's size under a term.

    A named dimension must be the cardinality of a finite type, and the
    size atom of a family (`size_atom`) may stand only where that family
    is an abstract alphabet: declared here, and not enumerable.

    Parameters
    ----------
    root : object
        A type or other static term.
    registry : Declarations
        The declarations in scope.

    Raises
    ------
    FiniteAxisError
        If an axis is not finite, its extent is not its cardinality, or a
        size atom names a family that is not an abstract alphabet here.
    """
    for shape in named_extents(root):
        for dimension in shape.dimensions:
            if isinstance(dimension, AxisExtent | AbstractAxisExtent):
                check_axis_extent(dimension, registry)
    if isinstance(root, QiecModel):
        for atom in _atoms_under(root):
            check_size_atom(atom, registry)


def _atoms_under(root: QiecModel) -> Iterator[IndexVariable]:
    """Every size atom under a static term or kernel node.

    Parameters
    ----------
    root : QiecModel
        A type, a static term, or any kernel node.

    Yields
    ------
    IndexVariable
        Each atom, once per occurrence.
    """
    stack: list[QiecModel] = [root]
    while stack:
        node = stack.pop()
        if isinstance(node, IndexVariable):
            if node.size_of is not None:
                yield node
            continue
        for name in type(node).__field_specs__:
            pending = [getattr(node, name)]
            while pending:
                value = pending.pop()
                if isinstance(value, tuple):
                    pending.extend(value)
                elif isinstance(value, QiecModel):
                    stack.append(value)


def check_size_atom(atom: IndexVariable, registry: Declarations) -> None:
    """Check that a size atom stands for an abstract alphabet in scope.

    Parameters
    ----------
    atom : IndexVariable
        A variable whose ``size_of`` names a family.
    registry : Declarations
        The declarations in scope.

    Raises
    ------
    FiniteAxisError
        If the family is not declared here, or its constructors are all
        known, so its size is a number and no atom stands for it.
    TypeError
        If the variable is not a size atom.
    """
    if atom.size_of is None:
        raise TypeError(f"{atom.name} is a static variable, not a size atom")
    if family_of(atom.size_of, registry) is None:
        raise FiniteAxisError(
            phrase(
                "the size ", mention_static(atom), " names a family not declared here"
            )
        )
    if not is_abstract_alphabet(atom.size_of, registry):
        raise FiniteAxisError(
            phrase(
                "the size ",
                mention_static(atom),
                " names a family whose elements are "
                "known here, so its size is the number of them",
            )
        )


def check_axis_extent(
    extent: AxisExtent | AbstractAxisExtent, registry: Declarations
) -> None:
    """Check that a named extent is its axis's cardinality.

    Parameters
    ----------
    extent : AxisExtent
        A named dimension.
    registry : KernelRegistry
        The declarations in scope.

    Raises
    ------
    FiniteAxisError
        If the axis is not finite, is ``Fin e`` (whose axis is the plain
        extent ``e``), or the extent is not its cardinality: an abstract
        extent's size polynomial must be the axis's, and must not be a
        number, whose axis is an ``AxisExtent``.
    """
    if fin_extent(extent.axis) is not None:
        raise FiniteAxisError(
            phrase(
                "axis ",
                mention_axis(extent.axis),
                " is positional: its dimension is its extent, not a named extent",
            )
        )
    if isinstance(extent, AbstractAxisExtent):
        size = axis_size(extent.axis, registry)
        if multiply_indices(size) != multiply_indices(extent.size) or isinstance(
            size, IndexLiteral
        ):
            raise FiniteAxisError(
                phrase(
                    "axis ",
                    mention_axis(extent.axis),
                    " has size ",
                    mention_static(size),
                    ", not the claimed size ",
                    mention_static(extent.size),
                )
            )
        return
    count = axis_cardinality(extent.axis, registry)
    if count != extent.value:
        raise FiniteAxisError(
            phrase(
                "axis ",
                mention_axis(extent.axis),
                f" has {count} elements, not the claimed extent {extent.value}",
            )
        )


def closed_axis(dimension: IndexTerm) -> bool:
    """Whether a dimension is named by a finite type no module can change.

    Parameters
    ----------
    dimension : IndexTerm
        A tensor dimension.

    Returns
    -------
    bool
        True for an [`AxisExtent`][quivers.qiec.types.AxisExtent], whose
        type reaches no abstract family.
    """
    return isinstance(dimension, AxisExtent)


def apart(left: IndexTerm, right: IndexTerm) -> bool:
    """Whether two dimensions differ under every realization.

    A choice made by the type of an axis, such as which axis an index
    selects, holds at every application of a functor only when it does not
    depend on the modules supplied for the functor's parameters. Two
    dimensions are apart when no realization of the abstract families and
    no instantiation of the extent variables makes them equal. Two closed
    named axes are apart when their types differ, a closed named axis is
    apart from a positional literal, and two positional literals are apart
    when their values differ. An abstract axis is apart from nothing, since
    a family of sort ``Type`` may be realized by any finite type or by
    ``Fin n``, and neither is a positional extent that is not a literal,
    since inference may solve an extent variable to a named extent. A
    plain extent ``e`` is the axis over ``Fin e``, so these rules are the
    one rule for finite types: two dimensions are apart when their types
    differ under every realization and instantiation.

    Parameters
    ----------
    left, right : IndexTerm
        Two tensor dimensions.

    Returns
    -------
    bool
        True when the two can never be equal.
    """
    if closed_axis(left) and closed_axis(right):
        return left != right
    if closed_axis(left) or closed_axis(right):
        other = right if closed_axis(left) else left
        return _positional_literal(other)
    if _positional_literal(left) and _positional_literal(right):
        return left != right
    return False


def int_apart(dimension: IndexTerm) -> bool:
    """Whether an ``Int`` index can never select a dimension.

    An ``Int`` selects a positional axis, of some extent it does not fix,
    so it is apart from exactly the closed named axes: an abstract axis may
    be realized by ``Fin n``.

    Parameters
    ----------
    dimension : IndexTerm
        A tensor dimension.

    Returns
    -------
    bool
        True for a closed named axis.
    """
    return closed_axis(dimension)


def _positional_literal(dimension: IndexTerm) -> bool:
    """Whether a dimension is a positional extent of a known size.

    Parameters
    ----------
    dimension : IndexTerm
        A tensor dimension.

    Returns
    -------
    bool
        True for the integer literal of ``Fin n`` with ``n`` written as a
        number.
    """
    return (
        isinstance(dimension, IndexLiteral)
        and not isinstance(dimension, AxisExtent)
        and isinstance(dimension.value, int)
        and not isinstance(dimension.value, bool)
    )


def permuted_axes_note(
    actual: StaticArgument, expected: StaticArgument
) -> tuple[str | Mention, ...]:
    """The remedy for two tensor types whose axes differ only in order.

    A tensor type's axes are its layout, so a tensor over the same axes in
    another order has another type, related to the first by a transpose
    the program writes.

    Parameters
    ----------
    actual : StaticArgument
        The type a term has.
    expected : StaticArgument
        The type its position requires.

    Returns
    -------
    tuple[str | Mention, ...]
        The pieces of a sentence beginning with ``"; "`` when both are
        tensors of one element type whose axes are one another's
        permutation, naming the transpose to write; empty otherwise.
    """
    if not is_type(actual) or not is_type(expected):
        return ()
    left = tensor_shape(actual)
    right = tensor_shape(expected)
    if left is None or right is None or left[0] != right[0]:
        return ()
    have, want = tuple(left[1]), tuple(right[1])
    if have == want or len(have) != len(want):
        return ()
    remaining = list(have)
    for dimension in want:
        if dimension not in remaining:
            return ()
        remaining.remove(dimension)
    names = [f"x{position}" for position in range(len(want))]
    source = _permutation_source(have, want)
    binders: list[str | Mention] = []
    for name, dimension in zip(names, want, strict=True):
        binders.extend(
            ((", " if binders else "") + f"{name} : ", mention_dimension(dimension))
        )
    indices = ", ".join(names[position] for position in source)
    return (
        "; the axes are the same in another order, and a tensor's axes in "
        "order are its layout, so the types differ: write the transpose, "
        "as `for ",
        *binders,
        f". t[{indices}]` for the tensor `t`",
    )


def _permutation_source(
    have: tuple[IndexTerm, ...], want: tuple[IndexTerm, ...]
) -> tuple[int, ...]:
    """For each axis a tensor has, the position it takes in another order.

    Repeats of one dimension keep their relative order.

    Parameters
    ----------
    have : tuple[IndexTerm, ...]
        The axes the tensor has.
    want : tuple[IndexTerm, ...]
        The same axes in the order required.

    Returns
    -------
    tuple[int, ...]
        For each position of ``have``, the position of ``want`` it fills.
    """
    taken: set[int] = set()
    placed: list[int] = []
    for dimension in have:
        target = next(
            position
            for position, wanted in enumerate(want)
            if position not in taken and wanted == dimension
        )
        taken.add(target)
        placed.append(target)
    return tuple(placed)


def tensor_axes(
    dimensions: tuple[IndexTerm, ...], registry: Declarations
) -> tuple[TensorAxis, ...]:
    """The axes of a tensor, with names and coordinate labels.

    Parameters
    ----------
    dimensions : tuple[IndexTerm, ...]
        The tensor's dimensions, in the type's order.
    registry : KernelRegistry
        The declarations in scope.

    Returns
    -------
    tuple[TensorAxis, ...]
        One entry per dimension. A name that repeats within the tensor is
        suffixed ``#1``, ``#2``, ... by occurrence, so every axis has a
        distinct name.
    """
    names = [axis_name(dimension) for dimension in dimensions]
    counts = {name: names.count(name) for name in names}
    seen: dict[str, int] = {}
    axes: list[TensorAxis] = []
    for name, dimension in zip(names, dimensions, strict=True):
        if counts[name] > 1:
            seen[name] = seen.get(name, 0) + 1
            name = f"{name}#{seen[name]}"
        if isinstance(dimension, AbstractAxisExtent):
            axes.append(TensorAxis(name=name, extent=None, coordinates=(), named=True))
        elif isinstance(dimension, AxisExtent):
            axes.append(
                TensorAxis(
                    name=name,
                    extent=int(dimension.value),
                    coordinates=tuple(
                        element.label
                        for element in axis_elements(dimension.axis, registry)
                    ),
                    named=True,
                )
            )
        elif isinstance(dimension, IndexLiteral) and isinstance(dimension.value, int):
            axes.append(
                TensorAxis(
                    name=name,
                    extent=dimension.value,
                    coordinates=tuple(
                        str(position) for position in range(dimension.value)
                    ),
                )
            )
        else:
            axes.append(TensorAxis(name=name, extent=None))
    return tuple(axes)


def named_dimensions(dimensions: tuple[IndexTerm, ...]) -> bool:
    """Whether any dimension is named by a finite type.

    Parameters
    ----------
    dimensions : tuple[IndexTerm, ...]
        A tensor's dimensions.

    Returns
    -------
    bool
        True when one is an `AxisExtent`.
    """
    return any(
        isinstance(dimension, AxisExtent | AbstractAxisExtent)
        for dimension in dimensions
    )


def positional_dimension(dimension: IndexTerm) -> IndexTerm:
    """One dimension with its name forgotten.

    Parameters
    ----------
    dimension : IndexTerm
        A dimension.

    Returns
    -------
    IndexTerm
        The plain extent of a named dimension; any other dimension itself.
    """
    if isinstance(dimension, AxisExtent):
        return IndexLiteral(value=dimension.value, sort=NAT)
    return dimension


def _projected_element_extent(node: FromOrdinal) -> IndexTerm | None:
    """The extent of the ``Fin e`` a projection's elements belong to.

    Parameters
    ----------
    node : FromOrdinal
        The projection.

    Returns
    -------
    IndexTerm or None
        ``e`` when the elements are those of ``Fin e``; ``None`` for any
        other finite type.
    """
    shape = tensor_shape(node.result_type)
    return fin_extent(node.result_type if shape is None else shape[0])


def _checked_position(node: FromOrdinal, memo: dict[int, object]) -> object:
    """The first-order form of a checked projection onto ``Fin e``.

    The positions ``0`` to ``e - 1`` tabulated and selected at the
    projected position: a selection outside them fails as every
    out-of-range selection does, on every backend.

    Parameters
    ----------
    node : FromOrdinal
        The projection.
    memo : dict[int, object]
        The erasure memo.

    Returns
    -------
    object
        The erased selection, of type ``Int`` or a tensor of ``Int``.
    """
    extent = _projected_element_extent(node)
    assert extent is not None, "a checked position is projected onto Fin e"
    plain = cast(IndexTerm, _erase(extent, memo))
    binder = Local(name="position", type=INT)
    table = Comprehension(
        binder=binder,
        extent=plain,
        body=Var(local=binder),
        result_type=tensor_type(INT, (plain,)),
    )
    return Gather(
        value=table,
        index=cast(Value, _erase(node.value, memo)),
        result_type=cast(TypeExpr, _erase(node.result_type, memo)),
    )


def _erase(node: object, memo: dict[int, object]) -> object:
    """Forget the axis names in one node and everything under it.

    Parameters
    ----------
    node : object
        A kernel record, a tuple, or a leaf.
    memo : dict[int, object]
        The erasure of each node already visited, by identity, so a shared
        subgraph is rebuilt once.

    Returns
    -------
    object
        The node with every named extent replaced by its plain extent and
        every ``Fin`` type by ``Int``, whose values are its positions, so
        the position of an element of ``Fin e`` is the element and a
        projection onto ``Fin e`` a checked selection; the
        node itself when nothing under it is named. An axis whose size
        holds the size of an abstract family has no plain extent: it stays
        an abstract extent, its axis erased, as a checking program's
        abstract type.

    Raises
    ------
    TypeError
        If the node holds the size of an abstract family outside such an
        axis, which only a checking program's types reach.
    """
    known = memo.get(id(node))
    if known is not None:
        return known
    result: object = node
    if isinstance(node, AxisExtent):
        result = IndexLiteral(value=node.value, sort=NAT)
    elif isinstance(node, AbstractAxisExtent) and not size_atoms(node.size):
        result = _erase(node.size, memo)
    elif isinstance(node, AbstractAxisExtent):
        axis = _erase(node.axis, memo)
        if axis is not node.axis:
            result = node.with_(axis=axis)
    elif isinstance(node, IndexVariable) and node.size_of is not None:
        raise TypeError(
            f"the size {render_static(node)} of an abstract family reaches the "
            "first-order boundary, which only a checking program's abstract "
            "type would"
        )
    elif isinstance(node, TypeApplication) and fin_extent(node) is not None:
        result = INT
    elif isinstance(node, Ordinal) and fin_extent(node.axis) is not None:
        result = _erase(node.value, memo)
    elif isinstance(node, FromOrdinal) and _projected_element_extent(node) is not None:
        result = _checked_position(node, memo)
    elif isinstance(node, tuple):
        items = tuple(_erase(item, memo) for item in node)
        if any(new is not old for new, old in zip(items, node, strict=True)):
            result = items
    elif isinstance(node, QiecModel):
        changes = {
            name: erased
            for name in type(node).__field_specs__
            if (erased := _erase(getattr(node, name), memo)) is not getattr(node, name)
        }
        if changes:
            result = node.with_(**changes)
    memo[id(node)] = result
    return result


def erase_axes[T](root: T) -> T:
    """Forget every axis name in a kernel graph.

    The compiled runtime and every transpile target read arrays by
    position, in the order of their types' axes, and read an element of
    ``Fin n`` as the integer it is; this is the boundary where names stop.

    Parameters
    ----------
    root : T
        A module, or any kernel node.

    Returns
    -------
    T
        The graph with every named extent replaced by its plain extent and
        every ``Fin`` type by ``Int``; the root itself when it names
        neither.

    Raises
    ------
    TypeError
        If the graph holds the size of an abstract family outside the
        abstract axis it sizes, or the ordinal of an element of one: a
        checking program's types, which no backend runs.
    """
    if isinstance(root, QiecModel):
        key = id(root)
        entry = _ERASED.get(key)
        if entry is not None and entry[0]() is root:
            return cast(T, root if entry[1] is None else entry[1])
        erased = _erase(root, {})
        # An unchanged root is remembered as None, so the entry holds no
        # strong reference to the root it is keyed by.
        _ERASED[key] = (
            weakref.ref(root, _forgetter(_ERASED, key)),
            None if erased is root else cast(QiecModel, erased),
        )
        return cast(T, erased)
    return cast(T, _erase(root, {}))


def _forgetter[V](
    cache: dict[int, tuple[weakref.ref[QiecModel], V]], key: int
) -> Callable[[weakref.ref[QiecModel]], None]:
    """The callback that drops a collected root's entry from a cache.

    Parameters
    ----------
    cache : dict[int, tuple[weakref.ref[QiecModel], V]]
        The cache, bound when the entry is made, since module globals may
        already be gone at interpreter shutdown.
    key : int
        The identity the entry is stored under.

    Returns
    -------
    Callable[[weakref.ref[QiecModel]], None]
        Drops the entry for the dead reference, unless it was replaced.
    """

    def forget(reference: weakref.ref[QiecModel]) -> None:
        """Drop the entry of a collected root, unless already replaced.

        Parameters
        ----------
        reference : weakref.ref[QiecModel]
            The dead reference.
        """
        current = cache.get(key)
        if current is not None and current[0] is reference:
            del cache[key]

    return forget


def is_axis_erased(root: QiecModel) -> bool:
    """Whether a kernel graph is axis-erased: erasing axis names fixes it.

    An axis-erased graph is one `erase_axes` returns unchanged: it names no
    axis, holds no ``Fin`` type and no ordinal of a finite element, so it
    is in the erased type system the compiled runtime and every transpile
    target read, where a dimension is its plain extent and an element of
    ``Fin n`` the integer it is. Every graph `erase_axes` returns is one,
    and no other graph is, so the property is read off the graph itself and
    no stored mark can claim it. The answer is remembered for the graph's
    life, by identity and without keeping the graph alive.

    Parameters
    ----------
    root : QiecModel
        A module, or any kernel node.

    Returns
    -------
    bool
        Whether erasing the graph's axis names returns the graph itself;
        false for a graph that holds the size of an abstract family outside
        the axis it sizes, which `erase_axes` refuses as a checking
        program's type.
    """
    key = id(root)
    erased = _ERASED.get(key)
    if erased is not None and erased[0]() is root:
        return erased[1] is None
    known = _AXIS_ERASED.get(key)
    if known is not None and known[0]() is root:
        return known[1]
    try:
        erased_root = _erase(root, {}) is root
    except TypeError:
        erased_root = False
    _AXIS_ERASED[key] = (weakref.ref(root, _forgetter(_AXIS_ERASED, key)), erased_root)
    return erased_root


_ERASED: dict[int, tuple[weakref.ref[QiecModel], QiecModel | None]] = {}
"""The erasure of each live root already erased, keyed by the root's identity.

Two equal modules are distinct objects whose readers may compare what they
are given by identity, so an erasure is never shared between them: the key
is ``id(root)``, guarded by a weak reference that must still be the root,
and dropped when the root is collected. ``None`` records a root erasure
leaves unchanged.
"""

_AXIS_ERASED: dict[int, tuple[weakref.ref[QiecModel], bool]] = {}
"""Whether each live root `is_axis_erased` judged and never erased is axis-erased.

Keyed and guarded as `_ERASED` is; only the answer is kept, not the erased
graph, since a module's registry is built many times over its life.
"""


__all__ = [
    "AxisElement",
    "Declarations",
    "ElementTree",
    "FiniteAxisError",
    "TensorAxis",
    "abstract_alphabets",
    "axis_cardinality",
    "axis_dimension",
    "dimension_size",
    "axis_elements",
    "axis_extent",
    "axis_size",
    "apart",
    "check_axes",
    "named_extent",
    "constructor_field_types",
    "check_axis_extent",
    "check_size_atom",
    "element_label",
    "element_at",
    "element_ordinal",
    "erase_axes",
    "is_axis_erased",
    "family_of",
    "is_abstract_alphabet",
    "int_apart",
    "closed_axis",
    "permuted_axes_note",
    "named_dimensions",
    "named_extents",
    "positional_dimension",
    "product_components",
    "registration_order",
    "tensor_axes",
]
