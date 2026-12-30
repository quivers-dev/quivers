"""The declared object each axis of a value ranges over.

Two finite sets of one size are two objects, while a tensor type records
only the size of each of its axes. The functions here recover the object from
how a value is formed: an axis of a program input is over the object its
annotation writes, an axis of a draw over the object its plate names, and an
axis a comprehension forms over the object of its binder. An elementwise
operation relates its operands axis by axis, so the operands' axes at one
position are over one object, and an operation joining two objects is an error
([`AxisObjectConflict`][quivers.dsl._axis_objects.AxisObjectConflict]).

An axis whose object no declaration states has the object ``None``.

A parameter of a draw is matched to the axes of the draw's site by object
([`match_axes`][quivers.dsl._axis_objects.match_axes]), and an argument
whose axes are not the last of the site's, in order, is written as an explicit
broadcast ([`lay_out`][quivers.qiec._axis_alignment.lay_out]).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from quivers.qiec.canonical import tensor_shape
from quivers.qiec.elimination import nodes
from quivers.qiec.kernels import TENSOR_KERNELS
from quivers.qiec.terms import (
    Comprehension,
    ConditionalValue,
    Gather,
    IndexFold,
    LetValue,
    PrimitiveApplication,
    Rowwise,
    TensorKernel,
    TensorValue,
    Value,
    Var,
)
from quivers.qiec.types import (
    AbstractAxisExtent,
    AxisExtent,
    IndexTerm,
    TypeExpr,
    axis_name,
)

type AxisObjects = tuple[str | None, ...]
"""The object of each axis of a value, outermost first."""

type WrittenObject = Callable[[Comprehension | TensorKernel], str | None]
"""The object a comprehension's binder, or a kernel's static axis, writes."""


class AxisObjectConflict(ValueError):
    """Two axes over different objects meet where one object is required.

    Parameters
    ----------
    first : str
        The object of the first axis.
    second : str
        The object of the second.
    """

    def __init__(self, first: str, second: str) -> None:
        super().__init__(f"axes over {first!r} and {second!r} are joined")
        self.first = first
        self.second = second


class AxisMatchError(ValueError):
    """An argument's axis has no place among the axes of a draw.

    Parameters
    ----------
    axis : int
        The position of the argument's axis.
    candidates : tuple[int, ...]
        The positions of the draw's axes it might be: none when its object, or
        its size, is that of no axis left, and two or more when its object is
        unknown and its size fits several.
    """

    def __init__(self, axis: int, candidates: tuple[int, ...]) -> None:
        super().__init__(f"axis {axis} fits {len(candidates)} of the draw's axes")
        self.axis = axis
        self.candidates = candidates


def join_objects(first: AxisObjects, second: AxisObjects) -> AxisObjects:
    """The objects of the axes of an elementwise result.

    Parameters
    ----------
    first : AxisObjects
        The axes of one operand.
    second : AxisObjects
        The axes of another, as many.

    Returns
    -------
    AxisObjects
        At each position, the object either operand states.

    Raises
    ------
    AxisObjectConflict
        If the operands state different objects at one position.
    """
    joined: list[str | None] = []
    for left, right in zip(first, second, strict=True):
        if left is not None and right is not None and left != right:
            raise AxisObjectConflict(left, right)
        joined.append(left if left is not None else right)
    return tuple(joined)


def joinable(first: AxisObjects, second: AxisObjects) -> bool:
    """Whether two values' axes are over one object at each position.

    Parameters
    ----------
    first : AxisObjects
        The axes of one value.
    second : AxisObjects
        The axes of the other.

    Returns
    -------
    bool
        ``False`` when they differ in number, or in the objects stated at one
        position.
    """
    return len(first) == len(second) and all(
        left is None or right is None or left == right
        for left, right in zip(first, second, strict=True)
    )


class AxisObjectReader:
    """Reads the object of each axis of a value off how the value is formed.

    Parameters
    ----------
    bound : Mapping[str, AxisObjects]
        The objects of the axes of each local in scope. A local it does not
        hold has the objects its type records.
    written : WrittenObject
        The object written for a comprehension's binder or a kernel's static
        axis, which the terms hold by size.
    canonical : Callable[[str], str]
        The declared object a name stands for, itself unless it is an alias.
    """

    def __init__(
        self,
        bound: Mapping[str, AxisObjects],
        written: WrittenObject,
        canonical: Callable[[str], str],
    ) -> None:
        self._bound = bound
        self._written = written
        self._canonical = canonical

    def dimension(self, dimension: IndexTerm) -> str | None:
        """The object a tensor type itself records for an axis.

        Parameters
        ----------
        dimension : IndexTerm
            The dimension.

        Returns
        -------
        str | None
            The name of the finite type the axis ranges over, or ``None`` for
            a positional axis, whose type is its size alone.
        """
        if isinstance(dimension, AxisExtent | AbstractAxisExtent):
            return self._canonical(axis_name(dimension))
        return None

    def of_type(self, type_: TypeExpr) -> AxisObjects:
        """The objects a value's type records for its axes.

        Parameters
        ----------
        type_ : TypeExpr
            The type.

        Returns
        -------
        AxisObjects
            One entry per axis, empty for a value that is no tensor.
        """
        shape = tensor_shape(type_)
        if shape is None:
            return ()
        return tuple(self.dimension(size) for size in shape[1])

    def read(self, value: Value) -> AxisObjects:
        """The object each axis of a value ranges over.

        Parameters
        ----------
        value : Value
            The value.

        Returns
        -------
        AxisObjects
            One entry per axis, ``None`` for an axis whose object nothing
            states.

        Raises
        ------
        AxisObjectConflict
            If an elementwise operation inside the value joins two objects.
        """
        if isinstance(value, Var):
            known = self.of_type(value.local.type)
            held = self._bound.get(value.local.name, ())
            return join_objects(known, held) if len(held) == len(known) else known
        if isinstance(value, LetValue):
            inner = dict(self._bound)
            reader = AxisObjectReader(inner, self._written, self._canonical)
            for binding in value.bindings:
                inner[binding.binder.name] = reader.read(binding.value)
            return reader.read(value.body)
        if isinstance(value, Comprehension):
            return (self._formed_axis(value), *self.read(value.body))
        if isinstance(value, Gather):
            return (*self.read(value.index), *self.read(value.value)[1:])
        if isinstance(value, Rowwise):
            return self.read(value.value)
        if isinstance(value, TensorKernel):
            return self._kernel(value)
        if isinstance(value, TensorValue):
            items: AxisObjects | None = None
            for item in value.items:
                read = self.read(item)
                items = read if items is None else join_objects(items, read)
            return (*self.of_type(value.result_type)[:1], *(items or ()))
        if isinstance(value, PrimitiveApplication):
            operands: tuple[Value, ...] = value.arguments
        elif isinstance(value, ConditionalValue):
            operands = (value.then, value.otherwise)
        elif isinstance(value, IndexFold):
            operands = (value.initial, value.body)
        else:
            # Every other term forms its axes itself, or forms none.
            type_ = getattr(value, "result_type", None)
            return () if type_ is None else self.of_type(type_)
        result = self.of_type(value.result_type)
        for operand in operands:
            read = self.read(operand)
            if len(read) == len(result):
                result = join_objects(result, read)
        return result

    def _formed_axis(self, value: Comprehension) -> str | None:
        """The object a comprehension's own axis ranges over.

        Parameters
        ----------
        value : Comprehension
            The comprehension.

        Returns
        -------
        str | None
            The binder's object, or, for a comprehension that writes an
            elementwise operation out, the object of the axes its body reads
            at the binder.

        Raises
        ------
        AxisObjectConflict
            If no object is written and the body reads axes over two objects.
        """
        stated = self.dimension(value.extent) or self._written(value)
        if stated is not None:
            return stated
        found: AxisObjects = (None,)
        for node in nodes(value.body):
            if (
                isinstance(node, Gather)
                and isinstance(node.index, Var)
                and node.index.local.name == value.binder.name
            ):
                found = join_objects(found, self.read(node.value)[:1])
        return found[0]

    def _kernel(self, value: TensorKernel) -> AxisObjects:
        """The objects of a tensor kernel's result axes.

        Parameters
        ----------
        value : TensorKernel
            The kernel's application.

        Returns
        -------
        AxisObjects
            For a kernel that leaves every entry where it is, the operand's
            objects with the written one at the axis the call renames; the
            objects of the result's type for every other kernel.
        """
        operands = tuple(self.read(argument) for argument in value.arguments)
        known = self.of_type(value.result_type)
        axis = next(
            (option.value for option in value.options if option.name == "axis"), None
        )
        if (
            not TENSOR_KERNELS[value.kernel].identity
            or not isinstance(axis, int)
            or len(operands[0]) != len(known)
        ):
            return known
        held = list(operands[0])
        held[axis] = self._written(value)
        return tuple(
            stated if stated is not None else kept
            for stated, kept in zip(known, held, strict=True)
        )


def match_axes(
    held: AxisObjects,
    sizes: Sequence[IndexTerm],
    site: AxisObjects,
    site_sizes: Sequence[IndexTerm],
) -> tuple[int, ...]:
    """The axis of a draw each axis of an argument is.

    An axis over a known object is the draw's axis over that object. One
    whose object nothing states is the only axis left of its size.

    Parameters
    ----------
    held : AxisObjects
        The objects of the argument's axes.
    sizes : Sequence[IndexTerm]
        Their extents.
    site : AxisObjects
        The objects of the draw's axes.
    site_sizes : Sequence[IndexTerm]
        Their extents.

    Returns
    -------
    tuple[int, ...]
        For each axis of the argument, a position among the draw's, no two
        the same.

    Raises
    ------
    AxisMatchError
        If an axis is none of the draw's, or its object is unknown and its
        size fits several.
    """
    places: dict[int, int] = {}
    left = list(range(len(site)))
    for name in dict.fromkeys(item for item in held if item is not None):
        axes = tuple(position for position, item in enumerate(held) if item == name)
        fitting = tuple(axis for axis in left if site[axis] == name)
        if not fitting:
            continue
        # Several axes over one object are the draw's in the order both hold
        # them; fewer of them than the draw has could be any.
        if len(axes) != len(fitting):
            raise AxisMatchError(axes[0], fitting)
        places.update(zip(axes, fitting, strict=True))
        left = [axis for axis in left if axis not in fitting]
    for position, size in enumerate(sizes):
        if position in places:
            continue
        # A stated object the draw does not name can be only an axis of the
        # draw whose own object nothing states.
        candidates = tuple(
            axis
            for axis in left
            if size == site_sizes[axis]
            and (held[position] is None or site[axis] is None)
        )
        if len(candidates) != 1:
            raise AxisMatchError(position, candidates)
        places[position] = candidates[0]
        left.remove(candidates[0])
    return tuple(places[position] for position in range(len(held)))
