"""The extent of an axis over a variant or a family, from its parts' sizes.

A variant's axis has one entry per payload element of each alternative,
the alternatives' sizes added; a family's has, for each constructor, the
product of its fields' sizes, a constructor without fields counting one.
The compiled parameter's axis carries that extent.
"""

from __future__ import annotations

from quivers.dsl import Compiler, parse
from quivers.qiec import AxisExtent
from quivers.qiec.canonical import tensor_shape

OBJECT = "object A : {a1, a2, a3}\n\n"


def _parameter_extent(source: str) -> int:
    """The extent of the one axis of the first parameter of ``f``.

    Parameters
    ----------
    source : str
        A QVR source defining ``f`` with one tensor parameter.

    Returns
    -------
    int
        The extent of its named axis.
    """
    module = Compiler(parse(source)).qiec_module
    assert module is not None
    (computation,) = [item for item in module.computations if item.name == "f"]
    shape = tensor_shape(computation.parameters[0].type)
    assert shape is not None
    (dimension,) = shape[1]
    assert isinstance(dimension, AxisExtent) and isinstance(dimension.value, int)
    return dimension.value


def test_a_variant_axis_adds_its_alternatives_sizes() -> None:
    source = (
        OBJECT
        + "define f(t : Real[<x : Bool, y : A>]) : Real !{} =\n"
        + "    return sum over c : <x : Bool, y : A>. t[c]\n"
    )
    assert _parameter_extent(source) == 5


def test_a_family_axis_multiplies_fields_and_adds_constructors() -> None:
    source = (
        OBJECT
        + "family Cell : Type\n"
        + "    constructor Pair : {left : A, right : Bool} -> Cell\n"
        + "    constructor Lone : Cell\n\n"
        + "define f(t : Real[Cell]) : Real !{} =\n"
        + "    return sum over c : Cell. t[c]\n"
    )
    assert _parameter_extent(source) == 7


def test_an_enumerated_object_axis_counts_its_symbols() -> None:
    source = (
        OBJECT + "define f(t : Real[A]) : Real !{} =\n    return sum over c : A. t[c]\n"
    )
    assert _parameter_extent(source) == 3


def test_flattening_two_named_axes_multiplies_their_sizes() -> None:
    """``flatten`` of ``Real[A, B]`` is over ``A * B``, of ``3 * 2`` elements."""
    source = (
        OBJECT
        + "object B : {b1, b2}\n\n"
        + "define f(x : Real[A, B]) : Real[A * B] !{} =\n"
        + "    return flatten(x)\n"
    )
    module = Compiler(parse(source)).qiec_module
    assert module is not None
    (computation,) = [item for item in module.computations if item.name == "f"]
    shape = tensor_shape(computation.type.result)
    assert shape is not None
    (dimension,) = shape[1]
    assert isinstance(dimension, AxisExtent)
    assert dimension.value == 6
