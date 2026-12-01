"""Finite types as tensor index sets in the kernel: enumeration, extents, erasure."""

from __future__ import annotations

import gc

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    BOOL,
    REAL,
    UNIT,
    AxisExtent,
    FiniteAxisError,
    IndexLiteral,
    RecordType,
    RowField,
    TypeRow,
    axis_cardinality,
    axis_elements,
    axis_extent,
    canonical_axis_order,
    canonical_dimensions,
    check_axis_extent,
    element_ordinal,
    erase_axes,
    first_order_module,
    nodes,
    product_type,
    render_static,
    tensor_axes,
)
from quivers.qiec import axes as axes_module
from quivers.qiec.canonical import tensor_type
from quivers.qiec.kinds import NAT, UserIndexSort


class _NoDeclarations:
    """Declarations with no families: enough for builtin and structural types."""

    families: dict = {}
    constructors: dict = {}


WORLD = RecordType(
    row=TypeRow(
        fields=(
            RowField(label="linguist", type=BOOL),
            RowField(label="knows", type=BOOL),
        )
    )
)
EVIDENCE = UserIndexSort(name="Evidence", constructors=("Answered", "Predict"))
SOURCE = """record World {linguist : Bool, knows : Bool}

define normalize(t : Real[World]) : Real[World] !{} =
    let z = logsumexp over w : World. t[w]
    return for w : World. t[w] - z
"""


def test_elements_follow_the_canonical_order_of_their_type() -> None:
    labels = [element.label for element in axis_elements(WORLD, _NoDeclarations())]
    assert labels == [
        "{knows = false, linguist = false}",
        "{knows = false, linguist = true}",
        "{knows = true, linguist = false}",
        "{knows = true, linguist = true}",
    ]
    pair = product_type(BOOL, UNIT)
    assert [e.label for e in axis_elements(pair, _NoDeclarations())] == [
        "(false, unit)",
        "(true, unit)",
    ]
    assert [e.label for e in axis_elements(EVIDENCE, _NoDeclarations())] == [
        "Answered",
        "Predict",
    ]


@pytest.mark.parametrize(
    "axis",
    [WORLD, product_type(BOOL, product_type(BOOL, BOOL)), EVIDENCE, BOOL, UNIT],
)
def test_ordinals_invert_the_enumeration(axis: object) -> None:
    registry = _NoDeclarations()
    elements = axis_elements(axis, registry)  # type: ignore[arg-type]
    assert len(elements) == axis_cardinality(axis, registry)  # type: ignore[arg-type]
    assert [
        element_ordinal(axis, element.tree, registry)  # type: ignore[arg-type]
        for element in elements
    ] == list(range(len(elements)))


def test_an_infinite_or_recursive_axis_is_refused_with_its_reason() -> None:
    with pytest.raises(FiniteAxisError, match="Real cannot index a tensor axis"):
        axis_cardinality(REAL, _NoDeclarations())
    recursive = UserIndexSort(name="Nat", constructors=("Z", "S"), arities=(0, 1))
    with pytest.raises(FiniteAxisError, match="recursive"):
        axis_cardinality(recursive, _NoDeclarations())


def test_an_extent_other_than_the_cardinality_is_refused() -> None:
    check_axis_extent(axis_extent(WORLD, _NoDeclarations()), _NoDeclarations())
    wrong = AxisExtent(value=3, sort=NAT, axis=WORLD)
    with pytest.raises(FiniteAxisError, match="has 4 elements, not the claimed"):
        check_axis_extent(wrong, _NoDeclarations())


def test_named_axes_differ_from_positional_axes_of_one_extent() -> None:
    named = tensor_type(REAL, (axis_extent(WORLD, _NoDeclarations()),))
    positional = tensor_type(REAL, (IndexLiteral(value=4, sort=NAT),))
    assert named != positional
    assert render_static(named) == "Real[{knows : Bool, linguist : Bool}]"


def test_canonical_order_puts_named_axes_first_and_keeps_positional_order() -> None:
    three = IndexLiteral(value=3, sort=NAT)
    two = IndexLiteral(value=2, sort=NAT)
    world = axis_extent(WORLD, _NoDeclarations())
    evidence = axis_extent(EVIDENCE, _NoDeclarations())
    written = (three, world, two, evidence)
    assert canonical_dimensions(written) == (evidence, world, three, two)
    assert canonical_axis_order(written) == (3, 1, 0, 2)
    axes = tensor_axes(canonical_dimensions(written), _NoDeclarations())
    assert [axis.name for axis in axes] == [
        "Evidence",
        "{knows : Bool, linguist : Bool}",
        "Fin 3",
        "Fin 2",
    ]
    assert axes[0].coordinates == ("Answered", "Predict")
    assert axes[2].coordinates == ("0", "1", "2")


def test_first_order_readers_see_positional_extents() -> None:
    module = Compiler(parse(SOURCE)).qiec_module
    assert any(isinstance(node, AxisExtent) for node in nodes(module))
    erased = first_order_module(module)
    assert not any(isinstance(node, AxisExtent) for node in nodes(erased))


def test_erasure_is_cached_by_identity_never_shared_between_equal_modules() -> None:
    first = Compiler(parse(SOURCE)).qiec_module
    second = Compiler(parse(SOURCE)).qiec_module
    assert first == second and first is not second
    erased_first = erase_axes(first)
    assert erase_axes(first) is erased_first
    erased_second = erase_axes(second)
    assert erased_second == erased_first
    assert erased_second is not erased_first


def test_a_module_without_named_axes_is_its_own_erasure() -> None:
    module = Compiler(
        parse(
            "define f(x : Real[Fin 3]) : Real !{} =\n    return x[0]\n",
        )
    ).qiec_module
    assert erase_axes(module) is module


def test_the_cache_forgets_collected_modules() -> None:
    module = Compiler(parse(SOURCE)).qiec_module
    key = id(module)
    erase_axes(module)
    assert key in axes_module._ERASED
    del module
    gc.collect()
    assert key not in axes_module._ERASED
