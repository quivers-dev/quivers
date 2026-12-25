"""Finite types as tensor index sets in the kernel: enumeration, extents, erasure."""

from __future__ import annotations

import gc

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    BOOL,
    REAL,
    UNIT,
    AbstractAxisExtent,
    AxisExtent,
    FiniteAxisError,
    IndexLiteral,
    IndexVariable,
    RecordType,
    RowField,
    TypeApplication,
    TypeConstructorRef,
    TypeId,
    TypeRow,
    apart,
    axis_cardinality,
    axis_elements,
    axis_extent,
    check_axis_extent,
    int_apart,
    permuted_axes_note,
    element_ordinal,
    erase_axes,
    first_order_module,
    nodes,
    product_type,
    render_static,
    tensor_axes,
)
from quivers.qiec import erasure as erasure_module
from quivers.qiec.canonical import tensor_type
from quivers.qiec.index_sort_types import index_sort_family, index_sort_type
from quivers.qiec.kinds import NAT, UserIndexSort
from quivers.qiec.phrases import phrase
from quivers.qiec.types import size_atom


EVIDENCE_SORT = UserIndexSort(name="Evidence", constructors=("Answered", "Predict"))
EVIDENCE_FAMILY = index_sort_family(EVIDENCE_SORT)
EVIDENCE = index_sort_type(EVIDENCE_SORT)


class _Declarations:
    """Declarations of one index sort's elements, beside the builtin types."""

    families: dict = {EVIDENCE_FAMILY.family.id: EVIDENCE_FAMILY.family}
    constructors: dict = {item.id: item for item in EVIDENCE_FAMILY.constructors}


WORLD = RecordType(
    row=TypeRow(
        fields=(
            RowField(label="linguist", type=BOOL),
            RowField(label="knows", type=BOOL),
        )
    )
)
SOURCE = """record World {linguist : Bool, knows : Bool}

define normalize(t : Real[World]) : Real[World] !{} =
    let z = logsumexp over w : World. t[w]
    return for w : World. t[w] - z
"""


def test_elements_follow_the_canonical_order_of_their_type() -> None:
    labels = [element.label for element in axis_elements(WORLD, _Declarations())]
    assert labels == [
        "{knows = false, linguist = false}",
        "{knows = false, linguist = true}",
        "{knows = true, linguist = false}",
        "{knows = true, linguist = true}",
    ]
    pair = product_type(BOOL, UNIT)
    assert [e.label for e in axis_elements(pair, _Declarations())] == [
        "(false, unit)",
        "(true, unit)",
    ]
    assert [e.label for e in axis_elements(EVIDENCE, _Declarations())] == [
        "Answered",
        "Predict",
    ]


@pytest.mark.parametrize(
    "axis",
    [WORLD, product_type(BOOL, product_type(BOOL, BOOL)), EVIDENCE, BOOL, UNIT],
)
def test_ordinals_invert_the_enumeration(axis: object) -> None:
    registry = _Declarations()
    elements = axis_elements(axis, registry)  # type: ignore[arg-type]
    assert len(elements) == axis_cardinality(axis, registry)  # type: ignore[arg-type]
    assert [
        element_ordinal(axis, element.tree, registry)  # type: ignore[arg-type]
        for element in elements
    ] == list(range(len(elements)))


def test_an_infinite_axis_is_refused_with_its_reason() -> None:
    with pytest.raises(FiniteAxisError, match="Real cannot index a tensor axis"):
        axis_cardinality(REAL, _Declarations())
    recursive = UserIndexSort(name="Nat", constructors=("Z", "S"), arities=(0, 1))
    with pytest.raises(ValueError, match="the index sort 'Nat' is not finite"):
        index_sort_type(recursive)


def test_an_extent_other_than_the_cardinality_is_refused() -> None:
    check_axis_extent(axis_extent(WORLD, _Declarations()), _Declarations())
    wrong = AxisExtent(value=3, sort=NAT, axis=WORLD)
    with pytest.raises(FiniteAxisError, match="has 4 elements, not the claimed"):
        check_axis_extent(wrong, _Declarations())


def test_named_axes_differ_from_positional_axes_of_one_extent() -> None:
    named = tensor_type(REAL, (axis_extent(WORLD, _Declarations()),))
    positional = tensor_type(REAL, (IndexLiteral(value=4, sort=NAT),))
    assert named != positional
    assert render_static(named) == "Real[{knows : Bool, linguist : Bool}]"


def _abstract(name: str) -> AbstractAxisExtent:
    """The extent of an abstract family of a functor parameter."""
    family = TypeApplication(
        constructor=TypeConstructorRef(id=TypeId.derive("tests", name), name=name),
        arguments=(),
    )
    return AbstractAxisExtent(axis=family, size=size_atom(family))


def test_tensor_axes_follow_the_written_order() -> None:
    three = IndexLiteral(value=3, sort=NAT)
    two = IndexLiteral(value=2, sort=NAT)
    world = axis_extent(WORLD, _Declarations())
    evidence = axis_extent(EVIDENCE, _Declarations())
    axes = tensor_axes((three, world, two, evidence), _Declarations())
    assert [axis.name for axis in axes] == [
        "Fin 3",
        "{knows : Bool, linguist : Bool}",
        "Fin 2",
        "Evidence",
    ]
    assert axes[0].coordinates == ("0", "1", "2")
    assert axes[3].coordinates == ("Answered", "Predict")


def test_apartness_holds_only_where_no_realization_equates_two_axes() -> None:
    world = axis_extent(WORLD, _Declarations())
    evidence = axis_extent(EVIDENCE, _Declarations())
    three = IndexLiteral(value=3, sort=NAT)
    two = IndexLiteral(value=2, sort=NAT)
    n = IndexVariable(name="n", sort=NAT)
    rows, cols = _abstract("Rows"), _abstract("Cols")
    # closed types are apart from one another and from positional literals
    assert apart(world, evidence) and apart(evidence, world)
    assert apart(world, three) and apart(three, world)
    assert not apart(world, world)
    assert apart(three, two) and not apart(three, three)
    # an abstract family may be realized by any finite type or by Fin n
    for other in (cols, world, three, rows):
        assert not apart(rows, other) and not apart(other, rows)
    # an extent variable may be solved to a named extent
    for other in (world, three, n):
        assert not apart(n, other) and not apart(other, n)
    # an Int index can never select a closed named axis, and nothing else
    assert int_apart(world) and int_apart(evidence)
    assert not int_apart(rows) and not int_apart(three) and not int_apart(n)


def test_the_transpose_note_names_the_permutation() -> None:
    world = axis_extent(WORLD, _Declarations()).with_(label="World")
    evidence = axis_extent(EVIDENCE, _Declarations())
    three = IndexLiteral(value=3, sort=NAT)
    have = tensor_type(REAL, (evidence, world, three))
    want = tensor_type(REAL, (three, evidence, world))
    note = phrase(*permuted_axes_note(have, want)).render()
    assert note.endswith(
        "write the transpose, as `for x0 : Fin 3, x1 : Evidence, x2 : World. "
        "t[x1, x2, x0]` for the tensor `t`"
    )
    assert permuted_axes_note(have, have) == ()
    assert permuted_axes_note(have, tensor_type(REAL, (evidence, world))) == ()
    assert permuted_axes_note(have, tensor_type(BOOL, (three, evidence, world))) == ()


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
    key = (id(module), True)
    erase_axes(module)
    assert key in erasure_module._ERASED
    del module
    gc.collect()
    assert key not in erasure_module._ERASED
