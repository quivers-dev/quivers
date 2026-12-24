"""``concat`` joins axes into the axis over the sum of their types.

The join of parts over ``A`` and ``B`` is a tensor over ``A + B``, the
positional sum laid out part after part, and that is the type an author
writes for it: the checked result of the join and the authored
``Real[A + B]`` have one content hash, for enumerated objects, for ``Fin``
summands at literal and at static extents, and for abstract alphabets,
whose sizes are atoms. An unparenthesized chain is one sum, so the join of
three parts is ``A + B + C``; a join of a join is ``(A + B) + C``, an
isomorphic and different type. An index sort is no summand, since no type
has its terms as elements, and the refusal says so.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.check import check_file
from quivers.dsl import Compiler, load, loads, parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.canonical import tensor_shape, tensor_type
from quivers.qiec.content_hash import alpha_hash
from quivers.qiec.kernels.axis import joined_dimension
from quivers.qiec.module import QiecModule
from quivers.qiec.types import (
    REAL,
    AbstractAxisExtent,
    AxisExtent,
    TypeApplication,
    sum_summands,
)
from quivers.testing import run_module

_JOINS = """\
object Sigma : {a, b}
object Tau : {c}

define named(x : Real[Sigma], y : Real[Tau]) : Real[Sigma + Tau] !{} =
    return concat(x, y)

define positional(x : Real[Fin 2], y : Real[Fin 1]) : Real[Fin 2 + Fin 1] !{} =
    return concat(x, y)

define generic[A : Nat, B : Nat](x : Real[Fin A], y : Real[Fin B]) : Real[Fin A + Fin B] !{} =
    return concat(x, y)

define three(x : Real[Sigma], y : Real[Tau], z : Real[Bool]) : Real[Sigma + Tau + Bool] !{} =
    return concat(x, y, z)

define nested(x : Real[Sigma], y : Real[Tau], z : Real[Bool]) : Real[(Sigma + Tau) + Bool] !{} =
    let xy <- named(x, y)
    return concat(xy, z)

define total() : Real !{} =
    let v <- three([1.0, 2.0], [3.0], [4.0, 5.0])
    return sum(v)

test "a join over enumerated objects lays the parts end to end" =
    expect named([1.0, 2.0], [3.0]) == [1.0, 2.0, 3.0] exactly

test "a join of three parts" =
    expect total() == 15.0 exactly

test "a join at static extents" =
    expect generic[2, 1]([1.0, 2.0], [3.0]) == [1.0, 2.0, 3.0] exactly
"""


def _module(source: str) -> QiecModule:
    """The checked core of a module.

    Parameters
    ----------
    source : str
        The module.

    Returns
    -------
    QiecModule
        Its checked QIEC module.
    """
    compiler = Compiler(parse(source), module_name="joins")
    compiler.compile()
    module = compiler.qiec_module
    assert isinstance(module, QiecModule)
    return module


def test_every_entry_point_runs_the_joins(tmp_path: Path) -> None:
    path = tmp_path / "joins.qvr"
    path.write_text(_JOINS, encoding="utf-8")
    report = run_module(path)
    assert not report.error, report.error
    assert [result.status for result in report.results] == ["passed"] * 3, [
        result.message for result in report.results
    ]
    assert check_file(path) == []
    load(path)
    loads(_JOINS)


@pytest.mark.parametrize("name", ["named", "positional", "generic", "three"])
def test_the_join_has_the_authored_sum_type_by_content_hash(name: str) -> None:
    computation = next(
        item for item in _module(_JOINS).computations if item.name == name
    )
    dimensions = []
    for parameter in computation.parameters:
        split = tensor_shape(parameter.type)
        assert split is not None
        dimensions.append(split[1][-1])
    joined = tensor_type(REAL, (joined_dimension("concat", tuple(dimensions)),))
    assert alpha_hash(joined) == alpha_hash(computation.type.result)


def test_a_chain_is_one_sum_and_a_join_of_a_join_is_nested() -> None:
    computations = {item.name: item for item in _module(_JOINS).computations}
    flat = tensor_shape(computations["three"].type.result)
    nested = tensor_shape(computations["nested"].type.result)
    assert flat is not None and nested is not None
    (flat_axis,) = flat[1]
    (nested_axis,) = nested[1]
    assert isinstance(flat_axis, AxisExtent) and isinstance(nested_axis, AxisExtent)
    assert flat_axis.value == nested_axis.value == 5
    assert isinstance(flat_axis.axis, TypeApplication)
    assert isinstance(nested_axis.axis, TypeApplication)
    flat_summands = sum_summands(flat_axis.axis)
    nested_summands = sum_summands(nested_axis.axis)
    assert flat_summands is not None and len(flat_summands) == 3
    assert nested_summands is not None and len(nested_summands) == 2
    assert alpha_hash(flat_axis) != alpha_hash(nested_axis)


def test_a_join_at_static_extents_names_its_axis_by_the_size_sum() -> None:
    generic = next(
        item for item in _module(_JOINS).computations if item.name == "generic"
    )
    split = tensor_shape(generic.type.result)
    assert split is not None
    (axis,) = split[1]
    assert isinstance(axis, AbstractAxisExtent)
    assert isinstance(axis.axis, TypeApplication)
    assert sum_summands(axis.axis) is not None


@pytest.mark.parametrize(
    ("declared", "joined"),
    [
        ("Real[Sigma + Tau + Bool]", "concat(concat(x, y), z)"),
        ("Real[(Sigma + Tau) + Bool]", "concat(x, y, z)"),
        ("Real[Tau + Sigma + Bool]", "concat(x, y, z)"),
        ("Real[Fin 4]", "concat(x, y, z)"),
    ],
)
def test_a_declared_type_other_than_the_sum_is_refused(
    declared: str, joined: str
) -> None:
    with pytest.raises(QiecDiagnosticError) as refused:
        loads(
            "object Sigma : {a, b}\nobject Tau : {c}\n"
            f"define j(x : Real[Sigma], y : Real[Tau], z : Real[Bool]) : {declared} !{{}} =\n"
            f"    return {joined}\n"
        )
    assert str(refused.value).startswith(
        "<source>:3:0: [qiec-kind] computation body returns"
    ), str(refused.value)


_SIZES = """\
signature Sizes
    family Words : Type
    family Slots : Type

module Two : Sizes
    export family Words : Type = Fin 2
    export family Slots : Type = Fin 1
"""


def test_a_join_over_abstract_alphabets_keeps_their_order() -> None:
    with pytest.raises(QiecDiagnosticError) as refused:
        loads(
            _SIZES
            + """
module Join(S : Sizes)
    export define join(a : Real[S.Words], b : Real[S.Slots]) : Real[S.Slots + S.Words] !{} =
        return concat(a, b)
"""
        )
    message = str(refused.value)
    assert message.startswith("<source>:10:11: [qiec-kind]"), message
    assert "Real[(S.Words + S.Slots)], expected Real[(S.Slots + S.Words)]" in message


def test_an_index_sort_is_no_summand_of_an_authored_sum() -> None:
    with pytest.raises(
        QiecDiagnosticError,
        match=(
            r"^<source>:2:25: \[qiec-axis\] the index sort 'Item' cannot be a part "
            r"of a sum or product: a sum or product is formed from types, and no "
            r"type has the terms of an index sort as its elements"
        ),
    ):
        loads(
            "index Item = Easy | Hard\n"
            "define f(x : Real[Bool + Item]) : Real !{} =\n"
            "    return sum(x)\n"
        )


def test_an_index_sort_axis_is_no_part_of_a_join() -> None:
    with pytest.raises(
        QiecDiagnosticError,
        match=(
            r"\[kernel:concat:extent\] concat joins axes into the axis over the sum "
            r"of their types, and .* ranges over the index sort Item: no type has "
            r"the terms of an index sort as its elements, so an index sort is no "
            r"summand"
        ),
    ):
        loads(
            "index Item = Easy | Hard\n"
            "define f(x : Real[Item], y : Real[Bool]) : Real !{} =\n"
            "    let v = concat(x, y)\n"
            "    return sum(v)\n"
        )


def test_a_family_declared_after_a_sum_over_it_is_enumerated(tmp_path: Path) -> None:
    source = """\
define tally(v : Real[Color + Bool], w : Real[Color + Bool]) : Real !{} =
    return sum(v * w)

family Color : Type
    constructor Red : Color
    constructor Green : Color

test "a sum over a later family has its constructors' positions" =
    expect tally([1.0, 2.0, 3.0, 4.0], [1.0, 10.0, 100.0, 1000.0]) == 4321.0 exactly
"""
    path = tmp_path / "later.qvr"
    path.write_text(source, encoding="utf-8")
    report = run_module(path)
    assert not report.error, report.error
    assert [result.status for result in report.results] == ["passed"], [
        result.message for result in report.results
    ]
    assert check_file(path) == []
    loads(source)
