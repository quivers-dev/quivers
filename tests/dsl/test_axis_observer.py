"""The axis observer: every reshaping call and selection, as elaborated.

A tool that verifies how a program's axes are laid out and read sets
`AXIS_OBSERVER` around a check. It is told about each ``flatten``,
``unflatten``, ``concat`` and ``kron`` call, with its operands' dimensions in layout
order and the static options the call writes, and about each selection,
with the selected value's dimensions and, per index, the axis the
selection rule chose and the declared ``Fin`` axis of a positional binder.
The elaboration does not depend on it.
"""

from __future__ import annotations

import pytest

from quivers.dsl import Compiler, loads, parse
from quivers.dsl._axis_elaboration import (
    AXIS_OBSERVER,
    AxisObservation,
    KernelCallObservation,
    SelectionObservation,
)
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.serialization import dumps
from quivers.qiec.terms import KernelOptionValue
from quivers.qiec.types import IndexTerm, TypeExpr, render_static

SOURCE = """\
object World : {here, there}

define round[n : Nat, m : Nat](x : Real[Fin n, Fin m]) : Real[Fin n, Fin m] !{} =
    return unflatten(flatten(x), inner=m)

define middle(x : Real[Fin 2, Fin 3, Fin 4]) : Real[Fin 6, Fin 4] !{} =
    return flatten(x, axis=0)

define joined(a : Real[Fin 2], b : Real[Fin 3]) : Real[Fin 5] !{} =
    return concat(a, b)

define grown[n : Nat](a : Real[Fin n], b : Real[Fin 2]) : Real[Fin nat_add(n, 2)] !{} =
    return concat(a, b)

define stacked(a : Real[Fin 2, Fin 3], b : Real[Fin 1, Fin 3]) : Real[Fin 3, Fin 3] !{} =
    return concat(a, b, axis=0)

define transposed(t : Real[Fin 2, Fin 3]) : Real[Fin 3, Fin 2] !{} =
    return for j : Fin 3, i : Fin 2. t[i, j]

define picked(t : Real[World, Fin 3]) : Real[Fin 3] !{} =
    return for j : Fin 3. sum over w : World. t[w, j]

define fixed(t : Real[Fin 2, Fin 3]) : Real !{} =
    return t[1, 2]
"""


def _observed(source: str) -> tuple[str, list[AxisObservation]]:
    seen: list[AxisObservation] = []
    token = AXIS_OBSERVER.set(seen.append)
    try:
        serialized = dumps(Compiler(parse(source)).qiec_module)
    finally:
        AXIS_OBSERVER.reset(token)
    return serialized, seen


def _dims(dimensions: tuple[IndexTerm, ...]) -> list[str]:
    return [render_static(item) for item in dimensions]


def _option(value: KernelOptionValue) -> bool | int | float | str:
    if isinstance(value, bool | int | float | str):
        return value
    return render_static(value)


def _axis(axis: TypeExpr | None) -> str | None:
    return None if axis is None else render_static(axis)


def test_elaboration_is_byte_identical_with_and_without_the_observer() -> None:
    assert AXIS_OBSERVER.get() is None
    observed, seen = _observed(SOURCE)
    assert seen
    assert observed == dumps(Compiler(parse(SOURCE)).qiec_module)


def test_each_reshaping_call_is_observed_with_its_layout_and_written_options() -> None:
    _, seen = _observed(SOURCE)
    calls = [
        (
            item.line,
            item.col,
            item.written,
            item.kernel,
            [_dims(argument) for argument in item.arguments],
            [(option.name, _option(option.value)) for option in item.options],
        )
        for item in seen
        if isinstance(item, KernelCallObservation)
    ]
    assert calls == [
        (4, 21, "flatten", "flatten", [["n", "m"]], []),
        (4, 11, "unflatten", "unflatten", [["nat_mul(m, n)"]], [("inner", "m")]),
        (7, 11, "flatten", "flatten", [["2", "3", "4"]], [("axis", 0)]),
        (10, 11, "concat", None, [["2"], ["3"]], []),
        (13, 11, "concat", "concat_axis", [["n"], ["2"]], []),
        (16, 11, "concat", "concat_axis", [["2", "3"], ["1", "3"]], [("axis", 0)]),
    ]


def test_each_selection_is_observed_with_the_axis_each_index_selects() -> None:
    _, seen = _observed(SOURCE)
    selections = [
        (
            item.line,
            item.col,
            _dims(item.dimensions),
            [(index.position, _axis(index.binder_axis)) for index in item.indices],
        )
        for item in seen
        if isinstance(item, SelectionObservation)
    ]
    assert selections == [
        (19, 37, ["2", "3"], [(0, "Fin 2"), (1, "Fin 3")]),
        (22, 46, ["World", "3"], [(0, None), (1, "Fin 3")]),
        (25, 11, ["2", "3"], [(0, None), (1, None)]),
    ]


REFUSED = """\
signature Shape
    family Rows : Type
    family Cols : Type
    family Depth : Type

module Sums(S : Shape)
    export define col_sums(m : Real[S.Rows, S.Cols]) : Real[S.Cols] !{} =
        return for c : S.Cols. sum over r : S.Rows. m[c, r]

module Square : Shape
    export family Rows : Type = Fin 2
    export family Cols : Type = Fin 2
    export family Depth : Type = Fin 2

module F = Sums(Square)
"""


def _refused_selections(
    source: str,
) -> list[tuple[int, int, list[str], list[int | None]]]:
    seen: list[AxisObservation] = []
    token = AXIS_OBSERVER.set(seen.append)
    try:
        with pytest.raises(QiecDiagnosticError, match="after passing"):
            loads(source)
    finally:
        AXIS_OBSERVER.reset(token)
    return [
        (
            item.line,
            item.col,
            _dims(item.dimensions),
            [index.position for index in item.indices],
        )
        for item in seen
        if isinstance(item, SelectionObservation)
    ]


def test_a_selection_refused_for_its_order_is_observed_with_the_axes_its_indices_match() -> (
    None
):
    assert _refused_selections(REFUSED) == [
        (8, 52, ["main.Sums#S:Rows", "main.Sums#S:Cols"], [1, 0]),
    ]


def test_a_refused_selection_gives_no_axis_from_its_first_index_that_matches_none() -> (
    None
):
    source = REFUSED.replace(
        "(m : Real[S.Rows, S.Cols]) : Real[S.Cols]",
        "(m : Real[S.Rows, S.Cols, S.Depth]) : Real[S.Cols]",
    ).replace(
        "sum over r : S.Rows. m[c, r]",
        "sum over r : S.Rows. sum over d : S.Depth. m[c, true, d]",
    )
    assert _refused_selections(source) == [
        (
            8,
            74,
            ["main.Sums#S:Rows", "main.Sums#S:Cols", "main.Sums#S:Depth"],
            [1, None, None],
        ),
    ]


def test_without_an_observer_the_refused_selection_is_refused_alike() -> None:
    with pytest.raises(QiecDiagnosticError) as caught:
        loads(REFUSED)
    assert caught.value.code == "qiec-axis"
    assert "the index selects the axis S.Cols" in str(caught.value)


def test_a_refused_selection_keeps_the_axes_its_earlier_indices_selected() -> None:
    source = REFUSED.replace(
        "(m : Real[S.Rows, S.Cols]) : Real[S.Cols]",
        "(m : Real[S.Rows, S.Cols, S.Depth]) : Real[S.Cols]",
    ).replace(
        "sum over r : S.Rows. m[c, r]",
        "sum over r : S.Rows. sum over d : S.Depth. m[r, d, c]",
    )
    assert _refused_selections(source) == [
        (
            8,
            74,
            ["main.Sums#S:Rows", "main.Sums#S:Cols", "main.Sums#S:Depth"],
            [0, 2, 1],
        ),
    ]


def test_a_kron_call_is_observed_with_its_operands_layouts() -> None:
    source = (
        "define k[n : Nat](x : Real[Fin 2, Fin n], y : Real[Fin 4, Fin 5]) "
        ": Real[Fin 8, Fin nat_mul(n, 5)] !{} =\n"
        "    return kron(x, y)\n"
    )
    _, seen = _observed(source)
    calls = [
        (
            item.line,
            item.col,
            item.kernel,
            [_dims(argument) for argument in item.arguments],
        )
        for item in seen
        if isinstance(item, KernelCallObservation)
    ]
    assert calls == [(2, 11, "kron", [["2", "n"], ["4", "5"]])]
