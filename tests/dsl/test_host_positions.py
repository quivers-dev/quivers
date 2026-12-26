"""A host gives an element of a finite type as its position in the type's order.

The position is the one ``from_int`` reads, so a host position, a decoded
position and ``int`` agree for every finite type: enumerated objects,
families, products, sums and ``Bool``. The form is told by the type alone:
a finite type whose JSON form writes no integer is read by position, and an
option whose payload is a number keeps its payload reading. ``Fin n`` reads
its elements as numbers, held to its extent.
"""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import loads
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.execution import ExecutionFailure

SOURCE = """\
object Flow : {s, f}
family Color : Type
    constructor Red : Color
    constructor Green : Color
    constructor Blue : Color
family Slot : Type
    constructor Empty : Slot
    constructor Held : Fin 3 -> Slot
define flow(k : Flow) : Int !{} =
    return int(k)
define color(c : Color) : Int !{} =
    return int(c)
define pair(x : Color * Bool) : Int !{} =
    return int(x)
define either(x : Color + Bool) : Int !{} =
    return int(x)
define truth(x : Bool) : Int !{} =
    return int(x)
define second(xs : Color[Fin 2]) : Int !{} =
    return int(xs[1])
define position(i : Fin 3) : Int !{} =
    return int(i)
define slot(x : Slot) : Int !{} =
    return int(x)
define same(c : Color) : Color !{} =
    return c
define decoded(k : Int) : Color !{} =
    return from_int[Color](k)
"""
"""Entries taking elements of finite types from the host."""


def _int(entry: str, value: object) -> int:
    """The ``Int`` an entry returns for a host value.

    Parameters
    ----------
    entry : str
        The computation.
    value : object
        Its argument.

    Returns
    -------
    int
        The result.
    """
    return int(loads(SOURCE).run(entry, value).value)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("entry", "value", "expected"),
    [
        ("flow", 1, 1),
        ("flow", {"f": []}, 1),
        ("color", 2, 2),
        ("color", torch.tensor(2), 2),
        ("pair", 5, 5),
        ("pair", [{"Blue": []}, True], 5),
        ("either", 3, 3),
        ("either", 4, 4),
        ("truth", 1, 1),
        ("truth", True, 1),
        ("truth", 0, 0),
        ("second", [0, 2], 2),
        ("second", torch.tensor([0, 2]), 2),
        ("second", [{"Red": []}, 1], 1),
        ("position", 2, 2),
        ("slot", 2, 3),
        ("slot", None, 0),
    ],
    ids=[
        "enumerated-position",
        "enumerated-json",
        "family-position",
        "family-tensor-position",
        "product-position",
        "product-json",
        "sum-position-in-the-second-summand",
        "sum-last-position",
        "bool-position",
        "bool-json",
        "bool-false-position",
        "tensor-of-positions",
        "integer-tensor-of-positions",
        "mixed-forms-in-a-tensor",
        "fin-element",
        "option-over-a-number-reads-its-payload",
        "option-empty",
    ],
)
def test_a_position_denotes_the_element_int_gives_it(
    entry: str, value: object, expected: int
) -> None:
    assert _int(entry, value) == expected


@pytest.mark.parametrize("position", range(3))
def test_a_host_position_is_the_element_from_int_decodes(position: int) -> None:
    program = loads(SOURCE)
    decoded = program.run("decoded", position).value
    given = program.run("same", position).value
    assert isinstance(decoded, RuntimeConstructor)
    assert given == decoded


def test_an_element_a_run_returns_reads_back_as_itself() -> None:
    program = loads(SOURCE)
    returned = program.run("same", 2).value
    assert program.run("same", returned).value == returned
    assert int(program.run("color", returned).value) == 2


OUTSIDE = "whose 3 elements are at the integer positions 0 to 2"


@pytest.mark.parametrize(
    ("entry", "value", "detail"),
    [
        (
            "color",
            3,
            f"$c does not read as Color: 3 is not a position of Color, {OUTSIDE}",
        ),
        (
            "color",
            -1,
            f"$c does not read as Color: -1 is not a position of Color, {OUTSIDE}",
        ),
        (
            "color",
            2.0,
            f"$c does not read as Color: 2.0 is not a position of Color, {OUTSIDE}",
        ),
        (
            "second",
            torch.tensor([0.0, 2.0]),
            f"$xs[0] does not read as Color: 0.0 is not a position of Color, {OUTSIDE}",
        ),
        (
            "second",
            [0, 3],
            f"$xs[1] does not read as Color: 3 is not a position of Color, {OUTSIDE}",
        ),
        (
            "truth",
            2,
            "$x does not read as Bool: 2 is not a position of Bool, whose 2 elements "
            "are at the integer positions 0 to 1",
        ),
        (
            "position",
            3,
            "$i does not read as Fin 3: 3 is outside Fin 3, whose 3 elements are the "
            "positions 0 to 2",
        ),
        (
            "position",
            -1,
            "$i does not read as Fin 3: -1 is outside Fin 3, whose 3 elements are the "
            "positions 0 to 2",
        ),
        (
            "position",
            torch.tensor(3),
            "$i does not read as Fin 3: tensor(3) is outside Fin 3, whose 3 elements "
            "are the positions 0 to 2",
        ),
    ],
    ids=[
        "past-the-end",
        "negative",
        "real",
        "real-tensor",
        "entry-past-the-end",
        "bool-past-the-end",
        "fin-past-the-end",
        "fin-negative",
        "fin-tensor-past-the-end",
    ],
)
def test_a_position_outside_its_type_is_refused_with_the_type_and_its_size(
    entry: str, value: object, detail: str
) -> None:
    with pytest.raises(ExecutionFailure) as raised:
        loads(SOURCE).run(entry, value)  # type: ignore[arg-type]
    assert raised.value.diagnostic.code == "qiec-run-argument"
    assert str(raised.value).endswith(detail), str(raised.value)
