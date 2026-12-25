"""Values that vary with a binder, inspected through their positions.

A tabulation or a case evaluates its body at every position at once, so
the element of a finite type decoded at the binder's position is a choice
among elements by the position. An element of a finite type is determined
by its position, so its position and its structural comparison are read
from its parts by arithmetic on positions: a constructor's position is its
offset among the family's constructors plus the mixed-radix position of
its fields, a record's or tuple's the mixed-radix position of its parts, a
field's a digit of the whole. A comparison at a family with no positional
form compares constructor by constructor and field by field. Each program
computes the same value on the tensor machine, the exact machine and the
compiled runtime.
"""

from __future__ import annotations

import math

import pytest
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.qiec.execution import ExecutionFailure
from quivers.qiec.numbers import NumberDomain

HEAD = """\
object Flow : {s, f}
family Pair : Type
    constructor Mk : Flow, Bool -> Pair
    constructor Nil : Pair
family Tag : Type
    constructor T : Int -> Tag
    constructor U : Tag
family Side : Type = <one : Unit, two : Unit>
family Late : Type
    constructor Early : Late
    constructor Later : Flow, Bool -> Late

"""

ROUTES: dict[str, tuple[str, int]] = {
    "first-field-stride": (
        "let e = for x : {a : Pair, b : Bool}. int(x.a) * int(x)\n    return sum(e)",
        sum((i // 2) * i for i in range(10)),
    ),
    "finite-field-of-unbounded-record": (
        "let e = for x : Pair. int({a = x, b = T(1)}.a)\n    return sum(e)",
        10,
    ),
    "disjoint-varying-constructors": (
        "let e = for k : Flow. select(T(int(k)) == U, 1, 0)\n    return sum(e)",
        0,
    ),
    "finite-fields-record-field": (
        "let e = for p : Pair. int({x = p}.x)\n    return sum(e)",
        0 + 1 + 2 + 3 + 4,
    ),
    "finite-fields-built": (
        "let e = for k : Flow. int(Mk(k, true))\n    return sum(e)",
        1 + 3,
    ),
    "finite-fields-later-constructor": (
        "let e = for k : Flow. int(Later(k, true))\n    return sum(e)",
        (1 + 1) + (1 + 3),
    ),
    "finite-fields-later-comparison": (
        "let e = for k : Flow. select(Later(k, false) == Later(Flow.f, false), 1, 0)\n"
        "    return sum(e)",
        1,
    ),
    "finite-fields-comparison": (
        "let e = for p : Pair. select({x = p}.x == Mk(Flow.f, true), 1, 0)\n"
        "    return sum(e)",
        1,
    ),
    "finite-fields-nullary-comparison": (
        "let e = for p : Pair. select({x = p}.x == Nil, int(p), 0)\n    return sum(e)",
        4,
    ),
    "finite-fields-case-choice": (
        "let pick = case { one => Nil, two => Mk(Flow.f, false) }\n"
        "    let e = for k : Side. int(pick(k))\n"
        "    return sum(e)",
        4 + 2,
    ),
    "table-of-positions": (
        "let e = for k : Flow. sum(int(for j : Fin 2. {x = k}.x))\n    return sum(e)",
        2,
    ),
    "table-of-built-positions": (
        "let e = for k : Flow. sum(int(for b : Bool. Mk(k, b)))\n    return sum(e)",
        (0 + 1) + (2 + 3),
    ),
    "infinite-family-comparison": (
        "let pick = case { one => T(1), two => U }\n"
        "    let e = for k : Side. select(pick(k) == T(1), 1, 0)\n"
        "    return sum(e)",
        1,
    ),
    "infinite-family-field-comparison": (
        "let pick = case { one => T(1), two => T(2) }\n"
        "    let e = for k : Side. select(pick(k) == T(2), 10, 1)\n"
        "    return sum(e)",
        11,
    ),
}
"""Each route, and its value. ``Pair`` orders ``Mk(s, false)``, ``Mk(s,
true)``, ``Mk(f, false)``, ``Mk(f, true)`` and ``Nil`` at 0 to 4: the
constructors in declaration order, the fields of ``Mk`` in mixed radix."""


@pytest.mark.parametrize("exact", [False, True], ids=["tensor", "exact"])
@pytest.mark.parametrize("route", list(ROUTES))
def test_a_varying_value_is_inspected_through_its_position(
    route: str, exact: bool
) -> None:
    body, expected = ROUTES[route]
    source = HEAD + "define main() : Int !{} =\n    " + body + "\n"
    value = (
        loads(source).run("main", numbers=NumberDomain.exact() if exact else None).value
    )
    assert isinstance(value, torch.Tensor)
    assert int(value) == expected


SHADES = """\
family Shade : Type
    constructor Light : Bool -> Shade
    constructor Dark : Shade

define f(ks : Int[Fin 3]) : Int[Fin 3] !{} =
    return for j : Fin 3. int(from_int[Shade](ks[j]))
"""


@pytest.mark.parametrize("exact", [False, True], ids=["tensor", "exact"])
def test_an_element_decoded_from_each_entry_has_that_entrys_position(
    exact: bool,
) -> None:
    value = (
        loads(SHADES)
        .run("f", (2, 0, 1), numbers=NumberDomain.exact() if exact else None)
        .value
    )
    assert isinstance(value, torch.Tensor)
    assert value.tolist() == [2, 0, 1]


@pytest.mark.parametrize("exact", [False, True], ids=["tensor", "exact"])
def test_a_position_decoded_from_each_entry_is_checked_against_its_type(
    exact: bool,
) -> None:
    with pytest.raises(ExecutionFailure, match="outside"):
        loads(SHADES).run(
            "f", (2, 3, 1), numbers=NumberDomain.exact() if exact else None
        )


@pytest.mark.parametrize(
    ("body", "count"),
    [
        ("sum over k : Flow. int({x = k}.x)", 1),
        ("sum over k : Flow. select({x = k}.x == Flow.f, 4, 0)", 4),
        ("sum over p : Pair. int({x = p}.x)", 10),
    ],
    ids=["position", "comparison", "finite-fields"],
)
def test_a_compiled_program_reads_varying_values_by_positions_as_a_run_does(
    body: str, count: int
) -> None:
    source = (
        HEAD
        + "object Row : Real 1\nobject Out : Real 1\n\n"
        + "define count() : Int !{} =\n"
        + f"    return {body}\n\n"
        + "program p : Row -> Out\n"
        + "    let c <- count()\n"
        + "    let y <- sample Normal(loc=real(c), scale=1.0)\n"
        + "    return y\n"
        + "export p\n"
    )
    program = loads(source)
    expected = -0.5 * math.log(2 * math.pi) - 0.5 * (0.5 - count) ** 2
    run = program.run("p", data={"row": torch.zeros(1)}, sites={"y": torch.tensor(0.5)})
    compiled = program.morphism
    assert isinstance(compiled, MonadicProgram)
    joint = compiled.log_joint(torch.zeros(1, 1), {"y": torch.tensor([0.5])})
    assert float(run.log_joint) == pytest.approx(expected)  # type: ignore[arg-type]
    assert float(joint) == pytest.approx(expected)
