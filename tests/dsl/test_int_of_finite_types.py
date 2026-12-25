"""`int` of a value of a finite type is its position on the axis the type names.

The position is the one at which `xs[v]` reads a tensor `xs` over that axis:
symbols in declared order, products lexicographically with the first
component slowest. A binder over an axis has its position, abstract
alphabets of a signature included, so a functor reads a tensor over an
abstract alphabet positionally. On `Int` the conversion is the identity,
exactly. Types with conversions of their own keep them, and a value of an
infinite type has no position.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.testing import run_module

_FINITE = """\
object Letter : {a, b, c}

define squares() : Int !{} =
    return sum over i : Letter. int(i) * int(i)

define symbol() : Int !{} =
    return int(Letter.c)

define pair() : Int !{} =
    return int((Letter.b, true))

define pairs() : Int !{} =
    return sum over p : Letter * Bool. int(p)

define reads(xs : Real[Letter]) : Real !{} =
    return sum over i : Letter. xs[i] * real(int(i))

define position(x : Letter) : Int !{} =
    return int(x)

define pair_position(p : Letter * Bool) : Int !{} =
    return int(p)

define selects(xs : Real[Letter], x : Letter) : Real !{} =
    return xs[x]

define integers() : Int !{} =
    return sum over i : Fin 3. int(i)

define truth() : Int !{} =
    return int(true)

test "the squares of the symbols' positions" =
    expect squares() == 5

test "a symbol" =
    expect symbol() == 2

test "the first symbol given at run time" =
    expect position(Letter.a) == 0

test "the last symbol given at run time" =
    expect position(Letter.c) == 2

test "a pair given at run time" =
    expect pair_position((Letter.b, true)) == 3

test "the entry at a symbol given at run time" =
    expect selects([1.0, 10.0, 100.0], Letter.b) == 10.0 exactly

test "a pair, the first component slowest" =
    expect pair() == 3

test "every pair" =
    expect pairs() == 15

test "the position a selection reads at" =
    expect reads([1.0, 10.0, 100.0]) == 210.0 exactly

test "an integer, exactly" =
    expect integers() == 3

test "a truth value" =
    expect truth() == 1
"""

_FUNCTOR = """\
signature Basis
    alphabet Component
    define values() : Real[Component] !{}

module Positional(B : Basis)
    export define value(component : Int) : Real !{} =
        let values <- B.values()
        return sum over c : B.Component. select(int(c) == component, values[c], 0.0)

module Three : Basis
    export object Component : {low, middle, high}
    export define values() : Real[Component] !{} =
        return [1.0, 2.0, 4.0]

module Read = Positional(Three)

define middle() : Real !{} =
    let v <- Read.value(1)
    return v

test "a functor reads an abstract alphabet by position" =
    expect middle() == 2.0 exactly
"""


def _results(source: str, tmp_path: Path) -> list[tuple[str, str]]:
    """Run a module's tests.

    Parameters
    ----------
    source : str
        The module.
    tmp_path : Path
        Where to write it.

    Returns
    -------
    list[tuple[str, str]]
        Each test's name and status.
    """
    path = tmp_path / "main.qvr"
    path.write_text(source)
    report = run_module(path, roots=(tmp_path,))
    assert not report.error, report.error
    return [(result.name, result.status) for result in report.results]


def test_int_of_a_finite_value_is_its_position(tmp_path: Path) -> None:
    results = _results(_FINITE, tmp_path)
    assert results and all(status == "passed" for _, status in results), results


def test_a_functor_reads_an_abstract_alphabet_by_position(tmp_path: Path) -> None:
    assert _results(_FUNCTOR, tmp_path) == [
        ("a functor reads an abstract alphabet by position", "passed")
    ]


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (
            "family Peano : Type\n    constructor zero : Peano\n"
            "    constructor succ : Peano -> Peano\n\n"
            "define f(n : Peano) : Int !{} =\n    return int(n)\n",
            "builtin 'int' is not defined at (",
        ),
    ],
    ids=["infinite-type"],
)
def test_a_value_of_an_infinite_type_has_no_position(body: str, message: str) -> None:
    source = "object Letter : {a, b, c}\n\n" + body
    with pytest.raises(QiecDiagnosticError) as refused:
        loads(source)
    assert message in str(refused.value)
