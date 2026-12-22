"""`int` of a value of a finite type is its position on the axis the type names.

The position is the one at which `xs[v]` reads a tensor `xs` over that axis:
symbols in declared order, products lexicographically with the first
component slowest. A binder over an axis has its position, abstract
alphabets of a signature included, so a functor reads a tensor over an
abstract alphabet positionally. On `Int` the conversion is the identity,
exactly. Types with conversions of their own keep them, and a value whose
position is not known where it is written is refused.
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

define integers() : Int !{} =
    return sum over i : Fin 3. int(i)

define truth() : Int !{} =
    return int(true)

test "the squares of the symbols' positions" =
    expect squares() == 5

test "a symbol" =
    expect symbol() == 2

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
            "define f(x : Letter) : Int !{} =\n    return int(x)\n",
            "the position of a run-time value of Letter is read by a case analysis",
        ),
        (
            "family Peano : Type\n    constructor zero : Peano\n"
            "    constructor succ : Peano -> Peano\n\n"
            "define f(n : Peano) : Int !{} =\n    return int(n)\n",
            "builtin 'int' is not defined at (",
        ),
    ],
    ids=["run-time-symbol", "infinite-type"],
)
def test_a_position_that_is_not_known_is_refused(body: str, message: str) -> None:
    source = "object Letter : {a, b, c}\n\n" + body
    with pytest.raises(QiecDiagnosticError) as refused:
        loads(source)
    assert message in str(refused.value)
