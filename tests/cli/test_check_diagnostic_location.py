"""A checked refusal states its location and code once.

`qvr check` prints a diagnostic as ``file:line:col: severity[code]: message``
and `check_file` returns it with the location and code in their own fields.
The message is the refusal's own text: a refusal raised in a functor body's
checking program, at a program gap of that program or of the module itself,
or by the compiler of a module with no QIEC surface, carries no location or
code of its own in its message.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli import main
from quivers.cli.check import CheckDiagnostic, check_file

FUNCTOR_BODY = """\
signature Order
    family State : Type

module Pass(O : Order)
    object Line : Real 1
    program same(x : O.State) : Line -> Line
        return x
    export same
"""

CHECKING_GAP = """\
signature Order
    family State : Type

module Pass(O : Order)
    program step(x : O.State) : O.State -> O.State
        let y = external_helper(x)
        return y
    export step
"""

PROGRAM_GAP = (
    CHECKING_GAP
    + """\

module Two : Order
    export family State : Type = Real[Fin 2]

module PassTwo = Pass(Two)
"""
)

CHECKING_AXIS = """\
import std.weights as weights

instance score : Score

signature Order
    family State : Type

module ArChain(O : Order)
    program cell(entry, previous) : O.State * O.State -> O.State
        let shifted = for i : O.State. select(int(i) == 0, sum(entry * previous), previous[max(int(i) - 1, 0)])
        let spread = for i : O.State, j : O.State. select(int(i) == 0 && int(j) == 0, 1.0, select(i == j, 0.000001, 0.0))
        marginalize state : O.State <- MultivariateNormal(loc=shifted, scale_tril=spread)
            let level = state[0]
            observe residual <- Normal(loc=level, scale=0.0)
        return state
    export cell
    define chain = scan(cell, init=start)
    program law(start : O.State) : O.State -> O.State
        let path <- apply chain [start]
        return start
    export law
"""

PROGRAM_AXIS = (
    CHECKING_AXIS
    + """\
    export define run[n : Nat](entries : Real[Fin n, Fin 2], residual : Real[Fin n]) : O.State * LogWeight !{} =
        handle score with weights.weigh in
            law(entries, [0.0, 0.0], residual)

module Two : Order
    export family State : Type = Real[Fin 2]

module ArTwo = ArChain(Two)
"""
)

LEGACY_COMPILE = """\
object A : FinSet 2
morphism f : A -> Missing
"""

FUNCTOR_INTERPRETATION = """\
import std.semiring

object Domain : FinSet 1

deduction Boxes[W = std.semiring.Boolean] : Domain -> Domain
    atoms a, b
    constructor box : Item -> Item
    rule open : box(X) |- X

signature Empty
    family T : Type

module Sizes(E : Empty)
    interpret size : Boxes -> Int
        rule open = pair
        axiom fact = leaf
    define pair(x : Int, y : Int) : Int !{} =
        return x + y
    define leaf(item : Boxes.Item, index : Int) : Int !{} =
        return 1
"""

CASES = {
    "a refusal in a functor body's checking program": (FUNCTOR_BODY, "qiec-program"),
    "a program gap of a functor body's checking program": (
        CHECKING_GAP,
        "qiec-program-gap",
    ),
    "a program gap of the module itself": (PROGRAM_GAP, "qiec-program-gap"),
    "an abstract axis in a functor body": (CHECKING_AXIS, "qiec-axis"),
    "an abstract axis in an instantiated functor": (PROGRAM_AXIS, "qiec-axis"),
    "an interpretation in a functor body": (
        FUNCTOR_INTERPRETATION,
        "qiec-interpretation",
    ),
    "a compile refusal of a module with no QIEC surface": (LEGACY_COMPILE, "compile"),
}


def _errors(path: Path) -> list[CheckDiagnostic]:
    return [
        diagnostic
        for diagnostic in check_file(path, roots=(path.parent,))
        if diagnostic.severity == "error"
    ]


def _bare(diagnostic: CheckDiagnostic, path: Path) -> bool:
    message = diagnostic.message
    return not (
        str(path) in message
        or path.name in message
        or message.startswith("line ")
        or f"[{diagnostic.code}]" in message
    )


@pytest.mark.parametrize(("source", "code"), CASES.values(), ids=CASES.keys())
def test_the_message_is_the_refusal_alone(
    tmp_path: Path, source: str, code: str
) -> None:
    path = tmp_path / "main.qvr"
    path.write_text(source, encoding="utf-8")
    (diagnostic,) = _errors(path)
    assert diagnostic.code == code
    assert diagnostic.line > 0
    assert _bare(diagnostic, path), diagnostic.message


@pytest.mark.parametrize(("source", "code"), CASES.values(), ids=CASES.keys())
def test_the_printed_line_states_the_location_and_code_once(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    source: str,
    code: str,
) -> None:
    path = tmp_path / "main.qvr"
    path.write_text(source, encoding="utf-8")
    assert main(["check", str(path), "--root", str(tmp_path)]) == 1
    (line,) = [
        text
        for text in capsys.readouterr().err.splitlines()
        if f"error[{code}]" in text
    ]
    location, message = line.split(f": error[{code}]: ", 1)
    assert location.startswith(str(path))
    assert path.name not in message
    assert f"[{code}]" not in message
    assert not message.startswith("line ")
