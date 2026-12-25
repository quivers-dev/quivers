"""A type named where an object stands is the object of its values.

A program's domain and codomain are objects. A record, a family, a builtin
value type, or a name declared for a type denotes the object of the type's
values there, in a module, in a functor's body, and at each of the
functor's applications.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers._values import HeldValue
from quivers.cli.check import check_file
from quivers.dsl import loads
from quivers.dsl.compiler import CompileError
from quivers.dsl.modules import ModuleError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

_PASS = """\
signature Order
    family State : Type

module Pass(O : Order)
    export program same(x : O.State) : O.State -> O.State
        return x

"""

_ARGUMENTS = """\
module Pair
    export family State : Type = Real[Fin 2]

module Three
    export family State : Type = Fin 3

"""


def _errors(tmp_path: Path, source: str) -> list[str]:
    path = tmp_path / "main.qvr"
    path.write_text(source)
    return [
        item.message
        for item in check_file(path, roots=(tmp_path,))
        if item.severity == "error"
    ]


def _run(source: str, name: str, *arguments: torch.Tensor | bool) -> HeldValue:
    return loads(source).run(name, *arguments, seed=0).value


@pytest.mark.parametrize(
    ("type_", "value"),
    [
        ("Real[Fin 2]", torch.tensor([1.0, 2.0], dtype=torch.float64)),
        ("Real[Fin 2, Fin 3]", torch.ones(2, 3, dtype=torch.float64)),
        ("Real", torch.tensor(1.5, dtype=torch.float64)),
        ("Fin 3", torch.tensor(2)),
        ("Bool", True),
    ],
)
def test_a_name_for_a_type_is_a_domain_and_a_codomain(
    type_: str, value: torch.Tensor | bool, tmp_path: Path
) -> None:
    """A program over the name checks and returns the value it was given."""
    source = (
        f"family State : Type = {type_}\n\n"
        "program p(x : State) : State -> State\n    return x\n"
    )
    assert _errors(tmp_path, source) == []
    returned = _run(source.replace(": State -> State", ": Unit -> State"), "p", value)
    assert torch.equal(torch.as_tensor(returned), torch.as_tensor(value))


@pytest.mark.parametrize(
    ("type_", "returned"),
    [
        ("Real[Fin 2]", "Real[Fin 3]"),
        ("Real[Fin 2, Fin 3]", "Real[Fin 3, Fin 2]"),
        ("Bool", "Real"),
        ("{a : Real, b : Bool}", "Real"),
    ],
)
def test_a_value_of_another_type_is_refused_at_the_name(
    type_: str, returned: str
) -> None:
    """The codomain a name denotes is compared with the returned value."""
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(
            f"family State : Type = {type_}\n\n"
            f"program p(x : {returned}) : Unit -> State\n    return x\n"
        )
    assert raised.value.code == "qiec-program"
    assert "'x' of type" in raised.value.message
    spelled = "Bool" if type_ == "Bool" else "State"
    assert f"at its codomain `{spelled}` (`{type_}`)" in raised.value.message


def test_a_name_for_a_positional_type_is_a_plate() -> None:
    """`family Row : Type = Fin 3` plates a draw as `object Row : FinSet 3`."""
    body = (
        "object Line : Real 1\n\nprogram p : Unit -> Line\n"
        "    let x : Row <- sample Normal(loc=0.0, scale=1.0)\n"
        "    return sum(x)\n"
    )
    named = _run(f"family Row : Type = Fin 3\n{body}", "p")
    declared = _run(f"object Row : FinSet 3\n{body}", "p")
    assert torch.equal(torch.as_tensor(named), torch.as_tensor(declared))


def test_a_record_is_the_codomain_of_its_values() -> None:
    """A record returned at its type is accepted, and at a space refused."""
    head = "record Pair {a : Real, b : Bool}\n\nobject Line : Real 1\n\n"
    loads(f"{head}program p(r : Pair) : Unit -> Pair\n    return r\n")
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(f"{head}program p(r : Pair) : Unit -> Line\n    return r\n")
    assert raised.value.code == "qiec-program"


def test_a_functor_body_over_an_abstract_type_checks(tmp_path: Path) -> None:
    """The body is checked with no application and with two of them."""
    applied = "module A = Pass(Pair)\nmodule B = Pass(Three)\n"
    assert _errors(tmp_path, _PASS) == []
    assert _errors(tmp_path, _PASS + _ARGUMENTS + applied) == []


def test_an_abstract_type_holds_only_its_own_values(tmp_path: Path) -> None:
    """A real returned at `O.State` is refused in the body, unapplied."""
    wrong = _PASS.replace("same(x : O.State)", "same(x : Real)")
    (message,) = _errors(tmp_path, wrong)
    assert "returns 'x' of type Real" in message
    assert "`O.State`" in message


def test_a_scan_over_an_abstract_type_checks(tmp_path: Path) -> None:
    """A chain whose state is `O.State` checks where a program applies it."""
    source = """\
signature Order
    family State : Type

module Chain(O : Order)
    program cell(entry, previous) : O.State * O.State -> O.State
        return previous
    define chain = scan(cell, init=start)
    export program law(start : O.State) : O.State -> O.State
        let path <- apply chain [start]
        return path
"""
    assert _errors(tmp_path, source) == []
    (message,) = _errors(tmp_path, source.replace("law(start : O.State)", "law(start)"))
    assert "start" in message


def test_each_application_reads_its_own_type() -> None:
    """Two applications of one body return values of their two types."""
    source = (
        _PASS
        + _ARGUMENTS
        + "module A = Pass(Pair)\nmodule B = Pass(Three)\n\n"
        + "program pair(x : Real[Fin 2]) : Unit -> Pair.State\n"
        + "    let y <- A.same(x) [x]\n    return y\n\n"
        + "program three(x : Fin 3) : Unit -> Three.State\n"
        + "    let y <- B.same(x)\n    return y\n"
    )
    vector = torch.tensor([3.0, 4.0], dtype=torch.float64)
    assert torch.equal(torch.as_tensor(_run(source, "pair", vector)), vector)
    assert int(torch.as_tensor(_run(source, "three", torch.tensor(2)))) == 2


def test_a_name_with_parameters_names_no_object() -> None:
    """A type name that still takes an argument is refused where it stands."""
    with pytest.raises(ModuleError) as raised:
        loads(
            "family Row[n : Nat] : Type = Real[Fin n]\n\n"
            "program p(x : Real[Fin 2]) : Unit -> Row\n    return x\n"
        )
    assert "Row" in str(raised.value)


@pytest.mark.parametrize(
    "table",
    ["for k : A.Word. for i : Fin 2. x", "for i : Fin 2. for k : A.Word. x"],
)
def test_a_record_of_a_table_over_an_alphabet_is_a_codomain(
    table: str, tmp_path: Path
) -> None:
    """The functor's body checks, and an application holds a sized table."""
    axes = "A.Word, Fin 2" if table.startswith("for k") else "Fin 2, A.Word"
    generic = f"""\
signature Words
    alphabet Word

module Tables(A : Words)
    export record Table {{entry : Real[{axes}]}}
    export program table(x : Real) : Unit -> Table
        let held : Table = {{entry = {table}}}
        return held
"""
    assert _errors(tmp_path, generic) == []
    source = (
        generic
        + "\nmodule Two\n    export object Word : {a, b, c}\n\n"
        + "module T = Tables(Two)\n\n"
        + "object Line : Real 1\n\nprogram total(x : Real) : Unit -> Line\n"
        + "    let held <- program T.table(x)\n"
        + "    let entry = held.entry\n    let s = sum(entry)\n    return s\n"
    )
    assert _errors(tmp_path, source) == []


_OBJECTS = """\
object Line : Real 1
object Three : FinSet 3
object Pair : Three * Three
object Words : FreeMonoid(Three, max_length=2)
object Flags : Bool
object Ints : Int
object Plane : Real 2
record Two {a : Bool, b : Bool}

"""

_OVER_AN_OBJECT = """\
program ones[K : FinSet] : Line -> Line
    let z = for k : Fin K. 1.0
    let s = sum(z)
    return s

"""

_DRAWS_OVER_AN_OBJECT = """\
program total[K : FinSet] : Line -> Line
    let z : K <- sample Normal(loc=0.0, scale=1.0)
    let s = sum(z)
    return s

"""


@pytest.mark.parametrize(
    ("argument", "size"),
    [("Three", 3), ("Pair", 9), ("Flags", 2), ("Two", 4), ("Bool", 2)],
)
def test_a_definition_applies_a_program_at_a_finite_object(
    argument: str, size: int
) -> None:
    """A type with finitely many values is an argument for `[K : FinSet]`."""
    applied = f"define a = ones[{argument}]()\nexport a\n"
    module = loads(_OBJECTS + _OVER_AN_OBJECT + applied)
    line = torch.zeros(1, 1, dtype=torch.float64)
    assert float(torch.as_tensor(module.morphism.rsample(line)).sum()) == size


@pytest.mark.parametrize("argument", ["Three", "Pair", "Words", "Flags", "Two", "Bool"])
def test_a_definition_draws_once_per_value_of_the_object(argument: str) -> None:
    applied = f"define a = total[{argument}]()\nexport a\n"
    loads(_OBJECTS + _DRAWS_OVER_AN_OBJECT + applied)


@pytest.mark.parametrize("argument", ["Ints", "Int", "Plane"])
@pytest.mark.parametrize("program", ["ones", "total"])
def test_a_definition_at_an_object_that_is_not_finite_is_refused(
    program: str, argument: str
) -> None:
    applied = f"define a = {program}[{argument}]()\nexport a\n"
    with pytest.raises(CompileError, match="'K' requires FinSet"):
        loads(_OBJECTS + _OVER_AN_OBJECT + _DRAWS_OVER_AN_OBJECT + applied)


_NESTED = """\
program inner[K : FinSet](x : Real) : Line -> Line
    let z = for k : Fin K. x
    let s = sum(z)
    return s

program outer[K : FinSet](x : Real) : Line -> Line
    let s <- program inner[K](x)
    return s

"""


@pytest.mark.parametrize(("argument", "size"), [("Pair", 9), ("Flags", 2), ("Two", 4)])
def test_a_draw_reads_a_finite_type_as_its_size(argument: str, size: int) -> None:
    """`Fin K` has one position per value of the argument, through every draw."""
    source = (
        _OBJECTS
        + _NESTED
        + "program top(x : Real) : Line -> Line\n"
        + f"    let s <- program outer[{argument}](x)\n    return s\n"
    )
    value = loads(source).run("top", data={"x": 1.0, "line": [0.0]}).value
    assert float(torch.as_tensor(value)) == size


def test_each_call_specializes_its_own_comprehension_extent() -> None:
    """Calls at distinct sizes share a generic term without sharing its extent."""
    source = (
        _OBJECTS
        + _NESTED
        + """program top(x : Real) : Line -> Line
    let a <- program outer[Three](x)
    let b <- program outer[Pair](x)
    let total = a + b
    return total
"""
    )
    value = loads(source).run("top", data={"x": 1.0, "line": [0.0]}).value
    assert float(torch.as_tensor(value)) == 3 + 9


def test_a_draw_at_an_abstract_alphabet_reads_its_size(tmp_path: Path) -> None:
    """In a functor's body the size is the alphabet's, known at an application."""
    source = (
        "object Line : Real 1\n\nsignature Words\n    alphabet Word\n\n"
        + _NESTED
        + "module Count(A : Words)\n"
        + "    export program total(x : Real) : Line -> Line\n"
        + "        let s <- program outer[A.Word](x)\n        return s\n\n"
        + "module Three\n    export object Word : {a, b, c}\n\n"
        + "module C = Count(Three)\n\n"
        + "program top(x : Real) : Line -> Line\n"
        + "    let s <- program C.total(x)\n    return s\n"
    )
    assert _errors(tmp_path, source) == []
    value = loads(source).run("top", data={"x": 1.0, "line": [0.0]}).value
    assert float(torch.as_tensor(value)) == 3
