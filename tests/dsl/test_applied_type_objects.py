"""A type at its arguments names an object where a domain or codomain does.

`program p[R : Nat](x : Real) : Line -> Weights[R, 3]` returns values of the
record `Weights` at the program's own size `R`. The type is read as a bare
type name is: a program takes or returns its values, a returned value of
another type is refused, and each draw of the program reads the type at the
draw's arguments.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.cli.check import check_file
from quivers.dsl import loads, parse
from quivers.dsl.ast_nodes import (
    ObjectOfType,
    OptionEntry,
    ProgramDecl,
    QiecIndexLiteral,
    QiecTypeApplication,
    QiecTypeName,
)
from quivers.dsl.emit import module_to_source
from quivers.dsl.parser import ParseError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

_HEAD = """\
object Line : Real 1
object Three : FinSet 3
record Weights[r : Nat, n : Nat] {w : Real[Fin r, Fin n]}
family Vec[n : Nat] : Type = Real[Fin n]
family Table[a : Nat, b : Nat] : Type = Real[Fin a, Fin b]
family Opt[t : Type] : Type
    constructor No : Opt[t]
    constructor Some : t -> Opt[t]

"""

_GENERIC = """\
program p[R : Nat](x : Real) : Line -> Weights[R, 3]
    let table = for i : Fin R. for j : Fin 3. x
    let out : Weights[R, 3] = {w = table}
    return out

"""


def _program(codomain: str, value: str, header: str = "(x : Real)") -> str:
    return (
        _HEAD + f"program p{header} : Line -> {codomain}\n"
        f"    let v = {value}\n    return v\n"
    )


def _refusal(source: str, code: str = "qiec-program") -> QiecDiagnosticError:
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source)
    assert raised.value.code == code
    return raised.value


def _header(source: str) -> ProgramDecl:
    (program,) = (
        item for item in parse(source).statements if isinstance(item, ProgramDecl)
    )
    return program


@pytest.mark.parametrize(
    ("codomain", "value", "header"),
    [
        (
            "Weights[2, 3]",
            "({w = for i : Fin 2. for j : Fin 3. x} : Weights[2, 3])",
            "",
        ),
        ("Vec[3]", "for i : Fin 3. x", ""),
        ("Table[2, 3]", "for i : Fin 2. for j : Fin 3. x", ""),
        ("Table[R, 3]", "for i : Fin R. for j : Fin 3. x", "[R : Nat](x : Real)"),
        ("Opt[Real]", "Some(x)", ""),
        ("Opt[Opt[Real]]", "Some(Some(x))", ""),
        ("Opt[Real] [effects = [Pure]]", "Some(x)", ""),
        ("Opt[T]", "Some(x)", "[T : Type](x : T)"),
    ],
)
def test_a_value_of_the_applied_type_is_returned(
    codomain: str, value: str, header: str
) -> None:
    loads(_program(codomain, value, header or "(x : Real)"))


@pytest.mark.parametrize(
    ("codomain", "value", "header", "message"),
    [
        (
            "Weights[2, 4]",
            "({w = for i : Fin 2. for j : Fin 3. x} : Weights[2, 3])",
            "",
            "returns 'v' of type {w : Real[Fin 2, Fin 3]} at its codomain "
            "`Weights[2, 4]` (`{w : Real[Fin 2, Fin 4]}`)",
        ),
        ("Vec[4]", "for i : Fin 3. x", "", "of type Real[Fin 3] at its codomain"),
        (
            "Opt[Int]",
            "Some(x)",
            "",
            "of type Opt[Real] at its codomain `Opt[Int]`, whose",
        ),
        (
            "Opt[Real]",
            "Some(x)",
            "[R : Nat](x : Int)",
            "of type Opt[Int] at its codomain `Opt[Real]`, whose",
        ),
        ("Opt[T]", "x", "[T : Type](x : T)", "of type T at its codomain `Opt[T]`"),
    ],
)
def test_a_value_of_another_type_is_refused(
    codomain: str, value: str, header: str, message: str
) -> None:
    """A type binder's codomain is compared at the declaration, drawn or not."""
    assert (
        message in _refusal(_program(codomain, value, header or "(x : Real)")).message
    )


@pytest.mark.parametrize(
    ("codomain", "message", "code"),
    [
        (
            "Nope[2]",
            "`Nope[2]` names no type: unknown indexed family 'Nope'",
            "qiec-unbound",
        ),
        ("Weights[2]", "`Weights[2]` names no type", "qiec-kind"),
    ],
)
def test_a_codomain_that_names_no_type_is_refused(
    codomain: str, message: str, code: str
) -> None:
    """The refusal carries the code of what is wrong with the type."""
    assert message in _refusal(_program(codomain, "x"), code).message


@pytest.mark.parametrize("size", ["2", "Two"])
def test_a_draw_returns_the_type_at_its_argument(size: str) -> None:
    source = (
        _HEAD
        + "object Two : FinSet 2\n\n"
        + _GENERIC
        + "program q(x : Real) : Line -> Weights[2, 3]\n"
        + f"    let z <- program p[{size}](x)\n    return z\n\n"
        + "program total(x : Real) : Line -> Line\n"
        + "    let z <- program q(x)\n    let t = z.w\n    let s = sum(sum(t))\n"
        + "    return s\n"
    )
    module = loads(source)
    total = module.run("total", data={"x": 2.0, "line": [0.0]}).value
    assert float(torch.as_tensor(total)) == 12.0
    refused = _refusal(source.replace(f"p[{size}](x)", "p[4](x)"))
    assert "of type {w : Real[Fin 4, Fin 3]} at its codomain" in refused.message


def test_an_instance_at_a_type_is_compared_at_the_type() -> None:
    source = _program("Opt[T]", "Some(x)", "[T : Type](x : T)") + (
        "\nprogram q(b : Bool) : Line -> Opt[Bool]\n"
        "    let z <- program p[Bool](b)\n    return z\n"
    )
    loads(source)
    refused = _refusal(source.replace("-> Opt[Bool]", "-> Opt[Real]"))
    assert "of type Opt[Bool] at its codomain `Opt[Real]`" in refused.message


def test_an_object_parameter_is_an_argument() -> None:
    """A `FinSet` parameter reads as its size, at the object drawn for it."""
    loads(
        _HEAD
        + _GENERIC.replace("R : Nat", "R : FinSet")
        + "program q(x : Real) : Line -> Weights[3, 3]\n"
        + "    let z <- program p[Three](x)\n    return z\n"
    )


def test_a_product_codomain_takes_one_value_per_applied_type() -> None:
    source = (
        _HEAD + "program p(x : Real) : Line -> Vec[2] * Opt[Real]\n"
        "    let v = for i : Fin 2. x\n    let o = Some(x)\n    return (v, o)\n"
    )
    loads(source)
    refused = _refusal(source.replace("(v, o)", "(o, v)"))
    assert "returns 'o' of type Opt[Real]" in refused.message


def test_an_input_has_the_applied_type() -> None:
    source = _HEAD + "program p(o) : Opt[Real] -> Opt[Real]\n    return o\n"
    loads(source)
    refused = _refusal(source.replace("-> Opt[Real]", "-> Opt[Int]"))
    assert "returns 'o' of type Opt[Real]" in refused.message


def test_a_functor_returns_its_parameters_types(tmp_path: Path) -> None:
    source = """\
signature Weighing
    family W[n : Nat] : Type
    define make(x : Real) : W[2] !{}

module Model(A : Weighing)
    export program p(x : Real) : Unit -> A.W[2]
        let z = A.make(x)
        return z

module Vectors
    export family W[n : Nat] : Type = Real[Fin n]
    export define make(x : Real) : W[2] !{} =
        return for i : Fin 2. x

module M = Model(Vectors)
"""
    path = tmp_path / "main.qvr"
    path.write_text(source)
    assert [
        e for e in check_file(path, roots=(tmp_path,)) if e.severity == "error"
    ] == []
    path.write_text(source.replace("-> A.W[2]", "-> A.W[3]"))
    (error,) = (e for e in check_file(path, roots=(tmp_path,)) if e.severity == "error")
    assert "of type A.W[2] at its codomain `A.W[3]`" in error.message


def test_the_header_reads_types_and_options_apart() -> None:
    """A bracket after a codomain holds arguments, or `key = value` options."""
    program = _header(
        "program p(x : Real) : Line -> Table[R, 3] [effects = [Sample]]\n    return x\n"
    )
    assert isinstance(program.codomain, ObjectOfType)
    applied = program.codomain.type_expr
    assert isinstance(applied, QiecTypeApplication)
    first, second = applied.static_arguments
    assert isinstance(first, QiecTypeName) and first.name == "R"
    assert isinstance(second, QiecIndexLiteral) and second.value == 3
    (option,) = program.options
    assert isinstance(option, OptionEntry) and option.key == "effects"
    alone = _header(
        "program p(x : Real) : Line -> Line [posterior_of=m]\n    return x\n"
    )
    assert not isinstance(alone.codomain, ObjectOfType)
    assert [entry.key for entry in alone.options] == ["posterior_of"]


def test_the_header_is_written_back_as_it_was_read() -> None:
    source = _program("Opt[Table[2, 3]] * Opt[Real]", "x")
    assert "-> Opt[Table[2, 3]] * Opt[Real]" in module_to_source(parse(source))
    written = module_to_source(parse(source))
    assert module_to_source(parse(written)) == written


def test_a_constructor_call_is_no_argument() -> None:
    with pytest.raises(ParseError, match="is a type or an index"):
        parse(_program("Opt[Real 2]", "x"))


@pytest.mark.parametrize("binder", ["Nat", "FinSet"])
def test_an_application_outside_a_program_is_at_its_argument(binder: str) -> None:
    """`define a = p[Three]()` reads the header and the body at the argument."""
    source = (
        _HEAD
        + _GENERIC.replace("R : Nat](x : Real)", f"R : {binder}]").replace(
            ". x", ". 2.0"
        )
        + "define a = p[ACTUAL]()\nexport a\n"
    )
    actual = "3" if binder == "Nat" else "Three"
    loads(source.replace("ACTUAL", actual))
    refused = _refusal(
        source.replace("ACTUAL", actual).replace("-> Weights[R, 3]", "-> Weights[2, R]")
    )
    assert "at its codomain `Weights[2, R]`" in refused.message


def test_a_vector_type_of_one_entry_takes_a_number() -> None:
    """`Vec[1]` is the object `Real 1`, at which a program returns a number."""
    loads(_program("Vec[1]", "x"))
