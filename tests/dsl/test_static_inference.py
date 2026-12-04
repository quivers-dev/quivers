"""Inferring a telescope at calls, effect requests, and handler installations."""

from pathlib import Path

import pytest

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError


def test_static_arguments_from_values_and_expected_results() -> None:
    loads(
        """define zeros[n : Nat]() : Real[Fin n] !{} =
    return for i : Fin n. 0.0

define identity[A : Type](value : A) : A !{} =
    return value

define result() : Real[Fin 3] !{} =
    let number <- identity(7)
    zeros()

define nested() : Real[Fin 3] !{} =
    identity(zeros())

define nested_from_operand() : Int !{} =
    let repeated <- identity(identity(7))
    return repeated

object Row : FinSet 3
object Out : Real 1
export program model(data : Real[Fin 3]) : Row -> Out
    let answer <- identity(data)
    return answer
"""
    )


def test_static_arguments_from_a_request_and_a_handler_instance() -> None:
    loads(
        """effect Read[A : Type]
    get : Unit -> A

effect Echo
    echo[A : Type] : A -> A

instance read_int : Read[Int]
instance echo : Echo

handler stored[A : Type, Result : Type] for Read[A] : Result -> Result with (held : A) [coverage=total, forwards=none, implementation=authored]
    return value =>
        return value
    get resumes 1 =>
        resume(held)

define read_value() : Int !{read_int} =
    perform read_int.get()

define use_handler() : Int !{} =
    handle read_int with stored(12) in
        read_value()

define use_request(value : Int) : Int !{echo} =
    perform echo.echo(value)
"""
    )


def test_an_alias_substitutes_natural_number_arguments() -> None:
    source = """family BatchedSquare[b : Nat, w : Nat] : Type = Real[Fin b, Fin w, Fin w]
define grid[n : Nat](x : BatchedSquare[n, 3]) : Real[Fin n, Fin 3, Fin 3] !{} =
    return x
"""
    loads(source)
    with pytest.raises(QiecDiagnosticError):
        loads(source.replace("Fin n, Fin 3, Fin 3", "Fin n, Fin 3, Fin 4"))


def test_standalone_agenda_loads_a_composed_deduction(tmp_path: Path) -> None:
    import torch

    from quivers.dsl import load_deduction

    module = tmp_path / "grammar.qvr"
    module.write_text(
        """import std.semiring
object Token : FinSet 4
deduction signature Grammar
    atoms span, supplied, N, S
    rule join : span(I, J, N), supplied(I, J) |- span(I, J, S)
deduction G[W = std.semiring.Boolean] : Token -> Token [start=S]
    extends Grammar
    lexicon
        \"a\" : N = N
"""
    )
    grammar = load_deduction(module, "G")
    assert not grammar.run(["a"]).goal_items
    assert grammar.run(
        ["a"], extra_axioms=((("supplied", 0, 1), torch.tensor(1.0)),)
    ).goal_items
