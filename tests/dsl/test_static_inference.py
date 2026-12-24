"""Inferring a telescope at calls, effect requests, and handler installations."""

from pathlib import Path

import pytest

from quivers.cli.check import check_file
from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.testing import run_module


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
    get : A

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


BINDER_PASSING = """object Once : FinSet 1

define widths[Width : Nat](scale : Real) : Real[Fin Width] !{} =
    return for i : Fin Width. scale * real(int(i) + 1)

define noise[Width : Nat](scale : Real) : Sampleable[Real] !{} =
    let w <- widths[Width](scale)
    return Normal(loc=sum(w), scale=1.0)

object Values : Real 1

program summed[Width : Nat](scale : Real) : Once -> Values
    let w <- widths[Width](scale)
    let total = sum(w)
    return total

program noisy[Width : Nat](scale : Real) : Once -> Values
    let e <- sample noise[Width](scale)
    return e

define fixture() : Real !{} =
    summed[3](2.0)

test "a program passes its static binder to a call" [numbers=float64] =
    expect fixture() == 12.0 within 1e-12
    expect summed[4](1.0) == 10.0 within 1e-12
"""


def test_a_program_passes_its_static_binder_to_a_call(tmp_path: Path) -> None:
    # a call and a draw from a computation in a program with a static
    # binder read the binder, as the program's own lets do
    path = tmp_path / "binders.qvr"
    path.write_text(BINDER_PASSING, encoding="utf-8")
    report = run_module(path)
    assert not report.error, report.error
    assert [result.status for result in report.results] == ["passed"], [
        result.message for result in report.results
    ]
    assert check_file(path) == []
