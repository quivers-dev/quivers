"""Computations passed as function arguments from a program step.

A name a program reads without binding is one of its inputs unless it
denotes a value of its own; a computation is a function value wherever a
function is expected, so a program step passes it to a generic callee as a
define does, at the callee's static arguments. A lambda a program binds with
``let`` is a function value in the same way, applied or passed on.
"""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.numbers import host_value
from quivers.qiec.program_runtime import run_program

_PROGRAM = """\
import std.ode as O

object Row : FinSet 1

define logistic(t : Real, x : Real[Fin 1]) : Real[Fin 1] !{} =
    return x * (1.0 - x)

define doubled(t : Real, x : Real[Fin 2]) : Real[Fin 2] !{} =
    return 2.0 * x

family Measurement : Type = Real

program main : Row -> Measurement
    let xs <- O.rk4[1, 3](FIELD, [0.5], [0.0, 0.1, 0.2])
    return xs

export main
"""


def _rk4_logistic(x: float, h: float, steps: int) -> list[float]:
    """Classical Runge-Kutta steps of ``x' = x (1 - x)``."""

    def field(y: float) -> float:
        return y * (1.0 - y)

    states = []
    for _ in range(steps):
        k1 = field(x)
        k2 = field(x + 0.5 * h * k1)
        k3 = field(x + 0.5 * h * k2)
        k4 = field(x + h * k3)
        x = x + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        states.append(x)
    return states


def test_a_program_step_passes_a_computation_to_a_generic_callee() -> None:
    value = loads(_PROGRAM.replace("FIELD", "logistic")).run("main", seed=0).value
    assert isinstance(value, torch.Tensor)
    expected = torch.tensor([0.5, *_rk4_logistic(0.5, 0.1, 2)], dtype=torch.float64)
    assert torch.allclose(value.reshape(-1), expected, rtol=0.0, atol=1e-12)


def test_a_program_step_refuses_a_computation_of_another_type() -> None:
    with pytest.raises(QiecDiagnosticError, match="argument 0") as caught:
        loads(_PROGRAM.replace("FIELD", "doubled"))
    assert "Real[Fin 2]" in caught.value.message


_SHADOWED = """\
object Row : FinSet 1

define logistic(t : Real, x : Real[Fin 1]) : Real[Fin 1] !{} =
    return x * (1.0 - x)

define total(x : Real[Fin 2]) : Real !{} =
    return x[0] + 10.0 * x[1]

family Measurement : Type = Real

program main HEADER: Row -> Measurement
    BINDING
    let s <- total(logistic)
    return s

export main
"""


def _shadowed_total(header: str, binding: str, **run: object) -> float:
    source = _SHADOWED.replace("HEADER", header).replace("    BINDING\n", binding)
    value = loads(source).run("main", seed=0, **run).value
    assert isinstance(value, torch.Tensor)
    return float(value)


def test_a_let_binding_shadows_a_computation_of_its_name() -> None:
    total = _shadowed_total("", "    let logistic = [0.25, 0.5]\n")
    assert total == pytest.approx(5.25, abs=1e-12)


def test_a_program_parameter_shadows_a_computation_of_its_name() -> None:
    total = _shadowed_total(
        "(logistic : Real[Fin 2]) ",
        "",
        data={"logistic": torch.tensor([0.25, 0.5], dtype=torch.float64)},
    )
    assert total == pytest.approx(5.25, abs=1e-12)


def test_a_draw_shadows_a_computation_of_its_name() -> None:
    source = """\
object Row : FinSet 1

define logistic(t : Real, x : Real[Fin 1]) : Real[Fin 1] !{} =
    return x * (1.0 - x)

define doubled(x : Real) : Real !{} =
    return 2.0 * x

object Values : Real 1

program main : Row -> Values
    let logistic <- sample Normal(loc=0.0, scale=1.0)
    let s <- doubled(logistic)
    return s

export main
"""
    value = (
        loads(source)
        .run(
            "main",
            sites={"logistic": torch.tensor(0.75, dtype=torch.float64)},
            seed=0,
        )
        .value
    )
    assert isinstance(value, torch.Tensor)
    assert float(value) == pytest.approx(1.5, abs=1e-12)


_LAMBDAS = """\
import std.ode as O

object Row : FinSet 1

define apply_twice(f : Real -> Real, x : Real) : Real !{} =
    return f(f(x))

object Values : Real 1

program main : Row -> Values
    let a <- sample Normal(loc=0.0, scale=1.0)
    let g = x -> a * x
    let y <- g(1.5)
    let z <- apply_twice(g, 1.0)
    let field = p -> p[1] * (1.0 - p[1])
    let xs <- O.rk4[1, 2](field, [0.5], [0.0, 0.1])
    let w = y + z + xs[1, 0]
    return w

export main
"""


def test_a_program_let_of_a_lambda_is_a_function_value_on_both_machines() -> None:
    model = loads(_LAMBDAS)
    expected = 2.0 * 1.5 + 2.0 * 2.0 * 1.0 + _rk4_logistic(0.5, 0.1, 1)[0]
    compiled = model.run(
        "main", sites={"a": torch.tensor(2.0, dtype=torch.float64)}, seed=0
    ).value
    assert isinstance(compiled, torch.Tensor)
    assert float(compiled) == pytest.approx(expected, rel=0.0, abs=1e-12)
    reference = run_program(model.qiec, "main", data={}, sites={"a": 2.0})
    assert host_value(reference.value) == pytest.approx(expected, rel=0.0, abs=1e-12)


def test_a_program_let_of_a_lambda_of_another_type_is_refused() -> None:
    source = _LAMBDAS.replace("let g = x -> a * x", "let g = x -> x > a")
    with pytest.raises(QiecDiagnosticError, match="returns Bool, not Real"):
        loads(source)
