"""Computations passed as function arguments from a program step.

A name a program reads without binding is one of its inputs unless it
denotes a value of its own; a computation is a function value wherever a
function is expected, so a program step passes it to a generic callee as a
define does, at the callee's static arguments.
"""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

_PROGRAM = """\
import std.ode as O

object Row : FinSet 1

define logistic(t : Real, x : Real[Fin 1]) : Real[Fin 1] !{} =
    return x * (1.0 - x)

define doubled(t : Real, x : Real[Fin 2]) : Real[Fin 2] !{} =
    return 2.0 * x

program main : Row -> Row
    let xs <- O.rk4[1, 2](FIELD, 0.1, [0.5], [0.0, 0.1])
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
    expected = torch.tensor(_rk4_logistic(0.5, 0.1, 2), dtype=torch.float64)
    assert torch.allclose(value.reshape(-1), expected, rtol=0.0, atol=1e-12)


def test_a_program_step_refuses_a_computation_of_another_type() -> None:
    with pytest.raises(QiecDiagnosticError, match="argument 0") as caught:
        loads(_PROGRAM.replace("FIELD", "doubled"))
    assert "Real[Fin 2]" in caught.value.message
