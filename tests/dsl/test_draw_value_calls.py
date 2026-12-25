"""Calls of pure builtins written in a draw's argument list are values.

``complex(0.0, 1.0)`` filling a family parameter is the complex number on
the reference machine and in the compiled runtime alike; the call of a
distribution family in the same position is still refused.
"""

from __future__ import annotations

import pytest
import torch

from quivers.continuous._complex import ComplexNormal
from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads, parse
from quivers.dsl.ast_nodes import DrawArgDist, DrawArgScalar
from quivers.dsl.compiler import CompileError
from quivers.dsl.draw_value_calls import NotAValue, argument_expression
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.qiec.program_runtime import run_program

_SOURCE = """object Dim : FinSet 2
object One : FinSet 1

object ComplexValues : Complex 1

program p(s : Real) : One -> ComplexValues
    let z <- sample ComplexNormal(loc=[complex(0.0, s), complex(1.0, -0.5)], covariance_matrix=[[2.0, 0.5], [0.5, 1.0]]) [over=Dim]
    return z

export p
"""

_POINT = torch.tensor([0.3 + 0.2j, -1.0 + 1.5j], dtype=torch.complex128)


def _expected(s: float) -> float:
    law = ComplexNormal(
        torch.tensor([complex(0.0, s), 1.0 - 0.5j], dtype=torch.complex128),
        covariance_matrix=torch.tensor([[2.0, 0.5], [0.5, 1.0]], dtype=torch.float64),
    )
    return float(law.log_prob(_POINT))


def test_compiled_runtime_reads_value_calls_in_draw_arguments() -> None:
    program = loads(_SOURCE).morphism
    assert isinstance(program, MonadicProgram)
    value = program.log_joint(
        torch.zeros(1, 1),
        {"s": torch.tensor(0.75, dtype=torch.float64), "z": _POINT},
    )
    assert float(value) == pytest.approx(_expected(0.75), abs=1e-12)


def test_reference_machine_reads_value_calls_in_draw_arguments() -> None:
    result = run_program(
        lower_qvr_to_qiec(parse(_SOURCE)),
        "p",
        data={"s": 0.75},
        sites={"z": (0.3 + 0.2j, -1.0 + 1.5j)},
    )
    assert float(result.log_joint) == pytest.approx(_expected(0.75), abs=1e-12)


_DISTRIBUTION_AS_VALUE = """object One : FinSet 1

program p() : One -> One
    let y <- sample Normal(loc=Normal(0.0, 1.0), scale=1.0)
    return y

export p
"""


def test_reference_machine_refuses_a_distribution_filling_a_value() -> None:
    with pytest.raises(QiecDiagnosticError, match="nested distribution 'Normal'"):
        lower_qvr_to_qiec(parse(_DISTRIBUTION_AS_VALUE))


def test_compiled_runtime_refuses_a_distribution_filling_a_value() -> None:
    with pytest.raises((CompileError, QiecDiagnosticError)):
        loads(_DISTRIBUTION_AS_VALUE)


def test_argument_expression_refuses_a_distribution() -> None:
    nested = DrawArgDist(
        family="Normal", args=(DrawArgScalar(value=0.0), DrawArgScalar(value=1.0))
    )
    with pytest.raises(NotAValue, match="'Normal' is a distribution"):
        argument_expression(nested)
