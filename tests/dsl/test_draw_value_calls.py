"""Calls of pure builtins written in a draw's argument list are values.

``complex(0.0, 1.0)`` filling a family parameter is the complex number on
the reference machine and in the compiled runtime alike; the call of a
distribution family in the same position is still refused.
"""

from __future__ import annotations

import math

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


_GENERIC = """object One : FinSet 1

program pick[n : Nat](p : Real[Fin n]) : One -> Real 1
    let x <- sample Categorical(probs=normalize(p))
    let k = int(x) + 1
    let w = real(k)
    return w

"""
"""A size-generic program whose draw's argument is computed."""

_PLAIN = _GENERIC.replace("[n : Nat](p : Real[Fin n])", "(p : Real[Fin 3])")
"""The same program at one size."""

_ONCE = """program outer(q : Real[Fin 3]) : One -> Real 1
    let y <- program pick{three}(q)
    let both = 10.0 * y
    return both

export outer
"""

_TWICE = """program outer(q : Real[Fin 3], r : Real[Fin {extent}]) : One -> Real 1
    let y <- program pick{three}(q)
    let z <- program pick{other}(r)
    let both = 10.0 * y + z
    return both

export outer
"""

_NESTED = """program pair(q : Real[Fin 3], r : Real[Fin 2]) : One -> Real 1
    let y <- program pick[3](q)
    let z <- program pick[2](r)
    let both = 10.0 * y + z
    return both

program outer(q : Real[Fin 3], r : Real[Fin 2]) : One -> Real 1
    let a <- program pair(q, r)
    let b <- program pair(q, r)
    let all = 100.0 * a + b
    return all

export outer
"""

_Q, _R2, _R3 = [0.2, 0.3, 0.5], [0.4, 0.6], [0.4, 0.5, 0.1]

_INSTANCES = {
    "generic once": (
        _GENERIC + _ONCE.format(three="[3]"),
        {"q": _Q},
        {"y$x": 2},
        30.0,
        (0.5,),
    ),
    "plain once": (
        _PLAIN + _ONCE.format(three=""),
        {"q": _Q},
        {"y$x": 2},
        30.0,
        (0.5,),
    ),
    "generic twice": (
        _GENERIC + _TWICE.format(extent=3, three="[3]", other="[3]"),
        {"q": _Q, "r": _R3},
        {"y$x": 2, "z$x": 0},
        31.0,
        (0.5, 0.4),
    ),
    "plain twice": (
        _PLAIN + _TWICE.format(extent=3, three="", other=""),
        {"q": _Q, "r": _R3},
        {"y$x": 0, "z$x": 1},
        12.0,
        (0.2, 0.5),
    ),
    "generic at two sizes": (
        _GENERIC + _TWICE.format(extent=2, three="[3]", other="[2]"),
        {"q": _Q, "r": _R2},
        {"y$x": 2, "z$x": 1},
        32.0,
        (0.5, 0.6),
    ),
    "nested": (
        _GENERIC + _NESTED,
        {"q": _Q, "r": _R2},
        {"a$y$x": 2, "a$z$x": 0, "b$y$x": 1, "b$z$x": 1},
        3122.0,
        (0.5, 0.4, 0.3, 0.6),
    ),
}
"""Source, inputs, sites, the value returned, and each draw's probability."""


@pytest.mark.parametrize("name", _INSTANCES)
def test_a_computed_argument_is_the_draw_s_own_in_every_instance(name: str) -> None:
    """A program drawn in place several times scores each draw at its argument."""
    source, data, sites, value, probabilities = _INSTANCES[name]
    expected = sum(map(math.log, probabilities))
    program = loads(source)
    run = program.run("outer", data=data, sites=sites)
    assert float(run.value) == value
    assert float(run.log_joint) == pytest.approx(expected, abs=1e-12)
    compiled = program.morphism
    assert isinstance(compiled, MonadicProgram)
    joint = compiled.log_joint(
        torch.zeros(1, 1),
        {
            **{
                key: torch.tensor(item, dtype=torch.float64)
                for key, item in data.items()
            },
            **{key: torch.tensor([item]) for key, item in sites.items()},
        },
    )
    assert float(joint) == pytest.approx(expected, abs=1e-12)


def test_a_computed_argument_of_a_program_over_objects_is_each_instance_s() -> None:
    """A program that takes only objects and morphisms is drawn twice."""
    program = loads("""object One : FinSet 1

program shifted[A : FinSet] : A -> Real 1
    let x <- sample Normal(loc=exp(0.5), scale=1.0)
    return x

program outer : One -> Real 1
    let y <- program shifted[One]()
    let z <- program shifted[One]()
    let both = y + z
    return both

export outer
""").morphism
    assert isinstance(program, MonadicProgram)
    joint = program.log_joint(
        torch.zeros(1, 1),
        {name: torch.tensor([point]) for name, point in (("y", 0.25), ("z", 2.0))},
    )
    loc = math.exp(0.5)
    assert float(joint) == pytest.approx(
        -math.log(2.0 * math.pi) - 0.5 * ((0.25 - loc) ** 2 + (2.0 - loc) ** 2),
        abs=1e-6,
    )


def test_a_name_drawn_twice_is_refused_by_the_name_written() -> None:
    with pytest.raises((CompileError, QiecDiagnosticError), match="'x'") as refusal:
        loads("""object One : FinSet 1

program p : One -> Real 1
    let x <- sample Normal(loc=exp(0.5), scale=1.0)
    let x <- sample Normal(loc=exp(0.5), scale=1.0)
    return x

export p
""")
    assert "__draw_argument" not in str(refusal.value)


def test_a_generated_name_is_none_the_source_binds() -> None:
    """The source may bind any name it can write, the prefix included."""
    program = loads("""object One : FinSet 1

program p : One -> Real 1
    let __draw_argument_x_0 = 5.0
    let __draw_argument = 7.0
    let x <- sample Normal(loc=exp(0.5), scale=1.0)
    return x

export p
""").morphism
    assert isinstance(program, MonadicProgram)
    joint = program.log_joint(torch.zeros(1, 1), {"x": torch.tensor([0.25])})
    assert float(joint) == pytest.approx(
        -0.5 * math.log(2.0 * math.pi) - 0.5 * (0.25 - math.exp(0.5)) ** 2, abs=1e-6
    )
