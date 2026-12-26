"""Program refusals propagate through checked calls, matches and scoring (#675)."""

import math

import pytest
import torch

from quivers.dsl import loads, parse
from quivers.dsl.emit import module_to_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.effects.checked_program import CheckedProgram
from quivers.qiec.execution import ProgramAborted
from quivers.qiec.program_runtime import run_program, sample_program

PROGRAM = """


object Row : FinSet 1
object Out : Real 1

family Problem : Type deriving (Eq)
    constructor Missing : Problem

instance stop : Abort[Problem]

define checked(x : Real) : Real !{stop} =
    if x > 0.0 then
        return x
    else
        perform stop.abort[Real](Missing)

program uses(x : Real) : Row -> Out
    let v <- checked(x)
    return v

export uses
"""

PATTERNS = """
object Row : FinSet 1
object Out : Real 1

family Answer : Type
    constructor Ok : Real -> Answer
    constructor Missing : Answer

instance stop : Abort[Answer]

define pick(x : Real) : Answer !{} =
    if x > 0.0 then
        return Ok(x)
    else
        return Missing

program uses(x : Real) : Row -> Out
    let r <- pick(x)
"""

CASE = """
    case r
        Ok(v) =>
            return v
        Missing =>
            perform stop.abort[Real](Missing)
"""

BIND = """
    let Ok(v) = r
    return v
"""


def test_program_abort() -> None:
    """Both handlers discard a failed run, preserving its original payload."""
    loaded = loads(PROGRAM)
    for evaluate in (sample_program, run_program):
        run = evaluate(loaded.qiec, "uses", data={"x": 2.0}, sites={})
        assert run.value == 2.0
        assert run.log_joint == 0.0
        with pytest.raises(ProgramAborted, match="Missing") as caught:
            evaluate(loaded.qiec, "uses", data={"x": 0.0}, sites={})
        assert caught.value.diagnostic.code == "qiec-program-abort"
        assert caught.value.log_joint == -math.inf
    program = loaded.morphism
    assert isinstance(program, CheckedProgram)
    row = torch.zeros(1, 1)
    positive = torch.tensor(2.0, requires_grad=True)
    negative = torch.tensor(-1.0)
    result = program.rsample(row, observations={"x": positive})
    assert torch.autograd.grad(result.sum(), positive)[0] == 1
    with pytest.raises(ProgramAborted, match="Missing"):
        program.rsample(row, observations={"x": negative})
    for value, expected in [(positive, 0.0), (negative, -math.inf), (positive, 0.0)]:
        assert program.log_joint(row, {"x": value}) == expected


def test_terminal_case() -> None:
    """The branch reads a program step and may refuse the run."""
    source = PATTERNS + CASE
    printed = module_to_source(parse(source))
    assert module_to_source(parse(printed)) == printed
    module = loads(printed).qiec
    assert sample_program(module, "uses", data={"x": 2.0}).value == 2.0
    with pytest.raises(ProgramAborted, match="Missing"):
        sample_program(module, "uses", data={"x": 0.0})


def test_pattern_coverage() -> None:
    """A constructor pattern in a program needs the same coverage as in a definition."""
    with pytest.raises(QiecDiagnosticError, match="Missing") as caught:
        loads(PATTERNS + BIND)
    assert caught.value.code == "qiec-coverage"
    source = (
        PATTERNS.replace("    constructor Missing : Answer\n", "").replace(
            "return Missing", "return Ok(0.0)"
        )
        + BIND
    )
    printed = module_to_source(parse(source))
    assert module_to_source(parse(printed)) == printed
    module = loads(printed).qiec
    assert sample_program(module, "uses", data={"x": 2.0}).value == 2.0


def test_abort_after_draw() -> None:
    """Discard earlier scores only on the runs that actually refused."""
    source = PROGRAM.replace(
        "program uses(x : Real) : Row -> Out",
        """program uses : Row -> Out
    let x <- sample Normal(loc=0.0, scale=1.0)
    score point = 1.0""",
    )
    program = loads(source).morphism
    assert isinstance(program, CheckedProgram)
    x = torch.tensor([-2.0, 1.0, 0.0, 3.0], requires_grad=True)
    given = {"x": x}
    log_joint = program.log_joint(torch.zeros(4, 1), given)
    ordinary = torch.distributions.Normal(0.0, 1.0).log_prob(x) + 1.0
    torch.testing.assert_close(log_joint, torch.where(x > 0, ordinary, -torch.inf))
    (gradient,) = torch.autograd.grad(log_joint.sum(), x)
    torch.testing.assert_close(gradient, torch.where(x > 0, -x, 0.0))
