"""Close the score row introduced when an ordinary checked draw is scored."""

from math import log

import pytest
import torch

from quivers.dsl import loads
from quivers.effects import CheckedProgram, observation_scoring
from quivers.inference import trace
from quivers.qiec import RANDOM


_SOURCE = """object One : FinSet 1
object Output : Real 1
instance random : Random

define maybe_draw(p : Real) : Real !{random} =
    if p > 0.0 then
        let x <- perform random.sample[Bool](site("x"), Bernoulli(probs=p))
        return real(x)
    else
        return 0.0

program trial(p : Real) : One -> Output
    let result <- maybe_draw(p)
    return result
export trial
"""


@pytest.mark.parametrize("choice", (False, True))
def test_draw_only_checked_program_installs_the_introduced_score(choice):
    program = loads(_SOURCE).morphism
    assert isinstance(program, CheckedProgram)
    entry = next(
        computation
        for computation in program.module.computations
        if computation.id == program.entry.computation
    )
    assert tuple(row.effect for row in entry.type.effects.entries) == (RANDOM,)
    inputs = torch.zeros(1, 1, dtype=torch.float64)
    p = torch.tensor([0.25], dtype=torch.float64, requires_grad=True)
    values = {"p": p, "x": torch.tensor([choice])}
    expected = log(0.25 if choice else 0.75)
    derivative = 4.0 if choice else -4.0 / 3.0

    recorded = trace(program, inputs, values)
    assert tuple(recorded.sites) == ("x",)
    assert recorded.output.item() == float(choice)
    assert recorded.log_joint.item() == pytest.approx(expected)
    joint = program.log_joint(inputs, values)
    assert joint.item() == pytest.approx(expected)
    assert torch.autograd.grad(joint.sum(), p)[0].item() == pytest.approx(derivative)
    with observation_scoring(False):
        assert program.log_joint(inputs, values).item() == pytest.approx(expected)


def test_checked_forward_and_inactive_branch_use_the_same_row_closure():
    program = loads(_SOURCE).morphism
    assert isinstance(program, CheckedProgram)
    inputs = torch.zeros(1, 1, dtype=torch.float64)
    reached = trace(program, inputs, {"p": torch.ones(1, dtype=torch.float64)})
    assert tuple(reached.sites) == ("x",)
    assert reached.output.item() == 1.0
    assert reached.log_joint.item() == 0.0
    inactive = trace(program, inputs, {"p": torch.zeros(1, dtype=torch.float64)})
    assert not inactive.sites
    assert inactive.output.item() == 0.0
    assert (
        program.log_joint(inputs, {"p": torch.zeros(1, dtype=torch.float64)}).item()
        == 0.0
    )
