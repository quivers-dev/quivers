"""An integer read as a real takes the precision of the run.

``real(n)`` and the complex builtins convert an integer or a truth value to
a floating number. The compiled runtime converts it at the working
precision of the run, so a double-precision run agrees with the reference
machine to double precision whatever torch's default dtype is.
"""

from __future__ import annotations

import pytest
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads

_SOURCE = """\
object Row : FinSet 1

family Measurement : Type = Real

export program fit(n : Int) : Row -> Measurement
    let mean = MEAN
    observe y <- Normal(loc=mean, scale=1.0)
    return y
"""


@pytest.mark.parametrize(
    "mean",
    [
        "0.3 * real(n)",
        "real(n) / 10.0",
        "0.3 * real(n == 3)",
        "0.3 * abs(cis(real(n)))",
        "sin(real(n))",
    ],
)
def test_a_double_precision_run_reads_an_integer_in_double_precision(
    mean: str,
) -> None:
    assert torch.get_default_dtype() == torch.float32
    source = _SOURCE.replace("MEAN", mean)
    reference = loads(source).run("fit", data={"n": 3, "y": 0.5}, seed=0)
    observations = {
        "n": torch.tensor(3),
        "y": torch.tensor([0.5], dtype=torch.float64),
    }
    program = loads(source).morphism
    assert type(program) is MonadicProgram
    assert reference.log_joint is not None
    joint = program.log_joint(torch.zeros(1, dtype=torch.long), observations)
    assert joint.dtype == torch.float64
    assert float(joint) == pytest.approx(float(reference.log_joint), abs=1e-14)
