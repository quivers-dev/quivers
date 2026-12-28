"""A program draws from a law its caller passes as a value parameter.

A program parameter of type `Sampleable[Real]` is a value, not a family,
so a draw that names it, directly or through a let that rebinds it, has
no family for the compiler to lower to. The program is compiled as its
checked computation, as a program that calls a computation is, and the
score is the exponential density or survival at the recorded time.
"""

from __future__ import annotations

import math

import pytest
import torch

from quivers.dsl import loads
from quivers.qiec import run_named

_DIRECT = """\
    observe time <- law [cens=code]
"""

_REBOUND = """\
    let recorded_law = law
    observe time <- recorded_law [cens=code]
"""

_SOURCE = """\
import std.weights as weights

object Trial : FinSet 1

family Measurement : Type = Real

program recorded(law : Sampleable[Real], time : Real, code : Int) : Trial -> Measurement
{body}    return time

define run_weighed(time : Real, code : Int) : Real * LogWeight !{{}} =
    handle score with weights.weigh in
        recorded(Exponential(rate=2.0), time, code)

define run(time : Real, code : Int) : Real !{{}} =
    let out <- run_weighed(time, code)
    return weight_value(out[1])
"""


@pytest.mark.parametrize("body", [_DIRECT, _REBOUND], ids=["direct", "rebound"])
@pytest.mark.parametrize(
    ("code", "expected"),
    [
        # Rate 2 at time 0.5: log density log 2 - 1, log survival -1.
        (0, math.log(2.0) - 1.0),
        (1, -1.0),
    ],
    ids=["exact", "right-censored"],
)
def test_a_program_observes_under_a_law_parameter(
    body: str, code: int, expected: float
) -> None:
    module = loads(_SOURCE.format(body=body)).qiec
    assert module is not None
    value = run_named(module, "run", (0.5, code)).value
    assert isinstance(value, torch.Tensor)
    assert math.isclose(float(value.item()), expected, rel_tol=1e-6, abs_tol=1e-9)
