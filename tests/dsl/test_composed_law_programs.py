"""A program draws from a composed law its call lowering cannot build.

A functor's program that observes under `L.law(p)` is lowered by inlining
the call into steps. When the law is an affine image of a law value or a
truncation of one, the compiled runtime has no construction for it: a
transformed law value is a bijector value it cannot bind, and `Truncated`
is a QIEC family with no inline counterpart. Call lowering records why,
and the program builds as its checked computation, carrying that refusal
for a fit on the compiled runtime. Its score is the closed form.
"""

from __future__ import annotations

import math

import pytest
import torch

from quivers.dsl import loads
from quivers.qiec import run_named

_PRELUDE = """\
import std.weights as weights

family Measurement : Type = Real

signature Law
    family Params : Type
    define law(p : Params) : Sampleable[Real] !{}

signature RecordedLaw
    include Law
    define record(p : Params, time : Real) : Real !{score}

object Trial : FinSet 1

module Recorded(L : Law) : RecordedLaw
    export family Params : Type = L.Params
    export define law(p : Params) : Sampleable[Real] !{} =
        L.law(p)
    program clock(p : L.Params, time : Real) : Trial -> Measurement
        let law <- L.law(p)
        observe time <- law [cens=CODE]
        return time
    export define record(p : Params, time : Real) : Real !{score} =
        clock(p, time)

module Exp : Law
    export family Params : Type = Real
    export define law(p : Params) : Sampleable[Real] !{} =
        return Exponential(rate=p)
"""

_SHIFTED = """
module Composed(Base : Law) : Law
    export family Params : Type = {base : Base.Params, delay : Real}
    export define law(p : Params) : Sampleable[Real] !{} =
        let base <- Base.law(p.base)
        return Transformed(base=base, transforms=Affine(loc=p.delay, scale=1.0))

module ComposedExp = Composed(Exp)
module Clocked = Recorded(ComposedExp)

define weighed(p : Clocked.Params, time : Real) : Real * LogWeight !{} =
    handle score with weights.weigh in
        Clocked.record(p, time)

define run() : Real !{} =
    let out <- weighed({base = 2.0, delay = 0.25}, 0.75)
    return weight_value(out[1])
"""

_TRUNCATED = """
module Composed(Base : Law) : Law
    export family Params : Type = {base : Base.Params, start : Real, stop : Real}
    export define law(p : Params) : Sampleable[Real] !{} =
        let base <- Base.law(p.base)
        return Truncated(base=base, low=p.start, high=p.stop)

module ComposedExp = Composed(Exp)
module Clocked = Recorded(ComposedExp)

define weighed(p : Clocked.Params, time : Real) : Real * LogWeight !{} =
    handle score with weights.weigh in
        Clocked.record(p, time)

define run() : Real !{} =
    let out <- weighed({base = 2.0, start = 0.25, stop = 10.0}, 0.75)
    return weight_value(out[1])
"""


def _truncated_survival() -> float:
    """The log survival at 0.75 of Exponential(2) truncated to [0.25, 10].

    Returns
    -------
    float
        The log probability.
    """
    return math.log(math.exp(-1.5) - math.exp(-20.0)) - math.log(
        math.exp(-0.5) - math.exp(-20.0)
    )


@pytest.mark.parametrize(
    ("law", "code", "expected"),
    [
        # Exponential(2) shifted by 0.25 at 0.75: density 2 e^-1, survival e^-1.
        (_SHIFTED, 0, math.log(2.0) - 1.0),
        (_SHIFTED, 1, -1.0),
        (_TRUNCATED, 1, _truncated_survival()),
    ],
    ids=["shifted-exact", "shifted-right-censored", "truncated-right-censored"],
)
def test_a_program_observes_under_a_composed_law_value(
    law: str, code: int, expected: float
) -> None:
    module = loads((_PRELUDE + law).replace("CODE", str(code))).qiec
    assert module is not None
    value = run_named(module, "run", ()).value
    assert isinstance(value, torch.Tensor)
    assert math.isclose(float(value.item()), expected, rel_tol=1e-9, abs_tol=1e-9)
