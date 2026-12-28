"""Laws constructed from one parameter per clock (#732)."""

import math

import pytest
import torch

from quivers.continuous.declared_laws import DeclaredTorchDistribution
from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.effects.checked_program import CheckedProgram
from quivers.modeling import Model


RACE = """import std.weights as Weights

define plate[n : Nat](rates : Real[Fin n]) : Sampleable[Real] !{} =
    return Exponential(rate=rates)

family Measurement : Type = Real

program race[Clock : Nat](rates : Real[Fin Clock], time : Real[Fin Clock], code : Int[Fin Clock]) : Clock -> Measurement
    let law <- plate[Clock](rates)
    observe time : Clock <- law [cens=code]
    return time

define weighed(rates : Real[Fin 2], time : Real[Fin 2], code : Int[Fin 2]) : Real[Fin 2] * LogWeight !{} =
    handle score with Weights.weigh in
        race[2](rates, time, code)

define check() : Bool !{} =
    let run <- weighed([3.0, 2.0], [0.7, 0.7], [0, 1])
    let expected = log(3.0) - 2.1 - 1.4
    return abs(weight_value(run[1]) - expected) < 1e-12
"""


def test_direct_return_records_the_batch_before_lowering_callers():
    assert loads(RACE).run("check").value


@pytest.mark.parametrize("target", ["law", "plate[Clock](rates)"])
def test_refuse_observation_over_a_different_axis(target):
    source = (
        RACE.split("define weighed")[0]
        .replace("program race", "object Other : FinSet 3\n\nprogram race")
        .replace(
            "time : Real[Fin Clock], code : Int[Fin Clock]",
            "time : Real[Fin 3], code : Int[Fin 3]",
        )
        .replace("time : Clock <- law", f"time : Other <- {target}")
    )
    if target != "law":
        source = source.replace("    let law <- plate[Clock](rates)\n", "")
    with pytest.raises(QiecDiagnosticError, match="not the step's batch axes Other"):
        loads(source)


PLATED = """import std.weights as Weights

signature PlatedLatency
    family Params : Type
    define plate[n : Nat](p : Params[Fin n]) : (Sampleable[Real])[Fin n] !{}

module Clocks : PlatedLatency
    record Rate {rate : Real}
    export family Params : Type = Rate
    export define plate[n : Nat](p : Params[Fin n]) : (Sampleable[Real])[Fin n] !{} =
        let rates = for i : Fin n. p[i].rate
        return Exponential(rate=rates)
"""

RACES = """family Measurement : Type = Real

module Races(Law : PlatedLatency)
    program race[Clock : Nat](p : Law.Params[Fin Clock], time : Real[Fin Clock], code : Int[Fin Clock]) : Clock -> Measurement
        observe time : Clock <- Law.plate[Clock](p) [cens=code]
        return time
    export race
    export define run[Clock : Nat](p : Law.Params[Fin Clock], time : Real[Fin Clock], code : Int[Fin Clock]) : Real[Fin Clock] * LogWeight !{} =
        handle score with Weights.weigh in
            race[Clock](p, time, code)

module Series = Races(Clocks)

define check() : Bool !{} =
    let r : Clocks.Params[Fin 2] = [{rate=3.0}, {rate=2.0}]
    let result <- Series.run[2](r, [0.7, 0.7], [0, 1])
    return abs(weight_value(result[1]) - (log(3.0)-3.5)) < 1e-12
"""

DECLARED = """
instance random : Random

distribution Wait(rate : Real) [rate=positive] : Real
    define log_density(y : Real) : Real !{} =
        return log(rate)-rate*y
    define sample() : Real !{random} =
        let e <- perform random.sample[Real](site("e"), Exponential(rate=rate))
        return e
"""


def _race(source, declared):
    if declared:
        return (
            source.replace(
                "signature PlatedLatency", DECLARED + "\nsignature PlatedLatency"
            )
            .replace("return Exponential(rate=rates)", "return Wait(rate=rates)")
            .replace(" [cens=code]", "")
            .replace("log(3.0)-3.5", "log(6.0)-3.5")
        )
    return source


@pytest.mark.parametrize("declared", [False, True])
def test_functor_takes_a_family_of_laws_over_records(declared):
    program = loads(_race(PLATED + "\n" + RACES, declared))
    assert program.run("check").value


PROGRAM = """
object Row : FinSet 2
object Values : Real 1
program raced(rates : Real[Fin Row], code : Int[Fin Row]) : Row -> Values
    let p = for i : Fin Row. {rate=rates[i]}
    let law <- Clocks.plate[2](p)
    observe time : Row <- law [cens=code]
    return time
export raced
"""


@pytest.mark.parametrize("declared", [False, True])
@pytest.mark.parametrize("direct", [False, True])
def test_one_batched_density_with_separate_rate_gradients(
    monkeypatch, declared, direct
):
    source = _race(PLATED + PROGRAM, declared)
    if direct:
        source = source.replace("    let law <- Clocks.plate[2](p)\n", "").replace(
            "<- law", "<- Clocks.plate[2](p)"
        )
    n = 400 if direct else 2
    source = source.replace("FinSet 2", f"FinSet {n}").replace(
        "Clocks.plate[2]", f"Clocks.plate[{n}]"
    )
    program = loads(source).morphism
    assert isinstance(program, MonadicProgram)
    assert not isinstance(program, CheckedProgram)
    rates = torch.tensor([3.0, 2.0] * (n // 2), requires_grad=True, dtype=torch.float64)
    times = torch.full((n,), 0.7, dtype=torch.float64)
    model = Model(source).bind(
        {"rates": rates, "time": times, "code": torch.arange(n) % 2}
    )
    family = DeclaredTorchDistribution if declared else torch.distributions.Exponential
    density = family.log_prob
    calls = []

    def count(law, value):
        calls.append((tuple(law.batch_shape), tuple(value.shape)))
        return density(law, value)

    monkeypatch.setattr(family, "log_prob", count)
    joint = model.trace({}).log_joint
    assert calls == [((n,), (n,))]
    assert joint is not None
    assert joint.item() == pytest.approx(
        (math.log(6 if declared else 3) - 3.5) * (n // 2), abs=1e-12
    )
    (gradient,) = torch.autograd.grad(joint.sum(), rates)
    expected = rates.new_tensor(
        [1 / 3 - 0.7, (0.5 if declared else 0) - 0.7] * (n // 2)
    )
    torch.testing.assert_close(gradient, expected, rtol=0, atol=1e-12)
