"""Use the same finite outward mixture for a Boolean latent and pure bindings."""

from __future__ import annotations

import math

import pytest
import torch

from quivers import Program
from quivers.continuous.tensor_backend import TensorBackend
from quivers.dsl import loads
from quivers.qiec.distributions import ReferenceBackend
from quivers.qiec.execution import ExecutionTraceRecorder
from quivers.qiec.program_runtime import run_program

_SOURCE = """object One : FinSet 1
object Values : Real 1

program bit(p : Real, shift : Real) : One -> Values
    marginalize branch <- Bernoulli(probs=p)
        let base = select(branch, 2.0, -1.0)
        let loc = base + shift
        let y <- sample Normal(loc=loc, scale=0.5)
    return y
export bit
"""


def _gaussian(y: float, loc: float) -> float:
    return math.exp(-2 * (y - loc) ** 2) / math.sqrt(math.pi / 2)


@pytest.mark.parametrize("p", [0.0, 0.25, 1.0])
def test_boolean_kernel_with_once_only_pure_bindings(p: float) -> None:
    source = loads(_SOURCE)
    assert isinstance(source, Program) and source.qiec is not None
    module = source.qiec
    low, high = (_gaussian(0.4, mean + 0.25) for mean in (-1.0, 2.0))
    density = (1 - p) * low + p * high
    weights = torch.tensor(p, dtype=torch.float64, requires_grad=True)
    shift = torch.tensor(0.25, dtype=torch.float64, requires_grad=True)
    native = run_program(
        module,
        "bit",
        data={"p": weights, "shift": shift},
        sites={"y": 0.4},
        distributions=TensorBackend(),
    )
    trace = ExecutionTraceRecorder()
    reference = run_program(
        module,
        "bit",
        data={"p": p, "shift": 0.25},
        sites={"y": 0.4},
        observer=trace,
        distributions=ReferenceBackend(),
    )
    assert float(native.log_joint.detach()) == pytest.approx(
        math.log(density), abs=2e-13
    )
    assert float(reference.log_joint) == pytest.approx(math.log(density), abs=2e-13)
    dp, dshift = torch.autograd.grad(native.log_joint, (weights, shift))
    assert dp.item() == pytest.approx((high - low) / density, rel=1e-12)
    assert dshift.item() == pytest.approx(
        4 * ((1 - p) * low * 1.15 + p * high * (-1.85)) / density, abs=1e-12
    )
    (entry,) = module.entries
    requests = [
        event.detail["address"]
        for event in trace.events
        if event.event == "operation.requested"
        and event.detail["instance"] == str(entry.random_instance)
    ]
    (address,) = requests
    assert address[1:] == ((("call", "bit#1"),), ())


def test_bernoulli_logit_retains_the_rare_component() -> None:
    source_text = _SOURCE.replace("probs=p", "logits=p").replace(
        "select(branch, 2.0, -1.0)", "select(branch, 10.0, 0.0)"
    )
    source = loads(source_text)
    assert isinstance(source, Program) and source.qiec is not None
    result = run_program(
        source.qiec,
        "bit",
        data={"p": 50.0, "shift": 0.0},
        sites={"y": 0.0},
        distributions=ReferenceBackend(),
    )
    # The common component contributes exp(-200), while the rare one
    # contributes exp(-50). Subtracting a rounded sigmoid from 1 loses it.
    expected = math.log(_gaussian(0.0, 0.0)) - 50 - math.log1p(math.exp(-50))
    assert float(result.log_joint) == pytest.approx(expected, abs=1e-13)
