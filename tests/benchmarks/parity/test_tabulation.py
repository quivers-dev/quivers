"""Parity of tabulations: a tapered multichannel signal written as a ``for`` table.

The program tabulates ``for k : Fin K, c : Fin C, n : Fin N. x[c, n] *
tapers[k, n]`` over 5 tapers, 64 channels, and 1000 samples, 3.2 x 10^5
entries, and scores the table's mean power under a normal. The reference
forms the same table by broadcasting. Values agree to 1e-10 relative and
gradients to 1e-8: the table is a product of two float64 entries and its
power a sum of squares.
"""

from __future__ import annotations

import pytest
import torch
from torch.distributions import HalfNormal, Normal

from quivers.continuous.programs import MonadicProgram
from tests.benchmarks.parity.harness import (
    Inputs,
    ParityRecorder,
    Tolerance,
    compiled_program,
)

pytestmark = pytest.mark.perf

TAPERS = 5
CHANNELS = 64
SAMPLES = 1000
SEED = 64

SOURCE = f"""
object K : FinSet {TAPERS}
object C : FinSet {CHANNELS}
object N : FinSet {SAMPLES}
object One : FinSet 1

program density(x : Real[Fin C, Fin N], tapers : Real[Fin K, Fin N]) : One -> Real 1
    let s <- sample HalfNormal(scale=1.0)
    let t = for k : Fin K, c : Fin C, n : Fin N. x[c, n] * tapers[k, n]
    let m = mean(mean(mean(t * t)))
    observe w : One <- Normal(loc=m, scale=s)
    return w

export density
"""


@pytest.fixture(scope="module")
def program() -> MonadicProgram:
    """The program, compiled once.

    Returns
    -------
    MonadicProgram
        The compiled program.
    """
    return compiled_program(SOURCE)


def _inputs() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(SEED)
    return {
        "x": torch.randn(CHANNELS, SAMPLES, generator=generator, dtype=torch.float64),
        "tapers": torch.rand(TAPERS, SAMPLES, generator=generator, dtype=torch.float64),
        "s": torch.tensor(0.8, dtype=torch.float64),
        "w": torch.randn(1, generator=generator, dtype=torch.float64),
    }


def _reference(inputs: Inputs) -> torch.Tensor:
    table = inputs["x"][None, :, :] * inputs["tapers"][:, None, :]
    mean = (table * table).mean()
    prior = HalfNormal(
        torch.tensor(1.0, dtype=torch.float64), validate_args=False
    ).log_prob(inputs["s"])
    observed = Normal(mean, inputs["s"], validate_args=False).log_prob(inputs["w"])
    return (prior + observed.sum()).reshape(1)


def test_tapered_table(program: MonadicProgram, parity: ParityRecorder) -> None:
    run = torch.zeros(1, 1)
    parity.check(
        "tapered_table",
        qvr=lambda values: program.log_joint(run, dict(values)),
        reference=_reference,
        inputs=_inputs(),
        sizes=f"{TAPERS} x {CHANNELS} x {SAMPLES} table, float64",
        tolerance=Tolerance(rtol=1e-10, atol=1e-10),
        differentiate=("x", "tapers", "s"),
        gradient_tolerance=Tolerance(rtol=1e-8, atol=1e-8),
    )
