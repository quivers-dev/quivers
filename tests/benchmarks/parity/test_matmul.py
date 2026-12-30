"""Parity of dense products: a regression whose mean is a QVR ``matmul``.

The program scores 306 coefficients under a standard normal prior and 4096
observed responses under a normal likelihood whose mean is the product of a
4096 x 306 design matrix with the coefficients. The reference computes the
same log joint with ``torch.matmul`` and ``torch.distributions.Normal``.
"""

from __future__ import annotations

import pytest
import torch
from torch.distributions import Normal

from quivers.continuous.programs import MonadicProgram
from tests.benchmarks.parity.harness import (
    Inputs,
    ParityRecorder,
    Tolerance,
    compiled_program,
    real,
)

pytestmark = pytest.mark.perf

ROWS = 4096
COLUMNS = 306
SEED = 4096

SOURCE = f"""
object Row : FinSet {ROWS}
object Column : FinSet {COLUMNS}

program regression(design : Real[Fin Row, Fin Column]) : Row -> Real 1
    let beta : Column <- sample Normal(loc=0.0, scale=1.0)
    let mean = matmul(design, beta)
    observe y : Row <- Normal(loc=mean, scale=0.5)
    return y

export regression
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
    """A design matrix, coefficients, and responses drawn from the model.

    Returns
    -------
    dict[str, torch.Tensor]
        The inputs, in float64.
    """
    generator = torch.Generator().manual_seed(SEED)
    design = torch.randn(ROWS, COLUMNS, generator=generator, dtype=torch.float64)
    beta = torch.randn(COLUMNS, generator=generator, dtype=torch.float64)
    noise = torch.randn(ROWS, generator=generator, dtype=torch.float64)
    return {"design": design, "beta": beta, "y": design @ beta + 0.5 * noise}


def _reference(inputs: Inputs) -> torch.Tensor:
    """The log joint by direct PyTorch calls.

    Parameters
    ----------
    inputs : Inputs
        The design, the coefficients and the responses.

    Returns
    -------
    torch.Tensor
        The log joint, of shape ``(1,)``.
    """
    prior = (
        Normal(real(0.0), real(1.0), validate_args=False).log_prob(inputs["beta"]).sum()
    )
    mean = torch.matmul(inputs["design"], inputs["beta"])
    likelihood = (
        Normal(mean, real(0.5), validate_args=False).log_prob(inputs["y"]).sum()
    )
    return (prior + likelihood).reshape(1)


def test_matmul_regression(program: MonadicProgram, parity: ParityRecorder) -> None:
    run = torch.zeros(1, 1)
    parity.check(
        "matmul_regression_density",
        qvr=lambda inputs: program.log_joint(run, dict(inputs)),
        reference=_reference,
        inputs=_inputs(),
        sizes=f"{ROWS} x {COLUMNS} design, float64",
        tolerance=Tolerance(rtol=1e-10, atol=1e-8),
        differentiate=("design", "beta"),
        gradient_tolerance=Tolerance(rtol=1e-8, atol=1e-8),
    )
