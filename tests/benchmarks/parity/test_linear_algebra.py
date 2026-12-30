"""Parity of dense linear algebra: a multivariate normal factored in QVR by ``cholesky``.

The program factors a 306 x 306 covariance (the channel count of a whole-head
MEG array) with ``cholesky`` and scores a mean and 200 observed rows under the
factored multivariate normal. The reference is the same computation written
with ``torch.linalg.cholesky`` and ``torch.distributions.MultivariateNormal``.
"""

from __future__ import annotations

import pytest
import torch
from torch.distributions import MultivariateNormal

from quivers.continuous.programs import MonadicProgram
from tests.benchmarks.parity.harness import (
    Inputs,
    ParityRecorder,
    Tolerance,
    compiled_program,
)

pytestmark = pytest.mark.perf

CHANNELS = 306
ROWS = 200
SEED = 306

SOURCE = f"""
object Channel : FinSet {CHANNELS}
object Row : FinSet {ROWS}
object One : FinSet 1

program density(covariance : Real[Fin Channel, Fin Channel], center : Real[Fin Channel]) : One -> Real 1
    let lower = cholesky(covariance)
    let mu <- sample MultivariateNormal(loc=center, scale_tril=lower)
    observe y : Row <- MultivariateNormal(loc=mu, scale_tril=lower) [over=Channel]
    return mu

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
    """A well-conditioned covariance, a center, a mean and the observed rows.

    Returns
    -------
    dict[str, torch.Tensor]
        The inputs, in float64.
    """
    generator = torch.Generator().manual_seed(SEED)
    square = torch.randn(CHANNELS, CHANNELS, generator=generator, dtype=torch.float64)
    covariance = square @ square.T / CHANNELS + torch.eye(CHANNELS, dtype=torch.float64)
    return {
        "covariance": covariance,
        "center": torch.zeros(CHANNELS, dtype=torch.float64),
        "mu": torch.randn(CHANNELS, generator=generator, dtype=torch.float64),
        "y": torch.randn(ROWS, CHANNELS, generator=generator, dtype=torch.float64),
    }


def _reference(inputs: Inputs) -> torch.Tensor:
    """The log joint by direct PyTorch calls.

    Parameters
    ----------
    inputs : Inputs
        The covariance, the center, the mean and the rows.

    Returns
    -------
    torch.Tensor
        The log joint, of shape ``(1,)``.
    """
    lower = torch.linalg.cholesky(inputs["covariance"])
    prior = MultivariateNormal(inputs["center"], scale_tril=lower, validate_args=False)
    likelihood = MultivariateNormal(inputs["mu"], scale_tril=lower, validate_args=False)
    return (
        prior.log_prob(inputs["mu"]) + likelihood.log_prob(inputs["y"]).sum()
    ).reshape(1)


def test_cholesky_factored_density(
    program: MonadicProgram, parity: ParityRecorder
) -> None:
    run = torch.zeros(1, 1)
    parity.check(
        "mvn_cholesky_density",
        qvr=lambda inputs: program.log_joint(run, dict(inputs)),
        reference=_reference,
        inputs=_inputs(),
        sizes=f"{CHANNELS} channels, {ROWS} rows, float64",
        tolerance=Tolerance(rtol=1e-10, atol=1e-8),
        differentiate=("covariance", "mu"),
        gradient_tolerance=Tolerance(rtol=1e-8, atol=1e-8),
    )
