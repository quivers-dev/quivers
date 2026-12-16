"""Parity of simulation-based inference: one SMC-ABC population of simulations.

The throughput of every simulation-based estimator is that of
`Simulator.simulate`: at each of 10^4 particles' latents it draws the
observed sites of the program and computes the summaries from them. The
program is a normal mean, ``mu ~ N(0, 1)`` and 100 observations
``y_i ~ N(mu, 1)``, summarized by their mean and their mean square. The
reference simulates the same population in vectorized PyTorch: one
``torch.randn`` of shape ``(particles, rows)`` and two reductions.

The two draw different random streams, so the value they must agree on is
the distribution of the simulation error: the mean and the standard
deviation, over the particles, of each summary's deviation from its
expectation at the particle's latent (``mu`` and ``mu^2 + 1``). Both are
exact functions of the model, and the tolerance is four standard errors at
10^4 particles.
"""

from __future__ import annotations

import math

import pytest
import torch

from quivers.inference.modes import observed_tensors
from quivers.inference.simulation import Simulator
from quivers.modeling import Model
from tests.benchmarks.parity.harness import Inputs, ParityRecorder, Tolerance

pytestmark = pytest.mark.perf

PARTICLES = 10_000
ROWS = 100
SEED = 10_000

SOURCE = f"""object Row : FinSet {ROWS}
object Out : Real 1
program normal(y : Real[Fin Row]) : Row -> Out
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- Normal(loc=mu, scale=1.0)
    report mean_y = mean(y)
    report square_y = mean(y * y)
    return y
export normal
"""


def _inputs() -> dict[str, torch.Tensor]:
    """The particles' latents and a data set that fixes the layout.

    Returns
    -------
    dict[str, torch.Tensor]
        ``mu`` (particles x 1) and ``y`` (rows), float64.
    """
    generator = torch.Generator().manual_seed(SEED)
    return {
        "mu": torch.randn(PARTICLES, 1, generator=generator, dtype=torch.float64),
        "y": torch.randn(ROWS, generator=generator, dtype=torch.float64),
    }


@pytest.fixture(scope="module")
def inputs() -> dict[str, torch.Tensor]:
    """The case's inputs, drawn once.

    Returns
    -------
    dict[str, torch.Tensor]
        As `_inputs` returns them.
    """
    return _inputs()


@pytest.fixture(scope="module")
def simulator(inputs: dict[str, torch.Tensor]) -> Simulator:
    """The program read as a simulator, compiled and bound once.

    Parameters
    ----------
    inputs : dict[str, torch.Tensor]
        The case's inputs.

    Returns
    -------
    Simulator
        The simulator of the program's summaries.
    """
    bound = Model(SOURCE).bind({"y": inputs["y"]})
    return Simulator(
        bound.require_tensor_program(),
        bound.input,
        observed_tensors(bound.tensor_data()),
        ("mean_y", "square_y"),
    )


def _error_moments(summaries: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    """The mean and standard deviation of each summary's simulation error.

    Parameters
    ----------
    summaries : torch.Tensor
        ``(particles, 2)``: the mean and the mean square of each simulation.
    mu : torch.Tensor
        ``(particles, 1)``: each particle's latent.

    Returns
    -------
    torch.Tensor
        ``(2, 2)``: per summary, the error's mean and standard deviation.
    """
    expected = torch.cat([mu, mu * mu + 1.0], dim=1)
    error = summaries - expected
    return torch.stack([error.mean(dim=0), error.std(dim=0)], dim=1)


def _reference(inputs: Inputs) -> torch.Tensor:
    """Simulate every particle's data set at once and summarize it.

    Parameters
    ----------
    inputs : Inputs
        ``mu``.

    Returns
    -------
    torch.Tensor
        The error moments of the simulated summaries.
    """
    mu = inputs["mu"]
    y = mu + torch.randn(PARTICLES, ROWS, dtype=torch.float64)
    summaries = torch.stack([y.mean(dim=1), (y * y).mean(dim=1)], dim=1)
    return _error_moments(summaries, mu)


def test_smc_abc_population_simulation(
    simulator: Simulator, inputs: dict[str, torch.Tensor], parity: ParityRecorder
) -> None:
    # The error of the mean square at mu is 2 mu e + (mean(e^2) - 1), of
    # variance (4 mu^2 + 2) / ROWS, so 6 / ROWS over mu ~ N(0, 1), with
    # fourth moment 3 E[(4 mu^2 + 2)^2] / ROWS^2 = 204 / ROWS^2. The standard
    # error of its mean over the particles is sqrt(6 / ROWS / PARTICLES) and
    # that of its standard deviation sqrt(168) / ROWS / sqrt(PARTICLES) /
    # (2 sqrt(6 / ROWS)), the larger of the case's four; the mean's own errors
    # are smaller. Two independent runs differ by sqrt(2) of a run's error, and
    # the tolerance is four of those.
    largest = (
        math.sqrt(168.0) / ROWS / math.sqrt(PARTICLES) / (2.0 * math.sqrt(6.0 / ROWS))
    )
    parity.check(
        "smc_abc_population_simulation",
        qvr=lambda values: _error_moments(
            simulator.simulate(values["mu"])[0], values["mu"]
        ),
        reference=_reference,
        inputs=inputs,
        sizes=f"{PARTICLES} particles, {ROWS} rows, two summaries, float64",
        tolerance=Tolerance(rtol=0.0, atol=4.0 * math.sqrt(2.0) * largest),
        varying=("mu",),
        seed=SEED,
    )
