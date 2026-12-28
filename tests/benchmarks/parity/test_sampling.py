"""Parity of sampling: forward runs of a program, one at a time and many at once.

A forward run draws every site the values given do not fix. The cases run
one regression program, three coefficients and a half-normal noise scale
over a design, forward:

- ``regression_forward_one_run``: one run, ``MonadicProgram.rsample`` at
  twenty rows, against the three draws a PyTorch user writes. The
  reference consumes the random stream in the program's order, so at one
  seed the two agree value for value.
- ``regression_forward_sample_shape``: ``rsample`` with a sample shape of
  ``4096`` at twenty rows, against the same draws made ``4096`` at a time.
- ``regression_forward_runs_realistic``: `quivers.inference.forward_runs`
  at ``4096`` runs over 306 rows with every site's value, against the
  vectorized draws.

The many-run cases draw the same distribution through different random
streams, so they agree on moments of the draws: the mean and standard
deviation of the coefficients and of the standardized residuals, within
five standard errors.
"""

from __future__ import annotations

import math

import pytest
import torch
from torch.distributions import HalfNormal, Normal

from quivers.continuous.programs import MonadicProgram
from quivers.inference import forward_runs
from tests.benchmarks.parity.harness import (
    Inputs,
    ParityRecorder,
    Tolerance,
    compiled_program,
)

pytestmark = pytest.mark.perf

COLUMNS = 3
SMALL_ROWS = 20
REALISTIC_ROWS = 306
DRAWS = 4096
SEED = 4096

_RUN = torch.zeros(1, 1)


def _source(rows: int) -> str:
    """The regression at a number of rows.

    Parameters
    ----------
    rows : int
        The rows of the design.

    Returns
    -------
    str
        The QVR module.
    """
    return f"""
object Row : FinSet {rows}
object Column : FinSet {COLUMNS}

program regression(design : Real[Fin Row, Fin Column]) : Row -> Real 1
    let beta : Column <- sample Normal(loc=0.0, scale=1.0)
    let sigma <- sample HalfNormal(scale=1.0)
    let mean = matmul(design, beta)
    observe y : Row <- Normal(loc=mean, scale=sigma)
    return y

export regression
"""


def _responses(value: torch.Tensor | dict[str, torch.Tensor] | None) -> torch.Tensor:
    """A draw that is a tensor.

    Parameters
    ----------
    value : torch.Tensor or dict[str, torch.Tensor] or None
        A program's or a distribution's draw.

    Returns
    -------
    torch.Tensor
        The draw.

    Raises
    ------
    TypeError
        If the draw is not a tensor.
    """
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"expected a tensor draw, got {type(value).__name__}")
    return value


def _design(rows: int) -> dict[str, torch.Tensor]:
    """A design of a number of rows.

    Parameters
    ----------
    rows : int
        The rows.

    Returns
    -------
    dict[str, torch.Tensor]
        ``design``, ``(rows, COLUMNS)``.
    """
    generator = torch.Generator().manual_seed(rows)
    return {
        "design": torch.randn(
            rows, COLUMNS, generator=generator, dtype=torch.get_default_dtype()
        )
    }


@pytest.fixture(scope="module")
def small() -> MonadicProgram:
    """The regression at twenty rows, compiled once.

    Returns
    -------
    MonadicProgram
        The program.
    """
    return compiled_program(_source(SMALL_ROWS))


@pytest.fixture(scope="module")
def realistic() -> MonadicProgram:
    """The regression at 306 rows, compiled once.

    Returns
    -------
    MonadicProgram
        The program.
    """
    return compiled_program(_source(REALISTIC_ROWS))


def _one_run_reference(inputs: Inputs) -> torch.Tensor:
    """One forward run by direct PyTorch draws, in the program's order.

    Parameters
    ----------
    inputs : Inputs
        ``design``.

    Returns
    -------
    torch.Tensor
        The responses, ``(1, rows)``.
    """
    design = inputs["design"]
    beta = Normal(0.0, 1.0, validate_args=False).rsample(torch.Size((COLUMNS,)))
    sigma = HalfNormal(1.0, validate_args=False).rsample()
    return Normal(design @ beta, sigma, validate_args=False).rsample().unsqueeze(0)


def test_regression_forward_one_run(
    small: MonadicProgram, parity: ParityRecorder
) -> None:
    parity.check(
        "regression_forward_one_run",
        qvr=lambda inputs: _responses(
            small.rsample(_RUN, observations=dict(inputs))
        ).reshape(1, SMALL_ROWS),
        reference=_one_run_reference,
        inputs=_design(SMALL_ROWS),
        sizes=f"{COLUMNS} coefficients, {SMALL_ROWS} rows, one run",
        tolerance=Tolerance(rtol=1e-6, atol=1e-6),
        varying=(),
        seed=SEED,
    )


def _moments(
    design: torch.Tensor, beta: torch.Tensor, sigma: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """Moments of many draws that the regression fixes.

    Parameters
    ----------
    design : torch.Tensor
        ``(rows, COLUMNS)``.
    beta : torch.Tensor
        ``(draws, COLUMNS)``.
    sigma : torch.Tensor
        ``(draws,)``.
    y : torch.Tensor
        ``(draws, rows)``.

    Returns
    -------
    torch.Tensor
        The coefficients' mean and standard deviation, and those of the
        residuals standardized by each draw's noise scale; each ``0`` and
        ``1`` in expectation.
    """
    residual = (y - beta @ design.T) / sigma.unsqueeze(-1)
    return torch.stack(
        [beta.mean(), beta.std(), residual.mean(), residual.std()]
    ).reshape(4)


def _moment_tolerance(draws: int) -> Tolerance:
    """Five standard errors of the moments at a number of draws.

    The coefficients' moments are the coarser of the two pairs: the mean of
    ``draws * COLUMNS`` standard normals has standard error
    ``1 / sqrt(draws * COLUMNS)`` and their standard deviation
    ``1 / sqrt(2 * draws * COLUMNS)``; the two sides are independent, so
    their difference has ``sqrt(2)`` of that.

    Parameters
    ----------
    draws : int
        The draws.

    Returns
    -------
    Tolerance
        The tolerance.
    """
    return Tolerance(rtol=0.0, atol=5.0 * math.sqrt(2.0 / (draws * COLUMNS)))


def _many_reference(inputs: Inputs) -> torch.Tensor:
    """``DRAWS`` forward runs by vectorized PyTorch draws.

    Parameters
    ----------
    inputs : Inputs
        ``design``.

    Returns
    -------
    torch.Tensor
        The moments of the draws.
    """
    design = inputs["design"]
    beta = Normal(0.0, 1.0, validate_args=False).rsample(torch.Size((DRAWS, COLUMNS)))
    sigma = _responses(
        HalfNormal(1.0, validate_args=False).rsample(torch.Size((DRAWS,)))
    )
    y = Normal(beta @ design.T, sigma.unsqueeze(-1), validate_args=False).rsample()
    return _moments(design, beta, sigma, y)


def test_regression_forward_sample_shape(
    small: MonadicProgram, parity: ParityRecorder
) -> None:
    design = _design(SMALL_ROWS)

    def qvr(inputs: Inputs) -> torch.Tensor:
        """The moments of ``DRAWS`` runs drawn by a sample shape.

        Parameters
        ----------
        inputs : Inputs
            ``design``.

        Returns
        -------
        torch.Tensor
            The moments.
        """
        y = _responses(
            small.rsample(
                _RUN, sample_shape=torch.Size([DRAWS]), observations=dict(inputs)
            )
        ).reshape(DRAWS, SMALL_ROWS)
        # The responses alone fix the residual moments only with the
        # coefficients; their mean and spread over the draws stand in.
        mean = y.mean(dim=1)
        return torch.stack([mean.mean(), mean.std(), y.mean(), y.std()]).reshape(4)

    def reference(inputs: Inputs) -> torch.Tensor:
        """The same statistics of vectorized draws.

        Parameters
        ----------
        inputs : Inputs
            ``design``.

        Returns
        -------
        torch.Tensor
            The statistics.
        """
        design = inputs["design"]
        beta = Normal(0.0, 1.0, validate_args=False).rsample(
            torch.Size((DRAWS, COLUMNS))
        )
        sigma = _responses(
            HalfNormal(1.0, validate_args=False).rsample(torch.Size((DRAWS,)))
        )
        y = Normal(beta @ design.T, sigma.unsqueeze(-1), validate_args=False).rsample()
        mean = y.mean(dim=1)
        return torch.stack([mean.mean(), mean.std(), y.mean(), y.std()]).reshape(4)

    # The response's mean over a draw has variance |mean(design)|^2 plus
    # sigma^2 / rows, bounded by the design's squared row norm plus one;
    # five standard errors of the four statistics at that spread.
    spread = float((design["design"] ** 2).sum(dim=1).max()) + 1.0
    parity.check(
        "regression_forward_sample_shape",
        qvr=qvr,
        reference=reference,
        inputs=design,
        sizes=f"{DRAWS} draws, {COLUMNS} coefficients, {SMALL_ROWS} rows",
        tolerance=Tolerance(rtol=0.0, atol=5.0 * math.sqrt(2.0 * 3.0 * spread / DRAWS)),
        varying=(),
        seed=SEED,
    )


def test_regression_forward_runs_realistic(
    realistic: MonadicProgram, parity: ParityRecorder
) -> None:
    def qvr(inputs: Inputs) -> torch.Tensor:
        """The moments of ``DRAWS`` runs and every site's value.

        Parameters
        ----------
        inputs : Inputs
            ``design``.

        Returns
        -------
        torch.Tensor
            The moments.
        """
        ran = forward_runs(realistic, _RUN, dict(inputs), repeats=DRAWS)
        return _moments(
            inputs["design"],
            ran.sites["beta"].reshape(DRAWS, COLUMNS),
            ran.sites["sigma"].reshape(DRAWS),
            ran.sites["y"].reshape(DRAWS, REALISTIC_ROWS),
        )

    parity.check(
        "regression_forward_runs_realistic",
        qvr=qvr,
        reference=_many_reference,
        inputs=_design(REALISTIC_ROWS),
        sizes=f"{DRAWS} runs, {COLUMNS} coefficients, {REALISTIC_ROWS} rows",
        tolerance=_moment_tolerance(DRAWS),
        varying=(),
        seed=SEED,
    )
