"""Parity of the functions inference calls in its inner loops.

- ``*_potential``: one evaluation of the unconstrained, Jacobian-corrected
  log joint and its gradient (``PotentialFn.value_and_grad``), the call HMC
  and NUTS make once per leapfrog step, against the same density written in
  PyTorch over a flat position and differentiated by ``torch.autograd``. A
  positive latent is unconstrained by ``exp``, whose log Jacobian is the
  unconstrained coordinate.
- ``eight_schools_leapfrog``: a trajectory of ten leapfrog steps of the HMC
  integrator, against the same integrator over the hand-written potential.
- ``*_svi_step``: one step of stochastic variational inference with a
  mean-field normal guide and Adam (``SVI.step``): a draw from the guide, the
  single-particle ELBO, its gradient and the optimizer update, against the
  same step written in PyTorch. Both draw the guide's noise from the global
  generator in the same order, so the agreement check (seeded) compares the
  losses exactly.

Sizes: the eight-schools hierarchy (ten coordinates), a three-coefficient
regression on twenty rows, and a 306-coefficient regression on 4096 rows.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest
import torch
from torch.distributions import HalfNormal, Normal

from quivers.continuous.programs import MonadicProgram
from quivers.inference import ELBO, SVI, AutoNormalGuide
from quivers.inference.mcmc.hmc import _leapfrog, _MassMatrix
from quivers.inference.mcmc.kernel import PotentialFn
from quivers.inference.modes import program_potential
from tests.benchmarks.parity.harness import (
    Inputs,
    ParityRecorder,
    Tolerance,
    compiled_program,
    real,
)
from tests.benchmarks.parity.test_small_programs import (
    SCHOOLS,
    schools_data,
    schools_log_joint,
)

pytestmark = pytest.mark.perf

_VALUES = Tolerance(rtol=1e-10, atol=1e-10)
_RUN = torch.zeros(1, 1)

LEAPFROG_STEPS = 10
STEP_SIZE = 0.05
LEARNING_RATE = 0.01
INIT_SCALE = 0.1


def _regression_source(rows: int, columns: int) -> str:
    """A normal regression with a half-normal noise scale.

    Parameters
    ----------
    rows : int
        The observed rows.
    columns : int
        The coefficients.

    Returns
    -------
    str
        The QVR source.
    """
    return f"""
object Row : FinSet {rows}
object Column : FinSet {columns}

program regression(design : Real[Fin Row, Fin Column]) : Row -> Real 1
    let beta : Column <- sample Normal(loc=0.0, scale=1.0)
    let sigma <- sample HalfNormal(scale=1.0)
    let mean = matmul(design, beta)
    observe y : Row <- Normal(loc=mean, scale=sigma)
    return y

export regression
"""


SMALL = (20, 3)
REALISTIC = (4096, 306)


def _regression_data(rows: int, columns: int) -> dict[str, torch.Tensor]:
    """A design matrix and responses drawn from the model.

    Parameters
    ----------
    rows : int
        The observed rows.
    columns : int
        The coefficients.

    Returns
    -------
    dict[str, torch.Tensor]
        ``design`` and ``y``, in float64.
    """
    generator = torch.Generator().manual_seed(rows * columns)
    design = torch.randn(rows, columns, generator=generator, dtype=torch.float64)
    beta = torch.randn(columns, generator=generator, dtype=torch.float64)
    noise = torch.randn(rows, generator=generator, dtype=torch.float64)
    return {"design": design, "y": design @ beta + 0.7 * noise}


def _regression_density(
    data: Inputs, columns: int
) -> Callable[[torch.Tensor], torch.Tensor]:
    """The unconstrained log density of the regression over a flat position.

    Parameters
    ----------
    data : Inputs
        The design and the responses.
    columns : int
        The coefficients, the first coordinates of the position; the last is
        the log of the noise scale.

    Returns
    -------
    Callable[[torch.Tensor], torch.Tensor]
        The scalar log density with the log Jacobian of ``exp``.
    """
    design, responses = data["design"], data["y"]

    def density(position: torch.Tensor) -> torch.Tensor:
        beta = position[:columns]
        log_sigma = position[columns]
        sigma = log_sigma.exp()
        return (
            Normal(real(0.0), real(1.0), validate_args=False).log_prob(beta).sum()
            + HalfNormal(real(1.0), validate_args=False).log_prob(sigma)
            + Normal(design @ beta, sigma, validate_args=False)
            .log_prob(responses)
            .sum()
            + log_sigma
        )

    return density


def _schools_density(data: Inputs) -> Callable[[torch.Tensor], torch.Tensor]:
    """The unconstrained log density of the eight-schools hierarchy.

    Parameters
    ----------
    data : Inputs
        The effects and their standard errors.

    Returns
    -------
    Callable[[torch.Tensor], torch.Tensor]
        The scalar log density over ``(mu, log tau, eta)`` with the log
        Jacobian of ``exp``.
    """

    def density(position: torch.Tensor) -> torch.Tensor:
        values = {
            **data,
            "mu": position[0:1],
            "tau": position[1:2].exp(),
            "eta": position[2:],
        }
        return schools_log_joint(values).sum() + position[1]

    return density


def _value_and_grad(
    density: Callable[[torch.Tensor], torch.Tensor], position: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A density and its gradient at a position, as the potential returns them.

    Parameters
    ----------
    density : Callable[[torch.Tensor], torch.Tensor]
        The scalar log density.
    position : torch.Tensor
        The flat position.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        The detached value and gradient.
    """
    with torch.enable_grad():
        leaf = position.detach().requires_grad_(True)
        value = density(leaf)
        (gradient,) = torch.autograd.grad(value, leaf)
    return value.detach(), gradient


def _joined(value: torch.Tensor, gradient: torch.Tensor) -> torch.Tensor:
    return torch.cat([value.reshape(1), gradient])


@pytest.fixture(scope="module")
def schools() -> MonadicProgram:
    """The eight-schools hierarchy, compiled once.

    Returns
    -------
    MonadicProgram
        The compiled program.
    """
    return compiled_program(SCHOOLS)


@pytest.fixture(scope="module")
def schools_potential(schools: MonadicProgram) -> PotentialFn:
    """The potential of the eight-schools hierarchy at its data.

    Parameters
    ----------
    schools : MonadicProgram
        The program.

    Returns
    -------
    PotentialFn
        The potential.
    """
    return program_potential(schools, _RUN, schools_data(), 0)


def _position(dimension: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(dimension)
    return 0.3 * torch.randn(dimension, generator=generator, dtype=torch.float64)


def _check_potential(
    parity: ParityRecorder,
    case: str,
    potential: PotentialFn,
    density: Callable[[torch.Tensor], torch.Tensor],
    sizes: str,
) -> None:
    dimension = potential.registry.total_unconstrained_dim
    parity.check(
        case,
        qvr=lambda inputs: _joined(*potential.value_and_grad(inputs["z"])),
        reference=lambda inputs: _joined(*_value_and_grad(density, inputs["z"])),
        inputs={"z": _position(dimension)},
        varying=("z",),
        sizes=sizes,
        tolerance=_VALUES,
    )


def test_eight_schools_potential(
    schools_potential: PotentialFn, parity: ParityRecorder
) -> None:
    _check_potential(
        parity,
        "eight_schools_potential",
        schools_potential,
        _schools_density(schools_data()),
        "10 coordinates, float64",
    )


@pytest.mark.parametrize(
    ("case", "rows", "columns"),
    [
        ("small_regression_potential", *SMALL),
        ("regression_potential", *REALISTIC),
    ],
)
def test_regression_potential(
    case: str, rows: int, columns: int, parity: ParityRecorder
) -> None:
    data = _regression_data(rows, columns)
    program = compiled_program(_regression_source(rows, columns))
    _check_potential(
        parity,
        case,
        program_potential(program, _RUN, data, 0),
        _regression_density(data, columns),
        f"{columns} coefficients, {rows} rows, float64",
    )


def _reference_leapfrog(
    density: Callable[[torch.Tensor], torch.Tensor],
    position: torch.Tensor,
    momentum: torch.Tensor,
) -> torch.Tensor:
    """Ten leapfrog steps over a hand-written density.

    Parameters
    ----------
    density : Callable[[torch.Tensor], torch.Tensor]
        The log density.
    position : torch.Tensor
        The starting position.
    momentum : torch.Tensor
        The starting momentum.

    Returns
    -------
    torch.Tensor
        The end position, momentum and log density, concatenated.
    """
    value, gradient = _value_and_grad(density, position)
    for _ in range(LEAPFROG_STEPS):
        half = momentum + 0.5 * STEP_SIZE * gradient
        position = position + STEP_SIZE * half
        value, gradient = _value_and_grad(density, position)
        momentum = half + 0.5 * STEP_SIZE * gradient
    return torch.cat([position, momentum, value.reshape(1)])


def test_eight_schools_leapfrog(
    schools_potential: PotentialFn, parity: ParityRecorder
) -> None:
    dimension = schools_potential.registry.total_unconstrained_dim
    mass = _MassMatrix(dimension, "identity")
    density = _schools_density(schools_data())

    def trajectory(inputs: Inputs) -> torch.Tensor:
        _, gradient = schools_potential.value_and_grad(inputs["z"])
        position, momentum, value, _ = _leapfrog(
            inputs["z"],
            inputs["p"],
            gradient,
            STEP_SIZE,
            LEAPFROG_STEPS,
            schools_potential,
            mass,
        )
        return torch.cat([position, momentum, value.reshape(1)])

    generator = torch.Generator().manual_seed(LEAPFROG_STEPS)
    parity.check(
        "eight_schools_leapfrog",
        qvr=trajectory,
        reference=lambda inputs: _reference_leapfrog(density, inputs["z"], inputs["p"]),
        inputs={
            "z": _position(dimension),
            "p": torch.randn(dimension, generator=generator, dtype=torch.float64),
        },
        sizes=f"10 coordinates, {LEAPFROG_STEPS} steps, float64",
        varying=("z", "p"),
        tolerance=_VALUES,
    )


class _ReferenceSVI:
    """A mean-field normal guide trained by the single-particle ELBO and Adam.

    Parameters
    ----------
    density : Callable[[torch.Tensor], torch.Tensor]
        The unconstrained log density.
    shapes : tuple[tuple[int, ...], ...]
        The shape of each site's noise draw, in the guide's site order.
    """

    def __init__(
        self,
        density: Callable[[torch.Tensor], torch.Tensor],
        shapes: tuple[tuple[int, ...], ...],
    ) -> None:
        dimension = sum(math.prod(shape) for shape in shapes)
        self.density = density
        self.shapes = shapes
        self.loc = torch.zeros(dimension, dtype=torch.float64, requires_grad=True)
        # The guide is built in the default dtype and moved to float64, as a
        # torch module is, so its initial log scale is the float32 one.
        initial = torch.tensor(math.log(INIT_SCALE), dtype=torch.float32).double()
        self.log_scale = torch.full(
            (dimension,), float(initial), dtype=torch.float64, requires_grad=True
        )
        self.optimizer = torch.optim.Adam([self.loc, self.log_scale], lr=LEARNING_RATE)

    def step(self) -> torch.Tensor:
        """One step.

        Returns
        -------
        torch.Tensor
            The loss before the update, of shape ``(1,)``.
        """
        with torch.enable_grad():
            self.optimizer.zero_grad()
            noise = torch.cat(
                [
                    torch.randn(shape, dtype=torch.float64).reshape(-1)
                    for shape in self.shapes
                ]
            )
            scale = self.log_scale.exp()
            position = self.loc + scale * noise
            entropy_term = (
                Normal(self.loc, scale, validate_args=False).log_prob(position).sum()
            )
            loss = entropy_term - self.density(position)
            loss.backward()
            self.optimizer.step()
        return loss.detach().reshape(1)


def _check_svi(
    parity: ParityRecorder,
    case: str,
    program: MonadicProgram,
    data: dict[str, torch.Tensor],
    density: Callable[[torch.Tensor], torch.Tensor],
    shapes: tuple[tuple[int, ...], ...],
    sizes: str,
) -> None:
    guide = AutoNormalGuide(program, observed_names={"y"}, init_scale=INIT_SCALE).to(
        torch.float64
    )
    svi = SVI(
        program, guide, torch.optim.Adam(guide.parameters(), lr=LEARNING_RATE), ELBO()
    )
    reference = _ReferenceSVI(density, shapes)

    def step(inputs: Inputs) -> torch.Tensor:
        # The harness runs the forward mode under no_grad; a training step
        # differentiates by its nature.
        with torch.enable_grad():
            loss = svi.step(_RUN, dict(inputs))
        return torch.tensor([loss], dtype=torch.float64)

    parity.check(
        case,
        qvr=step,
        reference=lambda inputs: reference.step(),
        inputs=data,
        sizes=sizes,
        tolerance=_VALUES,
        seed=2026,
        # The data stay fixed; the guide's parameters change inside each step.
        varying=(),
    )


def test_eight_schools_svi_step(
    schools: MonadicProgram, parity: ParityRecorder
) -> None:
    _check_svi(
        parity,
        "eight_schools_svi_step",
        schools,
        schools_data(),
        _schools_density(schools_data()),
        ((1, 1), (1, 1), (8, 1)),
        "10 coordinates, float64",
    )


@pytest.mark.parametrize(
    ("case", "rows", "columns"),
    [("small_regression_svi_step", *SMALL), ("regression_svi_step", *REALISTIC)],
)
def test_regression_svi_step(
    case: str, rows: int, columns: int, parity: ParityRecorder
) -> None:
    data = _regression_data(rows, columns)
    _check_svi(
        parity,
        case,
        compiled_program(_regression_source(rows, columns)),
        data,
        _regression_density(data, columns),
        ((columns, 1), (1, 1)),
        f"{columns} coefficients, {rows} rows, float64",
    )
