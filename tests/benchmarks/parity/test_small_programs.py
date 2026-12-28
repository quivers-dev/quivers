"""Parity of small programs, where the cost of a call is the compiled path's own overhead.

The kernels of these programs take microseconds, so the ratio measures what
the compiled path adds around them: dispatch, value construction, argument
validation, per-call elaboration. Each program is scored by ``log_joint``
against the log joint a PyTorch user writes directly, with
``torch.distributions`` at ``validate_args=False`` (validation is a debugging
aid, not part of the computation):

- ``small_regression_density``: three coefficients and a half-normal noise
  scale on twenty rows;
- ``eight_schools_density``: the non-centred eight-schools hierarchy, a
  half-Cauchy scale over eight group effects;
- ``logistic_ode_density``: a scalar logistic growth curve integrated by
  ``std.ode.rk4`` over one hundred times and observed with normal noise; the
  reference is the classical Runge-Kutta loop written in PyTorch;
- ``fin_index_density``: one mean of eight, read at a ``Fin 8`` datum;
- ``index_map_density``: thirty-two rows whose means are read through an
  index map into eight groups. The values of the integers of these two are
  held to their range at every call, which the references do not do, so
  they time that check with the call.
"""

from __future__ import annotations

import pytest
import torch
from torch.distributions import HalfCauchy, HalfNormal, Normal

from quivers.continuous.programs import MonadicProgram
from tests.benchmarks.parity.harness import (
    Inputs,
    ParityRecorder,
    Tolerance,
    compiled_program,
    real,
)

pytestmark = pytest.mark.perf

_VALUES = Tolerance(rtol=1e-12, atol=1e-10)
_GRADIENTS = Tolerance(rtol=1e-10, atol=1e-10)
_RUN = torch.zeros(1, 1)

# -- a small regression ---------------------------------------------------------

ROWS = 20
COLUMNS = 3

REGRESSION = f"""
object Row : FinSet {ROWS}
object Column : FinSet {COLUMNS}

program regression(design : Real[Fin Row, Fin Column]) : Row -> Real 1
    let beta : Column <- sample Normal(loc=0.0, scale=1.0)
    let sigma <- sample HalfNormal(scale=1.0)
    let mean = matmul(design, beta)
    observe y : Row <- Normal(loc=mean, scale=sigma)
    return y

export regression
"""


@pytest.fixture(scope="module")
def regression() -> MonadicProgram:
    """The regression, compiled once.

    Returns
    -------
    MonadicProgram
        The compiled program.
    """
    return compiled_program(REGRESSION)


def _regression_inputs() -> dict[str, torch.Tensor]:
    """A design, coefficients, a noise scale and responses drawn from the model.

    Returns
    -------
    dict[str, torch.Tensor]
        The inputs, in float64.
    """
    generator = torch.Generator().manual_seed(ROWS)
    design = torch.randn(ROWS, COLUMNS, generator=generator, dtype=torch.float64)
    beta = torch.randn(COLUMNS, generator=generator, dtype=torch.float64)
    noise = torch.randn(ROWS, generator=generator, dtype=torch.float64)
    return {
        "design": design,
        "beta": beta,
        "sigma": torch.tensor([0.7], dtype=torch.float64),
        "y": design @ beta + 0.7 * noise,
    }


def _regression_reference(inputs: Inputs) -> torch.Tensor:
    """The log joint of the regression by direct PyTorch calls.

    Parameters
    ----------
    inputs : Inputs
        The design, the coefficients, the noise scale and the responses.

    Returns
    -------
    torch.Tensor
        The log joint, of shape ``(1,)``.
    """
    beta, sigma = inputs["beta"], inputs["sigma"]
    mean = inputs["design"] @ beta
    return (
        Normal(real(0.0), real(1.0), validate_args=False).log_prob(beta).sum()
        + HalfNormal(real(1.0), validate_args=False).log_prob(sigma).sum()
        + Normal(mean, sigma, validate_args=False).log_prob(inputs["y"]).sum()
    ).reshape(1)


def test_small_regression(regression: MonadicProgram, parity: ParityRecorder) -> None:
    parity.check(
        "small_regression_density",
        qvr=lambda inputs: regression.log_joint(_RUN, dict(inputs)),
        reference=_regression_reference,
        inputs=_regression_inputs(),
        sizes=f"{COLUMNS} coefficients, {ROWS} rows, float64",
        tolerance=_VALUES,
        differentiate=("beta", "sigma"),
        gradient_tolerance=_GRADIENTS,
    )


# -- eight schools --------------------------------------------------------------

SCHOOLS = """
object School : FinSet 8

object Values : Real 1

program schools(sigma : Real[Fin School]) : School -> Values
    let mu <- sample Normal(loc=0.0, scale=5.0)
    let tau <- sample HalfCauchy(scale=5.0)
    let eta : School <- sample Normal(loc=0.0, scale=1.0)
    let theta = mu + tau * eta
    observe y : School <- Normal(loc=theta, scale=sigma)
    return y

export schools
"""


@pytest.fixture(scope="module")
def schools() -> MonadicProgram:
    """The eight-schools hierarchy, compiled once.

    Returns
    -------
    MonadicProgram
        The compiled program.
    """
    return compiled_program(SCHOOLS)


def schools_data() -> dict[str, torch.Tensor]:
    """The eight-schools effects and their standard errors.

    Returns
    -------
    dict[str, torch.Tensor]
        ``y`` and ``sigma``, in float64.
    """
    return {
        "sigma": torch.tensor(
            [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0], dtype=torch.float64
        ),
        "y": torch.tensor(
            [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0], dtype=torch.float64
        ),
    }


def _schools_inputs() -> dict[str, torch.Tensor]:
    """The data and a value of every latent.

    Returns
    -------
    dict[str, torch.Tensor]
        The inputs, in float64.
    """
    return {
        **schools_data(),
        "mu": torch.tensor([4.0], dtype=torch.float64),
        "tau": torch.tensor([3.0], dtype=torch.float64),
        "eta": torch.linspace(-1.0, 1.0, 8, dtype=torch.float64),
    }


def schools_log_joint(inputs: Inputs) -> torch.Tensor:
    """The log joint of the eight-schools hierarchy by direct PyTorch calls.

    Parameters
    ----------
    inputs : Inputs
        The data and the latents.

    Returns
    -------
    torch.Tensor
        The log joint, of shape ``(1,)``.
    """
    mu, tau, eta = inputs["mu"], inputs["tau"], inputs["eta"]
    theta = mu + tau * eta
    return (
        Normal(real(0.0), real(5.0), validate_args=False).log_prob(mu).sum()
        + HalfCauchy(real(5.0), validate_args=False).log_prob(tau).sum()
        + Normal(real(0.0), real(1.0), validate_args=False).log_prob(eta).sum()
        + Normal(theta, inputs["sigma"], validate_args=False)
        .log_prob(inputs["y"])
        .sum()
    ).reshape(1)


def test_eight_schools(schools: MonadicProgram, parity: ParityRecorder) -> None:
    parity.check(
        "eight_schools_density",
        qvr=lambda inputs: schools.log_joint(_RUN, dict(inputs)),
        reference=schools_log_joint,
        inputs=_schools_inputs(),
        sizes="8 schools, float64",
        tolerance=_VALUES,
        differentiate=("mu", "tau", "eta"),
        gradient_tolerance=_GRADIENTS,
    )


# -- a scalar ODE ---------------------------------------------------------------

STEPS = 100
STEP_SIZE = 0.05

LOGISTIC = f"""
import std.ode as O

object Step : FinSet {STEPS}
object One : FinSet 1

define logistic(t : Real, x : Real[Fin 1]) : Real[Fin 1] !{{}} =
    return x * (1.0 - x) + 0.0 * t

define trajectory(ts : Real[Fin {STEPS}], x0 : Real[Fin 1]) : Real[Fin {STEPS}, Fin 1] !{{}} =
    let xs <- O.rk4[1, {STEPS}](logistic, x0, ts)
    return xs

program growth(ts : Real[Fin Step], x0 : Real[Fin 1]) : One -> Real 1
    let path <- trajectory(ts, x0)
    let level = map(path, row -> row[0])
    let w <- sample Normal(loc=0.0, scale=1.0)
    observe y : Step <- Normal(loc=level, scale=0.1)
    return w

export growth
"""


@pytest.fixture(scope="module")
def growth() -> MonadicProgram:
    """The logistic growth program, compiled once.

    Returns
    -------
    MonadicProgram
        The compiled program.
    """
    return compiled_program(LOGISTIC)


def _growth_inputs() -> dict[str, torch.Tensor]:
    """The times, the initial state, the draw and noisy observations of the curve.

    Returns
    -------
    dict[str, torch.Tensor]
        The inputs, in float64.
    """
    generator = torch.Generator().manual_seed(STEPS)
    times = torch.arange(STEPS, dtype=torch.float64) * STEP_SIZE
    exact = 1.0 / (1.0 + 9.0 * torch.exp(-times))
    return {
        "ts": times,
        "x0": torch.tensor([0.1], dtype=torch.float64),
        "w": torch.zeros(1, dtype=torch.float64),
        "y": exact + 0.1 * torch.randn(STEPS, generator=generator, dtype=torch.float64),
    }


def _field(state: torch.Tensor) -> torch.Tensor:
    return state * (1.0 - state)


def _growth_reference(inputs: Inputs) -> torch.Tensor:
    """The log joint with the Runge-Kutta loop written in PyTorch.

    Parameters
    ----------
    inputs : Inputs
        The times, the initial state, the draw and the observations.

    Returns
    -------
    torch.Tensor
        The log joint, of shape ``(1,)``.
    """
    state = inputs["x0"]
    half = 0.5 * STEP_SIZE
    path = [state]
    for _ in range(STEPS - 1):
        k1 = _field(state)
        k2 = _field(state + half * k1)
        k3 = _field(state + half * k2)
        k4 = _field(state + STEP_SIZE * k3)
        state = state + STEP_SIZE / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        path.append(state)
    level = torch.cat(path)
    return (
        Normal(real(0.0), real(1.0), validate_args=False).log_prob(inputs["w"]).sum()
        + Normal(level, real(0.1), validate_args=False).log_prob(inputs["y"]).sum()
    ).reshape(1)


def test_logistic_ode(growth: MonadicProgram, parity: ParityRecorder) -> None:
    parity.check(
        "logistic_ode_density",
        qvr=lambda inputs: growth.log_joint(_RUN, dict(inputs)),
        reference=_growth_reference,
        inputs=_growth_inputs(),
        sizes=f"1 state, {STEPS - 1} rk4 steps, float64",
        tolerance=_VALUES,
        differentiate=("x0",),
        gradient_tolerance=_GRADIENTS,
    )


# -- integer host data ----------------------------------------------------------

GROUPS = 8
MEMBERS = 32

CHOSEN = f"""
object Group : FinSet {GROUPS}
object Member : FinSet {MEMBERS}
object One : FinSet 1
object Values : Real 1

program chosen(group : Fin {GROUPS}) : One -> Values
    let level : Group <- sample Normal(loc=0.0, scale=1.0)
    let mean = level[group]
    observe y : Member <- Normal(loc=mean, scale=0.5)
    return y

export chosen
"""

MAPPED = f"""
object Group : FinSet {GROUPS}
object Member : FinSet {MEMBERS}
object One : FinSet 1
object Values : Real 1

program members(group : Int[Fin Member]) : One -> Values
    let level : Group <- sample Normal(loc=0.0, scale=1.0)
    let mean = level[group]
    observe y : Member <- Normal(loc=mean, scale=0.5)
    return y

export members
"""


def _indexed_reference(inputs: Inputs) -> torch.Tensor:
    """The log joint of the group levels and of the members read at them.

    Parameters
    ----------
    inputs : Inputs
        The levels, the group or groups, and the observations.

    Returns
    -------
    torch.Tensor
        The log joint, shape ``(1,)``.
    """
    level = inputs["level"]
    zero = torch.zeros((), dtype=torch.float64)
    one = torch.ones((), dtype=torch.float64)
    prior = Normal(zero, one, validate_args=False).log_prob(level).sum()
    observed = Normal(level[inputs["group"]], 0.5 * one, validate_args=False)
    return (prior + observed.log_prob(inputs["y"]).sum()).reshape(1)


@pytest.mark.parametrize(
    ("case", "source", "group"),
    [
        ("fin_index_density", CHOSEN, torch.tensor(5)),
        ("index_map_density", MAPPED, torch.arange(MEMBERS) % GROUPS),
    ],
    ids=["fin", "map"],
)
def test_integer_host_data(
    case: str, source: str, group: torch.Tensor, parity: ParityRecorder
) -> None:
    program = compiled_program(source)
    generator = torch.Generator().manual_seed(5)
    parity.check(
        case,
        qvr=lambda inputs: program.log_joint(_RUN, dict(inputs)),
        reference=_indexed_reference,
        inputs={
            "group": group,
            "level": torch.randn(GROUPS, dtype=torch.float64, generator=generator),
            "y": torch.randn(MEMBERS, dtype=torch.float64, generator=generator),
        },
        sizes=f"{GROUPS} groups, {MEMBERS} rows, float64",
        tolerance=_VALUES,
        differentiate=("level",),
        gradient_tolerance=_GRADIENTS,
    )
