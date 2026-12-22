"""Names a scanning program chooses never meet the names its scans generate.

A marginalized chain and a scan elaborate to helper computations that bind
their own locals (the position, the sequence, the carried filter or state,
the rows of weights) beside a local for every input the scanning program
passes them. Each program below passes an input under a name equal to one
of the roles those helpers bind, and must denote the same model as when the
input is named apart from all of them.

The oracles are written here in float64: the forward algorithm for the
finite chain, a scalar Kalman filter for the Gaussian chain, and the scan's
recurrence for the scan. Each pinned value is checked against its oracle,
and both runtimes run in float64 and are compared with it at ``abs=1e-9``.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.distributions as D

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.program import Program
from quivers.qiec.entries import EntryRun

_F64 = torch.float64
_TOLERANCE = 1e-9


def _compiled(program: Program) -> MonadicProgram:
    """The compiled runtime's program a loaded module exports."""
    morphism = program.morphism
    assert isinstance(morphism, MonadicProgram)
    return morphism


def _scored(run: EntryRun) -> float:
    """The log joint a reference run scores."""
    assert run.log_joint is not None
    return float(run.log_joint)


FINITE = """
object State : FinSet 2
object Row : Real 2
object Out : Real 1

program switch_step(row, z_prev) : Row * State -> State
    marginalize z : State <- Categorical(probs=transition[z_prev])
        observe NAME <- Normal(loc=row[z], scale=1.0)
    return z

define chain = scan(switch_step, init=start)

program switching(initial : Real[Fin 2], transition : Real[Fin 2, Fin 2]) : Row -> Out
    let path <- apply chain [transition, start = initial]
    let level = sum(initial)
    return level

export switching
"""

GAUSSIAN = """
object Obs : Real 1
object State : Real 1

program cell(u_t, s_prev) : Obs * State -> State
    let center = 0.9 * s_prev
    marginalize s : State <- Normal(loc=center, scale=q)
        observe NAME <- Normal(loc=s, scale=r)
    return s

define chain = scan(cell)

program ssm(q : Real, r : Real) : Obs -> State
    let path <- apply chain [q, r]
    let level = q + r
    return level

export ssm
"""

SCAN = """
object In : Real 2
object State : Real 2

program cell(x_t, h_prev) : In * State -> State
    let m = NAME * h_prev + x_t
    return m

define run_all = scan(cell)

program prog(NAME : Real[Fin 2]) : In -> State
    let hh <- apply run_all [NAME]
    observe y <- Normal(loc=sum(hh), scale=1.0)
    return hh

export prog
"""

INITIAL = torch.tensor([0.3, 0.7], dtype=_F64)
TRANSITION = torch.tensor([[0.8, 0.2], [0.35, 0.65]], dtype=_F64)
ROWS = torch.tensor([[0.9, -0.1], [-0.2, 0.8], [0.6, 0.4], [0.3, -0.7]], dtype=_F64)
OBSERVED = torch.tensor([0.5, 0.1, -0.4, 1.2], dtype=_F64)
Q, R = 0.7, 0.4
DECAY = torch.tensor([0.5, -0.25], dtype=_F64)
FINAL = 0.3

FINITE_MARGINAL = -5.107545497742989
GAUSSIAN_MARGINAL = -4.86364649106156
SCAN_LOG_JOINT = -0.9934124101577977

# The roles the finite chain's helper binds, and a name apart from them.
FINITE_NAMES = (
    "evidence",
    "t",
    "x",
    "xs",
    "next",
    "table",
    "row_0",
    "row_1",
    "log_filter",
    "k",
    "p",
    "j",
    "rest",
)
# The roles the Gaussian chain's helper binds.
GAUSSIAN_NAMES = (
    "mean",
    "covariance",
    "predicted",
    "updated_0",
    "row_0",
    "t",
    "x",
    "xs",
    "p",
    "k",
    "rest",
)
# The roles the scan's helper binds.
SCAN_NAMES = ("h", "xs", "t", "p", "initial", "k", "j", "states")


def _host(value: torch.Tensor) -> tuple | float:
    listed = value.tolist()
    if isinstance(listed, list):
        return tuple(tuple(item) if isinstance(item, list) else item for item in listed)
    return listed


def _finite_oracle() -> float:
    """The forward algorithm in log space, emissions ``Normal(row_t[z], 1)``."""
    log_alpha = torch.log(INITIAL)
    for row, value in zip(ROWS, OBSERVED, strict=True):
        log_alpha = torch.logsumexp(
            log_alpha[:, None] + torch.log(TRANSITION), dim=0
        ) + D.Normal(row, 1.0).log_prob(value)
    return float(torch.logsumexp(log_alpha, dim=0))


def _gaussian_oracle() -> float:
    """A scalar Kalman filter from the state zero with variance zero."""
    mean, variance, total = 0.0, 0.0, 0.0
    for value in OBSERVED.tolist():
        mean, variance = 0.9 * mean, 0.81 * variance + Q * Q
        spread = variance + R * R
        total += (
            -0.5 * math.log(2.0 * math.pi * spread) - 0.5 * (value - mean) ** 2 / spread
        )
        gain = variance / spread
        mean, variance = mean + gain * (value - mean), (1.0 - gain) * variance
    return total


def _scan_oracle() -> float:
    """``h_t = b * h_{t-1} + x_t`` from zero, scored by ``Normal(sum(h_T), 1)``."""
    state = torch.zeros(2, dtype=_F64)
    for row in ROWS:
        state = DECAY * state + row
    return float(D.Normal(state.sum(), 1.0).log_prob(torch.tensor(FINAL, dtype=_F64)))


def test_the_pinned_values_are_the_oracles() -> None:
    assert _finite_oracle() == pytest.approx(FINITE_MARGINAL, abs=1e-12)
    assert _gaussian_oracle() == pytest.approx(GAUSSIAN_MARGINAL, abs=1e-12)
    assert _scan_oracle() == pytest.approx(SCAN_LOG_JOINT, abs=1e-12)


def _finite(name: str) -> tuple[float, float]:
    program = loads(FINITE.replace("NAME", name))
    compiled = _compiled(program).log_joint(
        ROWS.reshape(1, 4, 2),
        {"initial": INITIAL, "transition": TRANSITION, name: OBSERVED.reshape(1, 4)},
    )
    run = program.run(
        "switching",
        data={
            "row": _host(ROWS),
            name: _host(OBSERVED),
            "initial": _host(INITIAL),
            "transition": _host(TRANSITION),
        },
        seed=0,
    )
    return float(compiled[0]), _scored(run)


@pytest.mark.parametrize("name", FINITE_NAMES)
def test_a_finite_chain_observes_a_name_its_helper_binds(name: str) -> None:
    compiled, reference = _finite(name)
    apart = _finite("signal")
    assert compiled == pytest.approx(FINITE_MARGINAL, abs=_TOLERANCE)
    assert reference == pytest.approx(FINITE_MARGINAL, abs=_TOLERANCE)
    assert (compiled, reference) == pytest.approx(apart, abs=_TOLERANCE)


def _gaussian(name: str) -> tuple[float, float]:
    program = loads(GAUSSIAN.replace("NAME", name))
    entries = torch.zeros(1, 4, 1, dtype=_F64)
    compiled = _compiled(program).log_joint(
        entries,
        {
            "q": torch.tensor(Q, dtype=_F64),
            "r": torch.tensor(R, dtype=_F64),
            name: OBSERVED.reshape(1, 4, 1),
        },
    )
    run = program.run(
        "ssm",
        data={
            "obs": tuple((0.0,) for _ in range(4)),
            name: tuple((value,) for value in OBSERVED.tolist()),
            "q": Q,
            "r": R,
        },
        seed=0,
    )
    return float(compiled[0]), _scored(run)


@pytest.mark.parametrize("name", GAUSSIAN_NAMES)
def test_a_gaussian_chain_observes_a_name_its_helper_binds(name: str) -> None:
    compiled, reference = _gaussian(name)
    apart = _gaussian("signal")
    assert compiled == pytest.approx(GAUSSIAN_MARGINAL, abs=_TOLERANCE)
    assert reference == pytest.approx(GAUSSIAN_MARGINAL, abs=_TOLERANCE)
    assert (compiled, reference) == pytest.approx(apart, abs=_TOLERANCE)


def _scan(name: str) -> tuple[float, float]:
    program = loads(SCAN.replace("NAME", name))
    compiled = _compiled(program).log_joint(
        ROWS.reshape(1, 4, 2),
        {name: DECAY, "y": torch.tensor([FINAL], dtype=_F64)},
    )
    run = program.run(
        "prog",
        data={"in": _host(ROWS), name: _host(DECAY), "y": FINAL},
        seed=0,
    )
    return float(compiled[0]), _scored(run)


@pytest.mark.parametrize("name", SCAN_NAMES)
def test_a_scan_passes_a_name_its_helper_binds(name: str) -> None:
    compiled, reference = _scan(name)
    apart = _scan("decay")
    assert compiled == pytest.approx(SCAN_LOG_JOINT, abs=_TOLERANCE)
    assert reference == pytest.approx(SCAN_LOG_JOINT, abs=_TOLERANCE)
    assert (compiled, reference) == pytest.approx(apart, abs=_TOLERANCE)


def test_a_wrong_model_is_rejected_at_the_same_tolerance() -> None:
    """The comparison separates the chain from one that drops the transition."""
    compiled, reference = _finite("evidence")
    log_alpha = torch.log(INITIAL)
    for row, value in zip(ROWS, OBSERVED, strict=True):
        log_alpha = (
            torch.logsumexp(log_alpha, dim=0)
            + torch.log(INITIAL)
            + D.Normal(row, 1.0).log_prob(value)
        )
    independent = float(torch.logsumexp(log_alpha, dim=0))
    assert abs(compiled - independent) > _TOLERANCE
    assert abs(reference - independent) > _TOLERANCE
