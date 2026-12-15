"""Simulation of marginalized chains: unbound observed sequences are drawn from the chain.

A run given no value for an observed sequence of a marginalized chain draws
it: the states are drawn from their posterior given the bound responses by
forward filtering and backward sampling, and the sequence from its
observation given the states. The checks run many runs in one call and
compare the draws with the exact law of the sequence given the bound
responses (enumerated for a hidden Markov model, the conditional Gaussian
of the joint for a linear-Gaussian model) at a pinned number of standard
errors. Each is paired with the law that ignores the bound response, which
the same check rejects.
"""

from __future__ import annotations

import itertools
import math

import pytest
import torch

from quivers.continuous.chain_draws import ChainLawRefused, GaussianSequence
from quivers.continuous.morphisms import MarginalizedFactor
from quivers.continuous.program_steps import Observe
from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.inference import Trace, trace

_F64 = torch.float64
_RUNS = 20_000
_STANDARD_ERRORS = 5.0


def _within(estimate: float, exact: float, error: float) -> bool:
    return abs(estimate - exact) <= _STANDARD_ERRORS * error


def _site(recorded: Trace, name: str) -> torch.Tensor:
    value = recorded.sites[name].value
    assert isinstance(value, torch.Tensor)
    return value


def _observed(values: dict[str, torch.Tensor]) -> dict[str, object]:
    return dict(values)


def _program(source: str) -> MonadicProgram:
    program = loads(source).morphism
    assert isinstance(program, MonadicProgram)
    return program


# ---------------------------------------------------------------------------
# A hidden Markov model observed twice at each position

HMM = """
object State : FinSet 2
object Symbol : FinSet 3
object Tick : Real 1
object Out : Real 1

program hmm_step(u_t, z_prev) : Tick * State -> State
    marginalize z : State <- Categorical(probs=transition[z_prev])
        observe y <- Categorical(probs=emission[z])
        observe w <- Categorical(probs=other[z])
    return z

define chain = scan(hmm_step, init=start)

program hmm(start : Real[Fin 2], transition : Real[Fin 2, Fin 2], emission : Real[Fin 2, Fin 3], other : Real[Fin 2, Fin 3]) : Tick -> Out
    let path <- apply chain [transition, emission, other, start]
    let v <- sample Normal(loc=0.0, scale=1.0)
    return v

export hmm
"""

HMM_VALUES = {
    "start": torch.tensor([0.6, 0.4], dtype=_F64),
    "transition": torch.tensor([[0.8, 0.2], [0.3, 0.7]], dtype=_F64),
    "emission": torch.tensor([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]], dtype=_F64),
    "other": torch.tensor([[0.6, 0.3, 0.1], [0.1, 0.2, 0.7]], dtype=_F64),
}
LENGTH = 3
Y = (0, 2, 2)


def _hmm_joint() -> dict[tuple[tuple[int, ...], tuple[int, ...]], float]:
    """p(y, w) by enumerating the state paths."""
    start, transition = HMM_VALUES["start"], HMM_VALUES["transition"]
    emission, other = HMM_VALUES["emission"], HMM_VALUES["other"]
    joint: dict[tuple[tuple[int, ...], tuple[int, ...]], float] = {}
    sequences = list(itertools.product(range(3), repeat=LENGTH))
    for y in sequences:
        for w in sequences:
            total = 0.0
            for path in itertools.product(range(2), repeat=LENGTH + 1):
                weight = float(start[path[0]])
                for t in range(LENGTH):
                    state = path[t + 1]
                    weight *= float(
                        transition[path[t], state]
                        * emission[state, y[t]]
                        * other[state, w[t]]
                    )
                total += weight
            joint[(y, w)] = total
    return joint


def _counts(draws: torch.Tensor) -> dict[tuple[int, ...], int]:
    counts: dict[tuple[int, ...], int] = {}
    for row in draws.reshape(-1, LENGTH).tolist():
        key = tuple(int(value) for value in row)
        counts[key] = counts.get(key, 0) + 1
    return counts


def _agrees(
    counts: dict[tuple[int, ...], int], law: dict[tuple[int, ...], float]
) -> bool:
    return all(
        _within(
            counts.get(outcome, 0) / _RUNS,
            probability,
            math.sqrt(probability * (1 - probability) / _RUNS),
        )
        for outcome, probability in law.items()
    )


def test_a_sequence_is_drawn_given_the_bound_sequence() -> None:
    joint = _hmm_joint()
    given = {w: p for (y, w), p in joint.items() if y == Y}
    total = sum(given.values())
    conditional = {w: p / total for w, p in given.items()}
    marginal: dict[tuple[int, ...], float] = {}
    for (_, w), p in joint.items():
        marginal[w] = marginal.get(w, 0.0) + p
    torch.manual_seed(0)
    recorded = trace(
        _program(HMM),
        torch.zeros(_RUNS, LENGTH, 1, dtype=_F64),
        observations=_observed(
            {**HMM_VALUES, "y": torch.tensor(Y).expand(_RUNS, LENGTH)}
        ),
    )
    counts = _counts(_site(recorded, "w"))
    assert _agrees(counts, conditional)
    # The law that ignores y is another law, which the check rejects.
    assert not _agrees(counts, marginal)


def test_both_sequences_are_drawn_from_their_joint_law() -> None:
    joint = _hmm_joint()
    torch.manual_seed(1)
    recorded = trace(
        _program(HMM),
        torch.zeros(_RUNS, LENGTH, 1, dtype=_F64),
        observations=_observed(HMM_VALUES),
    )
    y = _site(recorded, "y").reshape(_RUNS, LENGTH).tolist()
    w = _site(recorded, "w").reshape(_RUNS, LENGTH).tolist()
    counts: dict[tuple[int, ...], int] = {}
    for row_y, row_w in zip(y, w, strict=True):
        key = (*row_y, *row_w)
        counts[key] = counts.get(key, 0) + 1
    law = {(*y_, *w_): p for (y_, w_), p in joint.items()}
    assert _agrees(counts, law)
    # Drawing w independently of y would give the product of the margins.
    y_margin: dict[tuple[int, ...], float] = {}
    w_margin: dict[tuple[int, ...], float] = {}
    for (y_, w_), p in joint.items():
        y_margin[y_] = y_margin.get(y_, 0.0) + p
        w_margin[w_] = w_margin.get(w_, 0.0) + p
    product = {(*y_, *w_): y_margin[y_] * w_margin[w_] for (y_, w_) in joint}
    assert not _agrees(counts, product)


def test_a_drawn_run_scores_its_draws() -> None:
    program = _program(HMM)
    torch.manual_seed(2)
    recorded = trace(
        program,
        torch.zeros(1, LENGTH, 1, dtype=_F64),
        observations=_observed(HMM_VALUES),
    )
    y = tuple(int(v) for v in _site(recorded, "y").reshape(-1).tolist())
    w = tuple(int(v) for v in _site(recorded, "w").reshape(-1).tolist())
    expected = math.log(_hmm_joint()[(y, w)])
    assert float(_site(recorded, "path").reshape(())) == pytest.approx(
        expected, abs=1e-10
    )


def test_rsample_draws_a_chain_with_no_data() -> None:
    program = _program(HMM)
    torch.manual_seed(3)
    draw = program.rsample(
        torch.zeros(4, LENGTH, 1, dtype=_F64), observations=HMM_VALUES
    )
    assert isinstance(draw, torch.Tensor)
    assert draw.shape[0] == 4


# ---------------------------------------------------------------------------
# A linear-Gaussian model observed twice at each position

LGSSM = """
object State : Real 2
object Tick : Real 1
object Out : Real 1

program lg_step(u_t, s_prev) : Tick * State -> State
    let center = matmul(transition, s_prev) + shift
    marginalize s : State <- MultivariateNormal(loc=center, covariance_matrix=noise)
        let ly = matmul(loading, s) + level
        observe y <- MultivariateNormal(loc=ly, covariance_matrix=readout)
        let lw = matmul(other, s)
        observe w <- MultivariateNormal(loc=lw, covariance_matrix=spread)
    return s

define chain = scan(lg_step)

program lg(transition : Real[Fin 2, Fin 2], shift : Real[Fin 2], noise : Real[Fin 2, Fin 2], loading : Real[Fin 2, Fin 2], level : Real[Fin 2], readout : Real[Fin 2, Fin 2], other : Real[Fin 1, Fin 2], spread : Real[Fin 1, Fin 1]) : Tick -> Out
    let path <- apply chain [transition, shift, noise, loading, level, readout, other, spread]
    let v <- sample Normal(loc=0.0, scale=1.0)
    return v

export lg
"""

LG_VALUES = {
    "transition": torch.tensor([[0.9, 0.2], [-0.1, 0.8]], dtype=_F64),
    "shift": torch.tensor([0.1, -0.2], dtype=_F64),
    "noise": torch.tensor([[0.3, 0.05], [0.05, 0.2]], dtype=_F64),
    "loading": torch.tensor([[1.0, 0.5], [0.0, 1.0]], dtype=_F64),
    "level": torch.tensor([0.1, 0.0], dtype=_F64),
    "readout": torch.tensor([[0.25, 0.0], [0.0, 0.15]], dtype=_F64),
    "other": torch.tensor([[0.5, -1.0]], dtype=_F64),
    "spread": torch.tensor([[0.1]], dtype=_F64),
}
LG_Y = torch.tensor([[0.4, -0.3], [-1.2, 0.5], [0.9, 0.8]], dtype=_F64)


def _lg_joint() -> tuple[torch.Tensor, torch.Tensor]:
    """The mean and covariance of ``(y_1, ..., y_T, w_1, ..., w_T)``.

    Every state, response, and noise is a linear map of independent
    standard normals, so the joint is computed exactly by carrying the
    map of each state over the noises.
    """
    f, c = LG_VALUES["transition"], LG_VALUES["shift"]
    lq = torch.linalg.cholesky(LG_VALUES["noise"])
    h, d = LG_VALUES["loading"], LG_VALUES["level"]
    lr = torch.linalg.cholesky(LG_VALUES["readout"])
    g = LG_VALUES["other"]
    lw = torch.linalg.cholesky(LG_VALUES["spread"])
    noises = LENGTH * (2 + 2 + 1)
    state_mean = torch.zeros(2, dtype=_F64)
    state_map = torch.zeros(2, noises, dtype=_F64)
    y_rows, w_rows, y_means, w_means = [], [], [], []
    for t in range(LENGTH):
        base = t * 5
        state_mean = f @ state_mean + c
        state_map = f @ state_map
        state_map[:, base : base + 2] += lq
        y_map = h @ state_map
        y_map[:, base + 2 : base + 4] += lr
        w_map = g @ state_map
        w_map[:, base + 4 : base + 5] += lw
        y_rows.append(y_map)
        w_rows.append(w_map)
        y_means.append(h @ state_mean + d)
        w_means.append(g @ state_mean)
    rows = torch.cat([*y_rows, *w_rows])
    return torch.cat([*y_means, *w_means]), rows @ rows.T


def _moments_agree(
    draws: torch.Tensor, mean: torch.Tensor, covariance: torch.Tensor
) -> bool:
    centered = draws - mean
    empirical = centered.T @ centered / _RUNS
    size = int(mean.shape[0])
    for i in range(size):
        error = math.sqrt(float(covariance[i, i]) / _RUNS)
        if not _within(float(draws[:, i].mean()), float(mean[i]), error):
            return False
    for i, j in itertools.product(range(size), repeat=2):
        error = math.sqrt(
            float(covariance[i, i] * covariance[j, j] + covariance[i, j] ** 2) / _RUNS
        )
        if not _within(float(empirical[i, j]), float(covariance[i, j]), error):
            return False
    return True


def test_a_gaussian_sequence_is_drawn_given_the_bound_sequence() -> None:
    mean, covariance = _lg_joint()
    ys = LENGTH * 2
    gain = covariance[ys:, :ys] @ torch.linalg.inv(covariance[:ys, :ys])
    conditional_mean = mean[ys:] + gain @ (LG_Y.reshape(-1) - mean[:ys])
    conditional = covariance[ys:, ys:] - gain @ covariance[:ys, ys:]
    torch.manual_seed(4)
    recorded = trace(
        _program(LGSSM),
        torch.zeros(_RUNS, LENGTH, 1, dtype=_F64),
        observations=_observed({**LG_VALUES, "y": LG_Y.expand(_RUNS, LENGTH, 2)}),
    )
    draws = _site(recorded, "w").reshape(_RUNS, LENGTH)
    assert _moments_agree(draws, conditional_mean, conditional)
    assert not _moments_agree(draws, mean[ys:], covariance[ys:, ys:])


def test_gaussian_sequences_are_drawn_from_their_joint_law() -> None:
    mean, covariance = _lg_joint()
    torch.manual_seed(5)
    recorded = trace(
        _program(LGSSM),
        torch.zeros(_RUNS, LENGTH, 1, dtype=_F64),
        observations=_observed(LG_VALUES),
    )
    y = _site(recorded, "y").reshape(_RUNS, LENGTH * 2)
    w = _site(recorded, "w").reshape(_RUNS, LENGTH)
    draws = torch.cat([y, w], dim=1)
    assert _moments_agree(draws, mean, covariance)
    independent = covariance.clone()
    ys = LENGTH * 2
    independent[:ys, ys:] = 0.0
    independent[ys:, :ys] = 0.0
    assert not _moments_agree(draws, mean, independent)


# ---------------------------------------------------------------------------
# Refusals


def _response_law(program: MonadicProgram, name: str) -> Observe:
    found = [
        step
        for step in program.steps
        if isinstance(step, Observe) and step.names == (name,) and step.law is not None
    ]
    assert len(found) == 1
    return found[0]


@pytest.mark.parametrize(("source", "cell"), [(HMM, "hmm_step"), (LGSSM, "lg_step")])
def test_a_chain_sequence_has_no_law_per_row(source: str, cell: str) -> None:
    step = _response_law(_program(source), "w")
    assert step.law is not None
    with pytest.raises(ChainLawRefused) as refused:
        step.law.marginal({})
    assert refused.value.code == f"scan:marginal:law:{cell}"


_READ_BEFORE = LGSSM.replace(
    "        let ly = matmul(loading, s) + level\n",
    "        let ly = matmul(loading, s) + level + 0.0 * y\n",
)
_READ_AFTER = LGSSM.replace(
    "        let lw = matmul(other, s)\n",
    "        let lw = matmul(other, s) + 0.0 * y[0]\n",
)
_BOUND_BY_PROGRAM = _READ_BEFORE.replace(
    "spread : Real[Fin 1, Fin 1]) : Tick",
    "spread : Real[Fin 1, Fin 1], y : Real[Fin 2]) : Tick",
).replace("other, spread]", "other, spread, y]")


@pytest.mark.parametrize("source", [_READ_BEFORE, _READ_AFTER])
def test_a_cell_cannot_read_a_response_it_does_not_bind(source: str) -> None:
    with pytest.raises(
        QiecDiagnosticError, match="reads the input label 'y'"
    ) as refused:
        loads(source)
    assert refused.value.code == "qiec-program"


def test_a_scanning_program_cannot_bind_a_response_the_cell_observes() -> None:
    with pytest.raises(
        QiecDiagnosticError, match="observes 'y' at every position"
    ) as refused:
        loads(_BOUND_BY_PROGRAM)
    assert refused.value.code == "qiec-program"


def test_a_gaussian_sequence_has_no_draw_without_its_chain() -> None:
    step = _response_law(_program(LGSSM), "y")
    assert isinstance(step.morphism, MarginalizedFactor)
    sequence = step.morphism.base
    assert isinstance(sequence, GaussianSequence)
    with pytest.raises(ChainLawRefused) as refused:
        sequence.rsample(torch.zeros(1, LENGTH, 1, dtype=_F64))
    assert refused.value.code == "scan:marginal:draw:lg_step"
