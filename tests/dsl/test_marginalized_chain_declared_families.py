"""A declared family observed inside a marginalized chain, and declared parameters by type.

A marginalized chain's block observes one value per position from any family
whose arguments are given at one state, a ``distribution`` declaration
included. Its log marginal likelihood is the forward algorithm over the
declared ``log_density`` at each state, on the compiled runtime and on the
reference machine, with gradients reaching the parameters the density reads.

A declared parameter takes the carrier of its declared type unless an option
constrains it, so an ``Int`` parameter takes an integer such as a state's
index, and an option constraining another type than the parameter's is
refused.

The oracles are written here in float64: the forward algorithm over the
declared density, and the same chain observed through a built-in family with
the same density. Both runtimes run in float64 and are compared at
``abs=1e-9``; each comparison is paired with a wrong model the same tolerance
rejects.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributions as D

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.dsl.parser import parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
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


# The declared family reads one entry of a row of probabilities at the
# state its ``Int`` parameter names.
SWITCHING = """
object State : FinSet 2
object Row : Real 2
object Out : Real 1

distribution Evidence(state : Int) : Real[Fin 2]
    define log_density(row : Real[Fin 2]) : Real !{} =
        return log_probability(row[state])

program switch_step(row, z_prev) : Row * State -> State
    marginalize z : State <- Categorical(probs=transition[z_prev])
        let position = int(z)
        observe row <- Evidence(state=position)
    return z

define chain = scan(switch_step, init=start)

program switching(initial : Real[Fin 2], transition : Real[Fin 2, Fin 2]) : Row -> Out
    let path <- apply chain [transition, start = initial]
    let level = sum(initial)
    return level

export switching
"""

INITIAL = torch.tensor([0.3, 0.7], dtype=_F64)
TRANSITION = torch.tensor([[0.8, 0.2], [0.35, 0.65]], dtype=_F64)
ROWS = torch.tensor([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4], [0.3, 0.7]], dtype=_F64)
SWITCHING_MARGINAL = -3.2580103897323527


def _host(value: torch.Tensor) -> tuple:
    return tuple(
        tuple(item) if isinstance(item, list) else item for item in value.tolist()
    )


def _forward(
    start: torch.Tensor, transition: torch.Tensor, emissions: torch.Tensor
) -> torch.Tensor:
    """The log-space forward algorithm over emissions ``(T, K)`` in log space."""
    log_alpha = torch.log(start)
    for emission in emissions:
        log_alpha = (
            torch.logsumexp(log_alpha[:, None] + torch.log(transition), dim=0)
            + emission
        )
    return torch.logsumexp(log_alpha, dim=0)


def test_the_pinned_switching_marginal_is_the_forward_algorithm() -> None:
    oracle = float(_forward(INITIAL, TRANSITION, torch.log(ROWS)))
    assert oracle == pytest.approx(SWITCHING_MARGINAL, abs=1e-12)


def test_a_declared_family_with_an_int_parameter_in_a_chain_on_both_runtimes() -> None:
    program = loads(SWITCHING)
    compiled = _compiled(program).log_joint(
        ROWS.reshape(1, 4, 2), {"initial": INITIAL, "transition": TRANSITION}
    )
    run = program.run(
        "switching",
        data={
            "row": _host(ROWS),
            "initial": _host(INITIAL),
            "transition": _host(TRANSITION),
        },
        seed=0,
    )
    assert float(compiled[0]) == pytest.approx(SWITCHING_MARGINAL, abs=_TOLERANCE)
    assert _scored(run) == pytest.approx(SWITCHING_MARGINAL, abs=_TOLERANCE)
    # Emissions read at the previous state rather than the next.
    previous = float(
        torch.logsumexp(
            torch.log(INITIAL) + _backward_from_previous(torch.log(ROWS), TRANSITION),
            dim=0,
        )
    )
    assert abs(float(compiled[0]) - previous) > _TOLERANCE
    assert abs(_scored(run) - previous) > _TOLERANCE


def _backward_from_previous(
    emissions: torch.Tensor, transition: torch.Tensor
) -> torch.Tensor:
    """log p(rows | z_0 = i) for a chain whose rows are emitted by the previous state."""
    log_beta = torch.zeros(transition.shape[0], dtype=transition.dtype)
    for emission in reversed(emissions):
        log_beta = emission + torch.logsumexp(
            torch.log(transition) + log_beta[None, :], dim=1
        )
    return log_beta


# A declared Gaussian density, beside the built-in family it restates.
EMISSIONS = """
object State : FinSet 2
object Cov : Real 1
object Out : Real 1

distribution Emit(state : Int, centers : Real[Fin 2], spread : Real) [spread=positive] : Real
    define log_density(y : Real) : Real !{} =
        let u = (y - centers[state]) / spread
        return -0.5 * u * u - log(spread) - 0.9189385332046727

program step(u, z_prev) : Cov * State -> State
    marginalize z : State <- Categorical(probs=transition[z_prev])
        let position = int(z)
        observe y <- EMISSION
    return z

define chain = scan(step, init=start)

program model(start : Real[Fin 2], transition : Real[Fin 2, Fin 2], centers : Real[Fin 2]) : Cov -> Out
    let path <- apply chain [transition, centers, start]
    let level = sum(start)
    return level

export model
"""
DECLARED = "Emit(state=position, centers=centers, spread=0.5)"
BUILT_IN = "Normal(loc=centers[z], scale=0.5)"
START = torch.tensor([0.4, 0.6], dtype=_F64)
MOVES = torch.tensor([[0.7, 0.3], [0.25, 0.75]], dtype=_F64)
CENTERS = (-0.5, 1.0)
OBSERVED = torch.tensor([0.2, 1.1, -0.3, 0.9, 1.4], dtype=_F64)


def _emission_oracle(centers: torch.Tensor) -> torch.Tensor:
    emissions = torch.stack(
        [D.Normal(centers, 0.5).log_prob(value) for value in OBSERVED]
    )
    return _forward(START, MOVES, emissions)


def _compiled_with_gradient(emission: str) -> tuple[float, torch.Tensor]:
    program = loads(EMISSIONS.replace("EMISSION", emission))
    centers = torch.tensor(CENTERS, dtype=_F64, requires_grad=True)
    log_joint = _compiled(program).log_joint(
        torch.zeros(1, 5, 1, dtype=_F64),
        {
            "start": START,
            "transition": MOVES,
            "centers": centers,
            "y": OBSERVED.reshape(1, 5),
        },
    )
    (gradient,) = torch.autograd.grad(log_joint.sum(), centers)
    return float(log_joint[0]), gradient


def _reference(emission: str) -> float:
    program = loads(EMISSIONS.replace("EMISSION", emission))
    run = program.run(
        "model",
        data={
            "cov": tuple((0.0,) for _ in range(5)),
            "y": _host(OBSERVED),
            "start": _host(START),
            "transition": _host(MOVES),
            "centers": CENTERS,
        },
        seed=0,
    )
    return _scored(run)


def test_a_declared_density_matches_the_built_in_family_and_the_oracle() -> None:
    centers = torch.tensor(CENTERS, dtype=_F64, requires_grad=True)
    oracle = _emission_oracle(centers)
    (oracle_gradient,) = torch.autograd.grad(oracle, centers)
    declared, declared_gradient = _compiled_with_gradient(DECLARED)
    built_in, built_in_gradient = _compiled_with_gradient(BUILT_IN)
    assert declared == pytest.approx(float(oracle), abs=_TOLERANCE)
    assert built_in == pytest.approx(float(oracle), abs=_TOLERANCE)
    assert _reference(DECLARED) == pytest.approx(float(oracle), abs=_TOLERANCE)
    assert _reference(BUILT_IN) == pytest.approx(float(oracle), abs=_TOLERANCE)
    torch.testing.assert_close(declared_gradient, oracle_gradient, rtol=0, atol=1e-9)
    torch.testing.assert_close(built_in_gradient, oracle_gradient, rtol=0, atol=1e-9)
    # The gradient is not zero, and the centres swapped give another model.
    assert float(declared_gradient.abs().min()) > 1e-3
    swapped = float(_emission_oracle(torch.tensor(CENTERS[::-1], dtype=_F64)))
    assert abs(declared - swapped) > _TOLERANCE


# Outside a chain: an ordinary draw and an ordinary marginalized block.
ORDINARY = """
object State : FinSet 2
object Row : FinSet 3

distribution Emit(state : Int, centers : Real[Fin 2], spread : Real) [spread=positive] : Real
    define log_density(y : Real) : Real !{} =
        let u = (y - centers[state]) / spread
        return -0.5 * u * u - log(spread) - 0.9189385332046727

program model(centers : Real[Fin 2], prior : Real[Fin 2]) : Row -> State
    let z <- sample Categorical(probs=prior)
    let position = int(z)
    observe y <- Emit(state=position, centers=centers, spread=0.5)
    return z

export model
"""

BLOCK = """
object State : FinSet 2
object Row : FinSet 3

distribution Emit(state : Int, centers : Real[Fin 2], spread : Real) [spread=positive] : Real
    define log_density(y : Real) : Real !{} =
        let u = (y - centers[state]) / spread
        return -0.5 * u * u - log(spread) - 0.9189385332046727

object Values : Real 1

program model(centers : Real[Fin 2], prior : Real[Fin 2]) : Row -> Values
    marginalize z : State <- Categorical(probs=prior)
        let position = int(z)
        observe y <- Emit(state=position, centers=centers, spread=0.5)
    let w <- sample Normal(loc=0.0, scale=1.0)
    return w

export model
"""
PRIOR = torch.tensor([0.3, 0.7], dtype=_F64)
POINT = 0.8


def test_an_int_parameter_takes_a_drawn_state_in_an_ordinary_program() -> None:
    program = loads(ORDINARY)
    centers = torch.tensor(CENTERS, dtype=_F64)
    expected = float(
        D.Categorical(probs=PRIOR).log_prob(torch.tensor(1))
        + D.Normal(centers[1], 0.5).log_prob(torch.tensor(POINT, dtype=_F64))
    )
    compiled = _compiled(program).log_joint(
        torch.zeros(1, 1),
        {
            "z": torch.tensor([1]),
            "centers": centers,
            "prior": PRIOR,
            "y": torch.tensor([POINT], dtype=_F64),
        },
    )
    run = program.run(
        "model",
        data={"centers": CENTERS, "prior": _host(PRIOR), "y": POINT},
        sites={"z": 1},
        seed=0,
    )
    assert float(compiled[0]) == pytest.approx(expected, abs=_TOLERANCE)
    assert _scored(run) == pytest.approx(expected, abs=_TOLERANCE)
    other = float(
        D.Categorical(probs=PRIOR).log_prob(torch.tensor(1))
        + D.Normal(centers[0], 0.5).log_prob(torch.tensor(POINT, dtype=_F64))
    )
    assert abs(float(compiled[0]) - other) > _TOLERANCE


def test_a_marginalized_block_lays_a_vector_parameter_beside_numbers() -> None:
    program = loads(BLOCK)
    centers = torch.tensor(CENTERS, dtype=_F64)
    point = torch.tensor(POINT, dtype=_F64)
    expected = float(
        torch.logsumexp(torch.log(PRIOR) + D.Normal(centers, 0.5).log_prob(point), 0)
        + D.Normal(0.0, 1.0).log_prob(torch.tensor(0.0, dtype=_F64))
    )
    compiled = _compiled(program).log_joint(
        torch.zeros(1, 1),
        {
            "w": torch.tensor([0.0], dtype=_F64),
            "centers": centers,
            "prior": PRIOR,
            "y": torch.tensor([POINT], dtype=_F64),
        },
    )
    run = program.run(
        "model",
        data={"centers": CENTERS, "prior": _host(PRIOR), "y": POINT},
        sites={"w": 0.0},
        seed=0,
    )
    assert float(compiled[0]) == pytest.approx(expected, abs=_TOLERANCE)
    assert _scored(run) == pytest.approx(expected, abs=_TOLERANCE)


# A declared bijector's Int parameter takes an integer.
SHIFTED = """
bijector Shift(k : Int) : Real -> Real
    define forward(x : Real) : Real !{} =
        return x + k
    define inverse(y : Real) : Real !{} =
        return y - k
    define log_abs_det_jacobian(x : Real) : Real !{} =
        return 0.0

object Row : FinSet 3

object Values : Real 1

program fit(y : Real[Fin Row]) : Row -> Values
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- Transformed(base=Normal(loc=mu, scale=1.0), transforms=[Shift(k=2)])
    return mu

export fit
"""


def test_a_declared_bijector_takes_an_int_parameter_on_both_runtimes() -> None:
    values = torch.tensor([0.5, 1.0, 2.5], dtype=_F64)
    location = 0.25
    expected = float(
        D.Normal(0.0, 1.0).log_prob(torch.tensor(location, dtype=_F64))
        + D.Normal(location, 1.0).log_prob(values - 2.0).sum()
    )
    program = loads(SHIFTED)
    compiled = _compiled(program).log_joint(
        torch.zeros(1, 1),
        {"mu": torch.tensor([location], dtype=_F64), "y": values.reshape(1, 3)},
    )
    run = program.run("fit", data={"y": _host(values)}, sites={"mu": location}, seed=0)
    assert float(compiled[0]) == pytest.approx(expected, abs=_TOLERANCE)
    # The reference machine scores the Int shift exactly as it scores the
    # same shift declared Real.
    real = loads(SHIFTED.replace("k : Int", "k : Real").replace("k=2)", "k=2.0)"))
    real_run = real.run(
        "fit", data={"y": _host(values)}, sites={"mu": location}, seed=0
    )
    assert _scored(run) == _scored(real_run)
    assert _scored(run) == pytest.approx(expected, abs=_TOLERANCE)
    unshifted = float(
        D.Normal(0.0, 1.0).log_prob(torch.tensor(location, dtype=_F64))
        + D.Normal(location, 1.0).log_prob(values).sum()
    )
    assert abs(float(compiled[0]) - unshifted) > _TOLERANCE
    assert abs(_scored(run) - unshifted) > _TOLERANCE


# ---------------------------------------------------------------------------
# Refusals


def _refusal(source: str) -> QiecDiagnosticError:
    with pytest.raises(QiecDiagnosticError) as raised:
        lower_qvr_to_qiec(parse(source))
    return raised.value


def test_a_constraint_of_another_type_than_a_family_parameter_is_refused() -> None:
    error = _refusal(
        """
distribution Bad(state : Int, centers : Real[Fin 2]) [state=positive] : Real
    define log_density(y : Real) : Real !{} =
        return 0.0 - y * y + centers[state]
"""
    )
    assert error.code == "qiec-declared-law"
    assert "parameter 'state' of 'Bad' is declared Int" in str(error)
    assert "state=positive constrains Real values" in str(error)


def test_a_constraint_of_another_type_than_a_bijector_parameter_is_refused() -> None:
    error = _refusal(
        """
bijector Lift(k : Real) [k=nonnegative_integer] : Real -> Real
    define forward(x : Real) : Real !{} =
        return x + k
    define inverse(y : Real) : Real !{} =
        return y - k
    define log_abs_det_jacobian(x : Real) : Real !{} =
        return 0.0
"""
    )
    assert error.code == "qiec-declared-law"
    assert "parameter 'k' of 'Lift' is declared Real" in str(error)
    assert "k=nonnegative_integer constrains Int values" in str(error)


def test_a_declared_transition_without_a_message_algebra_is_refused() -> None:
    """A declared family declares no message algebra, so it cannot move the state."""
    source = """
object State : FinSet 2
object Row : Real 2
object Out : Real 1

distribution Move(previous : Int) : Int
    define log_density(next : Int) : Real !{} =
        return 0.0 - 0.6931471805599453

program switch_step(row, z_prev) : Row * State -> State
    marginalize z : State <- Move(previous=z_prev)
        observe row <- Normal(loc=0.0, scale=1.0)
    return z

define chain = scan(switch_step, init=start)

program switching(initial : Real[Fin 2]) : Row -> Out
    let path <- apply chain [start = initial]
    let level = sum(initial)
    return level
"""
    error = _refusal(source)
    assert "'Move', which declares no message algebra" in str(error)
