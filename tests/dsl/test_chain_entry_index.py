"""An element of an object reads a tensor over that object.

A finite domain parameter, a marginalized latent and a class draw are
elements of finite types, and an element selects the axis of its type. A
marginalized chain runs its cell at the entries of its sequence and at the
states of the first state's distribution, so a static binder of the cell
that is its entry's or its state's object has their size. Each chain here is
checked against its forward algorithm, or Kalman filter, written in float64
in this file, on the reference machine and the compiled runtime at
``1e-12``, with a model that reads one table at the wrong index to show the
comparison can fail. The refusals pin their text and location.
"""

from __future__ import annotations

import math

import pytest
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.modeling import Model

_F64 = torch.float64
_TOLERANCE = 1e-12

POSITIONS = """\
object Values : Real 1

program step_cell[Saccade : Nat, State : Nat](k, z_prev) : Saccade * State -> State
    let row = logits[k, z_prev]
    let before = scores[k, z_prev]
    marginalize z : State <- Categorical(logits=row)
        score segment = before
        let center = centers[z]
        observe landing <- Normal(loc=center, scale=1.0)
    return z

define step_chain = scan(step_cell, init=start)

program stepped_chain[Saccade : Nat, State : Nat](start : Real[Fin State], scores : Real[Fin Saccade, Fin State], logits : Real[Fin Saccade, Fin State, Fin State], centers : Real[Fin State]) : Saccade -> Values
    let path <- apply step_chain [scores, logits, centers, start]
    let total = sum(start)
    return total

export stepped_chain
"""

START = torch.tensor([0.6, 0.4], dtype=_F64)
SCORES = torch.tensor([[0.1, 0.2], [0.3, 0.4], [-0.2, 0.5]], dtype=_F64)
LOGITS = torch.log(
    torch.tensor(
        [
            [[0.5, 0.5], [0.25, 0.75]],
            [[0.9, 0.1], [0.2, 0.8]],
            [[0.3, 0.7], [0.6, 0.4]],
        ],
        dtype=_F64,
    )
)
CENTERS = torch.tensor([0.0, 2.0], dtype=_F64)
LANDINGS = torch.tensor([0.5, 1.0, 1.7], dtype=_F64)


def _normal_log_density(x: float, loc: float) -> float:
    return -0.5 * math.log(2.0 * math.pi) - 0.5 * (x - loc) ** 2


def _positions_forward(*, centers_at_previous: bool) -> float:
    """The forward algorithm over positions ``k = 0, 1, 2``.

    The cell moves from ``i`` to ``j`` with ``logits[k, i, j]``, scores
    ``scores[k, i]``, and observes the landing from ``centers[j]``, or from
    ``centers[i]`` for the wrong model.
    """
    alpha = torch.log(START)
    for k in range(len(LANDINGS)):
        terms = torch.empty((2, 2), dtype=_F64)
        for i in range(2):
            moves = torch.log_softmax(LOGITS[k, i], dim=0)
            for j in range(2):
                center = CENTERS[i] if centers_at_previous else CENTERS[j]
                terms[i, j] = (
                    alpha[i]
                    + moves[j]
                    + SCORES[k, i]
                    + _normal_log_density(float(LANDINGS[k]), float(center))
                )
        alpha = torch.logsumexp(terms, dim=0)
    return float(torch.logsumexp(alpha, dim=0))


def _positions_data() -> dict[str, torch.Tensor]:
    return {
        "start": START,
        "scores": SCORES,
        "logits": LOGITS,
        "centers": CENTERS,
        "landing": LANDINGS,
    }


def test_a_cell_entry_of_its_own_binder_is_fixed_by_the_tables_it_reads() -> None:
    expected = _positions_forward(centers_at_previous=False)
    wrong = _positions_forward(centers_at_previous=True)
    assert abs(expected - wrong) > 1e-3
    order = torch.tensor([[0, 1, 2]])
    data = _positions_data()
    run = loads(POSITIONS).run(
        "stepped_chain", data={**data, "saccade": order[0]}, seed=0
    )
    assert run.log_joint is not None
    assert float(run.log_joint) == pytest.approx(expected, abs=_TOLERANCE)
    program = Model(POSITIONS, entry="stepped_chain").bind(data, input=order).program
    assert isinstance(program, MonadicProgram)
    compiled = float(program.log_joint(order, data)[0])
    assert compiled == pytest.approx(expected, abs=_TOLERANCE)


SYMBOLS_CHAIN = """\
object State : FinSet 2
object Symbol : FinSet 4
object Out : Real 1

program hmm_step(symbol, z_prev) : Symbol * State -> State
    let lift = bonus[symbol]
    marginalize z : State <- Categorical(probs=transition[z_prev])
        observe symbol <- Categorical(probs=emission[z])
        score b = lift
    return z

define chain = scan(hmm_step, init=start)

program hmm(start : Real[Fin 2], transition : Real[Fin 2, Fin 2], emission : Real[Fin 2, Fin 4], bonus : Real[Fin BONUS]) : Symbol -> Out
    let path <- apply chain [transition, emission, bonus, start]
    let total = sum(start)
    return total

export hmm
"""

SYMBOLS = (2, 0, 3, 3, 1)
INITIAL = torch.tensor([0.6, 0.4], dtype=_F64)
TRANSITION = torch.tensor([[0.85, 0.15], [0.25, 0.75]], dtype=_F64)
EMISSION = torch.tensor([[0.4, 0.3, 0.2, 0.1], [0.1, 0.2, 0.3, 0.4]], dtype=_F64)
BONUS = torch.tensor([0.25, -0.5, 1.0, 0.75], dtype=_F64)


def _symbols_forward(*, bonus_by_position: bool) -> float:
    """The forward algorithm over five symbols of a four-symbol alphabet.

    Each position adds ``bonus[symbol]``, or ``bonus[position]`` for the
    wrong model.
    """
    alpha = torch.log(INITIAL)
    for position, symbol in enumerate(SYMBOLS):
        lift = BONUS[position % 4] if bonus_by_position else BONUS[symbol]
        alpha = (
            torch.logsumexp(alpha[:, None] + torch.log(TRANSITION), dim=0)
            + torch.log(EMISSION[:, symbol])
            + lift
        )
    return float(torch.logsumexp(alpha, dim=0))


def test_an_entry_reads_a_table_over_its_alphabet_not_the_positions() -> None:
    assert len(SYMBOLS) != len(BONUS)
    expected = _symbols_forward(bonus_by_position=False)
    wrong = _symbols_forward(bonus_by_position=True)
    assert abs(expected - wrong) > 1e-3
    source = SYMBOLS_CHAIN.replace("BONUS", "4")
    data = {
        "start": INITIAL,
        "transition": TRANSITION,
        "emission": EMISSION,
        "bonus": BONUS,
    }
    symbols = torch.tensor([list(SYMBOLS)])
    run = loads(source).run("hmm", data={**data, "symbol": symbols[0]}, seed=0)
    assert run.log_joint is not None
    assert float(run.log_joint) == pytest.approx(expected, abs=_TOLERANCE)
    program = Model(source, entry="hmm").bind(data, input=symbols).program
    assert isinstance(program, MonadicProgram)
    compiled = float(program.log_joint(symbols, data)[0])
    assert compiled == pytest.approx(expected, abs=_TOLERANCE)


def test_a_table_passed_over_the_positions_is_refused_naming_its_read() -> None:
    source = SYMBOLS_CHAIN.replace("BONUS", "5")
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source).qiec
    assert str(raised.value).startswith("<source>:6:21: [qiec-axis] ")
    assert ("an index of type Fin 4 selects none of this tensor's axes [Fin 5]") in str(
        raised.value
    )


GAUSSIAN_POSITIONS = """\
object Tick : Real 1
object State : Real 1

program g_step[Step : Nat](k, s_prev) : Step * State -> State
    let d = drift[k]
    let center = s_prev + d
    marginalize s : State <- Normal(loc=center, scale=0.5)
        observe y <- Normal(loc=s, scale=0.3)
    return s

define chain = scan(g_step, init=s0)

program walk[Step : Nat](drift : Real[Fin Step], s0 : Real[Fin 1]) : Step -> Tick
    let path <- apply chain [drift, s0]
    let w <- sample Normal(loc=0.0, scale=1.0)
    return w

export walk
"""

DRIFT = torch.tensor([0.2, -0.1, 0.4], dtype=_F64)
READINGS = torch.tensor([[0.1], [0.3], [0.2]], dtype=_F64)
FIRST = torch.tensor([0.05], dtype=_F64)


def _kalman(*, drift_reversed: bool) -> float:
    """The Kalman filter's log marginal of the readings.

    The state moves by ``drift[k]``, or by ``drift[2 - k]`` for the wrong
    model, with spread ``0.5`` and is read with spread ``0.3``.
    """
    mean, variance, total = float(FIRST[0]), 0.0, 0.0
    for k in range(len(DRIFT)):
        step = DRIFT[len(DRIFT) - 1 - k] if drift_reversed else DRIFT[k]
        mean, variance = mean + float(step), variance + 0.25
        spread = variance + 0.09
        residual = float(READINGS[k, 0]) - mean
        total += -0.5 * (math.log(2.0 * math.pi * spread) + residual**2 / spread)
        gain = variance / spread
        mean, variance = mean + gain * residual, (1.0 - gain) * variance
    return total


def test_a_gaussian_cell_entry_of_its_own_binder_is_fixed_by_its_tables() -> None:
    expected = _kalman(drift_reversed=False)
    wrong = _kalman(drift_reversed=True)
    assert abs(expected - wrong) > 1e-3
    # The program's own draw ``w`` is held at 0.
    prior = -0.5 * math.log(2.0 * math.pi)
    order = torch.tensor([[0, 1, 2]])
    data = {"drift": DRIFT, "s0": FIRST, "y": READINGS}
    run = loads(GAUSSIAN_POSITIONS).run(
        "walk", data={**data, "step": order[0]}, sites={"w": 0.0}, seed=0
    )
    assert run.log_joint is not None
    assert float(run.log_joint) - prior == pytest.approx(expected, abs=_TOLERANCE)
    program = Model(GAUSSIAN_POSITIONS, entry="walk").bind(data, input=order).program
    assert isinstance(program, MonadicProgram)
    compiled = float(
        program.log_joint(order, {**data, "w": torch.zeros(1, dtype=_F64)})[0]
    )
    assert compiled - prior == pytest.approx(expected, abs=_TOLERANCE)


def test_a_chain_over_another_object_than_its_cell_reads_is_refused() -> None:
    source = "object Position : FinSet 1\n" + POSITIONS.replace(
        "Saccade -> Values", "Position -> Values"
    )
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source).qiec
    assert str(raised.value).startswith("<source>:16:4: [qiec-chain-entry] ")
    assert (
        "the scan passes 'logits' with extent Saccade at axis 0, but the cell "
        "'step_cell' reads it by 'k', an index of 'Fin 1', whose extent is 1"
    ) in str(raised.value)


def test_a_chain_whose_cell_names_another_entry_object_is_refused() -> None:
    source = "object Position : FinSet 1\n" + POSITIONS.replace(
        "program step_cell[Saccade : Nat, State : Nat](k, z_prev) : Saccade * State",
        "program step_cell[State : Nat](k, z_prev) : Position * State",
    )
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source).qiec
    assert (
        "the type of an entry of the sequence is Fin Saccade and the type of 'k' is Fin 1"
    ) in str(raised.value)


LITERAL_STATES = """\
object Visit : FinSet 1
object Steps : FinSet 3

object Values : Real 1

program step_cell[State : Nat](k, z_prev) : Steps * State -> State
    let row = logits[k, z_prev]
    marginalize z : State <- Categorical(logits=row)
        let center = centers[z]
        observe landing <- Normal(loc=center, scale=1.0)
    return z

define step_chain = scan(step_cell, init=start)

program stepped_chain(start : Real[Fin 2], logits : Real[Fin 3, Fin 2, Fin 2], centers : Real[Fin 2]) : Steps -> Values
    let path <- apply step_chain [logits, centers, start]
    let total = sum(start)
    return total

export stepped_chain
"""


def test_a_literal_table_read_by_a_state_binder_takes_the_chain_s_states() -> None:
    expected = _positions_forward_without_scores()
    order = torch.tensor([[0, 1, 2]])
    data = {"start": START, "logits": LOGITS, "centers": CENTERS, "landing": LANDINGS}
    run = loads(LITERAL_STATES).run(
        "stepped_chain", data={**data, "steps": order[0]}, seed=0
    )
    assert run.log_joint is not None
    assert float(run.log_joint) == pytest.approx(expected, abs=_TOLERANCE)


def _positions_forward_without_scores() -> float:
    alpha = torch.log(START)
    for k in range(len(LANDINGS)):
        moves = torch.log_softmax(LOGITS[k], dim=1)
        emitted = torch.tensor(
            [_normal_log_density(float(LANDINGS[k]), float(c)) for c in CENTERS],
            dtype=_F64,
        )
        alpha = torch.logsumexp(alpha[:, None] + moves, dim=0) + emitted
    return float(torch.logsumexp(alpha, dim=0))


def test_a_literal_table_read_by_a_smaller_object_is_refused_at_the_read() -> None:
    source = LITERAL_STATES.replace(
        "object Steps : FinSet 3", "object Steps : FinSet 1"
    )
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source).qiec
    assert str(raised.value).startswith("<source>:7:21: [qiec-axis] ")
    assert (
        "an index of type Fin 1 selects none of this tensor's axes "
        "[Fin 3, Fin 2, Fin 2]"
    ) in str(raised.value)


def test_an_entry_binder_no_table_reads_is_fixed_by_the_sequence() -> None:
    source = "object Steps : FinSet 3\n" + (
        POSITIONS.replace("    let before = scores[k, z_prev]\n", "")
        .replace(
            "    let row = logits[k, z_prev]\n",
            "    let row = transition[z_prev]\n",
        )
        .replace("        score segment = before\n", "")
        .replace(
            "scores : Real[Fin Saccade, Fin State], logits : "
            "Real[Fin Saccade, Fin State, Fin State]",
            "transition : Real[Fin State, Fin State]",
        )
        .replace(
            "stepped_chain[Saccade : Nat, State : Nat]", "stepped_chain[State : Nat]"
        )
        .replace("Saccade -> Values", "Steps -> Values")
        .replace("[scores, logits, centers, start]", "[transition, centers, start]")
    )
    # Every position moves with the same table, so the chain equals the one
    # whose positions each hold it.
    data = {
        "start": START,
        "transition": LOGITS[1],
        "centers": CENTERS,
        "landing": LANDINGS,
    }
    run = loads(source).run(
        "stepped_chain", data={**data, "steps": torch.tensor([0, 1, 2])}, seed=0
    )
    repeated = loads(LITERAL_STATES).run(
        "stepped_chain",
        data={
            "start": START,
            "logits": LOGITS[1].expand(3, 2, 2),
            "centers": CENTERS,
            "landing": LANDINGS,
            "steps": torch.tensor([0, 1, 2]),
        },
        seed=0,
    )
    assert run.log_joint is not None and repeated.log_joint is not None
    assert float(run.log_joint) == pytest.approx(
        float(repeated.log_joint), abs=_TOLERANCE
    )


MIXTURE = """\
object Row : FinSet 3
object Class : FinSet 2
object Out : Real 1

program mixture(pi : Real[Fin 2]) : Row -> Out
    marginalize z : Class <- Categorical(probs=pi)
        let level = levels[z]
        observe y : Row <- Normal(loc=level, scale=1.0)
    let total = sum(pi)
    return total

export mixture
"""

PI = torch.tensor([0.3, 0.7], dtype=_F64)
POINTS = torch.tensor([0.1, 0.9, 0.4], dtype=_F64)


def test_a_host_table_read_by_a_latent_is_bound_at_the_latent_s_extent() -> None:
    levels = torch.tensor([0.0, 1.0], dtype=_F64)
    expected = float(
        torch.logsumexp(
            torch.log(PI)
            + torch.tensor(
                [
                    sum(_normal_log_density(float(y), float(level)) for y in POINTS)
                    for level in levels
                ],
                dtype=_F64,
            ),
            dim=0,
        )
    )
    data = {"pi": PI, "levels": levels, "y": POINTS}
    run = loads(MIXTURE).run("mixture", data=data, seed=0)
    assert run.log_joint is not None
    assert float(run.log_joint) == pytest.approx(expected, abs=_TOLERANCE)
    program = Model(MIXTURE, entry="mixture").bind(data).program
    compiled = float(program.log_joint(torch.zeros((1, 1), dtype=_F64), data).sum())
    assert compiled == pytest.approx(expected, abs=_TOLERANCE)


def test_a_host_table_bound_at_another_extent_is_refused_at_bind() -> None:
    data = {"pi": PI, "levels": torch.tensor([0.0, 1.0, 2.0], dtype=_F64), "y": POINTS}
    with pytest.raises(Exception) as reference:
        loads(MIXTURE).run("mixture", data=data, seed=0)
    assert "argument 1 (levels) does not inhabit Real[Fin 2]" in str(reference.value)
    with pytest.raises(ValueError) as compiled:
        Model(MIXTURE, entry="mixture").bind(data)
    message = str(compiled.value)
    assert (
        "host datum 'levels' has shape (3,), but the checked program reads it "
        "at type Real[Fin 2], of shape (2,)"
    ) in message
    assert "line 6, col 4" in message


def test_a_declared_table_read_by_a_smaller_object_is_refused_at_the_read() -> None:
    source = MIXTURE.replace(
        "program mixture(pi : Real[Fin 2]) : Row -> Out",
        "program mixture(pi : Real[Fin 2], levels : Real[Fin 5]) : Row -> Out",
    )
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source).qiec
    assert str(raised.value).startswith("<source>:7:27: [qiec-axis] ")
    assert ("an index of type Fin 2 selects none of this tensor's axes [Fin 5]") in str(
        raised.value
    )


PLAIN_SCAN_BLOCK = """\
object Sym : FinSet 2
object Val : Real 1
object Class : FinSet 2

program cell(x_t, h_prev) : Sym * Val -> Val
    let h <- sample Normal(loc=h_prev, scale=1.0)
    marginalize z : Class <- Categorical(probs=pi)
        let row = emission[z]
        observe x_t <- Categorical(probs=row)
    return h

define run_all = scan(cell, init=h0)

program walk(pi : Real[Fin 2], emission : Real[Fin 2, Fin 2]) : Sym -> Val
    let h0 <- sample Normal(loc=0.0, scale=1.0)
    let final <- apply run_all [pi, emission, h0]
    return final

export walk
"""

MIXING = torch.tensor([0.3, 0.7], dtype=_F64)
EMITTING = torch.tensor([[0.9, 0.1], [0.2, 0.8]], dtype=_F64)
EMITTED = (0, 1, 1, 0)
WALKED = (0.1, -0.3, 0.4, 0.2)


def _plain_scan_joint(*, emission_by_symbol: bool) -> float:
    """The walk's joint with each symbol's class summed out.

    Each position draws ``h`` around the previous one and observes its
    symbol from ``emission[z]`` mixed over ``pi``, or from ``emission``'s
    column read at the class for the wrong model.
    """
    total = _normal_log_density(0.05, 0.0)
    previous = 0.05
    for symbol, value in zip(EMITTED, WALKED, strict=True):
        rows = EMITTING.T if emission_by_symbol else EMITTING
        mixed = sum(float(MIXING[c] * rows[c, symbol]) for c in range(2))
        total += _normal_log_density(value, previous) + math.log(mixed)
        previous = value
    return total


def test_a_block_read_in_a_plain_scan_cell_fixes_its_latent_s_classes() -> None:
    expected = _plain_scan_joint(emission_by_symbol=False)
    wrong = _plain_scan_joint(emission_by_symbol=True)
    assert abs(expected - wrong) > 1e-3
    run = loads(PLAIN_SCAN_BLOCK).run(
        "walk",
        data={"pi": MIXING, "emission": EMITTING, "sym": EMITTED},
        sites={"h0": 0.05, "h": torch.tensor([[v] for v in WALKED], dtype=_F64)},
        seed=0,
    )
    assert run.log_joint is not None
    assert float(run.log_joint) == pytest.approx(expected, abs=_TOLERANCE)
