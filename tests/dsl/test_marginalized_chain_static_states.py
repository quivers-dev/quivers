"""A marginalized chain whose states are a static binder of its cell.

A chain cell ``program switch_step[S : Nat](symbol, z_prev) : Symbol * S -> S``
sums states whose number is a program's static ``Nat``, fixed when the
scanning program runs by the probabilities of its first state. The chain's
log marginal likelihood is the forward algorithm over that many states, on the
reference machine and on the compiled runtime, and equals the chain over a
declared finite set of the same size.

The oracle is the log-space forward algorithm written here in float64. Both
runtimes run in float64 and are compared with pinned values at ``abs=1e-9``;
each comparison is paired with a wrong model, the emissions read at the
previous state, that the same tolerance rejects.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.modeling import Model
from quivers.qiec.entries import HostValue
from quivers.testing.runner import run_module

_F64 = torch.float64
_TOLERANCE = 1e-9

# The chain of the package's two-state recording at a state count the
# scanning program's static binder gives.
T03H = """\
object Symbol : FinSet 2

object Values : Real 1

program switch_step[S : Nat](symbol, z_prev) : Symbol * S -> S
    marginalize z : S <- Categorical(probs=transition[z_prev])
        observe symbol <- Categorical(probs=emission[z])
    return z

define chain = scan(switch_step, init=start)

program switching[S : Nat](initial : Real[Fin S], transition : Real[Fin S, Fin S], emission : Real[Fin S, Fin 2]) : Symbol -> Values
    let path <- apply chain [transition, emission, start = initial]
    let level = sum(initial)
    return level
"""

# The chain's evidence read through a handler, against the forward
# recursion over the per-state likelihoods, at any number of states.
EVIDENCE = """
handler weigh[A : Type] for Score : A -> A * Real with (total : Real) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return (x, total)
    add(w : LogWeight) resumes 1 =>
        resume() with (total + weight_value(w))

define switching_weight[State : Nat, Time : Nat](symbols : Int[Fin Time], initial : Real[Fin State], transition : Real[Fin State, Fin State], emission : Real[Fin State, Fin 2]) : Real * Real !{} =
    handle score with weigh[Real](0.0) in
        switching[State, Time](symbols, initial, transition, emission)

define chain_evidence[State : Nat, Time : Nat](symbols : Int[Fin Time], initial : Real[Fin State], transition : Real[Fin State, Fin State], emission : Real[Fin State, Fin 2]) : Real !{} =
    let run <- switching_weight[State, Time](symbols, initial, transition, emission)
    return run[1]

define forward_step[State : Nat](transition : Real[Fin State, Fin State], filter : Real[Fin State], likelihood : Real[Fin State]) : Real[Fin State] !{} =
    let predicted = matmul(filter, transition)
    return predicted * likelihood

define forward_log_likelihood[State : Nat, Time : Nat](initial : Real[Fin State], transition : Real[Fin State, Fin State], likelihoods : Real[Fin Time, Fin State]) : Real !{} =
    let last <- fold(likelihoods, initial, filter -> row -> forward_step(transition, filter, row))
    return log(sum(last))

define agreement[State : Nat, Time : Nat](symbols : Int[Fin Time], initial : Real[Fin State], transition : Real[Fin State, Fin State], emission : Real[Fin State, Fin 2]) : Real !{} =
    let likelihoods = for t : Fin Time, j : Fin State. emission[j, symbols[t]]
    let chain <- chain_evidence[State, Time](symbols, initial, transition, emission)
    let forward <- forward_log_likelihood[State, Time](initial, transition, likelihoods)
    return chain - forward

define two_states() : Real !{} =
    agreement[2, 5]([0, 1, 1, 0, 1], [0.6, 0.4], [[0.85, 0.15], [0.25, 0.75]], [[0.9, 0.1], [0.3, 0.7]])

define three_states() : Real !{} =
    agreement[3, 5]([0, 1, 1, 0, 1], [0.2, 0.5, 0.3], [[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.3, 0.3, 0.4]], [[0.9, 0.1], [0.4, 0.6], [0.2, 0.8]])

test "the chain over two states is the forward recursion" [numbers=float64] =
    expect two_states() == 0.0 within 1e-12

test "the chain over three states is the forward recursion" [numbers=float64] =
    expect three_states() == 0.0 within 1e-12
"""

SYMBOLS = (0, 1, 1, 0, 1)

MODELS: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {
    2: (
        torch.tensor([0.6, 0.4], dtype=_F64),
        torch.tensor([[0.85, 0.15], [0.25, 0.75]], dtype=_F64),
        torch.tensor([[0.9, 0.1], [0.3, 0.7]], dtype=_F64),
    ),
    3: (
        torch.tensor([0.2, 0.5, 0.3], dtype=_F64),
        torch.tensor([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.3, 0.3, 0.4]], dtype=_F64),
        torch.tensor([[0.9, 0.1], [0.4, 0.6], [0.2, 0.8]], dtype=_F64),
    ),
}

MARGINALS = {2: -4.382146182619452, 3: -3.764536971670198}


def _forward(
    initial: torch.Tensor, transition: torch.Tensor, emission: torch.Tensor
) -> torch.Tensor:
    """The log-space forward algorithm: ``z_0 ~ initial``, then move and emit.

    Each Categorical's probabilities are normalized, as the family
    normalizes them, so the gradients are those of the chain's density.
    """
    log_alpha = torch.log(initial / initial.sum())
    moves = torch.log(transition / transition.sum(-1, keepdim=True))
    emits = torch.log(emission / emission.sum(-1, keepdim=True))
    for symbol in SYMBOLS:
        log_alpha = (
            torch.logsumexp(log_alpha[:, None] + moves, dim=0) + emits[:, symbol]
        )
    return torch.logsumexp(log_alpha, dim=0)


def _emitted_before_moving(
    initial: torch.Tensor, transition: torch.Tensor, emission: torch.Tensor
) -> float:
    """A wrong model: each symbol emitted by the state before the move."""
    log_alpha = torch.log(initial)
    for symbol in SYMBOLS:
        log_alpha = torch.logsumexp(
            (log_alpha + torch.log(emission[:, symbol]))[:, None]
            + torch.log(transition),
            dim=0,
        )
    return float(torch.logsumexp(log_alpha, dim=0))


def _data(states: int) -> dict[str, torch.Tensor]:
    initial, transition, emission = MODELS[states]
    return {"initial": initial, "transition": transition, "emission": emission}


def _host(states: int) -> dict[str, HostValue]:
    return {"symbol": torch.tensor(SYMBOLS), **_data(states)}


def _literal(states: int) -> str:
    """The same chain over a declared finite set of ``states`` states."""
    return f"""\
object Symbol : FinSet 2
object States : FinSet {states}

program switch_step(symbol, z_prev) : Symbol * States -> States
    marginalize z : States <- Categorical(probs=transition[z_prev])
        observe symbol <- Categorical(probs=emission[z])
    return z

define chain = scan(switch_step, init=start)

program switching(initial : Real[Fin {states}], transition : Real[Fin {states}, Fin {states}], emission : Real[Fin {states}, Fin 2]) : Symbol -> Symbol
    let path <- apply chain [transition, emission, start = initial]
    let level = sum(initial)
    return level

export switching
"""


def _reference(source: str, states: int) -> float:
    run = loads(source).run("switching", data=_host(states), seed=0)
    assert run.log_joint is not None
    return float(run.log_joint)


def _compiled_template(source: str, states: int) -> MonadicProgram:
    bound = Model(source, entry="switching").bind(
        _data(states), input=torch.tensor([list(SYMBOLS)], dtype=torch.long)
    )
    program = bound.program
    assert isinstance(program, MonadicProgram)
    return program


def _compiled(source: str, states: int, data: dict[str, torch.Tensor]) -> float:
    program = _compiled_template(source, states)
    symbols = torch.tensor([list(SYMBOLS)], dtype=torch.long)
    return float(program.log_joint(symbols, data)[0])


@pytest.mark.parametrize("states", [2, 3])
def test_the_pinned_marginals_are_the_forward_algorithm(states: int) -> None:
    assert float(_forward(*MODELS[states])) == pytest.approx(
        MARGINALS[states], abs=1e-12
    )
    assert abs(_emitted_before_moving(*MODELS[states]) - MARGINALS[states]) > (
        _TOLERANCE
    )


@pytest.mark.parametrize("states", [2, 3])
def test_a_chain_over_a_static_binder_on_the_reference_machine(states: int) -> None:
    value = _reference(T03H, states)
    assert value == pytest.approx(MARGINALS[states], abs=_TOLERANCE)
    assert abs(value - _emitted_before_moving(*MODELS[states])) > _TOLERANCE


@pytest.mark.parametrize("states", [2, 3])
def test_a_chain_over_a_static_binder_on_the_compiled_runtime(states: int) -> None:
    value = _compiled(T03H, states, _data(states))
    assert value == pytest.approx(MARGINALS[states], abs=_TOLERANCE)
    assert abs(value - _emitted_before_moving(*MODELS[states])) > _TOLERANCE


@pytest.mark.parametrize("states", [2, 3])
def test_the_static_chain_equals_the_chain_over_a_declared_set(states: int) -> None:
    source = _literal(states)
    program = loads(source).morphism
    assert isinstance(program, MonadicProgram)
    symbols = torch.tensor([list(SYMBOLS)], dtype=torch.long)
    compiled = float(program.log_joint(symbols, _data(states))[0])
    assert compiled == pytest.approx(MARGINALS[states], abs=_TOLERANCE)
    assert _reference(source, states) == pytest.approx(
        MARGINALS[states], abs=_TOLERANCE
    )


@pytest.mark.parametrize("states", [2, 3])
def test_the_scanning_program_may_name_its_binder_apart_from_the_cell(
    states: int,
) -> None:
    # The cell's binder and the scanning program's are distinct binders
    # whatever their names; the first state's distribution ties them.
    source = T03H.replace("switching[S : Nat]", "switching[State : Nat]").replace(
        "Real[Fin S]", "Real[Fin State]"
    )
    source = source.replace("Real[Fin S, Fin S]", "Real[Fin State, Fin State]")
    source = source.replace("Real[Fin S, Fin 2]", "Real[Fin State, Fin 2]")
    assert "switching[State : Nat]" in source and "Fin S]" not in source
    assert _reference(source, states) == pytest.approx(
        MARGINALS[states], abs=_TOLERANCE
    )
    assert _compiled(source, states, _data(states)) == pytest.approx(
        MARGINALS[states], abs=_TOLERANCE
    )


@pytest.mark.parametrize("states", [2, 3])
def test_gradients_reach_every_parameter_of_a_static_chain(states: int) -> None:
    oracle = {
        name: value.clone().requires_grad_(True)
        for name, value in _data(states).items()
    }
    _forward(oracle["initial"], oracle["transition"], oracle["emission"]).backward()
    data = {
        name: value.clone().requires_grad_(True)
        for name, value in _data(states).items()
    }
    program = _compiled_template(T03H, states)
    symbols = torch.tensor([list(SYMBOLS)], dtype=torch.long)
    program.log_joint(symbols, data)[0].backward()
    for name, value in data.items():
        expected = oracle[name].grad
        assert value.grad is not None and expected is not None
        assert torch.count_nonzero(expected) > 0
        torch.testing.assert_close(value.grad, expected, rtol=0.0, atol=_TOLERANCE)


def test_the_module_reads_the_chain_evidence_against_the_forward_recursion(
    tmp_path: Path,
) -> None:
    path = tmp_path / "switching.qvr"
    path.write_text(T03H + EVIDENCE, encoding="utf-8")
    report = run_module(path)
    assert report.error == ""
    assert [result.status for result in report.results] == ["passed", "passed"]


# The block reads a host table at the marginalized state after the first
# state's distribution and the emission have fixed the number of states:
# a let reads a per-state bonus, which a score adds.
BLOCK_READS = """\
object Symbol : FinSet 2

object Values : Real 1

program switch_step[S : Nat](symbol, z_prev) : Symbol * S -> S
    marginalize z : S <- Categorical(probs=transition[z_prev])
        observe symbol <- Categorical(probs=emission[z])
        let here = bonuses[z]
        score bonus = here
    return z

define chain = scan(switch_step, init=start)

program switching[S : Nat](initial : Real[Fin S], transition : Real[Fin S, Fin S], emission : Real[Fin S, Fin 2], bonuses : Real[Fin S]) : Symbol -> Values
    let path <- apply chain [transition, emission, bonuses, start = initial]
    let level = sum(initial)
    return level
"""

BONUSES = {
    2: torch.tensor([0.25, -0.5], dtype=_F64),
    3: torch.tensor([0.25, -0.5, 0.75], dtype=_F64),
}


def _forward_with_bonuses(states: int, *, at_previous: bool) -> float:
    """The forward algorithm adding a per-state bonus at each position.

    The bonus is read at the state the block marginalizes, or, for the
    wrong model, at the previous state.
    """
    initial, transition, emission = MODELS[states]
    bonuses = BONUSES[states]
    log_alpha = torch.log(initial / initial.sum())
    moves = torch.log(transition / transition.sum(-1, keepdim=True))
    emits = torch.log(emission / emission.sum(-1, keepdim=True))
    for symbol in SYMBOLS:
        if at_previous:
            log_alpha = log_alpha + bonuses
        log_alpha = (
            torch.logsumexp(log_alpha[:, None] + moves, dim=0) + emits[:, symbol]
        )
        if not at_previous:
            log_alpha = log_alpha + bonuses
    return float(torch.logsumexp(log_alpha, dim=0))


# The same block with the score reading the table itself.
SCORE_READS = BLOCK_READS.replace(
    "        let here = bonuses[z]\n        score bonus = here\n",
    "        score bonus = bonuses[z]\n",
)


@pytest.mark.parametrize("states", [2, 3])
@pytest.mark.parametrize("source", [BLOCK_READS, SCORE_READS], ids=["let", "score"])
def test_a_block_reads_host_tables_at_the_marginalized_state(
    source: str, states: int
) -> None:
    assert source.count("bonuses[z]") == 1
    expected = _forward_with_bonuses(states, at_previous=False)
    wrong = _forward_with_bonuses(states, at_previous=True)
    assert abs(expected - wrong) > _TOLERANCE
    host = {**_host(states), "bonuses": BONUSES[states]}
    run = loads(source).run("switching", data=host, seed=0)
    assert run.log_joint is not None
    assert float(run.log_joint) == pytest.approx(expected, abs=_TOLERANCE)
    data = {**_data(states), "bonuses": BONUSES[states]}
    symbols = torch.tensor([list(SYMBOLS)], dtype=torch.long)
    program = Model(source, entry="switching").bind(data, input=symbols).program
    assert isinstance(program, MonadicProgram)
    compiled = float(program.log_joint(symbols, data)[0])
    assert compiled == pytest.approx(expected, abs=_TOLERANCE)


# A cell whose entry is a position, an index of its own binder, and whose
# block binds a let reading a host table at the marginalized state, which
# the observation reads; the module's test pins the forward algorithm's
# value over two positions.
LET_FEEDS_OBSERVATION = """\
import std.weights as weights

object Visit : FinSet 1
object Position : FinSet 1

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

program stepped_chain[Saccade : Nat, State : Nat](start : Real[Fin State], scores : Real[Fin Saccade, Fin State], logits : Real[Fin Saccade, Fin State, Fin State], centers : Real[Fin State]) : Position -> Values
    let path <- apply step_chain [scores, logits, centers, start]
    let total = sum(start)
    return total

program outer[Saccade : Nat, State : Nat](scores : Real[Fin Saccade, Fin State], logits : Real[Fin Saccade, Fin State, Fin State], landings : Real[Fin Saccade], centers : Real[Fin State]) : Visit -> Values
    let order = for k : Fin Saccade. int(k)
    let start = for z : Fin State. select(int(z) == 0, 1.0, 0.0)
    let path <- stepped_chain[Saccade, State, Saccade](order, start, scores, logits, centers, landings)
    score extra = 0.5
    return extra

define outer_value() : Real !{} =
    let run <- outer_weight()
    return weight_value(run[1])

define outer_weight() : Real * LogWeight !{} =
    handle score with weights.weigh in
        outer[2, 2]([[0.1, 0.2], [0.3, 0.4]], [[[log(0.5), log(0.5)], [log(0.25), log(0.75)]], [[log(0.9), log(0.1)], [log(0.2), log(0.8)]]], [0.5, 1.0], [0.0, 2.0])

test "a chain with static extents" [numbers=float64] =
    expect outer_value() == -1.914870372237203 within 1e-12
"""


def test_a_block_let_reading_a_table_feeds_the_observation(tmp_path: Path) -> None:
    path = tmp_path / "positions.qvr"
    path.write_text(LET_FEEDS_OBSERVATION, encoding="utf-8")
    report = run_module(path)
    assert report.error == ""
    assert [result.status for result in report.results] == ["passed"]
