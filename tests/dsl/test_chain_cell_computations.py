"""Computations called in the cell of a marginalized chain.

The cell of a marginalized chain binds calls of pure computations as it
binds lets: before its block, inside it, and in the parameters of its
draws. A finite chain reads a call's result at each previous state; a chain
with Gaussian messages reads the transition's location through the call, so
a location affine in the previous state stays affine however it is written.

The oracles are a Kalman filter and a forward algorithm written here with
``torch.distributions``, independent of the library's kernels. Both runtimes
run in float64 and are compared at ``abs=1e-10``; each comparison is paired
with a wrong model the same tolerance rejects.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest
import torch
import torch.distributions as D

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.dsl.affine_reads import affinity
from quivers.dsl.ast_nodes import (
    CallStep,
    LetExprCall,
    LetExprVar,
    ProgramDecl,
    QiecComputationDecl,
)
from quivers.dsl.compiler._call_lowering import FirstOrderForms, lower_calls
from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.parser import parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.qiec import sample_program
from quivers.qiec.substitution import StaticSubstitution
from quivers.qiec.types import NAT, IndexLiteral
from quivers.testing.runner import run_module

_F64 = torch.float64
_TOLERANCE = 1e-10

HELPERS = """\
define update[n : Nat](states : Real[Fin n], decay : Real[Fin n], gain : Real[Fin n], error : Real) : Real[Fin n] !{} =
    let kept = decay * states
    return kept + gain * error

define expression[n : Nat](states : Real[Fin n]) : Real !{} =
    return sum(states)

define twice(value : Real) : Real !{} =
    let once <- halved(value)
    return 4.0 * once

define halved(value : Real) : Real !{} =
    return value / 2.0
"""

GAUSSIAN = """\
object Input : Real 3
object Hidden : Real 2
object Tick : Real 1

{HELPERS}
program cell(entry, previous) : Input * Hidden -> Hidden
{PREFIX}
    marginalize states : Hidden <- MultivariateNormal(loc={LOCATION}, covariance_matrix=drift)
{SCOPE}
        observe reading <- Normal(loc={LEVEL}, scale=noise)
    return states

define hidden_chain = scan(cell, init=start)

program law(start : Real[Fin 2], decay : Real[Fin 2], gain : Real[Fin 2], drift : Real[Fin 2, Fin 2], noise : Real) : Input -> Tick
    let path <- apply hidden_chain [start, decay, gain, drift, noise]
    let total = noise
    return total

export law
"""

BOUND = (
    "    let output <- expression[2](previous)",
    "    let error = (1.0 - entry[1]) * (entry[0] - output)",
    "    let center <- update[2](previous, decay, gain, error)",
)
WRITTEN = tuple(line.replace("<-", "=") for line in BOUND)
INLINE = (
    "    let error = (1.0 - entry[1]) * (entry[0] - previous[0] - previous[1])",
    "    let center = decay * previous + gain * error",
)


def _gaussian(
    prefix: Sequence[str] = BOUND,
    *,
    location: str = "center",
    scope: str = "        let level = states[0] + states[1]",
    level: str = "level",
) -> str:
    return (
        GAUSSIAN.replace("{HELPERS}", HELPERS)
        .replace("{PREFIX}", "\n".join(prefix))
        .replace("{LOCATION}", location)
        .replace("{SCOPE}", scope)
        .replace("{LEVEL}", level)
    )


ENTRIES = torch.tensor(
    [[0.7, 0.0, 1.0], [-0.2, 1.0, 1.0], [1.1, 0.0, 1.0], [0.4, 0.25, 1.0]], dtype=_F64
)
READINGS = torch.tensor([0.3, 0.9, -0.4, 0.6], dtype=_F64)
PARAMETERS: dict[str, torch.Tensor] = {
    "start": torch.tensor([0.2, -0.1], dtype=_F64),
    "decay": torch.tensor([0.9, 0.5], dtype=_F64),
    "gain": torch.tensor([0.3, 0.7], dtype=_F64),
    "drift": torch.tensor([[0.4, 0.1], [0.1, 0.3]], dtype=_F64),
    "noise": torch.tensor(0.6, dtype=_F64),
}


def _kalman(entries: torch.Tensor, *, ignore_flag: bool = False) -> float:
    """The log evidence of the readings, by an explicit-gain filter."""
    decay, gain = PARAMETERS["decay"], PARAMETERS["gain"]
    mean = PARAMETERS["start"].clone()
    covariance = torch.zeros(2, 2, dtype=_F64)
    row = torch.ones(1, 2, dtype=_F64)
    noise = PARAMETERS["noise"].reshape(1, 1) ** 2
    total = 0.0
    for entry, reading in zip(entries, READINGS, strict=True):
        on = 1.0 if ignore_flag else 1.0 - float(entry[1])
        moves = torch.diag(decay) - on * torch.outer(gain, row[0])
        mean = moves @ mean + on * float(entry[0]) * gain
        covariance = moves @ covariance @ moves.T + PARAMETERS["drift"]
        innovation = row @ covariance @ row.T + noise
        center = row @ mean
        total += float(
            D.MultivariateNormal(center, innovation).log_prob(reading.reshape(1))
        )
        weight = covariance @ row.T @ torch.linalg.inv(innovation)
        mean = mean + weight @ (reading.reshape(1) - center)
        covariance = covariance - weight @ innovation @ weight.T
    return total


def _host(value: torch.Tensor) -> float | tuple:
    return float(value) if value.dim() == 0 else tuple(_host(row) for row in value)


def _native(source: str) -> MonadicProgram:
    """The program's compiled steps; a program run checked is a failure."""
    program = loads(source).morphism
    assert type(program) is MonadicProgram
    return program


def _both(source: str) -> tuple[float, float]:
    """The chain's evidence on the reference machine and compiled."""
    data = {name: _host(value) for name, value in PARAMETERS.items()}
    run = loads(source).run(
        "law",
        data={"input": _host(ENTRIES), "reading": _host(READINGS), **data},
        seed=0,
    )
    assert run.log_joint is not None
    compiled = _native(source).log_joint(
        ENTRIES[None], {"reading": READINGS[None], **PARAMETERS}
    )
    return float(run.log_joint), float(compiled[0])


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(_gaussian(INLINE), id="inline"),
        pytest.param(_gaussian(), id="bound"),
        pytest.param(_gaussian(WRITTEN), id="written"),
        pytest.param(
            _gaussian(scope="        let level <- expression[2](states)"),
            id="bound-in-the-block",
        ),
        pytest.param(
            _gaussian(scope="        let level = expression[2](states)"),
            id="written-in-the-block",
        ),
        pytest.param(
            _gaussian(
                (
                    *BOUND[:2],
                    "    let center = for i : Fin 2. "
                    "decay[i] * previous[i] + gain[i] * error",
                )
            ),
            id="tabulated",
        ),
        pytest.param(
            _gaussian(scope="        let level = sum(for i : Fin 2. states[i])"),
            id="reduced-in-the-block",
        ),
        pytest.param(
            _gaussian(
                (
                    *BOUND[:2],
                    "    let doubled <- twice(error)",
                    "    let center <- update[2](previous, decay, gain, doubled / 2.0)",
                )
            ),
            id="nested",
        ),
    ],
)
def test_a_gaussian_chain_reads_its_transition_through_a_call(source: str) -> None:
    expected = _kalman(ENTRIES)
    for value in _both(source):
        assert value == pytest.approx(expected, abs=_TOLERANCE)
        assert value != pytest.approx(
            _kalman(ENTRIES, ignore_flag=True), abs=_TOLERANCE
        )


IMPORTS = "import std.statespace as SS\nimport std.weights as weights\n\n"

FILTERED = """
instance score : Score

define weighed(entries : Real[Fin 4, Fin 3], readings : Real[Fin 4], start : Real[Fin 2], decay : Real[Fin 2], gain : Real[Fin 2], drift : Real[Fin 2, Fin 2], noise : Real) : Real * LogWeight !{} =
    handle score with weights.weigh in
        law[4](entries, start, decay, gain, drift, noise, readings)

define filtered(entries : Real[Fin 4, Fin 3], readings : Real[Fin 4], start : Real[Fin 2], decay : Real[Fin 2], gain : Real[Fin 2], drift : Real[Fin 2, Fin 2], noise : Real) : Real !{} =
    let on = for t : Fin 4. 1.0 - entries[t, 1]
    let moves = for t : Fin 4, i : Fin 2, j : Fin 2. select(i == j, decay[i], 0.0) - on[t] * gain[i]
    let shifts = for t : Fin 4, i : Fin 2. on[t] * entries[t, 0] * gain[i]
    let drifts = for t : Fin 4, i : Fin 2, j : Fin 2. drift[i, j]
    let loadings = for t : Fin 4, k : Fin 1, j : Fin 2. 1.0
    let zeros = for t : Fin 4, k : Fin 1. 0.0
    let noises = for t : Fin 4, k : Fin 1, l : Fin 1. noise * noise
    let nothing = for i : Fin 2, j : Fin 2. 0.0
    let ys = for t : Fin 4, k : Fin 1. readings[t]
    let present = for t : Fin 4. 1.0
    SS.log_likelihood_varying[2, 1, 4](moves, shifts, drifts, loadings, zeros, noises, start, nothing, ys, present)

define gap(entries : Real[Fin 4, Fin 3], readings : Real[Fin 4]) : Real !{} =
    let start = [0.2, -0.1]
    let decay = [0.9, 0.5]
    let gain = [0.3, 0.7]
    let drift = [[0.4, 0.1], [0.1, 0.3]]
    let run <- weighed(entries, readings, start, decay, gain, drift, 0.6)
    let direct <- filtered(entries, readings, start, decay, gain, drift, 0.6)
    return weight_value(run[1]) - direct

test "the chain is the state-space filter" [numbers=float64] =
    expect gap([[0.7, 0.0, 1.0], [-0.2, 1.0, 1.0], [1.1, 0.0, 1.0], [0.4, 0.25, 1.0]], [0.3, 0.9, -0.4, 0.6]) == 0.0 within 1e-10
"""


@pytest.mark.parametrize("prefix", [BOUND, WRITTEN])
def test_the_chain_equals_the_filter_of_the_state_space_module(
    prefix: Sequence[str], tmp_path: Path
) -> None:
    path = tmp_path / "filtered.qvr"
    path.write_text(IMPORTS + _gaussian(prefix) + FILTERED, encoding="utf-8")
    report = run_module(path)
    assert report.error == ""
    assert [result.status for result in report.results] == ["passed"]


def _calling(body: str, effect: str = "{}") -> str:
    """The chain whose center a computation with ``body`` gives."""
    source = _gaussian(
        ("    let error = 0.0", "    let center <- moved(previous, decay, gain)")
    )
    moved = (
        f"define moved(states : Real[Fin 2], decay : Real[Fin 2], gain : Real[Fin 2]) "
        f": Real[Fin 2] !{effect} =\n{body}\n"
    )
    return source.replace("program cell", moved + "\nprogram cell", 1)


def _refused(source: str) -> str:
    """The one message both compilation and the checked elaboration give."""
    with pytest.raises((CompileError, QiecDiagnosticError)) as compiled:
        loads(source)
    with pytest.raises(QiecDiagnosticError) as checked:
        lower_qvr_to_qiec(parse(source))
    assert str(checked.value.message) in str(compiled.value) or (
        "scan:marginal" in str(compiled.value)
        and "scan:marginal" in checked.value.message
    )
    assert "qiec_" not in str(compiled.value) + checked.value.message
    return checked.value.message


@pytest.mark.parametrize(
    ("body", "expression"),
    [
        ("    return decay * states * states", "states"),
        ("    return exp(states)", "exp(...)"),
        ("    let first = int(states[0])\n    return decay * first", "int(...)"),
        (
            "    return for i : Fin 2. select(states[0] > 0.0, states[i], 0.0)",
            "select",
        ),
    ],
)
def test_a_call_that_is_not_affine_names_the_computation_and_the_expression(
    body: str, expression: str
) -> None:
    message = _refused(_calling(body))
    assert "scan:marginal:affine:cell" in message
    assert "moved" in message
    assert expression in message


def test_an_affine_body_of_the_same_shape_is_admitted() -> None:
    _native(_calling("    return decay * states + gain"))


def test_an_argument_that_is_not_affine_is_reported_at_the_caller() -> None:
    source = _calling("    return decay * states").replace(
        "moved(previous, decay, gain)", "moved(exp(previous), decay, gain)"
    )
    message = _refused(source)
    assert "scan:marginal:affine:cell" in message
    assert "exp(...)" in message
    assert "moved" not in message


def test_an_argument_the_computation_never_reads_does_not_count() -> None:
    read = _calling("    return decay * states + gain")
    unread = read.replace(
        "gain : Real[Fin 2]) : Real", "gain : Real[Fin 2], other : Real[Fin 2]) : Real"
    ).replace(
        "moved(previous, decay, gain)", "moved(previous, decay, gain, exp(previous))"
    )
    assert unread.count("other") == 1 and unread.count("exp(previous)") == 1
    reference, compiled = _both(unread)
    assert compiled == pytest.approx(reference, abs=_TOLERANCE)
    assert compiled == pytest.approx(_both(read)[1], abs=_TOLERANCE)


def test_a_start_that_is_not_a_state_of_the_cell_is_refused() -> None:
    message = _refused(
        _gaussian().replace("law(start : Real[Fin 2]", "law(start : Real[Fin 3]")
    )
    assert "start" in message
    assert "Real[Fin 3]" in message and "Real[Fin 2]" in message


def test_a_call_at_a_binder_of_the_caller_lowers_where_the_binder_is_given() -> None:
    source = """\
object Row : FinSet 1

define scaled[n : Nat](xs : Real[Fin n]) : Real !{} =
    return sum(xs)

family Measurement : Type = Real

program law[n : Nat](xs : Real[Fin n]) : Row -> Measurement
    let mean <- scaled[n](xs)
    observe y <- Normal(loc=mean, scale=1.0)
    return y
"""
    module = parse(source)
    (program,) = [item for item in module.statements if isinstance(item, ProgramDecl)]
    forms = FirstOrderForms(lower_qvr_to_qiec(module))
    given = StaticSubstitution(indices=(("n", IndexLiteral(value=3, sort=NAT)),))
    for statics, lowers in ((StaticSubstitution(), False), (given, True)):
        steps, refusal, _, _ = lower_calls(
            "law", program.draws, forms, {}, {"xs", "mean", "y"}, statics
        )
        assert (refusal is None) is lowers
        assert any(isinstance(step, CallStep) for step in steps) is not lowers


def test_a_cell_reads_its_state_at_an_element_of_the_axis() -> None:
    named = _gaussian(
        scope="        let level = states[from_int[Fin 2](0)] + states[from_int[Fin 2](1)]"
    )
    reference, compiled = _both(named)
    assert compiled == pytest.approx(reference, abs=_TOLERANCE)
    assert compiled == pytest.approx(_kalman(ENTRIES), abs=_TOLERANCE)


def test_a_chain_over_matrices_is_refused() -> None:
    source = """\
family State : Type = Real[Fin 2, Fin 2]
object Input : Real 1
object Tick : Real 1

program cell(entry, previous) : Input * State -> State
    marginalize states : State <- Normal(loc=previous, scale=1.0)
        observe reading <- Normal(loc=states[0, 0], scale=1.0)
    return states

define hidden_chain = scan(cell, init=start)

export program law(start : Real[Fin 2, Fin 2]) : Input -> Tick
    let path <- apply hidden_chain [start]
    let total = 0.0
    return total
"""
    with pytest.raises(QiecDiagnosticError) as caught:
        loads(source)
    assert caught.value.code == "qiec-program"
    assert "elements are not real vectors" in caught.value.message


def test_a_computation_that_performs_an_effect_has_no_affinity() -> None:
    module = parse(
        "instance random : Random\n"
        "define moved(state : Real) : Real !{random} =\n"
        '    let _noise <- perform random.sample[Real](site("x"), '
        "Normal(loc=0.0, scale=1.0))\n"
        "    return state\n"
    )
    declared = {
        item.name: item
        for item in module.statements
        if isinstance(item, QiecComputationDecl)
    }
    call = LetExprCall(func="moved", args=(LetExprVar(name="previous"),))
    reading = affinity(call, frozenset({"previous"}), {}, computations=declared)
    assert reading.affinity is None
    assert reading.obstacle is not None
    assert "performs an effect" in reading.obstacle.form


@pytest.mark.parametrize("arrow", ["<-", "="])
@pytest.mark.parametrize("inside", [False, True])
def test_a_call_that_performs_an_effect_is_refused_at_the_call(
    arrow: str, inside: bool
) -> None:
    source = _gaussian(INLINE)
    noisy = (
        "define noisy() : Real !{random} =\n"
        '    perform random.sample[Real](site("x"), Normal(loc=0.0, scale=1.0))\n'
    )
    if inside:
        anchor = "        let level = states[0] + states[1]\n"
        call = f"        let extra {arrow} noisy()\n"
    else:
        anchor = "    let center = decay * previous + gain * error\n"
        call = f"    let extra {arrow} noisy()\n"
    assert anchor in source
    source = source.replace(anchor, anchor + call).replace(
        "program cell", noisy + "\nprogram cell", 1
    )
    source = "instance random : Random\n" + source
    message = _refused(source)
    assert "scan:marginal:effect:cell" in message
    assert "`noisy`" in message and "`random`" in message
    with pytest.raises(QiecDiagnosticError) as caught:
        lower_qvr_to_qiec(parse(source))
    line = next(
        number
        for number, text in enumerate(source.splitlines(), start=1)
        if "let extra" in text
    )
    assert caught.value.line == line


FINITE = """\
object State : FinSet 2
object Symbol : FinSet 2
object Tick : Real 1

define row(table : Real[Fin 2, Fin 2], previous : Fin 2) : Real[Fin 2] !{} =
    return table[previous]

define pick[n : Nat](table : Real[Fin n, Fin n], place : Fin n) : Real[Fin n] !{} =
    return table[place]

program cell(symbol, previous) : Symbol * State -> State
{PREFIX}
    marginalize z : State <- Categorical(probs={ROW})
{SCOPE}
        observe symbol <- Categorical(probs={EMITTED})
    return z

define chain = scan(cell, init=start)

program law(start : Real[Fin 2], transition : Real[Fin 2, Fin 2], emission : Real[Fin 2, Fin 2]) : Symbol -> Tick
    let path <- apply chain [start, transition, emission]
    let total = 0.0
    return total

export law
"""

SYMBOLS = (0, 1, 1, 0, 1)
TABLES: dict[str, torch.Tensor] = {
    "start": torch.tensor([0.6, 0.4], dtype=_F64),
    "transition": torch.tensor([[0.85, 0.15], [0.25, 0.75]], dtype=_F64),
    "emission": torch.tensor([[0.9, 0.1], [0.3, 0.7]], dtype=_F64),
}


def _finite(prefix: str, row: str, scope: str, emitted: str) -> str:
    source = (
        FINITE.replace("{PREFIX}", prefix)
        .replace("{ROW}", row)
        .replace("{SCOPE}", scope)
        .replace("{EMITTED}", emitted)
    )
    return "\n".join(line for line in source.split("\n\n\n"))


def _forward(transition: torch.Tensor) -> float:
    """The forward algorithm over the tables, in log space."""
    alpha = torch.log(TABLES["start"])
    for symbol in SYMBOLS:
        alpha = (
            torch.logsumexp(alpha[:, None] + torch.log(transition), dim=0)
            + torch.log(TABLES["emission"])[:, symbol]
        )
    return float(torch.logsumexp(alpha, dim=0))


@pytest.mark.parametrize(
    ("prefix", "row", "scope", "emitted"),
    [
        ("    let probs = transition[previous]", "probs", "", "emission[z]"),
        ("    let probs = row(transition, previous)", "probs", "", "emission[z]"),
        ("    let probs <- row(transition, previous)", "probs", "", "emission[z]"),
        ("    let probs <- pick[2](transition, previous)", "probs", "", "emission[z]"),
        (
            "    let probs <- row(transition, previous)",
            "probs",
            "        let emitted <- row(emission, z)",
            "emitted",
        ),
        (
            "    let probs <- row(transition, previous)",
            "probs",
            "        let emitted = pick[2](emission, z)",
            "emitted",
        ),
    ],
)
def test_a_finite_chain_reads_its_rows_through_a_call(
    prefix: str, row: str, scope: str, emitted: str
) -> None:
    source = _finite(prefix, row, scope, emitted).replace(
        "\n\n        observe", "\n        observe"
    )
    expected = _forward(TABLES["transition"])
    transposed = _forward(TABLES["transition"].T / TABLES["transition"].sum(0)[:, None])
    run = loads(source).run(
        "law",
        data={
            "symbol": SYMBOLS,
            **{name: _host(value) for name, value in TABLES.items()},
        },
        seed=0,
    )
    assert run.log_joint is not None
    compiled = _native(source).log_joint(
        torch.tensor([SYMBOLS], dtype=torch.long), dict(TABLES)
    )
    for value in (float(run.log_joint), float(compiled[0])):
        assert value == pytest.approx(expected, abs=_TOLERANCE)
        assert value != pytest.approx(transposed, abs=_TOLERANCE)


COMPUTED_ARGUMENTS = """\
object State : FinSet 2
object Symbol : FinSet 3
object Start : Real 2

program cell(symbol, previous) : Symbol * State -> State
    marginalize z : State <- Categorical(probs={TRANSITION})
        observe symbol <- Categorical(probs={EMISSION})
    return z

define chain = scan(cell, init=start)

program law : Symbol -> Start
    let start <- sample Dirichlet(concentration=1.0) [over=State]
    let moves : State <- sample Gamma(concentration=2.0, rate=1.0) [over=State, iid_over=State]
    let shown : State <- sample Gamma(concentration=2.0, rate=1.0) [over=Symbol, iid_over=State]
    let path <- apply chain [moves, shown, start]
    return start

export law
"""

_START = torch.tensor([0.3, 0.7], dtype=_F64)
_MOVES = torch.tensor([[0.2, 1.8], [0.6, 0.9]], dtype=_F64)
_SHOWN = torch.tensor([[0.1, 0.7, 0.4], [0.5, 1.3, 0.2]], dtype=_F64)
_SYMBOLS = (0, 2, 1)


def _finite_joint(transition: torch.Tensor, emission: torch.Tensor) -> float:
    """The joint of the finite chain's parameters and symbols.

    Parameters
    ----------
    transition : torch.Tensor
        The probability of each next state (column) after each state (row).
    emission : torch.Tensor
        The probability of each symbol (column) at each state (row).

    Returns
    -------
    float
        The priors' log densities and the log of the sum over every path of
        states, taken forward one state at a time.
    """
    priors = (
        D.Dirichlet(torch.ones(2, dtype=_F64)).log_prob(_START)
        # The density of `Gamma(2, 1)` at `v` is `v * exp(-v)`.
        + (_MOVES.log() - _MOVES).sum()
        + (_SHOWN.log() - _SHOWN).sum()
    )
    weights = _START
    for symbol in _SYMBOLS:
        weights = (weights @ transition) * emission[:, symbol]
    return float(priors + weights.sum().log())


@pytest.mark.parametrize(
    ("transition", "emission", "moves", "shows"),
    [
        (
            "normalize(moves[previous])",
            "normalize(shown[z])",
            _MOVES / _MOVES.sum(-1, keepdim=True),
            _SHOWN / _SHOWN.sum(-1, keepdim=True),
        ),
        (
            "softmax(moves[previous])",
            "normalize(shown[z])",
            _MOVES.exp() / _MOVES.exp().sum(-1, keepdim=True),
            _SHOWN / _SHOWN.sum(-1, keepdim=True),
        ),
        (
            "softmax(2.0 * moves[previous])",
            "[shown[z, 0] / (shown[z, 0] + 2.0), "
            "1.0 / (shown[z, 0] + 2.0), 1.0 / (shown[z, 0] + 2.0)]",
            (2.0 * _MOVES).exp() / (2.0 * _MOVES).exp().sum(-1, keepdim=True),
            torch.stack(
                [_SHOWN[:, 0], torch.ones(2, dtype=_F64), torch.ones(2, dtype=_F64)],
                dim=-1,
            )
            / (_SHOWN[:, :1] + 2.0),
        ),
    ],
    ids=["normalized", "softmax", "arithmetic"],
)
def test_a_finite_chain_reads_a_computed_draw_argument(
    transition: str, emission: str, moves: torch.Tensor, shows: torch.Tensor
) -> None:
    program = loads(
        COMPUTED_ARGUMENTS.replace("{TRANSITION}", transition).replace(
            "{EMISSION}", emission
        )
    )
    sites = {"start": _START, "moves": _MOVES, "shown": _SHOWN}
    symbols = torch.tensor(_SYMBOLS)
    expected = _finite_joint(moves, shows)
    machine = sample_program(program.qiec, "law", data={"symbol": symbols}, sites=sites)
    assert float(machine.log_joint) == pytest.approx(expected, abs=_TOLERANCE)
    compiled = program.morphism
    assert isinstance(compiled, MonadicProgram)
    # A row of the program's input is one sequence of symbols.
    (scored,) = compiled.log_joint(symbols[None], sites).tolist()
    assert scored == pytest.approx(expected, abs=_TOLERANCE)
    # Reading the weights without the operation is another chain.
    assert abs(expected - _finite_joint(_MOVES, _SHOWN)) > 1e-2


def test_a_computed_draw_argument_scores_as_the_let_it_abbreviates() -> None:
    written = (
        COMPUTED_ARGUMENTS.replace("{TRANSITION}", "moved")
        .replace("{EMISSION}", "seen")
        .replace(
            "    marginalize z",
            "    let moved = normalize(moves[previous])\n    marginalize z",
        )
        .replace(
            "        observe symbol",
            "        let seen = normalize(shown[z])\n        observe symbol",
        )
    )
    direct = COMPUTED_ARGUMENTS.replace(
        "{TRANSITION}", "normalize(moves[previous])"
    ).replace("{EMISSION}", "normalize(shown[z])")
    sites = {"start": _START, "moves": _MOVES, "shown": _SHOWN}
    scores = []
    for source in (written, direct):
        compiled = loads(source).morphism
        assert isinstance(compiled, MonadicProgram)
        scores.append(float(compiled.log_joint(torch.tensor([_SYMBOLS]), sites).sum()))
    assert scores[0] == scores[1]
