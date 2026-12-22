"""A ``score`` step inside the block of a marginalized chain.

A score's value at next state ``j`` joins the position's log weight of ``j``,
as an observation's log density does, so ``score e = log(picked)`` with
``picked = row[z]`` gives the chain whose per-state log likelihoods are
``log row_t[j]``. Its log marginal likelihood is the forward algorithm on both
runtimes, equal to the same chain stated as an observation from a declared
family, with gradients reaching the parameters.

A chain with Gaussian messages refuses a score with
``scan:marginal:score:<cell>``, and a cell step the chain refuses is one
diagnostic, located at the step.

The oracle is the log-space forward algorithm written here in float64; each
comparison at ``abs=1e-9`` is paired with a wrong model the tolerance rejects.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.cli import check_file
from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads

_F64 = torch.float64
_TOLERANCE = 1e-9

SCORED = """\
object State : FinSet 2
object Row : Real 2
object Out : Real 1

program switch_step(row, z_prev) : Row * State -> State
    marginalize z : State <- Categorical(probs=transition[z_prev])
        let picked = row[z]
        score e = log(picked)
    return z

define chain = scan(switch_step, init=start)

program switching(initial : Real[Fin 2], transition : Real[Fin 2, Fin 2]) : Row -> Out
    let path <- apply chain [transition, start = initial]
    let level = sum(initial)
    return level

export switching
"""

OBSERVED = SCORED.replace(
    "        score e = log(picked)", "        observe row <- Evidence(picked=picked)"
).replace(
    "program switch_step",
    """distribution Evidence(picked : Real) : Real[Fin 2]
    define log_density(row : Real[Fin 2]) : Real !{} =
        return log(picked)

program switch_step""",
)

ROWS = torch.tensor([[0.8, 0.2], [0.2, 0.8]], dtype=_F64)
INITIAL = torch.tensor([0.5, 0.5], dtype=_F64)
TRANSITION = torch.tensor([[0.9, 0.1], [0.1, 0.9]], dtype=_F64)
MARGINAL = -1.725971728690052


def _forward(
    initial: torch.Tensor, transition: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    """``z_0 ~ initial``, then move and weigh state ``j`` by ``rows[t, j]``."""
    log_alpha = torch.log(initial / initial.sum())
    moves = torch.log(transition / transition.sum(-1, keepdim=True))
    for row in rows:
        log_alpha = torch.logsumexp(log_alpha[:, None] + moves, dim=0) + torch.log(row)
    return torch.logsumexp(log_alpha, dim=0)


def _unmoved(initial: torch.Tensor, rows: torch.Tensor) -> float:
    """A wrong model: the rows weigh the first state, which never moves."""
    return float(torch.logsumexp(torch.log(initial) + torch.log(rows).sum(0), dim=0))


def _compiled(source: str, data: dict[str, torch.Tensor]) -> torch.Tensor:
    program = loads(source).morphism
    assert isinstance(program, MonadicProgram)
    return program.log_joint(ROWS.reshape(1, 2, 2), data)[0]


def _reference(source: str) -> float:
    run = loads(source).run(
        "switching",
        data={"row": ROWS, "initial": INITIAL, "transition": TRANSITION},
        seed=0,
    )
    assert run.log_joint is not None
    return float(run.log_joint)


def test_the_pinned_marginal_is_the_forward_algorithm() -> None:
    assert float(_forward(INITIAL, TRANSITION, ROWS)) == pytest.approx(
        MARGINAL, abs=1e-12
    )
    assert abs(_unmoved(INITIAL, ROWS) - MARGINAL) > _TOLERANCE


@pytest.mark.parametrize("source", [SCORED, OBSERVED], ids=["score", "observe"])
def test_a_scored_chain_on_both_runtimes(source: str) -> None:
    data = {"initial": INITIAL, "transition": TRANSITION}
    compiled = float(_compiled(source, data))
    reference = _reference(source)
    for value in (compiled, reference):
        assert value == pytest.approx(MARGINAL, abs=_TOLERANCE)
        assert abs(value - _unmoved(INITIAL, ROWS)) > _TOLERANCE


def test_gradients_of_a_scored_chain_reach_its_parameters() -> None:
    oracle = {
        "initial": INITIAL.clone().requires_grad_(True),
        "transition": TRANSITION.clone().requires_grad_(True),
    }
    _forward(oracle["initial"], oracle["transition"], ROWS).backward()
    data = {
        "initial": INITIAL.clone().requires_grad_(True),
        "transition": TRANSITION.clone().requires_grad_(True),
    }
    _compiled(SCORED, data).backward()
    for name, value in data.items():
        expected = oracle[name].grad
        assert value.grad is not None and expected is not None
        assert torch.count_nonzero(expected) > 0
        torch.testing.assert_close(value.grad, expected, rtol=0.0, atol=_TOLERANCE)


REFUSED = """\
object State : FinSet 2
object Row : Real 2
object Out : Real 1

program switch_step(row, z_prev) : Row * State -> State
    marginalize z : State <- Categorical(probs=transition[z_prev])
        let picked = row[z]
        let noise <- sample Normal(loc=0.0, scale=1.0)
        score e = log(picked)
    return z

define chain = scan(switch_step, init=start)

program switching(initial : Real[Fin 2], transition : Real[Fin 2, Fin 2]) : Row -> Out
    let path <- apply chain [transition, start = initial]
    let level = sum(initial)
    return level
"""

GAUSSIAN = """\
object Tick : Real 1
object State : Real 1
object Obs : Real 1

program step(o, s_prev) : Obs * State -> State
    let center = 0.9 * s_prev
    marginalize s : State <- Normal(loc=center, scale=1.0)
        observe o <- Normal(loc=s, scale=0.5)
        score e = 0.1 * s
    return s

define chain = scan(step, init=s0)

program walk(s0 : Real[Fin 1]) : Obs -> Tick
    let path <- apply chain [s0]
    let w <- sample Normal(loc=0.0, scale=1.0)
    return w
"""


@pytest.mark.parametrize(
    ("source", "kind", "line", "col", "phrase"),
    [
        (
            REFUSED,
            "scan:marginal:step:switch_step",
            8,
            8,
            "a `sample` step at line 8 has no place in a marginalized chain",
        ),
        (
            GAUSSIAN,
            "scan:marginal:score:step",
            9,
            8,
            "the score 'e' at line 9 has no place in a chain with Gaussian messages",
        ),
    ],
    ids=["finite-sample", "gaussian-score"],
)
def test_a_refused_cell_step_is_one_diagnostic_at_the_step(
    tmp_path: Path, source: str, kind: str, line: int, col: int, phrase: str
) -> None:
    path = tmp_path / "refused.qvr"
    path.write_text(source, encoding="utf-8")
    diagnostics = check_file(path)
    assert len(diagnostics) == 1
    (diagnostic,) = diagnostics
    assert (diagnostic.code, diagnostic.line, diagnostic.col) == (
        "qiec-program-gap",
        line,
        col,
    )
    assert diagnostic.message.startswith(kind) or f": {kind};" in diagnostic.message
    assert phrase in diagnostic.message
