"""A let inside a marginalized block that builds a family's vector or matrix parameter.

The block's lets are checked in the helper computation the block
elaborates to, so the compiled runtime reads the extents of what they bind
from that helper. Each module here binds a row or a matrix in a block and
passes it to the observed family; the compiled runtime's log joint equals
the reference machine's at ``1e-12`` and an oracle written here in float64,
for a marginalized chain, a program's ``marginalize`` block, and a
matrix-valued let.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributions as D

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads

_F64 = torch.float64
_TOLERANCE = 1e-12

SYMBOLS = (0, 1, 1, 0, 1)
INITIAL = torch.tensor([0.6, 0.4], dtype=_F64)
TRANSITION = torch.tensor([[0.85, 0.15], [0.25, 0.75]], dtype=_F64)
EMISSION = torch.tensor([[0.9, 0.1], [0.3, 0.7]], dtype=_F64)

CHAIN = """\
object Symbol : FinSet 2
object States : FinSet 2

object Values : Real 1

program switch_step(symbol, z_prev) : Symbol * States -> States
    marginalize z : States <- Categorical(probs=transition[z_prev])
        let row = emission[z]
        observe symbol <- Categorical(probs=row)
    return z

define chain = scan(switch_step, init=start)

program switching(initial : Real[Fin 2], transition : Real[Fin 2, Fin 2], emission : Real[Fin 2, Fin 2]) : Symbol -> Values
    let path <- apply chain [transition, emission, start = initial]
    let level = sum(initial)
    return level

export switching
"""

PI = torch.tensor([0.3, 0.7], dtype=_F64)
CLASSES = torch.tensor([[0.9, 0.1], [0.2, 0.8]], dtype=_F64)
RESPONSES = torch.tensor([0, 1, 1])

MIXTURE = """\
object Row : FinSet 3
object Class : FinSet 2
object Out : Real 1
program mixture(pi : Real[Fin 2], emission : Real[Fin 2, Fin 2]) : Row -> Out
    marginalize z : Class <- Categorical(probs=pi)
        let row = emission[z]
        observe y : Row <- Categorical(probs=row)
    let total = sum(pi)
    return total
export mixture
"""

MEANS = torch.tensor([[0.0, 0.0], [1.0, 0.5]], dtype=_F64)
COVARIANCES = torch.tensor(
    [[[1.0, 0.2], [0.2, 0.5]], [[0.6, -0.1], [-0.1, 0.8]]], dtype=_F64
)
POINTS = torch.tensor([[0.1, -0.2], [1.0, 0.5], [0.3, 0.3]], dtype=_F64)

GAUSSIANS = """\
object Row : FinSet 3
object Class : FinSet 2
object Out : Real 1
program mixture(pi : Real[Fin 2], mus : Real[Fin 2, Fin 2], covs : Real[Fin 2, Fin 2, Fin 2]) : Row -> Out
    marginalize z : Class <- Categorical(probs=pi)
        let cov = covs[z]
        observe y : Row <- MultivariateNormal(loc=mus[z], covariance_matrix=cov)
    let total = sum(pi)
    return total
export mixture
"""


def _chain_oracle() -> float:
    """The log-space forward algorithm: ``z_0 ~ initial``, then move and emit."""
    log_alpha = torch.log(INITIAL)
    for symbol in SYMBOLS:
        log_alpha = torch.logsumexp(
            log_alpha[:, None] + torch.log(TRANSITION), dim=0
        ) + torch.log(EMISSION[:, symbol])
    return float(torch.logsumexp(log_alpha, dim=0))


def _compiled(source: str) -> MonadicProgram:
    program = loads(source).morphism
    assert isinstance(program, MonadicProgram)
    return program


def test_a_chain_block_let_builds_the_observed_row() -> None:
    data = {"initial": INITIAL, "transition": TRANSITION, "emission": EMISSION}
    symbols = torch.tensor([list(SYMBOLS)])
    run = loads(CHAIN).run("switching", data={"symbol": symbols[0], **data}, seed=0)
    assert run.log_joint is not None
    reference = float(run.log_joint)
    compiled = float(_compiled(CHAIN).log_joint(symbols, data)[0])
    assert reference == pytest.approx(_chain_oracle(), abs=_TOLERANCE)
    assert compiled == pytest.approx(reference, abs=_TOLERANCE)


def test_a_marginalized_block_let_builds_the_observed_row() -> None:
    # One class for every row: the block's weight sums the rows' scores.
    expected = float(
        torch.logsumexp(
            torch.log(PI) + torch.log(CLASSES[:, RESPONSES]).sum(dim=1), dim=0
        )
    )
    data = {"pi": PI, "emission": CLASSES, "y": RESPONSES}
    run = loads(MIXTURE).run("mixture", data=data, seed=0)
    assert run.log_joint is not None
    compiled = float(
        _compiled(MIXTURE).log_joint(torch.zeros((1, 1), dtype=_F64), data).sum()
    )
    assert float(run.log_joint) == pytest.approx(expected, abs=_TOLERANCE)
    assert compiled == pytest.approx(float(run.log_joint), abs=_TOLERANCE)


def test_a_marginalized_block_let_builds_the_observed_matrix() -> None:
    expected = float(
        torch.logsumexp(
            torch.stack(
                [
                    torch.log(PI[k])
                    + D.MultivariateNormal(MEANS[k], COVARIANCES[k])
                    .log_prob(POINTS)
                    .sum()
                    for k in range(2)
                ]
            ),
            dim=0,
        )
    )
    data = {"pi": PI, "mus": MEANS, "covs": COVARIANCES, "y": POINTS}
    run = loads(GAUSSIANS).run("mixture", data=data, seed=0)
    assert run.log_joint is not None
    compiled = float(
        _compiled(GAUSSIANS).log_joint(torch.zeros((1, 1), dtype=_F64), data).sum()
    )
    assert float(run.log_joint) == pytest.approx(expected, abs=_TOLERANCE)
    assert compiled == pytest.approx(float(run.log_joint), abs=_TOLERANCE)
