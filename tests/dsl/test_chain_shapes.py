"""A marginalized chain is refused where two shapes it sets equal differ.

Each shape is changed alone, in a finite chain and in a Gaussian one. The two
unchanged chains are scored against sums worked out here.
"""

from __future__ import annotations

import math

import pytest
import torch
from torch.distributions import MultivariateNormal

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

_DTYPE = torch.float64
type _Nested = float | tuple["_Nested", ...]

_FINITE = {"start": 2, "previous": 2, "next": 2, "state": 2, "symbol": 3}
_GAUSSIAN = {
    "start": 2,
    "rows": 2,
    "columns": 2,
    "spread": 2,
    "loading": 2,
    "seen": 1,
    "noise": 1,
}


def _finite(**changed: int) -> str:
    """A finite chain over two states and three symbols.

    Parameters
    ----------
    **changed : int
        The extents to change, keyed as ``_FINITE``.

    Returns
    -------
    str
        The program's source.
    """
    n = _FINITE | changed
    inputs = ", ".join(
        (
            f"start : Real[Fin {n['start']}]",
            f"transition : Real[Fin {n['previous']}, Fin {n['next']}]",
            f"emission : Real[Fin {n['state']}, Fin {n['symbol']}]",
        )
    )
    return f"""object State : FinSet 2
object Symbol : FinSet 3
object Values : Real 1

program cell(symbol, z_prev) : Symbol * State -> State
    marginalize z : State <- Categorical(probs=transition[z_prev])
        observe symbol <- Categorical(probs=emission[z])
    return z

define chain = scan(cell, init=start)

export program prog({inputs}) : Symbol -> Values
    let path <- apply chain [transition, emission, start]
    return start
"""


def _gaussian(**changed: int) -> str:
    """A linear-Gaussian chain over two coordinates.

    Parameters
    ----------
    **changed : int
        The extents to change, keyed as ``_GAUSSIAN``.

    Returns
    -------
    str
        The program's source.
    """
    n = _GAUSSIAN | changed
    noise = "Real" if n["noise"] == 1 else f"Real[Fin {n['noise']}]"
    inputs = ", ".join(
        (
            f"start : Real[Fin {n['start']}]",
            f"moves : Real[Fin {n['rows']}, Fin {n['columns']}]",
            f"q : Real[Fin {n['spread']}]",
            f"loading : Real[Fin {n['loading']}]",
            f"r : {noise}",
        )
    )
    return f"""object Seen : Real {n["seen"]}
object State : Real 2
object Values : Real 1

program cell(y, z_prev) : Seen * State -> State
    let ahead = matmul(moves, z_prev)
    marginalize z : State <- Normal(loc=ahead, scale=q)
        let centre = sum(loading * z)
        observe y <- Normal(loc=centre, scale=r)
    return z

define chain = scan(cell, init=start)

export program prog({inputs}) : Seen -> Values
    let path <- apply chain [moves, q, loading, r, start]
    return start
"""


def _nested(value: torch.Tensor) -> _Nested:
    """A tensor as the nested tuples a run takes.

    Parameters
    ----------
    value : torch.Tensor
        The tensor.

    Returns
    -------
    _Nested
        Its entries.
    """
    if value.ndim == 0:
        return value.item()
    return tuple(_nested(item) for item in value)


def _scores(
    source: str, sequence: torch.Tensor, data: dict[str, torch.Tensor]
) -> tuple[float, float]:
    """The log likelihood of a sequence on both executors.

    Parameters
    ----------
    source : str
        The program's source.
    sequence : torch.Tensor
        The entries the chain runs over.
    data : dict[str, torch.Tensor]
        The program's inputs.

    Returns
    -------
    tuple[float, float]
        The compiled program's and the reference machine's.
    """
    program = loads(source)
    compiled = program.morphism.log_joint(sequence[None], data)
    machine = program.run(
        "prog",
        _nested(sequence),
        data={name: _nested(value) for name, value in data.items()},
        seed=0,
    )
    return float(compiled.sum()), float(machine.log_joint)


def test_the_finite_chain_sums_over_its_paths() -> None:
    """The unchanged chain is the sum over every path of states."""
    start = torch.tensor([0.3, 0.7], dtype=_DTYPE)
    transition = torch.tensor([[0.9, 0.1], [0.4, 0.6]], dtype=_DTYPE)
    emission = torch.tensor([[0.2, 0.3, 0.5], [0.6, 0.3, 0.1]], dtype=_DTYPE)
    symbols = [0, 2, 1]
    total = 0.0
    for path in torch.cartesian_prod(*(torch.arange(2) for _ in range(4))).tolist():
        weight = start[path[0]]
        for before, after, symbol in zip(path, path[1:], symbols, strict=False):
            weight = weight * transition[before, after] * emission[after, symbol]
        total += float(weight)
    assert _scores(
        _finite(),
        torch.tensor(symbols),
        {"start": start, "transition": transition, "emission": emission},
    ) == pytest.approx((math.log(total),) * 2, abs=1e-9)


def test_the_gaussian_chain_is_the_joint_normal_density() -> None:
    """The unchanged chain is the normal density of the whole sequence."""
    start = torch.tensor([1.0, -0.5], dtype=_DTYPE)
    moves = torch.tensor([[0.5, 0.2], [-0.1, 0.7]], dtype=_DTYPE)
    q = torch.tensor([0.7, 0.3], dtype=_DTYPE)
    loading = torch.tensor([1.0, 2.0], dtype=_DTYPE)
    r = torch.tensor(0.4, dtype=_DTYPE)
    y = torch.tensor([0.1, 0.5, -0.3], dtype=_DTYPE)
    # Position t is moves^(t+1) start plus the noise of each earlier step.
    means, rows = [], []
    for t in range(3):
        means.append(loading @ torch.linalg.matrix_power(moves, t + 1) @ start)
        steps = [
            (loading @ torch.linalg.matrix_power(moves, t - s)) * q
            if s <= t
            else torch.zeros(2, dtype=_DTYPE)
            for s in range(3)
        ]
        rows.append(torch.cat(steps))
    noise = torch.stack(rows)
    covariance = noise @ noise.T + r**2 * torch.eye(3, dtype=_DTYPE)
    expected = float(MultivariateNormal(torch.stack(means), covariance).log_prob(y))
    assert _scores(
        _gaussian(),
        y[:, None],
        {"start": start, "moves": moves, "q": q, "loading": loading, "r": r},
    ) == pytest.approx((expected, expected), abs=1e-9)


@pytest.mark.parametrize(
    ("changed", "message"),
    [
        ("start", "the number of entries of 'start' is {} and the number of states"),
        ("previous", "draws one of {} classes here, and 'State'"),
        ("next", "draws one of {} classes here, and 'State'"),
        ("state", "selects none of this tensor's axes [Fin {}, Fin 3]"),
        ("symbol", "of type Fin 3 from a family over Fin {}"),
    ],
)
@pytest.mark.parametrize("extent", [1, 4])
def test_a_finite_chain_of_two_shapes_is_refused(
    changed: str, message: str, extent: int
) -> None:
    """Every count of states or symbols is that of the cell's objects."""
    with pytest.raises(QiecDiagnosticError) as refused:
        loads(_finite(**{changed: extent}))
    assert message.format(extent) in str(refused.value)


@pytest.mark.parametrize(
    ("changed", "message"),
    [
        ("start", "the type of 'start' is Real[Fin 3] and the type of the state"),
        ("rows", "transition_location' of type Real[Fin 3] at its codomain `State`"),
        ("columns", "the last axis of its first argument, of extent 3"),
        ("spread", "the spread of the state 'z' is 3 and the number of coordinates"),
        ("loading", "operands of `*` are tensors of differing shapes"),
        ("seen", "the location of 'y' is 1 and the number of coordinates of 'y' is 3"),
        ("noise", "the spread of 'y' is 3 and the number of coordinates of 'y' is 1"),
    ],
)
def test_a_gaussian_chain_of_two_shapes_is_refused(changed: str, message: str) -> None:
    """Every dimension of the state and of an observation is one number."""
    with pytest.raises(QiecDiagnosticError) as refused:
        loads(_gaussian(**{changed: 3}))
    assert message in str(refused.value)
