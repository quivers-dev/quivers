"""A ``marginalize`` block's lets are read where the block is checked.

A block's body is checked as a computation of its own, so a let of the
block that builds a record or a variant, or reads one, is compiled from
that computation, and a name two blocks bind is each block's own. Each
program's compiled log-density is pinned to the finite sum it denotes.
"""

from __future__ import annotations

import math

import pytest
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads

_HEAD = """object Trial : FinSet 1
object Coin : FinSet 2
object Flags : Bool

record Pair {left : Real, right : Real}

define start(a : Real, b : Real) : Pair !{} =
    let pair : Pair = {left = a, right = b}
    return pair

"""

_ONE = """program p(y : Bool) : Trial -> Flags
    let pair <- start(0.2, 0.7)
    let prior_c = [0.4, 0.6]
    marginalize c : Coin <- Categorical(probs=prior_c)
        let chance = select(c == 1, pair.left, pair.right)
        observe y <- Bernoulli(probs=chance)
    return y

export p
"""

_TWO = """program p(y : Bool, x : Bool) : Trial -> Flags
    let pair <- start(0.2, 0.7)
    let prior_c = [0.4, 0.6]
    marginalize c : Coin <- Categorical(probs=prior_c)
        let chance = select(c == 1, pair.left, pair.right)
        observe y <- Bernoulli(probs=chance)
    let prior_d = [0.1, 0.9]
    marginalize d : Coin <- Categorical(probs=prior_d)
        let chance = select(d == 1, pair.right, 0.5 * pair.left)
        observe x <- Bernoulli(probs=chance)
    return y

export p
"""

_BUILT = """program p(y : Bool) : Trial -> Flags
    let prior_c = [0.4, 0.6]
    marginalize c : Coin <- Categorical(probs=prior_c)
        let odds : Pair = {left = 0.2, right = 0.7}
        let chance = select(c == 1, odds.left, odds.right)
        observe y <- Bernoulli(probs=chance)
    return y

export p
"""

_VARIANT = """define level(mark : <none, some : Real>) : Real !{} =
    case mark
        none =>
            return 0.5
        some(v) =>
            return v

program p(y : Bool) : Trial -> Flags
    let prior_c = [0.4, 0.6]
    marginalize c : Coin <- Categorical(probs=prior_c)
        let mark : <none, some : Real> = <some = 0.3>
        let chance = level(mark)
        observe y <- Bernoulli(probs=chance)
    return y

export p
"""

_CARRIED = """program p(y : Bool) : Trial -> Flags
    let prior_c = [0.4, 0.6]
    marginalize c : Coin <- Categorical(probs=prior_c)
        let mark : <none, some : Real> = <some = 0.3>
        let chance = select(c == 1, 0.2, 0.7)
        observe y <- Bernoulli(probs=chance)
    return y

export p
"""

_BESIDE = """program p(y : Bool) : Trial -> Flags
    let mark : <none, some : Real> = <some = 0.3>
    let prior_c = [0.4, 0.6]
    marginalize c : Coin <- Categorical(probs=prior_c)
        let chance = select(c == 1, 0.2, 0.7)
        observe y <- Bernoulli(probs=chance)
    return y

export p
"""


def _log_density(source: str, data: dict[str, bool]) -> float:
    """The compiled log-density of a program at its data.

    Parameters
    ----------
    source : str
        The program, without the shared declarations.
    data : dict[str, bool]
        The value of each observed flag.

    Returns
    -------
    float
        The joint log-density.
    """
    model = loads(_HEAD + source).morphism
    assert isinstance(model, MonadicProgram)
    values = {name: torch.tensor(value) for name, value in data.items()}
    return float(model.log_joint(torch.zeros(1, 1), values))


@pytest.mark.parametrize(
    "source",
    [_ONE, _BUILT, _CARRIED, _BESIDE],
    ids=["read", "built-and-read", "variant-within", "variant-outside"],
)
@pytest.mark.parametrize("y", [True, False])
def test_a_block_scores_its_mixture(source: str, y: bool) -> None:
    chance = 0.4 * 0.7 + 0.6 * 0.2
    expected = math.log(chance if y else 1.0 - chance)
    assert _log_density(source, {"y": y}) == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("y", [True, False])
@pytest.mark.parametrize("x", [True, False])
def test_a_name_two_blocks_bind_is_each_blocks_own(y: bool, x: bool) -> None:
    first = 0.4 * 0.7 + 0.6 * 0.2
    second = 0.1 * 0.1 + 0.9 * 0.7
    expected = math.log(first if y else 1.0 - first) + math.log(
        second if x else 1.0 - second
    )
    actual = _log_density(_TWO, {"y": y, "x": x})
    assert actual == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("y", [True, False])
def test_a_block_builds_a_variant_its_call_analyzes(y: bool) -> None:
    expected = math.log(0.3 if y else 0.7)
    assert _log_density(_VARIANT, {"y": y}) == pytest.approx(expected, abs=1e-6)
