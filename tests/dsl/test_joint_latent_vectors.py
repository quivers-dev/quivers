"""A block whose weight reads its whole latent vector sums the joint values.

The oracle enumerates the vector's values here, and the same model is also
written with one latent over the ``2^n`` codes of the vector.
"""

from __future__ import annotations

import itertools
import math

import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

type Host = float | int | tuple[float, ...]

HEAD = "object Trial : FinSet 1\n\n"
Y = 1.3


def _normal(value: float, loc: float) -> float:
    """The density of a unit normal."""
    return math.exp(-0.5 * (value - loc) ** 2) / math.sqrt(2 * math.pi)


def _coins(probs: tuple[float, ...]) -> list[tuple[tuple[int, ...], float]]:
    """Every vector of coins with its probability."""
    return [
        (
            values,
            math.prod(p if value else 1 - p for value, p in zip(values, probs)),
        )
        for values in itertools.product((0, 1), repeat=len(probs))
    ]


def _agree(source: str, data: dict[str, Host], expected: float) -> None:
    """Hold both runtimes to a log joint."""
    program = loads(HEAD + source)
    machine = program.run("model", data=data, seed=0)
    assert machine.log_joint is not None
    assert float(machine.log_joint) == pytest.approx(expected, abs=1e-12)
    compiled = program.morphism.log_joint(
        torch.zeros(1, 1, dtype=torch.float64),
        {
            name: torch.as_tensor(
                value, dtype=torch.long if isinstance(value, int) else torch.float64
            )
            for name, value in data.items()
        },
    )
    assert compiled.reshape(-1).tolist() == pytest.approx([expected], abs=1e-9)


def _count_model(size: int, parameter: str = "Real") -> str:
    return (
        f"object Coin : FinSet {size}\n\n"
        f"export program model(p : {parameter}) : Trial -> Real 1\n"
        "    marginalize keep : Coin <- Bernoulli(probs=p)\n"
        "        let count = sum(for i : Fin Coin. select(keep[i], 1.0, 0.0))\n"
        "        observe y <- Normal(loc=count, scale=1.0)\n"
        "    return y\n"
    )


def _code_model(size: int) -> str:
    """The same model with one latent over the codes, last coin fastest."""
    codes = list(itertools.product((0, 1), repeat=size))
    masses = ", ".join(
        repr(math.prod(0.25 if value else 0.75 for value in code)) for code in codes
    )
    counts = ", ".join(f"{float(sum(code))!r}" for code in codes)
    return (
        "export program model(p : Real) : Trial -> Real 1\n"
        f"    let masses = [{masses}]\n"
        f"    let counts = [{counts}]\n"
        "    marginalize code <- Categorical(probs=masses)\n"
        "        let count = counts[code]\n"
        "        observe y <- Normal(loc=count, scale=1.0)\n"
        "    return y\n"
    )


@pytest.mark.parametrize("size", [1, 2, 3])
def test_a_joint_block_is_one_latent_over_the_codes(size: int) -> None:
    expected = math.log(
        sum(mass * _normal(Y, sum(values)) for values, mass in _coins((0.25,) * size))
    )
    data: dict[str, Host] = {"p": 0.25, "y": Y}
    _agree(_count_model(size), data, expected)
    _agree(_code_model(size), data, expected)


def test_each_element_keeps_its_own_probability() -> None:
    probs = (0.1, 0.5, 0.8)
    expected = math.log(
        sum(mass * _normal(Y, sum(values)) for values, mass in _coins(probs))
    )
    _agree(_count_model(3, "Real[Fin Coin]"), {"p": probs, "y": Y}, expected)


def test_a_vector_of_classes_is_enumerated() -> None:
    weights = (0.2, 0.3, 0.5)
    expected = math.log(
        sum(
            weights[a] * weights[b] * _normal(Y, a - 2.0 * b)
            for a in range(3)
            for b in range(3)
        )
    )
    _agree(
        "object Place : FinSet 2\nobject Class : FinSet 3\n\n"
        "export program model(w : Real[Fin 3]) : Trial -> Real 1\n"
        "    marginalize z : Class <- Categorical(probs=w) [over=Place]\n"
        "        let m = real(int(z[0])) - 2.0 * real(int(z[1]))\n"
        "        observe y <- Normal(loc=m, scale=1.0)\n"
        "    return y\n",
        {"w": weights, "y": Y},
        expected,
    )


def test_a_score_may_read_the_whole_vector() -> None:
    expected = math.log(
        sum(
            mass * math.exp(-(sum(values) ** 2)) for values, mass in _coins((0.25,) * 3)
        )
    )
    _agree(
        "object Coin : FinSet 3\n\n"
        "export program model(p : Real) : Trial -> Real 1\n"
        "    marginalize keep : Coin <- Bernoulli(probs=p)\n"
        "        let count = sum(for i : Fin Coin. select(keep[i], 1.0, 0.0))\n"
        "        score w = 0.0 - count * count\n"
        "    let r = 1.0\n    return r\n",
        {"p": 0.25},
        expected,
    )


def test_a_joint_weight_beside_a_weight_of_each_element() -> None:
    xs = (0.4, 1.2)
    expected = math.log(
        sum(
            mass
            * _normal(Y, sum(values))
            * math.prod(_normal(x, float(value)) for x, value in zip(xs, values))
            for values, mass in _coins((0.25, 0.25))
        )
    )
    _agree(
        "object Coin : FinSet 2\n\n"
        "export program model(p : Real) : Trial -> Real 1\n"
        "    marginalize keep : Coin <- Bernoulli(probs=p)\n"
        "        let m = for i : Fin Coin. select(keep[i], 1.0, 0.0)\n"
        "        observe x : Coin <- Normal(loc=m, scale=1.0)\n"
        "        let count = sum(m)\n"
        "        observe y <- Normal(loc=count, scale=1.0)\n"
        "    return y\n",
        {"p": 0.25, "x": xs, "y": Y},
        expected,
    )


def test_a_block_of_separate_elements_is_still_summed_by_element() -> None:
    size = 40
    source = HEAD + (
        f"object Coin : FinSet {size}\nobject Class : FinSet 3\n\n"
        "export program model(w : Real[Fin 3], t : Real[Fin 3]) : Coin -> Real 1\n"
        "    marginalize z : Class <- Categorical(probs=w) [over=Coin]\n"
        "        observe y : Coin <- Normal(loc=t[z], scale=1.0)\n"
        "    return y\n"
    )
    weights, means = (0.2, 0.3, 0.5), (0.0, 1.0, 2.0)
    ys = tuple(0.05 * n for n in range(size))
    run = loads(source).run("model", data={"w": weights, "t": means, "y": ys}, seed=0)
    assert run.log_joint is not None
    assert float(run.log_joint) == pytest.approx(
        sum(
            math.log(sum(w * _normal(y, m) for w, m in zip(weights, means))) for y in ys
        ),
        abs=1e-9,
    )


def test_a_joint_block_beyond_the_bound_is_refused_at_the_block() -> None:
    loads(HEAD + _count_model(16))
    source = HEAD + _count_model(17)
    line = next(
        n for n, row in enumerate(source.splitlines(), 1) if "marginalize" in row
    )
    with pytest.raises(
        QiecDiagnosticError, match=r"2\^17 joint values.*65536"
    ) as error:
        loads(source)
    assert (error.value.line, error.value.column) == (line, 4)


@pytest.mark.parametrize("reduction", ["sum", "mean"])
def test_an_elementwise_reduction_does_not_sum_a_joint_block(reduction: str) -> None:
    source = _count_model(2).replace(
        "Bernoulli(probs=p)", f"Bernoulli(probs=p) [reduction={reduction}]"
    )
    with pytest.raises(QiecDiagnosticError, match="reads the whole latent vector"):
        loads(HEAD + source)


SIZED = """import std.weights as Weights

object Trial : FinSet 1

object Heads : FinSet 3

program coins[n : Nat](p : Real, heads : Fin 3) : Trial -> Heads
    marginalize keep : n <- Bernoulli(probs=p)
        let count = sum(for i : Fin n. select(keep[i], 1, 0))
        let outcome = for r : Fin 3. select(int(r) == count, 1.0, 0.0)
        observe heads <- Categorical(probs=outcome)
    return heads

define weighed[n : Nat](p : Real, heads : Fin 3) : (Fin 3) * LogWeight !{} =
    handle score with Weights.weigh[Fin 3] in
        coins[n](p, heads)

define law[n : Nat](p : Real, heads : Int) : Real !{} =
    let run <- weighed[n](p, from_int[Fin 3](heads))
    return exp(weight_value(run[1]))

define two(heads : Int) : Real !{} =
    law[2](0.25, heads)
"""


@pytest.mark.parametrize(("heads", "mass"), [(0, 0.5625), (1, 0.375), (2, 0.0625)])
def test_the_number_of_heads_among_coins_of_a_static_size(
    heads: int, mass: float
) -> None:
    value = loads(SIZED).run("two", heads).value
    assert float(torch.as_tensor(value)) == pytest.approx(mass, abs=1e-12)
