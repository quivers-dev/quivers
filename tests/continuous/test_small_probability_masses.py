"""Count laws score a small probability as itself.

Each law is scored through a program on both runtimes, at probabilities from
the smallest numbers to the last below one, against its mass function in
exact arithmetic. The wrapped classes of `torch.distributions` move a
probability inside ``[eps, 1 - eps]`` first, which these masses would show.
"""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction

import pytest
import torch
from mpmath import mp

from quivers.dsl import loads
from quivers.modeling.model import Model
from quivers.qiec import sample_program

type _Value = bool | int | float | list[int] | list[float]

_LADDER = (1e-300, 1e-20, 1e-8, 0.5, 1.0 - 1e-8, 1.0 - 2.0**-53)
_SCALARS: dict[str, tuple[str, str, bool | int, Callable[[Fraction], Fraction]]] = {
    "Bernoulli-true": ("Bernoulli(probs=q)", "Bool", True, lambda p: p),
    "Bernoulli-false": (
        "Bernoulli(probs=q)",
        "Bool",
        False,
        lambda p: 1 - p,
    ),
    "Binomial": (
        "Binomial(total_count=5, probs=q)",
        "Int",
        2,
        lambda p: 10 * p**2 * (1 - p) ** 3,
    ),
    "Geometric": (
        "Geometric(probs=q)",
        "Int",
        3,
        lambda p: p * (1 - p) ** 3,
    ),
    "NegativeBinomial": (
        "NegativeBinomial(total_count=2.0, probs=q)",
        "Int",
        3,
        lambda p: 4 * (1 - p) ** 2 * p**3,
    ),
}
_VECTORS: dict[
    str, tuple[str, str, int | list[int], Callable[[Fraction, Fraction], Fraction]]
] = {
    "Categorical": ("Categorical(probs=q)", "Fin 2", 0, lambda p, _: p),
    "OneHotCategorical": (
        "OneHotCategorical(probs=q) [over=Class]",
        "Int[Fin 2]",
        [1, 0],
        lambda p, _: p,
    ),
    "Multinomial": (
        "Multinomial(total_count=5, probs=q)",
        "Int[Fin 2]",
        [2, 3],
        lambda p, other: 10 * p**2 * other**3,
    ),
}


def _log(mass: Fraction) -> float:
    """The logarithm of an exact mass, correctly rounded."""
    with mp.workdps(700):
        return float(mp.log(mass.numerator) - mp.log(mass.denominator))


def _scores(law: str, type_: str, point: _Value, given: _Value) -> tuple[float, float]:
    """The log mass of a point under each runtime.

    Parameters
    ----------
    law : str
        The law, whose probability is ``q``.
    type_ : str
        The type of the point.
    point : bool | int | float | list[int] | list[float]
        The point.
    given : bool | int | float | list[int] | list[float]
        The probability, or the vector of them.

    Returns
    -------
    tuple[float, float]
        The reference machine's and the compiled runtime's, without the
        standard normal draw at zero that the program also scores.
    """
    probs = "Real[Fin 2]" if isinstance(given, list) else "Real"
    source = (
        "object One : FinSet 1\nobject Class : FinSet 2\nobject Values : Real 1\n\n"
        f"program p(y : {type_}, q : {probs}) : One -> Values\n"
        "    let z <- sample Normal(loc=0.0, scale=1.0)\n"
        f"    observe y <- {law}\n    return z\nexport p\n"
    )
    normal = float(-mp.log(2 * mp.pi) / 2)
    module = loads(source).qiec
    assert module is not None
    data = {
        name: tuple(value) if isinstance(value, list) else value
        for name, value in (("y", point), ("q", given))
    }
    machine = sample_program(module, "p", data=data, sites={"z": 0.0}).log_joint
    bound = Model(source).bind(
        {"y": torch.tensor(point), "q": torch.tensor(given, dtype=torch.float64)}
    )
    latent = {"z": torch.zeros(1, 1, dtype=torch.float64)}
    compiled = bound.program.log_joint(bound.input, {**bound.tensor_data(), **latent})
    return float(machine) - normal, float(compiled.sum()) - normal


@pytest.mark.parametrize("probs", _LADDER)
@pytest.mark.parametrize("name", _SCALARS)
def test_a_scalar_probability_scores_as_itself(name: str, probs: float) -> None:
    law, type_, point, mass = _SCALARS[name]
    expected = _log(mass(Fraction(probs)))
    for score in _scores(law, type_, point, probs):
        assert score == pytest.approx(expected, rel=1e-13, abs=1e-14)


@pytest.mark.parametrize("small", [1e-300, 1e-20, 1e-8, 0.5])
@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("name", _VECTORS)
def test_a_vector_probability_scores_as_itself(
    name: str, first: bool, small: float
) -> None:
    law, type_, point, mass = _VECTORS[name]
    given = [small, 1.0 - small] if first else [1.0 - small, small]
    expected = _log(mass(Fraction(given[0]), Fraction(given[1])))
    for score in _scores(law, type_, point, given):
        assert score == pytest.approx(expected, rel=1e-13, abs=1e-14)


@pytest.mark.parametrize("name", ["OneHotCategorical", "Categorical"])
def test_a_category_of_probability_zero_has_no_mass(name: str) -> None:
    law, type_, point, _mass = _VECTORS[name]
    assert _scores(law, type_, point, [0.0, 1.0]) == (-torch.inf, -torch.inf)
