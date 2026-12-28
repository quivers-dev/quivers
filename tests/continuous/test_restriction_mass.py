"""A law restricted to an interval is divided by the interval's probability.

Both runtimes score each program. The expected densities divide the base
law's density by the difference of its distribution function at the bounds,
in 60-digit arithmetic. An interval of probability zero has no such law, and
both runtimes refuse it with one message.
"""

from __future__ import annotations

import pytest
import torch
from mpmath import mp

from quivers._domain_errors import ParameterDomainError
from quivers._positions import rejects_position
from quivers.dsl import loads
from quivers.modeling.model import Model
from quivers.qiec import sample_program
from quivers.qiec.execution import ExecutionFailure

_RESTRICTIONS = ("Restrict", "Truncated")
_REFUSAL = "Normalize requires a finite positive measure mass"


def _source(law: str) -> str:
    """A program that observes one value of a law with bounds from its data."""
    return (
        "object One : FinSet 1\nobject Values : Real 1\n\n"
        "program p(y : Real, a : Real, b : Real) : One -> Values\n"
        "    let z <- sample Normal(loc=0.0, scale=1.0)\n"
        f"    observe y <- {law}\n    return z\nexport p\n"
    )


def _machine(source: str, data: dict[str, float], z: float = 0.0) -> float:
    """The reference machine's log joint density."""
    module = loads(source).qiec
    assert module is not None
    return float(sample_program(module, "p", data=data, sites={"z": z}).log_joint)


def _compiled(source: str, data: dict[str, float], z: float = 0.0) -> float:
    """The compiled runtime's log joint density."""
    held = {n: torch.tensor(v, dtype=torch.float64) for n, v in data.items()}
    bound = Model(source).bind(held)
    latent = {"z": torch.full((1, 1), z, dtype=torch.float64)}
    score = bound.program.log_joint(bound.input, {**bound.tensor_data(), **latent})
    return float(score.sum())


def _normal(value: float) -> float:
    """The log density of the standard normal law."""
    return float(-(mp.mpf(value) ** 2) / 2 - mp.log(2 * mp.pi) / 2)


@pytest.mark.parametrize("family", _RESTRICTIONS)
@pytest.mark.parametrize(
    ("low", "high", "point"),
    [(-1.0, 2.0, 0.3), (0.5, 0.5 + 1e-6, 0.5), (6.0, 7.0, 6.5)],
)
def test_the_density_is_divided_by_the_interval_mass(
    family: str, low: float, high: float, point: float
) -> None:
    source = _source(f"{family}(base=Normal(loc=0.0, scale=1.0), low=a, high=b)")
    with mp.workdps(60):
        mass = mp.ncdf(mp.mpf(high)) - mp.ncdf(mp.mpf(low))
        expected = _normal(0.0) + _normal(point) - float(mp.log(mass))
    data = {"y": point, "a": low, "b": high}
    assert _machine(source, data) == pytest.approx(expected, rel=1e-9)
    assert _compiled(source, data) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("family", _RESTRICTIONS)
def test_a_component_keeps_the_mass_its_operator_gives(family: str) -> None:
    """A restriction weighs its component by the mass it kept, and a truncation by one."""
    source = _source(
        "Mixture(weights=[0.5, 0.5], components=["
        f"{family}(base=Normal(loc=0.0, scale=1.0), low=a, high=b), "
        "Normal(loc=1.0, scale=1.0)])"
    )
    with mp.workdps(60):
        kept = mp.ncdf(2) - mp.ncdf(-1)
        inside = mp.npdf(mp.mpf(0.25))
        beside = mp.npdf(mp.mpf(0.25) - 1)
        if family == "Truncated":
            density = (inside / kept + beside) / 2
        else:
            density = (inside + beside) / (kept + 1)
        expected = _normal(0.0) + float(mp.log(density))
    data = {"y": 0.25, "a": -1.0, "b": 2.0}
    assert _machine(source, data) == pytest.approx(expected, rel=1e-12)
    assert _compiled(source, data) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("family", _RESTRICTIONS)
@pytest.mark.parametrize(
    ("base", "low", "high"),
    [
        ("Uniform(low=0.0, high=1.0)", 2.0, 3.0),
        ("Exponential(rate=1.0)", -2.0, -1.0),
    ],
)
def test_an_interval_of_probability_zero_is_refused(
    family: str, base: str, low: float, high: float
) -> None:
    source = _source(f"{family}(base={base}, low=a, high=b)")
    data = {"y": low, "a": low, "b": high}
    with pytest.raises(ExecutionFailure, match=_REFUSAL):
        _machine(source, data)
    with pytest.raises(ParameterDomainError) as refused:
        _compiled(source, data)
    assert str(refused.value) == f"at site 'y', {_REFUSAL}"


@pytest.mark.parametrize(
    ("family", "message"),
    [("Restrict", _REFUSAL), ("Truncated", "Truncated low must be below high")],
)
def test_an_interval_of_one_point_is_refused(family: str, message: str) -> None:
    """`Truncated` declares its bounds apart, and `Restrict` admits an atom."""
    source = _source(f"{family}(base=Normal(loc=0.0, scale=1.0), low=a, high=b)")
    data = {"y": 0.5, "a": 0.5, "b": 0.5}
    with pytest.raises(ExecutionFailure, match=message):
        _machine(source, data)
    with pytest.raises(ParameterDomainError) as refused:
        _compiled(source, data)
    assert str(refused.value) == f"at site 'y', {message}"


@pytest.mark.parametrize("family", _RESTRICTIONS)
def test_a_position_that_empties_the_interval_is_one_a_sampler_rejects(
    family: str,
) -> None:
    """The bound is a draw, so another position has a density."""
    source = _source(f"{family}(base=Uniform(low=0.0, high=1.0), low=z, high=b)")
    data = {"y": 0.75, "a": 0.0, "b": 3.0}
    assert _compiled(source, data, z=0.5) == pytest.approx(
        _normal(0.5) - float(mp.log(0.5)), rel=1e-12
    )
    with pytest.raises(ParameterDomainError) as refused:
        _compiled(source, data, z=2.0)
    assert rejects_position(refused.value)
