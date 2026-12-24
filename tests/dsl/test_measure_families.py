"""Measure families: one registry field, one spread rule, one boundary.

A family whose registry record marks it a measure denotes a measure whose
total mass may differ from one, and a ``sample`` or ``observe`` step
divides it by that mass at its boundary. The field is read once, at the
step, for every such family alike. A family applied inside another, as a
mixture component or a restriction's base, takes a number written for a
tensor parameter by the rule a step's family takes it by: the other
arguments fix the extents the number fills.
"""

from __future__ import annotations

import math

import pytest
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.families import FAMILIES

_WEIGHTS = (0.4, 1.0, 0.6)
_MEANS = (-1.0, 0.0, 2.0)
_RESPONSES = (0.4, -0.7)


def _normal_log_density(x: float, loc: float, scale: float) -> float:
    """The normal log density, written out.

    Parameters
    ----------
    x : float
        The point.
    loc : float
        The mean.
    scale : float
        The standard deviation.

    Returns
    -------
    float
        The log density.
    """
    return (
        -0.5 * ((x - loc) / scale) ** 2 - math.log(scale) - 0.5 * math.log(2 * math.pi)
    )


def _normal_mass(low: float, high: float, loc: float, scale: float) -> float:
    """The normal probability of an interval.

    Parameters
    ----------
    low, high : float
        The interval's endpoints.
    loc : float
        The mean.
    scale : float
        The standard deviation.

    Returns
    -------
    float
        ``P(low <= Y <= high)``.
    """

    def cdf(x: float) -> float:
        return 0.5 * (1 + math.erf((x - loc) / (scale * math.sqrt(2))))

    return cdf(high) - cdf(low)


def _inner_density(x: float, scales: tuple[float, ...]) -> float:
    """The density of ``sum_k w_k N(m_k, s_k)`` at a point, not normalized.

    Parameters
    ----------
    x : float
        The point.
    scales : tuple[float, ...]
        The component scales.

    Returns
    -------
    float
        The density.
    """
    return sum(
        w * math.exp(_normal_log_density(x, m, s))
        for w, m, s in zip(_WEIGHTS, _MEANS, scales, strict=True)
    )


def _component_source(component: str) -> str:
    """A program observing a two-component mixture whose first component is given.

    Parameters
    ----------
    component : str
        The first component's application.

    Returns
    -------
    str
        The module.
    """
    return f"""object Row : FinSet 2
object Component : FinSet 3

object Values : Real 1

program mix(w : Real[Fin Component], m : Real[Fin Component], y : Real[Fin Row]) : Row -> Values
    observe y : Row <- Mixture(weights=[0.25, 0.75], components=[{component}, Normal(loc=0.0, scale=1.0)])
    return y

export mix
"""


def _restricted_source(base: str) -> str:
    """A program observing a restriction of the given base to ``[-1, 3]``.

    Parameters
    ----------
    base : str
        The base's application.

    Returns
    -------
    str
        The module.
    """
    return f"""object Row : FinSet 2
object Component : FinSet 3

object Values : Real 1

program mix(w : Real[Fin Component], m : Real[Fin Component], y : Real[Fin Row]) : Row -> Values
    observe y : Row <- Restrict(base={base}, low=-1.0, high=3.0)
    return y

export mix
"""


def _scores(
    source: str, responses: tuple[float, ...] = _RESPONSES
) -> tuple[float, float]:
    """The log joint of the program ``mix`` on both runtimes.

    Parameters
    ----------
    source : str
        The module.
    responses : tuple[float, ...]
        The observed ``y``, one per row.

    Returns
    -------
    tuple[float, float]
        The reference machine's and the compiled runtime's scores.
    """
    data = {"w": _WEIGHTS, "m": _MEANS, "y": responses}
    loaded = loads(source)
    reference = loaded.run("mix", data=data, seed=0)
    assert reference.log_joint is not None
    program = loaded.morphism
    assert isinstance(program, MonadicProgram)
    compiled = program.log_joint(
        torch.zeros((1, 1), dtype=torch.float64),
        {
            name: torch.tensor(value, dtype=torch.float64)
            for name, value in data.items()
        },
    )
    return float(reference.log_joint), float(compiled.sum())


def test_the_measure_families_are_the_registry_records_that_say_so() -> None:
    """The field, not a list of names, marks a family a measure."""
    marked = {name for name, record in FAMILIES.items() if record.measure}
    assert marked == {
        "Independent",
        "Mixture",
        "MixtureNormal",
        "Restrict",
        "Transformed",
    }


@pytest.mark.parametrize(
    "component",
    [
        "MixtureNormal(weights=w, loc=m, scale=0.5)",
        "MixtureNormal(weights=w, loc=m, scale=[0.5, 0.5, 0.5])",
    ],
)
def test_a_mixture_component_spreads_a_number_as_a_step_does(component: str) -> None:
    """A number for the component's scale fills the components its weights fix."""
    inner_mass = sum(_WEIGHTS)
    mass = 0.25 * inner_mass + 0.75
    expected = sum(
        math.log(
            0.25 * _inner_density(y, (0.5, 0.5, 0.5))
            + 0.75 * math.exp(_normal_log_density(y, 0.0, 1.0))
        )
        - math.log(mass)
        for y in _RESPONSES
    )
    reference, compiled = _scores(_component_source(component))
    assert reference == pytest.approx(expected, abs=1e-12)
    assert compiled == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize(
    "base",
    [
        "MixtureNormal(weights=w, loc=m, scale=0.5)",
        "MixtureNormal(weights=w, loc=m, scale=[0.5, 0.5, 0.5])",
    ],
)
def test_a_restricted_base_spreads_a_number_as_a_step_does(base: str) -> None:
    """A number for the base's scale fills the components its weights fix."""
    mass = sum(
        w * _normal_mass(-1.0, 3.0, m, 0.5)
        for w, m in zip(_WEIGHTS, _MEANS, strict=True)
    )
    expected = sum(
        math.log(_inner_density(y, (0.5, 0.5, 0.5))) - math.log(mass)
        for y in _RESPONSES
    )
    reference, compiled = _scores(_restricted_source(base))
    assert reference == pytest.approx(expected, abs=1e-12)
    assert compiled == pytest.approx(expected, abs=1e-9)
    # A response outside the interval has no density under the restriction.
    outside = _scores(_restricted_source(base), (0.4, -1.3))
    assert outside == (-math.inf, -math.inf)


def test_a_nested_number_whose_extents_nothing_fixes_is_refused() -> None:
    """With every component parameter a number, no argument fixes the count."""
    source = _component_source("MixtureNormal(weights=1.0, loc=0.0, scale=0.5)")
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source)
    assert raised.value.code == "qiec-program"
    assert "no other argument fixes" in raised.value.message


def test_nested_components_of_different_counts_are_refused() -> None:
    """Weights over three components and locations over two are refused, as at a step."""
    source = _component_source("MixtureNormal(weights=w, loc=[0.0, 1.0], scale=0.5)")
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source)
    assert raised.value.code == "qiec-program"
    assert "incompatible or underdetermined parameter/event extents" in (
        raised.value.message
    )
