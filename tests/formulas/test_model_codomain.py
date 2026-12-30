"""The codomain a formula's program declares, per law and per response.

Oracle: the value each law samples, read from its definition. A normal or gamma
response is a real number, a count is an integer, a Bernoulli response a truth
value, an ordinal score an integer, and a categorical response one of its
classes. A program of several
responses returns one value of each.
"""

from __future__ import annotations

import pandas as pd
import pytest

from quivers.dsl import loads
from quivers.formulas import bf, formula_to_qvr, mixture, set_rescor


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "x": [-1.0, 0.0, 1.0, 2.0],
            "real": [0.4, 0.8, 1.4, 2.0],
            "other": [1.0, -0.2, 0.3, 0.6],
            "count": [0, 2, 1, 4],
            "truth": [0, 1, 1, 0],
            "grade": [1, 2, 3, 2],
        }
    )


def _codomain(source: str) -> str:
    """The text after the arrow of the one program a source declares."""
    (header,) = [
        line for line in source.splitlines() if line.startswith("program model")
    ]
    return header.split(" -> ")[1]


@pytest.mark.parametrize(
    ("response", "family", "codomain"),
    [
        ("real", "gaussian", "Real 1"),
        ("real", "gamma", "Real 1"),
        ("count", "poisson", "Int"),
        ("count", "negative_binomial", "Int"),
        ("count", "zero_inflated_poisson", "Int"),
        ("truth", "bernoulli", "Bool"),
        ("grade", "cumulative", "Int"),
    ],
)
def test_a_response_lies_in_the_space_of_its_law(
    response: str, family: str, codomain: str
) -> None:
    source = formula_to_qvr(f"{response} ~ x", data=_frame(), family=family)
    assert _codomain(source) == codomain
    loads(source)


@pytest.mark.parametrize(
    ("response", "component", "codomain"),
    [("real", "gaussian", "Real 1"), ("count", "poisson", "Int")],
)
def test_a_mixture_lies_in_the_space_of_its_components(
    response: str, component: str, codomain: str
) -> None:
    source = formula_to_qvr(
        f"{response} ~ x", data=_frame(), family=mixture(component, component)
    )
    assert _codomain(source) == codomain
    loads(source)


def test_a_categorical_response_lies_in_its_classes() -> None:
    source = formula_to_qvr("grade ~ x", data=_frame(), family="categorical")
    name = _codomain(source)
    assert f"object {name} : FinSet 3" in source
    loads(source)


def test_separate_responses_have_one_factor_each() -> None:
    source = formula_to_qvr(
        bf("real ~ x") + bf("count ~ x", family="poisson"), data=_frame()
    )
    assert _codomain(source) == "Real 1 * Int"
    loads(source)


def test_correlated_responses_are_one_real_table() -> None:
    source = formula_to_qvr(
        bf("real ~ x") + bf("other ~ x") + set_rescor(True), data=_frame()
    )
    assert _codomain(source) == "Real 1"
    loads(source)
