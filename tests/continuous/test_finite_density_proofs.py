"""A finite density proves its parameters are in their sets.

Seven laws are scored before their location, scale or rate is checked, because
their log density is finite only at members (`FamilySpec.finite_proves`). The
proof is about the formula as it is computed, so a formula rewritten into an
algebraically equal one can lose it. Each such parameter is run here at every
boundary of its set, at points inside, on the edge of and beyond the support,
on both runtimes, and each value outside must be refused as an eager check
refuses it.
"""

from __future__ import annotations

import math
from functools import cache

import pytest
import torch

from quivers._domain_errors import ParameterDomainError
from quivers._parameter_domains import entrywise
from quivers.continuous.family_spec import FAMILY_REGISTRY, closed_log_prob
from quivers.continuous.inline import MixedInlineDistribution
from quivers.dsl import loads
from quivers.program import Program
from quivers.qiec.execution import ExecutionFailure
from quivers.qiec.families import FAMILIES

_LAWS = {
    "Cauchy": ("loc", "scale"),
    "Exponential": ("rate",),
    "HalfCauchy": ("scale",),
    "HalfNormal": ("scale",),
    "Laplace": ("loc", "scale"),
    "LogNormal": ("loc", "scale"),
    "Normal": ("loc", "scale"),
}
_PAIRS = [(law, name) for law, names in _LAWS.items() for name in names]
_HALF_LINE = ("Exponential", "HalfCauchy", "HalfNormal", "LogNormal")
_SMALLEST = math.ulp(0.0)
_BOUNDARY = (
    -math.inf,
    -1e300,
    -1.0,
    -_SMALLEST,
    -0.0,
    0.0,
    _SMALLEST,
    1.0,
    1e300,
    math.inf,
    math.nan,
)
_POINTS = (-math.inf, -1.0, -0.0, 0.0, _SMALLEST, 0.5, 1.0, 2.0, 1e300, math.inf)


def _number(value: float) -> torch.Tensor:
    return torch.tensor(value, dtype=torch.float64)


def _member(law: str, name: str, value: float) -> bool:
    constraint = FAMILIES[law].parameter(name).constraint
    return bool(entrywise(constraint)(_number(value)))


def _source(law: str, rows: int | None) -> str:
    shape = "Real" if rows is None else "Real[Fin Row]"
    inputs = ", ".join(f"p_{name} : {shape}" for name in _LAWS[law])
    given = ", ".join(f"{name}=p_{name}" for name in _LAWS[law])
    plate = "" if rows is None else " : Row"
    objects = "" if rows is None else f"object Row : FinSet {rows}\n"
    return (
        f"object One : FinSet 1\n{objects}\n"
        f"program seen({inputs}) : One -> Real 1\n"
        f"    observe y{plate} <- {law}({given})\n"
        "    return y\n\nexport seen\n"
    )


@cache
def _program(law: str, rows: int | None = None) -> Program:
    """One program per law, so that a value outside meets a recorded run."""
    program = loads(_source(law, rows))
    shape = () if rows is None else (rows,)
    members = {
        f"p_{name}": torch.ones(shape, dtype=torch.float64) for name in _LAWS[law]
    }
    for _ in range(3):
        _scored(program, {**members, "y": torch.ones(shape, dtype=torch.float64)})
    return program


def _scored(program: Program, data: dict[str, torch.Tensor]) -> torch.Tensor:
    return program.morphism.log_joint(torch.zeros(1, dtype=torch.long), dict(data))


def _site(program: Program) -> MixedInlineDistribution:
    """The compiled law of the program's one draw."""
    laws = [
        part
        for part in program.morphism.modules()
        if isinstance(part, MixedInlineDistribution)
    ]
    assert len(laws) == 1
    return laws[0]


def test_the_table_names_every_law_scored_before_its_checks() -> None:
    stated = {
        name: spec.finite_proves
        for name, spec in FAMILY_REGISTRY.items()
        if spec.finite_proves
    }
    # The laws scored by category are run in tests/qiec/test_prepared_densities.py.
    by_category = dict.fromkeys(("Categorical", "OneHotCategorical"), {"logits"})
    assert stated == {
        **{law: frozenset(names) for law, names in _LAWS.items()},
        **by_category,
    }


@pytest.mark.parametrize(("law", "name"), _PAIRS)
def test_no_point_has_a_finite_density_at_a_value_outside(law: str, name: str) -> None:
    """The formula itself is infinite or NaN, with no check run."""
    spec = FAMILY_REGISTRY[law]
    for value in _BOUNDARY:
        if _member(law, name, value):
            continue
        for dtype in (torch.float32, torch.float64):
            given = {
                key: torch.tensor(value if key == name else 1.0, dtype=dtype)
                for key in _LAWS[law]
            }
            dist = spec.dist_class(**given, validate_args=False)
            density = closed_log_prob(dist, torch.tensor(_POINTS, dtype=dtype))
            assert density is not None
            assert not bool(torch.isfinite(density).any()), (value, density)


@pytest.mark.parametrize(("law", "name"), _PAIRS)
def test_a_value_outside_is_refused_as_an_eager_check_refuses_it(
    law: str, name: str
) -> None:
    program = _program(law)
    site = _site(program)
    outside = [value for value in _BOUNDARY if not _member(law, name, value)]
    assert len(outside) >= 3
    for value in outside:
        given = [_number(value if key == name else 1.0) for key in _LAWS[law]]
        with pytest.raises(ParameterDomainError) as eager:
            site.build([item.reshape(1) for item in given])
        text = str(eager.value)
        assert f"{law} {name}" in text and "'y'" in text
        data = {f"p_{key}": item for key, item in zip(_LAWS[law], given, strict=True)}
        for point in _POINTS:
            data["y"] = _number(point)
            with pytest.raises(ParameterDomainError) as scored:
                _scored(program, data)
            assert str(scored.value) == text, point
            with pytest.raises((ExecutionFailure, ValueError)) as referred:
                program.run("seen", data=dict(data), sites={})
            assert text in str(referred.value), point


@pytest.mark.parametrize(("law", "name"), _PAIRS)
def test_one_entry_outside_is_refused_wherever_it_is(law: str, name: str) -> None:
    """Every row's density is read, whichever row holds the value."""
    program = _program(law, rows=3)
    value = math.nan if name == "loc" else -1.0
    for row in range(3):
        data = {f"p_{key}": torch.ones(3, dtype=torch.float64) for key in _LAWS[law]}
        data[f"p_{name}"][row] = value
        data["y"] = torch.ones(3, dtype=torch.float64)
        with pytest.raises(ParameterDomainError, match=f"{law} {name}"):
            _scored(program, data)


@pytest.mark.parametrize(("law", "name"), _PAIRS)
def test_a_member_whose_density_is_not_finite_is_scored(law: str, name: str) -> None:
    """A density that proves nothing sends the check, which a member passes."""
    program = _program(law)
    spec = FAMILY_REGISTRY[law]
    members = [value for value in _BOUNDARY if _member(law, name, value)]
    assert members
    for value in members:
        given = {key: _number(value if key == name else 1.0) for key in _LAWS[law]}
        point = _number(1.0)
        expected = spec.dist_class(**given, validate_args=False).log_prob(point)
        data = {**{f"p_{key}": item for key, item in given.items()}, "y": point}
        scored = _scored(program, data).sum()
        assert torch.equal(scored, expected) or (
            bool(scored.isnan()) and bool(expected.isnan())
        )


@pytest.mark.parametrize(
    ("law", "name"), [pair for pair in _PAIRS if pair[0] in _HALF_LINE]
)
def test_the_parameter_is_refused_before_a_point_beyond_the_support(
    law: str, name: str
) -> None:
    """With both wrong, a caller sees the parameter's refusal on either runtime.

    With the parameter a member, the compiled runtime refuses the point.
    """
    program = _program(law)
    data = {f"p_{key}": _number(1.0) for key in _LAWS[law]}
    data["y"] = _number(-1.0)
    with pytest.raises(ValueError, match="within the support") as at_the_point:
        _scored(program, data)
    assert not isinstance(at_the_point.value, ParameterDomainError)
    data[f"p_{name}"] = _number(math.nan)
    with pytest.raises(ParameterDomainError, match=f"at site 'y', {law} {name}"):
        _scored(program, data)
    with pytest.raises(
        (ExecutionFailure, ValueError), match=f"at site 'y', {law} {name}"
    ):
        program.run("seen", data=dict(data), sites={})
