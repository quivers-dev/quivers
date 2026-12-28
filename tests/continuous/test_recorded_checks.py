"""A builder's own parameter check stands in for the distribution's.

`_validated_build` skips a distribution's check of a parameter only when the
builder checked the same entries against the same constraint. These tests
show the refusals stay: a bad parameter is refused whether the builder or
the distribution checks it, and a tensor that only shares storage with a
checked one is checked again. A finite Normal density discharges the
location check. A nonfinite density causes the builder to check the
location and name the offending site.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.distributions as D
from torch.distributions import constraints

import quivers.continuous.param_transforms as parameter_domains
from quivers._domain_errors import ParameterDomainError
from quivers._positions import RefusedRunError, map_runs
from quivers.continuous import inline
from quivers.continuous.inline import _normal_builder, _validated_build
from quivers.dsl import loads


def _float(*values: float) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float64)


def test_a_broadcast_of_a_checked_tensor_is_covered() -> None:
    scale = _float(0.5)
    with parameter_domains.recorded_checks() as checked:
        parameter_domains.positive_parameter(scale)
    _, broadcast = torch.broadcast_tensors(torch.zeros(4, dtype=torch.float64), scale)
    assert parameter_domains.covered(broadcast, constraints.positive, checked)
    assert not parameter_domains.covered(broadcast, constraints.real, checked)


def test_a_slice_of_the_same_storage_is_not_covered() -> None:
    packed = _float(0.5, -1.0, 2.0)
    with parameter_domains.recorded_checks() as checked:
        parameter_domains.positive_parameter(packed[:1])
    assert not parameter_domains.covered(packed[1:2], constraints.positive, checked)
    assert not parameter_domains.covered(packed[:1].expand(3), constraints.positive, [])


def test_checks_outside_the_context_are_not_recorded() -> None:
    with parameter_domains.recorded_checks() as checked:
        pass
    parameter_domains.positive_parameter(_float(1.0))
    assert checked == []


def test_a_negative_scale_is_still_refused() -> None:
    with pytest.raises(ValueError, match="greater than zero"):
        _validated_build(_normal_builder, [_float(0.0, 1.0), _float(-1.0)])


def test_an_unchecked_parameter_is_still_checked() -> None:
    def builder(params: list[torch.Tensor]) -> D.Distribution:
        return D.Normal(params[0], params[1])

    with pytest.raises(ValueError, match="Expected parameter scale"):
        _validated_build(builder, [_float(0.0, 1.0), _float(-1.0)])
    with pytest.raises(ValueError, match="Expected parameter loc"):
        _validated_build(builder, [_float(float("nan")), _float(1.0)])


def test_a_mapped_real_parameter_distinguishes_nan_and_infinity() -> None:
    """A vector location refuses only the position containing NaN."""

    def check(location: torch.Tensor) -> torch.Tensor:
        dist = _validated_build(_normal_builder, [location, _float(1.0)])
        assert isinstance(dist, D.Normal)
        return dist.loc

    locations = torch.stack([_float(-math.inf, math.inf), _float(1.0, 2.0)])
    torch.testing.assert_close(map_runs(check, locations), locations)
    locations[1, 1] = math.nan
    with pytest.raises(RefusedRunError) as refusal:
        map_runs(check, locations)
    assert refusal.value.position == 1


def test_a_covered_parameter_is_not_checked_again() -> None:
    reads: list[torch.Tensor] = []
    original = constraints.positive.check

    def counting(value: torch.Tensor) -> torch.Tensor:
        reads.append(value)
        return original(value)

    positive = constraints.positive
    try:
        positive.check = counting  # pyright: ignore[reportAttributeAccessIssue]
        _validated_build(_normal_builder, [_float(0.0, 1.0), _float(2.0)])
    finally:
        del positive.check
    assert reads == []


_SHIFTED = """
object Latent : FinSet 9
object Out : Real 1
program shifted : Latent -> Out
    let v <- sample Normal(loc=0.0, scale=3.0)
    let mu = v - v
    observe x : Latent <- Normal(loc=mu, scale=1.0)
    return x
export shifted
"""


def _shifted_joint(v: float) -> torch.Tensor:
    observations = {"v": _float(v)[0], "x": torch.zeros(9, dtype=torch.float64)}
    return loads(_SHIFTED).morphism.log_joint(torch.zeros(1, 1), observations)


def test_a_nan_location_is_refused_through_the_density() -> None:
    assert torch.isfinite(_shifted_joint(1.0)).all()
    with pytest.raises(
        ParameterDomainError,
        match="^at site 'x', Normal loc must be a finite real number, not nan$",
    ):
        _shifted_joint(math.inf)


def test_the_location_check_is_the_deferred_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checks: list[torch.Tensor] = []
    original = inline.demand_parameter

    def record(
        value: torch.Tensor,
        family: str,
        parameter: str,
        constraint: str,
        precision: torch.dtype | None = None,
        *,
        rejects: bool = False,
    ) -> None:
        if family == "Normal" and parameter == "loc":
            checks.append(value)
        original(value, family, parameter, constraint, precision, rejects=rejects)

    monkeypatch.setattr(inline, "demand_parameter", record)
    assert torch.isfinite(_shifted_joint(1.0)).all()
    assert not checks
    with pytest.raises(ParameterDomainError, match="Normal loc"):
        _shifted_joint(math.inf)
    assert len(checks) == 1
    assert torch.isnan(checks[0]).all()
    # Without that check the location reaches the constructor of torch, whose
    # refusal names no site, so the refusal above is the deferred check's.
    monkeypatch.setattr(inline, "demand_parameter", lambda *given, **options: None)
    with pytest.raises(ValueError, match="^Expected parameter loc of distribution"):
        _shifted_joint(math.inf)
