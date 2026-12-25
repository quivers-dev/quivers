"""Invalid inline parameters reject proposals without hiding program errors."""

import math

import pytest
import torch

from quivers.continuous.param_transforms import (
    positive_parameter,
    closed_interval_clamp,
)
from quivers.dsl import loads
from quivers.inference.mcmc import PotentialFn
from quivers._positions import rejects_position
from quivers.inference.registry import LatentRegistry
from quivers.qiec.tensor_kernels import SingularSystem
from tests.benchmarks.datasets import neal_funnel


def _potential() -> PotentialFn:
    data = neal_funnel()
    registry = LatentRegistry.from_model(data.model, {"x"})
    return PotentialFn(data.model, registry, torch.zeros(1, 1), data.observations)


def test_inline_scale_underflow_rejects_proposal() -> None:
    potential = _potential()
    assert torch.isfinite(potential.check_initial(torch.zeros(1)))
    value, grad = potential.value_and_grad(torch.tensor([-1000.0]))
    assert torch.isneginf(value)
    torch.testing.assert_close(grad, torch.zeros(1), rtol=0, atol=0)


def test_invalid_initial_scale_still_raises() -> None:
    with pytest.raises(
        ValueError,
        match="at site 'x', Normal scale must be a finite positive real number",
    ):
        _potential().check_initial(torch.tensor([-1000.0]))


def test_tiny_valid_scale_keeps_its_potential_gradient() -> None:
    value, grad = _potential().value_and_grad(torch.tensor([-40.0]))
    expected = -0.5 * (-40 / 3) ** 2 - math.log(3) - 5 * math.log(2 * math.pi) + 180
    torch.testing.assert_close(value, torch.tensor(expected), rtol=1e-6, atol=1e-5)
    torch.testing.assert_close(grad, torch.tensor([40 / 9 - 4.5]), rtol=1e-4, atol=1e-6)


def test_parameter_validator_is_identified_by_its_raising_frame() -> None:
    with pytest.raises(ValueError) as genuine:
        positive_parameter(torch.tensor(0.0))
    assert rejects_position(genuine.value)
    with pytest.raises(ValueError) as unrelated:
        raise ValueError(str(genuine.value))
    assert not rejects_position(unrelated.value)


def test_closed_domain_proposal_rejection_keeps_initial_validation_strict() -> None:
    model = loads("""
object Obs : FinSet 1
object Out : Real 1
program p : Obs -> Out
    let q <- sample Normal(loc=0.5, scale=1.0)
    observe y : Obs <- Bernoulli(probs=q)
    return q
export p
""").morphism
    registry = LatentRegistry.from_model(model, {"y"})
    potential = PotentialFn(model, registry, torch.zeros(1, 1), {"y": torch.ones(1)})
    assert torch.isfinite(potential.check_initial(torch.tensor([0.5])))
    for invalid in [-0.1, 1.1]:
        value, grad = potential.value_and_grad(torch.tensor([invalid]))
        assert torch.isneginf(value)
        torch.testing.assert_close(grad, torch.zeros(1), rtol=0, atol=0)
        with pytest.raises(ValueError):
            potential.check_initial(torch.tensor([invalid]))
    with pytest.raises(ValueError) as genuine:
        closed_interval_clamp(0.0, 1.0)(torch.tensor(1.1))
    assert rejects_position(genuine.value)
    with pytest.raises(ValueError) as unrelated:
        raise ValueError(str(genuine.value))
    assert not rejects_position(unrelated.value)


def test_checked_cholesky_refuses_only_invalid_proposals() -> None:
    model = loads("""
object Obs : FinSet 1
object Axis : FinSet 2
object Out : Real 1
program p(left : Real[Fin Axis, Fin Axis]) : Obs -> Out
    let q <- sample Normal(loc=1.0, scale=1.0)
    let covariance = q * left
    let l = cholesky(covariance)
    let totals = sum(l)
    let centre = sum(totals)
    observe y : Obs <- Normal(loc=centre, scale=1.0)
    return q
export p
""").morphism
    registry = LatentRegistry.from_model(model, {"y"})
    potential = PotentialFn(
        model, registry, torch.zeros(1, 1), {"left": torch.eye(2), "y": torch.ones(1)}
    )
    valid = torch.tensor([1.0])
    invalid = torch.tensor([-1.0])
    expected = potential.check_initial(valid)
    assert torch.isfinite(expected)
    warmed, _ = potential.value_and_grad(valid)
    torch.testing.assert_close(warmed, expected)
    with pytest.raises(SingularSystem) as error:
        potential.check_initial(invalid)
    assert error.value.code == "linalg:singular-system"
    value, gradient = potential.value_and_grad(invalid)
    assert torch.isneginf(value)
    torch.testing.assert_close(gradient, torch.zeros_like(invalid), rtol=0, atol=0)
    with torch.no_grad():
        torch.testing.assert_close(potential.log_density(valid), expected)
        assert torch.isneginf(potential.log_density(invalid))
    batch = potential.log_density_batch(torch.stack((valid, invalid)))
    torch.testing.assert_close(batch, torch.stack((expected, value)))
