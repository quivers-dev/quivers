"""Inline family parameters preserve valid values near their boundaries."""

from __future__ import annotations

import math
from collections.abc import Iterator

import pytest
import torch
import torch.distributions as distributions

from quivers.continuous.family_spec import ParamSpec
from quivers.continuous import inline, param_transforms
from quivers.dsl import loads


@pytest.mark.parametrize(
    "builder,parameters",
    [
        ("_bernoulli_builder", [1.1]),
        ("_beta_binomial_builder", [-1.0, 1.0, 1.0]),
        ("_zero_inflated_poisson_builder", [-0.1, 1.0]),
        ("_zero_inflated_poisson_builder", [0.5, -1.0]),
        ("_hurdle_poisson_builder", [1.1, 1.0]),
        ("_zero_one_inflated_beta_builder", [0.5, 1.0, 1.1, 0.5]),
    ],
)
def test_handwritten_builders_reject_invalid_closed_parameters(
    builder: str, parameters: list[float]
) -> None:
    with pytest.raises(ValueError):
        getattr(inline, builder)([torch.tensor(p) for p in parameters])


@pytest.fixture(autouse=True)
def double_precision_parameters() -> Iterator[None]:
    """Use representable interior parameters in both construction paths."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


@pytest.mark.parametrize("transform", ["softplus", "softplus_shifted", "exp"])
def test_positive_inline_parameters_are_preserved(transform: str) -> None:
    """Valid positive values retain their value and derivative."""
    parameter = ParamSpec(name="scale", transform=transform)
    values = torch.tensor(
        [1e-14, 1e-10, 1e-7, 0.5], dtype=torch.float64, requires_grad=True
    )
    actual = parameter.inline_clamp(values)
    torch.testing.assert_close(actual, values, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), values)[0], torch.ones_like(values)
    )


@pytest.mark.parametrize(
    "family,parameters,value",
    [
        ("Normal", {"loc": 0.0, "scale": 1e-10}, 0.0),
        ("LogNormal", {"loc": 0.0, "scale": 1e-10}, 1.0),
        ("HalfNormal", {"scale": 1e-10}, 5e-11),
        ("HalfCauchy", {"scale": 1e-10}, 2e-10),
        ("Exponential", {"rate": 1e-10}, 3.0),
        ("Gamma", {"concentration": 1e-10, "rate": 0.7}, 0.8),
        ("Gamma", {"concentration": 2.0, "rate": 1e-10}, 1.0),
        ("Beta", {"concentration1": 1e-10, "concentration0": 0.7}, 0.3),
        ("Laplace", {"loc": 0.0, "scale": 1e-10}, 2e-10),
        ("StudentT", {"df": 1e-10, "loc": 0.0, "scale": 1.0}, 0.5),
        ("Weibull", {"scale": 1e-10, "concentration": 2.0}, 5e-11),
        ("Geometric", {"probs": 1e-10}, 0.0),
        ("NegativeBinomial", {"total_count": 2.0, "probs": 1.0 - 1e-10}, 0.0),
    ],
)
@pytest.mark.parametrize("literal", [False, True])
def test_inline_density_preserves_valid_parameters(
    family: str, parameters: dict[str, float], value: float, literal: bool
) -> None:
    """Literal and runtime arguments agree with independent distributions."""
    arguments = ", ".join(
        f"{name}={number!r}" if literal else f"{name}=p_{name}"
        for name, number in parameters.items()
    )
    source = f"""
object Resp : FinSet 2
object Out : Real 1
program p : Resp -> Out
    let a <- sample Normal(loc=0.0, scale=1.0)
    observe y : Resp <- {family}({arguments})
    return a
export p
"""
    dtype = torch.float64
    tensors = {
        name: torch.tensor(number, dtype=dtype) for name, number in parameters.items()
    }
    values = torch.full((2,), value, dtype=dtype)
    observations = {"a": torch.tensor(0.0), "y": values}
    observations.update({f"p_{name}": tensor for name, tensor in tensors.items()})
    distribution = getattr(distributions, family)
    expected = distribution(**tensors).log_prob(values).sum() - 0.5 * math.log(
        2 * math.pi
    )
    actual = loads(source).morphism.log_joint(torch.zeros(1, 1), observations)[0]
    torch.testing.assert_close(
        actual.to(expected.dtype), expected, rtol=1e-5, atol=1e-5
    )
    clipped = {
        name: tensor.clamp(1e-7, 1.0 - 1e-7)
        if name == "probs"
        else tensor.clamp_min(1e-7)
        if name != "loc"
        else tensor
        for name, tensor in tensors.items()
    }
    wrong = distribution(**clipped).log_prob(values).sum() - 0.5 * math.log(2 * math.pi)
    assert not torch.isclose(expected, wrong, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("value", [-20.0, -32.0, -40.0, -60.0])
def test_conditioned_funnel_joint_and_gradient(value: float) -> None:
    """The conditioned joint has the Gaussian conditional's exact slope."""
    source = """
object Latent : FinSet 9
object Out : Real 1
program funnel : Latent -> Out
    let v <- sample Normal(loc=0.0, scale=3.0)
    let sigma = exp(0.5 * v)
    observe x : Latent <- Normal(loc=0.0, scale=sigma)
    return v
export funnel
"""
    v = torch.tensor(value, dtype=torch.float64, requires_grad=True)
    actual = loads(source).morphism.log_joint(
        torch.zeros(1, 1), {"v": v, "x": torch.zeros(9, dtype=torch.float64)}
    )[0]
    expected = -0.5 * (v / 3) ** 2 - math.log(3) - 5 * math.log(2 * math.pi) - 4.5 * v
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
    gradient = torch.autograd.grad(actual, v)[0]
    torch.testing.assert_close(gradient, -v / 9 - 4.5, rtol=0, atol=1e-6)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan])
def test_a_broadcast_parameter_is_checked_at_its_one_entry(bad: float) -> None:
    """A parameter broadcast along an axis is refused for its one entry."""
    good = torch.tensor([[1.0], [2.0]]).expand(2, 50)
    assert param_transforms.positive_parameter(good) is good
    bad_entry = torch.tensor([[1.0], [bad]]).expand(2, 50)
    with pytest.raises(ValueError, match="greater than zero"):
        param_transforms.positive_parameter(bad_entry)


def test_a_built_distribution_checks_each_distinct_parameter_entry() -> None:
    """Parameters are checked per distinct entry; values are still validated."""

    def build(params: list[torch.Tensor]) -> distributions.Distribution:
        return distributions.Normal(params[0], params[1])

    loc = torch.zeros(3, 1).expand(3, 40)
    built = inline._validated_build(build, [loc, torch.ones(3, 1).expand(3, 40)])
    assert built._validate_args
    with pytest.raises(ValueError, match="support"):
        built.log_prob(torch.full((3, 40), math.nan))
    with pytest.raises(ValueError, match="Expected parameter scale"):
        inline._validated_build(
            build, [loc, torch.tensor([[1.0], [-1.0], [1.0]]).expand(3, 40)]
        )
    with pytest.raises(ValueError, match="Expected parameter loc"):
        inline._validated_build(
            build,
            [torch.tensor([[0.0], [math.nan], [0.0]]).expand(3, 40), torch.ones(3, 40)],
        )


def test_positive_normal_scale_and_nan_observation_are_rechecked_on_replay() -> None:
    """A warmed scalar-scale observation retains its support and scale errors."""
    source = """
object Datum : FinSet 3
object Out : Real 1
program score_normal(noise : Real) : Datum -> Out
    let mu <- sample Normal(loc=0.0, scale=1.0)
    observe y : Datum <- Normal(loc=mu, scale=noise)
    return mu
export score_normal
"""
    program = loads(source).morphism
    run = torch.zeros(1, 1)
    values = {
        "mu": torch.tensor([0.5]),
        "noise": torch.tensor([2.0]),
        "y": torch.zeros(3),
    }
    expected = program.log_joint(run, values)
    torch.testing.assert_close(program.log_joint(run, values), expected, atol=0, rtol=0)
    values["y"][1] = math.inf
    assert torch.isneginf(program.log_joint(run, values)).all()
    values["y"][1] = math.nan
    with pytest.raises(ValueError, match="support"):
        program.log_joint(run, values)
    values["y"].zero_()
    values["noise"].zero_()
    with pytest.raises(
        ValueError,
        match="at site 'y', Normal scale must be a finite positive real number",
    ):
        program.log_joint(run, values)
