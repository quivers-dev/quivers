"""Inline family parameters preserve valid values near their boundaries."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator

import pytest
import torch
import torch.distributions as distributions
from torch.distributions import constraints

from quivers.continuous.family_spec import ParamSpec
from quivers.continuous import inline, param_transforms
from quivers.continuous.tensor_backend import TensorBackend
from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.effects.interpreter import REFERENCE_EVALUATOR
from quivers.effects.joint_plan import COMPILED_EVALUATOR
from quivers.qiec import QiecModule, run_named
from quivers.qiec.execution import parse_static_arguments
from quivers.qiec.numbers import NumberDomain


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


_CHOICE = """
object One : FinSet 1
program choice(weights : Real[Fin 4]) : One -> Int
    observe z : One <- Categorical(probs=weights)
    let point = 0
    return point
export choice
"""

_CHOICES = """
define given[n : Nat, v : Nat](p : Real[Fin n, Fin v], id : Int[Fin n]) : Real[Fin n] !{} =
    return for i : Fin n. weight_value(log_prob(Categorical(probs=p[i]), id[i]))
define level[n : Nat](p : Real[Fin n], id : Int[Fin n]) : Real[Fin n] !{} =
    return for i : Fin n. weight_value(log_prob(Categorical(probs=for j : Fin 4. p[i]), id[i]))
define shared[n : Nat, v : Nat](p : Real[Fin v], id : Int[Fin n]) : Real[Fin n] !{} =
    return for i : Fin n. weight_value(log_prob(Categorical(probs=p), id[i]))
"""


@pytest.mark.parametrize(
    "log_joint",
    [COMPILED_EVALUATOR.log_joint, REFERENCE_EVALUATOR.log_joint],
    ids=["compiled", "reference"],
)
def test_equal_probabilities_held_as_one_entry_are_a_law(
    log_joint: Callable[
        [MonadicProgram, torch.Tensor, dict[str, torch.Tensor]], torch.Tensor
    ],
) -> None:
    """A vector that repeats one entry is checked as the vector it is."""
    program = loads(_CHOICE).morphism
    assert isinstance(program, MonadicProgram)
    run = torch.zeros(1, 1)
    given = {"weights": torch.tensor(0.25).expand(4), "z": torch.tensor([2])}
    score = log_joint(program, run, given)
    assert float(score) == pytest.approx(-math.log(4), rel=1e-6)
    given["weights"] = torch.tensor(1.0).expand(4)
    with pytest.raises(ValueError, match="its entries sum to 4"):
        log_joint(program, run, given)


@pytest.mark.parametrize(
    ("name", "static", "probabilities"),
    [
        ("given", ("n=3", "v=4"), torch.tensor(0.25, dtype=torch.float64).expand(3, 4)),
        ("level", ("n=3",), torch.full((3,), 0.25, dtype=torch.float64)),
        (
            "shared",
            ("n=3", "v=4"),
            torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64),
        ),
    ],
    ids=["given", "constant-by-category", "constant-by-row"],
)
def test_a_tensor_computation_scores_probabilities_repeated_along_an_axis(
    name: str, static: tuple[str, ...], probabilities: torch.Tensor
) -> None:
    program = loads(_CHOICES)
    module = program.qiec
    assert isinstance(module, QiecModule)
    chosen = torch.tensor([0, 2, 3])
    whole = (
        probabilities[:, None].expand(3, 4)
        if name == "level"
        else probabilities.expand(3, 4)
    )
    expected = whole.clone()[torch.arange(3), chosen].log()
    compiled = program.compile_tensor(name, static_arguments=static)
    torch.testing.assert_close(compiled(probabilities, chosen), expected)
    reference = run_named(
        module,
        name,
        (probabilities, chosen),
        static_arguments=parse_static_arguments(module, name, static),
        distributions=TensorBackend(),
        numbers=NumberDomain.of(probabilities),
    ).value
    assert isinstance(reference, torch.Tensor)
    torch.testing.assert_close(reference, expected)


def test_a_matrix_of_one_repeated_entry_is_checked_as_a_matrix() -> None:
    """The matrix of ones is singular, and its one entry is positive."""
    with pytest.raises(ValueError, match="must satisfy"):
        param_transforms._validate_parameter(
            torch.tensor(1.0).expand(2, 2),
            constraints.positive_definite,
        )


def test_a_check_reads_a_repeated_point_once_and_whole() -> None:
    simplex = constraints.simplex
    row = torch.tensor([0.1, 0.2, 0.3, 0.4])
    repeated = param_transforms.distinct_entries(row.expand(50, 4), simplex.event_dim)
    assert repeated.shape == (1, 4)
    level = torch.full((3, 1), 0.25).expand(50, 3, 4)
    assert param_transforms.distinct_entries(level, simplex.event_dim).shape == (
        1,
        3,
        4,
    )
    assert param_transforms.distinct_entries(level, 0).shape == (1, 3, 1)


def test_a_check_of_a_point_does_not_cover_a_longer_point_of_its_entry() -> None:
    simplex = constraints.simplex
    one = torch.ones(1)
    checked: list[tuple[torch.Tensor, constraints.Constraint]] = [(one, simplex)]
    assert param_transforms.covered(one.expand(5, 1), simplex, checked)
    assert not param_transforms.covered(one.expand(4), simplex, checked)
