"""Native constructor boundaries preserve carriers and reject structural errors."""

import math

import pytest
import torch

from quivers.continuous import TensorBackend
from quivers.continuous._batch_selection import select_batch
from quivers.continuous.inline import (
    _build_operator_value,
    _literal_scalar,
    _raw_distribution_value,
    make_fixed_categorical,
)
from quivers.continuous.measure import Independent
from quivers.core.objects import FinSet
from quivers.dsl import parse
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.qiec import run_program, sample_program


def _operator(name, values):
    return _build_operator_value(
        name,
        tuple(values.values()),
        {},
        bound=True,
        parameter_names=tuple(values),
        families=None,
    )


@pytest.mark.parametrize(
    "family,values",
    [
        ("Restrict", {"base": 0.0, "low": -1.0}),
        ("Truncated", {"base": 0.0, "low": -1.0, "high": 1.0}),
        ("Normalize", {"base": 0.0}),
        ("Pushforward", {"base": 0.0, "bijector": "Exp"}),
        ("Independent", {"base": 0.0, "reinterpreted_batch_ndims": 0}),
    ],
)
def test_compositional_bases_require_real_native_distributions(family, values):
    with pytest.raises(ValueError, match="Distribution"):
        _raw_distribution_value(family, values)


@pytest.mark.parametrize("flag", [1, 0.5, "true"])
def test_endpoint_flags_require_boolean_values(flag):
    with pytest.raises(TypeError, match="Boolean"):
        _operator(
            "Restrict",
            {
                "base": torch.distributions.Normal(0.0, 1.0),
                "low": -1.0,
                "lower_closed": flag,
            },
        )


def test_mixture_component_list_is_validated_at_shared_distribution_boundary():
    base = torch.distributions.Normal(0.0, 1.0)
    with pytest.raises(ValueError, match="Distribution"):
        _operator("Mixture", {"weights": [0.5, 0.5], "components": [base, 3.0]})
    actual = _operator(
        "Mixture",
        {
            "weights": [0.3, 0.7],
            "components": [base, torch.distributions.Normal(2.0, 1.0)],
        },
    )
    value = torch.tensor(0.4)
    expected = torch.logaddexp(
        math.log(0.3) + base.log_prob(value),
        math.log(0.7) + torch.distributions.Normal(2.0, 1.0).log_prob(value),
    )
    torch.testing.assert_close(actual.log_prob(value), expected)


@pytest.mark.parametrize("count", [0, 1, torch.tensor(0), torch.tensor(1)])
def test_independent_tensor_counts_retain_the_existing_scalar_integer_contract(count):
    base = torch.distributions.Normal(torch.tensor([0.0, 1.0]), torch.ones(2))
    actual = Independent(base, count)
    expected = torch.distributions.Independent(base, int(count))
    value = torch.tensor([0.3, 0.7])
    torch.testing.assert_close(actual.log_prob(value), expected.log_prob(value))
    assert actual.reinterpreted_batch_ndims == int(count)


@pytest.mark.parametrize(
    "count", [True, 0.5, torch.tensor(True), torch.tensor(0.5), torch.tensor([1])]
)
def test_independent_invalid_counts_are_not_numerically_coerced(count):
    base = torch.distributions.Normal(torch.zeros(2), torch.ones(2))
    with pytest.raises((TypeError, ValueError), match="integer"):
        _operator("Independent", {"base": base, "reinterpreted_batch_ndims": count})


@pytest.mark.parametrize("family", ["Restrict", "Truncated"])
def test_literal_restriction_endpoints_keep_double_precision_and_parameter_gradients(
    family,
):
    loc = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)
    scale = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
    lower = -0.7
    upper = 1.3
    base = torch.distributions.Normal(loc, scale)
    actual = _raw_distribution_value(
        family, {"base": base, "low": lower, "high": upper}
    )
    value = torch.tensor(0.4, dtype=torch.float64)
    expected = base.log_prob(value)
    if family == "Truncated":
        expected = (
            expected
            - (
                base.cdf(torch.tensor(upper, dtype=torch.float64))
                - base.cdf(torch.tensor(lower, dtype=torch.float64))
            ).log()
        )
    torch.testing.assert_close(actual.log_prob(value), expected, rtol=2e-12, atol=2e-12)
    actual_gradient = torch.autograd.grad(
        actual.log_prob(value), (loc, scale), retain_graph=True
    )
    expected_gradient = torch.autograd.grad(expected, (loc, scale))
    for measured, oracle in zip(actual_gradient, expected_gradient, strict=True):
        torch.testing.assert_close(measured, oracle, rtol=2e-11, atol=2e-11)


def test_literal_tensor_endpoints_keep_autograd_identity():
    lower = torch.tensor(-0.7, dtype=torch.float64, requires_grad=True)
    upper = torch.tensor(1.3, dtype=torch.float64, requires_grad=True)
    base = torch.distributions.Normal(
        torch.tensor(0.2, dtype=torch.float64), torch.tensor(0.7, dtype=torch.float64)
    )
    actual = _raw_distribution_value(
        "Truncated", {"base": base, "low": lower, "high": upper}
    )
    value = torch.tensor(0.4, dtype=torch.float64)
    expected = base.log_prob(value) - (base.cdf(upper) - base.cdf(lower)).log()
    for measured, oracle in zip(
        torch.autograd.grad(actual.log_prob(value), (lower, upper), retain_graph=True),
        torch.autograd.grad(expected, (lower, upper)),
        strict=True,
    ):
        torch.testing.assert_close(measured, oracle, rtol=2e-11, atol=2e-11)


def test_checked_logitnormal_trace_retains_density_and_pathwise_gradients():
    source = """\
object Row : FinSet 1

object Values : Real 1

program projection(location : Real, scale : Real) : Row -> Values
    let p <- sample LogitNormal(mu=location, sigma=scale)
    return p

export projection
"""
    module = lower_qvr_to_qiec(parse(source))
    location, scale, point = (
        torch.tensor(x, dtype=torch.float64, requires_grad=True)
        for x in (-0.3, 0.85, 0.6)
    )
    data = {"location": location, "scale": scale}
    backend = TensorBackend()
    observed = run_program(
        module, "projection", sites={"p": point}, data=data, distributions=backend
    )
    logit = point.log() - torch.log1p(-point)
    residual = (logit - location) / scale
    expected = (
        -0.5 * residual.square()
        - scale.log()
        - 0.5 * math.log(2 * math.pi)
        - point.log()
        - torch.log1p(-point)
    )
    assert observed.log_joint.dtype == torch.float64
    torch.testing.assert_close(observed.log_joint, expected)
    actual = torch.autograd.grad(observed.log_joint, (location, scale, point))
    intended = torch.autograd.grad(expected, (location, scale, point))
    for measured, oracle in zip(actual, intended, strict=True):
        torch.testing.assert_close(measured, oracle)

    with torch.random.fork_rng():
        torch.manual_seed(17)
        drawn = sample_program(
            module, "projection", data=data, distributions=backend
        ).value
    assert isinstance(drawn, torch.Tensor)
    assert 0 < drawn < 1
    assert drawn.dtype == location.dtype
    assert drawn.device == location.device
    derivative = torch.autograd.grad(drawn, location)[0]
    torch.testing.assert_close(derivative, drawn * (1 - drawn))


@pytest.mark.parametrize("names", [("loc", "scale"), ("mu", "sigma")])
def test_raw_logitnormal_preserves_open_support_and_does_not_clip_the_density(names):
    zero = torch.zeros((), dtype=torch.float64)
    one = torch.ones_like(zero)
    distribution = _raw_distribution_value("LogitNormal", dict(zip(names, (zero, one))))
    neighbour = torch.nextafter(one, zero)
    points = torch.stack((zero - 1, zero, neighbour, one, one + 1))
    scored = distribution.log_prob(points)
    logit = neighbour.log() - torch.log1p(-neighbour)
    expected = (
        -0.5 * logit.square()
        - 0.5 * math.log(2 * math.pi)
        - neighbour.log()
        - torch.log1p(-neighbour)
    )
    torch.testing.assert_close(scored[2], expected, rtol=1e-13, atol=0)
    assert torch.isneginf(scored[[0, 1, 3, 4]]).all()
    with pytest.raises(ValueError, match="must be greater than zero"):
        _raw_distribution_value("LogitNormal", dict(zip(names, (zero, zero))))


def test_conditional_logitnormal_scores_the_draw_and_its_derivative_in_both_tails():
    """A recurrent cell can draw values between 1 - 1e-7 and 1."""
    from quivers.continuous.families import ConditionalLogitNormal
    from quivers.continuous.param_source import IdentitySource
    from quivers.continuous.spaces import Euclidean

    cell = ConditionalLogitNormal(
        Euclidean(name="input", dim=4),
        Euclidean(name="state", dim=2),
        param_source=IdentitySource(4),
    )
    raw = torch.tensor([[0.2, -0.3, 0.8, 1.5]], dtype=torch.float64, requires_grad=True)
    value = raw.new_tensor([[1e-10, 0.9999999982578776]], requires_grad=True)
    actual = cell.log_prob(raw, value)
    loc, log_scale = raw.chunk(2, dim=-1)
    z = value.log() - (-value).log1p()
    density = torch.distributions.Normal(loc, log_scale.exp()).log_prob(z)
    expected = (density - value.log() - (-value).log1p()).sum(dim=-1)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), (raw, value)),
        torch.autograd.grad(expected.sum(), (raw, value)),
    )
    for edge in (0.0, 1.0):
        assert torch.isneginf(cell.log_prob(raw, value.new_tensor([[edge, 0.5]]))).all()


def test_logitnormal_batch_selection_preserves_the_unclipped_density():
    means = torch.tensor([-0.2, 0.3], dtype=torch.float64, requires_grad=True)
    distribution = _raw_distribution_value("LogitNormal", {"loc": means, "scale": 1.0})
    values = torch.stack(
        (
            means.new_tensor(0.0),
            torch.nextafter(means.new_tensor(1.0), means.new_tensor(0.0)),
        )
    )
    active = torch.tensor([[False, True], [True, True]])
    expanded = distribution.expand(active.shape)
    selected = select_batch(expanded, active)
    scores = expanded.log_prob(values)
    expected = scores[active]
    actual = selected.log_prob(values.expand(active.shape)[active])
    torch.testing.assert_close(actual, expected)
    assert torch.isneginf(actual[1])
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), means)[0],
        torch.autograd.grad(expected.sum(), means)[0],
    )


@pytest.mark.parametrize("values", [0.5, [0.25, 0.75], (0.25, 0.75), torch.tensor(0.5)])
def test_fixed_categorical_scalar_and_vector_literals_keep_native_law(values):
    actual = make_fixed_categorical(
        values, FinSet(name="Class", cardinality=2), parameterization="probs"
    )
    value = torch.tensor([1])
    expected = math.log(0.75) if isinstance(values, (list, tuple)) else math.log(0.5)
    torch.testing.assert_close(
        actual.log_prob(torch.zeros(1, 1), value), torch.tensor([expected])
    )


@pytest.mark.parametrize("values", [[1, 3], (1.0, 3.0)])
def test_fixed_categorical_refuses_weights_off_the_simplex(values):
    morphism = make_fixed_categorical(
        values, FinSet(name="Class", cardinality=2), parameterization="probs"
    )
    with pytest.raises(ValueError, match="probability simplex: its entries sum to 4.0"):
        morphism.log_prob(torch.zeros(1, 1), torch.tensor([1]))


@pytest.mark.parametrize(
    "value", [None, "0.5", torch.ones(2), torch.distributions.Normal(0.0, 1.0)]
)
def test_fixed_categorical_refuses_non_scalar_literal_leaves(value):
    with pytest.raises(TypeError, match="real scalar literal"):
        make_fixed_categorical(
            value, FinSet(name="Class", cardinality=2), parameterization="probs"
        )


def test_scalar_boundary_keeps_integer_lexemes_exact_until_family_validation():
    integer = 2**53 + 1
    assert _literal_scalar(integer, "test") == integer
    assert isinstance(_literal_scalar(integer, "test"), int)


def test_real_numeric_scalar_protocol_preserves_optional_array_backend_inputs():
    np = pytest.importorskip("numpy")
    for scalar in (np.float32(0.5), np.float64(0.5), np.int64(1)):
        literal = _literal_scalar(scalar, "test")
        assert literal == scalar
        actual = make_fixed_categorical(
            [scalar, 1 - scalar],
            FinSet(name="Class", cardinality=2),
            parameterization="probs",
        )
        torch.testing.assert_close(
            actual.log_prob(torch.zeros(1, 1), torch.tensor([0])),
            torch.tensor([math.log(float(scalar))]),
        )
