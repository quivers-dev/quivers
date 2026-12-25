"""Declared closed-form log densities give their distributions' values exactly.

A family's `FamilySpec.log_density` reads each parameter at its own shape,
where its ``dist_class.log_prob`` reads the parameters broadcast to the
batch. The declaration applies the same operations in the same order, so
every entry must be bitwise equal; a rewrite that is equal only in exact
arithmetic is rejected. Every registered family either declares one or is
listed with the reason it does not.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import cast

import pytest
import torch
import torch.distributions as D
from torch.distributions import constraints

import quivers.continuous.families  # noqa: F401  (registers the families)
from quivers.continuous.family_spec import FAMILY_REGISTRY, closed_log_prob

SEED = 41

type Draw = Callable[[torch.Generator], tuple[torch.Tensor, tuple[torch.Tensor, ...]]]


def _real(generator: torch.Generator, *shape: int) -> torch.Tensor:
    return torch.randn(*shape, generator=generator, dtype=torch.float64)


def _positive(generator: torch.Generator, *shape: int) -> torch.Tensor:
    return torch.rand(*shape, generator=generator, dtype=torch.float64) * 3 + 0.05


def _location_scale(
    generator: torch.Generator,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    return _real(generator, 6, 7) * 3, (_real(generator, 7), _positive(generator, 6, 1))


def _rate(generator: torch.Generator) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    return _positive(generator, 6, 7), (_positive(generator, 7),)


def _scale(generator: torch.Generator) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    value = _real(generator, 6, 7)
    return value, (_positive(generator, 6, 1),)


def _shape_rate(
    generator: torch.Generator,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    return _positive(generator, 6, 7), (
        _positive(generator, 6, 1),
        _positive(generator, 7),
    )


def _student(
    generator: torch.Generator,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    return _real(generator, 6, 7) * 3, (
        _positive(generator, 7),
        _real(generator, 6, 1),
        _positive(generator, 7),
    )


def _interval(
    generator: torch.Generator,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    low = -_positive(generator, 7)
    high = _positive(generator, 6, 1)
    span = high - low
    value = low + span * torch.rand(6, 7, generator=generator, dtype=torch.float64)
    return value, (low, high)


def _built(name: str, params: tuple[torch.Tensor, ...]) -> D.Distribution:
    spec = FAMILY_REGISTRY[name]
    construct = cast("Callable[..., D.Distribution]", spec.dist_class)
    default = D.Distribution._validate_args  # pyright: ignore[reportPrivateUsage]
    D.Distribution.set_default_validate_args(False)
    try:
        return construct(
            **dict(zip(spec.param_names, params, strict=True)), validate_args=False
        )
    finally:
        D.Distribution.set_default_validate_args(default)


def _sampled(
    name: str, params: tuple[torch.Tensor, ...]
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    return _built(name, params).sample(), params


def _unit(generator: torch.Generator, *shape: int) -> torch.Tensor:
    return torch.rand(*shape, generator=generator, dtype=torch.float64) * 0.8 + 0.1


def _lower(generator: torch.Generator, *batch: int, size: int = 3) -> torch.Tensor:
    square = torch.randn(*batch, size, size, generator=generator, dtype=torch.float64)
    covariance = square @ square.mT + size * torch.eye(size, dtype=torch.float64)
    return torch.linalg.cholesky(covariance)


def _two_positive(name: str) -> Draw:
    def draw(
        generator: torch.Generator,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        return _sampled(
            name, (_positive(generator, 7) + 0.5, _positive(generator, 6, 1) + 0.5)
        )

    return draw


def _sampling(
    name: str, params: Callable[[torch.Generator], tuple[torch.Tensor, ...]]
) -> Draw:
    def draw(
        generator: torch.Generator,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        return _sampled(name, params(generator))

    return draw


def _by_constraint(
    generator: torch.Generator,
    constraint: constraints.Constraint,
    shape: tuple[int, ...],
) -> torch.Tensor:
    if constraint.is_discrete:
        return torch.full(shape, 5.0, dtype=torch.float64)
    if constraint is constraints.real:
        return _real(generator, *shape)
    if isinstance(
        constraint, (type(constraints.positive), type(constraints.nonnegative))
    ):
        return _positive(generator, *shape) + 0.3
    return _unit(generator, *shape)


def _drawn(
    name: str, declared: dict[str, constraints.Constraint] | None = None
) -> Callable[[torch.Generator], tuple[torch.Tensor, ...]]:
    """Parameters of a family drawn inside their constraints, alternating
    the shapes ``(7,)`` and ``(6, 1)`` so that they broadcast."""
    spec = FAMILY_REGISTRY[name]

    def draw(generator: torch.Generator) -> tuple[torch.Tensor, ...]:
        table = (
            declared
            if declared is not None
            else cast(
                "dict[str, constraints.Constraint]", spec.dist_class.arg_constraints
            )
        )
        return tuple(
            _by_constraint(
                generator, table[parameter], (7,) if index % 2 == 0 else (6, 1)
            )
            for index, parameter in enumerate(spec.param_names)
        )

    return draw


DRAWS: dict[str, Draw] = {
    "Normal": _location_scale,
    "Laplace": _location_scale,
    "Cauchy": _location_scale,
    "Gumbel": _location_scale,
    "StudentT": _student,
    "Exponential": _rate,
    "Chi2": _rate,
    "Gamma": _shape_rate,
    "HalfNormal": _scale,
    "HalfCauchy": _scale,
    "Uniform": _interval,
    "Beta": _two_positive("Beta"),
    "Kumaraswamy": _two_positive("Kumaraswamy"),
    "LogitBeta": _two_positive("LogitBeta"),
    "InverseGamma": _two_positive("InverseGamma"),
    "LogGamma": _two_positive("LogGamma"),
    "Weibull": _two_positive("Weibull"),
    "Pareto": _two_positive("Pareto"),
    "FisherSnedecor": _sampling(
        "FisherSnedecor", lambda g: (_positive(g, 7) + 2, _positive(g, 6, 1) + 2)
    ),
    "LogNormal": _sampling("LogNormal", lambda g: (_real(g, 7), _positive(g, 6, 1))),
    "VonMises": _sampling("VonMises", lambda g: (_real(g, 7), _positive(g, 6, 1))),
    "Geometric": _sampling("Geometric", lambda g: (_unit(g, 6, 1),)),
    "Poisson": _sampling("Poisson", lambda g: (_positive(g, 6, 1),)),
    "Binomial": _sampling(
        "Binomial",
        lambda g: (torch.full((7,), 5.0, dtype=torch.float64), _unit(g, 6, 1)),
    ),
    "NegativeBinomial": _sampling(
        "NegativeBinomial", lambda g: (_positive(g, 7), _unit(g, 6, 1))
    ),
    "ContinuousBernoulli": _sampling(
        "ContinuousBernoulli", lambda g: (_real(g, 6, 1),)
    ),
    "RelaxedBernoulli": _sampling(
        "RelaxedBernoulli", lambda g: (_positive(g, 7) + 0.2, _real(g, 6, 1))
    ),
    "Dirichlet": _sampling("Dirichlet", lambda g: (_positive(g, 6, 1, 4) + 0.2,)),
    "DirichletMultinomial": _sampling(
        "DirichletMultinomial",
        lambda g: (torch.tensor(5.0, dtype=torch.float64), _positive(g, 6, 1, 4)),
    ),
    "LogisticNormal": _sampling(
        "LogisticNormal", lambda g: (_real(g, 6, 1, 3), _positive(g, 7, 3))
    ),
    "MultivariateNormal": _sampling(
        "MultivariateNormal", lambda g: (_real(g, 6, 1, 3), _lower(g, 7))
    ),
    "LowRankMVN": _sampling(
        "LowRankMVN",
        lambda g: (_real(g, 7, 3), _real(g, 3, 2), _positive(g, 6, 1, 3)),
    ),
    "Wishart": _sampling(
        "Wishart", lambda g: (torch.tensor(5.0, dtype=torch.float64), _lower(g, 6))
    ),
    "ExGaussian": _sampling("ExGaussian", _drawn("ExGaussian")),
    "Frechet": _sampling("Frechet", _drawn("Frechet")),
    "GeneralizedExtremeValue": _sampling(
        "GeneralizedExtremeValue",
        lambda g: (_real(g, 7), _positive(g, 6, 1), 0.2 * _real(g, 7)),
    ),
    "GeneralizedPareto": _sampling(
        "GeneralizedPareto",
        lambda g: (_real(g, 7), _positive(g, 6, 1), 0.2 * _real(g, 7)),
    ),
    "InverseGaussian": _sampling("InverseGaussian", _drawn("InverseGaussian")),
    "ShiftedLogNormal": _sampling("ShiftedLogNormal", _drawn("ShiftedLogNormal")),
    "SkewNormal": _sampling("SkewNormal", _drawn("SkewNormal")),
    "DiscreteWeibull": _sampling("DiscreteWeibull", _drawn("DiscreteWeibull")),
    "HurdleGamma": _sampling("HurdleGamma", _drawn("HurdleGamma")),
    "HurdleLogNormal": _sampling("HurdleLogNormal", _drawn("HurdleLogNormal")),
    "HurdleNegativeBinomial": _sampling(
        "HurdleNegativeBinomial", _drawn("HurdleNegativeBinomial")
    ),
    "ZeroInflatedNegativeBinomial": _sampling(
        "ZeroInflatedNegativeBinomial", _drawn("ZeroInflatedNegativeBinomial")
    ),
    "ZeroInflatedBinomial": _sampling(
        "ZeroInflatedBinomial", _drawn("ZeroInflatedBinomial")
    ),
    "ZeroInflatedBetaBinomial": _sampling(
        "ZeroInflatedBetaBinomial", _drawn("ZeroInflatedBetaBinomial")
    ),
    "AsymmetricLaplace": _sampling("AsymmetricLaplace", _drawn("AsymmetricLaplace")),
    "ZeroInflatedAsymmetricLaplace": _sampling(
        "ZeroInflatedAsymmetricLaplace", _drawn("ZeroInflatedAsymmetricLaplace")
    ),
    "ExtendedBeta": _sampling("ExtendedBeta", _drawn("ExtendedBeta")),
    "Horseshoe": _sampling(
        "Horseshoe", _drawn("Horseshoe", {"scale": constraints.positive})
    ),
    "MultivariateStudentT": _sampling(
        "MultivariateStudentT",
        lambda g: (_positive(g, 6, 1) + 3, _real(g, 7, 3), _lower(g, 7)),
    ),
    "GroupLaplace": _sampling(
        "GroupLaplace", lambda g: (_real(g, 6, 1, 3), _positive(g, 7))
    ),
    "AdditiveLogRatioNormal": _sampling(
        "AdditiveLogRatioNormal", lambda g: (_real(g, 6, 1, 3), _lower(g, 7))
    ),
    "Wiener": _sampling(
        "Wiener",
        lambda g: (
            _positive(g, 7) + 0.5,
            0.1 * _unit(g, 6, 1),
            _unit(g, 7),
            _real(g, 6, 1),
        ),
    ),
}
"""Points and parameters in support, with the parameters at shapes that
broadcast against the points, for each family that declares a density."""


def _reference(
    name: str, value: torch.Tensor, params: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    return _built(name, params).log_prob(value)


DECLARED = sorted(
    name for name, spec in FAMILY_REGISTRY.items() if spec.log_density is not None
)


def test_every_declared_density_is_checked() -> None:
    assert DECLARED == sorted(DRAWS)


@pytest.mark.parametrize("name", DECLARED)
def test_declared_density_equals_log_prob(name: str) -> None:
    spec = FAMILY_REGISTRY[name]
    declared = spec.log_density
    assert declared is not None
    generator = torch.Generator().manual_seed(SEED)
    for _ in range(4):
        value, params = DRAWS[name](generator)
        expected = _reference(name, value, params)
        got = declared(_built(name, params), value, *params)
        assert got.shape == expected.shape
        assert got.dtype == expected.dtype
        assert torch.equal(got, expected)


def test_declared_gradients_equal_log_prob_gradients() -> None:
    generator = torch.Generator().manual_seed(SEED)
    for name in DECLARED:
        spec = FAMILY_REGISTRY[name]
        declared = spec.log_density
        assert declared is not None
        value, params = DRAWS[name](generator)
        leaves = tuple(p.clone().requires_grad_() for p in params)
        expected = torch.autograd.grad(
            _reference(name, value, leaves).sum(),
            leaves,
        )
        got = torch.autograd.grad(
            declared(_built(name, leaves), value, *leaves).sum(), leaves
        )
        for left, right in zip(got, expected, strict=True):
            torch.testing.assert_close(left, right, rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_the_normal_quotient_preserves_values_and_gradients(dtype: torch.dtype) -> None:
    """Negating a real scale term preserves the sign of each derivative."""
    value = torch.tensor([-1.5, -0.0, 0.0, 0.3, 2.2], dtype=dtype, requires_grad=True)
    loc = torch.zeros_like(value, requires_grad=True)
    scale = torch.tensor([0.7, 2.0, 1.0, 0.2, 1.1], dtype=dtype, requires_grad=True)
    declared = FAMILY_REGISTRY["Normal"].log_density
    assert declared is not None
    dist = _built("Normal", (loc, scale))
    got = declared(dist, value, loc, scale)
    expected = dist.log_prob(value)
    assert torch.equal(got, expected)
    leaves = value, loc, scale
    for observed, reference in zip(
        torch.autograd.grad(got.sum(), leaves),
        torch.autograd.grad(expected.sum(), leaves),
        strict=True,
    ):
        assert torch.equal(observed, reference)
        assert torch.equal(torch.signbit(observed), torch.signbit(reference))


def test_a_rewrite_equal_in_exact_arithmetic_is_rejected() -> None:
    def rewritten(
        value: torch.Tensor, loc: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        return (
            -0.5 * ((value - loc) / scale) ** 2
            - scale.log()
            - 0.5 * math.log(2 * math.pi)
        )

    generator = torch.Generator().manual_seed(SEED)
    value, params = DRAWS["Normal"](generator)
    expected = _reference("Normal", value, params)
    assert torch.allclose(rewritten(value, *params), expected)
    assert not torch.equal(rewritten(value, *params), expected)


@pytest.mark.parametrize("name", DECLARED)
def test_declared_nan_propagation_holds_at_every_point(name: str) -> None:
    spec = FAMILY_REGISTRY[name]
    declared = spec.log_density
    assert declared is not None
    generator = torch.Generator().manual_seed(SEED)
    value, params = DRAWS[name](generator)
    # Points outside the support as well: a mask on the point would hide
    # the NaN there.
    points = torch.stack((value, -value, torch.zeros_like(value)))
    for position, parameter in enumerate(spec.param_names):
        if parameter not in spec.nan_propagating:
            continue
        poisoned = list(params)
        poisoned[position] = torch.full_like(params[position], math.nan)
        scored = declared(_built(name, tuple(poisoned)), points, *poisoned)
        assert torch.isnan(scored).all(), parameter


def test_a_masked_parameter_does_not_propagate() -> None:
    spec = FAMILY_REGISTRY["HalfNormal"]
    declared = spec.log_density
    assert declared is not None
    assert "scale" not in spec.nan_propagating
    scale = torch.tensor([math.nan], dtype=torch.float64)
    density = declared(_built("HalfNormal", (scale,)), _float_points(-1.0, 1.0), scale)
    assert not torch.isnan(density).all()


def _float_points(*values: float) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float64)


UNDECLARED: dict[str, str] = {
    "Bernoulli": "its scorer uses authored logits even when probabilities round "
    "to an endpoint",
    "COMPoisson": "its scorer accepts finite log rates whose exponent exceeds "
    "the floating-point range",
    "MatrixNormal": "its scorer reuses the row and column covariance factors",
    "Categorical": "its constructor renormalizes the probabilities it stores, so "
    "rebuilding it from them is not exact",
    "OneHotCategorical": "its constructor renormalizes the logits it stores",
    "Multinomial": "its constructor renormalizes the probabilities it stores",
    "RelaxedOneHotCategorical": "its constructor renormalizes the logits it stores",
    "LogitNormal": "its class, TransformedDistribution, is shared by every "
    "transformed law, so a declaration for it would apply to all of them",
    "TruncatedNormal": "its class is Normal, whose declaration already applies",
    "LKJCholesky": "its constructor takes the dimension, which is not a parameter",
    "ComplexNormal": "not yet declared: complex parameters need their own draws",
    "ComplexWishart": "not yet declared: complex parameters need their own draws",
    "ArmaSeries": "not yet declared: an observed series parameter needs its own draws",
    "CovarianceSeries": "not yet declared: an observed series parameter needs its "
    "own draws",
    "SarSeries": "not yet declared: a sparse pattern parameter needs its own draws",
    "GaussianMarkov": "not yet declared: a sparse pattern parameter needs its own draws",
    "GP": "not yet declared: input locations need their own draws",
    "BernsteinHazard": "not yet declared: spline breaks need their own draws",
}
"""Every registered family without a declared log density, and why."""


def test_every_family_is_declared_or_left_out_for_a_stated_reason() -> None:
    undeclared = sorted(
        name for name, spec in FAMILY_REGISTRY.items() if spec.log_density is None
    )
    assert undeclared == sorted(UNDECLARED)


@pytest.mark.parametrize("name", DECLARED)
def test_a_broadcast_distribution_is_scored_by_its_declaration(name: str) -> None:
    generator = torch.Generator().manual_seed(SEED)
    torch.manual_seed(SEED)
    value, params = DRAWS[name](generator)
    built = _built(name, params)
    # Parameters broadcast to the points' batch, as a plate reads them.
    events = len(built.event_shape)
    expanded = built.expand(value.shape[: value.dim() - events])
    expected = expanded.log_prob(value)
    got = closed_log_prob(expanded, value)
    assert got is not None
    assert got.shape == expected.shape
    assert torch.equal(got, expected)
