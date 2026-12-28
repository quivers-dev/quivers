"""Family log densities agree with 50-digit values to Float64 rounding on both machines.

Each case scores a literal-parameter draw on the reference machine and on the
compiled runtime and compares it with the density evaluated by mpmath at 50
significant digits. The tolerance is set by Float64 rounding alone: a handful
of correctly rounded terms of the density's magnitude, ``8 * eps * max(1, |p|)``.
A float32 intermediate anywhere in a Float64 path moves a density by about
``1e-8`` relative, six orders of magnitude outside it.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Iterable, Mapping
from typing import Protocol

import mpmath as mp
import pytest
import torch

from quivers.continuous import inline
from quivers.continuous._horseshoe import Horseshoe
from quivers.continuous._von_mises import VonMises
from quivers.continuous.literal_precision import literal_precision, run_literal_dtype
from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.dsl.compiler import programs as compiler_programs
from quivers.effects import interpreter
from quivers.effects.interpreter import REFERENCE_EVALUATOR
from quivers.inference import trace
from quivers.qiec import reference_families as rf
from quivers.program import Program
from quivers.qiec.distributions import _family_log_prob
from quivers.qiec.execution import ExecutionFailure
from quivers.qiec.families import GAUSSIAN_PROCESS_JITTER
from quivers.core._util import EPS as EPS_TRANSFORM
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.effects.trace_types import SampleSite
from quivers.qiec.entries import HostValue
from quivers.special._exponential_integral import (
    log_scaled_exp1,
    log_scaled_exp1_float,
    log_scaled_exp1_half_square,
    log_scaled_exp1_half_square_float,
)

mp.mp.dps = 50


class Digits(Protocol):
    """A 50-digit mpmath number, as these tests use it."""

    def __add__(self, other: Number | float, /) -> Digits: ...
    def __radd__(self, other: int | float, /) -> Digits: ...
    def __sub__(self, other: Number | float, /) -> Digits: ...
    def __rsub__(self, other: int | float, /) -> Digits: ...
    def __mul__(self, other: Number | float, /) -> Digits: ...
    def __rmul__(self, other: int | float, /) -> Digits: ...
    def __truediv__(self, other: Number | float, /) -> Digits: ...
    def __rtruediv__(self, other: int | float, /) -> Digits: ...
    def __pow__(self, other: Number | float, /) -> Digits: ...
    def __rpow__(self, other: int | float, /) -> Digits: ...
    def __neg__(self) -> Digits: ...
    def __abs__(self) -> Digits: ...
    def __lt__(self, other: Number | float, /) -> bool: ...
    def __gt__(self, other: Number | float, /) -> bool: ...
    def __float__(self) -> float: ...


type Number = Digits | int

EPS = torch.finfo(torch.float64).eps
ULPS = 8

Exact = Callable[[Number | int | bool, dict[str, Number | int]], Number]


def _tolerance(exact: float) -> float:
    return ULPS * EPS * max(1.0, abs(exact))


def _monadic(program: Program) -> MonadicProgram:
    morphism = program.morphism
    assert isinstance(morphism, MonadicProgram)
    return morphism


type Site = float | int | bool | list[Site]


def _host(value: Site) -> HostValue:
    if isinstance(value, list):
        return tuple(_host(item) for item in value)
    return value


def _reference_joint(
    program: Program, data: Mapping[str, HostValue], sites: Mapping[str, Site]
) -> float:
    joint = program.run(
        "model", data=data, sites={name: _host(value) for name, value in sites.items()}
    ).log_joint
    assert joint is not None
    return float(joint)


def _site_dtypes(sites: Iterable[SampleSite]) -> set[torch.dtype]:
    values = [site.value for site in sites]
    assert all(isinstance(value, torch.Tensor) for value in values)
    return {value.dtype for value in values if isinstance(value, torch.Tensor)}


def _lphi(z: Number) -> Number:
    return -z * z / 2 - mp.log(2 * mp.pi) / 2


def _normal(x: Number, m: Number, s: Number) -> Number:
    return _lphi((x - m) / s) - mp.log(s)


def _lbeta(a: Number, b: Number) -> Number:
    return mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(a + b)


def _studentt(x: Number, df: Number, m: Number, s: Number) -> Number:
    z = (x - m) / s
    return (
        mp.loggamma((df + 1) / 2)
        - mp.loggamma(df / 2)
        - mp.log(df * mp.pi) / 2
        - mp.log(s)
        - (df + 1) / 2 * mp.log(1 + z * z / df)
    )


def _gamma(x: Number, a: Number, b: Number) -> Number:
    return a * mp.log(b) - mp.loggamma(a) + (a - 1) * mp.log(x) - b * x


def _lsig(y: Number) -> Number:
    return -mp.log(1 + mp.exp(-y))


def _poisson(k: Number | bool, rate: Number) -> Number:
    return k * mp.log(rate) - rate - mp.loggamma(k + 1)


def _horseshoe_by_quadrature(x: Number, tau: Number) -> Number:
    """The marginal by integrating the half-Cauchy local scale numerically."""
    return mp.log(
        mp.quad(
            lambda lam: (
                mp.exp(_normal(x, 0, lam * tau)) * 2 / (mp.pi * (1 + lam * lam))
            ),
            [0, mp.mpf("0.01"), 1, 100, mp.inf],
        )
    )


# family, literal parameters, points, 50-digit log density
CASES: list[
    tuple[str, dict[str, float | int], tuple[float | int | bool, ...], Exact]
] = [
    (
        "Normal",
        {"loc": 0.3, "scale": 1.7},
        (-1.2, 0.0, 2.5),
        lambda x, p: _normal(x, p["loc"], p["scale"]),
    ),
    (
        "LogitNormal",
        {"mu": 0.3, "sigma": 0.8},
        (0.1, 0.5, 0.93),
        lambda x, p: (
            _normal(mp.log(x / (1 - x)), p["mu"], p["sigma"])
            - mp.log(x)
            - mp.log(1 - x)
        ),
    ),
    (
        "Beta",
        {"concentration1": 2.3, "concentration0": 1.7},
        (0.1, 0.5, 0.93),
        lambda x, p: (
            (p["concentration1"] - 1) * mp.log(x)
            + (p["concentration0"] - 1) * mp.log(1 - x)
            - _lbeta(p["concentration1"], p["concentration0"])
        ),
    ),
    (
        "TruncatedNormal",
        {"mu": 0.3, "sigma": 1.3, "low": -0.5, "high": 2.0},
        (-0.4, 0.3, 1.9),
        lambda x, p: (
            _normal(x, p["mu"], p["sigma"])
            - mp.log(
                mp.ncdf((p["high"] - p["mu"]) / p["sigma"])
                - mp.ncdf((p["low"] - p["mu"]) / p["sigma"])
            )
        ),
    ),
    (
        "Cauchy",
        {"loc": 0.3, "scale": 1.7},
        (-1.2, 0.0, 2.5),
        lambda x, p: (
            -mp.log(mp.pi * p["scale"] * (1 + ((x - p["loc"]) / p["scale"]) ** 2))
        ),
    ),
    (
        "ExGaussian",
        {"loc": 0.3, "scale": 0.7, "rate": 1.4},
        (-0.5, 0.6, 2.5),
        lambda x, p: (
            mp.log(p["rate"])
            + p["rate"] * (p["loc"] + p["rate"] * p["scale"] ** 2 / 2 - x)
            + mp.log(mp.ncdf((x - p["loc"]) / p["scale"] - p["rate"] * p["scale"]))
        ),
    ),
    (
        "InverseGaussian",
        {"mu": 1.3, "shape": 2.1},
        (0.2, 1.0, 3.5),
        lambda x, p: (
            mp.log(p["shape"] / (2 * mp.pi * x**3)) / 2
            - p["shape"] * (x - p["mu"]) ** 2 / (2 * p["mu"] ** 2 * x)
        ),
    ),
    (
        "Laplace",
        {"loc": 0.3, "scale": 1.7},
        (-1.2, 0.0, 2.5),
        lambda x, p: -mp.log(2 * p["scale"]) - abs(x - p["loc"]) / p["scale"],
    ),
    (
        "Gumbel",
        {"loc": 0.3, "scale": 1.7},
        (-1.2, 0.0, 2.5),
        lambda x, p: (
            -mp.log(p["scale"])
            - (x - p["loc"]) / p["scale"]
            - mp.exp(-(x - p["loc"]) / p["scale"])
        ),
    ),
    (
        "LogNormal",
        {"loc": 0.3, "scale": 0.8},
        (0.2, 1.0, 3.5),
        lambda x, p: _normal(mp.log(x), p["loc"], p["scale"]) - mp.log(x),
    ),
    (
        "StudentT",
        {"df": 3.3, "loc": 0.3, "scale": 1.7},
        (-1.2, 0.0, 2.5),
        lambda x, p: _studentt(x, p["df"], p["loc"], p["scale"]),
    ),
    (
        "Exponential",
        {"rate": 1.4},
        (0.2, 1.0, 3.5),
        lambda x, p: mp.log(p["rate"]) - p["rate"] * x,
    ),
    (
        "Gamma",
        {"concentration": 2.3, "rate": 1.7},
        (0.2, 1.0, 3.5),
        lambda x, p: _gamma(x, p["concentration"], p["rate"]),
    ),
    (
        "LogGamma",
        {"concentration": 2.3, "rate": 1.7},
        (-1.2, 0.0, 1.5),
        lambda y, p: (
            p["concentration"] * mp.log(p["rate"])
            - mp.loggamma(p["concentration"])
            + p["concentration"] * y
            - p["rate"] * mp.exp(y)
        ),
    ),
    (
        "LogitBeta",
        {"concentration1": 2.3, "concentration0": 1.7},
        (-1.2, 0.0, 2.5),
        lambda y, p: (
            p["concentration1"] * _lsig(y)
            + p["concentration0"] * _lsig(-y)
            - _lbeta(p["concentration1"], p["concentration0"])
        ),
    ),
    (
        "Chi2",
        {"df": 3.3},
        (0.2, 1.0, 3.5),
        lambda x, p: _gamma(x, p["df"] / 2, mp.mpf(1) / 2),
    ),
    (
        "HalfCauchy",
        {"scale": 1.7},
        (0.2, 1.0, 3.5),
        lambda x, p: (
            mp.log(2) - mp.log(mp.pi * p["scale"] * (1 + (x / p["scale"]) ** 2))
        ),
    ),
    (
        "HalfNormal",
        {"scale": 1.0},
        (0.2, 0.7, 3.5),
        lambda x, p: mp.log(2) + _normal(x, 0, p["scale"]),
    ),
    (
        "InverseGamma",
        {"concentration": 2.3, "rate": 1.7},
        (0.2, 1.0, 3.5),
        lambda x, p: (
            p["concentration"] * mp.log(p["rate"])
            - mp.loggamma(p["concentration"])
            - (p["concentration"] + 1) * mp.log(x)
            - p["rate"] / x
        ),
    ),
    (
        "Weibull",
        {"scale": 1.3, "concentration": 1.7},
        (0.2, 1.0, 3.5),
        lambda x, p: (
            mp.log(p["concentration"] / p["scale"])
            + (p["concentration"] - 1) * mp.log(x / p["scale"])
            - (x / p["scale"]) ** p["concentration"]
        ),
    ),
    (
        "SkewNormal",
        {"loc": 0.3, "scale": 1.7, "skewness": 1.3},
        (-1.2, 0.0, 2.5),
        lambda x, p: (
            mp.log(2)
            + _normal(x, p["loc"], p["scale"])
            + mp.log(mp.ncdf(p["skewness"] * (x - p["loc"]) / p["scale"]))
        ),
    ),
    (
        "ShiftedLogNormal",
        {"loc": 0.3, "scale": 0.8, "shift": 0.15},
        (0.2, 1.0, 3.5),
        lambda x, p: (
            _normal(mp.log(x - p["shift"]), p["loc"], p["scale"])
            - mp.log(x - p["shift"])
        ),
    ),
    (
        "Frechet",
        {"scale": 1.3, "concentration": 1.7},
        (0.2, 1.0, 3.5),
        lambda x, p: (
            mp.log(p["concentration"] / p["scale"])
            - (1 + p["concentration"]) * mp.log(x / p["scale"])
            - (x / p["scale"]) ** (-p["concentration"])
        ),
    ),
    (
        "GeneralizedExtremeValue",
        {"loc": 0.3, "scale": 1.7, "concentration": 0.2},
        (-1.2, 0.0, 2.5),
        lambda x, p: (
            -mp.log(p["scale"])
            - (1 + 1 / p["concentration"])
            * mp.log(1 + p["concentration"] * (x - p["loc"]) / p["scale"])
            - (1 + p["concentration"] * (x - p["loc"]) / p["scale"])
            ** (-1 / p["concentration"])
        ),
    ),
    (
        "GeneralizedPareto",
        {"loc": 0.3, "scale": 1.7, "concentration": 0.2},
        (0.4, 1.0, 3.5),
        lambda x, p: (
            -mp.log(p["scale"])
            - (1 + 1 / p["concentration"])
            * mp.log(1 + p["concentration"] * (x - p["loc"]) / p["scale"])
        ),
    ),
    (
        "Pareto",
        {"scale": 0.15, "alpha": 1.7},
        (0.2, 1.0, 3.5),
        lambda x, p: (
            mp.log(p["alpha"])
            + p["alpha"] * mp.log(p["scale"])
            - (p["alpha"] + 1) * mp.log(x)
        ),
    ),
    (
        "Kumaraswamy",
        {"concentration1": 2.3, "concentration0": 1.7},
        (1e-9, 0.1, 0.5, 0.93),
        lambda x, p: (
            mp.log(p["concentration1"] * p["concentration0"])
            + (p["concentration1"] - 1) * mp.log(x)
            + (p["concentration0"] - 1) * mp.log(1 - x ** p["concentration1"])
        ),
    ),
    (
        "ContinuousBernoulli",
        {"probs": 0.3},
        (0.1, 0.5, 0.93),
        lambda x, p: (
            x * mp.log(p["probs"])
            + (1 - x) * mp.log(1 - p["probs"])
            + mp.log(2 * mp.atanh(1 - 2 * p["probs"]) / (1 - 2 * p["probs"]))
        ),
    ),
    (
        "FisherSnedecor",
        {"df1": 3.3, "df2": 4.7},
        (0.2, 1.0, 3.5),
        lambda x, p: (
            (p["df1"] / 2) * mp.log(p["df1"] / p["df2"])
            + (p["df1"] / 2 - 1) * mp.log(x)
            - (p["df1"] + p["df2"]) / 2 * mp.log(1 + p["df1"] * x / p["df2"])
            - _lbeta(p["df1"] / 2, p["df2"] / 2)
        ),
    ),
    (
        "Uniform",
        {"low": -0.5, "high": 2.0},
        (-0.4, 0.3, 1.9),
        lambda x, p: -mp.log(p["high"] - p["low"]),
    ),
    (
        "VonMises",
        {"loc": 0.3, "concentration": 1.7},
        (-1.2, 0.0, 2.5),
        lambda x, p: (
            p["concentration"] * mp.cos(x - p["loc"])
            - mp.log(2 * mp.pi * mp.besseli(0, p["concentration"]))
        ),
    ),
    (
        "Logistic",
        {"loc": 0.3, "scale": 1.7},
        (-1.2, 0.0, 2.5),
        lambda x, p: (
            -(x - p["loc"]) / p["scale"]
            - mp.log(p["scale"])
            - 2 * mp.log(1 + mp.exp(-(x - p["loc"]) / p["scale"]))
        ),
    ),
    (
        "HalfStudentT",
        {"df": 3.3, "scale": 1.7},
        (0.2, 1.0, 3.5),
        lambda x, p: mp.log(2) + _studentt(x, p["df"], 0, p["scale"]),
    ),
    (
        "Horseshoe",
        {"scale": 1.3},
        (-1.2, 0.001, 0.3, 2.5, 40.0),
        lambda x, p: _horseshoe_by_quadrature(x, p["scale"]),
    ),
    (
        "AsymmetricLaplace",
        {"loc": 0.3, "scale": 1.7, "quantile": 0.3},
        (-1.2, 0.0, 2.5),
        lambda x, p: (
            mp.log(p["quantile"] * (1 - p["quantile"]) / p["scale"])
            - (x - p["loc"]) / p["scale"] * (p["quantile"] - (1 if x < p["loc"] else 0))
        ),
    ),
    (
        "Bernoulli",
        {"probs": 0.3},
        (False, True),
        lambda k, p: mp.log(p["probs"] if k else 1 - p["probs"]),
    ),
    ("Poisson", {"rate": 2.3}, (0, 1, 5), lambda k, p: _poisson(k, p["rate"])),
    (
        "Geometric",
        {"probs": 0.3},
        (0, 1, 5),
        lambda k, p: k * mp.log(1 - p["probs"]) + mp.log(p["probs"]),
    ),
    (
        "Binomial",
        {"total_count": 7, "probs": 0.3},
        (0, 2, 7),
        lambda k, p: (
            mp.log(mp.binomial(p["total_count"], k))
            + k * mp.log(p["probs"])
            + (p["total_count"] - k) * mp.log(1 - p["probs"])
        ),
    ),
    (
        "NegativeBinomial",
        {"total_count": 2.5, "probs": 0.3},
        (0, 2, 7),
        lambda k, p: (
            mp.loggamma(k + p["total_count"])
            - mp.loggamma(k + 1)
            - mp.loggamma(p["total_count"])
            + k * mp.log(p["probs"])
            + p["total_count"] * mp.log(1 - p["probs"])
        ),
    ),
    (
        "BetaBinomial",
        {"total_count": 7, "concentration1": 2.3, "concentration0": 1.7},
        (0, 2, 7),
        lambda k, p: (
            mp.log(mp.binomial(p["total_count"], k))
            + _lbeta(
                k + p["concentration1"], p["total_count"] - k + p["concentration0"]
            )
            - _lbeta(p["concentration1"], p["concentration0"])
        ),
    ),
    (
        "DiscreteWeibull",
        {"probs": 0.6, "concentration": 1.3},
        (0, 2, 7),
        lambda k, p: mp.log(
            p["probs"] ** (k ** p["concentration"])
            - p["probs"] ** ((k + 1) ** p["concentration"])
        ),
    ),
    (
        "COMPoisson",
        {"rate": 2.3, "dispersion": 1.4},
        (0, 2, 7),
        lambda k, p: (
            k * mp.log(p["rate"])
            - p["dispersion"] * mp.loggamma(k + 1)
            - mp.log(
                mp.nsum(
                    lambda j: mp.exp(
                        j * mp.log(p["rate"]) - p["dispersion"] * mp.loggamma(j + 1)
                    ),
                    [0, mp.inf],
                )
            )
        ),
    ),
    (
        "ZeroInflatedPoisson",
        {"zero_prob": 0.2, "rate": 2.3},
        (0, 2, 7),
        lambda k, p: mp.log(
            p["zero_prob"] * (k == 0)
            + (1 - p["zero_prob"]) * mp.exp(_poisson(k, p["rate"]))
        ),
    ),
    (
        "HurdlePoisson",
        {"zero_prob": 0.2, "rate": 2.3},
        (0, 2, 7),
        lambda k, p: (
            mp.log(p["zero_prob"])
            if k == 0
            else mp.log(1 - p["zero_prob"])
            + _poisson(k, p["rate"])
            - mp.log(1 - mp.exp(-p["rate"]))
        ),
    ),
]

POINTS = [
    pytest.param(family, parameters, point, exact, id=f"{family}-{point}")
    for family, parameters, points, exact in CASES
    for point in points
]

#: The observation every program carries, Normal(0 | 0, 1), scored exactly.
_ANCHOR = -mp.log(2 * mp.pi) / 2


def _source(family: str, parameters: dict[str, float | int]) -> str:
    arguments = ", ".join(f"{name}={value!r}" for name, value in parameters.items())
    return f"""
object Resp : FinSet 1

program model() : Resp -> Real 1
    let s <- sample {family}({arguments})
    observe y : Resp <- Normal(loc=0.0, scale=1.0)
    return y

export model
"""


@functools.cache
def _program(family: str, parameters: tuple[tuple[str, float | int], ...]):
    return loads(_source(family, dict(parameters)))


def _exact(
    exact: Exact, point: float | int | bool, parameters: dict[str, float | int]
) -> float:
    high = {
        name: mp.mpf(repr(value)) if isinstance(value, float) else value
        for name, value in parameters.items()
    }
    argument = mp.mpf(repr(point)) if isinstance(point, float) else point
    return float(exact(argument, high) + _ANCHOR)


def _site(point: float | int | bool) -> torch.Tensor:
    if isinstance(point, float):
        return torch.tensor(point, dtype=torch.float64)
    return torch.tensor(point)


def _compiled(
    family: str, parameters: dict[str, float | int], point: float | int | bool
) -> torch.Tensor:
    program = _program(family, tuple(parameters.items()))
    return (
        _monadic(program)
        .log_joint(
            torch.zeros(1, dtype=torch.long),
            {"y": torch.tensor([0.0], dtype=torch.float64), "s": _site(point)},
        )
        .squeeze()
    )


@pytest.mark.parametrize("family,parameters,point,exact", POINTS)
def test_reference_machine_matches_fifty_digits(family, parameters, point, exact):
    program = _program(family, tuple(parameters.items()))
    actual = float(_reference_joint(program, {"y": (0.0,)}, {"s": point}))
    expected = _exact(exact, point, parameters)
    assert abs(actual - expected) <= _tolerance(expected), (actual, expected)


@pytest.mark.parametrize("family,parameters,point,exact", POINTS)
def test_compiled_runtime_matches_fifty_digits(family, parameters, point, exact):
    actual = _compiled(family, parameters, point)
    expected = _exact(exact, point, parameters)
    assert actual.dtype == torch.float64
    assert abs(float(actual) - expected) <= _tolerance(expected), (
        float(actual),
        expected,
    )


def test_kumaraswamy_near_the_upper_endpoint():
    """The quarter power rounds to one at the largest float below one."""
    x = 1.0 - 2.0**-53
    parameters = {"concentration1": 0.25, "concentration0": 2.0}
    point = mp.mpf(1) - mp.mpf(2) ** -53
    expected = float(
        mp.log(0.5) - 0.75 * mp.log(point) + mp.log(1 - point**0.25) + _ANCHOR
    )
    program = _program("Kumaraswamy", tuple(parameters.items()))
    machine = float(_reference_joint(program, {"y": (0.0,)}, {"s": x}))
    compiled = float(_compiled("Kumaraswamy", parameters, x))
    for actual in (machine, compiled):
        assert abs(actual - expected) <= _tolerance(expected)


def test_a_float32_literal_is_outside_the_tolerance(monkeypatch):
    # HalfNormal(scale=1.0) lowers to a Normal restricted to [0, inf) whose
    # normalizer is -log 2. Built at float32, that constant moves the joint by
    # float32(log 2) - log 2, far outside the Float64 tolerance.
    parameters = {"scale": 1.0}
    expected = _exact(CASES[17][3], 0.7, parameters)
    assert CASES[17][0] == "HalfNormal"
    exact_offset = float(
        mp.mpf(float(torch.tensor(math.log(2.0), dtype=torch.float32))) - mp.log(2)
    )
    monkeypatch.setattr(
        inline, "literal_dtype_for", lambda *dtypes, absent=None: torch.float32
    )
    _program.cache_clear()
    try:
        rounded = float(_compiled("HalfNormal", parameters, 0.7))
    finally:
        _program.cache_clear()
    assert abs(rounded - expected) > 1000 * _tolerance(expected)
    assert rounded - expected == pytest.approx(exact_offset, abs=1e-14)


def test_torch_von_mises_normalizer_is_outside_the_tolerance():
    # torch.distributions.VonMises approximates log I0 by a polynomial; the
    # family is scored with the exponentially scaled Bessel function instead.
    location = torch.tensor(0.3, dtype=torch.float64)
    concentration = torch.tensor(1.7, dtype=torch.float64)
    point = torch.tensor(0.0, dtype=torch.float64)
    exact = float(
        mp.mpf("1.7") * mp.cos(mp.mpf("0.3"))
        - mp.log(2 * mp.pi * mp.besseli(0, mp.mpf("1.7")))
    )
    approximate = float(
        torch.distributions.VonMises(location, concentration).log_prob(point)
    )
    assert abs(approximate - exact) > 1000 * _tolerance(exact)
    scored = float(VonMises(location, concentration).log_prob(point))
    assert abs(scored - exact) <= _tolerance(exact)


def test_integer_inputs_score_literal_families_in_float64():
    # Nothing floating fixes a precision: the counts are integers and the
    # input is an object index. The densities are scored at Float64.
    program = loads(
        """
object Resp : FinSet 1

program model() : Resp -> Int
    let s <- sample Poisson(rate=2.3)
    observe y : Resp <- Poisson(rate=1.5)
    return y

export model
"""
    )
    actual = (
        _monadic(program)
        .log_joint(
            torch.zeros(1, dtype=torch.long),
            {"y": torch.tensor([2]), "s": torch.tensor(3)},
        )
        .squeeze()
    )
    expected = float(_poisson(3, mp.mpf("2.3")) + _poisson(2, mp.mpf("1.5")))
    assert actual.dtype == torch.float64
    assert abs(float(actual) - expected) <= _tolerance(expected)


_FLOAT64_PROGRAM = """
object Resp : FinSet 3

object Values : Real 1

program model(mu : Real[Fin 3]) : Resp -> Values
    let s <- sample HalfNormal(scale=1.0)
    let t <- sample Gamma(concentration=2.3, rate=1.7)
    let sd = s * t + 0.05
    observe y : Resp <- Normal(loc=mu, scale=sd)
    return y

export model
"""


@pytest.mark.parametrize("x_dtype", [torch.long, torch.float32, torch.float64])
def test_float64_inputs_give_a_float64_joint_on_both_machines(x_dtype):
    program = loads(_FLOAT64_PROGRAM)
    values = {
        "mu": torch.tensor([0.1, -0.4, 0.9], dtype=torch.float64),
        "y": torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64),
        "s": torch.tensor(0.7, dtype=torch.float64),
        "t": torch.tensor(1.2, dtype=torch.float64),
    }
    x = (
        torch.zeros(1, dtype=x_dtype)
        if x_dtype == torch.long
        else torch.zeros(1, 1, dtype=x_dtype)
    )
    compiled = _monadic(program).log_joint(x, values)
    reference = REFERENCE_EVALUATOR.log_joint(_monadic(program), x, values)
    s, t = mp.mpf("0.7"), mp.mpf("1.2")
    scale = s * t + mp.mpf("0.05")
    expected = float(
        mp.log(2)
        + _normal(s, 0, mp.mpf(1))
        + _gamma(t, mp.mpf("2.3"), mp.mpf("1.7"))
        + sum(
            _normal(mp.mpf(y), mp.mpf(m), scale)
            for y, m in (("0.5", "0.1"), ("1.0", "-0.4"), ("2.0", "0.9"))
        )
    )
    for value in (compiled, reference):
        assert value.dtype == torch.float64
        assert abs(float(value.squeeze()) - expected) <= _tolerance(expected)


@pytest.mark.parametrize(
    "u",
    [1e-12, 1e-6, 0.01, 0.3, 0.7, 0.999999, 1.0, 1.000001, 1.5, 3.0, 20.0, 700.0, 1e6],
)
def test_log_scaled_exp1_matches_fifty_digits(u):
    exact = float(mp.log(mp.exp(mp.mpf(u)) * mp.e1(mp.mpf(u))))
    tensor = float(log_scaled_exp1(torch.tensor(u, dtype=torch.float64)))
    host = log_scaled_exp1_float(u)
    assert abs(tensor - exact) <= _tolerance(exact)
    assert abs(host - exact) <= _tolerance(exact)


def test_log_scaled_exp1_gradients_and_endpoints():
    u = torch.tensor(
        [1e-3, 0.5, 0.9, 1.1, 3.0, 50.0], dtype=torch.float64, requires_grad=True
    )
    assert torch.autograd.gradcheck(log_scaled_exp1, (u,))
    assert torch.autograd.gradgradcheck(log_scaled_exp1, (u,))
    zero = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    value = log_scaled_exp1(zero)
    value.sum().backward()
    assert math.isinf(float(value)) and float(value) > 0
    assert zero.grad is not None and float(zero.grad) == 0.0
    assert log_scaled_exp1_float(0.0) == math.inf
    with pytest.raises(ValueError, match="u >= 0"):
        log_scaled_exp1_float(-0.5)
    with pytest.raises(ValueError, match="u >= 0"):
        log_scaled_exp1_float(math.nan)


def test_horseshoe_distribution_shapes_and_draws():
    scale = torch.tensor([0.5, 1.3], dtype=torch.float64)
    law = Horseshoe(scale)
    assert law.batch_shape == (2,)
    draws = law.rsample(torch.Size((4000,)))
    assert draws.shape == (4000, 2) and draws.dtype == torch.float64
    assert torch.isfinite(draws).all()
    # The marginal is symmetric with median |x| proportional to the scale.
    ratio = draws.abs().median(0).values / scale
    assert torch.allclose(ratio[0], ratio[1], rtol=0.15)
    expanded = law.expand(torch.Size((3, 2)))
    assert expanded.batch_shape == (3, 2)
    point = torch.tensor(0.3, dtype=torch.float64)
    assert torch.equal(expanded.log_prob(point)[0], law.log_prob(point))
    with pytest.raises(ValueError):
        Horseshoe(torch.tensor(-1.0, dtype=torch.float64), validate_args=True)


# ---------------------------------------------------------------------------
# truncation of a base with no closed-form interval mass


def _cauchy(x: Number) -> Number:
    return -mp.log(
        mp.pi * mp.mpf("1.7") * (1 + ((x - mp.mpf("0.3")) / mp.mpf("1.7")) ** 2)
    )


def _laplace(x: Number) -> Number:
    return -mp.log(2 * mp.mpf("1.7")) - abs(x - mp.mpf("0.3")) / mp.mpf("1.7")


def _lognormal(x: Number) -> Number:
    return _normal(mp.log(x), mp.mpf("0.3"), mp.mpf("0.8")) - mp.log(x)


def _gumbel(x: Number) -> Number:
    z = (x - mp.mpf("0.3")) / mp.mpf("1.7")
    return -mp.log(mp.mpf("1.7")) - z - mp.exp(-z)


def _logistic(x: Number) -> Number:
    z = (x - mp.mpf("0.3")) / mp.mpf("1.7")
    return -z - mp.log(mp.mpf("1.7")) - 2 * mp.log(1 + mp.exp(-z))


def _weibull(x: Number) -> Number:
    shape, scale = mp.mpf("1.7"), mp.mpf("1.3")
    return (
        mp.log(shape / scale) + (shape - 1) * mp.log(x / scale) - (x / scale) ** shape
    )


def _student(x: Number) -> Number:
    return _studentt(x, mp.mpf("3.3"), mp.mpf("0.3"), mp.mpf("1.7"))


#: (base, low, high or None, point, exact base log density). The mass of
#: each interval is computed by the reference machine's quadrature.
TRUNCATIONS = [
    ("Cauchy(loc=0.3, scale=1.7)", 0.0, None, 0.7, _cauchy),
    ("Cauchy(loc=0.3, scale=1.7)", 0.0, 50.0, 0.7, _cauchy),
    ("Laplace(loc=0.3, scale=1.7)", -0.5, None, 0.7, _laplace),
    ("Laplace(loc=0.3, scale=1.7)", -0.5, 2.0, 0.7, _laplace),
    ("LogNormal(loc=0.3, scale=0.8)", 0.5, None, 0.7, _lognormal),
    ("LogNormal(loc=0.3, scale=0.8)", 0.5, 3.0, 0.7, _lognormal),
    ("Gumbel(loc=0.3, scale=1.7)", -0.5, None, 0.7, _gumbel),
    ("Logistic(loc=0.3, scale=1.7)", 1.0, None, 1.2, _logistic),
    ("StudentT(df=3.3, loc=0.3, scale=1.7)", -0.5, 2.0, 0.7, _student),
    ("StudentT(df=3.3, loc=0.3, scale=1.7)", -0.5, None, 0.7, _student),
    ("Weibull(scale=1.3, concentration=1.7)", 0.2, 2.5, 0.7, _weibull),
]


@functools.cache
def _truncated_program(base: str, low: float, high: float | None):
    bound = "" if high is None else f", high={high!r}"
    return loads(
        f"""
object Resp : FinSet 1

program model() : Resp -> Real 1
    let s <- sample Restrict(base={base}, low={low!r}{bound})
    observe y : Resp <- Normal(loc=0.0, scale=1.0)
    return y

export model
"""
    )


def _truncated_exact(
    low: float, high: float | None, point: float, density: Callable[[Number], Number]
) -> float:
    upper = mp.inf if high is None else mp.mpf(repr(high))
    lower = mp.mpf(repr(low))
    # The kink of a Laplace density at its location is a breakpoint.
    location = mp.mpf("0.3")
    nodes = [lower, location, upper] if lower < location < upper else [lower, upper]
    mass = mp.quad(lambda t: mp.exp(density(t)), nodes)
    return float(density(mp.mpf(repr(point))) - mp.log(mass) + _ANCHOR)


def _truncated_reference(
    base: str, low: float, high: float | None, point: float
) -> float:
    program = _truncated_program(base, low, high)
    return float(_reference_joint(program, {"y": (0.0,)}, {"s": point}))


@pytest.mark.parametrize(
    "base,low,high,point,density",
    [pytest.param(*case, id=f"{case[0]}-{case[1]}-{case[2]}") for case in TRUNCATIONS],
)
def test_truncated_densities_match_fifty_digits_on_both_machines(
    base, low, high, point, density
):
    expected = _truncated_exact(low, high, point, density)
    reference = _truncated_reference(base, low, high, point)
    assert abs(reference - expected) <= _tolerance(expected), (reference, expected)
    compiled = _monadic(_truncated_program(base, low, high)).log_joint(
        torch.zeros(1, dtype=torch.long),
        {
            "y": torch.tensor([0.0], dtype=torch.float64),
            "s": torch.tensor(point, dtype=torch.float64),
        },
    )
    assert compiled.dtype == torch.float64
    assert abs(float(compiled.squeeze()) - expected) <= _tolerance(expected)


def test_a_quadrature_resolved_to_1e_12_is_outside_the_tolerance(monkeypatch):
    # An interval mass off by one part in 10^12, the resolution of a
    # quadrature that stops at an absolute tolerance of 1e-12, moves the
    # log density by 1e-12, hundreds of ulps outside the tolerance.
    base, low, high, point, density = TRUNCATIONS[9]
    expected = _truncated_exact(low, high, point, density)
    exact_integrate = rf._integrate
    monkeypatch.setattr(
        rf,
        "_integrate",
        lambda function, lower, upper: (
            exact_integrate(function, lower, upper) * (1.0 + 1e-12)
        ),
    )
    rounded = _truncated_reference(base, low, high, point)
    assert abs(rounded - expected) > 100 * _tolerance(expected)


def test_kronrod_rules_integrate_their_degrees_exactly():
    # The 15-point Kronrod rule is exact through degree 22 and its 7-point
    # Gauss rule through degree 13: both see x^13 + x^12 exactly, and only
    # the Kronrod rule sees x^22 + x^21 exactly.
    value, error, _ = rf._kronrod_panel(lambda x: x**13 + x**12, -1.0, 1.0)
    assert abs(value - 2.0 / 13.0) <= 4 * EPS and error <= 4 * EPS
    value, error, _ = rf._kronrod_panel(lambda x: x**22 + x**21, -1.0, 1.0)
    assert abs(value - 2.0 / 23.0) <= 4 * EPS and error > 1e-3


def test_the_quadrature_refuses_what_it_cannot_certify(monkeypatch):
    # A Gaussian over [-5, 5] needs more than three panels to reach Float64
    # rounding; with a budget of two bisections, the quadrature refuses
    # instead of returning an uncertified value.
    monkeypatch.setattr(rf, "_QUADRATURE_PANELS", 2)
    with pytest.raises(rf.DistributionError, match="could not certify"):
        rf._integrate(lambda x: math.exp(-x * x), -5.0, 5.0)
    monkeypatch.setattr(rf, "_QUADRATURE_PANELS", 20000)
    integral = rf._integrate(lambda x: math.exp(-x * x), -5.0, 5.0)
    assert abs(integral - float(mp.sqrt(mp.pi) * mp.erf(5))) <= 4 * EPS


# ---------------------------------------------------------------------------
# far tails


def _half(density: Callable[[Number], Number]) -> Callable[[Number], Number]:
    return lambda x: mp.log(2) + density(x)


#: (family, parameters, exact log density). Each is scored at +-1e300.
TAILS = [
    (
        "Normal",
        {"loc": 0.3, "scale": 1.7},
        lambda x: _normal(x, mp.mpf("0.3"), mp.mpf("1.7")),
    ),
    ("Cauchy", {"loc": 0.3, "scale": 1.7}, _cauchy),
    ("StudentT", {"df": 3.3, "loc": 0.3, "scale": 1.7}, _student),
    ("Gumbel", {"loc": 0.3, "scale": 1.7}, _gumbel),
    ("HalfNormal", {"scale": 1.7}, _half(lambda x: _normal(x, 0, mp.mpf("1.7")))),
    (
        "HalfCauchy",
        {"scale": 1.7},
        _half(
            lambda x: -mp.log(mp.pi * mp.mpf("1.7") * (1 + (x / mp.mpf("1.7")) ** 2))
        ),
    ),
    (
        "HalfStudentT",
        {"df": 3.3, "scale": 1.7},
        _half(lambda x: _studentt(x, mp.mpf("3.3"), 0, mp.mpf("1.7"))),
    ),
    (
        "InverseGaussian",
        {"mu": 1.3, "shape": 2.1},
        lambda x: (
            (mp.log(mp.mpf("2.1") / (2 * mp.pi * x**3)) / 2)
            - mp.mpf("2.1") * (x - mp.mpf("1.3")) ** 2 / (2 * mp.mpf("1.3") ** 2 * x)
        ),
    ),
    ("Weibull", {"scale": 1.3, "concentration": 1.7}, _weibull),
]

_LARGEST = mp.mpf(torch.finfo(torch.float64).max)


@pytest.mark.parametrize("point", [1e300, -1e300])
@pytest.mark.parametrize(
    "family,parameters,density", [pytest.param(*case, id=case[0]) for case in TAILS]
)
def test_far_tails_are_scored_without_overflow(family, parameters, density, point):
    positive = family.startswith("Half") or family in ("InverseGaussian", "Weibull")
    actual = _family_log_prob(family, parameters, point)
    if positive and point < 0:
        assert actual == -math.inf
        return
    exact = density(mp.mpf(repr(point)))
    if exact < -_LARGEST:
        assert actual == -math.inf
        return
    expected = float(exact)
    assert abs(actual - expected) <= _tolerance(expected), (actual, expected)


@pytest.mark.parametrize(
    "z", [5e-324, 1e-300, 1e-160, 1.4e-150, 1e-150, 1e-20, 0.3, 40.0]
)
def test_log_scaled_exp1_of_a_half_square_matches_fifty_digits(z):
    for signed in (z, -z):
        # The float itself, not its shortest decimal: 5e-324 is subnormal.
        u = mp.mpf(signed) ** 2 / 2
        expected = float(mp.log(mp.exp(u) * mp.e1(u)))
        tensor = float(
            log_scaled_exp1_half_square(torch.tensor(signed, dtype=torch.float64))
        )
        assert abs(tensor - expected) <= _tolerance(expected)
        assert abs(log_scaled_exp1_half_square_float(signed) - expected) <= _tolerance(
            expected
        )


def test_log_scaled_exp1_of_a_half_square_gradients():
    z = torch.tensor(
        [1e-200, -1e-200, 0.5, -3.0], dtype=torch.float64, requires_grad=True
    )
    log_scaled_exp1_half_square(z).sum().backward()
    assert z.grad is not None
    # d/dz log(-gamma - log(z^2 / 2)) = -2 / (z (-gamma - log(z^2 / 2))).
    tiny = mp.mpf("1e-200")
    slope = float(-2 / (tiny * (-mp.euler - mp.log(tiny**2 / 2))))
    assert abs(float(z.grad[0]) - slope) <= 8 * EPS * abs(slope)
    assert abs(float(z.grad[1]) + slope) <= 8 * EPS * abs(slope)
    smooth = torch.tensor([0.5, -3.0, 1e-3], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(log_scaled_exp1_half_square, (smooth,))
    zero = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    log_scaled_exp1_half_square(zero).sum().backward()
    assert zero.grad is not None and float(zero.grad) == 0.0
    with pytest.raises(ValueError, match="finite z"):
        log_scaled_exp1_half_square_float(math.inf)


@pytest.mark.parametrize("point", [1e-300, -5e-324])
def test_the_horseshoe_density_is_finite_next_to_zero_on_both_machines(point):
    # The float itself, not its shortest decimal: 5e-324 is subnormal.
    expected = float(_horseshoe_exact(mp.mpf(point), {"scale": 1}) + _ANCHOR)
    program = _program("Horseshoe", (("scale", 1.0),))
    reference = float(_reference_joint(program, {"y": (0.0,)}, {"s": point}))
    compiled = float(_compiled("Horseshoe", {"scale": 1.0}, point))
    for actual in (reference, compiled):
        assert math.isfinite(actual)
        assert abs(actual - expected) <= _tolerance(expected), (actual, expected)


def _horseshoe_exact(x: Number, a: dict[str, Number | int]) -> Number:
    tau = mp.mpf(a["scale"])
    u = x**2 / (2 * tau**2)
    return mp.log(mp.exp(u) * mp.e1(u)) - mp.log(tau) - mp.log(2 * mp.pi**3) / 2


# ---------------------------------------------------------------------------
# let-bound literals


_LET_PROGRAM = """
object Resp : FinSet 3

program model() : Resp -> Real 1
    let c = {expression}
    let s <- sample HalfNormal(scale=1.0)
    let sd = s + c
    observe y : Resp <- Normal(loc=0.0, scale=sd)
    return y

export model
"""

#: (expression, its exact value): a constant, and computed expressions that
#: read no floating binding, whose literals meet no floating value.
LET_LITERALS = [
    ("0.05", mp.mpf("0.05")),
    ("0.025 * 2.0", mp.mpf("0.025") * 2),
    ("0.1 - 0.05", mp.mpf("0.1") - mp.mpf("0.05")),
    ("-(-0.05)", mp.mpf("0.05")),
    ("1.0 / 20.0", mp.mpf(1) / 20),
    ("exp(-3.0)", mp.exp(-3)),
    ("sum([0.02, 0.03])", mp.mpf("0.02") + mp.mpf("0.03")),
]

_LET_VALUES = {
    "y": torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64),
    "s": torch.tensor(0.7, dtype=torch.float64),
}


def _let_exact(constant: Number) -> float:
    s = mp.mpf("0.7")
    scale = s + constant
    return float(
        mp.log(2)
        + _normal(s, 0, mp.mpf(1))
        + sum(_normal(mp.mpf(y), 0, scale) for y in ("0.5", "1.0", "2.0"))
    )


@functools.cache
def _let_program(expression: str):
    return loads(_LET_PROGRAM.format(expression=expression))


@pytest.mark.parametrize("x_dtype", [torch.long, torch.float64])
@pytest.mark.parametrize(
    "expression,constant", [pytest.param(*case, id=case[0]) for case in LET_LITERALS]
)
def test_let_bound_literals_take_the_working_precision_on_both_machines(
    expression, constant, x_dtype
):
    program = _let_program(expression)
    expected = _let_exact(constant)
    x = (
        torch.zeros(1, dtype=x_dtype)
        if x_dtype == torch.long
        else torch.zeros(1, 1, dtype=x_dtype)
    )
    compiled = _monadic(program).log_joint(x, _LET_VALUES)
    reference = REFERENCE_EVALUATOR.log_joint(_monadic(program), x, _LET_VALUES)
    run = _reference_joint(program, {"y": (0.5, 1.0, 2.0)}, {"s": 0.7})
    for value in (compiled, reference):
        assert value.dtype == torch.float64
        assert abs(float(value.squeeze()) - expected) <= _tolerance(expected)
    assert abs(float(run) - expected) <= _tolerance(expected)


def test_a_float32_computed_let_literal_is_outside_the_tolerance(monkeypatch):
    program = loads(_LET_PROGRAM.format(expression="0.025 * 2.0"))
    expected = _let_exact(mp.mpf("0.05"))
    monkeypatch.setattr(compiler_programs, "run_literal_dtype", lambda: torch.float32)
    rounded = float(
        _monadic(program)
        .log_joint(torch.zeros(1, dtype=torch.long), _LET_VALUES)
        .squeeze()
    )
    assert abs(rounded - expected) > 1000 * _tolerance(expected)


def test_a_float32_constant_let_is_outside_the_tolerance(monkeypatch):
    program = loads(_LET_PROGRAM.format(expression="0.05"))
    expected = _let_exact(mp.mpf("0.05"))
    monkeypatch.setattr(
        interpreter, "literal_dtype_for", lambda *dtypes, absent=None: torch.float32
    )
    rounded = float(
        _monadic(program)
        .log_joint(torch.zeros(1, dtype=torch.long), _LET_VALUES)
        .squeeze()
    )
    assert abs(rounded - expected) > 1000 * _tolerance(expected)


def test_drawing_with_nothing_given_keeps_the_input_precision():
    from_float32 = trace(_monadic(_let_program("0.025 * 2.0")), torch.zeros(1, 1))
    assert _site_dtypes(from_float32.sites.values()) == {torch.float32}
    from_float64 = trace(
        _monadic(_let_program("0.025 * 2.0")), torch.zeros(1, 1, dtype=torch.float64)
    )
    assert _site_dtypes(from_float64.sites.values()) == {torch.float64}


def test_a_working_precision_is_a_floating_dtype():
    with pytest.raises(ValueError, match="floating dtype"):
        with literal_precision(torch.int64):
            pass
    assert run_literal_dtype() is None
    with literal_precision(torch.float64):
        assert run_literal_dtype() == torch.float64
    assert run_literal_dtype() is None


# ---------------------------------------------------------------------------
# vector and matrix families


_VECTOR_PROGRAM = """
object Resp : FinSet 1
object K : FinSet {size}

program model() : Resp -> Real 1
    let s{annotation} <- sample {family}({arguments}){over}
    observe y : Resp <- Normal(loc=0.0, scale=1.0)
    return y

export model
"""


def _lkj3_log_mass(eta: Number) -> Number:
    # The unnormalized density of a 3 x 3 factor separates over its free
    # entries: (1 - a^2)^(eta - 1/2) over the second row's off-diagonal a,
    # and (1 - b^2 - c^2)^(eta - 1) over the disk of the third row's (b, c).
    return mp.log(
        mp.sqrt(mp.pi) * mp.gamma(eta + mp.mpf(1) / 2) / mp.gamma(eta + 1) * mp.pi / eta
    )


def _lkj_unnormalized(factor: list[list[str]], eta: Number) -> Number:
    size = len(factor)
    return sum(
        (2 * (eta - 1) + size - 1 - i) * mp.log(mp.mpf(factor[i][i]))
        for i in range(1, size)
    )


_L3 = [["1.0", "0.0", "0.0"], ["0.6", "0.8", "0.0"], ["-0.3", "0.4", None]]
_L3[2][2] = mp.nstr(mp.sqrt(1 - mp.mpf("0.09") - mp.mpf("0.16")), 30)


def _stick_breaking(point: list[str], loc: list[str], scale: list[str]) -> Number:
    remaining = mp.mpf(1)
    total = mp.mpf(0)
    size = len(point)
    for i in range(size - 1):
        x = mp.mpf(point[i])
        z = x / remaining
        real = mp.log(z / (1 - z)) + mp.log(size - 1 - i)
        total += _normal(real, mp.mpf(loc[i]), mp.mpf(scale[i]))
        total -= mp.log(z * (1 - z) * remaining)
        remaining -= x
    return total


#: (family, size, arguments, annotate, point, exact, machines).
VECTOR_CASES = [
    (
        "OrderedProbit",
        3,
        "eta=0.3, cutpoints=[-1.0, 0.5, 1.5]",
        "",
        2,
        mp.log(
            mp.ncdf(mp.mpf("1.5") - mp.mpf("0.3"))
            - mp.ncdf(mp.mpf("0.5") - mp.mpf("0.3"))
        ),
        ("reference", "compiled"),
    ),
    (
        "OneHotCategorical",
        3,
        "probs=[0.2, 0.5, 0.3]",
        "over",
        [0, 1, 0],
        mp.log(mp.mpf("0.5")),
        ("reference", "compiled"),
    ),
    (
        "LKJCholesky",
        2,
        "concentration=2.0",
        "annotation",
        [[1.0, 0.0], [0.6, 0.8]],
        2 * (mp.mpf(2) - 1) * mp.log(mp.mpf("0.8"))
        - mp.log(mp.quad(lambda r: 1 - r * r, [-1, 1])),
        ("reference", "compiled"),
    ),
    (
        "LKJCholesky",
        3,
        "concentration=2.5",
        "annotation",
        [[float(mp.mpf(v)) for v in row] for row in _L3],
        _lkj_unnormalized(_L3, mp.mpf("2.5")) - _lkj3_log_mass(mp.mpf("2.5")),
        ("reference", "compiled"),
    ),
    (
        "LogisticNormal",
        3,
        "loc=0.3, scale=0.8",
        "over",
        [0.2, 0.3, 0.5],
        _stick_breaking(["0.2", "0.3", "0.5"], ["0.3", "0.3"], ["0.8", "0.8"]),
        ("reference", "compiled"),
    ),
    (
        "LogisticNormal",
        5,
        "loc=-0.4, scale=1.3",
        "annotation",
        [0.1, 0.2, 0.3, 0.15, 0.25],
        _stick_breaking(
            ["0.1", "0.2", "0.3", "0.15", "0.25"], ["-0.4"] * 4, ["1.3"] * 4
        ),
        ("reference", "compiled"),
    ),
]


@functools.cache
def _vector_program(family: str, size: int, arguments: str, annotate: str):
    return loads(
        _VECTOR_PROGRAM.format(
            size=size,
            family=family,
            arguments=arguments,
            annotation=" : K" if annotate == "annotation" else "",
            over=" [over=K]" if annotate == "over" else "",
        )
    )


@pytest.mark.parametrize(
    "family,size,arguments,annotate,point,exact,machines",
    [pytest.param(*case, id=f"{case[0]}-{case[1]}") for case in VECTOR_CASES],
)
def test_vector_families_match_fifty_digits(
    family, size, arguments, annotate, point, exact, machines
):
    program = _vector_program(family, size, arguments, annotate)
    expected = float(exact + _ANCHOR)
    if "reference" in machines:
        reference = float(_reference_joint(program, {"y": (0.0,)}, {"s": point}))
        assert abs(reference - expected) <= _tolerance(expected), (reference, expected)
    if "compiled" in machines:
        site = torch.tensor(point)
        if site.is_floating_point():
            site = torch.tensor(point, dtype=torch.float64)
        compiled = _monadic(program).log_joint(
            torch.zeros(1, dtype=torch.long),
            {"y": torch.tensor([0.0], dtype=torch.float64), "s": site},
        )
        assert compiled.dtype == torch.float64
        assert abs(float(compiled.squeeze()) - expected) <= _tolerance(expected)


def _gp_log_density(
    length_scale: str,
    amplitude: str,
    inputs: list[list[float]],
    values: list[float],
) -> float:
    """The GP log density at 50 digits, the jitter included."""
    ls = mp.mpf(length_scale)
    variance = mp.mpf(amplitude) ** 2
    points = len(inputs)
    covariance = mp.matrix(points, points)
    for i, left in enumerate(inputs):
        for j, right in enumerate(inputs):
            squared = mp.fsum((mp.mpf(a) - mp.mpf(b)) ** 2 for a, b in zip(left, right))
            covariance[i, j] = variance * mp.exp(-squared / (2 * ls * ls)) + (
                mp.mpf(GAUSSIAN_PROCESS_JITTER) if i == j else 0
            )
    point = mp.matrix([mp.mpf(v) for v in values])
    quadratic = (point.T * mp.inverse(covariance) * point)[0]
    return float(
        -points * mp.log(2 * mp.pi) / 2 - mp.log(mp.det(covariance)) / 2 - quadratic / 2
    )


_GP_LOCATIONS = {
    "features": ("Real[Fin K, Fin 2]", [[0.0, 1.0], [0.5, -0.2], [1.5, 0.4]]),
    "one feature": ("Real[Fin K]", [0.0, 0.5, 1.5]),
}


def _gp_program(locations: str, hyper: str, draws: str = "") -> Program:
    return loads(f"""
object K : FinSet 3
program model(x : {locations}) : K -> Real 1
{draws}    let f <- sample GP({hyper}, inputs=x) [over=K]
    return f
export model
""")


def _rows(inputs: list[float] | list[list[float]]) -> list[list[float]]:
    return [row if isinstance(row, list) else [row] for row in inputs]


@pytest.mark.parametrize("layout", sorted(_GP_LOCATIONS))
def test_a_gp_draw_scores_its_fifty_digit_density_on_both_machines(layout):
    locations, inputs = _GP_LOCATIONS[layout]
    values = [0.3, 0.8, -0.4]
    exact = _gp_log_density("0.7", "1.3", _rows(inputs), values)
    program = _gp_program(locations, "length_scale=0.7, amplitude=1.3")
    reference = _reference_joint(program, {"x": _host(inputs)}, {"f": values})
    assert abs(reference - exact) <= _tolerance(exact), (reference, exact)
    compiled = _monadic(program).log_joint(
        torch.zeros(1, dtype=torch.long),
        {
            "x": torch.tensor(inputs, dtype=torch.float64),
            "f": torch.tensor([values], dtype=torch.float64),
        },
    )
    assert compiled.dtype == torch.float64
    assert abs(float(compiled.squeeze()) - exact) <= _tolerance(exact)


def test_a_gp_with_drawn_hyperparameters_scores_on_both_machines():
    locations, inputs = _GP_LOCATIONS["features"]
    values = [0.3, 0.8, -0.4]
    scale, amplitude = "0.45", "1.7"
    length = mp.mpf(scale)
    priors = (
        -mp.log(length) - mp.log(2 * mp.pi) / 2 - mp.log(length) ** 2 / 2
    ) + mp.log(mp.npdf(mp.mpf(amplitude), 1, mp.mpf("0.5")))
    exact = float(priors + mp.mpf(_gp_log_density(scale, amplitude, inputs, values)))
    program = _gp_program(
        locations,
        "length_scale=l, amplitude=a",
        "    let l <- sample LogNormal(loc=0.0, scale=1.0)\n"
        "    let a <- sample Normal(loc=1.0, scale=0.5)\n",
    )
    sites = {"l": float(scale), "a": float(amplitude), "f": values}
    reference = _reference_joint(program, {"x": _host(inputs)}, sites)
    assert abs(reference - exact) <= _tolerance(exact), (reference, exact)
    compiled = _monadic(program).log_joint(
        torch.zeros(1, dtype=torch.long),
        {
            "x": torch.tensor(inputs, dtype=torch.float64),
            "l": torch.tensor([[float(scale)]], dtype=torch.float64),
            "a": torch.tensor([[float(amplitude)]], dtype=torch.float64),
            "f": torch.tensor([values], dtype=torch.float64),
        },
    )
    assert abs(float(compiled.squeeze()) - exact) <= _tolerance(exact)


@pytest.mark.parametrize(
    ("locations", "refusal"),
    [
        ("Real[Fin 4, Fin 2]", "extent 4"),
        ("Real[Fin K, Fin 2, Fin 2]", "inputs"),
    ],
    ids=["locations off the event axis", "inputs of rank 3"],
)
def test_gp_inputs_that_do_not_span_the_event_axis_are_refused(locations, refusal):
    with pytest.raises(QiecDiagnosticError, match=refusal):
        _gp_program(locations, "length_scale=0.7, amplitude=1.3")


def test_a_gp_with_a_negative_length_scale_is_refused_on_both_machines():
    locations, inputs = _GP_LOCATIONS["features"]
    refusal = "GP length_scale must be a finite positive real number"
    with pytest.raises(QiecDiagnosticError, match=refusal):
        _gp_program(locations, "length_scale=-0.7, amplitude=1.3")
    program = _gp_program(
        locations,
        "length_scale=l, amplitude=1.3",
        "    let l <- sample Normal(loc=0.0, scale=1.0)\n",
    )
    with pytest.raises(ExecutionFailure, match=refusal):
        _reference_joint(
            program, {"x": _host(inputs)}, {"l": -0.7, "f": [0.3, 0.8, -0.4]}
        )
    with pytest.raises(ValueError, match=refusal):
        _monadic(program).log_joint(
            torch.zeros(1, dtype=torch.long),
            {
                "x": torch.tensor(inputs, dtype=torch.float64),
                "l": torch.tensor([[-0.7]], dtype=torch.float64),
                "f": torch.tensor([[0.3, 0.8, -0.4]], dtype=torch.float64),
            },
        )


def test_a_gp_morphism_scores_its_learned_law_on_both_machines():
    program = loads("""
object Loc : Real 2
object Vals : Real 3
morphism g : Loc -> Vals [role=kernel] ~ GP
program model(x : Real[Fin 3, Fin 2]) : Vals -> Vals
    let f <- sample g(x)
    return f
export model
""")
    inputs = [[0.0, 1.0], [0.5, -0.2], [1.5, 0.4]]
    values = [0.3, 0.8, -0.4]
    raw = {"length_scale": -0.25, "amplitude": 0.75}
    morphism = _monadic(program)
    learned = dict(morphism.named_parameters())
    with torch.no_grad():
        for name, value in raw.items():
            (parameter,) = (
                tensor
                for path, tensor in learned.items()
                if path.endswith(f"param_{name}")
            )
            parameter.fill_(value)

    def positive(value: float) -> str:
        return mp.nstr(mp.log1p(mp.exp(mp.mpf(value))) + mp.mpf(EPS_TRANSFORM), 40)

    exact = _gp_log_density(
        positive(raw["length_scale"]), positive(raw["amplitude"]), inputs, values
    )
    reference = float(
        program.run(
            "model",
            (0.0, 0.0, 0.0),
            data={
                "x": _host(inputs),
                "g_param_length_scale": raw["length_scale"],
                "g_param_amplitude": raw["amplitude"],
            },
            sites={"f": _host(values)},
        ).log_joint
    )
    assert abs(reference - exact) <= _tolerance(exact), (reference, exact)
    compiled = morphism.log_joint(
        torch.zeros(1, 3, dtype=torch.float64),
        {
            "x": torch.tensor(inputs, dtype=torch.float64),
            "f": torch.tensor([values], dtype=torch.float64),
        },
    )
    assert abs(float(compiled.squeeze()) - exact) <= _tolerance(exact)


def test_reference_gp_and_lkj_factor_densities_match_fifty_digits():
    inputs = [[0.0, 1.0], [0.5, -0.2], [1.5, 0.4]]
    values = [0.3, 0.8, -0.4]
    gp = _gp_log_density("0.7", "1.3", inputs, values)
    actual = _family_log_prob(
        "GP",
        {"length_scale": 0.7, "amplitude": 1.3, "inputs": inputs},
        values,
    )
    assert abs(actual - gp) <= _tolerance(gp)
    factor = [[float(mp.mpf(v)) for v in row] for row in _L3]
    eta = mp.mpf("2.5")
    normalized = float(_lkj_unnormalized(_L3, eta) - _lkj3_log_mass(eta))
    actual = _family_log_prob("LKJCholesky", {"concentration": 2.5}, factor)
    assert abs(actual - normalized) <= _tolerance(normalized)
