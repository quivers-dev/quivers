"""The reference backend scores every registry family as the host oracle does.

Each family is constructed with fixed parameters and scored at several
points by the reference backend and by torch, through the same
``distribution_class`` the transpile probes use, or by the torch runtime's
own definition where torch has no class. Samplers are checked by drawing
many values and comparing a moment against the oracle's, at a tolerance a
sample of that size warrants.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

import numpy as np
import pytest
import scipy.special as sp
import scipy.stats as st
import torch
import torch.distributions as td

from quivers.continuous._gaussian_process import GaussianProcess
from quivers.qiec.distributions import (
    ReferenceBackend,
    HostLaw,
    seed_reference_rng,
)
from quivers.qiec.families import FAMILIES
from quivers.qiec.bijectors import bijector_entry
from quivers.qiec.host_bijectors import HostBijector

from quivers.qiec.reference_families import RELAXATION_TEMPERATURE
from quivers.transpile.family_meta import FAMILY_META


def _bijector(name: str) -> HostBijector:
    """A registered bijector with no parameters, as the reference machine holds it."""
    return HostBijector(name=name, entry=bijector_entry(name))


def _tensor(value: object) -> torch.Tensor:
    return torch.as_tensor(value, dtype=torch.float64)


def _sequence(value: object) -> Sequence[float]:
    assert isinstance(value, Sequence)
    return [_number(item) for item in value]


def _number(value: object) -> float:
    assert isinstance(value, int | float)
    return float(value)


def _torch_class(family: str, **arguments: object) -> td.Distribution:
    return FAMILY_META[family].distribution_class(
        **{name: _tensor(value) for name, value in arguments.items()}
    )


def _oracle_log_prob(family: str, arguments: dict[str, object], point: object) -> float:
    """The host's log density, from torch or the torch runtime's definition."""
    if family == "ExtendedBeta":
        from scipy import stats

        mu, phi, kappa = (float(arguments[name]) for name in ("mu", "phi", "kappa"))
        a, b, scale = mu * phi, (1 - mu) * phi, 1 + 2 * kappa
        if point == 0:
            return float(stats.beta.logcdf(kappa / scale, a, b))
        if point == 1:
            return float(stats.beta.logcdf(kappa / scale, b, a))
        return float(
            stats.beta.logpdf((float(point) + kappa) / scale, a, b) - math.log(scale)
        )
    if family == "Wiener":
        # Independent killed-Brownian eigenfunction expansion, deliberately
        # unfactored and over-resolved at these moderate interior test points.
        boundary = float(arguments["boundary"])
        elapsed = abs(float(point)) - float(arguments["ndt"])
        bias, drift = float(arguments["bias"]), float(arguments["drift"])
        upper = float(point) > 0
        distance = 1 - bias if upper else bias
        series = math.fsum(
            k
            * math.sin(k * math.pi * distance)
            * math.exp(-0.5 * (k * math.pi / boundary) ** 2 * elapsed)
            for k in range(1, 201)
        )
        tilt = drift * boundary * distance * (1 if upper else -1)
        return (
            math.log(math.pi * series / boundary**2) + tilt - 0.5 * drift**2 * elapsed
        )
    if family == "ComplexNormal":
        # The real normal of (Re z, Im z), whose covariance is half the
        # real representation of the circular covariance.
        gamma = np.array(arguments["covariance_matrix"], dtype=complex)
        mean = np.array(arguments["loc"], dtype=complex)
        value = np.array(point, dtype=complex)
        embedded = 0.5 * np.block([[gamma.real, -gamma.imag], [gamma.imag, gamma.real]])
        return float(
            st.multivariate_normal.logpdf(
                np.concatenate([value.real, value.imag]),
                np.concatenate([mean.real, mean.imag]),
                embedded,  # pyright: ignore[reportArgumentType]  # SciPy stubs type cov as int
            )
        )
    if family == "ComplexWishart":
        # Goodman: (df - p) log det W - tr(S^-1 W) - df log det S - log
        # of the complex multivariate gamma.
        df = _number(arguments["df"])
        scale = np.array(arguments["covariance_matrix"], dtype=complex)
        value = np.array(point, dtype=complex)
        size = scale.shape[0]
        return float(
            (df - size) * np.linalg.slogdet(value)[1]
            - np.trace(np.linalg.solve(scale, value)).real
            - df * np.linalg.slogdet(scale)[1]
            - size * (size - 1) / 2 * math.log(math.pi)
            - sum(sp.gammaln(df - k) for k in range(size))
        )
    if family == "GaussianMarkov":
        # The pseudo-determinant from the nonzero eigenvalues.
        precision = _dense_triples(arguments, len(_sequence(arguments["loc"])))
        eigenvalues = np.linalg.eigvalsh(precision)
        nonzero = eigenvalues[eigenvalues > 1e-9 * eigenvalues.max()]
        residual = np.array(point, dtype=float) - np.array(
            arguments["loc"], dtype=float
        )
        return float(
            -0.5 * nonzero.size * math.log(2 * math.pi)
            + 0.5 * np.log(nonzero).sum()
            - 0.5 * residual @ precision @ residual
        )
    if family in ("ArmaSeries", "CovarianceSeries", "SarSeries"):
        return _series_oracle(family, arguments, point)
    if family == "GroupLaplace":
        # exp(-|x - mu| / b) over its integral, the sphere's area times
        # int_0^inf r^(d-1) exp(-r / b) dr = Gamma(d) b^d.
        center = [float(value) for value in _sequence(arguments["loc"])]
        scale = float(_number(arguments["scale"]))
        width = len(center)
        log_area = (
            math.log(2.0) + width / 2 * math.log(math.pi) - math.lgamma(width / 2)
        )
        log_mass = log_area + math.lgamma(width) + width * math.log(scale)
        radius = math.dist([float(value) for value in _sequence(point)], center)
        return -radius / scale - log_mass
    if family == "Kumaraswamy":
        distribution: td.Distribution = td.Kumaraswamy(
            _tensor(arguments["concentration1"]), _tensor(arguments["concentration0"])
        )
        return float(distribution.log_prob(_tensor(point)))
    if family == "RelaxedBernoulli":
        distribution = td.RelaxedBernoulli(
            _tensor(arguments.get("temperature", RELAXATION_TEMPERATURE)),
            probs=_tensor(arguments["probs"]),
        )
        return float(distribution.log_prob(_tensor(point)))
    if family == "RelaxedOneHotCategorical":
        distribution = td.RelaxedOneHotCategorical(
            _tensor(arguments.get("temperature", RELAXATION_TEMPERATURE)),
            probs=_tensor(arguments["probs"]),
        )
        return float(distribution.log_prob(_tensor(point)))
    if family == "BernsteinHazard":
        # The retained fixture has constant unit hazard, an exponential law.
        return float(
            td.Exponential(_tensor(arguments["rate"])).log_prob(_tensor(point))
        )
    if family == "AdditiveLogRatioNormal":
        y = _tensor(point)
        normal = td.MultivariateNormal(
            _tensor(arguments["loc"]), scale_tril=_tensor(arguments["scale_tril"])
        )
        return float(normal.log_prob(y[:-1].log() - y[-1].log()) - y.log().sum())
    if family == "LogisticNormal":
        distribution = td.LogisticNormal(
            _tensor(arguments["loc"]), _tensor(arguments["scale"])
        )
        return float(distribution.log_prob(_tensor(point)))
    if family == "LKJCholesky":
        distribution = td.LKJCholesky(len(point), _tensor(arguments["concentration"]))  # type: ignore[arg-type]
        return float(distribution.log_prob(_tensor(point)))
    if family == "LKJCorrelationFactor":
        factor = _tensor(point)
        size = factor.shape[-1]
        powers = (size - 1 - torch.arange(size, dtype=torch.float64)) + 2.0 * (
            float(arguments["concentration"]) - 1.0  # type: ignore[arg-type]
        )
        return float((powers * torch.diagonal(factor).log()).sum())
    if family == "LogitNormal":
        distribution = td.TransformedDistribution(
            td.Normal(_tensor(arguments["loc"]), _tensor(arguments["scale"])),
            [td.transforms.SigmoidTransform()],
        )
        return float(distribution.log_prob(_tensor(point)))
    if family == "LogGamma":
        # The log of a Gamma variable: the Gamma density at exp(y) times
        # the Jacobian exp(y), at points where the Gamma is well scaled.
        gamma = td.Gamma(
            _tensor(arguments["concentration"]), _tensor(arguments["rate"])
        )
        log_point = _tensor(point)
        return float(gamma.log_prob(log_point.exp()) + log_point)
    if family == "LogitBeta":
        # The logit of a Beta variable: the Beta density at sigmoid(x)
        # times the Jacobian sigmoid(x) (1 - sigmoid(x)).
        beta = td.Beta(
            _tensor(arguments["concentration1"]), _tensor(arguments["concentration0"])
        )
        logit = _tensor(point)
        return float(
            beta.log_prob(torch.sigmoid(logit))
            + torch.nn.functional.logsigmoid(logit)
            + torch.nn.functional.logsigmoid(-logit)
        )
    if family == "TruncatedNormal":
        loc, scale = _tensor(arguments["loc"]), _tensor(arguments["scale"])
        low, high = _tensor(arguments["low"]), _tensor(arguments["high"])
        normal = td.Normal(loc, scale)
        mass = normal.cdf(high) - normal.cdf(low)
        if not float(low) <= float(point) <= float(high):  # type: ignore[arg-type]
            return -math.inf
        return float(normal.log_prob(_tensor(point)) - mass.log())
    if family == "Logistic":
        loc, scale = _tensor(arguments["loc"]), _tensor(arguments["scale"])
        z = (_tensor(point) - loc) / scale
        return float(-z - 2 * torch.nn.functional.softplus(-z) - scale.log())
    if family == "HalfStudentT":
        distribution = td.StudentT(
            _tensor(arguments["df"]), _tensor(0.0), _tensor(arguments["scale"])
        )
        return float(distribution.log_prob(_tensor(point)) + math.log(2.0))
    if family in ("OrderedLogistic", "OrderedProbit"):
        eta, cutpoints = _tensor(arguments["eta"]), _tensor(arguments["cutpoints"])
        link = torch.sigmoid if family == "OrderedLogistic" else td.Normal(0.0, 1.0).cdf
        cumulative = link(cutpoints - eta)
        probabilities = torch.cat(
            [
                cumulative[:1],
                cumulative[1:] - cumulative[:-1],
                1.0 - cumulative[-1:],
            ]
        )
        return float(probabilities[int(point)].log())  # type: ignore[call-overload]
    if family == "Horseshoe":
        # The marginal exp(u) E1(u) / (tau sqrt(2 pi^3)), u = x^2 / (2 tau^2).
        tau = float(arguments["scale"])  # type: ignore[arg-type]
        u = 0.5 * (float(point) / tau) ** 2  # type: ignore[arg-type]
        return (
            u + math.log(sp.exp1(u)) - math.log(tau) - 0.5 * math.log(2.0 * math.pi**3)
        )
    if family == "InverseWishart":
        df, scale_tril = _tensor(arguments["df"]), _tensor(arguments["scale_tril"])
        sigma = _tensor(point)
        wishart = td.Wishart(df=df, scale_tril=scale_tril)
        return float(
            wishart.log_prob(torch.linalg.inv(sigma))
            - (sigma.shape[-1] + 1) * torch.logdet(sigma)
        )
    if family == "MatrixNormal":
        loc = _tensor(arguments["loc"])
        row_cov, col_cov = (
            _tensor(arguments["row_covariance"]),
            _tensor(arguments["col_covariance"]),
        )
        covariance = torch.kron(col_cov, row_cov)

        def flat(matrix: torch.Tensor) -> torch.Tensor:
            return matrix.transpose(-1, -2).reshape(-1)

        return float(
            td.MultivariateNormal(flat(loc), covariance).log_prob(flat(_tensor(point)))
        )
    if family == "GP":
        return float(
            GaussianProcess(
                _tensor(arguments["length_scale"]),
                _tensor(arguments["amplitude"]),
                _tensor(arguments["inputs"]),
            ).log_prob(_tensor(point))
        )
    if family == "Mixture":
        component = arguments["component"]
        assert isinstance(component, HostLaw)
        weights = _tensor(arguments["weights"])
        loc = _tensor(component.arguments["loc"])
        scale = _tensor(component.arguments["scale"])
        distribution = td.MixtureSameFamily(
            td.Categorical(probs=weights), td.Normal(loc, scale)
        )
        return float(distribution.log_prob(_tensor(point)))
    if family == "Independent":
        base = arguments["base"]
        assert isinstance(base, HostLaw)
        distribution = td.Independent(
            td.Normal(_tensor(base.arguments["loc"]), _tensor(base.arguments["scale"])),
            1,
        )
        return float(distribution.log_prob(_tensor(point)))
    if family == "Transformed":
        base = arguments["base"]
        assert isinstance(base, HostLaw)
        distribution = td.TransformedDistribution(
            td.Normal(_tensor(base.arguments["loc"]), _tensor(base.arguments["scale"])),
            [td.transforms.ExpTransform(), td.transforms.SigmoidTransform()],
        )
        return float(distribution.log_prob(_tensor(point)))
    if family == "Truncated":
        base = arguments["base"]
        assert isinstance(base, HostLaw)
        normal = td.Normal(
            _tensor(base.arguments["loc"]), _tensor(base.arguments["scale"])
        )
        low, high = _tensor(arguments["low"]), _tensor(arguments["high"])
        mass = normal.cdf(high) - normal.cdf(low)
        return float(normal.log_prob(_tensor(point)) - mass.log())
    if family == "Restrict":
        base = arguments["base"]
        assert isinstance(base, HostLaw)
        normal = td.Normal(
            _tensor(base.arguments["loc"]), _tensor(base.arguments["scale"])
        )
        return float(normal.log_prob(_tensor(point)))
    if family == "Normalize":
        restricted = arguments["base"]
        assert isinstance(restricted, HostLaw)
        base = restricted.arguments["base"]
        assert isinstance(base, HostLaw)
        normal = td.Normal(
            _tensor(base.arguments["loc"]), _tensor(base.arguments["scale"])
        )
        low = _tensor(restricted.arguments["low"])
        high = _tensor(restricted.arguments["high"])
        mass = normal.cdf(high) - normal.cdf(low)
        return float(normal.log_prob(_tensor(point)) - mass.log())
    if family == "PointMass":
        return 0.0
    if family == "MixtureNormal":
        distribution = td.MixtureSameFamily(
            td.Categorical(probs=_tensor(arguments["weights"])),
            td.Normal(_tensor(arguments["loc"]), _tensor(arguments["scale"])),
        )
        return float(distribution.log_prob(_tensor(point)))
    if family == "GeneralizedPareto":
        from scipy.stats import genpareto

        return float(
            genpareto.logpdf(
                point,
                arguments["concentration"],
                loc=arguments["loc"],
                scale=arguments["scale"],
            )
        )
    return float(_torch_class(family, **arguments).log_prob(_tensor(point)))


def _component(loc: Sequence[float], scale: Sequence[float]) -> HostLaw:
    """A normal plated over the components of a mixture."""
    return HostLaw(
        family="Normal",
        arguments={"loc": tuple(loc), "scale": tuple(scale)},
        batch=(len(loc),),
        ranks={"loc": 0, "scale": 0},
    )


def _dense_triples(arguments: dict[str, object], size: int) -> np.ndarray:
    matrix = np.zeros((size, size))
    for row, col, value in zip(
        _sequence(arguments["rows"]),
        _sequence(arguments["cols"]),
        _sequence(arguments["values"]),
        strict=True,
    ):
        matrix[int(row), int(col)] += float(value)  # type: ignore[arg-type]
    return matrix


def _psi_autocovariance(arguments: dict[str, object], lags: int) -> np.ndarray:
    """ARMA autocovariances from 2000 MA(infinity) weights."""
    ar = [float(v) for v in _sequence(arguments.get("ar", ()))]  # type: ignore[arg-type]
    ma = [float(v) for v in _sequence(arguments.get("ma", ()))]  # type: ignore[arg-type]
    psi = np.zeros(2000)
    for j in range(2000):
        value = 1.0 if j == 0 else (ma[j - 1] if j <= len(ma) else 0.0)
        value += sum(ar[i - 1] * psi[j - i] for i in range(1, min(j, len(ar)) + 1))
        psi[j] = value
    variance = float(_number(arguments["scale"])) ** 2
    return np.array([variance * psi[: 2000 - k] @ psi[k:] for k in range(lags)])


def _series_oracle(family: str, arguments: dict[str, object], point: object) -> float:
    loc = np.array(arguments["loc"], dtype=float)
    size = loc.size
    if family == "ArmaSeries":
        gamma = _psi_autocovariance(arguments, size)
        lag = np.abs(np.subtract.outer(np.arange(size), np.arange(size)))
        white = float(_number(arguments.get("white", 0.0)))
        covariance = gamma[lag] + white**2 * np.eye(size)
    elif family == "CovarianceSeries":
        covariance = np.array(arguments["covariance"], dtype=float)
    else:
        operator = np.eye(size) - float(_number(arguments["rho"])) * _dense_triples(
            arguments, size
        )
        covariance = float(_number(arguments["scale"])) ** 2 * np.linalg.inv(
            operator.T @ operator
        )
    observed = np.array(arguments.get("observed", [True] * size), dtype=bool)
    first = np.array(arguments.get("first", [False] * size), dtype=bool)
    if family == "SarSeries":
        first = np.zeros(size, dtype=bool)
    first[0] = True
    segment = np.cumsum(first) - 1
    value = np.array(point, dtype=float)
    total = 0.0
    for current in range(segment[-1] + 1):
        index = np.flatnonzero((segment == current) & observed)
        if index.size == 0:
            continue
        block = covariance[np.ix_(index, index)]
        if "df" in arguments:
            total += float(
                st.multivariate_t.logpdf(
                    value[index], loc[index], block, df=float(_number(arguments["df"]))
                )
            )
        else:
            total += float(
                st.multivariate_normal.logpdf(value[index], loc[index], block)
            )
    return total


CASES: dict[str, tuple[dict[str, object], tuple[object, ...]]] = {
    "GaussianMarkov": (
        {
            "loc": (0.1, 0.0, -0.2, 0.3),
            "rows": (0, 0, 1, 1, 1, 2, 2, 2, 3, 3),
            "cols": (0, 1, 0, 1, 2, 1, 2, 3, 2, 3),
            "values": (1.5, -1.5, -1.5, 3.0, -1.5, -1.5, 3.0, -1.5, -1.5, 1.5),
            "null_space": ((1.0,), (1.0,), (1.0,), (1.0,)),
        },
        ((0.4, -0.1, 0.2, 0.0), (1.0, 2.0, -1.0, 0.5)),
    ),
    "ArmaSeries": (
        {
            "loc": (0.1, -0.2, 0.3, 0.0, 0.5),
            "scale": 0.8,
            "ar": (0.5, -0.2),
            "ma": (0.3,),
            "white": 0.4,
            "observed": (True, True, False, True, True),
            "first": (False, False, False, True, False),
            "df": 5.0,
        },
        ((0.2, 0.1, math.nan, -0.4, 0.6), (1.0, -1.0, 0.0, 2.0, 0.3)),
    ),
    "CovarianceSeries": (
        {
            "loc": (0.0, 0.5, -0.5, 1.0),
            "covariance": (
                (1.0, 0.3, 0.3, 0.3),
                (0.3, 1.0, 0.3, 0.3),
                (0.3, 0.3, 1.0, 0.3),
                (0.3, 0.3, 0.3, 1.0),
            ),
            "observed": (True, False, True, True),
            "first": (False, False, True, False),
        },
        ((0.3, 9.0, 0.1, 1.2), (-1.0, 0.0, 2.0, 0.4)),
    ),
    "SarSeries": (
        {
            "loc": (0.0, 0.2, -0.1, 0.3),
            "rho": 0.4,
            "scale": 0.9,
            "rows": (0, 1, 2, 3, 1, 2, 3, 0),
            "cols": (1, 2, 3, 0, 0, 1, 2, 3),
            "values": (0.5,) * 8,
            "observed": (True, False, True, True),
            "df": 6.0,
        },
        ((0.2, 5.0, 0.0, -0.3), (1.0, -1.0, 0.4, 0.2)),
    ),
    "ExtendedBeta": ({"mu": 0.3, "phi": 4.0, "kappa": 0.2}, (0.0, 0.3, 0.7, 1.0)),
    "BernsteinHazard": (
        {"breaks": (0.0, 1.0), "controls": ((1.0,),), "rate": 1.4},
        (0.0, 0.3, 1.0, 2.4),
    ),
    "Wiener": (
        {"boundary": 1.2, "ndt": 0.1, "bias": 0.4, "drift": 0.7},
        (-0.4, 0.4, -1.3, 1.3),
    ),
    "AdditiveLogRatioNormal": (
        {"loc": (0.1, -0.2), "scale_tril": ((1.0, 0.0), (0.2, 0.8))},
        ((0.2, 0.3, 0.5), (0.6, 0.1, 0.3)),
    ),
    "Multinomial": (
        {"total_count": 7, "probs": (0.2, 0.3, 0.5)},
        ((1, 4, 2), (0, 0, 7)),
    ),
    "DirichletMultinomial": (
        {"total_count": 7, "concentration": (0.7, 1.3, 2.0)},
        ((1, 4, 2), (0, 0, 7)),
    ),
    "COMPoisson": ({"rate": 2.0, "dispersion": 1.3}, (0.0, 1.0, 4.0)),
    "ComplexNormal": (
        {
            "loc": (1j, 0.5 - 0.25j),
            "covariance_matrix": ((2.0, 0.5 - 0.5j), (0.5 + 0.5j, 1.0)),
        },
        ((1j, 0.5 - 0.25j), (0.3 + 0.2j, -1.0 + 1.5j)),
    ),
    "ComplexWishart": (
        {"df": 3.5, "covariance_matrix": ((2.0, 0.5 - 0.5j), (0.5 + 0.5j, 1.0))},
        (((1.0, 0.0), (0.0, 1.0)), ((3.0, 0.4 + 1.1j), (0.4 - 1.1j, 2.5))),
    ),
    "GroupLaplace": (
        {"loc": (0.2, -0.4, 1.0), "scale": 0.7},
        ((0.2, -0.4, 1.0), (1.5, 0.3, -2.0)),
    ),
    "DiscreteWeibull": ({"probs": 0.4, "concentration": 1.3}, (0.0, 1.0, 4.0)),
    "ZeroInflatedAsymmetricLaplace": (
        {"zero_prob": 0.3, "loc": 0.1, "scale": 0.7, "quantile": 0.4},
        (-2.0, 0.0, 2.0),
    ),
    "LogitNormal": ({"loc": 0.3, "scale": 0.8}, (0.2, 0.75)),
    "LogGamma": ({"concentration": 0.5, "rate": 2.0}, (-3.0, 0.4)),
    "LogitBeta": ({"concentration1": 0.5, "concentration0": 2.0}, (-4.0, 1.5)),
    "TruncatedNormal": (
        {"loc": 0.5, "scale": 1.5, "low": -1.0, "high": 2.0},
        (-0.5, 1.2, 3.0),
    ),
    "Gumbel": ({"loc": 0.5, "scale": 2.0}, (-1.0, 3.0)),
    "Chi2": ({"df": 3.0}, (0.5, 4.0)),
    "HalfCauchy": ({"scale": 1.5}, (0.2, 3.0)),
    "InverseGamma": ({"concentration": 3.0, "rate": 2.0}, (0.4, 1.5)),
    "Weibull": ({"scale": 2.0, "concentration": 1.5}, (0.5, 2.5)),
    "Pareto": ({"scale": 1.0, "alpha": 2.5}, (1.5, 4.0)),
    "SkewNormal": ({"loc": 0.2, "scale": 1.3, "skewness": 0.7}, (-1.0, 0.4, 2.0)),
    "ShiftedLogNormal": ({"loc": 0.2, "scale": 0.5, "shift": 0.1}, (0.3, 0.8, 2.0)),
    "Frechet": ({"scale": 1.3, "concentration": 3.0}, (0.5, 1.0, 3.0)),
    "GeneralizedExtremeValue": (
        {"loc": 0.2, "scale": 1.3, "concentration": 0.1},
        (-1.0, 0.4, 3.0),
    ),
    "GeneralizedPareto": (
        {"loc": -0.5, "scale": 1.3, "concentration": 0.2},
        (0.0, 3.0),
    ),
    "Kumaraswamy": ({"concentration1": 2.0, "concentration0": 3.0}, (0.3, 0.8)),
    "ContinuousBernoulli": ({"probs": 0.3}, (0.2, 0.9)),
    "FisherSnedecor": ({"df1": 4.0, "df2": 6.0}, (0.5, 2.0)),
    "MultivariateNormal": (
        {"loc": (0.0, 1.0), "covariance_matrix": ((2.0, 0.5), (0.5, 1.0))},
        ((0.3, 0.8), (-1.0, 2.0)),
    ),
    "MultivariateStudentT": (
        {"df": 5.0, "loc": (0.0, 1.0), "covariance_matrix": ((2.0, 0.5), (0.5, 1.0))},
        ((0.3, 0.8), (-1.0, 2.0)),
    ),
    "LowRankMVN": (
        {
            "loc": (0.0, 1.0, -1.0),
            "cov_factor": ((1.0,), (0.5,), (-0.5,)),
            "cov_diag": (0.5, 1.0, 1.5),
        },
        ((0.3, 0.8, -0.2), (-1.0, 2.0, 0.5)),
    ),
    "RelaxedBernoulli": ({"temperature": 0.7, "probs": 0.3}, (0.2, 0.9)),
    "RelaxedOneHotCategorical": (
        {"temperature": 1.3, "probs": (0.2, 0.3, 0.5)},
        ((0.2, 0.3, 0.5), (0.6, 0.1, 0.3)),
    ),
    "Wishart": (
        {"df": 4.0, "covariance_matrix": ((2.0, 0.5), (0.5, 1.0))},
        (((3.0, 0.2), (0.2, 1.5)), ((1.0, -0.3), (-0.3, 2.0))),
    ),
    "InverseWishart": (
        {"df": 4.0, "scale_tril": ((1.5, 0.0), (0.3, 1.0))},
        (((3.0, 0.2), (0.2, 1.5)), ((1.0, -0.3), (-0.3, 2.0))),
    ),
    "MatrixNormal": (
        {
            "loc": ((0.0, 1.0, 0.5), (1.0, 0.0, -0.5)),
            "row_covariance": ((2.0, 0.5), (0.5, 1.0)),
            "col_covariance": ((1.0, 0.2, 0.0), (0.2, 1.5, 0.3), (0.0, 0.3, 1.0)),
        },
        (((0.3, 0.8, 0.1), (-1.0, 2.0, 0.4)),),
    ),
    "GP": (
        {"length_scale": 0.7, "amplitude": 1.3, "inputs": ((0.0, 1.0), (0.5, -0.2))},
        ((0.3, 0.8), (-1.0, 2.0)),
    ),
    "Horseshoe": ({"scale": 1.5}, (0.0, 0.7, -2.0)),
    "NegativeBinomial": ({"total_count": 5.0, "probs": 0.4}, (0, 4)),
    "VonMises": ({"loc": 0.5, "concentration": 2.0}, (0.0, -2.0)),
    "LogisticNormal": (
        {"loc": (0.3, -0.2), "scale": (0.8, 1.2)},
        ((0.2, 0.3, 0.5), (0.6, 0.1, 0.3)),
    ),
    "OneHotCategorical": (
        {"probs": (0.2, 0.3, 0.5)},
        ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ),
    "LKJCholesky": (
        {"concentration": 2.0, "dimension": 2},
        (
            ((1.0, 0.0), (0.6, 0.8)),
            ((1.0, 0.0, 0.0), (0.6, 0.8, 0.0), (0.3, 0.4, math.sqrt(1 - 0.25))),
        ),
    ),
    "LKJCorrelationFactor": (
        {"concentration": 2.0, "dimension": 2},
        (((1.0, 0.0), (0.6, 0.8)),),
    ),
    "Mixture": (
        {"weights": (0.3, 0.7), "component": _component((0.0, 2.0), (1.0, 0.5))},
        (0.5, 2.5),
    ),
    "MixtureNormal": (
        {"weights": (0.3, 0.7), "loc": (0.0, 2.0), "scale": (1.0, 0.5)},
        (0.5, 2.5),
    ),
    "Independent": (
        {"base": _component((0.0, 2.0), (1.0, 0.5)), "reinterpreted_batch_ndims": 1},
        ((0.5, 2.5),),
    ),
    "Transformed": (
        {
            "base": HostLaw(family="Normal", arguments={"loc": 0.2, "scale": 0.7}),
            "transforms": (_bijector("Exp"), _bijector("Sigmoid")),
        },
        (0.6, 0.9),
    ),
    "Truncated": (
        {
            "base": HostLaw(family="Normal", arguments={"loc": 0.5, "scale": 1.5}),
            "low": -1.0,
            "high": 2.0,
        },
        (-0.5, 1.2),
    ),
    "BetaBinomial": (
        {"total_count": 10, "concentration1": 2.0, "concentration0": 3.0},
        (2, 7),
    ),
    "Restrict": (
        {
            "base": HostLaw(family="Normal", arguments={"loc": 0.5, "scale": 1.5}),
            "low": -1.0,
            "high": 2.0,
        },
        (-0.5, 1.2),
    ),
    "Normalize": (
        {
            "base": HostLaw(
                family="Restrict",
                arguments={
                    "base": HostLaw(
                        family="Normal", arguments={"loc": 0.5, "scale": 1.5}
                    ),
                    "low": -1.0,
                    "high": 2.0,
                },
            )
        },
        (-0.5, 1.2),
    ),
    "PointMass": ({"value": 0.75}, (0.75,)),
    "ZeroInflatedNegativeBinomial": (
        {"zero_prob": 0.3, "total_count": 1.7, "probs": 0.4},
        (0, 1, 3),
    ),
    "ZeroInflatedBinomial": (
        {"zero_prob": 0.3, "total_count": 5, "probs": 0.4},
        (0, 1, 3),
    ),
    "ZeroInflatedBetaBinomial": (
        {
            "zero_prob": 0.3,
            "total_count": 5,
            "concentration1": 1.7,
            "concentration0": 2.3,
        },
        (0, 1, 3),
    ),
    "HurdleNegativeBinomial": (
        {"zero_prob": 0.3, "total_count": 1.7, "probs": 0.4},
        (0, 1, 3),
    ),
    "ZeroInflatedPoisson": ({"zero_prob": 0.3, "rate": 2.5}, (0, 3)),
    "HurdlePoisson": ({"zero_prob": 0.3, "rate": 2.5}, (0, 3)),
    "ZeroOneInflatedBeta": (
        {"mu": 0.4, "phi": 5.0, "zoi": 0.2, "coi": 0.6},
        (0.0, 1.0, 0.35),
    ),
    "OrderedLogistic": ({"eta": 0.3, "cutpoints": (-1.0, 0.0, 1.0)}, (0, 2, 3)),
    "OrderedProbit": ({"eta": 0.3, "cutpoints": (-1.0, 0.0, 1.0)}, (0, 2, 3)),
    "Logistic": ({"loc": 0.5, "scale": 2.0}, (0.0, 3.0)),
    "HalfStudentT": ({"df": 4.0, "scale": 2.0}, (0.3, 3.0)),
}


def test_measure_algebra_masses() -> None:
    """A restriction's mass is its base's on the interval, a mixture's the
    weighted sum, and normalizing divides the density by the mass."""
    normal = HostLaw(family="Normal", arguments={"loc": 0.5, "scale": 1.5})
    restricted = HostLaw(
        family="Restrict", arguments={"base": normal, "low": -1.0, "high": 2.0}
    )
    torch_normal = td.Normal(0.5, 1.5)
    expected = float(
        (torch_normal.cdf(_tensor(2.0)) - torch_normal.cdf(_tensor(-1.0))).log()
    )
    assert restricted.log_mass() == pytest.approx(expected, rel=1e-7)
    assert normal.log_mass() == 0.0
    counts = HostLaw(family="Poisson", arguments={"rate": 2.0})
    bounded = HostLaw(
        family="Restrict", arguments={"base": counts, "low": 1.0, "high": 3.0}
    )
    pmf = td.Poisson(2.0).log_prob(torch.tensor([1.0, 2.0, 3.0])).exp().sum().log()
    assert bounded.log_mass() == pytest.approx(float(pmf), rel=1e-7)
    mixture = HostLaw(
        family="Mixture",
        arguments={"weights": (0.3, 0.7), "component": (restricted, normal)},
    )
    assert mixture.log_mass() == pytest.approx(math.log(0.3 * math.exp(expected) + 0.7))
    normalized = HostLaw(family="Normalize", arguments={"base": mixture})
    assert normalized.log_mass() == 0.0
    point = 1.2
    density = float(torch_normal.log_prob(_tensor(point)))
    unnormalized = math.log(0.3 * math.exp(density) + 0.7 * math.exp(density))
    assert normalized.log_prob(point) == pytest.approx(
        unnormalized - mixture.log_mass(), rel=1e-7
    )
    atom = HostLaw(family="PointMass", arguments={"value": 0.75})
    assert atom.log_prob(0.75) == 0.0
    assert atom.log_prob(0.8) == -math.inf
    assert atom.sample() == 0.75


def test_every_registry_family_is_covered() -> None:
    backend = ReferenceBackend()
    assert set(FAMILIES) <= backend.families
    core = set(FAMILIES) - set(CASES)
    assert core == {
        "AsymmetricLaplace",
        "ExGaussian",
        "HurdleGamma",
        "HurdleLogNormal",
        "InverseGaussian",
        "Normal",
        "LogNormal",
        "HalfNormal",
        "Bernoulli",
        "Categorical",
        "Beta",
        "Gamma",
        "Exponential",
        "Uniform",
        "Poisson",
        "Binomial",
        "Geometric",
        "Laplace",
        "Cauchy",
        "StudentT",
        "Dirichlet",
    }


@pytest.mark.parametrize("family", sorted(CASES))
def test_reference_density_matches_the_oracle(family: str) -> None:
    arguments, points = CASES[family]
    backend = ReferenceBackend()
    for point in points:
        expected = _oracle_log_prob(family, arguments, point)
        actual = backend.family_log_prob(family, arguments, point)
        assert actual == pytest.approx(expected, rel=1e-7, abs=1e-9), (family, point)


@pytest.mark.parametrize("family", sorted(CASES))
def test_reference_samples_land_in_the_support(family: str) -> None:
    arguments, _ = CASES[family]
    backend = ReferenceBackend()
    rng = random.Random(3)
    for _ in range(50):
        draw = backend.family_sample(family, arguments, rng)
        assert backend.family_log_prob(family, arguments, draw) > -math.inf, (
            family,
            draw,
        )


_MOMENTS: dict[str, tuple[float, float]] = {
    "LogitNormal": (0.5677, 0.02),
    # digamma(0.5) - log(2); sd sqrt(trigamma(0.5)) = 2.22 over 4000
    # draws gives a standard error of 0.035, and the tolerance is 4.5 of them.
    "LogGamma": (float(torch.digamma(torch.tensor(0.5))) - math.log(2.0), 0.16),
    # digamma(0.5) - digamma(2); sd 2.36 gives a standard error of 0.037.
    "LogitBeta": (
        float(torch.digamma(torch.tensor(0.5)) - torch.digamma(torch.tensor(2.0))),
        0.17,
    ),
    "TruncatedNormal": (0.5216, 0.03),
    "Gumbel": (0.5 + 2.0 * 0.5772156649, 0.08),
    "Chi2": (3.0, 0.08),
    "InverseGamma": (1.0, 0.05),
    "Weibull": (2.0 * math.gamma(1 + 1 / 1.5), 0.05),
    "Kumaraswamy": (3.0 * math.gamma(1.5) * math.gamma(3.0) / math.gamma(4.5), 0.02),
    "ContinuousBernoulli": (
        0.3 / (2 * 0.3 - 1) + 1 / (2 * math.atanh(1 - 2 * 0.3)),
        0.02,
    ),
    "FisherSnedecor": (6.0 / 4.0, 0.08),
    "NegativeBinomial": (5.0 * 0.4 / 0.6, 0.15),
    "BetaBinomial": (10 * 2.0 / 5.0, 0.12),
    "Logistic": (0.5, 0.15),
    "HalfStudentT": (
        2.0 * 2.0 * math.sqrt(4.0 / math.pi) * math.gamma(2.5) / math.gamma(2.0) / 3.0,
        0.15,
    ),
    "MixtureNormal": (0.3 * 0.0 + 0.7 * 2.0, 0.06),
    "Mixture": (1.4, 0.06),
}


@pytest.mark.parametrize("family", sorted(_MOMENTS))
def test_reference_sample_means_match_closed_forms(family: str) -> None:
    arguments, _ = CASES[family]
    backend = ReferenceBackend()
    rng = random.Random(11)
    draws = [float(backend.family_sample(family, arguments, rng)) for _ in range(4000)]  # type: ignore[arg-type]
    mean, tolerance = _MOMENTS[family]
    assert sum(draws) / len(draws) == pytest.approx(mean, abs=tolerance)


def test_lkj_samples_are_correlation_factors() -> None:
    backend = ReferenceBackend()
    rng = random.Random(5)
    for _ in range(20):
        factor = backend.family_sample(
            "LKJCholesky", {"concentration": 2.0, "dimension": 3}, rng
        )
        rows = [list(row) for row in factor]  # type: ignore[union-attr]
        for row in rows:
            assert sum(item * item for item in row) == pytest.approx(1.0)
        assert rows[0][1] == 0.0 and rows[0][2] == 0.0 and rows[1][2] == 0.0


def test_a_constructed_lkj_distribution_reads_its_dimension_from_the_type() -> None:
    seed_reference_rng(2)
    distribution = HostLaw(
        family="LKJCholesky",
        arguments={"concentration": 2.0},
        natural=(3, 3),
        ranks={"concentration": 0},
    )
    factor = distribution.sample()
    assert len(factor) == 3  # type: ignore[arg-type]
    assert distribution.log_prob(factor) > -math.inf


def test_an_unregistered_bijector_has_no_entry_to_build_a_host_bijector() -> None:
    """A host bijector carries its entry, which an unregistered name lacks."""
    with pytest.raises(KeyError, match="not a registered bijector"):
        _bijector("Cube")


def test_transformed_refuses_transforms_that_are_not_bijections() -> None:
    backend = ReferenceBackend()
    arguments = {
        "base": HostLaw(family="Normal", arguments={"loc": 0.0, "scale": 1.0}),
        "transforms": "exp",
    }
    with pytest.raises(Exception, match="bijection or a chain"):
        backend.family_log_prob("Transformed", arguments, 0.5)
