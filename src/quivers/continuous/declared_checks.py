"""Consistency checks generated from a declared distribution family.

A ``distribution`` declaration states a family twice over: its density and
its sampler, and optionally its tails, quantile and moments. Nothing forces
these statements to agree, so
[`check_declared_family`][quivers.continuous.declared_checks.check_declared_family]
tests them against one another at given parameters, with a fixed seed and
pinned thresholds:

* normalization: the density integrates (or a mass sums) to one;
* sampler: the sampler's draws follow the density, by a Kolmogorov-Smirnov
  test against the density's distribution function for a scalar family, and
  by a comparison of the draws' mean with the density's mean otherwise;
* tails: ``exp(log_cdf)`` and ``exp(log_ccdf)`` equal the integrals of the
  density below and above a point;
* quantile: the distribution function at ``quantile(u)`` is ``u``;
* moments: ``mean`` and ``variance`` equal the density's moments.

A scalar continuous family is integrated by Gauss-Legendre quadrature after
a change of variables onto a bounded interval; a scalar discrete family is
summed outward from its draws until the mass left is negligible; a family
with vector values is integrated by importance sampling from a Gaussian
fitted to its draws, so its checks carry Monte Carlo error bounds.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import didactic.api as dx
import numpy as np
import torch
from scipy.special import roots_legendre

from quivers.continuous.declared_laws import (
    DeclaredLawFactory,
    DeclaredTorchDistribution,
)
from quivers.qiec.module import QiecModule

QUADRATURE_TOLERANCE = 1e-6
"""The largest quadrature error a check admits."""

KS_ALPHA = 1e-3
"""The level of the Kolmogorov-Smirnov test of the sampler."""

MONTE_CARLO_Z = 5.0
"""Standard errors a Monte Carlo estimate may lie from its target."""

_CONTINUOUS = frozenset({"real", "positive", "unit_interval"})
_DISCRETE = frozenset({"integer", "nonnegative_integer", "boolean"})


class FamilyCheck(dx.Model):
    """One consistency check of a declared family.

    Parameters
    ----------
    name : str
        What is checked, such as ``normalization`` or ``log_cdf``.
    statistic : float
        The discrepancy the check measured.
    threshold : float
        The largest discrepancy it admits.
    detail : str
        What the statistic compares.
    """

    name: str
    statistic: float
    threshold: float
    detail: str

    @property
    def passed(self) -> bool:
        """Whether the discrepancy is within the threshold.

        Returns
        -------
        bool
            ``statistic <= threshold``.
        """
        return self.statistic <= self.threshold


class DeclaredFamilyCheckError(AssertionError):
    """A declared family failed a consistency check."""


class FamilyCheckReport(dx.Model):
    """Every consistency check of a declared family at one parameter point.

    Parameters
    ----------
    family : str
        The family.
    checks : tuple[FamilyCheck, ...]
        The checks made.
    """

    family: str
    checks: tuple[FamilyCheck, ...]

    @property
    def passed(self) -> bool:
        """Whether every check passed.

        Returns
        -------
        bool
            The conjunction of the checks.
        """
        return all(check.passed for check in self.checks)

    def check(self, name: str) -> FamilyCheck:
        """The check of one name.

        Parameters
        ----------
        name : str
            The check's name.

        Returns
        -------
        FamilyCheck
            The check.

        Raises
        ------
        KeyError
            If no check of that name was made.
        """
        for check in self.checks:
            if check.name == name:
                return check
        raise KeyError(name)

    def raise_for_failures(self) -> None:
        """Raise if any check failed.

        Raises
        ------
        DeclaredFamilyCheckError
            Naming every failed check, its statistic and its threshold.
        """
        failed = [check for check in self.checks if not check.passed]
        if failed:
            lines = "; ".join(
                f"{check.name}: {check.detail} = {check.statistic:.3g} "
                f"exceeds {check.threshold:.3g}"
                for check in failed
            )
            raise DeclaredFamilyCheckError(
                f"distribution {self.family!r} is inconsistent: {lines}"
            )


def check_declared_family(
    module: QiecModule,
    name: str,
    arguments: Mapping[str, float | torch.Tensor],
    *,
    event_shape: tuple[int, ...] = (),
    draws: int = 4000,
    seed: int = 0,
    nodes: int = 4096,
) -> FamilyCheckReport:
    """Check a declared family's members against one another.

    Parameters
    ----------
    module : QiecModule
        The checked module declaring the family.
    name : str
        The family.
    arguments : Mapping[str, float or torch.Tensor]
        One point of its parameters.
    event_shape : tuple[int, ...]
        The extents of one value.
    draws : int
        How many draws the sampler checks use.
    seed : int
        The seed of the draws.
    nodes : int
        Gauss-Legendre nodes of a scalar continuous family's quadrature.

    Returns
    -------
    FamilyCheckReport
        Every check the declaration's members allow.

    Raises
    ------
    KeyError
        If the module declares no family of that name.
    ValueError
        If the family has vector values on a support other than the reals,
        which a Gaussian proposal cannot cover.
    """
    family = next(
        (item for item in module.declared_families if item.name == name), None
    )
    if family is None:
        raise KeyError(f"the module declares no distribution {name!r}")
    law = DeclaredLawFactory(module, family).at_event(
        {
            key: torch.as_tensor(value, dtype=torch.float64)
            for key, value in arguments.items()
        },
        event_shape,
    )
    torch.manual_seed(seed)
    sample = law.sample(torch.Size((draws,))).double()
    if event_shape:
        if family.contract.support != "real":
            raise ValueError(
                f"distribution {name!r} has vector values on the support "
                f"{family.contract.support!r}; its checks integrate by a "
                "Gaussian proposal, which covers only real vectors"
            )
        checks = _vector_checks(law, sample, seed)
    elif family.contract.support in _DISCRETE:
        checks = _discrete_checks(law, sample, family.contract.support)
    elif family.contract.support in _CONTINUOUS:
        checks = _continuous_checks(law, sample, family.contract.support, nodes)
    else:
        raise ValueError(
            f"distribution {name!r} has the support {family.contract.support!r}, "
            "which no check integrates over"
        )
    return FamilyCheckReport(family=name, checks=tuple(checks))


def _ks_threshold(count: int) -> float:
    """The Kolmogorov-Smirnov critical value at ``KS_ALPHA``.

    Parameters
    ----------
    count : int
        Draws.

    Returns
    -------
    float
        ``sqrt(-log(alpha / 2) / 2) / sqrt(count)``.
    """
    return math.sqrt(-0.5 * math.log(KS_ALPHA / 2.0)) / math.sqrt(count)


def _change_of_variables(support: str, nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Quadrature points and weights over a continuous support.

    Parameters
    ----------
    support : str
        ``real``, ``positive`` or ``unit_interval``.
    nodes : int
        Gauss-Legendre nodes.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Points in the support, ascending, and their weights including the
        Jacobian of the change of variables.
    """
    t, w = roots_legendre(nodes)
    if support == "real":
        # x = t / (1 - t^2) maps (-1, 1) onto the reals.
        x = t / (1.0 - t * t)
        jacobian = (1.0 + t * t) / (1.0 - t * t) ** 2
    elif support == "positive":
        # u = (t + 1) / 2 in (0, 1), x = u / (1 - u).
        u = 0.5 * (t + 1.0)
        x = u / (1.0 - u)
        jacobian = 0.5 / (1.0 - u) ** 2
    else:
        x = 0.5 * (t + 1.0)
        jacobian = np.full_like(t, 0.5)
    return x, w * jacobian


TAIL_NODES = 512
"""Gauss-Legendre nodes of each integral below a point."""


def _integral_below(
    law: DeclaredTorchDistribution, support: str, points: np.ndarray
) -> np.ndarray:
    """The density's integral below each point.

    Each integral has its own Gauss-Legendre rule: over ``(-inf, p]`` by
    ``x = p - u / (1 - u)`` on the reals, and linearly over ``(0, p]`` on
    the positive reals and the unit interval.

    Parameters
    ----------
    law : DeclaredTorchDistribution
        The law.
    support : str
        Its support.
    points : numpy.ndarray
        The upper limits.

    Returns
    -------
    numpy.ndarray
        One integral per point.
    """
    t, w = roots_legendre(TAIL_NODES)
    u = 0.5 * (t + 1.0)
    rows = []
    for point in points:
        if support == "real":
            x = point - u / (1.0 - u)
            jacobian = 0.5 / (1.0 - u) ** 2
        else:
            x = u * point
            jacobian = np.full_like(u, 0.5 * point)
        rows.append((x, w * jacobian))
    abscissae = np.stack([x for x, _ in rows])
    density = law.log_prob(torch.as_tensor(abscissae)).detach().exp().numpy()
    return np.array(
        [float((density[i] * weights).sum()) for i, (_, weights) in enumerate(rows)]
    )


def _continuous_checks(
    law: DeclaredTorchDistribution, sample: torch.Tensor, support: str, nodes: int
) -> list[FamilyCheck]:
    """The checks of a scalar continuous family, by quadrature.

    Parameters
    ----------
    law : DeclaredTorchDistribution
        The law.
    sample : torch.Tensor
        Its draws.
    support : str
        Its support.
    nodes : int
        Quadrature nodes.

    Returns
    -------
    list[FamilyCheck]
        The checks.
    """
    x, weights = _change_of_variables(support, nodes)
    density = law.log_prob(torch.as_tensor(x)).detach().exp().numpy()
    mass = density * weights
    cumulative = np.cumsum(mass)
    checks = [
        FamilyCheck(
            name="normalization",
            statistic=abs(float(mass.sum()) - 1.0),
            threshold=QUADRATURE_TOLERANCE,
            detail="|integral of the density - 1|",
        )
    ]
    ordered = np.sort(sample.numpy())
    model_cdf = np.interp(ordered, x, cumulative - 0.5 * mass)
    count = ordered.size
    upper = np.arange(1, count + 1) / count
    lower = np.arange(0, count) / count
    ks = float(max(np.max(upper - model_cdf), np.max(model_cdf - lower)))
    checks.append(
        FamilyCheck(
            name="sampler",
            statistic=ks,
            threshold=_ks_threshold(count),
            detail="Kolmogorov-Smirnov distance of the draws from the density",
        )
    )
    points = np.quantile(ordered, [0.05, 0.25, 0.5, 0.75, 0.95])
    below = (
        _integral_below(law, support, points)
        if law.has_member("log_cdf") or law.has_member("log_ccdf")
        else np.zeros_like(points)
    )
    tensor_points = torch.as_tensor(points)
    if law.has_member("log_cdf"):
        declared = law.log_cdf(tensor_points).detach().exp().numpy()
        checks.append(
            FamilyCheck(
                name="log_cdf",
                statistic=float(np.max(np.abs(declared - below))),
                threshold=QUADRATURE_TOLERANCE * 10.0,
                detail="|exp(log_cdf(x)) - integral of the density below x|",
            )
        )
    if law.has_member("log_ccdf"):
        declared = law.log_ccdf(tensor_points).detach().exp().numpy()
        checks.append(
            FamilyCheck(
                name="log_ccdf",
                statistic=float(np.max(np.abs(declared - (1.0 - below)))),
                threshold=QUADRATURE_TOLERANCE * 10.0,
                detail="|exp(log_ccdf(x)) - integral of the density above x|",
            )
        )
    if law.has_member("quantile"):
        levels = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
        quantiles = law.icdf(torch.as_tensor(levels)).detach().numpy()
        reached = _integral_below(law, support, quantiles)
        checks.append(
            FamilyCheck(
                name="quantile",
                statistic=float(np.max(np.abs(reached - levels))),
                threshold=QUADRATURE_TOLERANCE * 10.0,
                detail="|integral of the density below quantile(u) - u|",
            )
        )
    mean = float((mass * x).sum())
    variance = float((mass * (x - mean) ** 2).sum())
    checks.extend(_moment_checks(law, mean, variance))
    return checks


def _discrete_checks(
    law: DeclaredTorchDistribution, sample: torch.Tensor, support: str
) -> list[FamilyCheck]:
    """The checks of a scalar discrete family, by summation.

    Parameters
    ----------
    law : DeclaredTorchDistribution
        The law.
    sample : torch.Tensor
        Its draws.
    support : str
        Its support.

    Returns
    -------
    list[FamilyCheck]
        The checks.
    """
    floor = 0 if support in {"nonnegative_integer", "boolean"} else None
    ceiling = 1 if support == "boolean" else None
    low = int(sample.min())
    high = int(sample.max())

    def mass_at(point: int) -> float:
        return float(law.log_prob(torch.tensor(float(point))).detach().exp())

    while (floor is None or low > floor) and mass_at(low - 1) > 1e-14:
        low -= 1
    while (ceiling is None or high < ceiling) and mass_at(high + 1) > 1e-14:
        high += 1
    if floor is not None:
        low = max(low - 1, floor)
    else:
        low -= 1
    high = high + 1 if ceiling is None else min(high + 1, ceiling)
    points = np.arange(low, high + 1)
    mass = (
        law.log_prob(torch.as_tensor(points, dtype=torch.float64))
        .detach()
        .exp()
        .numpy()
    )
    cumulative = np.cumsum(mass)
    checks = [
        FamilyCheck(
            name="normalization",
            statistic=abs(float(mass.sum()) - 1.0),
            threshold=QUADRATURE_TOLERANCE,
            detail="|sum of the mass - 1|",
        )
    ]
    values = sample.numpy()
    empirical = np.array([float((values <= point).mean()) for point in points])
    checks.append(
        FamilyCheck(
            name="sampler",
            statistic=float(np.max(np.abs(empirical - cumulative))),
            threshold=_ks_threshold(values.size),
            detail="Kolmogorov-Smirnov distance of the draws from the mass",
        )
    )
    probes = np.unique(np.quantile(values, [0.05, 0.25, 0.5, 0.75, 0.95]).round())
    below = np.array([float(mass[points <= point].sum()) for point in probes])
    tensor_points = torch.as_tensor(probes, dtype=torch.float64)
    if law.has_member("log_cdf"):
        declared = law.log_cdf(tensor_points).detach().exp().numpy()
        checks.append(
            FamilyCheck(
                name="log_cdf",
                statistic=float(np.max(np.abs(declared - below))),
                threshold=QUADRATURE_TOLERANCE,
                detail="|exp(log_cdf(k)) - mass at or below k|",
            )
        )
    if law.has_member("log_ccdf"):
        declared = law.log_ccdf(tensor_points).detach().exp().numpy()
        checks.append(
            FamilyCheck(
                name="log_ccdf",
                statistic=float(np.max(np.abs(declared - (1.0 - below)))),
                threshold=QUADRATURE_TOLERANCE,
                detail="|exp(log_ccdf(k)) - mass above k|",
            )
        )
    if law.has_member("quantile"):
        levels = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
        quantiles = law.icdf(torch.as_tensor(levels)).detach().numpy()
        expected = np.array(
            [
                float(points[np.searchsorted(cumulative, level - 1e-12)])
                for level in levels
            ]
        )
        checks.append(
            FamilyCheck(
                name="quantile",
                statistic=float(np.max(np.abs(quantiles - expected))),
                threshold=0.0,
                detail="|quantile(u) - least k whose mass at or below is u|",
            )
        )
    mean = float((mass * points).sum())
    variance = float((mass * (points - mean) ** 2).sum())
    checks.extend(_moment_checks(law, mean, variance))
    return checks


def _moment_checks(
    law: DeclaredTorchDistribution, mean: float, variance: float
) -> list[FamilyCheck]:
    """Compare declared scalar moments with the density's.

    Parameters
    ----------
    law : DeclaredTorchDistribution
        The law.
    mean : float
        The density's mean.
    variance : float
        The density's variance.

    Returns
    -------
    list[FamilyCheck]
        One check per declared moment.
    """
    checks: list[FamilyCheck] = []
    scale = max(1.0, abs(mean), math.sqrt(variance))
    if law.has_member("mean"):
        checks.append(
            FamilyCheck(
                name="mean",
                statistic=abs(float(law.mean) - mean) / scale,
                threshold=QUADRATURE_TOLERANCE * 10.0,
                detail="|declared mean - density mean| / scale",
            )
        )
    if law.has_member("variance"):
        checks.append(
            FamilyCheck(
                name="variance",
                statistic=abs(float(law.variance) - variance) / max(1.0, variance),
                threshold=QUADRATURE_TOLERANCE * 10.0,
                detail="|declared variance - density variance| / scale",
            )
        )
    return checks


def _vector_checks(
    law: DeclaredTorchDistribution, sample: torch.Tensor, seed: int
) -> list[FamilyCheck]:
    """The checks of a family with vector values, by importance sampling.

    A Gaussian fitted to the sampler's draws, its covariance inflated by
    ``1.5 ** 2``, proposes points; the normalizing constant and the mean
    under the density are estimated with their standard errors.

    Parameters
    ----------
    law : DeclaredTorchDistribution
        The law.
    sample : torch.Tensor
        Its draws, shaped ``(draws, *event)``.
    seed : int
        The seed of the proposal.

    Returns
    -------
    list[FamilyCheck]
        The checks.
    """
    event = tuple(law.event_shape)
    flat = sample.reshape(sample.shape[0], -1)
    count, width = flat.shape
    centre = flat.mean(0)
    covariance = torch.cov(flat.T).reshape(width, width) * 2.25
    covariance = covariance + 1e-9 * torch.eye(width, dtype=flat.dtype)
    proposal = torch.distributions.MultivariateNormal(centre, covariance)
    generator = torch.Generator().manual_seed(seed + 1)
    noise = torch.randn((count, width), generator=generator, dtype=flat.dtype)
    points = centre + noise @ torch.linalg.cholesky(covariance).T
    log_weights = law.log_prob(
        points.reshape(count, *event)
    ).detach() - proposal.log_prob(points)
    weights = log_weights.exp()
    normalizer = float(weights.mean())
    error = float(weights.std()) / math.sqrt(count)
    checks = [
        FamilyCheck(
            name="normalization",
            statistic=abs(normalizer - 1.0),
            threshold=MONTE_CARLO_Z * error + QUADRATURE_TOLERANCE,
            detail="|importance-sampled integral of the density - 1|",
        )
    ]
    weighted_mean = (weights[:, None] * points).sum(0) / weights.sum()
    sample_error = flat.std(0) / math.sqrt(count)
    gaps = (centre - weighted_mean).abs() / (sample_error * math.sqrt(2.0))
    checks.append(
        FamilyCheck(
            name="sampler",
            statistic=float(gaps.max()),
            threshold=MONTE_CARLO_Z,
            detail="largest standardized gap between the draws' mean and "
            "the density's mean",
        )
    )
    if law.has_member("mean"):
        declared = law.mean.reshape(-1)
        checks.append(
            FamilyCheck(
                name="mean",
                statistic=float(((declared - centre).abs() / sample_error).max()),
                threshold=MONTE_CARLO_Z,
                detail="largest standardized gap between the declared mean "
                "and the draws' mean",
            )
        )
    return checks


__all__ = [
    "DeclaredFamilyCheckError",
    "FamilyCheck",
    "FamilyCheckReport",
    "check_declared_family",
]
