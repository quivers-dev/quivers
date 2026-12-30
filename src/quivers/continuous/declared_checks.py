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

A ``bijector`` declaration states a map, its inverse and its log absolute
Jacobian determinant;
[`check_declared_bijector`][quivers.continuous.declared_checks.check_declared_bijector]
tests both round trips, the declared codomain, and the determinant against
the Jacobian automatic differentiation computes from the map.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Literal

import didactic.api as dx
import numpy as np
import torch
from torch.distributions import transform_to

from quivers.continuous.declared_laws import (
    DeclaredLawFactory,
    DeclaredTorchDistribution,
    support_constraint,
)
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.declared_bijectors import DeclaredBijection
from quivers.qiec.evaluator import RuntimeRecord
from quivers.qiec.host_values import typed_host_value
from quivers.qiec.module import QiecModule, declaration_registry
from quivers.qiec.numbers import NumberDomain
from quivers.qiec.substitution import StaticSubstitution, substitute_type
from quivers.qiec.kinds import NAT
from quivers.qiec.types import IndexLiteral, RecordType
from quivers.qiec.types import BOOL, INT, REAL, TypeExpr, render_static
from quivers.special import gauss_legendre

QUADRATURE_TOLERANCE = 1e-6
"""The largest quadrature error a check admits."""

KS_ALPHA = 1e-3
"""The level of the Kolmogorov-Smirnov test of the sampler."""

MONTE_CARLO_Z = 5.0
"""Standard errors a Monte Carlo estimate may lie from its target."""

_CONTINUOUS = frozenset({"real", "positive", "extended_positive", "unit_interval"})
_DISCRETE = frozenset({"integer", "nonnegative_integer", "boolean"})


class DeclarationCheck(dx.Model):
    """One consistency check of a declared family or bijector.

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


class DeclarationCheckError(AssertionError):
    """A declared family or bijector failed a consistency check."""


class DeclarationCheckReport(dx.Model):
    """Every consistency check of a declaration at one parameter point.

    Parameters
    ----------
    kind : str
        ``distribution`` or ``bijector``.
    name : str
        The declaration's name.
    checks : tuple[DeclarationCheck, ...]
        The checks made.
    """

    kind: Literal["distribution", "bijector"]
    name: str
    checks: tuple[DeclarationCheck, ...]

    @property
    def passed(self) -> bool:
        """Whether every check passed.

        Returns
        -------
        bool
            The conjunction of the checks.
        """
        return all(check.passed for check in self.checks)

    def check(self, name: str) -> DeclarationCheck:
        """The check of one name.

        Parameters
        ----------
        name : str
            The check's name.

        Returns
        -------
        DeclarationCheck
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
        DeclarationCheckError
            Naming every failed check, its statistic and its threshold.
        """
        failed = [check for check in self.checks if not check.passed]
        if failed:
            lines = "; ".join(
                f"{check.name}: {check.detail} = {check.statistic:.3g} "
                f"exceeds {check.threshold:.3g}"
                for check in failed
            )
            raise DeclarationCheckError(
                f"{self.kind} {self.name!r} is inconsistent: {lines}"
            )


def _declared_arguments(
    owner: str,
    names: tuple[str, ...],
    types: tuple[TypeExpr, ...],
    arguments: Mapping[str, float | torch.Tensor],
) -> dict[str, torch.Tensor]:
    """A declaration's arguments as tensors of their declared element types.

    Parameters
    ----------
    owner : str
        The declaration, for the diagnostic.
    names : tuple[str, ...]
        Its parameters' names.
    types : tuple[TypeExpr, ...]
        Its parameters' types, in the same order.
    arguments : Mapping[str, float or torch.Tensor]
        The arguments by parameter name.

    Returns
    -------
    dict[str, torch.Tensor]
        Each argument: ``float64`` for a real parameter, ``int64`` for an
        integer one, and ``bool`` for a Boolean one.

    Raises
    ------
    ValueError
        If the arguments are not exactly the parameters, or one holds a
        number its parameter's element type does not.
    """
    if set(arguments) != set(names):
        raise ValueError(
            f"{owner!r} takes the parameters {', '.join(names)}, not "
            f"{', '.join(arguments)}"
        )
    dtypes = {REAL: torch.float64, INT: torch.int64, BOOL: torch.bool}
    typed: dict[str, torch.Tensor] = {}
    for name, type_ in zip(names, types, strict=True):
        shape = tensor_shape(type_)
        element = type_ if shape is None else shape[0]
        given = torch.as_tensor(arguments[name])
        if element == REAL and not isinstance(arguments[name], torch.Tensor):
            given = torch.as_tensor(arguments[name], dtype=torch.float64)
        converted = given.to(dtypes[element])
        if element != REAL and not bool((converted == given).all()):
            raise ValueError(
                f"parameter {name!r} of {owner!r} is declared "
                f"{render_static(type_)}, which {arguments[name]} does not inhabit"
            )
        typed[name] = converted
    return typed


def check_declared_family(
    module: QiecModule,
    name: str,
    arguments: Mapping[str, float | torch.Tensor | Mapping[str, object]],
    *,
    event_shape: tuple[int, ...] = (),
    static_arguments: tuple[int, ...] = (),
    draws: int = 4000,
    seed: int = 0,
    nodes: int = 4096,
) -> DeclarationCheckReport:
    """Check a declared family's members against one another.

    Parameters
    ----------
    module : QiecModule
        The checked module declaring the family.
    name : str
        The family.
    arguments : Mapping[str, float or torch.Tensor or Mapping]
        One point of its parameters. Pass a record as a mapping from
        field names to values of the declared types.
    event_shape : tuple[int, ...]
        The extents of one value.
    static_arguments : tuple[int, ...]
        One size per static binder of the declaration, in order, or none
        when the arguments and value fix them.
    draws : int
        How many draws the sampler checks use.
    seed : int
        The seed of the draws.
    nodes : int
        Gauss-Legendre nodes of a scalar continuous family's quadrature.

    Returns
    -------
    DeclarationCheckReport
        Every check the declaration's members allow.

    Raises
    ------
    KeyError
        If the module declares no family of that name.
    ValueError
        If the arguments are not exactly the parameters or one does not
        inhabit its declared type, a static binder is given no size or
        two, or the family has vector values on a
        support other than the reals, which a Gaussian proposal cannot
        cover, or vector values and no sampler to fit the proposal to, or
        discrete values, no sampler, and no mass within `SEARCH_RADIUS` of
        where the summation starts.
    """
    family = next(
        (item for item in module.declared_families if item.name == name), None
    )
    if family is None:
        raise KeyError(f"the module declares no distribution {name!r}")
    names = family.contract.parameter_names
    if set(arguments) != set(names):
        raise ValueError(
            f"{name!r} takes the parameters {', '.join(names)}, not {', '.join(arguments)}"
        )
    typed: dict[str, torch.Tensor | RuntimeRecord] = {}
    for key, declared in zip(names, family.parameter_types, strict=True):
        argument = arguments[key]
        if isinstance(declared, RecordType):
            sizes = family.contract.effective_shape_signature.written_indices(
                tuple(IndexLiteral(value=n, sort=NAT) for n in static_arguments)
            )
            type_ = substitute_type(
                declared,
                StaticSubstitution(types=(), indices=tuple(sizes.items()), effects=()),
            )
            record = typed_host_value(
                declaration_registry(module),
                type_,
                argument,
                f"$.{key}",
                NumberDomain(),
            )
            assert isinstance(record, RuntimeRecord)
            typed[key] = record
        else:
            if isinstance(argument, Mapping):
                raise ValueError(
                    f"parameter {key!r} of {name!r} does not take a record"
                )
            typed.update(
                _declared_arguments(name, (key,), (declared,), {key: argument})
            )
    law = DeclaredLawFactory(module, family).at_event(
        typed, event_shape, static_arguments
    )
    sample: torch.Tensor | None = None
    if law.has_member("sample"):
        torch.manual_seed(seed)
        sample = law.sample(torch.Size((draws,))).double()
    if event_shape:
        if sample is None:
            raise ValueError(
                f"distribution {name!r} has vector values and declares no "
                "sampler; its checks integrate by a Gaussian proposal fitted to "
                "draws"
            )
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
    return DeclarationCheckReport(kind="distribution", name=name, checks=tuple(checks))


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
    t, w = (rule.numpy() for rule in gauss_legendre(nodes, dtype=torch.float64))
    if support == "real":
        # x = t / (1 - t^2) maps (-1, 1) onto the reals.
        x = t / (1.0 - t * t)
        jacobian = (1.0 + t * t) / (1.0 - t * t) ** 2
    elif support in {"positive", "extended_positive"}:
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
    t, w = (rule.numpy() for rule in gauss_legendre(TAIL_NODES, dtype=torch.float64))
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
    law: DeclaredTorchDistribution,
    sample: torch.Tensor | None,
    support: str,
    nodes: int,
) -> list[DeclarationCheck]:
    """The checks of a scalar continuous family, by quadrature.

    Parameters
    ----------
    law : DeclaredTorchDistribution
        The law.
    sample : torch.Tensor or None
        Its draws, or ``None`` for a family that declares no sampler, whose
        tails are probed at the density's own quantiles.
    support : str
        Its support.
    nodes : int
        Quadrature nodes.

    Returns
    -------
    list[DeclarationCheck]
        The checks.
    """
    x, weights = _change_of_variables(support, nodes)
    density = law.log_prob(torch.as_tensor(x)).detach().exp().numpy()
    mass = density * weights
    cumulative = np.cumsum(mass)
    extended = support == "extended_positive"
    atom = 0.0
    if extended:
        infinity = torch.tensor(torch.inf, dtype=torch.float64)
        atom = float(law.log_ccdf(infinity).detach().exp())
    finite_mass = float(mass.sum())
    checks = [
        DeclarationCheck(
            name="normalization",
            statistic=abs(finite_mass + atom - 1.0),
            threshold=QUADRATURE_TOLERANCE,
            detail="|finite mass + atom - 1|"
            if extended
            else "|integral of the density - 1|",
        )
    ]
    probes = [0.05, 0.25, 0.5, 0.75, 0.95]
    if sample is None or extended:
        levels = np.array(probes) * (finite_mass if extended else 1.0)
        points = (
            np.interp(levels, cumulative - 0.5 * mass, x)
            if finite_mass
            else np.ones_like(levels)
        )
    else:
        points = np.quantile(sample.numpy(), probes)
    if sample is not None:
        ordered = np.sort(sample.numpy())
        count = ordered.size
        # The empirical CDF jumps at infinity. Compare its left limit and
        # use the original denominator for the finite order statistics.
        invalid = extended and bool(np.any(np.isnan(ordered) | (ordered <= 0)))
        if extended:
            ordered = ordered[np.isfinite(ordered)]
        model_cdf = np.interp(ordered, x, cumulative - 0.5 * mass)
        upper = np.arange(1, ordered.size + 1) / count
        lower = np.arange(0, ordered.size) / count
        ks = float(
            max(
                np.max(upper - model_cdf, initial=0.0),
                np.max(model_cdf - lower, initial=0.0),
            )
        )
        if extended:
            ks = max(ks, abs(1.0 - ordered.size / count - atom), float(invalid))
        checks.append(
            DeclarationCheck(
                name="sampler",
                statistic=ks,
                threshold=_ks_threshold(count),
                detail="Kolmogorov-Smirnov distance of the draws from the density",
            )
        )
    below = (
        _integral_below(law, support, points)
        if law.has_member("log_cdf") or law.has_member("log_ccdf")
        else np.zeros_like(points)
    )
    if extended:
        points = np.append(points, np.inf)
        below = np.append(below, finite_mass)
    tensor_points = torch.as_tensor(points)
    if law.has_member("log_cdf"):
        declared = law.log_cdf(tensor_points).detach().exp().numpy()
        checks.append(
            DeclarationCheck(
                name="log_cdf",
                statistic=float(np.max(np.abs(declared - below))),
                threshold=QUADRATURE_TOLERANCE * 10.0,
                detail="|exp(log_cdf(x)) - integral of the density below x|",
            )
        )
    if law.has_member("log_ccdf"):
        declared = law.log_ccdf(tensor_points).detach().exp().numpy()
        checks.append(
            DeclarationCheck(
                name="log_ccdf",
                statistic=float(np.max(np.abs(declared - (1.0 - below)))),
                threshold=QUADRATURE_TOLERANCE * 10.0,
                detail="|exp(log_ccdf(x)) - integral of the density above x|",
            )
        )
    if law.has_member("quantile"):
        levels = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
        quantiles = law.icdf(torch.as_tensor(levels)).detach().numpy()
        if extended:
            at_atom = levels > finite_mass + QUADRATURE_TOLERANCE
            reached = np.where(np.isposinf(quantiles) & at_atom, levels, np.inf)
            finite = ~at_atom & np.isfinite(quantiles)
            if np.any(finite):
                reached[finite] = _integral_below(law, support, quantiles[finite])
        else:
            reached = _integral_below(law, support, quantiles)
        checks.append(
            DeclarationCheck(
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


NEGLIGIBLE_MASS = 1e-14
"""The mass below which a summation takes a block of integers to be empty."""

SUMMATION_BLOCK = 64
"""How many consecutive integers a summation adds, or finds empty, at a time."""

SEARCH_RADIUS = 4096
"""How far from its start a summation without draws looks for mass."""


def _summation_range(
    law: DeclaredTorchDistribution,
    sample: torch.Tensor | None,
    floor: int | None,
    ceiling: int | None,
) -> np.ndarray:
    """The integers that hold a discrete family's mass.

    The range starts from the draws, or without a sampler from the integer
    nearest the declared mean (or zero) in a block with mass, and grows by
    blocks at each end until a block there is empty. A gap in the support
    shorter than a block thus does not end it.

    Parameters
    ----------
    law : DeclaredTorchDistribution
        The law.
    sample : torch.Tensor or None
        Its draws, or ``None`` for a family that declares no sampler.
    floor : int or None
        The support's least integer, or ``None`` when it has none.
    ceiling : int or None
        The support's greatest integer, or ``None`` when it has none.

    Returns
    -------
    numpy.ndarray
        Consecutive integers of the support, ascending.

    Raises
    ------
    ValueError
        If there are no draws and no mass within `SEARCH_RADIUS` of the
        start.
    """

    def block(low: int, high: int) -> tuple[int, int] | None:
        low = low if floor is None else max(low, floor)
        high = high if ceiling is None else min(high, ceiling)
        return None if low > high else (low, high)

    def holds_mass(span: tuple[int, int] | None) -> bool:
        if span is None:
            return False
        points = torch.arange(span[0], span[1] + 1, dtype=torch.float64)
        return float(law.log_prob(points).detach().exp().sum()) > NEGLIGIBLE_MASS

    if sample is not None:
        low, high = int(sample.min()), int(sample.max())
    else:
        start = round(float(law.mean)) if law.has_member("mean") else 0
        for distance in range(0, SEARCH_RADIUS, SUMMATION_BLOCK):
            end = distance + SUMMATION_BLOCK - 1
            found = [
                span
                for span in (
                    block(start + distance, start + end),
                    block(start - end, start - distance),
                )
                if holds_mass(span) and span is not None
            ]
            if found:
                low = min(span[0] for span in found)
                high = max(span[1] for span in found)
                break
        else:
            raise ValueError(
                f"no integer within {SEARCH_RADIUS} of {start} has mass, and "
                "without a sampler the summation has no draws to start from; "
                "declare a sampler or a mean"
            )
    while holds_mass(below := block(low - SUMMATION_BLOCK, low - 1)):
        assert below is not None
        low = below[0]
    while holds_mass(above := block(high + 1, high + SUMMATION_BLOCK)):
        assert above is not None
        high = above[1]
    return np.arange(low, high + 1)


def _discrete_checks(
    law: DeclaredTorchDistribution, sample: torch.Tensor | None, support: str
) -> list[DeclarationCheck]:
    """The checks of a scalar discrete family, by summation.

    Parameters
    ----------
    law : DeclaredTorchDistribution
        The law.
    sample : torch.Tensor or None
        Its draws, or ``None`` for a family that declares no sampler.
    support : str
        Its support.

    Returns
    -------
    list[DeclarationCheck]
        The checks.

    Raises
    ------
    ValueError
        If the family declares no sampler and no mass is found near the
        point the summation starts from.
    """
    floor = 0 if support in {"nonnegative_integer", "boolean"} else None
    ceiling = 1 if support == "boolean" else None
    points = _summation_range(law, sample, floor, ceiling)
    mass = (
        law.log_prob(torch.as_tensor(points, dtype=torch.float64))
        .detach()
        .exp()
        .numpy()
    )
    cumulative = np.cumsum(mass)
    checks = [
        DeclarationCheck(
            name="normalization",
            statistic=abs(float(mass.sum()) - 1.0),
            threshold=QUADRATURE_TOLERANCE,
            detail="|sum of the mass - 1|",
        )
    ]
    levels = [0.05, 0.25, 0.5, 0.75, 0.95]
    last = points.size - 1

    def reaching(level: float) -> float:
        # A mass that falls short of a level reaches it nowhere, which the
        # normalization reports; the last point stands for it here.
        return float(points[min(int(np.searchsorted(cumulative, level)), last)])

    if sample is None:
        probes = np.unique([reaching(level) for level in levels])
    else:
        values = sample.numpy()
        empirical = np.array([float((values <= point).mean()) for point in points])
        checks.append(
            DeclarationCheck(
                name="sampler",
                statistic=float(np.max(np.abs(empirical - cumulative))),
                threshold=_ks_threshold(values.size),
                detail="Kolmogorov-Smirnov distance of the draws from the mass",
            )
        )
        probes = np.unique(np.quantile(values, levels).round())
    below = np.array([float(mass[points <= point].sum()) for point in probes])
    tensor_points = torch.as_tensor(probes, dtype=torch.float64)
    if law.has_member("log_cdf"):
        declared = law.log_cdf(tensor_points).detach().exp().numpy()
        checks.append(
            DeclarationCheck(
                name="log_cdf",
                statistic=float(np.max(np.abs(declared - below))),
                threshold=QUADRATURE_TOLERANCE,
                detail="|exp(log_cdf(k)) - mass at or below k|",
            )
        )
    if law.has_member("log_ccdf"):
        declared = law.log_ccdf(tensor_points).detach().exp().numpy()
        checks.append(
            DeclarationCheck(
                name="log_ccdf",
                statistic=float(np.max(np.abs(declared - (1.0 - below)))),
                threshold=QUADRATURE_TOLERANCE,
                detail="|exp(log_ccdf(k)) - mass above k|",
            )
        )
    if law.has_member("quantile"):
        levels = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
        quantiles = law.icdf(torch.as_tensor(levels)).detach().numpy()
        expected = np.array([reaching(level - 1e-12) for level in levels])
        checks.append(
            DeclarationCheck(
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
) -> list[DeclarationCheck]:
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
    list[DeclarationCheck]
        One check per declared moment.
    """
    checks: list[DeclarationCheck] = []
    scale = max(1.0, abs(mean), math.sqrt(variance))
    if law.has_member("mean"):
        checks.append(
            DeclarationCheck(
                name="mean",
                statistic=abs(float(law.mean) - mean) / scale,
                threshold=QUADRATURE_TOLERANCE * 10.0,
                detail="|declared mean - density mean| / scale",
            )
        )
    if law.has_member("variance"):
        checks.append(
            DeclarationCheck(
                name="variance",
                statistic=abs(float(law.variance) - variance) / max(1.0, variance),
                threshold=QUADRATURE_TOLERANCE * 10.0,
                detail="|declared variance - density variance| / scale",
            )
        )
    return checks


def _vector_checks(
    law: DeclaredTorchDistribution, sample: torch.Tensor, seed: int
) -> list[DeclarationCheck]:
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
    list[DeclarationCheck]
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
        DeclarationCheck(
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
        DeclarationCheck(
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
            DeclarationCheck(
                name="mean",
                statistic=float(((declared - centre).abs() / sample_error).max()),
                threshold=MONTE_CARLO_Z,
                detail="largest standardized gap between the declared mean "
                "and the draws' mean",
            )
        )
    return checks


ROUND_TRIP_TOLERANCE = 1e-9
"""Largest relative gap a round trip through a declared bijector admits."""

JACOBIAN_TOLERANCE = 1e-8
"""Largest relative gap between a declared log absolute Jacobian determinant
and the one automatic differentiation computes."""

JACOBIAN_POINTS = 32
"""How many points the Jacobian check differentiates the forward map at."""


def _points(
    support: str, shape: tuple[int, ...], generator: torch.Generator
) -> torch.Tensor:
    """Points spread over a support, one per leading row.

    Parameters
    ----------
    support : str
        The support.
    shape : tuple[int, ...]
        The count of points, then the extents of one.
    generator : torch.Generator
        The seeded generator.

    Returns
    -------
    torch.Tensor
        Standard normal draws carried onto the support by torch's map onto
        its constraint.
    """
    standard = torch.randn(shape, generator=generator, dtype=torch.float64)
    return transform_to(support_constraint(support))(standard)


def _relative_gap(actual: torch.Tensor, wanted: torch.Tensor) -> float:
    """The largest relative gap between two tensors.

    Parameters
    ----------
    actual, wanted : torch.Tensor
        The tensors, of one shape.

    Returns
    -------
    float
        ``max |actual - wanted| / (1 + |wanted|)``, infinite where either
        is not finite.
    """
    gap = (actual - wanted).abs() / (1.0 + wanted.abs())
    gap = torch.where(torch.isfinite(gap), gap, torch.inf)
    return float(gap.max()) if gap.numel() else 0.0


def _gap_check(
    name: str,
    detail: str,
    threshold: float,
    compute: Callable[[], tuple[torch.Tensor, torch.Tensor]],
) -> DeclarationCheck:
    """A check of the gap between two tensors a bijector's members compute.

    Parameters
    ----------
    name : str
        The check's name.
    detail : str
        What it compares.
    threshold : float
        The largest relative gap it admits.
    compute : Callable[[], tuple[torch.Tensor, torch.Tensor]]
        Runs the members, returning what they give and what it should be.

    Returns
    -------
    DeclarationCheck
        The check; when a member refuses a point it is given, as a member
        does outside its domain, the gap is infinite and the detail names
        the refusal.
    """
    try:
        actual, wanted = compute()
    except ValueError as error:
        return DeclarationCheck(
            name=name,
            statistic=math.inf,
            threshold=threshold,
            detail=f"{detail}, which a member refused ({error})",
        )
    return DeclarationCheck(
        name=name,
        statistic=_relative_gap(actual, wanted),
        threshold=threshold,
        detail=detail,
    )


def check_declared_bijector(
    module: QiecModule,
    name: str,
    arguments: Mapping[str, float | torch.Tensor],
    *,
    domain_shape: tuple[int, ...] = (),
    points: int = 256,
    seed: int = 0,
) -> DeclarationCheckReport:
    """Check a declared bijector's members against one another.

    Points of the domain and of the codomain are drawn over their declared
    supports, and four checks are made:

    * ``round_trip``: ``inverse(forward(x))`` is ``x``;
    * ``inverse_round_trip``: ``forward(inverse(y))`` is ``y``;
    * ``codomain``: ``forward(x)`` lies in the declared codomain, counting
      the points whose image does not;
    * ``log_abs_det_jacobian``: the declared member equals the log absolute
      determinant of the Jacobian automatic differentiation computes from
      ``forward``, over the first coordinates of the image when the
      codomain has more coordinates than the domain.

    Parameters
    ----------
    module : QiecModule
        The checked module declaring the bijector.
    name : str
        The bijector.
    arguments : Mapping[str, float or torch.Tensor]
        One point of its parameters.
    domain_shape : tuple[int, ...]
        The extents of one point of the domain.
    points : int
        How many points the round trips use.
    seed : int
        The seed of the points.

    Returns
    -------
    DeclarationCheckReport
        The four checks.

    Raises
    ------
    KeyError
        If the module declares no bijector of that name.
    ValueError
        If a support has no constraint, or the codomain has fewer
        coordinates than the domain, so no map between them is a
        bijection.
    """
    bijector = next(
        (item for item in module.declared_bijectors if item.name == name), None
    )
    if bijector is None:
        raise KeyError(f"the module declares no bijector {name!r}")
    bijection = DeclaredBijection(
        module,
        bijector,
        _declared_arguments(
            name,
            tuple(parameter.name for parameter in bijector.contract.parameters),
            bijector.parameter_types,
            arguments,
        ),
    )
    codomain_shape = bijection.image_shape(domain_shape)
    inputs = math.prod(domain_shape)
    outputs = math.prod(codomain_shape)
    if outputs < inputs:
        raise ValueError(
            f"bijector {name!r} maps {inputs} coordinates to {outputs}, which "
            "no bijection does"
        )
    generator = torch.Generator().manual_seed(seed)
    contract = bijector.contract
    x = _points(contract.domain, (points, *domain_shape), generator)
    y = _points(contract.codomain, (points, *codomain_shape), generator)
    image = bijection.forward(x)
    outside = ~support_constraint(contract.codomain).check(image)
    if codomain_shape:
        outside = outside.reshape(points, -1).any(dim=-1)

    def jacobians() -> tuple[torch.Tensor, torch.Tensor]:
        declared = bijection.forward_log_det_jacobian(x[:JACOBIAN_POINTS])
        derived: list[torch.Tensor] = []
        for point in x[:JACOBIAN_POINTS]:
            jacobian = torch.autograd.functional.jacobian(bijection.forward, point)
            square = jacobian.reshape(outputs, inputs)[:inputs]
            derived.append(torch.linalg.slogdet(square).logabsdet)
        return declared.reshape(-1), torch.stack(derived)

    return DeclarationCheckReport(
        kind="bijector",
        name=name,
        checks=(
            _gap_check(
                "round_trip",
                "largest relative gap between inverse(forward(x)) and x",
                ROUND_TRIP_TOLERANCE,
                lambda: (bijection.inverse(image), x),
            ),
            _gap_check(
                "inverse_round_trip",
                "largest relative gap between forward(inverse(y)) and y",
                ROUND_TRIP_TOLERANCE,
                lambda: (bijection.forward(bijection.inverse(y)), y),
            ),
            DeclarationCheck(
                name="codomain",
                statistic=float(outside.sum()),
                threshold=0.0,
                detail=f"points whose image lies outside {contract.codomain!r}",
            ),
            _gap_check(
                "log_abs_det_jacobian",
                "largest relative gap between the declared and the "
                "differentiated log absolute Jacobian determinant",
                JACOBIAN_TOLERANCE,
                jacobians,
            ),
        ),
    )


__all__ = [
    "DeclarationCheckError",
    "DeclarationCheck",
    "DeclarationCheckReport",
    "check_declared_bijector",
    "check_declared_family",
]
