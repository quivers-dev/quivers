"""Parameterized distribution families as continuous morphisms.

Each family is a ContinuousMorphism whose codomain is a continuous
space and whose conditional distribution p(y | x) belongs to a
specific parametric family. The parameters are learnable functions
of x:

- For discrete domains (FinSet): parameters are looked up from a table.
- For continuous domains (ContinuousSpace): parameters are produced
  by a small neural network.

This module wraps every reparameterizable distribution in
torch.distributions as a conditional morphism, plus custom
families (TruncatedNormal, MultivariateNormal, etc.).

Architecture
------------
Most per-dimension-independent distributions are built on a shared
generic base ``_IndependentConditional`` that handles the parameter
source, transform, and torch.distributions plumbing. The
``_make_family`` class factory generates named classes from a
specification. Distributions that need special handling
(MultivariateNormal, Dirichlet, TruncatedNormal, etc.) are
implemented as standalone classes.
"""

from __future__ import annotations


import math
from collections.abc import Callable, Sequence
from typing import cast

import torch
import torch.nn.functional as F
import torch.distributions as D
from torch.distributions import constraints as _constraints

from quivers.continuous._closed_densities import (
    distribution_log_density,
    cauchy_log_density,
    chi2_log_density,
    exponential_log_density,
    gamma_log_density,
    gumbel_log_density,
    half_cauchy_log_density,
    half_normal_log_density,
    laplace_log_density,
    log_normal_log_density,
    normal_log_density,
    student_t_log_density,
    uniform_log_density,
)
from quivers.continuous._com_poisson import COMPoisson
from quivers.continuous._bernstein_hazard import BernsteinHazard
from quivers.continuous._gaussian_process import GaussianProcess
from quivers.continuous._extended_beta import ExtendedBeta
from quivers.continuous._cox import CoxPH
from quivers._splines import MSplineBasis
from quivers._spline_design import cox_spline_basis
from quivers.continuous._additive_log_ratio import AdditiveLogRatioNormal
from quivers.continuous._multivariate_student_t import MultivariateStudentT
from quivers.continuous._multinomial import (
    Multinomial,
    DirichletMultinomial,
    _count_parameters,
)
from quivers.continuous._closed_probability import _ValidatedCategorical
from quivers.continuous._discrete_weibull import DiscreteWeibull
from quivers.continuous._low_rank_normal import LowRankMultivariateNormal
from quivers.continuous._von_mises import VonMises
from quivers.continuous._horseshoe import Horseshoe, horseshoe_log_prob
from quivers.continuous._wiener import Wiener
from quivers.continuous._zero_inflated_asymmetric_laplace import (
    ZeroInflatedAsymmetricLaplace,
)
from quivers.continuous._asymmetric_laplace import AsymmetricLaplace
from quivers.continuous._group_laplace import GroupLaplace
from quivers.continuous.gmrf import GaussianMarkov
from quivers.continuous.stationary import ArmaSeries, CovarianceSeries, SarSeries
from quivers.continuous._structured_conditionals import (
    ConditionalArmaSeries,
    ConditionalCovarianceSeries,
    ConditionalGaussianMarkov,
    ConditionalSarSeries,
)
from quivers.continuous._shape_families import (
    ShiftedLogNormal,
    Frechet,
    GeneralizedExtremeValue,
)
from quivers.continuous._skew_normal import SkewNormal
from quivers.continuous._response_time import ExGaussian, InverseGaussian
from quivers.continuous._zero_inflated_count import (
    ZeroInflatedNegativeBinomial,
    ZeroInflatedBinomial,
    ZeroInflatedBetaBinomial,
    HurdleNegativeBinomial,
    BetaBinomial as _BetaBinomial,
)
from quivers.continuous._positive_hurdle import HurdleGamma, HurdleLogNormal

from quivers.continuous._closed_probability import (
    ClosedBernoulli,
    ClosedGeometric,
    ClosedBinomial,
    ClosedNegativeBinomial,
    _check_trial_count_source,
    ClosedPoisson,
)
from quivers.continuous._complex import (
    ComplexNormal,
    ComplexWishart,
    complex_vector,
    hermitian_positive_definite,
)
from quivers.continuous._matrix import InverseWishart, MatrixNormal
from quivers.continuous._ordered import OrderedLogistic
from quivers.continuous._ordinal import _log1mexp
from quivers.continuous._truncated_normal import TruncatedNormal
from quivers.core.objects import SetObject
from quivers.continuous._zip_hurdle import (
    HurdlePoisson,
    MixtureNormal,
    ZeroInflatedPoisson,
    ZeroOneInflatedBeta,
)
from quivers.continuous._lkj import OnionLKJCholesky
from quivers.continuous.log_space import LogGamma, LogitBeta
from quivers.continuous.bijectors import Bijector
from quivers.continuous.family_spec import (
    FamilySpec,
    KernelHead,
    LogDensity,
    ParamSpec,
    register_family as _register_family,
)
from quivers.continuous.supports import stated_support
from quivers.continuous.param_transforms import resolve_transform
from quivers.continuous.spaces import (
    CholeskyFactor,
    ContinuousSpace,
    Euclidean,
)
from quivers.continuous.morphisms import (
    AnySpace,
    ContinuousMorphism,
    _event_size,
    dimension_probe,
)
from quivers.continuous.param_source import ParamSource, _make_source
from quivers.core._util import EPS


def _lower_bounded(bound: float) -> Callable:
    """Create a transform that ensures output > bound."""

    def transform(x: torch.Tensor) -> torch.Tensor:
        return F.softplus(x) + bound

    return transform


def _resolve_discrete(dist_class: type, override: bool | None) -> bool:
    """Discrete iff the torch distribution lacks reparameterized
    sampling (``has_rsample == False``)."""
    if override is not None:
        return override
    return not bool(getattr(dist_class, "has_rsample", True))


# ============================================================================
# generic per-dimension-independent conditional
# ============================================================================


def _positive_tril(entries: torch.Tensor, size: int) -> torch.Tensor:
    """Fill lower-triangular matrices and make their diagonals positive.

    Parameters
    ----------
    entries : torch.Tensor
        The lower triangles' entries, row by row, along the trailing axis.
    size : int
        The number of rows of each matrix.

    Returns
    -------
    torch.Tensor
        Lower-triangular matrices whose diagonal is the softplus of the
        entries on it, shape ``(..., size, size)``.
    """
    rows, columns = torch.tril_indices(size, size, device=entries.device)
    flat = torch.zeros(
        *entries.shape[:-1], size * size, device=entries.device, dtype=entries.dtype
    )
    lower = flat.index_add(-1, rows * size + columns, entries)
    lower = lower.reshape(*entries.shape[:-1], size, size)
    diagonal = F.softplus(lower.diagonal(dim1=-2, dim2=-1)) + EPS
    return lower.tril(-1) + torch.diag_embed(diagonal)


def embedded_log_prob(dist: D.Distribution, y: torch.Tensor) -> torch.Tensor:
    """Score coordinates under an integer law pushed forward into the reals.

    A discrete family of integers drawn at real coordinates is read by
    the embedding of the integers into the reals, which is injective, so
    the law at the coordinates is the pushforward: a coordinate is scored
    at the integer it equals, and a coordinate equal to no ``int64``
    integer has density zero. A sample is in the image when every one of
    its event's entries is.

    Parameters
    ----------
    dist : torch.distributions.Distribution
        The family's law over integers.
    y : torch.Tensor
        Real coordinates, the event's entries last.

    Returns
    -------
    torch.Tensor
        The log density, negative infinity for a sample off the image,
        shaped as ``dist.log_prob`` shapes it.
    """
    entries = (
        torch.isfinite(y)
        & (y.abs() < 2.0**63)
        & (y == torch.trunc(torch.where(torch.isfinite(y), y, torch.zeros_like(y))))
    )
    member = entries
    for _ in dist.event_shape:
        member = member.all(dim=-1)
    safe = torch.where(entries, y, torch.zeros_like(y))
    density = dist.log_prob(safe)
    return torch.where(member, density, torch.full_like(density, -math.inf))


class _IndependentConditional(ContinuousMorphism):
    """Generic conditional morphism for per-dimension-independent distributions.

    Wraps any torch.distributions.Distribution class that operates
    independently on each dimension of the codomain. Parameters are
    produced by a learnable source (lookup table or neural net) and
    transformed to satisfy distribution constraints.

    Parameters
    ----------
    domain : AnySpace
        Source space.
    codomain : ContinuousSpace
        Target space.
    dist_class : type
        A torch.distributions.Distribution subclass.
    param_specs : list of (str, Callable)
        Each entry is (parameter_name, transform_function). One raw
        scalar per codomain dimension is allocated for each spec.
    hidden_dim : int
        Hidden layer width for neural parameter source.
    """

    mappable: bool = True

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        dist_class: type,
        param_specs: list[tuple[str, Callable]],
        hidden_dim: int | Sequence[int] | None = None,
        discrete: bool = False,
        param_source=None,
        param_source_option: str | None = None,
    ) -> None:
        super().__init__(domain, codomain)
        d = codomain.dim
        self._d = d
        self._dist_class = dist_class
        self._param_specs = param_specs
        self._discrete = discrete

        # total raw parameters: one scalar per spec per codomain dim
        total_raw = len(param_specs) * d
        self.param_source = _make_source(
            domain,
            total_raw,
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )

    def _get_dist(self, x: torch.Tensor) -> D.Distribution:
        """Build the torch distribution for input x.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor.

        Returns
        -------
        torch.distributions.Distribution
            Parameterized distribution with batch_shape (batch, d).
        """
        raw = self.param_source(x)  # (batch, n_specs * d)
        params = {}
        offset = 0

        for name, transform in self._param_specs:
            chunk = raw[..., offset : offset + self._d]
            params[name] = transform(chunk)
            offset += self._d

        return self._dist_class(**params)

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        dist = self._get_dist(x)
        floating_support = isinstance(
            dist.support, (_constraints._Boolean, _constraints._OneHot)
        )
        y_typed = y.float() if self._discrete and floating_support else y
        if self._discrete and not floating_support and y_typed.is_floating_point():
            return embedded_log_prob(dist, y_typed).sum(dim=-1)
        return dist.log_prob(y_typed).sum(dim=-1)

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        dist = self._get_dist(x)
        if self._discrete:
            return dist.sample(sample_shape).long()
        if getattr(dist, "has_rsample", True):
            return dist.rsample(sample_shape)
        # Continuous but non-reparameterizable (e.g. VonMises). Fall
        # back to ``.sample()`` — gradients won't flow through the
        # sample but the distribution still scores log-probabilities.
        return dist.sample(sample_shape)


class ConditionalBernsteinHazard(_IndependentConditional):
    """Learn a proportional log rate over an explicitly fixed baseline.

    Parameters
    ----------
    domain : AnySpace
        Predictor space for the log hazard multiplier.
    codomain : ContinuousSpace
        Scalar event-time coordinates, independently repeated when dim > 1.
    breaks : Tensor or Sequence[float] or None
        Explicit retained baseline boundaries; required.
    controls : Tensor or Sequence[Sequence[float]] or None
        Explicit normalized positive baseline coefficients; required.
    hidden_dim : int or Sequence[int] or None
        Parameter-source network widths.
    param_source : ParamSource or None
        Reusable source of one log rate per output coordinate.
    param_source_option : str or None
        Parameter-source strategy.

    Notes
    -----
    The checked baseline is copied into fixed buffers. Knots and controls are
    never invented by unconstrained neural heads. Source programs can instead
    pass explicitly computed, differentiable controls to BernsteinHazard.
    """

    mappable: bool = True

    def __init__(
        self,
        domain,
        codomain,
        *,
        breaks=None,
        controls=None,
        hidden_dim=None,
        param_source=None,
        param_source_option=None,
    ):
        if breaks is None or controls is None:
            raise ValueError(
                "ConditionalBernsteinHazard requires explicit fixed breaks and controls"
            )
        baseline = BernsteinHazard(breaks, controls, rate=1.0)
        if baseline.batch_shape not in (torch.Size(), torch.Size((codomain.dim,))):
            raise ValueError(
                "fixed Bernstein baseline batch must be empty or match output coordinates"
            )
        super().__init__(
            domain,
            codomain,
            BernsteinHazard,
            [("log_rate", lambda value: value)],
            hidden_dim=hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )
        self.register_buffer("breaks", baseline.breaks.detach().clone())
        self.register_buffer("controls", baseline.controls.detach().clone())

    @property
    def support(self):
        """Return nonnegative event-time support.

        Returns
        -------
        torch.distributions.constraints.Constraint
            Nonnegative real support.
        """
        return _constraints.nonnegative

    def _get_dist(self, x):
        """Build the shared hazard law with predictor-dependent rates.

        Parameters
        ----------
        x : torch.Tensor
            Predictor batch.

        Returns
        -------
        BernsteinHazard
            Fixed baseline with one learned log rate per output coordinate.
        """
        return BernsteinHazard(
            self.breaks, self.controls, log_rate=self.param_source(x)
        )


# ============================================================================
# class factory
# ============================================================================


def _make_family(
    name: str,
    dist_class: type,
    param_specs: list[tuple[str, str | Bijector]],
    doc: str,
    *,
    dsl_name: str | None = None,
    discrete: bool | None = None,
    inline_bounds: dict[str, tuple[float, float]] | None = None,
    log_density: LogDensity | None = None,
    nan_propagating: frozenset[str] = frozenset(),
    finite_proves: frozenset[str] = frozenset(),
) -> type:
    """Generate a named conditional distribution class.

    Each call also installs a `FamilySpec` into the unified
    catalog so the inline (fixed / mixed) call paths and the DSL
    compiler discover the family automatically.

    Parameters
    ----------
    name : str
        Class name (e.g. ``"ConditionalCauchy"``).
    dist_class : type
        The `torch.distributions` class.
    param_specs : list of (str, str | Bijector)
        Ordered ``(parameter_name, transform)`` pairs. Each
        transform is either a string key registered in
        [`TRANSFORM_TO_BIJECTOR`][quivers.continuous.param_transforms.TRANSFORM_TO_BIJECTOR]
        or a `Bijector` instance. String and bijector entries may
        be mixed freely within one family.
    doc : str
        Class docstring.
    dsl_name : str, optional
        DSL key. Defaults to ``name.removeprefix("Conditional")``.
    discrete : bool, optional
        Whether the family is discrete. Auto-detected from
        ``not dist_class.has_rsample`` if absent.
    inline_bounds : dict[str, tuple[float, float]], optional
        The closed interval accepted for each named inline parameter,
        including any boundary value admitted by its family. See
        [`ParamSpec`][quivers.continuous.family_spec.ParamSpec].
    log_density : LogDensity, optional
        The family's closed-form log density, see
        [`FamilySpec.log_density`][quivers.continuous.family_spec.FamilySpec].
    nan_propagating : frozenset[str], optional
        The parameters whose NaN entry makes `log_density` NaN at every
        point, see
        [`FamilySpec.nan_propagating`][quivers.continuous.family_spec.FamilySpec].
    finite_proves : frozenset[str], optional
        The parameters a finite `log_density` proves to be in their sets, see
        [`FamilySpec.finite_proves`][quivers.continuous.family_spec.FamilySpec].

    Returns
    -------
    type
        A new `ContinuousMorphism` subclass.

    Raises
    ------
    ValueError
        If `inline_bounds` names a parameter the family does not have.
    """
    bounds = dict(inline_bounds or {})
    unknown = sorted(set(bounds) - {pname for pname, _ in param_specs})
    if unknown:
        raise ValueError(
            f"_make_family: {name} has no parameter named {unknown} to bound"
        )
    resolved_specs = [
        (pname, resolve_transform(tname).forward) for pname, tname in param_specs
    ]
    is_discrete = _resolve_discrete(dist_class, discrete)
    if dsl_name is None:
        dsl_name = name.removeprefix("Conditional")
    from quivers.qiec.families import FAMILIES

    if dsl_name in FAMILIES:
        out_support = stated_support(dsl_name)
    else:
        # A Python-only law has no source declaration. Its distribution
        # class must state the support shared by its parameterizations.
        out_support = getattr(dist_class, "support", None)
        if not isinstance(out_support, _constraints.Constraint):
            raise ValueError(f"{dsl_name} needs a parameter-independent support")

    class _Cls(_IndependentConditional):
        __doc__ = doc

        def __init__(
            self,
            domain: AnySpace,
            codomain: ContinuousSpace,
            hidden_dim: int | Sequence[int] | None = None,
            param_source: ParamSource | None = None,
            param_source_option: str | None = None,
        ) -> None:
            super().__init__(
                domain,
                codomain,
                dist_class,
                resolved_specs,
                hidden_dim,
                discrete=is_discrete,
                param_source=param_source,
                param_source_option=param_source_option,
            )

    _Cls.__name__ = name
    _Cls.__qualname__ = name

    # Transpile-time introspection. The conditional class exposes the
    # same class-level `arg_constraints` and `support` that the
    # underlying torch distribution publishes; the transpile lower
    # pipeline reads these without instantiating a sentinel and the
    # variational guide reads `instance.support` from the same
    # attribute (a class attribute is visible on both the class and
    # its instances).
    if isinstance(dist_class.arg_constraints, dict):
        _Cls.arg_constraints = dict(dist_class.arg_constraints)  # type: ignore[attr-defined]
    _Cls.support = out_support  # type: ignore[assignment]

    _register_family(
        FamilySpec(
            name=dsl_name,
            dist_class=dist_class,
            params=tuple(
                ParamSpec(name=pname, transform=tname, inline_bounds=bounds.get(pname))
                for pname, tname in param_specs
            ),
            support=out_support,
            discrete=is_discrete,
            output_kind="independent",
            docstring=doc,
            conditional_class_override=_Cls,
            log_density=log_density,
            nan_propagating=nan_propagating,
            finite_proves=finite_proves,
        )
    )
    return _Cls


# ============================================================================
# hand-written families (backward compatible, tested)
# ============================================================================


class ConditionalNormal(ContinuousMorphism):
    """Conditional normal (Gaussian) distribution.

    For each input x, produces an independent normal distribution
    on each dimension of the codomain:

        y_i ~ Normal(mu_i(x), sigma_i(x))

    Parameters are learnable: mu and log(sigma) are functions of x,
    implemented as lookup tables (discrete domain) or neural networks
    (continuous domain).

    Parameters
    ----------
    domain : SetObject or ContinuousSpace
        Source space.
    codomain : Euclidean
        Target space.
    hidden_dim : int
        Hidden layer width for neural parameter source.

    Examples
    --------
    >>> from quivers import FinSet
    >>> from quivers.continuous.spaces import Euclidean
    >>> A = FinSet(name="context", cardinality=5)
    >>> Y = Euclidean(name="response", dim=3)
    >>> f = ConditionalNormal(A, Y)
    >>> x = torch.tensor([0, 1, 2])
    >>> samples = f.rsample(x)  # shape (3, 3)
    """

    mappable: bool = True

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        hidden_dim: int | Sequence[int] | None = None,
        param_source=None,
        param_source_option: str | None = None,
    ) -> None:
        super().__init__(domain, codomain)
        d = codomain.dim
        # param_dim = d (mu) + d (log_sigma)
        self.param_source = _make_source(
            domain,
            2 * d,
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )
        self._d = d

    def _get_params(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract mu and sigma from the parameter source.

        Returns
        -------
        mu : torch.Tensor
            Mean. Shape (batch, d).
        sigma : torch.Tensor
            Standard deviation (positive). Shape (batch, d).
        """
        raw = self.param_source(x)  # (batch, 2*d)
        mu = raw[..., : self._d]
        log_sigma = raw[..., self._d :]
        sigma = log_sigma.exp().clamp(min=EPS)
        return mu, sigma

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        mu, sigma = self._get_params(x)

        # independent normal log-density, summed over dimensions
        log_p = (
            -0.5 * ((y - mu) / sigma) ** 2 - sigma.log() - 0.5 * math.log(2 * math.pi)
        )

        return log_p.sum(dim=-1)

    def _get_dist(self, x: torch.Tensor) -> D.Normal:
        """Return the scalar-coordinate laws before event reduction."""
        mu, sigma = self._get_params(x)
        return D.Normal(mu, sigma)

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        mu, sigma = self._get_params(x)

        # reparameterization trick
        eps = torch.randn(
            *sample_shape,
            *mu.shape,
            device=mu.device,
            dtype=mu.dtype,
        )

        return mu + sigma * eps

    def base_dimension(self, x: torch.Tensor) -> int:
        """One standard-normal coordinate per independent output axis."""
        mu, _ = self._get_params(dimension_probe(x))
        return _event_size(mu.shape)

    def push_base(self, x: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        """The location-scale map ``mu(x) + sigma(x) * base``.

        The same map `rsample` applies, with the caller's coordinates
        in place of a fresh draw.
        """
        mu, sigma = self._get_params(x)
        return mu + sigma * base.reshape(mu.shape)


class ConditionalLogitNormal(ContinuousMorphism):
    """Conditional logit-normal distribution on (0, 1)^d.

    If z ~ Normal(mu(x), sigma(x)), then y = sigmoid(z) ~ LogitNormal.
    Useful for modeling probabilities and bounded quantities.

    Parameters
    ----------
    domain : SetObject or ContinuousSpace
        Source space.
    codomain : Euclidean
        Target space (should have bounds [0, 1]).
    hidden_dim : int
        Hidden layer width for neural parameter source.
    """

    mappable: bool = True

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:
        super().__init__(domain, codomain)
        d = codomain.dim
        self.param_source = _make_source(
            domain,
            2 * d,
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )
        self._d = d

    @property
    def support(self) -> _constraints.Constraint:
        return _constraints.unit_interval

    def _get_params(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.param_source(x)
        mu = raw[..., : self._d]
        log_sigma = raw[..., self._d :]
        sigma = log_sigma.exp().clamp(min=EPS)
        return mu, sigma

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        mu, sigma = self._get_params(x)

        # logit transform
        y_clamped = y.clamp(min=EPS, max=1.0 - EPS)
        logit_y = torch.log(y_clamped / (1.0 - y_clamped))

        # normal log-density at logit(y)
        log_normal = (
            -0.5 * ((logit_y - mu) / sigma) ** 2
            - sigma.log()
            - 0.5 * math.log(2 * math.pi)
        )

        # jacobian correction: -log(y * (1-y))
        log_jacobian = -torch.log(y_clamped * (1.0 - y_clamped))

        return (log_normal + log_jacobian).sum(dim=-1)

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        mu, sigma = self._get_params(x)

        eps = torch.randn(
            *sample_shape,
            *mu.shape,
            device=mu.device,
            dtype=mu.dtype,
        )
        z = mu + sigma * eps

        return torch.sigmoid(z)


class ConditionalBeta(ContinuousMorphism):
    """Conditional beta distribution on (0, 1)^d.

    For each input x, produces an independent Beta(alpha_i(x), beta_i(x))
    on each dimension of the codomain.

    Parameters
    ----------
    domain : SetObject or ContinuousSpace
        Source space.
    codomain : Euclidean
        Target space (should have bounds [0, 1]).
    hidden_dim : int
        Hidden layer width for neural parameter source.
    """

    mappable: bool = True

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:
        super().__init__(domain, codomain)
        d = codomain.dim
        self.param_source = _make_source(
            domain,
            2 * d,
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )
        self._d = d

    @property
    def support(self) -> _constraints.Constraint:
        return _constraints.unit_interval

    def _get_params(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.param_source(x)
        log_alpha = raw[..., : self._d]
        log_beta = raw[..., self._d :]
        alpha = F.softplus(log_alpha) + 0.1
        beta = F.softplus(log_beta) + 0.1
        return alpha, beta

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        alpha, beta = self._get_params(x)
        y_clamped = y.clamp(min=EPS, max=1.0 - EPS)

        dist = D.Beta(alpha, beta)
        return dist.log_prob(y_clamped).sum(dim=-1)

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        alpha, beta = self._get_params(x)
        dist = D.Beta(alpha, beta)

        return dist.rsample(sample_shape)


class ConditionalTruncatedNormal(ContinuousMorphism):
    """Conditional truncated normal on [low, high]^d.

    A normal distribution restricted to a bounded interval. Uses
    rejection-free sampling via the inverse CDF (Phi-based) method.

    Parameters
    ----------
    domain : SetObject or ContinuousSpace
        Source space.
    codomain : Euclidean
        Target space (must be bounded).
    hidden_dim : int
        Hidden layer width for neural parameter source.
    """

    mappable: bool = True

    def __init__(
        self,
        domain: AnySpace,
        codomain: Euclidean,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:
        if codomain.low is None or codomain.high is None:
            raise ValueError("ConditionalTruncatedNormal requires a bounded codomain")

        super().__init__(domain, codomain)
        d = codomain.dim
        self.param_source = _make_source(
            domain,
            2 * d,
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )
        self._d = d
        self._low = codomain.low
        self._high = codomain.high

    @property
    def support(self) -> _constraints.Constraint:
        return _constraints.interval(float(self._low), float(self._high))

    def _get_params(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.param_source(x)
        # initialize mu near center of interval
        mu = raw[..., : self._d] + (self._low + self._high) / 2.0
        log_sigma = raw[..., self._d :]
        sigma = log_sigma.exp()
        return mu, sigma

    def _distribution(self, x: torch.Tensor) -> TruncatedNormal:
        mu, sigma = self._get_params(x)
        return TruncatedNormal(
            mu, sigma, mu.new_tensor(self._low), mu.new_tensor(self._high)
        )

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self._distribution(x).log_prob(y).sum(dim=-1)

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        return self._distribution(x).rsample(sample_shape)


class ConditionalDirichlet(ContinuousMorphism):
    """Conditional Dirichlet distribution on a probability simplex.

    For each input x, produces a Dirichlet(alpha(x)) distribution
    on the simplex.

    Parameters
    ----------
    domain : SetObject or ContinuousSpace
        Source space.
    codomain : Simplex
        Target simplex.
    hidden_dim : int
        Hidden layer width for neural parameter source.
    """

    mappable: bool = True

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:
        super().__init__(domain, codomain)
        d = codomain.dim
        self.param_source = _make_source(
            domain,
            d,
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )
        self._d = d

    @property
    def support(self) -> _constraints.Constraint:
        return _constraints.simplex

    def _get_concentration(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.param_source(x)
        return F.softplus(raw) + 0.1

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        concentration = self._get_concentration(x)
        dist = D.Dirichlet(concentration)
        return dist.log_prob(y.clamp(min=EPS))

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        concentration = self._get_concentration(x)
        dist = D.Dirichlet(concentration)
        return dist.rsample(sample_shape)


class ConditionalGroupLaplace(ContinuousMorphism):
    """Conditional group Laplace law on a real vector.

    For each input x, produces a `GroupLaplace` with center mu(x) and one
    positive radius scale b(x), whose density falls off with the Euclidean
    norm of the deviation from the center.

    Parameters
    ----------
    domain : SetObject or ContinuousSpace
        Source space.
    codomain : ContinuousSpace
        Target real vector space.
    hidden_dim : int or Sequence[int] or None
        Hidden layer widths of the neural parameter source.
    param_source : ParamSource or None
        Reusable source emitting the center and one scale head.
    param_source_option : str or None
        Existing parameter-source strategy.
    """

    mappable: bool = True

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:
        super().__init__(domain, codomain)
        self.param_source = _make_source(
            domain,
            codomain.dim + 1,
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )

    @property
    def support(self) -> _constraints.Constraint:
        return _constraints.real_vector

    def _get_dist(self, x: torch.Tensor) -> GroupLaplace:
        """The law at the parameters the source gives for ``x``.

        Parameters
        ----------
        x : torch.Tensor
            Conditioning input.

        Returns
        -------
        GroupLaplace
            Center from the first heads, scale from the softplus of the last.
        """
        raw = self.param_source(x)
        return GroupLaplace(raw[..., :-1], F.softplus(raw[..., -1]) + EPS)

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self._get_dist(x).log_prob(y)

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        return self._get_dist(x).rsample(sample_shape)


class _ConditionalCountVector(ContinuousMorphism):
    """Shared fixed-trial vector kernel with learned category parameters."""

    mappable: bool = True

    _distribution_class = Multinomial

    def __init__(
        self,
        domain,
        codomain,
        total_count,
        hidden_dim=None,
        param_source=None,
        param_source_option=None,
    ):
        _check_trial_count_source(total_count)
        super().__init__(domain, codomain)
        counts, _ = _count_parameters(total_count, [1.0] * codomain.dim)
        self.register_buffer("total_count", counts.to(torch.int64))
        self.param_source = _make_source(
            domain,
            codomain.dim,
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )

    @property
    def support(self):
        """Integer vector support, with the trial total enforced by scoring.

        Returns
        -------
        torch.distributions.constraints.Constraint
            One trailing vector of nonnegative counts.
        """
        return Multinomial.support

    def _distribution(self, x):
        """Construct the shared count law from one category parameter vector.

        Parameters
        ----------
        x : torch.Tensor
            Parameter-source inputs.

        Returns
        -------
        torch.distributions.Distribution
            One count-vector event for each input batch row.
        """
        raw = self.param_source(x)
        if self._distribution_class is Multinomial:
            return Multinomial(self.total_count, logits=raw)
        return DirichletMultinomial(self.total_count, F.softplus(raw) + EPS)

    def log_prob(self, x, y):
        """Score category vectors, reducing the event axis exactly once.

        Parameters
        ----------
        x, y : torch.Tensor
            Inputs and observed integer category vectors.

        Returns
        -------
        torch.Tensor
            One log mass per input row.
        """
        return self._distribution(x).log_prob(y)

    def sample(self, x, sample_shape=torch.Size()):
        """Draw fixed-total category vectors.

        Parameters
        ----------
        x : torch.Tensor
            Parameter-source inputs.
        sample_shape : torch.Size
            Sample dimensions prepended to input batch dimensions.

        Returns
        -------
        torch.Tensor
            Int64 count vectors.
        """
        return self._distribution(x).sample(sample_shape)

    def rsample(self, x, sample_shape=torch.Size()):
        """Refuse pathwise reparameterization of discrete count events.

        Parameters
        ----------
        x : torch.Tensor
            Parameter-source inputs.
        sample_shape : torch.Size
            Requested sample dimensions.

        Raises
        ------
        NotImplementedError
            Count-vector sampling is discrete.
        """
        raise NotImplementedError("count-vector sampling is discrete; use sample()")


class ConditionalMultinomial(_ConditionalCountVector):
    """Fixed-trial Multinomial with category logits learned from the input.

    Parameters
    ----------
    domain, codomain : SetObject or ContinuousSpace
        Input space and vector-valued output space.
    total_count : int or torch.Tensor
        Nonnegative exact trials broadcastable with input batch dimensions.
    hidden_dim : int or Sequence[int] or None
        Parameter-network hidden dimensions.
    param_source : ParamSource or None
        Optional reusable category parameter source.
    param_source_option : str or None
        Parameter-source strategy.
    """


class ConditionalDirichletMultinomial(_ConditionalCountVector):
    """Fixed-trial Dirichlet-multinomial with learned positive concentrations.

    Parameters
    ----------
    domain, codomain : SetObject or ContinuousSpace
        Input space and vector-valued output space.
    total_count : int or torch.Tensor
        Nonnegative exact trials broadcastable with input batch dimensions.
    hidden_dim : int or Sequence[int] or None
        Parameter-network hidden dimensions.
    param_source : ParamSource or None
        Optional reusable category parameter source.
    param_source_option : str or None
        Parameter-source strategy.
    """

    _distribution_class = DirichletMultinomial


for _name, _distribution, _conditional, _parameter, _transform, _density in (
    # The multinomial's constructor renormalizes the probabilities it
    # stores, so it cannot be rebuilt from them exactly: it keeps its own
    # log_prob.
    ("Multinomial", Multinomial, ConditionalMultinomial, "probs", "id", None),
    (
        "DirichletMultinomial",
        DirichletMultinomial,
        ConditionalDirichletMultinomial,
        "concentration",
        "softplus_shifted",
        distribution_log_density(
            DirichletMultinomial, ("total_count", "concentration")
        ),
    ),
):
    _register_family(
        FamilySpec(
            name=_name,
            dist_class=_distribution,
            params=(
                ParamSpec(name="total_count", transform="id", kind="integer"),
                ParamSpec(name=_parameter, transform=_transform, kind="vector"),
            ),
            support=stated_support(_name),
            discrete=True,
            output_kind="vector",
            conditional_class_override=_conditional,
            log_density=_density,
        )
    )


# ============================================================================
# factory-generated families (all remaining torch.distributions with rsample)
# ============================================================================

# -- loc-scale family --------------------------------------------------------

ConditionalCauchy = _make_family(
    "ConditionalCauchy",
    D.Cauchy,
    [("loc", "id"), ("scale", "softplus")],
    "Conditional Cauchy(loc(x), scale(x)). Heavy-tailed, no finite moments.",
    log_density=cauchy_log_density,
    nan_propagating=frozenset({"loc", "scale"}),
    finite_proves=frozenset({"loc", "scale"}),
)
"""Conditional Cauchy(loc(x), scale(x)). Heavy-tailed, no finite moments."""

ConditionalLaplace = _make_family(
    "ConditionalLaplace",
    D.Laplace,
    [("loc", "id"), ("scale", "softplus")],
    "Conditional Laplace(loc(x), scale(x)). Sharp peak, heavier tails than normal.",
    log_density=laplace_log_density,
    nan_propagating=frozenset({"loc", "scale"}),
    finite_proves=frozenset({"loc", "scale"}),
)
"""Conditional Laplace(loc(x), scale(x)). Sharp peak, heavier tails than normal."""

ConditionalCOMPoisson = _make_family(
    "ConditionalCOMPoisson",
    COMPoisson,
    [("rate", "softplus"), ("dispersion", "softplus")],
    "Conditional Conway--Maxwell--Poisson rate and dispersion.",
    discrete=True,
    inline_bounds={"rate": (0.0, math.inf)},
)
"""Conditional COM-Poisson count law."""

ConditionalWiener = _make_family(
    "ConditionalWiener",
    Wiener,
    [
        ("boundary", "softplus"),
        ("ndt", "softplus"),
        ("bias", "sigmoid"),
        ("drift", "id"),
    ],
    "Conditional joint signed Wiener reaction times and boundary decisions.",
    discrete=False,
    inline_bounds={"ndt": (0.0, math.inf)},
    log_density=distribution_log_density(Wiener, ("boundary", "ndt", "bias", "drift")),
)
"""Conditional Wiener joint signed response-time law."""

ConditionalDiscreteWeibull = _make_family(
    "ConditionalDiscreteWeibull",
    DiscreteWeibull,
    [("probs", "sigmoid"), ("concentration", "softplus")],
    "Conditional discrete Weibull survival probability and positive power.",
    discrete=True,
    log_density=distribution_log_density(DiscreteWeibull, ("probs", "concentration")),
)
"""Conditional discrete Weibull count law."""

ConditionalZeroInflatedAsymmetricLaplace = _make_family(
    "ConditionalZeroInflatedAsymmetricLaplace",
    ZeroInflatedAsymmetricLaplace,
    [
        ("zero_prob", "sigmoid"),
        ("loc", "id"),
        ("scale", "softplus"),
        ("quantile", "sigmoid"),
    ],
    "Conditional structural zero and asymmetric Laplace quantile response.",
    discrete=False,
    log_density=distribution_log_density(
        ZeroInflatedAsymmetricLaplace, ("zero_prob", "loc", "scale", "quantile")
    ),
    nan_propagating=frozenset({"zero_prob"}),
)
"""Conditional zero atom and asymmetric Laplace continuous component."""

ConditionalAsymmetricLaplace = _make_family(
    "ConditionalAsymmetricLaplace",
    AsymmetricLaplace,
    [("loc", "id"), ("scale", "softplus"), ("quantile", "sigmoid")],
    "Conditional asymmetric Laplace with input-driven location, scale, and quantile.",
    log_density=distribution_log_density(
        AsymmetricLaplace, ("loc", "scale", "quantile")
    ),
    nan_propagating=frozenset({"loc", "scale", "quantile"}),
)
"""Conditional quantile regression distribution with three input-driven parameters."""

ConditionalExGaussian = _make_family(
    "ConditionalExGaussian",
    ExGaussian,
    [("loc", "id"), ("scale", "softplus"), ("rate", "softplus")],
    "Conditional exponentially modified Gaussian with location, Normal scale, and Exponential rate.",
    log_density=distribution_log_density(ExGaussian, ("loc", "scale", "rate")),
    nan_propagating=frozenset({"loc", "scale", "rate"}),
)
"""Conditional sum of a Normal and an independent Exponential variable."""

ConditionalExtendedBeta = _make_family(
    "ConditionalExtendedBeta",
    ExtendedBeta,
    [("mu", "sigmoid"), ("phi", "softplus"), ("kappa", "softplus")],
    "Conditional censored extended Beta with mean, precision, and extension heads.",
    discrete=False,
    inline_bounds={"kappa": (0.0, math.inf)},
    log_density=distribution_log_density(ExtendedBeta, ("mu", "phi", "kappa")),
)
"""Conditional extended-Beta component parameters with endpoint censoring atoms."""

ConditionalInverseGaussian = _make_family(
    "ConditionalInverseGaussian",
    InverseGaussian,
    [("mu", "softplus"), ("shape", "softplus")],
    "Conditional inverse Gaussian with input-driven mean and shape.",
    log_density=distribution_log_density(InverseGaussian, ("mu", "shape")),
)
"""Conditional inverse Gaussian with implicit reparameterized sampling."""

ConditionalHurdleGamma = _make_family(
    "ConditionalHurdleGamma",
    HurdleGamma,
    [("zero_prob", "sigmoid"), ("concentration", "softplus"), ("rate", "softplus")],
    "Conditional structural zero probability and Gamma shape/rate response.",
    discrete=False,
    log_density=distribution_log_density(
        HurdleGamma, ("zero_prob", "concentration", "rate")
    ),
)
"""Conditional zero atom combined with a positive Gamma component."""

ConditionalHurdleLogNormal = _make_family(
    "ConditionalHurdleLogNormal",
    HurdleLogNormal,
    [("zero_prob", "sigmoid"), ("loc", "id"), ("scale", "softplus")],
    "Conditional structural zero probability and LogNormal log-location/log-scale response.",
    discrete=False,
    log_density=distribution_log_density(
        HurdleLogNormal, ("zero_prob", "loc", "scale")
    ),
)
"""Conditional zero atom combined with a positive LogNormal component."""

ConditionalSkewNormal = _make_family(
    "ConditionalSkewNormal",
    SkewNormal,
    [("loc", "id"), ("scale", "softplus"), ("skewness", "id")],
    "Conditional SkewNormal response distribution.",
    log_density=distribution_log_density(SkewNormal, ("loc", "scale", "skewness")),
    nan_propagating=frozenset({"loc", "scale", "skewness"}),
)
"""Conditional skew-normal with learned location, positive scale, and real skewness."""

ConditionalShiftedLogNormal = _make_family(
    "ConditionalShiftedLogNormal",
    ShiftedLogNormal,
    [("loc", "id"), ("scale", "softplus"), ("shift", "softplus")],
    "Conditional ShiftedLogNormal response distribution.",
    inline_bounds={"shift": (0.0, math.inf)},
    log_density=distribution_log_density(ShiftedLogNormal, ("loc", "scale", "shift")),
)
"""Conditional lognormal component with a learned nonnegative additive shift."""

ConditionalFrechet = _make_family(
    "ConditionalFrechet",
    Frechet,
    [("scale", "softplus"), ("concentration", "softplus")],
    "Conditional Frechet response distribution.",
    log_density=distribution_log_density(Frechet, ("scale", "concentration")),
)
"""Conditional Fréchet with learned positive scale and concentration."""

ConditionalGeneralizedExtremeValue = _make_family(
    "ConditionalGeneralizedExtremeValue",
    GeneralizedExtremeValue,
    [("loc", "id"), ("scale", "softplus"), ("concentration", "id")],
    "Conditional GeneralizedExtremeValue response distribution.",
    log_density=distribution_log_density(
        GeneralizedExtremeValue, ("loc", "scale", "concentration")
    ),
)
"""Conditional generalized extreme value with learned location, scale, and tail index."""

ConditionalGumbel = _make_family(
    "ConditionalGumbel",
    D.Gumbel,
    [("loc", "id"), ("scale", "softplus")],
    "Conditional Gumbel(loc(x), scale(x)). Extreme value distribution (type I).",
    log_density=gumbel_log_density,
    nan_propagating=frozenset({"loc", "scale"}),
)
"""Conditional Gumbel(loc(x), scale(x)). Extreme value distribution (type I)."""

ConditionalLogNormal = _make_family(
    "ConditionalLogNormal",
    D.LogNormal,
    [("loc", "id"), ("scale", "softplus")],
    "Conditional LogNormal(loc(x), scale(x)). Positive-valued, right-skewed.",
    log_density=log_normal_log_density,
    nan_propagating=frozenset({"loc", "scale"}),
    finite_proves=frozenset({"loc", "scale"}),
)
"""Conditional LogNormal(loc(x), scale(x)). Positive-valued, right-skewed."""

ConditionalStudentT = _make_family(
    "ConditionalStudentT",
    D.StudentT,
    [("df", "softplus_shifted"), ("loc", "id"), ("scale", "softplus")],
    "Conditional StudentT(df(x), loc(x), scale(x)). Heavy-tailed with learnable df.",
    log_density=student_t_log_density,
    nan_propagating=frozenset({"df", "loc", "scale"}),
)
"""Conditional StudentT(df(x), loc(x), scale(x)). Heavy-tailed with learnable df."""

# -- positive-valued distributions -------------------------------------------

ConditionalExponential = _make_family(
    "ConditionalExponential",
    D.Exponential,
    [("rate", "softplus")],
    "Conditional Exponential(rate(x)). Memoryless, positive-valued.",
    log_density=exponential_log_density,
    nan_propagating=frozenset({"rate"}),
    finite_proves=frozenset({"rate"}),
)
"""Conditional Exponential(rate(x)). Memoryless, positive-valued."""

ConditionalGamma = _make_family(
    "ConditionalGamma",
    D.Gamma,
    [("concentration", "softplus_shifted"), ("rate", "softplus")],
    "Conditional Gamma(concentration(x), rate(x)). Positive-valued, flexible shape.",
    log_density=gamma_log_density,
    nan_propagating=frozenset({"concentration", "rate"}),
)
"""Conditional Gamma(concentration(x), rate(x)). Positive-valued, flexible shape."""

ConditionalChi2 = _make_family(
    "ConditionalChi2",
    D.Chi2,
    [("df", "softplus_shifted")],
    "Conditional Chi2(df(x)). Positive-valued, sum of squared normals.",
    log_density=chi2_log_density,
    nan_propagating=frozenset({"df"}),
)
"""Conditional Chi2(df(x)). Positive-valued, sum of squared normals."""

ConditionalHalfCauchy = _make_family(
    "ConditionalHalfCauchy",
    D.HalfCauchy,
    [("scale", "softplus")],
    "Conditional HalfCauchy(scale(x)). Heavy-tailed positive prior.",
    log_density=half_cauchy_log_density,
    finite_proves=frozenset({"scale"}),
)
"""Conditional HalfCauchy(scale(x)). Heavy-tailed positive prior."""

ConditionalHalfNormal = _make_family(
    "ConditionalHalfNormal",
    D.HalfNormal,
    [("scale", "softplus")],
    "Conditional HalfNormal(scale(x)). Folded normal, positive-valued.",
    log_density=half_normal_log_density,
    finite_proves=frozenset({"scale"}),
)
"""Conditional HalfNormal(scale(x)). Folded normal, positive-valued."""

ConditionalInverseGamma = _make_family(
    "ConditionalInverseGamma",
    D.InverseGamma,
    [("concentration", "softplus_shifted"), ("rate", "softplus")],
    "Conditional InverseGamma(concentration(x), rate(x)). Conjugate prior for normal variance.",
    log_density=distribution_log_density(D.InverseGamma, ("concentration", "rate")),
    nan_propagating=frozenset({"concentration", "rate"}),
)
"""Conditional InverseGamma(concentration(x), rate(x)). Conjugate prior for normal variance."""

ConditionalWeibull = _make_family(
    "ConditionalWeibull",
    D.Weibull,
    [("scale", "softplus"), ("concentration", "softplus")],
    "Conditional Weibull(scale(x), concentration(x)). Survival analysis, reliability.",
    log_density=distribution_log_density(D.Weibull, ("scale", "concentration")),
    nan_propagating=frozenset({"scale", "concentration"}),
)
"""Conditional Weibull(scale(x), concentration(x)). Survival analysis, reliability."""

ConditionalPareto = _make_family(
    "ConditionalPareto",
    D.Pareto,
    [("scale", "softplus"), ("alpha", "softplus")],
    "Conditional Pareto(scale(x), alpha(x)). Power-law tail.",
    log_density=distribution_log_density(D.Pareto, ("scale", "alpha")),
    nan_propagating=frozenset({"scale", "alpha"}),
)
"""Conditional Pareto(scale(x), alpha(x)). Power-law tail."""

# -- log-space families on the real line ---------------------------------------
#
# The shape heads use the plain softplus transform: the log-space
# densities and samplers stay exact for small shapes, so there is no
# reason to hold the learned shape away from zero as the constrained
# Beta and Gamma heads do.

ConditionalLogGamma = _make_family(
    "ConditionalLogGamma",
    LogGamma,
    [("concentration", "softplus"), ("rate", "softplus")],
    "Conditional LogGamma(concentration(x), rate(x)). The log of a Gamma "
    "variable, scored and sampled on the real line.",
    log_density=distribution_log_density(LogGamma, ("concentration", "rate")),
    nan_propagating=frozenset({"concentration", "rate"}),
)
"""Conditional LogGamma(concentration(x), rate(x)). The log of a Gamma variable, scored and sampled on the real line."""

ConditionalLogitBeta = _make_family(
    "ConditionalLogitBeta",
    LogitBeta,
    [("concentration1", "softplus"), ("concentration0", "softplus")],
    "Conditional LogitBeta(a(x), b(x)). The logit of a Beta variable, scored "
    "and sampled on the real line.",
    log_density=distribution_log_density(
        LogitBeta, ("concentration1", "concentration0")
    ),
    nan_propagating=frozenset({"concentration1", "concentration0"}),
)
"""Conditional LogitBeta(a(x), b(x)). The logit of a Beta variable, scored and sampled on the real line."""

# -- (0, 1)-valued distributions ---------------------------------------------


class _LogSpaceKumaraswamy(D.Kumaraswamy):
    """Score a Kumaraswamy draw without inverting the chain of power transforms.

    At a small positive point x, the inverse can round 1 - x**a to one
    and lose the entire contribution from log(x). PyTorch still provides
    the reparameterized sampler and batch expansion.
    """

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        """Evaluate the density on the open unit interval.

        Parameters
        ----------
        value : torch.Tensor
            Points to score.

        Returns
        -------
        torch.Tensor
            Log densities, with negative infinity off the open interval.
        """
        if self._validate_args:
            self._validate_sample(value)
        inside = (value > 0) & (value < 1)
        log_x = torch.where(inside, value, 0.5).log()
        a, b = self.concentration1, self.concentration0
        score = a.log() + b.log() + (a - 1) * log_x + (b - 1) * _log1mexp(a * log_x)
        # A missing concentration must propagate even at a support boundary.
        return torch.where(inside | a.isnan() | b.isnan(), score, -torch.inf)


ConditionalKumaraswamy = _make_family(
    "ConditionalKumaraswamy",
    _LogSpaceKumaraswamy,
    [("concentration1", "softplus_shifted"), ("concentration0", "softplus_shifted")],
    "Conditional Kumaraswamy(a(x), b(x)). Beta-like on (0,1), closed-form CDF.",
    log_density=distribution_log_density(
        _LogSpaceKumaraswamy, ("concentration1", "concentration0")
    ),
    nan_propagating=frozenset({"concentration1", "concentration0"}),
)
"""Conditional Kumaraswamy(a(x), b(x)). Beta-like on (0,1), closed-form CDF."""


class _LogSpaceContinuousBernoulli(D.ContinuousBernoulli):
    """A continuous Bernoulli distribution scored from its logits in log space.

    `torch.distributions.ContinuousBernoulli` computes its normalizer
    from the probability ``sigmoid(l)``, which rounds to one once the
    logit passes about 17 in single precision, so the log density there
    is off by a large fraction of a nat. In the logit the normalizer is
    ``C(l) = l / tanh(l / 2)``, and the log density at ``x`` is

        x log sigmoid(l) + (1 - x) log sigmoid(-l) + log C(l),

    with ``log C(l) = log |l| - log tanh(|l| / 2)`` away from zero and
    ``log 2 + log1p(l^2 / 12 - l^4 / 720)`` near it: every term is finite
    and accurate at every finite logit. A distribution built from its
    probability scores as `torch.distributions.ContinuousBernoulli` does.

    Parameters
    ----------
    probs : torch.Tensor | None
        The parameter on the probability scale.
    logits : torch.Tensor | None
        The log-odds of the success endpoint; exactly one of `probs` and
        `logits` is given.
    validate_args : bool | None
        Whether to validate the parameters and the scored values.
    """

    _SERIES_BOUND = 0.1

    def __init__(
        self,
        probs: torch.Tensor | None = None,
        logits: torch.Tensor | None = None,
        validate_args: bool | None = None,
    ) -> None:
        super().__init__(probs=probs, logits=logits, validate_args=validate_args)
        self._source_logits: torch.Tensor | None = (
            cast(torch.Tensor, self.logits) if logits is not None else None
        )

    def expand(
        self,
        batch_shape: torch.Size | Sequence[int],
        _instance: D.ContinuousBernoulli | None = None,
    ) -> D.ContinuousBernoulli:
        """The distribution broadcast to a larger batch shape.

        Parameters
        ----------
        batch_shape : torch.Size | Sequence[int]
            The batch shape to broadcast to.
        _instance : D.ContinuousBernoulli | None
            An instance to fill, as `torch.distributions` passes it.

        Returns
        -------
        D.ContinuousBernoulli
            The expanded distribution, scored as this one is.
        """
        shape = torch.Size(batch_shape)
        new = self._get_checked_instance(_LogSpaceContinuousBernoulli, _instance)
        expanded = super().expand(shape, _instance=new)
        source = self._source_logits
        new._source_logits = None if source is None else source.expand(shape)
        return expanded

    def _logit_log_norm(self, logits: torch.Tensor) -> torch.Tensor:
        """The log normalizer ``log C(l)``, computed from the logits.

        Parameters
        ----------
        logits : torch.Tensor
            The logits.

        Returns
        -------
        torch.Tensor
            The log normalizer at each logit.
        """
        magnitude = logits.abs()
        near = magnitude < self._SERIES_BOUND
        # Each branch is evaluated at a value inside its own range, so
        # neither forms a non-finite value (or gradient) that the other
        # branch's mask would have to hide.
        far_logit = torch.where(near, torch.ones_like(magnitude), magnitude)
        near_logit = torch.where(near, magnitude, torch.zeros_like(magnitude))
        far = torch.log(far_logit) - torch.log(torch.tanh(far_logit / 2.0))
        square = near_logit * near_logit
        series = math.log(2.0) + torch.log1p(square / 12.0 - square * square / 720.0)
        return torch.where(near, series, far)

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        """The log density at a point of the unit interval.

        Parameters
        ----------
        value : torch.Tensor
            The points.

        Returns
        -------
        torch.Tensor
            The log densities.
        """
        source = self._source_logits
        if source is None:
            return super().log_prob(value)
        if self._validate_args:
            self._validate_sample(value)
        value, logits = torch.broadcast_tensors(value, source)
        return (
            value * F.logsigmoid(logits)
            + (1.0 - value) * F.logsigmoid(-logits)
            + self._logit_log_norm(logits)
        )


ConditionalContinuousBernoulli = _make_family(
    "ConditionalContinuousBernoulli",
    _LogSpaceContinuousBernoulli,
    [("logits", "id")],
    "Conditional ContinuousBernoulli(logits(x)). Continuous relaxation of Bernoulli.",
    log_density=distribution_log_density(_LogSpaceContinuousBernoulli, ("logits",)),
    nan_propagating=frozenset({"logits"}),
)
"""Conditional ContinuousBernoulli(logits(x)). Continuous relaxation of Bernoulli."""

# -- two-df distributions ----------------------------------------------------

ConditionalFisherSnedecor = _make_family(
    "ConditionalFisherSnedecor",
    D.FisherSnedecor,
    [("df1", "softplus_shifted"), ("df2", "softplus_shifted")],
    "Conditional FisherSnedecor(df1(x), df2(x)). F-distribution, ratio of chi-squared.",
    log_density=distribution_log_density(D.FisherSnedecor, ("df1", "df2")),
)
"""Conditional FisherSnedecor(df1(x), df2(x)). F-distribution, ratio of chi-squared."""

# -- discrete count distributions --------------------------------------------

ConditionalPoisson = _make_family(
    "ConditionalPoisson",
    ClosedPoisson,
    [("rate", "softplus")],
    "Conditional Poisson(rate(x)). Discrete, non-negative integer counts.",
    # A rate of zero is the point mass at zero.
    inline_bounds={"rate": (0.0, math.inf)},
    log_density=distribution_log_density(ClosedPoisson, ("rate",)),
)
"""Conditional Poisson(rate(x)). Discrete, non-negative integer counts."""

ConditionalZeroInflatedNegativeBinomial = _make_family(
    "ConditionalZeroInflatedNegativeBinomial",
    ZeroInflatedNegativeBinomial,
    [
        ("zero_prob", "sigmoid"),
        ("total_count", "softplus_shifted"),
        ("probs", "sigmoid"),
    ],
    "Conditional structural zeros plus a negative binomial count.",
    inline_bounds={
        "zero_prob": (0.0, 1.0),
        "total_count": (0.0, math.inf),
        "probs": (0.0, 1.0),
    },
    log_density=distribution_log_density(
        ZeroInflatedNegativeBinomial, ("zero_prob", "total_count", "probs")
    ),
)
"""Conditional zero-inflated negative binomial with three parameter heads."""

ConditionalHurdleNegativeBinomial = _make_family(
    "ConditionalHurdleNegativeBinomial",
    HurdleNegativeBinomial,
    [
        ("zero_prob", "sigmoid"),
        ("total_count", "softplus_shifted"),
        ("probs", "sigmoid"),
    ],
    "Conditional structural zeros plus a normalized positive negative binomial.",
    inline_bounds={"zero_prob": (0.0, 1.0), "probs": (0.0, 1.0)},
    log_density=distribution_log_density(
        HurdleNegativeBinomial, ("zero_prob", "total_count", "probs")
    ),
)
"""Conditional hurdle negative binomial with an efficiently sampled positive count."""


class _ConditionalInflatedTrialCount(_IndependentConditional):
    """Shared learned heads for a count family with fixed integer trial counts.

    Parameters
    ----------
    domain : AnySpace
        Parameter-source domain.
    codomain : ContinuousSpace
        Independent count coordinates.
    total_count : int
        Nonnegative trial count.
    hidden_dim : int or Sequence[int] or None
        Parameter-source network dimensions.
    param_source : ParamSource or None
        Reusable parameter source.
    param_source_option : str or None
        Parameter-source strategy.
    """

    mappable: bool = True

    _count_distribution: type[D.Distribution]
    _count_heads: tuple[tuple[str, str], ...]

    def __init__(
        self,
        domain,
        codomain,
        total_count,
        hidden_dim=None,
        param_source=None,
        param_source_option=None,
    ):
        _check_trial_count_source(total_count)
        if (
            isinstance(total_count, bool)
            or not isinstance(total_count, int)
            or total_count < 0
        ):
            raise ValueError("total_count must be a nonnegative integer")
        self._total_count = total_count
        super().__init__(
            domain,
            codomain,
            self._count_distribution,
            [
                (name, resolve_transform(transform).forward)
                for name, transform in self._count_heads
            ],
            hidden_dim,
            discrete=True,
            param_source=param_source,
            param_source_option=param_source_option,
        )

    @property
    def support(self):
        """The finite integer response support.

        Returns
        -------
        Constraint
            Integers from zero to the fixed trial count.
        """
        return _constraints.integer_interval(0, self._total_count)

    def _get_dist(self, x):
        """Build the count distribution from learned heads and fixed trials.

        Parameters
        ----------
        x : torch.Tensor
            Inputs to the parameter source.

        Returns
        -------
        Distribution
            Independent response counts per codomain coordinate.
        """
        raw = self.param_source(x)
        parameters = {
            name: transform(raw[..., i * self._d : (i + 1) * self._d])
            for i, (name, transform) in enumerate(self._param_specs)
        }
        parameters["total_count"] = raw.new_tensor(
            self._total_count, dtype=torch.float64
        )
        return self._count_distribution(**parameters)


class ConditionalZeroInflatedBinomial(_ConditionalInflatedTrialCount):
    """Zero-inflated binomial heads with fixed nonnegative trial counts.

    Parameters
    ----------
    domain : AnySpace
        Parameter-source domain.
    codomain : ContinuousSpace
        Independent count coordinates.
    total_count : int
        Fixed nonnegative number of trials.
    hidden_dim : int or Sequence[int] or None
        Parameter-source network dimensions.
    param_source : ParamSource or None
        Optional reusable parameter source.
    param_source_option : str or None
        Optional source strategy.
    """

    mappable: bool = True

    _count_distribution = ZeroInflatedBinomial
    _count_heads = (("zero_prob", "sigmoid"), ("probs", "sigmoid"))
    arg_constraints = ZeroInflatedBinomial.arg_constraints


class ConditionalZeroInflatedBetaBinomial(_ConditionalInflatedTrialCount):
    """Zero-inflated beta-binomial heads with fixed nonnegative trials.

    Parameters
    ----------
    domain : AnySpace
        Parameter-source domain.
    codomain : ContinuousSpace
        Independent count coordinates.
    total_count : int
        Fixed nonnegative number of trials.
    hidden_dim : int or Sequence[int] or None
        Parameter-source network dimensions.
    param_source : ParamSource or None
        Optional reusable parameter source.
    param_source_option : str or None
        Optional source strategy.
    """

    mappable: bool = True

    _count_distribution = ZeroInflatedBetaBinomial
    _count_heads = (
        ("zero_prob", "sigmoid"),
        ("concentration1", "softplus"),
        ("concentration0", "softplus"),
    )
    arg_constraints = ZeroInflatedBetaBinomial.arg_constraints


for _count_name, _count_class, _conditional_count, _extra_heads in (
    (
        "ZeroInflatedBinomial",
        ZeroInflatedBinomial,
        ConditionalZeroInflatedBinomial,
        (("probs", "sigmoid"),),
    ),
    (
        "ZeroInflatedBetaBinomial",
        ZeroInflatedBetaBinomial,
        ConditionalZeroInflatedBetaBinomial,
        (("concentration1", "softplus"), ("concentration0", "softplus")),
    ),
):
    _register_family(
        FamilySpec(
            name=_count_name,
            dist_class=_count_class,
            params=(
                ParamSpec(
                    name="zero_prob", transform="sigmoid", inline_bounds=(0.0, 1.0)
                ),
                ParamSpec(
                    name="total_count",
                    transform="softplus_shifted",
                    kind="integer",
                    inline_bounds=(0.0, math.inf),
                ),
                *(
                    ParamSpec(
                        name=name,
                        transform=transform,
                        inline_bounds=(0.0, 1.0) if name == "probs" else None,
                    )
                    for name, transform in _extra_heads
                ),
            ),
            support=stated_support(_count_name),
            discrete=True,
            output_kind="independent",
            docstring="Structural zero atom plus a finite-trial count component.",
            conditional_class_override=_conditional_count,
            log_density=distribution_log_density(
                _count_class,
                ("zero_prob", "total_count", *(name for name, _ in _extra_heads)),
            ),
        )
    )


ConditionalGeometric = _make_family(
    "ConditionalGeometric",
    ClosedGeometric,
    [("probs", "sigmoid")],
    "Conditional Geometric(probs(x)). Number of failures before first success.",
    # A success probability of one is the point mass at zero failures.
    # Zero is refused by the proper native law.
    inline_bounds={"probs": (0.0, 1.0)},
    log_density=distribution_log_density(ClosedGeometric, ("probs",)),
)
"""Conditional Geometric(probs(x)). Number of failures before first success."""

ConditionalNegativeBinomial = _make_family(
    "ConditionalNegativeBinomial",
    ClosedNegativeBinomial,
    [("total_count", "softplus_shifted"), ("probs", "sigmoid")],
    "Conditional NegativeBinomial(total_count(x), probs(x)). "
    "Discrete, over-dispersed count distribution.",
    # A total count of zero, or a success probability of zero, is the
    # point mass at zero; a success probability of one is no
    # distribution, so the distribution validates that open endpoint.
    inline_bounds={"total_count": (0.0, math.inf), "probs": (0.0, 1.0)},
    log_density=distribution_log_density(
        ClosedNegativeBinomial, ("total_count", "probs")
    ),
)
"""Conditional NegativeBinomial(total_count(x), probs(x)). Discrete, over-dispersed count distribution."""

# -- circular distributions --------------------------------------------------

# VonMises is continuous (angles on the real line) but torch flags it
# ``has_rsample=False`` because reparameterized gradients are not
# implemented. Override the discrete-detection so the conditional
# class uses ``.sample()`` without casting to long.
ConditionalVonMises = _make_family(
    "ConditionalVonMises",
    VonMises,
    [("loc", "id"), ("concentration", "softplus")],
    "Conditional VonMises(loc(x), concentration(x)). "
    "Circular analogue of the Normal distribution.",
    discrete=False,
    inline_bounds={"concentration": (0.0, math.inf)},
    log_density=distribution_log_density(VonMises, ("loc", "concentration")),
    nan_propagating=frozenset({"loc", "concentration"}),
)
"""Conditional VonMises(loc(x), concentration(x)). Circular analogue of the Normal distribution."""

# -- uniform distribution (special parameterization) -------------------------


class ConditionalUniform(ContinuousMorphism):
    """Conditional uniform distribution on a learnable interval.

    Parameterized as Uniform(loc - width/2, loc + width/2) where
    loc is unconstrained and width is positive. This ensures
    low < high is always satisfied.

    Parameters
    ----------
    domain : SetObject or ContinuousSpace
        Source space.
    codomain : ContinuousSpace
        Target space.
    hidden_dim : int
        Hidden layer width for neural parameter source.
    """

    mappable: bool = True

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:
        super().__init__(domain, codomain)
        d = codomain.dim
        # param_dim = d (loc) + d (raw_width)
        self.param_source = _make_source(
            domain,
            2 * d,
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )
        self._d = d
        # The bounds are data-dependent, so we cannot pin a single
        # interval at construction time; advertise the codomain's
        # declared bounds when available, otherwise fall back to the
        # real line.
        low, high = getattr(codomain, "low", None), getattr(codomain, "high", None)
        if low is not None and high is not None:
            self._support_cache: _constraints.Constraint = _constraints.interval(
                float(low), float(high)
            )
        else:
            self._support_cache = _constraints.real

    @property
    def support(self) -> _constraints.Constraint:
        return self._support_cache

    def _get_dist(self, x: torch.Tensor) -> D.Uniform:
        raw = self.param_source(x)
        loc = raw[..., : self._d]
        width = F.softplus(raw[..., self._d :]) + EPS
        low = loc - width / 2.0
        high = loc + width / 2.0
        return D.Uniform(low, high)

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        dist = self._get_dist(x)
        return dist.log_prob(y).sum(dim=-1)

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        dist = self._get_dist(x)
        return dist.rsample(sample_shape)


# ============================================================================
# multivariate distributions (special parameter structures)
# ============================================================================


class ConditionalMultivariateNormal(ContinuousMorphism):
    """Conditional multivariate normal with full covariance.

    Parameterized via Cholesky factor: the parameter source outputs
    loc (d values) and the lower-triangular entries of L (d*(d+1)/2
    values), where Sigma = L @ L^T.

    Parameters
    ----------
    domain : SetObject or ContinuousSpace
        Source space.
    codomain : ContinuousSpace
        Target space (d-dimensional).
    hidden_dim : int
        Hidden layer width for neural parameter source.
    """

    mappable: bool = True

    _event_offset = 0
    _extra_raw_parameters = 0
    _distribution_class = D.MultivariateNormal

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:
        super().__init__(domain, codomain)
        d = codomain.dim - self._event_offset
        if d < 1:
            raise ValueError("Gaussian coordinate dimension must be positive")
        n_tril = d * (d + 1) // 2
        self.param_source = _make_source(
            domain,
            d + n_tril + self._extra_raw_parameters,
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )
        self._d = d
        self._n_tril = n_tril

    def _get_dist(self, x: torch.Tensor) -> D.Distribution:
        raw = self.param_source(x)
        loc = raw[..., : self._d]
        tril_raw = raw[..., self._d : self._d + self._n_tril]

        return self._distribution_from_raw(
            loc, _positive_tril(tril_raw, int(self._d)), raw
        )

    def _distribution_from_raw(
        self, loc: torch.Tensor, factor: torch.Tensor, raw: torch.Tensor
    ) -> D.Distribution:
        """Construct a law from the shared Gaussian location/factor unpacking.

        Parameters
        ----------
        loc, factor, raw : torch.Tensor
            Decoded Gaussian heads and the complete parameter-source output.

        Returns
        -------
        torch.distributions.Distribution
            Distribution retaining the same event coordinates.
        """
        return self._distribution_class(loc, scale_tril=factor)

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        dist = self._get_dist(x)
        return dist.log_prob(y)

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        dist = self._get_dist(x)
        return dist.rsample(sample_shape)


class ConditionalMultivariateStudentT(ConditionalMultivariateNormal):
    """Learn a Student radial scale alongside the existing Gaussian heads.

    Parameters
    ----------
    domain, codomain : AnySpace
        Input carrier and real-vector response space.
    hidden_dim : int or Sequence[int] or None
        Parameter-network hidden dimensions.
    param_source : ParamSource or None
        Reusable source emitting location, packed Cholesky, and one df head.
    param_source_option : str or None
        Existing parameter-source strategy.
    """

    mappable: bool = True

    _extra_raw_parameters = 1

    def _distribution_from_raw(
        self, loc: torch.Tensor, factor: torch.Tensor, raw: torch.Tensor
    ) -> D.Distribution:
        """Add the positive radial head to the shared Gaussian geometry.

        Parameters
        ----------
        loc, factor, raw : torch.Tensor
            Decoded Gaussian heads and complete learned output.

        Returns
        -------
        torch.distributions.Distribution
            Marginal Student vector law with learned degrees of freedom.
        """
        return MultivariateStudentT(
            F.softplus(raw[..., -1]) + EPS, loc, scale_tril=factor
        )


class ConditionalAdditiveLogRatioNormal(ConditionalMultivariateNormal):
    """Learn correlated Gaussian log ratios against the final component.

    Parameters
    ----------
    domain : SetObject or ContinuousSpace
        Source space.
    codomain : ContinuousSpace
        Simplex space with at least two components.
    hidden_dim : int or Sequence[int] or None
        Parameter-network hidden dimensions.
    param_source : ParamSource or None
        Reusable Gaussian coordinate parameter source.
    param_source_option : str or None
        Parameter-source strategy.
    """

    _event_offset = 1
    _distribution_class = AdditiveLogRatioNormal


class ConditionalLowRankMVN(ContinuousMorphism):
    """Conditional low-rank multivariate normal.

    Parameterized as loc + low-rank factor + diagonal:
        Sigma = W @ W^T + diag(d)

    This is more parameter-efficient than full MVN for high dimensions.

    Parameters
    ----------
    domain : SetObject or ContinuousSpace
        Source space.
    codomain : ContinuousSpace
        Target space (d-dimensional).
    rank : int
        Rank of the low-rank factor W.
    hidden_dim : int
        Hidden layer width for neural parameter source.
    """

    mappable: bool = True

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        rank: int = 2,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:
        super().__init__(domain, codomain)
        d = codomain.dim
        self._d = d
        self._rank = rank

        # loc (d) + factor (d * rank) + diag (d)
        total = d + d * rank + d
        self.param_source = _make_source(
            domain,
            total,
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )

    def _get_dist(self, x: torch.Tensor) -> LowRankMultivariateNormal:
        raw = self.param_source(x)
        d = self._d
        r = self._rank

        loc = raw[..., :d]
        factor_raw = raw[..., d : d + d * r]
        diag_raw = raw[..., d + d * r :]

        cov_factor = factor_raw.reshape(*raw.shape[:-1], d, r)
        cov_diag = F.softplus(diag_raw) + EPS

        return LowRankMultivariateNormal(loc, cov_factor, cov_diag)

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        dist = self._get_dist(x)
        return dist.log_prob(y)

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        dist = self._get_dist(x)
        return dist.rsample(sample_shape)


# ============================================================================
# relaxed discrete distributions (continuous outputs)
# ============================================================================


class ConditionalRelaxedBernoulli(ContinuousMorphism):
    """Conditional relaxed Bernoulli (concrete) distribution.

    Outputs continuous values in (0, 1) that approximate Bernoulli
    samples. The temperature controls the relaxation: lower temperature
    = closer to discrete.

    Parameters
    ----------
    domain : SetObject or ContinuousSpace
        Source space.
    codomain : ContinuousSpace
        Target space (should be 1-d per Bernoulli component).
    temperature : float
        Relaxation temperature.
    hidden_dim : int
        Hidden layer width for neural parameter source.
    """

    mappable: bool = True

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        temperature: float = 0.5,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:
        super().__init__(domain, codomain)
        d = codomain.dim
        self.param_source = _make_source(
            domain,
            d,
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )
        self._d = d
        self._temperature = temperature

    def _get_dist(self, x: torch.Tensor) -> D.RelaxedBernoulli:
        logits = self.param_source(x)
        temp = torch.tensor(
            self._temperature,
            device=logits.device,
            dtype=logits.dtype,
        )
        return D.RelaxedBernoulli(temperature=temp, logits=logits)

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        dist = self._get_dist(x)
        return dist.log_prob(y.clamp(min=EPS, max=1.0 - EPS)).sum(dim=-1)

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        dist = self._get_dist(x)
        return dist.rsample(sample_shape)


class ConditionalRelaxedOneHotCategorical(ContinuousMorphism):
    """Conditional relaxed one-hot categorical (Gumbel-Softmax).

    Outputs continuous vectors on the simplex that approximate
    one-hot categorical samples.

    Parameters
    ----------
    domain : SetObject or ContinuousSpace
        Source space.
    codomain : ContinuousSpace
        Target space (simplex or d-dimensional).
    temperature : float
        Relaxation temperature.
    hidden_dim : int
        Hidden layer width for neural parameter source.
    """

    mappable: bool = True

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        temperature: float = 0.5,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:
        super().__init__(domain, codomain)
        d = codomain.dim
        self.param_source = _make_source(
            domain,
            d,
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )
        self._d = d
        self._temperature = temperature

    def _get_dist(self, x: torch.Tensor) -> D.RelaxedOneHotCategorical:
        logits = self.param_source(x)
        temp = torch.tensor(
            self._temperature,
            device=logits.device,
            dtype=logits.dtype,
        )
        return D.RelaxedOneHotCategorical(temperature=temp, logits=logits)

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        dist = self._get_dist(x)
        return dist.log_prob(y.clamp(min=EPS))

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        dist = self._get_dist(x)
        return dist.rsample(sample_shape)


# ============================================================================
# wishart (matrix-valued)
# ============================================================================


class ConditionalWishart(ContinuousMorphism):
    """Conditional Wishart distribution over positive-definite matrices.

    Produces random d x d positive-definite matrices. Parameterized
    by degrees of freedom df(x) and a scale matrix V(x).

    The codomain dimension is interpreted as d, and outputs are
    d x d matrices flattened to d^2.

    Parameters
    ----------
    domain : SetObject or ContinuousSpace
        Source space.
    codomain : ContinuousSpace
        Target space. dim is the matrix size d (output is d x d).
    hidden_dim : int
        Hidden layer width for neural parameter source.
    """

    mappable: bool = True

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:
        super().__init__(domain, codomain)
        d = codomain.dim
        n_tril = d * (d + 1) // 2
        # df (1) + lower-triangular scale (n_tril)
        self.param_source = _make_source(
            domain,
            1 + n_tril,
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )
        self._d = d
        self._n_tril = n_tril

    @property
    def support(self) -> _constraints.Constraint:
        return _constraints.positive_definite

    def _get_dist(self, x: torch.Tensor) -> D.Wishart:
        raw = self.param_source(x)
        d = self._d

        # df must be > d - 1
        df = F.softplus(raw[..., 0]) + d

        return D.Wishart(df=df, scale_tril=_positive_tril(raw[..., 1:], int(d)))

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        dist = self._get_dist(x)
        d = self._d
        y_mat = y.reshape(*y.shape[:-1], d, d)
        return dist.log_prob(y_mat)

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        dist = self._get_dist(x)
        mat = dist.rsample(sample_shape)
        # flatten d x d to d^2
        return mat.reshape(*mat.shape[:-2], self._d * self._d)


# ============================================================================
# complex-valued: ComplexNormal, ComplexWishart
# ============================================================================


def _complex_lower_factor(raw: torch.Tensor, d: int) -> torch.Tensor:
    """A complex lower factor with positive real diagonal from ``d^2`` reals.

    Parameters
    ----------
    raw : torch.Tensor
        Unconstrained coordinates, ``(..., d * d)``: ``d`` for the
        diagonal through a softplus, then the real and the imaginary
        parts of the strict lower triangle.
    d : int
        The matrix size.

    Returns
    -------
    torch.Tensor
        The complex factor, ``(..., d, d)``.
    """
    strict = d * (d - 1) // 2
    rows, cols = torch.tril_indices(d, d, offset=-1, device=raw.device)
    real = raw.new_zeros(*raw.shape[:-1], d, d)
    imag = raw.new_zeros(*raw.shape[:-1], d, d)
    real[..., rows, cols] = raw[..., d : d + strict]
    imag[..., rows, cols] = raw[..., d + strict : d + 2 * strict]
    real = real + torch.diag_embed(F.softplus(raw[..., :d]) + 1e-6)
    return torch.complex(real, imag)


class ConditionalComplexNormal(ContinuousMorphism):
    """Conditional circular complex normal over ``C^d``.

    The codomain's dimension ``d`` counts complex entries; a draw is a
    complex tensor ``(..., d)``. The parameter source emits ``2 d`` real
    coordinates for the mean and ``d^2`` for a lower factor of the
    covariance.

    Parameters
    ----------
    domain : SetObject or ContinuousSpace
        Source space.
    codomain : ContinuousSpace
        Target space; its dimension is the number of complex entries.
    hidden_dim : int or Sequence[int] or None
        Hidden layer width for a neural parameter source.
    param_source : ParamSource or None
        An explicit parameter source.
    param_source_option : str or None
        A named parameter-source option.
    """

    mappable: bool = True

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:
        super().__init__(domain, codomain)
        d = codomain.dim
        self.param_source = _make_source(
            domain,
            2 * d + d * d,
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )
        self._d = d

    @property
    def support(self) -> _constraints.Constraint:
        """Complex vectors.

        Returns
        -------
        torch.distributions.constraints.Constraint
            The support.
        """
        return complex_vector

    def _get_dist(self, x: torch.Tensor) -> ComplexNormal:
        """The law at the given inputs.

        Parameters
        ----------
        x : torch.Tensor
            The inputs.

        Returns
        -------
        ComplexNormal
            The circular complex normal.
        """
        raw = self.param_source(x)
        d = self._d
        loc = torch.complex(raw[..., :d], raw[..., d : 2 * d])
        return ComplexNormal(
            loc, scale_tril=_complex_lower_factor(raw[..., 2 * d :], d)
        )

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """The log density of ``y`` given ``x``.

        Parameters
        ----------
        x : torch.Tensor
            The inputs.
        y : torch.Tensor
            Complex points, ``(..., d)``.

        Returns
        -------
        torch.Tensor
            The log densities.
        """
        return self._get_dist(x).log_prob(y)

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        """Draw by reparameterization.

        Parameters
        ----------
        x : torch.Tensor
            The inputs.
        sample_shape : torch.Size
            Leading sample axes.

        Returns
        -------
        torch.Tensor
            Complex draws, ``(*sample_shape, ..., d)``.
        """
        return self._get_dist(x).rsample(sample_shape)


class ConditionalComplexWishart(ContinuousMorphism):
    """Conditional complex Wishart over ``d x d`` Hermitian matrices.

    Draws are flattened to ``d^2`` complex entries. The parameter source
    emits one coordinate for the degrees of freedom, above ``d - 1``
    through a softplus, and ``d^2`` for a lower factor of the scale.

    Parameters
    ----------
    domain : SetObject or ContinuousSpace
        Source space.
    codomain : ContinuousSpace
        Target space; its dimension is the matrix size ``d``.
    hidden_dim : int or Sequence[int] or None
        Hidden layer width for a neural parameter source.
    param_source : ParamSource or None
        An explicit parameter source.
    param_source_option : str or None
        A named parameter-source option.
    """

    mappable: bool = True

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:
        super().__init__(domain, codomain)
        d = codomain.dim
        self.param_source = _make_source(
            domain,
            1 + d * d,
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )
        self._d = d

    @property
    def support(self) -> _constraints.Constraint:
        """Hermitian positive-definite matrices.

        Returns
        -------
        torch.distributions.constraints.Constraint
            The support.
        """
        return hermitian_positive_definite

    def _get_dist(self, x: torch.Tensor) -> ComplexWishart:
        """The law at the given inputs.

        Parameters
        ----------
        x : torch.Tensor
            The inputs.

        Returns
        -------
        ComplexWishart
            The complex Wishart.
        """
        raw = self.param_source(x)
        d = self._d
        df = F.softplus(raw[..., 0]) + d
        return ComplexWishart(df, scale_tril=_complex_lower_factor(raw[..., 1:], d))

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """The log density of ``y`` given ``x``.

        Parameters
        ----------
        x : torch.Tensor
            The inputs.
        y : torch.Tensor
            Flattened Hermitian matrices, ``(..., d * d)``.

        Returns
        -------
        torch.Tensor
            The log densities.
        """
        d = self._d
        return self._get_dist(x).log_prob(y.reshape(*y.shape[:-1], d, d))

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        """Draw by the complex Bartlett decomposition.

        Parameters
        ----------
        x : torch.Tensor
            The inputs.
        sample_shape : torch.Size
            Leading sample axes.

        Returns
        -------
        torch.Tensor
            Flattened draws, ``(*sample_shape, ..., d * d)``.
        """
        draw = self._get_dist(x).rsample(sample_shape)
        return draw.reshape(*draw.shape[:-2], self._d * self._d)


# ============================================================================
# matrix-valued: MatrixNormal (Kronecker covariance)
# ============================================================================


class ConditionalMatrixNormal(ContinuousMorphism):
    """Conditional Matrix-Normal :math:`\\mathcal{MN}(M, U, V)`.

    The matrix-Normal distribution on :math:`\\mathbb{R}^{n \\times p}`
    factorises with a Kronecker-product covariance: if
    :math:`X \\sim \\mathcal{MN}(M, U, V)` then
    :math:`\\mathrm{vec}(X) \\sim \\mathcal{N}(\\mathrm{vec}(M), V \\otimes U)`
    with :math:`U \\in \\mathbb{R}^{n \\times n}` the row covariance
    and :math:`V \\in \\mathbb{R}^{p \\times p}` the column covariance.

    Categorically, the Kronecker structure is the tensor product
    of two Gaussians; it is strictly more constrained than the
    flat :math:`np`-dim MVN that the same parameter tensor could
    carry, so the surface keeps the two families distinct (no
    auto-substitution).  Use this when the prior should express
    independent row and column correlation structure.

    The codomain's product factorisation supplies the row and
    column dimensions.  The grammar surface
    ``~ MatrixNormal(loc, row_scale, col_scale) over (dom, cod)``
    binds the first axis listed in ``over`` to the row covariance
    and the second to the column covariance.

    Parameters
    ----------
    domain : AnySpace
        Source space.
    codomain : ContinuousSpace
        Target space whose factorisation supplies ``(n, p)``.  Must
        carry a product structure of two factors; the first is the
        row axis, the second the column.
    rows : int
        Row dimension :math:`n`.
    cols : int
        Column dimension :math:`p`.
    hidden_dim : int
        Hidden layer width for the parameter network.
    """

    mappable: bool = True

    event_rank: int = 2

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        rows: int,
        cols: int,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:
        super().__init__(domain, codomain)
        self._rows = int(rows)
        self._cols = int(cols)
        n_loc = self._rows * self._cols
        n_row_tril = self._rows * (self._rows + 1) // 2
        n_col_tril = self._cols * (self._cols + 1) // 2
        self._n_loc = n_loc
        self._n_row_tril = n_row_tril
        self._n_col_tril = n_col_tril
        self.param_source = _make_source(
            domain,
            n_loc + n_row_tril + n_col_tril,
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )

    def _get_dist(self, x: torch.Tensor) -> MatrixNormal:
        """The matrix normal the parameter source gives at an input.

        Parameters
        ----------
        x : torch.Tensor
            The input.

        Returns
        -------
        MatrixNormal
            The distribution, with row and column covariances built from
            the source's lower-triangular factors.
        """
        raw = self.param_source(x)
        n, p = self._rows, self._cols
        offset = 0
        loc_flat = raw[..., offset : offset + self._n_loc]
        offset += self._n_loc
        row_raw = raw[..., offset : offset + self._n_row_tril]
        offset += self._n_row_tril
        col_raw = raw[..., offset : offset + self._n_col_tril]
        U_chol = _positive_tril(row_raw, n)
        V_chol = _positive_tril(col_raw, p)
        return MatrixNormal(
            loc_flat.reshape(*loc_flat.shape[:-1], n, p),
            row_scale_tril=U_chol,
            col_scale_tril=V_chol,
        )

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """The log density of a matrix at an input.

        Parameters
        ----------
        x : torch.Tensor
            The input.
        y : torch.Tensor
            The matrix, ``(..., n, p)`` or flattened row-major
            ``(..., n * p)``.

        Returns
        -------
        torch.Tensor
            The log densities.
        """
        if y.dim() < 2 or y.shape[-2:] != (self._rows, self._cols):
            y = y.reshape(*y.shape[:-1], self._rows, self._cols)
        return self._get_dist(x).log_prob(y)

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        """Draw a matrix at an input.

        Parameters
        ----------
        x : torch.Tensor
            The input.
        sample_shape : torch.Size
            Leading sample axes.

        Returns
        -------
        torch.Tensor
            The draws, ``(*sample_shape, ..., n, p)``.
        """
        return self._get_dist(x).rsample(sample_shape)


# ============================================================================
# matrix-valued: InverseWishart
# ============================================================================


class ConditionalInverseWishart(ContinuousMorphism):
    """Conditional Inverse-Wishart over positive-definite matrices.

    Conjugate prior for the covariance of a multivariate normal.
    Realised as a deterministic inversion of a Wishart sample so
    autograd flows; equivalent in distribution to drawing
    :math:`\\Sigma^{-1} \\sim \\mathcal{W}(\\nu, V^{-1})` and
    inverting.  See Gelman et al. (2013) §3.6 for the conjugacy
    statement.

    Parameters
    ----------
    domain : AnySpace
        Source space.
    codomain : ContinuousSpace
        Target space whose ``dim`` is the matrix size :math:`d`.
    hidden_dim : int
        Hidden layer width for the parameter network.
    """

    mappable: bool = True

    event_rank: int = 2

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:
        super().__init__(domain, codomain)
        d = codomain.dim
        n_tril = d * (d + 1) // 2
        self._d = d
        self._n_tril = n_tril
        self.param_source = _make_source(
            domain,
            1 + n_tril,
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )

    @property
    def support(self) -> _constraints.Constraint:
        return _constraints.positive_definite

    def _get_dist(self, x: torch.Tensor) -> InverseWishart:
        """The inverse Wishart the parameter source gives at an input.

        Parameters
        ----------
        x : torch.Tensor
            The input.

        Returns
        -------
        InverseWishart
            The distribution, with degrees of freedom above ``d - 1``.
        """
        raw = self.param_source(x)
        d = self._d
        # df must exceed d - 1.
        df = F.softplus(raw[..., 0]) + d
        # The draw is the inverse of a Wishart draw with scale factor L.
        return InverseWishart(df, _positive_tril(raw[..., 1:], int(d)))

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """The log density of a matrix at an input.

        Parameters
        ----------
        x : torch.Tensor
            The input.
        y : torch.Tensor
            The matrix, ``(..., d, d)`` or flattened ``(..., d * d)``.

        Returns
        -------
        torch.Tensor
            The log densities.
        """
        d = self._d
        if y.dim() < 2 or y.shape[-2:] != (d, d):
            y = y.reshape(*y.shape[:-1], d, d)
        return self._get_dist(x).log_prob(y)

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        """Draw a matrix at an input.

        Parameters
        ----------
        x : torch.Tensor
            The input.
        sample_shape : torch.Size
            Leading sample axes.

        Returns
        -------
        torch.Tensor
            The draws, flattened row-major to ``(..., d * d)``.
        """
        sigma = self._get_dist(x).rsample(sample_shape)
        return sigma.reshape(*sigma.shape[:-2], self._d * self._d)


# ============================================================================
# optional: GeneralizedPareto (may not be in all torch versions)
# ============================================================================

# ============================================================================
# discrete-valued conditional distributions
# ============================================================================


class ConditionalBernoulli(ContinuousMorphism):
    """Conditional Bernoulli: continuous probability -> discrete truth value.

    Takes a continuous input x and produces learnable logits that
    parameterize a Bernoulli distribution. The output is a discrete
    sample in {0, 1}, returned as a LongTensor.

    This is the key bridge used in PDS (Grove & White) for the
    ``Bern x`` pattern, where a LogitNormal draw x in (0,1)
    parameterizes a Bernoulli over truth values.

    The codomain must be a FinSet of size 2 (representing {False, True}
    or {0, 1}).

    Note
    ----
    Sampling from Bernoulli is NOT reparameterizable. Gradients
    do not flow through the discrete samples. Use score function
    estimators (REINFORCE) or the Gumbel-Softmax trick if
    differentiable samples are needed.

    Parameters
    ----------
    domain : SetObject or ContinuousSpace
        Source space (typically UnitInterval or a FinSet).
    codomain : SetObject
        Target FinSet of size 2.
    hidden_dim : int
        Hidden layer width for neural parameter source.
    """

    mappable: bool = True

    def __init__(
        self,
        domain: AnySpace,
        codomain: AnySpace,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:
        if not isinstance(codomain, SetObject) or codomain.size != 2:
            raise ValueError(
                f"ConditionalBernoulli requires a FinSet(2) codomain, got {codomain!r}"
            )

        super().__init__(domain, codomain)

        # one logit per input
        self.param_source = _make_source(
            domain,
            1,
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )

    def _get_probs(self, x: torch.Tensor) -> torch.Tensor:
        """Compute Bernoulli probabilities from input.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor.

        Returns
        -------
        torch.Tensor
            Probabilities. Shape (batch,).
        """
        logits = self.param_source(x).squeeze(-1)  # (batch,)
        return torch.sigmoid(logits)

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Log-probability of discrete output y given input x.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor.
        y : torch.Tensor
            Discrete output in {0, 1}. Shape (batch,).

        Returns
        -------
        torch.Tensor
            Log-probabilities. Shape (batch,).
        """
        probs = self._get_probs(x)
        dist = D.Bernoulli(probs=probs)
        return dist.log_prob(y.float())

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        """Sample from Bernoulli (not reparameterizable).

        Parameters
        ----------
        x : torch.Tensor
            Input tensor.
        sample_shape : torch.Size
            Additional leading sample dimensions.

        Returns
        -------
        torch.Tensor
            Discrete samples in {0, 1}. Shape (*sample_shape, batch).
        """
        probs = self._get_probs(x)
        dist = D.Bernoulli(probs=probs)
        return dist.sample(sample_shape).long()


class ConditionalCategorical(ContinuousMorphism):
    """Conditional Categorical: continuous input -> discrete category.

    Generalizes ConditionalBernoulli to k > 2 categories.
    Takes a continuous input and produces learnable logits over k
    categories. The output is a discrete sample in {0, ..., k-1}.

    Parameters
    ----------
    domain : SetObject or ContinuousSpace
        Source space.
    codomain : SetObject
        Target FinSet of size k.
    hidden_dim : int
        Hidden layer width for neural parameter source.
    """

    mappable: bool = True

    def __init__(
        self,
        domain: AnySpace,
        codomain: AnySpace,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:
        if not isinstance(codomain, SetObject):
            raise ValueError(
                f"ConditionalCategorical requires a FinSet codomain, got {codomain!r}"
            )

        super().__init__(domain, codomain)
        self._k = codomain.size
        self.param_source = _make_source(
            domain,
            self._k,
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )

    @property
    def support(self):
        """Discrete-integer support over ``{0, …, k-1}``."""
        return _constraints.integer_interval(0, self._k - 1)

    def _get_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Compute category logits from input.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor.

        Returns
        -------
        torch.Tensor
            Logits. Shape (batch, k).
        """
        return self.param_source(x)  # (batch, k)

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Log-probability of discrete output y given input x.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor.
        y : torch.Tensor
            Discrete output in {0, ..., k-1}. Shape (batch,).

        Returns
        -------
        torch.Tensor
            Log-probabilities. Shape (batch,).
        """
        logits = self._get_logits(x)
        dist = D.Categorical(logits=logits)
        return dist.log_prob(y.long())

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        """Sample from Categorical (not reparameterizable).

        Parameters
        ----------
        x : torch.Tensor
            Input tensor.
        sample_shape : torch.Size
            Additional leading sample dimensions.

        Returns
        -------
        torch.Tensor
            Discrete samples in {0, ..., k-1}. Shape (*sample_shape, batch).
        """
        logits = self._get_logits(x)
        dist = D.Categorical(logits=logits)
        return dist.sample(sample_shape).long()


class ConditionalBinomial(ContinuousMorphism):
    """Conditional Binomial(total_count, probs(x)).

    The ``total_count`` (number of trials) is a fixed
    hyperparameter set at construction time, typical for binomial
    likelihoods where ``n`` is known per observation. Only the
    ``probs`` parameter is learnable.

    Outputs integer counts in ``{0, 1, ..., total_count}``.

    Parameters
    ----------
    domain : SetObject or ContinuousSpace
        Source space.
    codomain : ContinuousSpace
        Target space.
    total_count : int
        Number of Bernoulli trials per observation.
    hidden_dim : int
        Hidden layer width for the parameter source.
    """

    mappable: bool = True

    # Class-level transpile-time metadata. `support` is the broadest
    # interval `nonnegative_integer`; the per-instance upper bound
    # `total_count` lives on the instance and the variational guide
    # picks it up via `_total_count` for bijector construction.
    arg_constraints: dict[str, _constraints.Constraint] = dict(
        D.Binomial.arg_constraints
    )
    support: _constraints.Constraint = _constraints.nonnegative_integer  # type: ignore[assignment]

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        total_count: int = 1,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:
        _check_trial_count_source(total_count)
        if (
            isinstance(total_count, bool)
            or not isinstance(total_count, int)
            or total_count < 0
        ):
            raise ValueError(
                f"ConditionalBinomial: total_count must be a nonnegative integer, got {total_count}"
            )
        super().__init__(domain, codomain)
        d = codomain.dim
        self._d = d
        self._total_count = int(total_count)
        self.param_source = _make_source(
            domain,
            d,
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )

    def _get_dist(self, x: torch.Tensor) -> D.Binomial:
        logits = self.param_source(x)
        return ClosedBinomial(total_count=self._total_count, logits=logits)

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        dist = self._get_dist(x)
        return dist.log_prob(y).sum(dim=-1)

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        dist = self._get_dist(x)
        return dist.sample(sample_shape).long()


class ConditionalLogisticNormal(ContinuousMorphism):
    """Conditional LogisticNormal on the simplex.

    Pushes a Normal(loc(x), scale(x)) draw through the softmax
    transform to produce a simplex-valued sample. Multivariate
    analogue of `ConditionalLogitNormal`. Useful as an
    alternative to `ConditionalDirichlet` when the
    underlying simplex distribution should be Gaussian in
    logit space rather than Beta-shaped.

    Parameters
    ----------
    domain : SetObject or ContinuousSpace
        Source space.
    codomain : ContinuousSpace
        Target space; ``codomain.dim`` is the simplex dimension.
    hidden_dim : int
        Hidden layer width for the parameter source.
    """

    mappable: bool = True

    arg_constraints: dict[str, _constraints.Constraint] = dict(
        D.LogisticNormal.arg_constraints
    )
    support: _constraints.Constraint = _constraints.simplex  # type: ignore[assignment]

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:
        super().__init__(domain, codomain)
        d = codomain.dim
        # We use a Normal in (d-1)-dim space and the
        # StickBreakingTransform to land on the d-simplex.
        # torch.distributions.LogisticNormal handles this.
        self.param_source = _make_source(
            domain,
            2 * (d - 1),
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )
        self._d = d

    def _get_dist(self, x: torch.Tensor) -> D.LogisticNormal:
        raw = self.param_source(x)
        d_minus_1 = self._d - 1
        loc = raw[..., :d_minus_1]
        scale = F.softplus(raw[..., d_minus_1:]) + EPS
        return D.LogisticNormal(loc, scale)

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        dist = self._get_dist(x)
        return dist.log_prob(y)

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        dist = self._get_dist(x)
        return dist.rsample(sample_shape)


class ConditionalZeroInflatedPoisson(ContinuousMorphism):
    """Conditional ZeroInflatedPoisson(zero_prob(x), rate(x)).

    The parameter source produces `2 * codomain.dim` numbers per
    input row: the first half feeds a sigmoid to produce the
    zero-inflation probability, the second half a softplus to
    produce the Poisson rate. Outputs non-negative integer counts.
    """

    mappable: bool = True

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:
        super().__init__(domain, codomain)
        d = codomain.dim
        self._d = d
        self.param_source = _make_source(
            domain,
            2 * d,
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )

    @property
    def support(self) -> _constraints.Constraint:
        return _constraints.nonnegative_integer

    def _get_dist(self, x: torch.Tensor) -> ZeroInflatedPoisson:
        raw = self.param_source(x)
        zero_prob = torch.sigmoid(raw[..., : self._d]).clamp(EPS, 1.0 - EPS)
        rate = F.softplus(raw[..., self._d :]) + EPS
        return ZeroInflatedPoisson(zero_prob, rate)

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self._get_dist(x).log_prob(y).sum(dim=-1)

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        return self._get_dist(x).sample(sample_shape).long()


class ConditionalHurdlePoisson(ContinuousMorphism):
    """Conditional HurdlePoisson(zero_prob(x), rate(x)).

    Same parameter shape as `ConditionalZeroInflatedPoisson` but the
    two-stage hurdle log-density: a Bernoulli for zero vs positive,
    then a zero-truncated Poisson for the strictly-positive branch.
    """

    mappable: bool = True

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:
        super().__init__(domain, codomain)
        d = codomain.dim
        self._d = d
        self.param_source = _make_source(
            domain,
            2 * d,
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )

    @property
    def support(self) -> _constraints.Constraint:
        return _constraints.nonnegative_integer

    def _get_dist(self, x: torch.Tensor) -> HurdlePoisson:
        raw = self.param_source(x)
        zero_prob = torch.sigmoid(raw[..., : self._d]).clamp(EPS, 1.0 - EPS)
        rate = F.softplus(raw[..., self._d :]) + EPS
        return HurdlePoisson(zero_prob, rate)

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self._get_dist(x).log_prob(y).sum(dim=-1)

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        return self._get_dist(x).sample(sample_shape).long()


class ConditionalZeroOneInflatedBeta(ContinuousMorphism):
    """Conditional ZeroOneInflatedBeta(mu(x), phi(x), zoi(x), coi(x)).

    Parameter source emits ``4 * dim`` numbers per row: logit-mu,
    log-phi, logit-zoi, logit-coi. Used by the runtime family registry
    for ``~ ZeroOneInflatedBeta`` declarations; formula frontend
    prefers the inline ``observe ... <- ZeroOneInflatedBeta(mu, phi, zoi, coi)``.
    """

    mappable: bool = True

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:
        super().__init__(domain, codomain)
        d = codomain.dim
        self._d = d
        self.param_source = _make_source(
            domain,
            4 * d,
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )

    @property
    def support(self) -> _constraints.Constraint:
        return _constraints.unit_interval

    def _get_dist(self, x: torch.Tensor) -> ZeroOneInflatedBeta:
        raw = self.param_source(x)
        d = self._d
        mu = torch.sigmoid(raw[..., :d]).clamp(EPS, 1.0 - EPS)
        phi = F.softplus(raw[..., d : 2 * d]) + EPS
        zoi = torch.sigmoid(raw[..., 2 * d : 3 * d]).clamp(EPS, 1.0 - EPS)
        coi = torch.sigmoid(raw[..., 3 * d : 4 * d]).clamp(EPS, 1.0 - EPS)
        return ZeroOneInflatedBeta(mu, phi, zoi, coi)

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self._get_dist(x).log_prob(y.float()).sum(dim=-1)

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        return self._get_dist(x).sample(sample_shape)


class ConditionalMixtureNormal(ContinuousMorphism):
    """Conditional finite Gaussian mixture with input-driven weights,
    locations, and scales.

    The parameter source produces `3 * K` numbers per row, where
    `K` is the number of mixture components (fixed at construction).
    Weights pass through softmax, locations are emitted directly,
    scales pass through softplus + epsilon.

    The codomain is assumed scalar (1-d real); a higher-dimensional
    extension would replace `Normal` with `Independent(Normal(...), 1)`
    and triple the per-component parameter count.
    """

    mappable: bool = True

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        num_components: int = 2,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:
        if num_components < 2:
            raise ValueError(
                "ConditionalMixtureNormal: num_components must be >= 2, "
                f"got {num_components}"
            )
        super().__init__(domain, codomain)
        self._k = int(num_components)
        self.param_source = _make_source(
            domain,
            3 * self._k,
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )

    @property
    def support(self) -> _constraints.Constraint:
        return _constraints.real

    @property
    def num_components(self) -> int:
        return self._k

    def _get_dist(self, x: torch.Tensor) -> MixtureNormal:
        raw = self.param_source(x)
        weights = F.softmax(raw[..., : self._k], dim=-1)
        loc = raw[..., self._k : 2 * self._k]
        scale = F.softplus(raw[..., 2 * self._k :]) + EPS
        return MixtureNormal(weights, loc, scale)

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self._get_dist(x).log_prob(y)

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        return self._get_dist(x).sample(sample_shape)


class ConditionalOneHotCategorical(ContinuousMorphism):
    """Conditional OneHotCategorical(probs(x)).

    Generalises `ConditionalCategorical` to one-hot
    encoded outputs (vector of zeros with a single one). Useful
    as a discrete-output observation kernel where downstream
    code wants a vector rather than an integer index.

    Parameters
    ----------
    domain : SetObject or ContinuousSpace
        Source space.
    codomain : ContinuousSpace
        Target space; ``codomain.dim`` is the number of categories.
    hidden_dim : int
        Hidden layer width for the parameter source.
    """

    mappable: bool = True

    # torch's `OneHotCategorical.support` is `OneHot()`; the
    # variational guide treats it as a simplex bijector target.
    arg_constraints: dict[str, _constraints.Constraint] = dict(
        D.OneHotCategorical.arg_constraints
    )
    support: _constraints.Constraint = D.OneHotCategorical.support  # type: ignore[assignment, misc]

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:
        super().__init__(domain, codomain)
        d = codomain.dim
        self._d = d
        self.param_source = _make_source(
            domain,
            d,
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )

    def _get_dist(self, x: torch.Tensor) -> D.OneHotCategorical:
        logits = self.param_source(x)
        return D.OneHotCategorical(logits=logits)

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        dist = self._get_dist(x)
        return dist.log_prob(y.float())

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        dist = self._get_dist(x)
        return dist.sample(sample_shape).float()


class ConditionalMixture(ContinuousMorphism):
    """K-component mixture of a conditional family.

    Wraps a single conditional family class (one of the registered
    ``ConditionalX`` types) and gives it K independent
    parameterizations plus learnable mixture logits, producing

        p(y | x) = sum_k pi_k(x) * f_k(y | x)

    where each ``f_k`` is an instance of the component class and
    ``pi`` is the softmax of ``K`` learnable logits.

    Sampling is via ancestral simulation (Categorical pick + the
    chosen component's ``rsample``). ``log_prob`` evaluates the
    log-sum-exp of the per-component log-densities. The Categorical
    pick is non-reparameterizable; gradient flow through the
    weights uses the score-function path (which higher-level
    objectives like IWAE can route through).

    Parameters
    ----------
    domain : SetObject or ContinuousSpace
        Source space.
    codomain : ContinuousSpace
        Target space; matches the component family's codomain.
    component_class : type
        A ``ConditionalX`` class accepting ``(domain, codomain,
        hidden_dim)`` constructor args.
    num_components : int
        Number of mixture components.
    hidden_dim : int
        Hidden width for both the mixture-logit MLP and each
        component's parameter source.
    """

    mappable: bool = True

    # Class-level transpile-time metadata. The user-facing argument
    # is the per-component mixing probability vector; per-component
    # parameters travel through the component morphisms themselves.
    # The output `support` mirrors the first component's support and
    # is exposed at instance access via the component delegation
    # below.
    arg_constraints: dict[str, _constraints.Constraint] = {
        "weights": _constraints.simplex,
    }
    support: _constraints.Constraint = _constraints.real  # type: ignore[assignment]

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        component_class: type,
        num_components: int = 4,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:
        if num_components < 2:
            raise ValueError(
                f"ConditionalMixture: num_components must be >= 2, got {num_components}"
            )
        super().__init__(domain, codomain)
        self._K = int(num_components)
        self._components = torch.nn.ModuleList(
            [component_class(domain, codomain, hidden_dim) for _ in range(self._K)]
        )
        self.mixture_logits = _make_source(
            domain,
            self._K,
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )

    def _log_weights(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.mixture_logits(x)
        return torch.log_softmax(logits, dim=-1)

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        log_w = self._log_weights(x)
        per_comp = torch.stack(
            [comp.log_prob(x, y) for comp in self._components], dim=-1
        )
        return torch.logsumexp(log_w + per_comp, dim=-1)

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        log_w = self._log_weights(x)
        cat = D.Categorical(logits=log_w)
        comp_idx = cat.sample(sample_shape)  # (*sample_shape, batch)
        # Draw from every component, then gather along a new K axis.
        comp_samples = torch.stack(
            [comp.rsample(x, sample_shape) for comp in self._components],
            dim=-1,
        )
        # ``comp_samples`` has shape ``(*sample_shape, batch, *event,
        # K)``. Broadcast ``comp_idx`` (shape ``(*sample_shape,
        # batch)``) to match every event axis with size 1 then 1 on
        # the K axis, so the final gather picks one element per
        # batch row.
        idx = comp_idx
        for _ in range(comp_samples.dim() - 1 - idx.dim()):
            idx = idx.unsqueeze(-1)
        idx = idx.unsqueeze(-1)  # K-axis broadcast dim
        idx = idx.expand(*comp_samples.shape[:-1], 1)
        return comp_samples.gather(-1, idx).squeeze(-1)


class ConditionalIndependent(ContinuousMorphism):
    """Reinterpret the trailing batch dimension of a base conditional
    family as an event dimension.

    Equivalent to wrapping the base distribution in
    `torch.distributions.Independent` with
    ``reinterpreted_batch_ndims = 1``. Used to make per-element
    independence explicit when a downstream guide wants to score
    a vector-valued observation as a single event.

    Parameters
    ----------
    base : ContinuousMorphism
        The base conditional family. The wrapped distribution sums
        the base's per-element log-probabilities along the last
        axis to score a vector-valued observation.
    """

    mappable: bool = True

    # Class-level transpile-time metadata. Argument-shape constraints
    # are empty: the wrapped morphism's parameters surface through
    # the base reference. `support` defaults to `real` at the class
    # level; the wrapped base's support is recoverable via the
    # `_base` attribute at instance access time.
    arg_constraints: dict[str, _constraints.Constraint] = {}
    support: _constraints.Constraint = _constraints.real  # type: ignore[assignment]

    def __init__(self, base: ContinuousMorphism) -> None:
        super().__init__(base.domain, base.codomain)
        self._base = base

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # The base's log_prob already sums along the last axis for
        # ``_IndependentConditional``; ``Independent`` adds the
        # explicit reinterpretation for any base.
        lp = self._base.log_prob(x, y)
        if lp.dim() > 1:
            return lp.sum(dim=-1)
        return lp

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        return self._base.rsample(x, sample_shape)


class ConditionalTransformed(ContinuousMorphism):
    """A base conditional family composed with a chain of bijectors.

    Equivalent to `torch.distributions.TransformedDistribution`
    lifted to ContinuousMorphism. The ``transforms`` are applied in
    forward order to ``rsample`` outputs; ``log_prob`` includes the
    log-determinant Jacobian correction.

    Parameters
    ----------
    base : ContinuousMorphism
        Base conditional family.
    transforms : list of torch.distributions.Transform
        Bijectors applied in forward order. Each must implement
        ``__call__``, ``inv``, and ``log_abs_det_jacobian``.
    """

    mappable: bool = True

    # Class-level transpile-time metadata. Argument-shape constraints
    # are empty: the wrapped morphism's parameters surface through
    # the base reference and each transform exposes its own
    # `domain` / `codomain` constraint. `support` defaults to `real`
    # at the class level; the composed transforms' codomain
    # constraint is recoverable via the `_transforms` attribute at
    # instance access time.
    arg_constraints: dict[str, _constraints.Constraint] = {}
    support: _constraints.Constraint = _constraints.real  # type: ignore[assignment]

    def __init__(
        self,
        base: ContinuousMorphism,
        transforms: list,
    ) -> None:
        super().__init__(base.domain, base.codomain)
        self._base = base
        self._transforms = list(transforms)

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        z = self._base.rsample(x, sample_shape)
        for tf in self._transforms:
            z = tf(z)
        return z

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # Invert the transforms to recover the base sample, then
        # accumulate the log-det-Jacobian corrections.
        z = y
        log_det = torch.zeros(
            y.shape[:-1] if y.dim() > 1 else (1,),
            device=y.device,
            dtype=y.dtype,
        )
        for tf in reversed(self._transforms):
            z_prev = tf.inv(z)
            ldj = tf.log_abs_det_jacobian(z_prev, z)
            if ldj.dim() > log_det.dim():
                ldj = ldj.sum(dim=tuple(range(log_det.dim(), ldj.dim())))
            log_det = log_det + ldj
            z = z_prev
        return self._base.log_prob(x, z) - log_det


class ConditionalLKJCholesky(ContinuousMorphism):
    """Conditional LKJCholesky(dim, concentration(x)).

    Produces lower-triangular Cholesky factors of correlation
    matrices on the LKJ distribution (Lewandowski-Kurowicka-Joe
    2009, doi:10.1016/j.jmva.2009.04.008). The matrix dimension
    is taken from ``codomain.dim``; only the concentration parameter
    is learnable. Draws use the onion method of that paper (section
    3.2), the construction the QIEC reference machine also draws by,
    so every off-diagonal correlation ``r`` in dimension ``d`` has
    ``(r + 1) / 2 ~ Beta(eta - 1 + d / 2, eta - 1 + d / 2)``.

    Parameters
    ----------
    domain : SetObject or ContinuousSpace
        Source space.
    codomain : ContinuousSpace
        Target space; ``codomain.dim`` is the correlation-matrix size.
    hidden_dim : int
        Hidden layer width for the parameter source.
    param_source : ParamSource or None
        A prebuilt source of the concentration's raw value.
    param_source_option : str or None
        The named parameter-source kind to build.

    Raises
    ------
    TypeError
        If ``codomain.dim`` is not an integer.
    """

    mappable: bool = True

    arg_constraints: dict[str, _constraints.Constraint] = {
        "concentration": _constraints.positive
    }
    support: _constraints.Constraint = _constraints.corr_cholesky  # type: ignore[assignment]

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:
        super().__init__(domain, codomain)
        matrix_dim = codomain.dim
        if not isinstance(matrix_dim, int):
            raise TypeError(
                "ConditionalLKJCholesky needs a codomain with an integer "
                f"dimension, got {matrix_dim!r}"
            )
        self._matrix_dim = matrix_dim
        self.param_source = _make_source(
            domain,
            1,
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )

    def _get_dist(self, x: torch.Tensor) -> OnionLKJCholesky:
        """The LKJ distribution at an input.

        Parameters
        ----------
        x : torch.Tensor
            The input the concentration is computed from.

        Returns
        -------
        OnionLKJCholesky
            The prior over ``dim``-by-``dim`` Cholesky factors, one batch
            entry per input row.
        """
        raw = self.param_source(x)
        concentration = F.softplus(raw.squeeze(-1)) + 0.1
        return OnionLKJCholesky(dim=self._matrix_dim, concentration=concentration)

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        dist = self._get_dist(x)
        return dist.log_prob(y)

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        """Draw one Cholesky factor per input row, by the onion method.

        The factors are differentiable in the concentration, and so in the
        parameter source, through implicitly reparameterized Beta draws.

        Parameters
        ----------
        x : torch.Tensor
            The input the concentration is computed from.
        sample_shape : torch.Size
            Leading sample dimensions.

        Returns
        -------
        torch.Tensor
            Factors of shape ``(*sample_shape, batch, dim, dim)``.
        """
        dist = self._get_dist(x)
        return dist.rsample(sample_shape)


# ============================================================================
# Gaussian process: covariance kernel evaluated at input locations
# ============================================================================


_GP_HYPERPARAMETER_TRANSFORM = "softplus"
"""The transform from a ``GP`` hyperparameter's raw value to its value."""


class ConditionalGaussianProcess(ContinuousMorphism):
    """The ``GP`` law as a kernel from input locations to function values.

    A [Gaussian process](https://en.wikipedia.org/wiki/Gaussian_process)
    gives its values at input locations ``x_1, ..., x_N`` in
    ``R^D`` the multivariate normal law with mean zero and covariance
    ``amplitude^2 exp(-|x_i - x_j|^2 / (2 length_scale^2))`` plus
    [`GAUSSIAN_PROCESS_JITTER`][quivers.qiec.families.GAUSSIAN_PROCESS_JITTER]
    on the diagonal, the law
    [`GaussianProcess`][quivers.continuous._gaussian_process.GaussianProcess]
    builds. As a morphism it maps the ``N`` locations, one row of ``D``
    features each, to that law on ``R^N``.

    The length scale and amplitude are learned: each is the registered
    ``softplus`` transform of a raw parameter, ``param_length_scale``
    and ``param_amplitude``, which are the values a program's
    ``{name}_param_length_scale`` and ``{name}_param_amplitude`` inputs
    hold on the reference machine.

    Reference: Rasmussen & Williams (2006),
    [Gaussian Processes for Machine Learning](http://www.gaussianprocess.org/gpml/).

    Parameters
    ----------
    domain : SetObject or ContinuousSpace
        Source space. Its ``dim`` is the number of features ``D`` of
        one location.
    codomain : ContinuousSpace
        Target space. Its ``dim`` is the number of input locations
        ``N`` at which the process is evaluated.
    length_scale : float
        The initial length scale, positive.
    amplitude : float
        The initial amplitude, positive.

    Raises
    ------
    ValueError
        If an initial hyperparameter is not positive.
    """

    mappable: bool = True

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        length_scale: float = 1.0,
        amplitude: float = 1.0,
    ) -> None:
        super().__init__(domain, codomain)
        for label, value in (("length_scale", length_scale), ("amplitude", amplitude)):
            if not value > 0.0:
                raise ValueError(
                    f"ConditionalGaussianProcess: {label} must be > 0, got {value!r}"
                )
        self._transform = resolve_transform(_GP_HYPERPARAMETER_TRANSFORM)
        self._n = codomain.dim
        dtype = torch.get_default_dtype()
        self.param_length_scale = torch.nn.Parameter(
            self._transform.inverse(torch.tensor(float(length_scale), dtype=dtype))
        )
        self.param_amplitude = torch.nn.Parameter(
            self._transform.inverse(torch.tensor(float(amplitude), dtype=dtype))
        )

    @property
    def length_scale(self) -> torch.Tensor:
        """The current length scale, the transform of its raw parameter."""
        return self._transform.forward(self.param_length_scale)

    @property
    def amplitude(self) -> torch.Tensor:
        """The current amplitude, the transform of its raw parameter."""
        return self._transform.forward(self.param_amplitude)

    def law(self, x: torch.Tensor) -> GaussianProcess:
        """The ``GP`` law at input locations.

        Parameters
        ----------
        x : torch.Tensor
            The locations, of shape ``(..., N, D)``.

        Returns
        -------
        GaussianProcess
            The law of the function values at the locations.

        Raises
        ------
        ValueError
            If ``x`` is not ``N`` rows of features.
        """
        if x.dim() < 2 or x.shape[-2] != self._n:
            raise ValueError(
                "ConditionalGaussianProcess: input must have shape "
                f"(..., N, D) with N={self._n}; got tensor of shape {tuple(x.shape)}"
            )
        # The transform runs at the locations' precision, so a float64 run
        # reads the raw values without a float32 rounding of the softplus.
        return GaussianProcess(
            self._transform.forward(self.param_length_scale.to(x.dtype)),
            self._transform.forward(self.param_amplitude.to(x.dtype)),
            x,
        )

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """The log density of function values at input locations.

        Parameters
        ----------
        x : torch.Tensor
            The locations, of shape ``(..., N, D)``.
        y : torch.Tensor
            The function values, of shape ``(..., N)``.

        Returns
        -------
        torch.Tensor
            The log density, of the batch shape.
        """
        return self.law(x).log_prob(y)

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        """Draw function values at input locations.

        Parameters
        ----------
        x : torch.Tensor
            The locations, of shape ``(..., N, D)``.
        sample_shape : torch.Size
            The leading shape of the draws.

        Returns
        -------
        torch.Tensor
            The draws, of shape ``sample_shape + batch + (N,)``.
        """
        return self.law(x).rsample(sample_shape)


# ============================================================================
# Horseshoe: global-local shrinkage prior with closed-form marginal density
# ============================================================================


class ConditionalHorseshoe(ContinuousMorphism):
    """Carvalho-Polson-Scott horseshoe prior.

    The [horseshoe prior](https://doi.org/10.1093/biomet/asq017) places
    a global-local shrinkage structure on each coordinate:

    .. code-block:: text

       tau = scale                       positive learnable global parameter
       lambda_d ~ HalfCauchy(1)            for d = 1, ..., D
       beta_d | tau, lambda_d ~ Normal(0, tau * lambda_d)

    The global scale is a module parameter; it is not a sampled hyperprior.
    Formula ``RegularizedHorseshoe`` priors instead emit explicit global,
    local, and slab latent sites. The marginal density of ``beta_d`` after
    integrating the local scale ``lambda_d`` is
    ``exp(u) E1(u) / (tau sqrt(2 pi^3))`` with ``u = beta_d^2 / (2 tau^2)``
    and ``E1`` the exponential integral
    (`quivers.continuous._horseshoe.horseshoe_log_prob`).

    Reference: Carvalho, Polson & Scott (2010),
    [The horseshoe estimator for sparse signals](https://doi.org/10.1093/biomet/asq017).

    Parameters
    ----------
    domain : SetObject or ContinuousSpace
        Source space. The prior is conditionally independent of ``x``;
        ``x`` only carries the batch shape.
    codomain : ContinuousSpace
        Target space. Its ``dim`` is the coordinate count ``D``.
    scale : float
        Initial global shrinkage ``tau`` (positive; learnable).
    """

    mappable: bool = True

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        scale: float = 1.0,
    ) -> None:
        super().__init__(domain, codomain)
        if scale <= 0.0:
            raise ValueError(f"ConditionalHorseshoe: scale must be > 0, got {scale!r}")
        self._d = codomain.dim
        inv_softplus_scale = math.log(math.expm1(scale))
        self._raw_scale = torch.nn.Parameter(
            torch.tensor(inv_softplus_scale, dtype=torch.get_default_dtype())
        )

    @property
    def scale(self) -> torch.Tensor:
        """Current (positive) global shrinkage ``tau``."""
        return F.softplus(self._raw_scale) + EPS

    def _batch_shape(self, x: torch.Tensor) -> torch.Size:
        """Infer the batch shape from ``x``: discrete domains have
        ``x.shape`` directly, continuous domains drop the trailing
        feature dim."""
        if x.dtype in (torch.long, torch.int, torch.int32, torch.int64):
            return x.shape
        if x.dim() == 0:
            return torch.Size(())
        return x.shape[:-1]

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        batch = self._batch_shape(x)
        shape = torch.Size(sample_shape) + batch + (self._d,)
        tau = self.scale
        half_cauchy_local = D.HalfCauchy(
            torch.ones((), dtype=tau.dtype, device=tau.device)
        )
        lam = half_cauchy_local.rsample(shape)
        z = torch.randn(shape, dtype=tau.dtype, device=tau.device)
        return tau * lam * z

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """The closed-form marginal log density, summed over coordinates.

        Parameters
        ----------
        x : torch.Tensor
            Input, which carries only the batch shape.
        y : torch.Tensor
            Points of shape ``(..., D)``.

        Returns
        -------
        torch.Tensor
            Log densities of shape ``(...)``.
        """
        return horseshoe_log_prob(y, self.scale.to(y.dtype)).sum(dim=-1)


class ConditionalLearnedOrderedLogistic(ContinuousMorphism):
    """Conditional OrderedLogistic(predictor(x), cutpoints(x)), cutpoints learned.

    This is the morphism a ``~ OrderedLogistic`` declaration compiles to.
    [`ConditionalOrderedLogistic`][quivers.continuous.ordered.ConditionalOrderedLogistic]
    is the variant that takes its cutpoints explicitly.

    The continuous input drives a parameter source that produces
    `1 + (K - 1)` numbers: one real predictor and a `K - 1` cutpoint
    vector. The cutpoints are passed through a strictly-monotonic
    transform (first entry free, subsequent entries via cumulative
    softplus) so the cumulative-link contract `c_0 < c_1 < ... <
    c_{K-2}` is satisfied unconditionally.

    Outputs integer categories in `{0, ..., K - 1}` where `K =
    codomain.size`.

    Parameters
    ----------
    domain : AnySpace
        Source space.
    codomain : AnySpace
        A finite set of at least two ordered categories.
    hidden_dim : int or sequence of int
        Hidden widths, read only by a source that has hidden layers.
    param_source, param_source_option
        Select the parameter source directly, or by the DSL's
        ``[param_source=...]`` text.

    Raises
    ------
    ValueError
        If the codomain is not a finite set of at least two categories.
    """

    mappable: bool = True

    def __init__(
        self,
        domain: AnySpace,
        codomain: AnySpace,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:
        if not isinstance(codomain, SetObject):
            raise ValueError(
                "ConditionalLearnedOrderedLogistic requires a FinSet codomain, "
                f"got {codomain!r}"
            )
        if codomain.size < 2:
            raise ValueError(
                "ConditionalLearnedOrderedLogistic requires K >= 2 categories, "
                f"got codomain.size = {codomain.size}"
            )
        super().__init__(domain, codomain)
        self._k = codomain.size
        self.param_source = _make_source(
            domain,
            1 + (self._k - 1),
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )

    @property
    def support(self) -> _constraints.Constraint:
        return _constraints.integer_interval(0, self._k - 1)

    def _get_dist(self, x: torch.Tensor) -> OrderedLogistic:
        raw = self.param_source(x)
        predictor = raw[..., 0]
        cut_raw = raw[..., 1:]
        first = cut_raw[..., :1]
        rest = F.softplus(cut_raw[..., 1:]) + EPS
        cutpoints = torch.cat([first, first + torch.cumsum(rest, dim=-1)], dim=-1)
        return OrderedLogistic(predictor, cutpoints)

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self._get_dist(x).log_prob(y.long())

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        return self._get_dist(x).sample(sample_shape).long()


# ============================================================================
# optional: generalized Pareto (requires recent torch)
# ============================================================================

try:
    from quivers.continuous._generalized_pareto import GeneralizedPareto as _GPD

    class ConditionalGeneralizedPareto(ContinuousMorphism):
        """Conditional generalized Pareto distribution.

        Parameters
        ----------
        domain : SetObject or ContinuousSpace
            Source space.
        codomain : ContinuousSpace
            Target space.
        hidden_dim : int or sequence of int
            Hidden widths, read only by a source that has hidden layers.
        param_source, param_source_option
            Select the parameter source directly, or by the DSL's
            ``[param_source=...]`` text.
        """

        mappable: bool = True

        def __init__(
            self,
            domain: AnySpace,
            codomain: ContinuousSpace,
            hidden_dim: int | Sequence[int] | None = None,
            param_source: ParamSource | None = None,
            param_source_option: str | None = None,
        ) -> None:
            super().__init__(domain, codomain)
            d = codomain.dim
            # loc + scale + concentration
            self.param_source = _make_source(
                domain,
                3 * d,
                hidden_dim,
                param_source=param_source,
                param_source_option=param_source_option,
            )
            self._d = d

        def _get_dist(self, x: torch.Tensor) -> D.GeneralizedPareto:
            raw = self.param_source(x)
            d = self._d
            loc = raw[..., :d]
            scale = F.softplus(raw[..., d : 2 * d]) + EPS
            concentration = raw[..., 2 * d :]
            return _GPD(loc, scale, concentration)

        def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            dist = self._get_dist(x)
            return dist.log_prob(y).sum(dim=-1)

        def rsample(
            self,
            x: torch.Tensor,
            sample_shape: torch.Size = torch.Size(),
        ) -> torch.Tensor:
            dist = self._get_dist(x)
            return dist.rsample(sample_shape)

    _HAS_GPD = True

except AttributeError:
    _HAS_GPD = False


# ============================================================================
# FamilySpec registrations for hand-written classes
# ============================================================================
#
# The factory-generated families (Cauchy, Laplace, ..., VonMises) are
# registered inside `_make_family`. The hand-written specials
# below (Normal, LogitNormal, Beta, TruncatedNormal, Dirichlet, Uniform,
# MultivariateNormal, LowRankMVN, RelaxedBernoulli,
# RelaxedOneHotCategorical, Wishart, Bernoulli, Categorical) require
# explicit registration. Each `FamilySpec` records the same
# canonical info the factory-generated ones do; the
# ``conditional_class_override`` field carries the hand-written class
# so the unified catalog can build a ConditionalX from any DSL name.


_register_family(
    FamilySpec(
        name="BernsteinHazard",
        dist_class=BernsteinHazard,
        params=(
            ParamSpec(name="breaks", transform="id", kind="vector"),
            ParamSpec(name="controls", transform="id"),
            ParamSpec(name="rate", transform="softplus"),
        ),
        support=stated_support("BernsteinHazard"),
        output_kind="independent",
        conditional_class_override=ConditionalBernsteinHazard,
    )
)


_register_family(
    FamilySpec(
        name="Normal",
        dist_class=D.Normal,
        params=(
            ParamSpec(name="loc", transform="id"),
            ParamSpec(name="scale", transform="softplus"),
        ),
        support=stated_support("Normal"),
        output_kind="independent",
        docstring="Conditional Normal(loc(x), scale(x)).",
        conditional_class_override=ConditionalNormal,
        log_density=normal_log_density,
        nan_propagating=frozenset({"loc", "scale"}),
        finite_proves=frozenset({"loc", "scale"}),
        kernel_heads=(
            KernelHead(parameter="loc"),
            KernelHead(parameter="scale", transform="exp_floor"),
        ),
    )
)

_register_family(
    FamilySpec(
        name="LogitNormal",
        dist_class=D.TransformedDistribution,
        params=(
            ParamSpec(name="mu", transform="id"),
            ParamSpec(name="sigma", transform="softplus"),
        ),
        support=stated_support("LogitNormal"),
        output_kind="independent",
        docstring="LogitNormal(mu(x), sigma(x)) — Normal pushed through sigmoid.",
        conditional_class_override=ConditionalLogitNormal,
        kernel_heads=(
            KernelHead(parameter="loc"),
            KernelHead(parameter="scale", transform="exp_floor"),
        ),
    )
)

_register_family(
    FamilySpec(
        name="Beta",
        dist_class=D.Beta,
        log_density=distribution_log_density(
            D.Beta, ("concentration1", "concentration0")
        ),
        nan_propagating=frozenset({"concentration1", "concentration0"}),
        params=(
            ParamSpec(name="concentration1", transform="softplus_shifted"),
            ParamSpec(name="concentration0", transform="softplus_shifted"),
        ),
        support=stated_support("Beta"),
        output_kind="independent",
        docstring="Conditional Beta(alpha(x), beta(x)) on (0, 1).",
        conditional_class_override=ConditionalBeta,
    )
)

_register_family(
    FamilySpec(
        name="TruncatedNormal",
        dist_class=D.Normal,  # surrogate; inline path handles truncation
        params=(
            ParamSpec(name="mu", transform="id"),
            ParamSpec(name="sigma", transform="softplus"),
        ),
        support=stated_support("TruncatedNormal"),
        output_kind="independent",
        docstring="TruncatedNormal(mu(x), sigma(x), low, high) — Normal truncated to [low, high].",
        conditional_class_override=ConditionalTruncatedNormal,
    )
)

_register_family(
    FamilySpec(
        name="Dirichlet",
        dist_class=D.Dirichlet,
        log_density=distribution_log_density(D.Dirichlet, ("concentration",)),
        nan_propagating=frozenset({"concentration"}),
        params=(
            ParamSpec(
                name="concentration", transform="softplus_shifted", kind="vector"
            ),
        ),
        support=stated_support("Dirichlet"),
        output_kind="vector",
        docstring="Conditional Dirichlet(alpha(x)) on the simplex.",
        conditional_class_override=ConditionalDirichlet,
    )
)

_register_family(
    FamilySpec(
        name="GroupLaplace",
        dist_class=GroupLaplace,
        log_density=distribution_log_density(GroupLaplace, ("loc", "scale")),
        nan_propagating=frozenset({"loc", "scale"}),
        params=(
            ParamSpec(name="loc", transform="id", kind="vector"),
            ParamSpec(name="scale", transform="softplus"),
        ),
        support=stated_support("GroupLaplace"),
        output_kind="vector",
        docstring="Conditional GroupLaplace(mu(x), b(x)) on a real vector.",
        conditional_class_override=ConditionalGroupLaplace,
    )
)

_register_family(
    FamilySpec(
        name="GaussianMarkov",
        dist_class=GaussianMarkov,
        params=(
            ParamSpec(name="loc", transform="id", kind="vector"),
            ParamSpec(name="rows", transform="id", kind="vector"),
            ParamSpec(name="cols", transform="id", kind="vector"),
            ParamSpec(name="values", transform="id", kind="vector"),
            ParamSpec(name="null_space", transform="id", kind="vector"),
            ParamSpec(name="constraint_matrix", transform="id", kind="vector"),
            ParamSpec(name="constraint_value", transform="id", kind="vector"),
        ),
        support=stated_support("GaussianMarkov"),
        output_kind="vector",
        conditional_class_override=ConditionalGaussianMarkov,
    )
)

_register_family(
    FamilySpec(
        name="ArmaSeries",
        dist_class=ArmaSeries,
        params=(
            ParamSpec(name="loc", transform="id", kind="vector"),
            ParamSpec(name="scale", transform="softplus"),
            ParamSpec(name="ar", transform="id", kind="vector"),
            ParamSpec(name="ma", transform="id", kind="vector"),
            ParamSpec(name="white", transform="id", inline_bounds=(0.0, math.inf)),
            ParamSpec(name="observed", transform="id", kind="vector"),
            ParamSpec(name="first", transform="id", kind="vector"),
            ParamSpec(name="df", transform="softplus"),
        ),
        support=stated_support("ArmaSeries"),
        output_kind="vector",
        conditional_class_override=ConditionalArmaSeries,
        kernel_heads=(
            KernelHead(parameter="loc"),
            KernelHead(parameter="scale", transform="softplus"),
            KernelHead(parameter="ar", transform="tanh", extent=1),
        ),
    )
)

_register_family(
    FamilySpec(
        name="CovarianceSeries",
        dist_class=CovarianceSeries,
        params=(
            ParamSpec(name="loc", transform="id", kind="vector"),
            ParamSpec(name="covariance", transform="id", kind="vector"),
            ParamSpec(name="observed", transform="id", kind="vector"),
            ParamSpec(name="first", transform="id", kind="vector"),
            ParamSpec(name="df", transform="softplus"),
        ),
        support=stated_support("CovarianceSeries"),
        output_kind="vector",
        conditional_class_override=ConditionalCovarianceSeries,
        kernel_heads=(
            KernelHead(parameter="loc"),
            KernelHead(parameter="covariance", transform="softplus"),
        ),
    )
)

_register_family(
    FamilySpec(
        name="SarSeries",
        dist_class=SarSeries,
        params=(
            ParamSpec(name="loc", transform="id", kind="vector"),
            ParamSpec(name="rho", transform="id"),
            ParamSpec(name="scale", transform="softplus"),
            ParamSpec(name="rows", transform="id", kind="vector"),
            ParamSpec(name="cols", transform="id", kind="vector"),
            ParamSpec(name="values", transform="id", kind="vector"),
            ParamSpec(name="observed", transform="id", kind="vector"),
            ParamSpec(name="df", transform="softplus"),
        ),
        support=stated_support("SarSeries"),
        output_kind="vector",
        conditional_class_override=ConditionalSarSeries,
    )
)

_register_family(
    FamilySpec(
        name="MatrixNormal",
        dist_class=MatrixNormal,
        nan_propagating=frozenset({"loc"}),
        params=(
            ParamSpec(name="loc", transform="id"),
            ParamSpec(name="row_covariance", transform="id"),
            ParamSpec(name="col_covariance", transform="id"),
        ),
        support=stated_support("MatrixNormal"),
        output_kind="mvn",
        docstring="Conditional MatrixNormal(loc(x), U(x), V(x)) with Kronecker covariance.",
        conditional_class_override=ConditionalMatrixNormal,
        kernel_heads=(
            KernelHead(parameter="loc"),
            KernelHead(parameter="row_scale_tril", transform="softplus"),
            KernelHead(parameter="col_scale_tril", transform="softplus"),
        ),
    )
)

_register_family(
    FamilySpec(
        name="Uniform",
        dist_class=D.Uniform,
        params=(
            ParamSpec(name="low", transform="id"),
            ParamSpec(name="high", transform="id"),
        ),
        support=stated_support("Uniform"),
        output_kind="independent",
        docstring="Conditional Uniform(low(x), high(x)).",
        conditional_class_override=ConditionalUniform,
        log_density=uniform_log_density,
        nan_propagating=frozenset({"low", "high"}),
    )
)

_register_family(
    FamilySpec(
        name="MultivariateNormal",
        dist_class=D.MultivariateNormal,
        log_density=distribution_log_density(
            D.MultivariateNormal, ("loc", "scale_tril")
        ),
        nan_propagating=frozenset({"loc", "scale_tril"}),
        params=(
            ParamSpec(name="loc", transform="id"),
            ParamSpec(name="scale_tril", transform="id"),
        ),
        support=stated_support("MultivariateNormal"),
        output_kind="mvn",
        docstring="Conditional MultivariateNormal(loc(x), scale_tril(x)).",
        conditional_class_override=ConditionalMultivariateNormal,
        kernel_heads=(
            KernelHead(parameter="loc"),
            KernelHead(parameter="scale_tril", transform="softplus"),
        ),
    )
)

_register_family(
    FamilySpec(
        name="MultivariateStudentT",
        dist_class=MultivariateStudentT,
        log_density=distribution_log_density(
            MultivariateStudentT, ("df", "loc", "scale_tril")
        ),
        nan_propagating=frozenset({"df", "loc", "scale_tril"}),
        params=(
            ParamSpec(name="df", transform="softplus"),
            ParamSpec(name="loc", transform="id"),
            ParamSpec(name="scale_tril", transform="id"),
        ),
        support=stated_support("MultivariateStudentT"),
        output_kind="mvn",
        conditional_class_override=ConditionalMultivariateStudentT,
        kernel_heads=(
            KernelHead(parameter="loc"),
            KernelHead(parameter="scale_tril", transform="softplus"),
            KernelHead(parameter="df", transform="softplus"),
        ),
    )
)

_register_family(
    FamilySpec(
        name="AdditiveLogRatioNormal",
        dist_class=AdditiveLogRatioNormal,
        log_density=distribution_log_density(
            AdditiveLogRatioNormal, ("loc", "scale_tril"), options=("reference",)
        ),
        params=(
            ParamSpec(name="loc", transform="id"),
            ParamSpec(name="scale_tril", transform="id"),
        ),
        support=stated_support("AdditiveLogRatioNormal"),
        output_kind="mvn",
        conditional_class_override=ConditionalAdditiveLogRatioNormal,
        kernel_heads=(
            KernelHead(parameter="loc"),
            KernelHead(parameter="scale_tril", transform="softplus"),
        ),
    )
)

_register_family(
    FamilySpec(
        name="LowRankMVN",
        dist_class=LowRankMultivariateNormal,
        log_density=distribution_log_density(
            LowRankMultivariateNormal, ("loc", "cov_factor", "cov_diag")
        ),
        nan_propagating=frozenset({"loc"}),
        params=(
            ParamSpec(name="loc", transform="id"),
            ParamSpec(name="cov_factor", transform="id"),
            ParamSpec(
                name="cov_diag", transform="softplus", inline_bounds=(0.0, math.inf)
            ),
        ),
        support=stated_support("LowRankMVN"),
        output_kind="mvn",
        docstring="Conditional LowRankMVN(loc(x), W(x), D(x)) — Σ = W W^T + diag(D).",
        conditional_class_override=ConditionalLowRankMVN,
        kernel_heads=(
            KernelHead(parameter="loc"),
            KernelHead(parameter="cov_factor", extent=2, extent_option="rank"),
            KernelHead(parameter="cov_diag", transform="softplus"),
        ),
    )
)

_register_family(
    FamilySpec(
        name="RelaxedBernoulli",
        dist_class=D.RelaxedBernoulli,
        log_density=distribution_log_density(
            D.RelaxedBernoulli, ("temperature", "logits")
        ),
        nan_propagating=frozenset({"temperature"}),
        params=(
            ParamSpec(name="temperature", transform="softplus"),
            ParamSpec(name="logits", transform="id"),
        ),
        support=stated_support("RelaxedBernoulli"),
        output_kind="independent",
        docstring="RelaxedBernoulli(temperature, logits(x)) — Gumbel-softmax / continuous Bernoulli.",
        conditional_class_override=ConditionalRelaxedBernoulli,
    )
)

_register_family(
    FamilySpec(
        name="RelaxedOneHotCategorical",
        dist_class=D.RelaxedOneHotCategorical,
        params=(
            ParamSpec(name="temperature", transform="softplus"),
            ParamSpec(name="logits", transform="id", kind="vector"),
        ),
        support=stated_support("RelaxedOneHotCategorical"),
        output_kind="vector",
        docstring="RelaxedOneHotCategorical(temperature, logits(x)) — Gumbel-softmax on the simplex.",
        conditional_class_override=ConditionalRelaxedOneHotCategorical,
    )
)

_register_family(
    FamilySpec(
        name="Wishart",
        dist_class=D.Wishart,
        log_density=distribution_log_density(D.Wishart, ("df", "scale_tril")),
        nan_propagating=frozenset({"scale_tril"}),
        params=(
            ParamSpec(name="df", transform="softplus_shifted"),
            ParamSpec(name="scale_tril", transform="id"),
        ),
        support=stated_support("Wishart"),
        output_kind="matrix",
        docstring="Conditional Wishart(df(x), scale_tril(x)) — positive-definite matrices.",
        conditional_class_override=ConditionalWishart,
    )
)

_register_family(
    FamilySpec(
        name="ComplexNormal",
        dist_class=ComplexNormal,
        params=(
            ParamSpec(name="loc", transform="id"),
            ParamSpec(name="covariance_matrix", transform="id"),
        ),
        support=stated_support("ComplexNormal"),
        output_kind="mvn",
        docstring="Conditional circular ComplexNormal(loc(x), scale_tril(x)) on C^d.",
        conditional_class_override=ConditionalComplexNormal,
    )
)

_register_family(
    FamilySpec(
        name="ComplexWishart",
        dist_class=ComplexWishart,
        params=(
            ParamSpec(name="df", transform="softplus_shifted"),
            ParamSpec(name="covariance_matrix", transform="id"),
        ),
        support=stated_support("ComplexWishart"),
        output_kind="matrix",
        docstring="Conditional ComplexWishart(df(x), scale_tril(x)) on Hermitian matrices.",
        conditional_class_override=ConditionalComplexWishart,
    )
)

_register_family(
    FamilySpec(
        name="Bernoulli",
        dist_class=ClosedBernoulli,
        # The instance keeps authored logits even when their
        # probabilities round to an endpoint.
        # A success probability of zero or one is the point mass at
        # failure or success.
        params=(
            ParamSpec(name="probs", transform="sigmoid", inline_bounds=(0.0, 1.0)),
        ),
        support=stated_support("Bernoulli"),
        discrete=True,
        output_kind="categorical",
        docstring="Conditional Bernoulli(probs(x)).",
        conditional_class_override=ConditionalBernoulli,
        kernel_heads=(KernelHead(parameter="logits"),),
    )
)

_register_family(
    FamilySpec(
        name="Categorical",
        dist_class=_ValidatedCategorical,
        params=(ParamSpec(name="probs", transform="id", kind="vector"),),
        support=stated_support("Categorical"),
        discrete=True,
        output_kind="categorical",
        docstring="Conditional Categorical(probs(x)) over {0, ..., k-1}.",
        conditional_class_override=ConditionalCategorical,
        kernel_heads=(KernelHead(parameter="logits"),),
    )
)

_register_family(
    FamilySpec(
        name="Binomial",
        dist_class=ClosedBinomial,
        log_density=distribution_log_density(ClosedBinomial, ("total_count", "probs")),
        # Zero trials, or a success probability of zero or one, is a
        # point mass.
        params=(
            ParamSpec(
                name="total_count",
                transform="softplus_shifted",
                kind="integer",
                inline_bounds=(0.0, math.inf),
            ),
            ParamSpec(name="probs", transform="sigmoid", inline_bounds=(0.0, 1.0)),
        ),
        support=stated_support("Binomial"),
        discrete=True,
        output_kind="categorical",
        docstring="Conditional Binomial(n=total_count, probs(x)).",
        conditional_class_override=ConditionalBinomial,
    )
)


_register_family(
    FamilySpec(
        name="LogisticNormal",
        dist_class=D.LogisticNormal,
        log_density=distribution_log_density(D.LogisticNormal, ("loc", "scale")),
        nan_propagating=frozenset({"loc", "scale"}),
        params=(
            ParamSpec(name="loc", transform="id"),
            ParamSpec(name="scale", transform="softplus"),
        ),
        support=stated_support("LogisticNormal"),
        output_kind="vector",
        docstring="Conditional LogisticNormal(loc(x), scale(x)) on the simplex.",
        conditional_class_override=ConditionalLogisticNormal,
    )
)


_register_family(
    FamilySpec(
        name="OneHotCategorical",
        dist_class=D.OneHotCategorical,
        params=(ParamSpec(name="logits", transform="id", kind="vector"),),
        support=stated_support("OneHotCategorical"),
        discrete=False,  # vector output, not integer-scalar
        output_kind="vector",
        docstring="Conditional OneHotCategorical(logits(x)) — one-hot vector output.",
        conditional_class_override=ConditionalOneHotCategorical,
    )
)


_register_family(
    FamilySpec(
        name="LKJCholesky",
        dist_class=OnionLKJCholesky,
        params=(ParamSpec(name="concentration", transform="softplus_shifted"),),
        support=stated_support("LKJCholesky"),
        output_kind="matrix",
        docstring="Conditional LKJCholesky(matrix_dim, concentration(x)) for correlation Cholesky factors.",
        conditional_class_override=ConditionalLKJCholesky,
    )
)


_register_family(
    FamilySpec(
        name="GP",
        dist_class=GaussianProcess,
        params=(
            ParamSpec(name="length_scale", transform="softplus"),
            ParamSpec(name="amplitude", transform="softplus"),
            ParamSpec(name="inputs", transform="id", kind="vector"),
        ),
        support=stated_support("GP"),
        output_kind="mvn",
        docstring="Gaussian process prior with covariance kernel evaluated at the inputs.",
        conditional_class_override=ConditionalGaussianProcess,
        kernel_heads=(
            KernelHead(parameter="length_scale", transform="softplus", role="free"),
            KernelHead(parameter="amplitude", transform="softplus", role="free"),
            KernelHead(parameter="inputs", role="domain"),
        ),
    )
)


_register_family(
    FamilySpec(
        name="Horseshoe",
        dist_class=Horseshoe,
        log_density=distribution_log_density(Horseshoe, ("scale",)),
        nan_propagating=frozenset({"scale"}),
        params=(ParamSpec(name="scale", transform="softplus"),),
        support=stated_support("Horseshoe"),
        output_kind="vector",
        docstring="Carvalho-Polson-Scott horseshoe prior with closed-form marginal density.",
        conditional_class_override=ConditionalHorseshoe,
    )
)


if _HAS_GPD:
    _register_family(
        FamilySpec(
            name="GeneralizedPareto",
            dist_class=_GPD,  # type: ignore[name-defined]
            params=(
                ParamSpec(name="loc", transform="id"),
                ParamSpec(name="scale", transform="softplus"),
                ParamSpec(name="concentration", transform="id"),
            ),
            support=stated_support("GeneralizedPareto"),
            output_kind="independent",
            docstring="Conditional GeneralizedPareto(loc(x), scale(x), concentration(x)).",
            conditional_class_override=ConditionalGeneralizedPareto,  # type: ignore[name-defined]
            log_density=distribution_log_density(
                _GPD,  # type: ignore[name-defined]
                ("loc", "scale", "concentration"),
            ),
        )
    )
# ---------------------------------------------------------------------------
# Compound / shim families: Beta-Binomial, Logistic, Half-StudentT
# ---------------------------------------------------------------------------


class ConditionalBetaBinomial(ContinuousMorphism):
    """Conjugate Beta-Binomial likelihood with learnable Beta parameters.

    The number of successes ``y`` arises by drawing
    ``p ~ Beta(concentration1(x), concentration0(x))`` and then
    ``y ~ Binomial(total_count, p)``. The Beta is integrated out
    analytically, yielding the log-probability

    .. math::

        \\log p(y \\mid x) = \\log \\Gamma(\\alpha + \\beta)
            + \\log \\Gamma(\\alpha + y) + \\log \\Gamma(\\beta + n - y)
            - \\log \\Gamma(\\alpha) - \\log \\Gamma(\\beta)
            - \\log \\Gamma(\\alpha + \\beta + n)
            + \\log \\binom{n}{y}

    where :math:`\\alpha = \\mathrm{concentration1}(x)`,
    :math:`\\beta = \\mathrm{concentration0}(x)`, and :math:`n` is
    ``total_count``.

    Sampling is not reparameterisable; ``rsample`` raises and
    ``sample`` draws ``p`` from the Beta and ``y`` from the
    resulting Binomial.

    Parameters
    ----------
    domain : SetObject or ContinuousSpace
        Source space.
    codomain : ContinuousSpace
        Target space. ``codomain.dim`` independent Beta-Binomial
        observations are produced per input.
    total_count : int
        Number of Bernoulli trials per observation; must be a
        nonnegative integer.
    hidden_dim : int
        Hidden layer width for the neural parameter source.
    """

    mappable: bool = True

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        total_count: int,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:
        _check_trial_count_source(total_count)
        if (
            isinstance(total_count, bool)
            or not isinstance(total_count, int)
            or total_count < 0
        ):
            raise ValueError(
                f"ConditionalBetaBinomial: total_count must be a nonnegative integer, got {total_count}"
            )
        super().__init__(domain, codomain)
        d = codomain.dim
        self._d = d
        self._total_count = int(total_count)
        # Two raw scalars per codomain dim: alpha and beta concentrations.
        self.param_source = _make_source(
            domain,
            2 * d,
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )

    @property
    def support(self) -> _constraints.Constraint:
        return _constraints.integer_interval(0, self._total_count)

    def _get_concentrations(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.param_source(x)
        log_alpha = raw[..., : self._d]
        log_beta = raw[..., self._d :]
        alpha = F.softplus(log_alpha) + EPS
        beta = F.softplus(log_beta) + EPS
        return alpha, beta

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        alpha, beta = self._get_concentrations(x)
        return (
            _BetaBinomial(
                alpha.new_tensor(self._total_count, dtype=torch.float64), alpha, beta
            )
            .log_prob(y)
            .sum(-1)
        )

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        raise NotImplementedError(
            "ConditionalBetaBinomial.rsample is not supported: "
            "Beta-Binomial sampling is not reparameterisable; "
            "use .sample() instead."
        )

    def sample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        with torch.no_grad():
            alpha, beta = self._get_concentrations(x)
            return _BetaBinomial(self._total_count, alpha, beta).sample(sample_shape)


class ConditionalLogistic(ContinuousMorphism):
    """Conditional logistic distribution on the real line.

    Independent per codomain dim with learnable location and scale:

    .. math::

        \\log p(y \\mid x) = -z - 2 \\log(1 + e^{-z}) - \\log \\sigma

    where :math:`z = (y - \\mu) / \\sigma`. Samples are
    reparameterised via the inverse-CDF transform of a uniform draw,
    :math:`y = \\mu + \\sigma \\log(u / (1 - u))`.

    Parameters
    ----------
    domain : SetObject or ContinuousSpace
        Source space.
    codomain : ContinuousSpace
        Target space. ``codomain.dim`` independent logistic
        components are produced per input.
    hidden_dim : int
        Hidden layer width for the neural parameter source.
    """

    mappable: bool = True

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:
        super().__init__(domain, codomain)
        d = codomain.dim
        self._d = d
        # param_dim = d (loc) + d (raw_scale).
        self.param_source = _make_source(
            domain,
            2 * d,
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )

    @property
    def support(self) -> _constraints.Constraint:
        return _constraints.real

    def _get_params(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.param_source(x)
        loc = raw[..., : self._d]
        scale = F.softplus(raw[..., self._d :]) + EPS
        return loc, scale

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        loc, scale = self._get_params(x)
        z = (y - loc) / scale
        log_p = -z - 2.0 * F.softplus(-z) - scale.log()
        return log_p.sum(dim=-1)

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        loc, scale = self._get_params(x)
        u = torch.rand(
            *sample_shape,
            *loc.shape,
            device=loc.device,
            dtype=loc.dtype,
        ).clamp(min=EPS, max=1.0 - EPS)
        return loc + scale * (u.log() - (-u).log1p())


class ConditionalHalfStudentT(ContinuousMorphism):
    """Conditional half-StudentT on the positive reals.

    A StudentT with ``df`` fixed at construction time, learnable
    scale, and location fixed at zero, restricted to nonnegative
    values via reflection. The folded log-density at ``y >= 0`` is
    ``log 2 + log_prob_studentt(0, scale(x), df; y)`` and ``-inf``
    elsewhere.

    Sampling reflects a base StudentT draw through the origin:
    ``y = |z|`` with ``z ~ StudentT(df, 0, scale)``.
    Reparameterisation flows through the absolute-value operation.

    Parameters
    ----------
    domain : SetObject or ContinuousSpace
        Source space.
    codomain : ContinuousSpace
        Target space. ``codomain.dim`` independent half-StudentT
        components are produced per input.
    df : float
        Degrees-of-freedom hyperparameter (positive). Held fixed
        across observations; only ``scale`` is learnable.
    hidden_dim : int
        Hidden layer width for the neural parameter source.
    """

    mappable: bool = True

    def __init__(
        self,
        domain: AnySpace,
        codomain: ContinuousSpace,
        df: float,
        hidden_dim: int | Sequence[int] | None = None,
        param_source: ParamSource | None = None,
        param_source_option: str | None = None,
    ) -> None:
        if df <= 0.0:
            raise ValueError(f"ConditionalHalfStudentT: df must be > 0, got {df!r}")
        super().__init__(domain, codomain)
        d = codomain.dim
        self._d = d
        self._df = float(df)
        self.param_source = _make_source(
            domain,
            d,
            hidden_dim,
            param_source=param_source,
            param_source_option=param_source_option,
        )

    @property
    def support(self) -> _constraints.Constraint:
        return _constraints.greater_than(0.0)

    def _get_scale(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.param_source(x)
        return F.softplus(raw) + EPS

    def _base_dist(self, scale: torch.Tensor) -> D.StudentT:
        df_tensor = torch.full_like(scale, self._df)
        loc = torch.zeros_like(scale)
        return D.StudentT(df_tensor, loc, scale)

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        scale = self._get_scale(x)
        base = self._base_dist(scale)
        in_support = y >= 0.0
        # Fold: log p_half(y) = log 2 + log p_base(y) for y >= 0,
        # else -inf. Clamp y to a finite nonnegative value before
        # evaluating the base density to avoid NaN from StudentT at
        # negative inputs (which is fine; the mask zeros it out).
        y_safe = y.clamp(min=0.0)
        base_lp = base.log_prob(y_safe)
        folded = math.log(2.0) + base_lp
        masked = torch.where(in_support, folded, torch.full_like(folded, float("-inf")))
        return masked.sum(dim=-1)

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        scale = self._get_scale(x)
        base = self._base_dist(scale)
        return base.rsample(sample_shape).abs()


# ---------------------------------------------------------------------------
# LKJ correlation prior on Cholesky factors
# ---------------------------------------------------------------------------


class LKJCorrelationFactor(ContinuousMorphism):
    """LKJ prior on Cholesky factors ``LKJ(K, η)`` over CholeskyFactor(K).

    Density on the Cholesky factor:

    .. math::

        p(L) \\propto \\prod_{k=2}^{K} L_{kk}^{K - k + 2(\\eta - 1)}.

    A higher concentration :math:`\\eta > 1` pulls toward the
    identity correlation; :math:`\\eta = 1` is uniform on
    correlations. Sampling uses the *onion method* of
    Lewandowski-Kurowicka-Joe 2009 (section 3.2,
    doi:10.1016/j.jmva.2009.04.008): row :math:`k` (zero-based) of
    :math:`L` is :math:`(\\sqrt{y}\\, u, \\sqrt{1 - y})` for
    :math:`y \\sim \\mathrm{Beta}(k/2, \\eta + (K - 1 - k)/2)` and
    :math:`u` uniform on the unit sphere in :math:`\\mathbb{R}^k`. The
    construction is shared with the QIEC reference machine, and the
    draws are differentiable in :math:`\\eta`.

    Parameters
    ----------
    dim : int
        Correlation-matrix size :math:`K \\ge 2`.
    eta : float
        Concentration :math:`\\eta > 0`.
    domain : AnySpace
        The morphism's source (parameter conditioning); typically
        the program's input space. The LKJ prior itself does not
        consume per-observation conditioning, so the rsample path
        broadcasts the prior across the batch dimension.
    """

    mappable: bool = True

    # Class-level transpile-time metadata. The constructor takes the
    # correlation-matrix dimension `dim` (a positive integer) and the
    # concentration `eta` (a positive real). Output is a Cholesky
    # factor of a correlation matrix.
    arg_constraints: dict[str, _constraints.Constraint] = {
        "dim": _constraints.positive_integer,
        "eta": _constraints.positive,
    }
    support: _constraints.Constraint = _constraints.corr_cholesky  # type: ignore[assignment]

    def __init__(self, dim: int, eta: float, domain: AnySpace) -> None:
        if dim < 2:
            raise ValueError(f"LKJ requires dim >= 2; got {dim}")
        if eta <= 0:
            raise ValueError(f"LKJ requires eta > 0; got {eta}")
        codomain = CholeskyFactor(name=f"L({dim})", dim=dim)
        super().__init__(domain, codomain)
        self._dim = dim
        self._eta = float(eta)

    def _distribution(self, x: torch.Tensor) -> OnionLKJCholesky:
        """The LKJ distribution, on the input's device and float dtype.

        Parameters
        ----------
        x : torch.Tensor
            The input; it carries no parameters.

        Returns
        -------
        OnionLKJCholesky
            The prior over ``dim``-by-``dim`` Cholesky factors.
        """
        dtype = x.dtype if x.is_floating_point() else torch.get_default_dtype()
        concentration = torch.tensor(self._eta, device=x.device, dtype=dtype)
        return OnionLKJCholesky(self._dim, concentration)

    def rsample(
        self, x: torch.Tensor, sample_shape: torch.Size = torch.Size()
    ) -> torch.Tensor:
        """Draw one Cholesky factor per input row, by the onion method.

        Parameters
        ----------
        x : torch.Tensor
            The input; only its row count, device, and dtype are read.
        sample_shape : torch.Size
            Leading sample dimensions.

        Returns
        -------
        torch.Tensor
            Flat factors, shape ``(*sample_shape, batch, dim * dim)``.
        """
        batch = x.shape[0]
        factors = self._distribution(x).rsample(torch.Size(sample_shape) + (batch,))
        return factors.reshape(*factors.shape[:-2], self._dim * self._dim)

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Normalized log density of the LKJ prior at Cholesky factors.

        Parameters
        ----------
        x : torch.Tensor
            The input; it carries no parameters.
        y : torch.Tensor
            Factors, flat ``(..., dim * dim)`` or square
            ``(..., dim, dim)``.

        Returns
        -------
        torch.Tensor
            One log density per factor.
        """
        K = self._dim
        if y.shape[-2:] != (K, K):
            y = y.reshape(*y.shape[:-1], K, K)
        return self._distribution(x).log_prob(y)

    def __repr__(self) -> str:
        return f"LKJCorrelationFactor(dim={self._dim}, eta={self._eta})"


# ---------------------------------------------------------------------------
# Generic truncation combinator
# ---------------------------------------------------------------------------


class Truncated(ContinuousMorphism):
    """Truncate a base family to an interval :math:`[a, b]`.

    Categorical denotation: given a base family
    :math:`F : \\Theta \\to \\mathcal{G}(\\mathbb{R})` and constants
    :math:`a, b \\in \\bar{\\mathbb{R}}` with :math:`a < b`, the
    truncated family has density

    .. math::

        p_{F_{|[a,b]}}(x) = \\frac{p_F(x)}{F_{\\text{cdf}}(b)
        - F_{\\text{cdf}}(a)} \\cdot \\mathbb{1}_{[a,b]}(x)

    and the morphism :math:`F_{|[a,b]} : \\Theta \\to
    \\mathcal{G}([a,b])`. Independent output coordinates are conditioned
    separately; coupled events require a joint rectangle probability
    and are rejected. Normalizing masses are deterministic and retain
    parameter gradients supported by the base CDF. Normal sampling uses
    a log-space inverse CDF; other bases use bounded rejection.

    Parameters
    ----------
    base : ContinuousMorphism
        The base distribution-family morphism. Must expose
        ``log_prob`` and ``rsample`` plus ``_get_dist(x)`` returning
        the scalar-coordinate distributions. The base must supply an
        analytic CDF or stable log-tail methods for normalization.
    lower : float or None
        Lower bound :math:`a`. ``None`` means :math:`-\\infty`.
    upper : float or None
        Upper bound :math:`b`. ``None`` means :math:`+\\infty`.
    max_rejection_iterations : int
        Cap on rejection-sampling attempts before raising.
    """

    mappable: bool = True

    # Class-level transpile-time metadata. The base wrapped morphism
    # carries its own argument constraints; the bounds are simple
    # real scalars. Class-level `support` defaults to `real`; per-
    # instance initialization intersects static base bounds with the interval.
    arg_constraints: dict[str, _constraints.Constraint] = {
        "lower": _constraints.real,
        "upper": _constraints.real,
    }
    support: _constraints.Constraint = _constraints.real  # type: ignore[assignment]

    def __init__(
        self,
        base: ContinuousMorphism,
        lower: float | None = None,
        upper: float | None = None,
        max_rejection_iterations: int = 64,
    ) -> None:
        super().__init__(base.domain, base.codomain)
        if lower is None and upper is None:
            raise ValueError(
                "Truncated requires at least one of lower / upper to be finite; "
                "without truncation, use the base family directly"
            )
        if lower is not None and upper is not None and not (lower < upper):
            raise ValueError(
                f"Truncated requires lower < upper; got lower={lower}, upper={upper}"
            )
        if any(
            bound is not None and not math.isfinite(bound) for bound in (lower, upper)
        ):
            raise ValueError("Truncated bounds must be finite or None")
        if (
            isinstance(max_rejection_iterations, bool)
            or not isinstance(max_rejection_iterations, int)
            or max_rejection_iterations < 1
        ):
            raise ValueError("max_rejection_iterations must be a positive integer")
        self._base = base
        self._lower = lower
        self._upper = upper
        self._max_iters = max_rejection_iterations
        base_support = getattr(base, "support", _constraints.real)
        base_lower = getattr(base_support, "lower_bound", None)
        base_upper = getattr(base_support, "upper_bound", None)
        effective_lower, effective_upper = lower, upper
        if isinstance(base_lower, (float, int)):
            effective_lower = base_lower if lower is None else max(lower, base_lower)
        if isinstance(base_upper, (float, int)):
            effective_upper = base_upper if upper is None else min(upper, base_upper)
        if getattr(base_support, "is_discrete", False):
            self.support = _constraints.integer_interval(
                -math.inf if effective_lower is None else math.ceil(effective_lower),
                math.inf if effective_upper is None else math.floor(effective_upper),
            )
        elif effective_lower is not None and effective_upper is not None:
            self.support = _constraints.interval(effective_lower, effective_upper)
        elif effective_lower is not None:
            self.support = _constraints.greater_than(effective_lower)
        elif effective_upper is not None:
            self.support = _constraints.less_than(effective_upper)
        # Attach so the parent nn.Module tracks parameters.
        self._base_mod = base

    def _get_dist(self, x: torch.Tensor) -> D.Distribution:
        """Build the shared normalized restriction for independent coordinates.

        Parameters
        ----------
        x : torch.Tensor
            Inputs to the base conditional family.

        Returns
        -------
        Distribution
            One normalized scalar distribution per output coordinate.

        Raises
        ------
        NotImplementedError
            If the base exposes no scalar-coordinate distribution or has a
            coupled event requiring a joint rectangle probability.
        ValueError
            If an interval has zero or nonfinite probability.
        """
        from quivers.continuous.measure import Normalize, Restrict

        builder = getattr(self._base, "_get_dist", None)
        if not callable(builder):
            raise NotImplementedError(
                f"Truncated requires {type(self._base).__name__} to expose "
                "scalar-coordinate distributions through _get_dist(x)"
            )
        distribution = builder(x)
        if distribution.event_shape:
            raise NotImplementedError(
                "Truncated requires a joint rectangle probability for coupled events"
            )
        return Normalize(Restrict(distribution, self._lower, self._upper))

    def rsample(
        self, x: torch.Tensor, sample_shape: torch.Size = torch.Size()
    ) -> torch.Tensor:
        """Condition each independent coordinate on the supplied interval."""
        from quivers.continuous.measure import _bounded_rejection

        shape = torch.Size(sample_shape)
        builder = getattr(self._base, "_get_dist", None)
        if callable(builder):
            distribution = builder(x)
            if distribution.event_shape:
                raise NotImplementedError(
                    "Truncated sampling of coupled events requires a joint rectangle law"
                )
            if isinstance(distribution, D.Normal):
                lower = distribution.loc.new_tensor(
                    -torch.inf if self._lower is None else self._lower
                )
                upper = distribution.loc.new_tensor(
                    torch.inf if self._upper is None else self._upper
                )
                return TruncatedNormal(
                    distribution.loc, distribution.scale, lower, upper
                ).rsample(shape)
        return _bounded_rejection(
            lambda: self._base.rsample(x, shape),
            self._coordinate_bounds,
            max_rounds=self._max_iters,
            label="Truncated",
        )

    def _coordinate_bounds(self, x: torch.Tensor) -> torch.Tensor:
        m = torch.ones_like(x, dtype=torch.bool)
        if self._lower is not None:
            m = m & (x >= self._lower)
        if self._upper is not None:
            m = m & (x <= self._upper)
        return m

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self._get_dist(x).log_prob(y).sum(dim=-1)

    def __repr__(self) -> str:
        return f"Truncated({self._base!r}, lower={self._lower}, upper={self._upper})"


__all__ = [
    "ExtendedBeta",
    "ConditionalExtendedBeta",
    "SkewNormal",
    "ConditionalSkewNormal",
    "ShiftedLogNormal",
    "ConditionalShiftedLogNormal",
    "Frechet",
    "ConditionalFrechet",
    "GeneralizedExtremeValue",
    "ConditionalGeneralizedExtremeValue",
    "ZeroInflatedNegativeBinomial",
    "ZeroInflatedBinomial",
    "ZeroInflatedBetaBinomial",
    "HurdleNegativeBinomial",
    "ConditionalZeroInflatedNegativeBinomial",
    "ConditionalZeroInflatedBinomial",
    "ConditionalZeroInflatedBetaBinomial",
    "ConditionalHurdleNegativeBinomial",
    "ConditionalNormal",
    "ConditionalLogitNormal",
    "ConditionalBeta",
    "ConditionalTruncatedNormal",
    "ConditionalDirichlet",
    "Multinomial",
    "DirichletMultinomial",
    "ConditionalMultinomial",
    "ConditionalDirichletMultinomial",
    "ConditionalCauchy",
    "ConditionalLaplace",
    "BernsteinHazard",
    "ConditionalBernsteinHazard",
    "CoxPH",
    "MSplineBasis",
    "cox_spline_basis",
    "COMPoisson",
    "ConditionalCOMPoisson",
    "ConditionalDiscreteWeibull",
    "ConditionalWiener",
    "Wiener",
    "ConditionalZeroInflatedAsymmetricLaplace",
    "DiscreteWeibull",
    "ZeroInflatedAsymmetricLaplace",
    "ConditionalAsymmetricLaplace",
    "ConditionalExGaussian",
    "ConditionalHurdleGamma",
    "ConditionalHurdleLogNormal",
    "ConditionalInverseGaussian",
    "ConditionalGumbel",
    "ConditionalLogNormal",
    "ConditionalStudentT",
    "ConditionalExponential",
    "ConditionalGamma",
    "ConditionalChi2",
    "ConditionalHalfCauchy",
    "ConditionalHalfNormal",
    "ConditionalInverseGamma",
    "ConditionalWeibull",
    "ConditionalPareto",
    "ConditionalLogGamma",
    "ConditionalLogitBeta",
    "ConditionalKumaraswamy",
    "ConditionalContinuousBernoulli",
    "ConditionalFisherSnedecor",
    "ConditionalPoisson",
    "ConditionalGeometric",
    "ConditionalNegativeBinomial",
    "ConditionalVonMises",
    "ConditionalUniform",
    "AdditiveLogRatioNormal",
    "ConditionalAdditiveLogRatioNormal",
    "ConditionalMultivariateNormal",
    "MultivariateStudentT",
    "ConditionalMultivariateStudentT",
    "GroupLaplace",
    "ConditionalGroupLaplace",
    "ConditionalLowRankMVN",
    "ConditionalRelaxedBernoulli",
    "ConditionalRelaxedOneHotCategorical",
    "ConditionalWishart",
    "ComplexNormal",
    "ComplexWishart",
    "ConditionalComplexNormal",
    "ConditionalComplexWishart",
    "ConditionalMatrixNormal",
    "ConditionalInverseWishart",
    "ConditionalBernoulli",
    "ConditionalCategorical",
    "ConditionalBinomial",
    "ConditionalLogisticNormal",
    "ConditionalLearnedOrderedLogistic",
    "ConditionalZeroInflatedPoisson",
    "ConditionalHurdlePoisson",
    "ConditionalZeroOneInflatedBeta",
    "ConditionalMixtureNormal",
    "ConditionalOneHotCategorical",
    "ConditionalMixture",
    "ConditionalIndependent",
    "ConditionalTransformed",
    "ConditionalLKJCholesky",
    "ConditionalGaussianProcess",
    "ConditionalHorseshoe",
    "ConditionalBetaBinomial",
    "ConditionalLogistic",
    "ConditionalHalfStudentT",
    "LKJCorrelationFactor",
    "Truncated",
]
if _HAS_GPD:
    __all__.append("ConditionalGeneralizedPareto")
