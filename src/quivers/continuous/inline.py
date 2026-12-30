"""Inline distribution morphisms for monadic programs.

These ContinuousMorphisms parameterize distributions using either
fixed literal values or direct variable values, without learned
neural-network transformations. Used by the DSL compiler for inline
draw steps like::

    let x <- sample LogitNormal(mu=0.0, sigma=1.0)                   # fixed
    let b <- sample Bernoulli(probs=x)                              # variable
    let r <- sample TruncatedNormal(mu=mu, sigma=sigma, low=0.0, high=1.0)

Terminology
-----------
- **Fixed**: all distribution parameters are numeric literals known at
  compile time. The morphism has domain ``Unit`` (terminal object)
  and ignores its input. Integer lexemes retain their exact integer
  carriers until family-specific validation and conversion.
- **Direct**: some or all parameters come from bound variables at
  runtime. The morphism uses the input tensor directly as
  distribution parameters (no learned neural-net transformation).

Architecture
------------
Each family is described once by a `FamilySpec` in
`quivers.continuous.family_spec`. The factories and builders
below dispatch on the registered spec rather than maintaining
per-family hard-coded functions; specials (truncated, Dirichlet,
uniform, transformed) override the generic dispatch by setting
``fixed_factory_override`` / ``mixed_builder_override`` on their
FamilySpec entry.
"""

from __future__ import annotations

from typing import Literal
from functools import cache, partial
from numbers import Integral, Real
from types import MappingProxyType
import math
from collections.abc import Callable, Mapping, Sequence
import torch
import torch.distributions as D
from torch._C._functorch import is_functorch_wrapped_tensor
from torch.distributions import constraints as _constraints
from torch.distributions.utils import lazy_property
from quivers._aten_graph import recording_aten
from quivers._domain_errors import ParameterDomainError
from quivers._parameter_domains import (
    CONDITION_PARAMETERS,
    IMPLIED_CONSTRAINTS,
    ParameterDomain,
    constraint_event_dim,
    demand_condition,
    demand_parameter,
    is_numeric,
)
from quivers._positions import (
    check_mapped_real,
    demand,
    depends_on_position,
    reject_unless,
    rsample_distribution,
)
from quivers._values import ValueModel
from quivers.core.objects import ProductSet, Unit
from quivers.continuous._closed_densities import normal_log_density
from quivers.continuous._closed_probability import _check_trial_count_source
from quivers.continuous._zero_inflated_count import BetaBinomial as _BetaBinomial
from quivers.continuous._closed_probability import (
    ClosedBernoulli,
    ClosedGeometric,
    _ValidatedCategorical,
)
from quivers.continuous._lkj import OnionLKJCholesky
from quivers.continuous._truncated_normal import TruncatedNormal
from quivers.continuous._matrix import InverseWishart, MatrixNormal
from quivers.continuous.log_space import LogGamma, LogitBeta
from quivers.continuous._ordered import OrderedLogistic, OrderedProbit
from quivers.continuous._zip_hurdle import (
    HurdlePoisson,
    MixtureNormal,
    ZeroInflatedPoisson,
    ZeroOneInflatedBeta,
)
from quivers.continuous.measure import (
    Independent as _MeasureIndependent,
    Measure as _Measure,
    Mixture as _MeasureMixture,
    Normalize as _MeasureNormalize,
    PointMass as _MeasurePointMass,
    Pushforward as _MeasurePushforward,
    Restrict as _MeasureRestrict,
)
from quivers.continuous.supports import stated_support
from quivers.continuous.spaces import (
    ContinuousSpace,
    Euclidean,
    OpenSimplex,
    ProductSpace,
)
from quivers.continuous.morphisms import ContinuousMorphism, AnySpace
from quivers.continuous.family_spec import (
    FAMILY_REGISTRY,
    FamilySpec,
    closed_log_prob,
    deferred_checks,
    density_proves,
)
import quivers.continuous.param_transforms as parameter_domains
from quivers.continuous.bijectors import Bijector, ComposeBijector, SigmoidBijector
from quivers.continuous.parameter_parts import (
    ParameterParts,
    parameter_rows,
    stack_parameters,
)
from quivers.continuous.program_steps import Indexed, StepArgument
from quivers.family_catalog import FamilyCatalog
from quivers.qiec.bijectors import BijectorEntry, find_bijector
from quivers.qiec.families import (
    FAMILIES,
    STRUCTURAL_CONSTRAINTS,
    DistributionFamily,
    ParameterConstraint,
    constraint_element,
    family as semantic_family,
)
from quivers.qiec.family_shapes import (
    SCALAR_FILLABLE_CONSTRAINTS,
    literal_extent_sources,
)
from quivers.qiec.types import REAL
from quivers.dsl.ast_nodes import (
    DrawArg,
    DrawArgDist,
    DrawArgIndex,
    DrawArgList,
    DrawArgName,
    DrawArgNamed,
    DrawArgScalar,
)
from quivers.dsl.ast_nodes.program_steps import plain_indices
from quivers.dsl.family_schemas import (
    FAMILY_ALIASES,
    PARAMETER_ALIASES,
    family_parameterizations,
)
from quivers.dsl.draw_args import bind_family_arguments


class UnsizedParameterError(ValueError):
    """An inline family parameter whose shape only the data would fix.

    The compiled runtime sizes every parameter when it builds a program,
    so a matrix parameter whose extents the checked program leaves open
    cannot be built; the compiler reports it at the draw.
    """


def _floating_support(support: _constraints.Constraint) -> bool:
    """Whether a discrete support takes floating-point values.

    `torch.distributions` scores and samples Boolean (`Bernoulli`) and
    one-hot supports as floating-point tensors; every other discrete
    support (the integer intervals of `Poisson`, `Categorical`,
    `Binomial`, and the rest) as integer tensors.

    Parameters
    ----------
    support : torch.distributions.constraints.Constraint
        The distribution's support.

    Returns
    -------
    bool
        ``True`` for a Boolean or one-hot support.
    """
    return isinstance(support, (_constraints._Boolean, _constraints._OneHot))


def _discrete_sample(
    dist: D.Distribution,
    sample_shape: torch.Size,
    support: _constraints.Constraint,
) -> torch.Tensor:
    """Draw from a discrete distribution at its support's dtype.

    Parameters
    ----------
    dist : torch.distributions.Distribution
        The distribution sampled.
    sample_shape : torch.Size
        Leading sample dimensions.
    support : torch.distributions.constraints.Constraint
        The distribution's support.

    Returns
    -------
    torch.Tensor
        A floating draw for a Boolean or one-hot support, and an
        integer (``long``) draw otherwise.
    """
    draw = dist.sample(sample_shape)
    return draw if _floating_support(support) else draw.long()


def _discrete_value(
    value: torch.Tensor,
    support: _constraints.Constraint,
    floating_dtype: torch.dtype,
) -> torch.Tensor:
    """Cast a value scored by a discrete distribution to its support's dtype.

    A Boolean or one-hot support scores floating values, so an integer
    value (a draw, or integer-typed data) is cast to ``floating_dtype``;
    an integer support scores integer values, so a floating value is
    cast to ``long``. A value already at the right dtype is returned
    unchanged.

    Parameters
    ----------
    value : torch.Tensor
        The value scored.
    support : torch.distributions.constraints.Constraint
        The distribution's support.
    floating_dtype : torch.dtype
        The floating dtype of the distribution's parameters.

    Returns
    -------
    torch.Tensor
        ``value`` at the dtype the support is scored in.
    """
    if _floating_support(support):
        return value if value.dtype.is_floating_point else value.to(floating_dtype)
    return value.long() if value.dtype.is_floating_point else value


def _row_scalars(parameter: torch.Tensor, rows: int) -> torch.Tensor:
    """The per-row values of a scalar parameter of width one, as ``(rows,)``.

    The parameter holds either one value per row or one value every row
    shares; its rows are read off it directly, with no block laid out and
    sliced back.

    Parameters
    ----------
    parameter : torch.Tensor
        ``rows`` entries, or one.
    rows : int
        The row count.

    Returns
    -------
    torch.Tensor
        The values, shape ``(rows,)``: a view of the parameter, with a
        shared value expanded.
    """
    if parameter.shape == (rows,):
        return parameter
    if parameter.numel() == rows:
        return parameter.reshape(rows)
    if parameter.dim() > 1:
        parameter = parameter.reshape(1)
    return parameter.expand(rows)


def _to_event_shape(value: torch.Tensor, dist: D.Distribution) -> torch.Tensor:
    """Unflatten a matrix-valued value to its distribution's event shape.

    A matrix space such as `CholeskyFactor` lays a value out flat, as
    ``(..., K * K)``, while the torch distribution scores ``(..., K, K)``.

    Parameters
    ----------
    value : torch.Tensor
        The value scored.
    dist : torch.distributions.Distribution
        The distribution scoring it.

    Returns
    -------
    torch.Tensor
        ``value`` with its last axis split into the event shape when it
        holds exactly the event's elements in flat form, and unchanged
        otherwise.
    """
    event = tuple(dist.event_shape)
    if len(event) < 2 or tuple(value.shape[-len(event) :]) == event:
        return value
    if value.dim() >= 1 and value.shape[-1] == math.prod(event):
        return value.reshape(*value.shape[:-1], *event)
    return value


def _fixed_coordinate_shape(codomain: AnySpace) -> tuple[int, ...]:
    """Read literal scalar-parameter axes from the declared output carrier.

    Parameters
    ----------
    codomain : AnySpace
        Output carrier; continuous events retain their declared tensor axes.

    Returns
    -------
    tuple[int, ...]
        Independent coordinate axes for scalar literal parameters.
    """
    if isinstance(codomain, ContinuousSpace):
        return codomain.event_shape
    return (int(getattr(codomain, "dim", 1)),)


def literal_dtype_for(
    *dtypes: torch.dtype | None, absent: torch.dtype | None = None
) -> torch.dtype:
    """The floating dtype at which a family's literal parameters are built.

    A literal parameter is an exact double-precision number. Built at
    the promotion of the floating dtypes it meets (the parameter input
    and the value being scored), it never rounds below the precision
    of the density it enters, and it widens nothing the computation
    did not already carry. When none of them is floating, nothing
    fixes a working precision: a density is then scored at float64,
    where the literal is exact, and a draw takes the default dtype.

    Parameters
    ----------
    *dtypes : torch.dtype or None
        The dtypes of the tensors the literal meets; ``None`` for a
        tensor that is absent.
    absent : torch.dtype or None
        The dtype when no floating dtype is met: ``torch.float64`` for
        scoring; ``None`` (the default dtype) for drawing.

    Returns
    -------
    torch.dtype
        The promotion of the floating dtypes among ``dtypes``, or
        ``absent`` (the default dtype when it is ``None``) when there
        is none.
    """
    floating = [
        candidate
        for candidate in dtypes
        if candidate is not None and candidate.is_floating_point
    ]
    if not floating:
        return absent if absent is not None else torch.get_default_dtype()
    result = floating[0]
    for candidate in floating[1:]:
        result = torch.promote_types(result, candidate)
    return result


class FixedDistribution(ContinuousMorphism):
    """A distribution with all parameters fixed at construction time.

    The ``rsample`` input is used only for batch size and device
    inference; the distribution parameters themselves are constants.
    An explicit Euclidean ``intrinsic_shape`` retains tensor event axes.
    The constructor owns its native event suffix; remaining scalar coordinate
    axes use the shared independent-product measure. Scores retain every
    leading sample and execution axis.

    Parameters
    ----------
    codomain : AnySpace
        The output space.
    make_dist : callable
        ``(batch_size: int, device: torch.device, dtype: torch.dtype)
        -> Distribution``. The dtype is the one `literal_dtype_for`
        derives from the input and, when scoring, the scored value;
        a builder makes its literal parameters at that dtype.
    discrete : bool
        Whether the output is discrete (returns LongTensor).
    support : _constraints.Constraint, optional
        The support of the underlying distribution. Used by variational
        guides to apply the right bijector for unconstrained→constrained
        sampling. Defaults to ``constraints.real``; the factory
        functions for each family give the correct constraint.
    domain : AnySpace
        Input space whose values select no family parameters.
    mappable : bool
        Whether the distribution's density can be evaluated at many
        positions in one pass: it is a tensor computation that branches
        on no value except through a validator, and changes no tensor in
        place.
    """

    def __init__(
        self,
        codomain: AnySpace,
        make_dist: Callable,
        discrete: bool = False,
        support: _constraints.Constraint | None = None,
        *,
        domain: AnySpace = Unit,
        mappable: bool = False,
    ) -> None:
        super().__init__(domain, codomain)
        self.mappable = mappable
        self._make_dist_fn = make_dist
        self._discrete = discrete
        self._support = support if support is not None else D.constraints.real

    def with_domain(self, domain: AnySpace) -> FixedDistribution:
        """Return the same fixed family on a declared input space.

        Parameters
        ----------
        domain : AnySpace
            Input space whose values select no family parameters.

        Returns
        -------
        FixedDistribution
            A fixed distribution that keeps the declared kernel domain.
        """
        return FixedDistribution(
            self.codomain,
            self._make_dist_fn,
            discrete=self._discrete,
            support=self._support,
            domain=domain,
            mappable=self.mappable,
        )

    @property
    def support(self) -> _constraints.Constraint:
        return self._support

    def _get_dist(self, x: torch.Tensor) -> D.Distribution:
        """Build the fixed distribution for an input's batch.

        Parameters
        ----------
        x : torch.Tensor
            Input, used only for its batch size, device and dtype.

        Returns
        -------
        torch.distributions.Distribution
            The distribution, with a batch shape of the input's rows.
        """
        return self._fixed_distribution(
            x.shape[0], x.device, literal_dtype_for(x.dtype)
        )

    def _fixed_distribution(
        self, batch: int, device: torch.device, dtype: torch.dtype
    ) -> D.Distribution:
        """Apply explicit event ownership at the shared fixed-constructor boundary.

        Parameters
        ----------
        batch : int
            Number of native execution rows.
        device : torch.device
            Device on which literal parameters are constructed.
        dtype : torch.dtype
            Floating dtype at which literal parameters are constructed.

        Returns
        -------
        torch.distributions.Distribution
            Native law with declared coordinate axes reinterpreted as events.

        Raises
        ------
        ValueError
            If the constructor's intrinsic event disagrees with the carrier.
        """
        dist = self._make_dist_fn(batch, device, dtype)
        codomain = self.codomain
        if not isinstance(codomain, Euclidean) or codomain.intrinsic_shape is None:
            return dist
        shape = codomain.intrinsic_shape
        native = tuple(dist.event_shape)
        if len(native) > len(shape) or native and shape[-len(native) :] != native:
            raise ValueError(
                f"native event shape {native} does not match declared event shape {shape}"
            )
        coordinates = shape[: len(shape) - len(native)]
        expected_batch = torch.Size((batch, *coordinates))
        if dist.batch_shape != expected_batch:
            dist = dist.expand(expected_batch)
        if coordinates:
            dist = _MeasureIndependent(dist, len(coordinates))
        return dist

    def rsample(
        self, x: torch.Tensor, sample_shape: torch.Size = torch.Size()
    ) -> torch.Tensor:
        """Sample from the fixed distribution.

        Parameters
        ----------
        x : torch.Tensor
            Input (used only for batch size and device).
        sample_shape : torch.Size
            Additional leading sample dimensions.

        Returns
        -------
        torch.Tensor
            Samples from the distribution.
        """
        batch = x.shape[0]
        dist = self._get_dist(x)
        shape = torch.Size(sample_shape)
        if not dist.batch_shape and not dist.event_shape:
            # A closed-form operator measure (the `Restrict` a
            # desugared half-family produces, say) carries no batch of
            # its own: one draw per row, and per coordinate of a
            # continuous codomain, keeps the ``(batch, dim)`` contract
            # of every other fixed distribution.
            rows = (
                torch.Size((batch,))
                if self._discrete
                else torch.Size((batch, int(getattr(self.codomain, "dim", 1))))
            )
            shape = torch.Size((*shape, *rows))
        if self._discrete:
            return _discrete_sample(dist, shape, self._support)
        if getattr(dist, "has_rsample", True):
            return rsample_distribution(dist, shape)
        # Continuous but non-reparameterizable (e.g. VonMises).
        return dist.sample(shape)

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Log-probability under the fixed distribution.

        Parameters
        ----------
        x : torch.Tensor
            Input (used only for batch size and device).
        y : torch.Tensor
            Output values.

        Returns
        -------
        torch.Tensor
            One log density per leading sample and run position for explicitly
            shaped events; legacy carriers retain their native batch layout.

        Raises
        ------
        ValueError
            If an explicitly shaped query has incompatible event axes.
        """
        return self._score(x, y, plate=False)

    def _score(self, x: torch.Tensor, y: torch.Tensor, *, plate: bool) -> torch.Tensor:
        """Score the fixed family, keeping scalar plate rows separate.

        Parameters
        ----------
        x : torch.Tensor
            Conditioning input.
        y : torch.Tensor
            Output values.
        plate : bool
            Whether a vector indexes the rows of a scalar plate.

        Returns
        -------
        torch.Tensor
            The log densities, with one per scalar Normal plate row.

        Raises
        ------
        ValueError
            If an explicitly shaped query has incompatible event axes.
        """
        if self._discrete:
            floating = (
                x.dtype if x.dtype.is_floating_point else torch.get_default_dtype()
            )
            value = _discrete_value(y, self._support, floating)
        else:
            value = y
        # The distribution's parameters are shared constants, so the
        # density is built once (batch of one) and its constant
        # parameters broadcast against whatever value is scored: a
        # globally-shared prior clamped to a single draw scores once, a
        # per-row batch broadcasts to that batch, and a value carrying
        # the family's own event axis (a Dirichlet simplex, say) keeps
        # that axis as the event rather than mistaking it for a batch.
        # Building at the value's leading axis instead would replicate a
        # shared prior across the program's response count, or read an
        # event coordinate as a batch row.
        device = value.device if value.dim() >= 1 else x.device
        dist = self._fixed_distribution(
            1, device, literal_dtype_for(x.dtype, y.dtype, absent=torch.float64)
        )
        # A `Measure` (an operator-algebra sub-distribution such as
        # the `Restrict` a desugared half-family produces) carries its
        # residual mass symbolically in ``log_normalizer``; the
        # sample / observe boundary is where the algebra collapses it
        # to a probability density, so we score the renormalised
        # log-density here rather than the raw sub-measure value.
        codomain = self.codomain
        event = codomain.intrinsic_shape if isinstance(codomain, Euclidean) else None
        explicit = event is not None
        if event is not None:
            if len(event) and (
                value.ndim < len(event) or tuple(value.shape[-len(event) :]) != event
            ):
                raise ValueError(
                    f"expected trailing event shape {event}, got {tuple(value.shape)}"
                )
        else:
            value = _to_event_shape(value, dist)
        scalar_normal = (
            plate
            and not explicit
            and type(dist) is D.Normal
            and dist.batch_shape == (1, 1)
            and value.ndim == 1
        )
        if (
            scalar_normal
            and type(dist) is D.Normal
            and type(value) is torch.Tensor
            and value.numel() > 1
            and torch.autograd.forward_ad._current_level < 0
            and value.device.type == "cpu"
            and value.layout == torch.strided
            and value.dtype in (torch.float32, torch.float64)
            and not is_functorch_wrapped_tensor(value)
            and not depends_on_position(value)
            and all(
                type(param) is torch.Tensor
                and param.shape == (1, 1)
                and param.dtype == value.dtype
                and param.layout == torch.strided
                and param.device == value.device
                and not param.requires_grad
                and not is_functorch_wrapped_tensor(param)
                and not depends_on_position(param)
                for param in (dist.loc, dist.scale)
            )
        ):
            # Keep a vector of rows flat through the density. The original
            # distribution validates its support before the arithmetic.
            return normal_log_density(dist, value, dist.loc[0], dist.scale[0])
        if isinstance(dist, _Measure):
            lp = dist.log_prob_normalized(value)
        else:
            lp = dist.log_prob(value)
        if scalar_normal:
            # The (1, 1) parameters broadcast a vector of rows to (1, n).
            # Only the plate knows which rows belong to each input run.
            return lp.squeeze(0)
        if not explicit and lp.dim() > 1:
            if (
                type(dist) is D.Normal
                and type(lp) is torch.Tensor
                and lp.shape[-1] == 1
            ):
                return lp.squeeze(-1)
            return lp.sum(dim=-1)
        return lp


class ParameterCondition(ValueModel):
    """A relation a family's record states between some of a draw's parameters.

    Parameters
    ----------
    family : str
        The family.
    name : str
        The relation, a name of `CONDITION_PARAMETERS`.
    positions : tuple[int, ...]
        The positions of the parameters it relates, in that table's order.
    """

    family: str
    name: str
    positions: tuple[int, ...]


class MixedInlineDistribution(ContinuousMorphism):
    """General inline distribution with arbitrary literal/variable mix.

    Handles any combination of literal numeric values and runtime variable
    inputs for any distribution family. At construction time, receives a
    specification of which parameter positions are fixed literals vs.
    variable inputs, plus a builder function that creates the PyTorch
    distribution from fully-resolved parameter tensors.

    This is the general mechanism underlying all inline distribution
    patterns in the DSL::

        let x <- sample Normal(loc=0.0, scale=1.0)       # all fixed
        let y <- sample Normal(loc=mu, scale=sigma)     # all variable
        let z <- sample Normal(loc=mu, scale=0.5)       # mixed
        let w <- sample TruncatedNormal(mu=mu, sigma=0.5, low=0.0, high=1.0)

    Parameters
    ----------
    domain : AnySpace
        Source space (stacked variable parameters from program env).
    codomain : AnySpace
        Target space.
    param_spec : list of tuple
        For each distribution parameter position, one of:

        - ``('var', dim)``: a variable read from the input, ``dim``
          columns wide, or ``None`` when its width is to be read off
          the stacked input (see ``_variable_widths``);
        - ``('lit', value)``: a fixed literal numeric value;
        - ``('const', tensor)``: a fixed literal tensor, a list literal
          such as a cutpoint vector, which every row shares.
    dist_builder : callable
        ``(list[torch.Tensor]) -> torch.distributions.Distribution``.
        Receives one 1-D tensor per parameter (all same batch size).
    discrete : bool
        Whether the output is discrete (returns LongTensor).
    support : Constraint, optional
        Support of the underlying distribution; used by variational
        guides. Defaults to ``constraints.real``.
    param_event_ranks : tuple[int, ...], optional
        The rank of one value of each parameter: 0 for a per-row
        scalar, 1 for a vector, 2 for a matrix. Defaults to every
        parameter a scalar.
    param_shapes : tuple[tuple[int, ...] | None, ...], optional
        For each parameter of rank two or more read from the input, the
        shape one row's value has, which its flat columns are laid out
        in; ``None`` elsewhere. Defaults to none.
    param_integers : tuple[bool, ...], optional
        Parameters constrained to integers. Literal and constant counts
        retain float64 precision independently of the input's dtype.
    param_domains : tuple[ParameterDomain | None, ...], optional
        The set the family's record states each parameter lies in, or
        ``None`` where no record states one, as by default. A law is built
        at parameters inside their sets alone. An input that packs a real
        parameter beside a complex one is complex, and the real parameter is
        its real part.
    param_conditions : tuple[ParameterCondition, ...], optional
        The relations the family's record states between parameters, each
        with the positions of those it relates. None by default.
    discharged : frozenset[int], optional
        The positions of parameters whose membership a finite density
        proves (`FamilySpec.finite_proves`). None by default.
    param_constraints : tuple[str | None, ...] or None
        Checked custom parameter constraints, distinguishing signed integers
        and Boolean values from finite trial counts before numeric packing.
    param_batch_ndims : tuple[int | None, ...] or None
        Checked count of enclosing batch axes read by each parameter;
        None leaves the legacy scalar/vector packing convention in effect.
    structural_batch_ndims : int
        Intrinsic base batch rank proved by a compositional constructor,
        separate from the conditioning input's leading run axis.
    literal_axes : tuple[tuple[tuple[int, int], ...] | None, ...] or None
        For each literal filling a parameter of positive rank, where each
        of its axes takes its extent: the position of another parameter
        and the negative position of that parameter's axis. The literal
        is that number at every entry of the tensor so shaped. ``None``
        elsewhere, and by default everywhere.
    event_fills : tuple[bool, ...] or None
        For each parameter, whether a scalar binding fills it although it
        has positive rank: the scalar is that number along the parameter's
        own axes, which are the codomain's trailing event axes. By default
        no parameter.
    compact_scalar_score : bool
        Whether scoring a scalar plate can broadcast its shared parameters.
    """

    mappable: bool = True

    def __init__(
        self,
        domain: AnySpace,
        codomain: AnySpace,
        param_spec: list[tuple[str, int | float | torch.Tensor | None]],
        dist_builder: Callable,
        discrete: bool = False,
        support: _constraints.Constraint | None = None,
        param_event_ranks: tuple[int, ...] | None = None,
        param_shapes: tuple[tuple[int, ...] | None, ...] | None = None,
        param_integers: tuple[bool, ...] | None = None,
        param_domains: tuple[ParameterDomain | None, ...] | None = None,
        param_conditions: tuple[ParameterCondition, ...] = (),
        discharged: frozenset[int] = frozenset(),
        param_constraints: tuple[str | None, ...] | None = None,
        param_batch_ndims: tuple[int | None, ...] | None = None,
        structural_batch_ndims: int = 0,
        literal_axes: tuple[tuple[tuple[int, int], ...] | None, ...] | None = None,
        event_fills: tuple[bool, ...] | None = None,
        compact_scalar_score: bool = False,
    ) -> None:
        super().__init__(domain, codomain)
        self._param_spec = param_spec
        self._literal_axes = literal_axes or (None,) * len(param_spec)
        if len(self._literal_axes) != len(param_spec):
            raise ValueError("literal axes must match the parameter packing")
        self._event_fills = event_fills or (False,) * len(param_spec)
        self._compact_scalar_score = compact_scalar_score
        if len(self._event_fills) != len(param_spec):
            raise ValueError("event fills must match the parameter packing")
        self._dist_builder = dist_builder
        self._discrete = discrete
        self._support = support if support is not None else _constraints.real
        self._param_integers = (
            param_integers if param_integers is not None else (False,) * len(param_spec)
        )
        self._param_domains = param_domains or (None,) * len(param_spec)
        if len(self._param_domains) != len(param_spec):
            raise ValueError("parameter domains must match the parameter packing")
        self._param_reals = tuple(
            domain is not None
            and domain.constraint not in STRUCTURAL_CONSTRAINTS
            and constraint_element(domain.constraint) == REAL
            for domain in self._param_domains
        )
        self._param_conditions = param_conditions
        self._read_positions = frozenset(
            position
            for position, (kind, _) in enumerate(self._param_spec)
            if kind not in ("lit", "const")
        )
        self._discharged = self._read_positions & discharged
        self._demand_literals()
        self.site: str | None = None
        self._param_constraints = param_constraints or (None,) * len(param_spec)
        if len(self._param_constraints) != len(param_spec):
            raise ValueError("parameter constraints must match the packing slots")
        if len(self._param_integers) != len(param_spec):
            raise ValueError(
                "MixedInlineDistribution: param_integers length must match param_spec"
            )
        for position, ((kind, value), integer) in enumerate(
            zip(param_spec, self._param_integers, strict=True)
        ):
            if kind in {"lit", "const"} and (
                integer or self._param_constraints[position] == "boolean"
            ):
                self.validate_parameter(position, value)
        # Per-position event rank. Position 0 = per-row scalar; >= 1 =
        # vector-shaped distribution parameter (cutpoints, mixture
        # weights / locations / scales). Each consumes the number of
        # columns its ``param_spec`` width records, so the stacked input
        # is split by offset.
        self._param_event_ranks: tuple[int, ...] = (
            param_event_ranks
            if param_event_ranks is not None
            else tuple(0 for _ in param_spec)
        )
        if len(self._param_event_ranks) != len(param_spec):
            raise ValueError(
                "MixedInlineDistribution: param_event_ranks length "
                f"{len(self._param_event_ranks)} disagrees with "
                f"param_spec length {len(param_spec)}"
            )
        self._context_parameters: frozenset[int] = frozenset()
        self._param_batch_ndims = param_batch_ndims or (None,) * len(param_spec)
        if len(self._param_batch_ndims) != len(param_spec):
            raise ValueError("parameter batch ranks must match parameter packing")
        self._structural_batch_ndims = structural_batch_ndims
        self._param_shapes: tuple[tuple[int, ...] | None, ...] = (
            param_shapes
            if param_shapes is not None
            else tuple(None for _ in param_spec)
        )
        if len(self._param_shapes) != len(param_spec):
            raise ValueError(
                "MixedInlineDistribution: param_shapes length "
                f"{len(self._param_shapes)} disagrees with "
                f"param_spec length {len(param_spec)}"
            )
        for (kind, width), rank, shape in zip(
            param_spec, self._param_event_ranks, self._param_shapes, strict=True
        ):
            if kind != "var" or rank < 2:
                continue
            if shape is None or len(shape) != rank or math.prod(shape) != width:
                raise ValueError(
                    "MixedInlineDistribution: a parameter of rank "
                    f"{rank} read from the input needs its shape, of "
                    f"{width} entries; got {shape!r}"
                )

    @property
    def support(self) -> _constraints.Constraint:
        return self._support

    def with_domain(self, domain: AnySpace) -> MixedInlineDistribution:
        """Return the same all-literal family on a declared input space.

        Parameters
        ----------
        domain : AnySpace
            Input space whose values select no family parameters.

        Returns
        -------
        MixedInlineDistribution
            The family with every parameter a literal, reading its
            input only for the number of rows.

        Raises
        ------
        ValueError
            If a parameter is read from the input, whose columns the
            new domain would not carry.
        """
        if any(kind == "var" for kind, _ in self._param_spec):
            raise ValueError(
                "MixedInlineDistribution.with_domain: a parameter is read from "
                "the input, so the input space is fixed by the parameters"
            )
        return MixedInlineDistribution(
            domain,
            self.codomain,
            self._param_spec,
            self._dist_builder,
            discrete=self._discrete,
            support=self._support,
            param_event_ranks=self._param_event_ranks,
            param_shapes=self._param_shapes,
            param_integers=self._param_integers,
            param_domains=self._param_domains,
            param_conditions=self._param_conditions,
            discharged=self._discharged,
            param_constraints=self._param_constraints,
            param_batch_ndims=self._param_batch_ndims,
            structural_batch_ndims=self._structural_batch_ndims,
            literal_axes=self._literal_axes,
            event_fills=self._event_fills,
            compact_scalar_score=self._compact_scalar_score,
        )

    def validate_parameter(self, position: int, value: object) -> None:
        """Validate discrete parameter slots before numeric packing can round them.

        Parameters
        ----------
        position : int
            Declared constructor slot.
        value : object
            Original literal or tensor, before concatenation with Real values.

        Raises
        ------
        ValueError, TypeError
            If a Boolean or signed integer violates its carrier, or an integer
            exceeds this floating packed representation's exact capacity.
        """
        constraint = self._param_constraints[position]
        if constraint == "boolean":
            tensor = torch.as_tensor(value)
            if tensor.dtype != torch.bool:
                raise TypeError("Boolean family parameters require Bool values")
        elif self._param_integers[position]:
            if constraint != "integer":
                _check_trial_count_source(value)
                return
            if isinstance(value, bool):
                raise TypeError(
                    "signed integer family parameters reject Boolean values"
                )
            if isinstance(value, int) and not -(2**53) <= value <= 2**53:
                raise ValueError(
                    "signed integer parameter exceeds exact packed capacity 2**53"
                )
            tensor = torch.as_tensor(value)
            if tensor.dtype == torch.bool or tensor.is_complex():
                raise ValueError(
                    "signed integer parameter requires integral values within exact packed capacity 2**53"
                )
            demand(
                torch.isfinite(tensor)
                & (tensor >= -(2**53))
                & (tensor <= 2**53)
                & (tensor == tensor.floor()),
                lambda: ValueError(
                    "signed integer parameter requires integral values within exact packed capacity 2**53"
                ),
            )

    def _resolve_params(
        self, x: torch.Tensor, point_dtype: torch.dtype | None = None
    ) -> list[torch.Tensor]:
        """Reconstruct full parameter list from input + stored literals.

        Parameters
        ----------
        x : torch.Tensor
            Stacked variable parameters. Shape ``(batch, total_var_dim)``.
            May be ``(batch,)`` if total variable dimension is 1. When
            the family declares a vector-typed final parameter, the
            trailing columns of ``x`` are the vector values.
        point_dtype : torch.dtype or None
            The dtype of the value being scored, when there is one. A
            literal is materialized at a floating dtype wide enough for
            it and for ``x``.

        Returns
        -------
        list of torch.Tensor
            One tensor per parameter, each shape ``(batch,)`` or
            ``(batch, dim)``.
        """
        if x.dim() == 0:
            # One run's scalar parameter: a single row of one column.
            x = x.reshape(1, 1)
        if x.dim() == 1:
            x = x.unsqueeze(0) if self._is_shared_vector(x) else x.unsqueeze(-1)
        positions = [
            pos for pos, (kind, _) in enumerate(self._param_spec) if kind == "var"
        ]
        # With every parameter a literal the input carries no parameter
        # columns; it only counts the rows.
        widths = self._variable_widths(x.shape[-1]) if positions else []
        variables: list[torch.Tensor] = []
        batch_ranks: list[int] = []
        var_offset = 0
        for pos, dim in zip(positions, widths, strict=True):
            event_rank = self._param_event_ranks[pos]
            shape = self._param_shapes[pos]
            if dim == 1 and event_rank < 1:
                variables.append(x[..., var_offset])
            elif event_rank >= 2:
                # A matrix parameter's columns are its entries in row-major
                # order, one row's value per row of the input.
                assert shape is not None
                block = x[..., var_offset : var_offset + dim]
                variables.append(block.reshape(*block.shape[:-1], *shape))
            else:
                variables.append(x[..., var_offset : var_offset + dim])
            batch_ranks.append(variables[-1].dim() - event_rank)
            var_offset += dim
        return self._with_literals(
            variables, batch_ranks, int(x.shape[0]), x.dtype, x.device, point_dtype
        )

    def _with_literals(
        self,
        variables: list[torch.Tensor],
        batch_ranks: list[int],
        rows: int,
        dtype: torch.dtype,
        device: torch.device,
        point_dtype: torch.dtype | None = None,
    ) -> list[torch.Tensor]:
        """Complete the variable parameters with the literal ones.

        A literal is an exact double-precision number. It is
        materialized at the promotion of the floating dtypes among the
        parameter input and the scored value, so a literal never rounds
        below the precision of the density it enters; only when neither
        is floating does it take the default dtype.

        Parameters
        ----------
        variables : list[torch.Tensor]
            The variable parameters, in order.
        batch_ranks : list[int]
            The batch rank of each.
        rows : int
            The number of rows of the input they were read from.
        dtype : torch.dtype
            The dtype of that input.
        device : torch.device
            Its device.
        point_dtype : torch.dtype or None
            The dtype of the value being scored, when there is one.

        Returns
        -------
        list of torch.Tensor
            One tensor per parameter, in declaration order.
        """
        # A literal broadcasts against the widest variable parameter: a
        # per-row value, with a unit axis for each further axis a scalar
        # or vector parameter carries. A matrix parameter's own axes are
        # its value's, which a literal does not broadcast along.
        rank = max(batch_ranks, default=1)
        literal_shape = (rows,) + (1,) * (rank - 1)
        literal_dtype = literal_dtype_for(
            dtype,
            point_dtype,
            absent=torch.float64 if point_dtype is not None else None,
        )
        params: list[torch.Tensor] = []
        supplied = iter(variables)
        for (kind, value), integer, real in zip(
            self._param_spec, self._param_integers, self._param_reals, strict=True
        ):
            dtype_ = torch.float64 if integer else literal_dtype
            if kind == "lit":
                assert isinstance(value, int | float)
                params.append(
                    torch.full(literal_shape, float(value), device=device, dtype=dtype_)
                )
            elif kind == "const":
                assert isinstance(value, torch.Tensor)
                constant = value.to(device=device, dtype=dtype_)
                params.append(constant.expand(rows, *constant.shape))
            else:
                supplied_value = next(supplied)
                params.append(
                    supplied_value.real
                    if real and supplied_value.is_complex()
                    else supplied_value
                )
        # A literal filling a tensor parameter is that number at every
        # entry, at the extents the parameters its axes are tied to carry.
        for position, axes in enumerate(self._literal_axes):
            if axes is not None:
                params[position] = (
                    params[position]
                    .reshape(*literal_shape, *(1 for _ in axes))
                    .expand(
                        *literal_shape,
                        *(params[source].shape[axis] for source, axis in axes),
                    )
                )
        # A scalar binding filling a parameter of positive rank is that
        # number along the parameter's own axes, the codomain's event axes.
        for position, fill in enumerate(self._event_fills):
            if fill:
                rank = self._param_event_ranks[position]
                event = self._codomain_event_shape()[-rank:]
                value = params[position]
                params[position] = value.expand(*value.shape[:-rank], *event)
        return [
            value.to(torch.bool)
            if constraint == "boolean"
            else value.to(torch.int64)
            if constraint is not None and integer
            else value
            for value, constraint, integer in zip(
                params, self._param_constraints, self._param_integers, strict=True
            )
        ]

    def _codomain_event_shape(self) -> tuple[int, ...]:
        """The codomain's event shape: its intrinsic shape, or its width.

        Returns
        -------
        tuple[int, ...]
            The intrinsic shape of a structured codomain, otherwise
            ``(dim,)``.

        Raises
        ------
        ValueError
            If the codomain carries no event width.
        """
        codomain = self.codomain
        intrinsic = getattr(codomain, "intrinsic_shape", None)
        if intrinsic:
            return tuple(int(extent) for extent in intrinsic)
        width = getattr(codomain, "dim", None)
        if not isinstance(width, int):
            raise ValueError(
                f"{type(codomain).__name__} has no event width to fill a scalar along"
            )
        return (width,)

    def _parts_params(
        self,
        parts: ParameterParts,
        point_dtype: torch.dtype | None = None,
        *,
        compact_scalars: bool = False,
    ) -> list[torch.Tensor]:
        """The parameters `_resolve_params` reads from the packed parts.

        Each variable parameter is read from its own argument, at the
        rows and shape the packed input gives it, so the matrix and
        vector arguments are not copied into one input and sliced back
        out. Where the widths the family reads off the packed input do
        not split it along the arguments, the parts are packed and read
        as `_resolve_params` reads them.

        Parameters
        ----------
        parts : ParameterParts
            The variable parameters, as a draw step passes them.
        point_dtype : torch.dtype or None
            The dtype of the value being scored, when there is one.
        compact_scalars : bool
            Let the density broadcast shared scalar bindings when scoring.

        Returns
        -------
        list of torch.Tensor
            One tensor per parameter, equal to
            ``_resolve_params(stack_parameters(*parts), point_dtype)`` after
            broadcasting.
        """
        tensors, ranks, dims = parts
        positions = [
            pos for pos, (kind, _) in enumerate(self._param_spec) if kind == "var"
        ]
        if not tensors or len(tensors) != len(positions):
            return self._resolve_params(
                stack_parameters(tensors, ranks, dims), point_dtype
            )
        dtype, shaped, rows = parameter_rows(tensors, ranks, dims)
        widths = [int(block.shape[-1]) for block in shaped]
        if self._variable_widths(sum(widths)) != widths:
            return self._resolve_params(
                stack_parameters(tensors, ranks, dims), point_dtype
            )
        variables: list[torch.Tensor] = []
        batch_ranks: list[int] = []
        for pos, tensor, block, width in zip(
            positions, tensors, shaped, widths, strict=True
        ):
            event_rank = self._param_event_ranks[pos]
            if event_rank >= 2:
                shape = self._param_shapes[pos]
                assert shape is not None
                value = tensor.to(dtype).reshape(block.shape[0], *shape)
                if block.shape[0] != rows:
                    value = value.expand(rows, *shape)
            elif width == 1 and event_rank < 1:
                scalar_rows = block.shape[0] if compact_scalars and rows else rows
                value = _row_scalars(tensor.to(dtype), scalar_rows)
            else:
                value = block if block.shape[0] == rows else block.expand(rows, width)
            variables.append(value)
            batch_ranks.append(value.dim() - event_rank)
        return self._with_literals(
            variables, batch_ranks, rows, dtype, shaped[0].device, point_dtype
        )

    def _is_shared_vector(self, x: torch.Tensor) -> bool:
        """Whether a 1-D input is one shared vector rather than a column.

        A family whose one variable parameter is a vector reads a 1-D
        input of that vector's declared width as a single row, as the
        stacking of program arguments does for a shared ``(dim,)``
        vector; any other 1-D input is one scalar per row.

        Parameters
        ----------
        x : torch.Tensor
            A 1-D input.

        Returns
        -------
        bool
            Whether ``x`` is the one vector parameter's value.
        """
        variables = [
            (value, rank)
            for (kind, value), rank in zip(
                self._param_spec, self._param_event_ranks, strict=True
            )
            if kind == "var"
        ]
        if len(variables) != 1:
            return False
        width, rank = variables[0]
        return rank >= 1 and width is not None and int(width) == x.shape[0] > 1

    def _variable_widths(self, stacked: int) -> list[int]:
        """The column count of each variable parameter.

        A declared width is taken as given. A parameter whose binding
        had no known type leaves its width unresolved (``None``), and
        the stacked width resolves it: beside one unresolved vector
        parameter, each unresolved scalar parameter is one column per
        row and the vector takes the rest; otherwise one unresolved
        scalar takes every remaining column, and several take an equal
        share when that share is one column per row or one per
        coordinate of the codomain. The columns must be
        accounted for exactly, so a mis-declared width is an error
        rather than a silent shift of columns between parameters.

        Parameters
        ----------
        stacked : int
            The width of the stacked variable parameters.

        Returns
        -------
        list[int]
            One width per ``var`` entry of the parameter specification.

        Raises
        ------
        ValueError
            If the declared widths do not account for the stacked width,
            or the unresolved widths admit no single reading.
        """
        variables = [
            (value, rank)
            for (kind, value), rank in zip(
                self._param_spec, self._param_event_ranks, strict=True
            )
            if kind == "var"
        ]
        declared = [width for width, _ in variables]
        known = sum(int(width) for width in declared if width is not None)
        remainder = stacked - known
        open_scalars = sum(1 for w, r in variables if w is None and r < 1)
        open_vectors = sum(1 for w, r in variables if w is None and r >= 1)
        if not open_scalars and not open_vectors:
            if remainder != 0:
                raise ValueError(
                    "MixedInlineDistribution: the stacked parameters have "
                    f"{stacked} columns, but the declared widths sum to {known}; "
                    "a parameter's declared width disagrees with its value"
                )
            return [int(width) for width in declared if width is not None]
        coordinates = int(getattr(self.codomain, "dim", 1))
        scalar_share: int
        vector_share = 0
        if open_vectors == 1:
            # Beside a vector parameter, a scalar one is one value per
            # row; the vector takes the rest.
            scalar_share = 1
            vector_share = remainder - open_scalars
        elif open_vectors == 0 and open_scalars == 1 and remainder >= 1:
            scalar_share = remainder
        elif open_vectors == 0 and remainder in (
            open_scalars,
            open_scalars * coordinates,
        ):
            scalar_share = remainder // open_scalars
        else:
            scalar_share = 0
        if (open_scalars and scalar_share < 1) or (open_vectors and vector_share < 1):
            raise ValueError(
                "MixedInlineDistribution: the stacked parameters have "
                f"{stacked} columns; after the declared widths ({known}) the "
                f"{remainder} remaining cannot be divided among "
                f"{open_scalars + open_vectors} parameters of unknown width as "
                "one column per row or one per coordinate of the "
                f"{coordinates}-dimensional codomain"
            )
        return [
            int(width)
            if width is not None
            else (vector_share if rank >= 1 else scalar_share)
            for width, rank in variables
        ]

    def build(self, params: list[torch.Tensor]) -> D.Distribution:
        """The family's law at resolved parameters, each inside its set.

        Parameters
        ----------
        params : list[torch.Tensor]
            One tensor per parameter, any batch axes leading.

        Returns
        -------
        torch.distributions.Distribution
            The law.

        Raises
        ------
        ValueError
            If a parameter lies outside the set its family's record names,
            with the site, the parameter and the value.
        """
        self._demand(params, self._read_positions)
        return self._dist_builder(params)

    def _build_scored(self, params: list[torch.Tensor]) -> D.Distribution:
        """The law to score at, checking what a finite density leaves open.

        Parameters
        ----------
        params : list[torch.Tensor]
            One tensor per parameter, any batch axes leading.

        Returns
        -------
        torch.distributions.Distribution
            The law. Its density must be finite, or `_demand` run on the
            discharged parameters, before the score is used.

        Raises
        ------
        ValueError
            As `build` raises it.
        """
        self._demand(params, self._read_positions - self._discharged)
        for position in self._discharged:
            # The builder need not check what the density answers.
            domain = self._param_domains[position]
            if domain is not None:
                for implied in IMPLIED_CONSTRAINTS.get(domain.constraint, ()):
                    parameter_domains.record_check(params[position], implied)
        try:
            return self._dist_builder(params)
        except ValueError:
            # The family's own validator names neither the site nor the set.
            self._demand(params, self._discharged)
            raise

    def _demand(self, params: list[torch.Tensor], positions: frozenset[int]) -> None:
        """Refuse parameters outside the sets their family's record names.

        Parameters
        ----------
        params : list[torch.Tensor]
            One tensor per parameter, any batch axes leading.
        positions : frozenset[int]
            Those to check. A relation is checked with any it relates.

        Raises
        ------
        ValueError
            If one is refused, with the site, the parameter and the value.
        """
        if not positions:
            return
        try:
            for position, (value, domain) in enumerate(
                zip(params, self._param_domains, strict=True)
            ):
                if domain is None or position not in positions:
                    continue
                demand_parameter(
                    parameter_domains.distinct_entries(
                        value, constraint_event_dim(domain.constraint)
                    ),
                    domain.family,
                    domain.parameter,
                    domain.constraint,
                    rejects=True,
                )
                for implied in IMPLIED_CONSTRAINTS.get(domain.constraint, ()):
                    parameter_domains.record_check(value, implied)
            for condition in self._param_conditions:
                if positions.isdisjoint(condition.positions):
                    continue
                demand_condition(
                    condition.family,
                    condition.name,
                    self._aligned(params, condition.positions),
                    rejects=True,
                )
        except ParameterDomainError as error:
            error.site = self.site
            raise

    def _demand_literals(self) -> None:
        """Refuse a law whose fixed parameters are outside their sets.

        A parameter fixed when the law is made is checked here and at no
        call.

        Raises
        ------
        ValueError
            If one is refused.
        """
        fixed: list[torch.Tensor | None] = [
            None
            if kind not in ("lit", "const")
            else torch.as_tensor(value)
            if isinstance(value, torch.Tensor)
            else torch.tensor(float(value), dtype=torch.float64)
            if isinstance(value, int | float)
            else None
            for kind, value in self._param_spec
        ]
        for value, domain in zip(fixed, self._param_domains, strict=True):
            if value is not None and domain is not None:
                demand_parameter(
                    value, domain.family, domain.parameter, domain.constraint
                )
        for condition in self._param_conditions:
            related = [fixed[position] for position in condition.positions]
            given = tuple(value for value in related if value is not None)
            if len(given) == len(related):
                demand_condition(condition.family, condition.name, given)

    def _aligned(
        self, params: list[torch.Tensor], positions: tuple[int, ...]
    ) -> tuple[torch.Tensor, ...]:
        """Some parameters with their batch axes aligned from the first.

        Parameters
        ----------
        params : list[torch.Tensor]
            One tensor per parameter.
        positions : tuple[int, ...]
            Those to align.

        Returns
        -------
        tuple[torch.Tensor, ...]
            Each with unit axes between its batch axes and its own, so that
            its batch rank is the greatest among them.
        """
        ranks = [self._param_event_ranks[position] for position in positions]
        batch = max(
            params[position].dim() - rank
            for position, rank in zip(positions, ranks, strict=True)
        )
        return tuple(
            value.reshape(
                *value.shape[: value.dim() - rank],
                *(1,) * (batch - value.dim() + rank),
                *value.shape[value.dim() - rank :],
            )
            for value, rank in (
                (params[position], rank)
                for position, rank in zip(positions, ranks, strict=True)
            )
        )

    def _get_dist(self, x: torch.Tensor) -> D.Distribution:
        """Build the distribution at an input.

        Parameters
        ----------
        x : torch.Tensor
            The stacked inline arguments.

        Returns
        -------
        torch.distributions.Distribution
            The distribution the builder makes of the resolved
            parameters.
        """
        return _validated_build(self.build, self._resolve_params(x))

    def rsample(
        self, x: torch.Tensor, sample_shape: torch.Size = torch.Size()
    ) -> torch.Tensor:
        """Sample from the distribution.

        Parameters
        ----------
        x : torch.Tensor
            Stacked variable parameters.
        sample_shape : torch.Size
            Additional leading sample dimensions.

        Returns
        -------
        torch.Tensor
            Samples from the distribution.
        """
        return self._rsample_at(self._resolve_params(x), sample_shape)

    def rsample_parts(
        self, parts: ParameterParts, sample_shape: torch.Size = torch.Size()
    ) -> torch.Tensor:
        """Sample at the parameters given as parts.

        Parameters
        ----------
        parts : ParameterParts
            The variable parameters, as a draw step passes them.
        sample_shape : torch.Size
            Additional leading sample dimensions.

        Returns
        -------
        torch.Tensor
            ``rsample`` at the parameters packed by `stack_parameters`.
        """
        return self._rsample_at(self._parts_params(parts), sample_shape)

    def _rsample_at(
        self, params: list[torch.Tensor], sample_shape: torch.Size
    ) -> torch.Tensor:
        """Sample at resolved parameters.

        Parameters
        ----------
        params : list[torch.Tensor]
            One tensor per parameter.
        sample_shape : torch.Size
            Additional leading sample dimensions.

        Returns
        -------
        torch.Tensor
            Samples from the distribution.
        """
        dist = _validated_build(self.build, params)
        if self._discrete:
            # Discrete samples are kept at the distribution's native
            # batch shape; downstream code unpacks as needed.
            return _discrete_sample(dist, torch.Size(sample_shape), self._support)
        if getattr(dist, "has_rsample", True):
            result = rsample_distribution(dist, sample_shape)
        else:
            # Continuous but non-reparameterizable (e.g. VonMises).
            result = dist.sample(sample_shape)
        if result.dim() == 1:
            result = result.unsqueeze(-1)
        return result

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Log-probability under the distribution.

        Parameters
        ----------
        x : torch.Tensor
            Stacked variable parameters.
        y : torch.Tensor
            Observed values.

        Returns
        -------
        torch.Tensor
            Log-probabilities. Shape matches the broadcast of the
            distribution's batch shape with ``y``'s shape, with any
            event dimension summed out.
        """
        return self._log_prob_at(self._resolve_params(x, y.dtype), y)

    def log_prob_parts(self, parts: ParameterParts, y: torch.Tensor) -> torch.Tensor:
        """Log-probability at the parameters given as parts.

        Parameters
        ----------
        parts : ParameterParts
            The variable parameters, as a draw step passes them.
        y : torch.Tensor
            Observed values.

        Returns
        -------
        torch.Tensor
            ``log_prob`` at the parameters packed by `stack_parameters`.
        """
        params = self._parts_params(
            parts, y.dtype, compact_scalars=self._compact_scalar_score and y.ndim == 1
        )
        return self._log_prob_at(params, y)

    def _log_prob_at(self, params: list[torch.Tensor], y: torch.Tensor) -> torch.Tensor:
        """Log-probability at resolved parameters.

        Parameters
        ----------
        params : list[torch.Tensor]
            One tensor per parameter.
        y : torch.Tensor
            Observed values.

        Returns
        -------
        torch.Tensor
            As `log_prob` returns it.

        Raises
        ------
        ParameterDomainError
            If the law refuses its parameters, or a restricted measure has no
            mass, with the site.
        """
        try:
            return self._score_at(params, y)
        except ParameterDomainError as error:
            error.site = self.site
            raise

    def _score_at(self, params: list[torch.Tensor], y: torch.Tensor) -> torch.Tensor:
        """Log-probability at resolved parameters, the site left to the caller.

        Parameters
        ----------
        params : list[torch.Tensor]
            One tensor per parameter.
        y : torch.Tensor
            Observed values.

        Returns
        -------
        torch.Tensor
            As `log_prob` returns it.
        """
        try:
            dist = _validated_build(self._build_scored, params, defer=True)
        except ValueError:
            # The law's own check of a discharged parameter names no site.
            self._demand(params, self._discharged)
            raise
        # A discrete value is scored at its support's dtype: floating
        # for a Boolean or one-hot support, integer otherwise, whether
        # it is observed data or a draw of the site.
        if self._discrete:
            floating = next(
                (p.dtype for p in params if p.dtype.is_floating_point),
                torch.get_default_dtype(),
            )
            y_in = _discrete_value(y, self._support, floating)
        else:
            y_in = y
        # Reconcile y's shape with the distribution's expected
        # event shape: append a trailing singleton if the
        # distribution carries an event dim that y lacks; drop a
        # trailing singleton from y when the distribution is scalar
        # and y carries an extra unit dim from upstream reshapes.
        y_in = _to_event_shape(y_in, dist)
        event_dim = len(dist.event_shape)
        batch_dim = len(dist.batch_shape)
        target_dim = event_dim + batch_dim
        if not self._discrete:
            while y_in.dim() < target_dim:
                # A value holding one whole event lacks the batch axes;
                # any other lacks a trailing coordinate axis.
                whole_event = event_dim > 0 and tuple(
                    y_in.shape[y_in.dim() - event_dim :]
                ) == tuple(dist.event_shape)
                y_in = (
                    y_in.unsqueeze(0)
                    if whole_event or getattr(self, "_structural_batch_ndims", 0)
                    else y_in.unsqueeze(-1)
                )
            while y_in.dim() > target_dim and y_in.shape[-1] == 1:
                y_in = y_in.squeeze(-1)
        if isinstance(dist, _Measure):
            lp = dist.log_prob_normalized(y_in)
        else:
            # A declared closed form reads each parameter at its own shape.
            # For this Normal formula a NaN observation makes its score NaN.
            # The score reduction can also discharge the real support check.
            defer_observation = (
                type(dist) is D.Normal
                and dist._validate_args
                and type(y_in) is torch.Tensor
                and y_in.dtype in (torch.float32, torch.float64)
                and y_in.device.type == "cpu"
                and y_in.layout == torch.strided
                and not depends_on_position(y_in)
                and not is_functorch_wrapped_tensor(y_in)
                and parameter_domains.broadcast_shape(
                    tuple(y_in.shape), tuple(dist.batch_shape)
                )
                is not None
            )
            if defer_observation:
                dist._validate_args = False
            try:
                if (
                    self._dist_builder is _normal_builder
                    and type(dist) is D.Normal
                    and all(
                        type(param) is torch.Tensor
                        and param.layout == torch.strided
                        and all(
                            size <= 1 or stride != 0
                            for size, stride in zip(
                                param.shape, param.stride(), strict=True
                            )
                        )
                        for param in params
                    )
                ):
                    # The builder keeps both input tensors and broadcasts them
                    # for validation. The density can read the original inputs.
                    closed = normal_log_density(dist, y_in, *params)
                else:
                    closed = closed_log_prob(dist, y_in)
                lp = dist.log_prob(y_in) if closed is None else closed
            except ValueError:
                # A parameter outside its set is refused before a point is.
                self._demand(params, self._discharged)
                raise
            finally:
                if defer_observation:
                    dist._validate_args = True
            deferred = deferred_checks(dist) if dist._validate_args else ()
            # A NaN parameter entry makes the density NaN wherever it is
            # read, so a density with no NaN discharges the deferred
            # checks; they run, refusing as before, only when it has one,
            # when it reads no entry, or when it cannot be read on the host.
            # isnan has no gradient. Keeping the sum attached lets a
            # traced joint share it with its final site reduction.
            # A discharged parameter outside its set makes it infinite or
            # NaN, so a finite total discharges those checks with the rest.
            if (defer_observation or deferred or self._discharged) and (
                lp.numel() == 0
                or depends_on_position(lp)
                or is_functorch_wrapped_tensor(lp)
                or not bool(torch.isfinite(lp.sum()))
            ):
                self._demand(params, self._discharged)
                if defer_observation:
                    dist._validate_sample(y_in)
                _check_deferred(dist, deferred)
        # Scalar parameters read one value per coordinate make the
        # coordinates independent draws of one value: their densities
        # sum, as a fixed distribution's do, leaving one per row.
        coordinates = self._scalar_coordinates(params)
        if coordinates > 1 and lp.dim() >= 1 and lp.shape[-1] == coordinates:
            return lp.sum(dim=-1)
        return lp

    def _scalar_coordinates(self, params: list[torch.Tensor]) -> int:
        """How many coordinates per row the scalar parameters carry.

        Parameters
        ----------
        params : list[torch.Tensor]
            The resolved parameters.

        Returns
        -------
        int
            The widest trailing axis among the variable scalar
            parameters read as per-coordinate blocks, or one.
        """
        widths = [
            int(t.shape[-1])
            for position, (t, (kind, _), rank) in enumerate(
                zip(params, self._param_spec, self._param_event_ranks, strict=True)
            )
            if position not in getattr(self, "_context_parameters", ())
            and kind == "var"
            and rank < 1
            and t.dim() >= 2
        ]
        return max(widths, default=1)


def make_fixed_logitnormal(
    mu: float, sigma: float, codomain: AnySpace
) -> FixedDistribution:
    """Create a fixed LogitNormal(mu, sigma) distribution.

    Parameters
    ----------
    mu : float
        Location parameter of the underlying normal.
    sigma : float
        Scale parameter of the underlying normal (positive).
    codomain : AnySpace
        Output space.

    Returns
    -------
    FixedDistribution
        Distribution morphism sampling from LogitNormal(mu, sigma).
    """
    coordinate_shape = _fixed_coordinate_shape(codomain)

    def builder(batch: int, device: torch.device, dtype: torch.dtype) -> D.Distribution:
        mu_t = torch.full((batch, *coordinate_shape), mu, device=device, dtype=dtype)
        sigma_t = torch.full(
            (batch, *coordinate_shape), sigma, device=device, dtype=dtype
        )
        return _logitnormal_builder([mu_t, sigma_t])

    return FixedDistribution(
        codomain, builder, support=family_support("LogitNormal", {}), mappable=True
    )


def make_fixed_uniform(
    low: float, high: float, codomain: AnySpace
) -> FixedDistribution:
    """Create a fixed Uniform(low, high) distribution.

    Parameters
    ----------
    low : float
        Lower bound.
    high : float
        Upper bound.
    codomain : AnySpace
        Output space.

    Returns
    -------
    FixedDistribution
        Distribution morphism sampling from Uniform(low, high).
    """
    coordinate_shape = _fixed_coordinate_shape(codomain)

    def builder(batch: int, device: torch.device, dtype: torch.dtype) -> D.Distribution:
        low_t = torch.full((batch, *coordinate_shape), low, device=device, dtype=dtype)
        high_t = torch.full(
            (batch, *coordinate_shape), high, device=device, dtype=dtype
        )
        return D.Uniform(low_t, high_t)

    return FixedDistribution(
        codomain,
        builder,
        support=family_support("Uniform", {"low": low, "high": high}),
        mappable=True,
    )


def make_fixed_normal(
    loc: float, scale: float, codomain: AnySpace
) -> FixedDistribution:
    """Create a fixed Normal(loc, scale) distribution.

    Parameters
    ----------
    loc : float
        Mean.
    scale : float
        Standard deviation (positive).
    codomain : AnySpace
        Output space.

    Returns
    -------
    FixedDistribution
        Distribution morphism sampling from Normal(loc, scale).
    """
    coordinate_shape = _fixed_coordinate_shape(codomain)

    def builder(batch: int, device: torch.device, dtype: torch.dtype) -> D.Distribution:
        loc_t = torch.full((batch, *coordinate_shape), loc, device=device, dtype=dtype)
        scale_t = torch.full(
            (batch, *coordinate_shape), scale, device=device, dtype=dtype
        )
        return D.Normal(loc_t, scale_t)

    return FixedDistribution(codomain, builder, mappable=True)


def make_fixed_bernoulli(prob: float, codomain: AnySpace) -> FixedDistribution:
    """Create a fixed Bernoulli(prob) distribution.

    Parameters
    ----------
    prob : float
        Success probability.
    codomain : AnySpace
        Output space (FinSet of size 2).

    Returns
    -------
    FixedDistribution
        Distribution morphism sampling from Bernoulli(prob).
    """

    def builder(batch: int, device: torch.device, dtype: torch.dtype) -> D.Distribution:
        probs_t = torch.full((batch,), prob, device=device, dtype=dtype)
        return ClosedBernoulli(probs=probs_t)

    return FixedDistribution(
        codomain,
        builder,
        discrete=True,
        support=family_support("Bernoulli", {}),
        mappable=True,
    )


def make_fixed_beta(
    concentration1: float, concentration0: float, codomain: AnySpace
) -> FixedDistribution:
    """Create a fixed Beta(concentration1, concentration0) distribution.

    Parameters
    ----------
    concentration1 : float
        Alpha parameter.
    concentration0 : float
        Beta parameter.
    codomain : AnySpace
        Output space.

    Returns
    -------
    FixedDistribution
        Distribution morphism sampling from Beta(a, b).
    """
    coordinate_shape = _fixed_coordinate_shape(codomain)

    def builder(batch: int, device: torch.device, dtype: torch.dtype) -> D.Distribution:
        a = torch.full(
            (batch, *coordinate_shape), concentration1, device=device, dtype=dtype
        )
        b = torch.full(
            (batch, *coordinate_shape), concentration0, device=device, dtype=dtype
        )
        return D.Beta(a, b)

    return FixedDistribution(
        codomain, builder, support=family_support("Beta", {}), mappable=True
    )


def make_fixed_logit_beta(
    concentration1: float, concentration0: float, codomain: AnySpace
) -> FixedDistribution:
    """Create a fixed LogitBeta(concentration1, concentration0) distribution.

    The draw is ``logit(p)`` for ``p ~ Beta(concentration1,
    concentration0)``, scored and sampled on the real line by
    [`LogitBeta`][quivers.continuous.log_space.LogitBeta]. The shapes
    are passed through unclamped, so a shape far below one keeps its
    exact density rather than being lifted to a floor.

    Parameters
    ----------
    concentration1 : float
        The Beta shape on ``p`` (positive).
    concentration0 : float
        The Beta shape on ``1 - p`` (positive).
    codomain : AnySpace
        Output space.

    Returns
    -------
    FixedDistribution
        Distribution morphism sampling from LogitBeta(a, b).

    Raises
    ------
    ValueError
        If either shape is not positive.
    """
    _require_positive("LogitBeta", concentration1=concentration1)
    _require_positive("LogitBeta", concentration0=concentration0)
    coordinate_shape = _fixed_coordinate_shape(codomain)

    def builder(batch: int, device: torch.device, dtype: torch.dtype) -> D.Distribution:
        a = torch.full(
            (batch, *coordinate_shape), concentration1, device=device, dtype=dtype
        )
        b = torch.full(
            (batch, *coordinate_shape), concentration0, device=device, dtype=dtype
        )
        return LogitBeta(a, b)

    return FixedDistribution(
        codomain, builder, support=family_support("LogitBeta", {}), mappable=True
    )


def make_fixed_log_gamma(
    concentration: float, rate: float, codomain: AnySpace
) -> FixedDistribution:
    """Create a fixed LogGamma(concentration, rate) distribution.

    The draw is ``log(g)`` for ``g ~ Gamma(concentration, rate)``,
    scored and sampled on the real line by
    [`LogGamma`][quivers.continuous.log_space.LogGamma]. The parameters
    are passed through unclamped, so a shape far below one keeps its
    exact density rather than being lifted to a floor.

    Parameters
    ----------
    concentration : float
        The Gamma shape (positive).
    rate : float
        The Gamma rate (positive).
    codomain : AnySpace
        Output space.

    Returns
    -------
    FixedDistribution
        Distribution morphism sampling from LogGamma(concentration, rate).

    Raises
    ------
    ValueError
        If the shape or the rate is not positive.
    """
    _require_positive("LogGamma", concentration=concentration)
    _require_positive("LogGamma", rate=rate)
    coordinate_shape = _fixed_coordinate_shape(codomain)

    def builder(batch: int, device: torch.device, dtype: torch.dtype) -> D.Distribution:
        conc_t = torch.full(
            (batch, *coordinate_shape), concentration, device=device, dtype=dtype
        )
        rate_t = torch.full(
            (batch, *coordinate_shape), rate, device=device, dtype=dtype
        )
        return LogGamma(conc_t, rate_t)

    return FixedDistribution(
        codomain, builder, support=family_support("LogGamma", {}), mappable=True
    )


def _require_positive(family: str, **parameter: float) -> None:
    """Refuse a literal parameter that is not a positive number.

    Parameters
    ----------
    family : str
        The family, for the diagnostic.
    **parameter : float
        One keyword naming the parameter and giving its value.

    Raises
    ------
    ValueError
        If the value is not positive.
    """
    for name, value in parameter.items():
        if not float(value) > 0.0:
            raise ValueError(f"{family} needs a positive {name}; got {value!r}")


def make_fixed_exponential(rate: float, codomain: AnySpace) -> FixedDistribution:
    """Create a fixed Exponential(rate) distribution.

    Parameters
    ----------
    rate : float
        Rate parameter (positive).
    codomain : AnySpace
        Output space.

    Returns
    -------
    FixedDistribution
        Distribution morphism sampling from Exponential(rate).
    """
    coordinate_shape = _fixed_coordinate_shape(codomain)

    def builder(batch: int, device: torch.device, dtype: torch.dtype) -> D.Distribution:
        rate_t = torch.full(
            (batch, *coordinate_shape), rate, device=device, dtype=dtype
        )
        return D.Exponential(rate_t)

    return FixedDistribution(
        codomain, builder, support=family_support("Exponential", {}), mappable=True
    )


def make_fixed_halfcauchy(scale: float, codomain: AnySpace) -> FixedDistribution:
    """Create a fixed HalfCauchy(scale) distribution.

    Parameters
    ----------
    scale : float
        Scale parameter (positive).
    codomain : AnySpace
        Output space.

    Returns
    -------
    FixedDistribution
        Distribution morphism sampling from HalfCauchy(scale).
    """
    coordinate_shape = _fixed_coordinate_shape(codomain)

    def builder(batch: int, device: torch.device, dtype: torch.dtype) -> D.Distribution:
        scale_t = torch.full(
            (batch, *coordinate_shape), scale, device=device, dtype=dtype
        )
        return D.HalfCauchy(scale_t)

    return FixedDistribution(
        codomain, builder, support=family_support("HalfCauchy", {}), mappable=True
    )


def make_fixed_halfnormal(scale: float, codomain: AnySpace) -> FixedDistribution:
    """Create a fixed HalfNormal(scale) distribution.

    Parameters
    ----------
    scale : float
        Scale parameter (positive).
    codomain : AnySpace
        Output space.

    Returns
    -------
    FixedDistribution
        Distribution morphism sampling from HalfNormal(scale).
    """
    coordinate_shape = _fixed_coordinate_shape(codomain)

    def builder(batch: int, device: torch.device, dtype: torch.dtype) -> D.Distribution:
        scale_t = torch.full(
            (batch, *coordinate_shape), scale, device=device, dtype=dtype
        )
        return D.HalfNormal(scale_t)

    return FixedDistribution(
        codomain, builder, support=family_support("HalfNormal", {}), mappable=True
    )


def make_fixed_lognormal(
    loc: float, scale: float, codomain: AnySpace
) -> FixedDistribution:
    """Create a fixed LogNormal(loc, scale) distribution.

    Parameters
    ----------
    loc : float
        Mean of the underlying normal.
    scale : float
        Standard deviation of the underlying normal (positive).
    codomain : AnySpace
        Output space.

    Returns
    -------
    FixedDistribution
        Distribution morphism sampling from LogNormal(loc, scale).
    """
    coordinate_shape = _fixed_coordinate_shape(codomain)

    def builder(batch: int, device: torch.device, dtype: torch.dtype) -> D.Distribution:
        loc_t = torch.full((batch, *coordinate_shape), loc, device=device, dtype=dtype)
        scale_t = torch.full(
            (batch, *coordinate_shape), scale, device=device, dtype=dtype
        )
        return D.LogNormal(loc_t, scale_t)

    return FixedDistribution(
        codomain, builder, support=family_support("LogNormal", {}), mappable=True
    )


def make_fixed_gamma(
    concentration: float, rate: float, codomain: AnySpace
) -> FixedDistribution:
    """Create a fixed Gamma(concentration, rate) distribution.

    Parameters
    ----------
    concentration : float
        Shape parameter (positive).
    rate : float
        Rate parameter (positive).
    codomain : AnySpace
        Output space.

    Returns
    -------
    FixedDistribution
        Distribution morphism sampling from Gamma(concentration, rate).
    """
    coordinate_shape = _fixed_coordinate_shape(codomain)

    def builder(batch: int, device: torch.device, dtype: torch.dtype) -> D.Distribution:
        conc_t = torch.full(
            (batch, *coordinate_shape), concentration, device=device, dtype=dtype
        )
        rate_t = torch.full(
            (batch, *coordinate_shape), rate, device=device, dtype=dtype
        )
        return D.Gamma(conc_t, rate_t)

    return FixedDistribution(
        codomain, builder, support=family_support("Gamma", {}), mappable=True
    )


def make_fixed_dirichlet(
    concentration: float | list[float], codomain: AnySpace
) -> FixedDistribution:
    """Create a fixed Dirichlet(concentration) distribution on the simplex
    over the codomain's element axis.

    Parameters
    ----------
    concentration : float or list of float
        Concentration parameter. A scalar is broadcast to all simplex
        components (symmetric Dirichlet). A list / tuple of length
        equal to the codomain's dimension specifies per-component
        concentrations. Each entry must be positive.
    codomain : AnySpace
        Output space; its ``dim`` attribute gives the simplex
        dimension (the number of components).

    Returns
    -------
    FixedDistribution
        Distribution morphism sampling from the chosen Dirichlet on
        the (d-1)-simplex embedded in ``R^d``.
    """
    d = getattr(codomain, "dim", 1)
    if d < 1:
        raise ValueError(f"Dirichlet codomain must have positive dim, got dim={d}")
    if isinstance(concentration, (list, tuple)):
        if len(concentration) == 1:
            # Single-element sequence is treated as a scalar
            # (symmetric Dirichlet); broadcast to the codomain's
            # simplex dimension.
            conc_values = [float(concentration[0])] * d
        elif len(concentration) != d:
            raise ValueError(
                f"Dirichlet concentration vector has length "
                f"{len(concentration)} but codomain has dim={d}"
            )
        else:
            conc_values = [float(c) for c in concentration]
    else:
        conc_values = [float(concentration)] * d
    if any(c <= 0.0 for c in conc_values):
        raise ValueError(
            f"Dirichlet concentration must be positive componentwise, got {conc_values}"
        )
    conc_tuple = tuple(conc_values)

    def builder(batch: int, device: torch.device, dtype: torch.dtype) -> D.Distribution:
        conc_t = torch.tensor(conc_tuple, device=device, dtype=dtype).expand(batch, d)
        return D.Dirichlet(conc_t)

    return FixedDistribution(
        codomain, builder, support=family_support("Dirichlet", {}), mappable=True
    )


def make_fixed_truncated_normal(
    mu: float,
    sigma: float,
    low: float,
    high: float,
    codomain: AnySpace,
) -> FixedDistribution:
    """Create a fixed truncated normal with literal parameters."""
    coordinate_shape = _fixed_coordinate_shape(codomain)

    def builder(batch: int, device: torch.device, dtype: torch.dtype) -> D.Distribution:
        params = [
            torch.full((batch, *coordinate_shape), value, device=device, dtype=dtype)
            for value in (mu, sigma, low, high)
        ]
        return _truncated_normal_builder(params)

    return FixedDistribution(
        codomain,
        builder,
        support=family_support("TruncatedNormal", {"low": low, "high": high}),
        mappable=True,
    )


def make_fixed_categorical(
    values: object,
    codomain: AnySpace,
    *,
    parameterization: str,
) -> FixedDistribution:
    """Create a literal categorical from probabilities or logits.

    Parameters
    ----------
    values : object
        Real scalar or sequence of real scalar weights. A scalar repeats
        over the codomain; a scalar tensor retains its numeric value.
    codomain : AnySpace
        Existing finite response space fixing the number of categories.
    parameterization : str
        The selected ``probs`` or ``logits`` parameterization.

    Returns
    -------
    FixedDistribution
        Native categorical morphism with its ordinary support validation.

    Raises
    ------
    TypeError
        If a weight is not a real scalar literal.
    ValueError
        If a weight vector's length differs from the codomain cardinality.
    """
    cardinality = int(getattr(codomain, "cardinality", getattr(codomain, "size", 2)))
    if isinstance(values, (list, tuple)):
        vector = [float(_literal_scalar(value, "Categorical")) for value in values]
        if len(vector) != cardinality:
            raise ValueError(
                f"Categorical {parameterization} vector has length "
                f"{len(vector)} but codomain has cardinality={cardinality}"
            )
    else:
        vector = [float(_literal_scalar(values, "Categorical"))] * cardinality

    def builder(batch: int, device: torch.device, dtype: torch.dtype) -> D.Distribution:
        parameter = torch.tensor(vector, device=device, dtype=dtype).expand(
            batch, cardinality
        )
        if parameterization == "logits":
            return _ValidatedCategorical(logits=parameter)
        return _ValidatedCategorical(probs=parameter)

    return FixedDistribution(
        codomain,
        builder,
        discrete=True,
        support=_constraints.integer_interval(0, cardinality - 1),
        mappable=True,
    )


def make_fixed_lkj_cholesky(
    concentration: float, codomain: AnySpace
) -> FixedDistribution:
    """Create a fixed LKJ prior over Cholesky factors of correlation matrices.

    Parameters
    ----------
    concentration : float
        The LKJ shape, positive; one is uniform over correlation
        matrices and larger values concentrate toward the identity.
    codomain : AnySpace
        Output space; its ``cardinality`` or ``dim`` gives the
        correlation matrix's size, as for the variable-parameter form.

    Returns
    -------
    FixedDistribution
        Distribution morphism sampling lower-triangular Cholesky factors.

    Raises
    ------
    ValueError
        If ``concentration`` is not positive, or the codomain does not
        fix a matrix size of at least two.
    """
    if concentration <= 0.0:
        raise ValueError(
            f"LKJCholesky concentration must be positive, got {concentration}"
        )
    dim = _codomain_dim_or_raise("LKJCholesky", codomain)
    if dim < 2:
        raise ValueError(f"LKJCholesky needs a matrix size of at least 2, got {dim}")

    def builder(batch: int, device: torch.device, dtype: torch.dtype) -> D.Distribution:
        shape = torch.full((batch,), float(concentration), device=device, dtype=dtype)
        return OnionLKJCholesky(dim, shape)

    return FixedDistribution(
        codomain, builder, support=family_support("LKJCholesky", {}), mappable=True
    )


# Families whose all-literal factory takes a single vector
# argument (a ``list[float]`` or ``tuple[float, ...]``) rather than
# one positional float per scalar parameter. The inline call site in
# ``make_inline_distribution`` re-bundles the splat-flattened
# literals into a list before invoking the factory.
_VECTOR_PARAM_FAMILIES: frozenset[str] = frozenset({"Dirichlet"})


_FIXED_FACTORIES: dict[str, tuple[tuple[str, ...], Callable]] = {
    "LogitNormal": (("mu", "sigma"), make_fixed_logitnormal),
    "Normal": (("loc", "scale"), make_fixed_normal),
    "Uniform": (("low", "high"), make_fixed_uniform),
    "Bernoulli": (("probs",), make_fixed_bernoulli),
    "Beta": (("concentration1", "concentration0"), make_fixed_beta),
    "Exponential": (("rate",), make_fixed_exponential),
    "HalfCauchy": (("scale",), make_fixed_halfcauchy),
    "HalfNormal": (("scale",), make_fixed_halfnormal),
    "LogNormal": (("loc", "scale"), make_fixed_lognormal),
    "Gamma": (("concentration", "rate"), make_fixed_gamma),
    "LogGamma": (("concentration", "rate"), make_fixed_log_gamma),
    "LogitBeta": (("concentration1", "concentration0"), make_fixed_logit_beta),
    "Dirichlet": (("concentration",), make_fixed_dirichlet),
    "LKJCholesky": (("concentration",), make_fixed_lkj_cholesky),
    "TruncatedNormal": (
        ("mu", "sigma", "low", "high"),
        make_fixed_truncated_normal,
    ),
}


def family_support(
    family: str, literals: Mapping[str, float]
) -> _constraints.Constraint:
    """The support of a builtin family at the parameters a source writes out.

    Parameters
    ----------
    family : str
        The family's source name.
    literals : Mapping[str, float]
        The parameters given as numbers, by name.

    Returns
    -------
    torch.distributions.constraints.Constraint
        The interval between the bounds of a ``Uniform`` or a
        ``TruncatedNormal`` whose bounds are both numbers, and otherwise
        the support the family declares.

    Raises
    ------
    ValueError
        If no family has the name.
    """
    if family in ("Uniform", "TruncatedNormal") and {"low", "high"} <= set(literals):
        return _constraints.interval(literals["low"], literals["high"])
    if family in FAMILIES:
        return stated_support(family)
    if family in FAMILY_REGISTRY:
        return FAMILY_REGISTRY[family].support
    raise ValueError(f"no family is named {family!r}")


_OPERATOR_PARAM_NAMES: dict[str, tuple[str, ...]] = {
    "PointMass": ("value",),
    "Restrict": ("base", "low", "high", "lower_closed", "upper_closed"),
    "Truncate": ("base", "low", "high", "lower_closed", "upper_closed"),
    "Truncated": ("base", "low", "high"),
    "Pushforward": ("base", "bijector"),
    "Transformed": ("base", "transforms"),
    "Mixture": ("weights", "components"),
    "Independent": ("base", "reinterpreted_batch_ndims"),
    "Normalize": ("base",),
}


def get_inline_param_names(
    family: str, families: FamilyCatalog | None = None
) -> tuple[str, ...] | None:
    """Get the ordered parameter names for an inline family.

    Parameters
    ----------
    family : str
        Distribution family name.

    Returns
    -------
    tuple[str, ...] or None
        Parameter names, or None if not an inline family.
    """
    if families is not None and families.is_custom(family):
        return families.parameter_names(family)
    if family in _OPERATOR_PARAM_NAMES:
        return _OPERATOR_PARAM_NAMES[family]
    if family in _FIXED_FACTORIES:
        return _FIXED_FACTORIES[family][0]
    if family in _FAMILY_BUILDERS:
        return _FAMILY_BUILDERS[family][0]
    if family == "TruncatedNormal":
        return ("mu", "sigma", "low", "high")
    return None


def get_inline_parameterizations(family: str) -> tuple[tuple[str, ...], ...]:
    """Return every complete keyword schema accepted by a family call.

    Most families expose one canonical schema. ``Categorical`` exposes two
    one-parameter schemas so probabilities and logits occupy the same
    source-language level without overloading a positional value.
    """
    canonical = get_inline_param_names(family)
    if canonical is None:
        return ()
    return family_parameterizations(family, canonical)


def _validated_build(
    builder: Callable[[list[torch.Tensor]], D.Distribution],
    params: list[torch.Tensor],
    proven: frozenset[str] = frozenset(),
    defer: bool = False,
) -> D.Distribution:
    """Build a distribution, checking its parameters once per distinct entry.

    The distribution's own constructor checks every parameter against
    its constraint at every entry, a broadcast entry once per
    repetition. The parameters are checked here instead, against the
    same constraints, at each distinct entry (`distinct_entries`), and
    the distribution keeps the validation of its values it would have
    had. A parameter the builder itself checked against the same
    constraint (`parameter_domains.recorded_checks`) is not checked
    again.

    Parameters
    ----------
    builder : Callable[[list[torch.Tensor]], D.Distribution]
        The family's builder.
    params : list[torch.Tensor]
        One tensor per parameter.
    proven : frozenset[str]
        The names, among the distribution's ``arg_constraints``, of
        parameters whose constraints are proven before the run and so
        are not checked in it.
    defer : bool
        Leave unchecked the parameters whose checks the distribution's
        closed-form density answers (`deferred_checks`); the caller runs
        them (`_check_deferred`) when the density it computes is NaN.

    Returns
    -------
    D.Distribution
        The distribution.

    Raises
    ------
    ValueError
        If a parameter violates its constraint.
    """
    validate = D.Distribution._validate_args
    D.Distribution.set_default_validate_args(False)
    try:
        with parameter_domains.recorded_checks() as checked:
            dist = builder(params)
    finally:
        D.Distribution.set_default_validate_args(validate)
    if not validate:
        return dist
    dist._validate_args = True
    if defer:
        proven = proven | frozenset(deferred_checks(dist))
    for name, constraint in dist.arg_constraints.items():
        if name in proven or _constraints.is_dependent(constraint):
            continue
        if name not in dist.__dict__ and isinstance(
            getattr(type(dist), name, None), lazy_property
        ):
            continue
        value = getattr(dist, name)
        if not isinstance(value, torch.Tensor):
            continue
        # The builder's own check of the same constraint holds already.
        if parameter_domains.covered(value, constraint, checked):
            continue
        _check_argument(dist, name, constraint, value)
    return dist


def _check_argument(
    dist: D.Distribution,
    name: str,
    constraint: _constraints.Constraint,
    value: torch.Tensor,
) -> None:
    """Check one parameter of a distribution against its constraint.

    Parameters
    ----------
    dist : D.Distribution
        The distribution.
    name : str
        The parameter's name among its ``arg_constraints``.
    constraint : torch.distributions.constraints.Constraint
        Its constraint.
    value : torch.Tensor
        Its value, checked at each distinct entry.

    Raises
    ------
    ValueError
        With torch's message, if an entry violates the constraint.
    """

    def invalid() -> ValueError:
        """Identify the parameter that violated its constraint."""
        return ValueError(
            f"Expected parameter {name} of distribution "
            f"{type(dist).__name__} to satisfy the constraint "
            f"{constraint!r}, but found invalid values"
        )

    entries = parameter_domains.distinct_entries(value, constraint.event_dim)
    if (
        type(dist) is D.Normal
        and constraint is _constraints.real
        and type(entries) is torch.Tensor
        and entries.device.type == "cpu"
        and entries.layout == torch.strided
        and entries.dtype in (torch.float32, torch.float64)
        and entries.numel() <= 256
        and not is_functorch_wrapped_tensor(entries)
        and not depends_on_position(entries)
        # ATen can guard a tensor scalar read. equal returns a Python bool.
        and not recording_aten()
        and torch.equal(entries, entries)
    ):
        # Extended reals equal themselves, including either infinity. A
        # NaN takes the ordinary path to preserve its rejection context.
        return
    if (
        constraint is _constraints.real
        and entries.dtype
        in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        and entries.layout == torch.strided
        and entries.numel() > 1
        and check_mapped_real(entries, invalid)
    ):
        return
    reject_unless(constraint.check(entries), invalid)


def _check_deferred(dist: D.Distribution, names: tuple[str, ...]) -> None:
    """Run the parameter checks `_validated_build` deferred to the density.

    Parameters
    ----------
    dist : D.Distribution
        The distribution.
    names : tuple[str, ...]
        The deferred parameters (`deferred_checks`).

    Raises
    ------
    ValueError
        With torch's message, if an entry violates its constraint.
    """
    for name in names:
        _check_argument(dist, name, dist.arg_constraints[name], getattr(dist, name))


def _normal_builder(params: list[torch.Tensor]) -> D.Distribution:
    """Build Normal from [loc, scale]."""
    return D.Normal(params[0], parameter_domains.positive_parameter(params[1]))


def _bernoulli_builder(params: list[torch.Tensor]) -> D.Distribution:
    """Build Bernoulli from [probs].

    A success probability of zero or one is the point mass at failure
    or success. Values outside the closed unit interval are refused.
    """
    return ClosedBernoulli(
        probs=parameter_domains._validate_parameter(
            params[0], _constraints.unit_interval
        )
    )


def _truncated_normal_builder(
    params: list[torch.Tensor], *, validate_args: bool | None = None
) -> D.Distribution:
    """Build TruncatedNormal from [mu, sigma, low, high]."""
    mu, sigma, low, high = params
    return TruncatedNormal(
        mu,
        parameter_domains.positive_parameter(sigma),
        low,
        high,
        validate_args=validate_args,
    )


class _LogitNormal(D.TransformedDistribution):
    """A sigmoid-transformed Normal with density on the open unit interval."""

    _batch_parameter_ranks = {"loc": 0, "scale": 0}
    _sigmoid = SigmoidBijector()

    def __init__(
        self, loc: torch.Tensor, scale: torch.Tensor, validate_args: bool | None = None
    ) -> None:
        base = D.Normal(loc, scale, validate_args=validate_args)
        self.loc, self.scale = base.loc, base.scale
        super().__init__(base, [D.SigmoidTransform()], validate_args=validate_args)

    def expand(self, batch_shape, _instance=None):
        return _LogitNormal(
            self.loc.expand(batch_shape),
            self.scale.expand(batch_shape),
            validate_args=self._validate_args,
        )

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        # Only evaluate the inverse in its domain, including in the backward pass.
        inside = (value > 0) & (value < 1)
        point = torch.where(inside, value, 0.5)
        return torch.where(
            inside,
            self.base_dist.log_prob(self._sigmoid.inverse(point))
            + self._sigmoid.inverse_log_det_jacobian(point),
            -torch.inf,
        )


def _logitnormal_builder(params: list[torch.Tensor]) -> D.Distribution:
    """Build LogitNormal from [mu, sigma]."""
    return _LogitNormal(params[0], parameter_domains.positive_parameter(params[1]))


def _logit_beta_builder(params: list[torch.Tensor]) -> D.Distribution:
    """Build LogitBeta from [concentration1, concentration0], unclamped.

    The distribution checks that both shapes are positive, so a shape
    that has reached zero raises rather than being lifted to a floor.
    """
    return LogitBeta(params[0], params[1], validate_args=True)


def _log_gamma_builder(params: list[torch.Tensor]) -> D.Distribution:
    """Build LogGamma from [concentration, rate], unclamped.

    The distribution checks that both parameters are positive, so a
    parameter that has reached zero raises rather than being lifted to
    a floor.
    """
    return LogGamma(params[0], params[1], validate_args=True)


def _uniform_builder(params: list[torch.Tensor]) -> D.Distribution:
    """Build Uniform from [low, high]."""
    return D.Uniform(params[0], params[1])


def _beta_builder(params: list[torch.Tensor]) -> D.Distribution:
    """Build Beta from [concentration1, concentration0]."""
    return D.Beta(
        parameter_domains.positive_parameter(params[0]),
        parameter_domains.positive_parameter(params[1]),
    )


def _exponential_builder(params: list[torch.Tensor]) -> D.Distribution:
    """Build Exponential from [rate]."""
    return D.Exponential(parameter_domains.positive_parameter(params[0]))


def _halfcauchy_builder(params: list[torch.Tensor]) -> D.Distribution:
    """Build HalfCauchy from [scale]."""
    return D.HalfCauchy(parameter_domains.positive_parameter(params[0]))


def _halfnormal_builder(params: list[torch.Tensor]) -> D.Distribution:
    """Build HalfNormal from [scale]."""
    return D.HalfNormal(parameter_domains.positive_parameter(params[0]))


def _lognormal_builder(params: list[torch.Tensor]) -> D.Distribution:
    """Build LogNormal from [loc, scale]."""
    return D.LogNormal(params[0], parameter_domains.positive_parameter(params[1]))


def _gamma_builder(params: list[torch.Tensor]) -> D.Distribution:
    """Build Gamma from [concentration, rate]."""
    return D.Gamma(
        parameter_domains.positive_parameter(params[0]),
        parameter_domains.positive_parameter(params[1]),
    )


def _dirichlet_builder(params: list[torch.Tensor]) -> D.Distribution:
    """Build Dirichlet from [concentration]. The concentration tensor is
    ``(batch,)`` for scalar input (broadcast to the simplex dimension at
    sample time) or ``(batch, d)`` for a per-fibre vector."""
    return D.Dirichlet(parameter_domains.positive_parameter(params[0]))


def _logistic_builder(params: list[torch.Tensor]) -> D.Distribution:
    """Build a Logistic distribution from [loc, scale].

    torch does not ship a `Logistic` directly; it is constructed as a
    location-scale transform of the standard logistic, which torch
    exposes as a `TransformedDistribution` of a base Uniform through
    the logit map. The implementation here uses a
    `TransformedDistribution(Uniform(0, 1), [SigmoidTransform().inv,
    AffineTransform(loc, scale)])` which has the right density.
    """
    loc = params[0]
    scale = parameter_domains.positive_parameter(params[1])
    base = D.Uniform(torch.zeros_like(loc), torch.ones_like(loc))
    return D.TransformedDistribution(
        base,
        [
            D.transforms.SigmoidTransform().inv,
            D.transforms.AffineTransform(loc=loc, scale=scale),
        ],
    )


class _HalfStudentT(D.Distribution):
    """Half-Student-t distribution: the folded form of a centered
    Student-t.

    `log_prob(x) = log 2 + StudentT(df, 0, scale).log_prob(x)` for
    `x >= 0`, and `-inf` otherwise. Mirrors the structure
    `torch.distributions.HalfNormal` uses (override `log_prob`
    directly rather than route through `TransformedDistribution`
    with `AbsTransform`, which lacks `log_abs_det_jacobian`).
    """

    arg_constraints = {
        "df": _constraints.positive,
        "scale": _constraints.positive,
    }
    support = _constraints.nonnegative
    has_rsample = False

    def __init__(
        self,
        df: torch.Tensor,
        scale: torch.Tensor,
        validate_args: bool | None = None,
    ) -> None:
        self.df = df
        self.scale = scale
        self._base = D.StudentT(df, torch.zeros_like(scale), scale)
        super().__init__(
            batch_shape=self._base.batch_shape,
            validate_args=validate_args,
        )

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        lp = self._base.log_prob(value) + math.log(2.0)
        return torch.where(value >= 0, lp, torch.full_like(lp, float("-inf")))

    def sample(self, sample_shape: torch.Size = torch.Size()) -> torch.Tensor:
        return self._base.sample(sample_shape).abs()


def _half_student_t_builder(params: list[torch.Tensor]) -> D.Distribution:
    """Build a half-Student-t distribution from [df, scale].

    Uses the explicit `_HalfStudentT` class (which overrides
    `log_prob` with the folded identity) rather than
    `TransformedDistribution(StudentT, AbsTransform)`, because
    torch's `AbsTransform` does not implement
    `log_abs_det_jacobian` and the transformed-distribution
    `log_prob` would crash with `NotImplementedError`.
    """
    df = parameter_domains.positive_parameter(params[0])
    scale = parameter_domains.positive_parameter(params[1])
    return _HalfStudentT(df, scale)


def _beta_binomial_builder(params: list[torch.Tensor]) -> D.Distribution:
    """Build a Beta-Binomial distribution from [total_count,
    concentration1, concentration0].

    The distribution is the shared native beta-binomial, whose
    stable `log_prob` exposes `sample`, `mean`, and `variance`
    directly and keeps the inline path free of a transpile import. Zero
    trials is the point mass at zero. Negative or noninteger trial counts
    are refused.
    """
    total_count = parameter_domains._validate_parameter(
        params[0], _constraints.nonnegative_integer
    )
    a = parameter_domains.positive_parameter(params[1])
    b = parameter_domains.positive_parameter(params[2])
    return _BetaBinomial(total_count, a, b)


_DIM_DEPENDENT_FAMILIES: frozenset[str] = frozenset(
    {"LKJCholesky", "Dirichlet", "LogisticNormal"}
)


def _dim_dependent_builder(
    family: str, codomain: AnySpace
) -> Callable[[list[torch.Tensor]], D.Distribution]:
    """Return a dim-aware builder closure for a family whose torch
    distribution needs the matrix / vector dimension at construction
    time.

    LKJ's dimension fixes its Cholesky factor's shape. Dirichlet uses
    the codomain dimension to broadcast one symmetric concentration over
    every simplex coordinate. LogisticNormal draws a ``K``-simplex by
    stick-breaking ``K - 1`` independent normal coordinates, each at its
    scalar ``loc`` and ``scale``. The closures retain that dimension, with
    expansion as a view so gradients return to the supplied parameters.
    """
    dim = _codomain_dim_or_raise(family, codomain)
    if family == "Dirichlet":
        if dim < 1:
            raise ValueError("Dirichlet requires a positive event dimension")

        def _dirichlet(params: list[torch.Tensor]) -> D.Distribution:
            concentration = parameter_domains.positive_parameter(params[0])
            if concentration.dim() == 0:
                concentration = concentration.expand(dim)
            elif concentration.shape[-1] == 1:
                concentration = concentration.expand(*concentration.shape[:-1], dim)
            elif concentration.shape[-1] != dim:
                raise ValueError(
                    f"Dirichlet concentration has width {concentration.shape[-1]}, but its event dimension is {dim}"
                )
            return D.Dirichlet(concentration)

        return _dirichlet
    if family == "LogisticNormal":
        if dim < 1:
            raise ValueError("LogisticNormal requires a positive event dimension")

        def _stick_breaking_coordinates(parameter: torch.Tensor) -> torch.Tensor:
            # A scalar parameter arrives with the batch axes alone; each
            # batch entry spreads over the stick-breaking coordinates.
            return parameter.unsqueeze(-1).expand(*parameter.shape, dim - 1)

        def _logistic_normal(params: list[torch.Tensor]) -> D.Distribution:
            loc = _stick_breaking_coordinates(params[0])
            scale = _stick_breaking_coordinates(
                parameter_domains.positive_parameter(params[1])
            )
            return D.LogisticNormal(loc, scale)

        return _logistic_normal
    if family == "LKJCholesky":

        def _builder(params: list[torch.Tensor]) -> D.Distribution:
            concentration = parameter_domains.positive_parameter(params[0])
            return OnionLKJCholesky(dim, concentration)

        return _builder
    raise ValueError(
        f"_dim_dependent_builder: family {family!r} is marked "
        "dim-dependent but no closure factory is registered"
    )


def _codomain_dim_or_raise(family: str, codomain: AnySpace) -> int:
    """Resolve the matrix / vector dimension a dim-dependent family
    requires from its ``codomain``.

    Supported codomain shapes: anything that exposes a ``cardinality``
    field (the FinSet case for ``object Dim : FinSet K``), a ``dim``
    field (Euclidean / CholeskyFactor / Simplex / PositiveReals), or a
    callable ``shape`` property reducing to a single integer.

    Raises `ValueError` rather than silently coercing to a wrong dim,
    because a wrong LKJCholesky dim is the kind of bug that produces a
    numerically valid but semantically wrong density.
    """
    card = getattr(codomain, "cardinality", None)
    if isinstance(card, int):
        return card
    dim_attr = getattr(codomain, "dim", None)
    if isinstance(dim_attr, int):
        return dim_attr
    raise ValueError(
        f"_codomain_dim_or_raise: cannot resolve matrix dimension "
        f"for inline family {family!r} from codomain "
        f"{type(codomain).__name__} (no `cardinality` or `dim` "
        "attribute). Declare the codomain with an explicit size "
        "(e.g., `object Dim : FinSet 4`) or extend "
        "`_codomain_dim_or_raise` to handle this space kind."
    )


def _zero_inflated_poisson_builder(
    params: list[torch.Tensor],
) -> D.Distribution:
    """Build `ZeroInflatedPoisson` from ``[zero_prob, rate]``.

    Both parameters are validated against their closed domains: a
    ``zero_prob`` of one is the point mass at zero, one of zero the
    plain Poisson, and a ``rate`` of zero the point mass at zero.
    """
    return ZeroInflatedPoisson(
        parameter_domains._validate_parameter(params[0], _constraints.unit_interval),
        parameter_domains._validate_parameter(params[1], _constraints.nonnegative),
    )


def _hurdle_poisson_builder(
    params: list[torch.Tensor],
) -> D.Distribution:
    """Build `HurdlePoisson` from ``[zero_prob, rate]``.

    A ``zero_prob`` of one is the point mass at zero and one of zero
    the zero-truncated Poisson. Values outside ``[0, 1]`` are refused.
    The rate is nonnegative, with the positive component concentrated
    at one when the rate is zero.
    """
    return HurdlePoisson(
        parameter_domains._validate_parameter(params[0], _constraints.unit_interval),
        parameter_domains._validate_parameter(params[1], _constraints.nonnegative),
    )


def _zero_one_inflated_beta_builder(
    params: list[torch.Tensor],
) -> D.Distribution:
    """Build `ZeroOneInflatedBeta` from ``[mu, phi, zoi, coi]``.

    Matches the formula-frontend emit order
    ``observe y <- ZeroOneInflatedBeta(mu, phi, zoi, coi)``.
    """
    return ZeroOneInflatedBeta(
        parameter_domains._validate_parameter(params[0], _constraints.unit_interval),
        parameter_domains.positive_parameter(params[1]),
        parameter_domains._validate_parameter(params[2], _constraints.unit_interval),
        parameter_domains._validate_parameter(params[3], _constraints.unit_interval),
    )


def _mixture_normal_builder(
    params: list[torch.Tensor],
) -> D.Distribution:
    """Build `MixtureNormal` from ``[weights, loc, scale]``.

    Each parameter is a per-row vector of length ``K`` (number of
    mixture components). The DSL surfaces this as:

        observe y : Resp <- MixtureNormal(weights, locs, scales)

    with `weights`, `locs`, `scales` declared as ``K``-dim variables
    (e.g. sampled per-row vectors or host-supplied data tensors).
    """
    return MixtureNormal(
        params[0],
        params[1],
        parameter_domains.positive_parameter(params[2]),
    )


def _ordered_logistic_builder(params: list[torch.Tensor]) -> D.Distribution:
    """Build OrderedLogistic from ``[predictor, cutpoints]``.

    ``predictor`` is shape ``(batch,)``; ``cutpoints`` is either
    ``(batch, K-1)`` (per-row thresholds, the ordinal-mixed-model
    case) or a length-``K-1`` vector broadcast over the batch.

    Cutpoints are not sorted here; the caller (typically a learned
    monotonic transform or a fixed list) is responsible for ordering.
    Unsorted cutpoints produce negative differences and the
    distribution's log-prob clamp will return ``log(0)`` for the
    affected rows, surfacing the bug at training time.
    """
    return OrderedLogistic(params[0], params[1])


def _ordered_probit_builder(params: list[torch.Tensor]) -> D.Distribution:
    """Build OrderedProbit from ``[eta, cutpoints]``.

    Parameters
    ----------
    params : list[torch.Tensor]
        The predictor, one value per row, and the sorted cutpoints, shared
        ``(K - 1,)`` or per row ``(batch, K - 1)``.

    Returns
    -------
    torch.distributions.Distribution
        The ordered-probit distribution.
    """
    return OrderedProbit(params[0], params[1])


def _inverse_wishart_builder(params: list[torch.Tensor]) -> D.Distribution:
    """Build InverseWishart from ``[df, scale_tril]``.

    Parameters
    ----------
    params : list[torch.Tensor]
        The degrees of freedom and the lower Cholesky factor of the scale
        of the Wishart whose inverse is drawn.

    Returns
    -------
    torch.distributions.Distribution
        The inverse-Wishart distribution.
    """
    return InverseWishart(params[0], params[1])


def _matrix_normal_builder(
    params: list[torch.Tensor],
    *,
    names: tuple[str, ...] = ("loc", "row_covariance", "col_covariance"),
) -> D.Distribution:
    """Build MatrixNormal from ``[loc, row_covariance, col_covariance]``.

    Parameters
    ----------
    params : list[torch.Tensor]
        The mean matrix and the row and column covariances or factors.
    names : tuple[str, ...]
        The complete checked constructor parameterization.

    Returns
    -------
    torch.distributions.Distribution
        The matrix-normal distribution.
    """
    values = dict(zip(names, params, strict=True))
    return MatrixNormal(
        values["loc"],
        row_covariance=values.get("row_covariance"),
        col_covariance=values.get("col_covariance"),
        row_scale_tril=values.get("row_scale_tril"),
        col_scale_tril=values.get("col_scale_tril"),
    )


def _categorical_logits_builder(params: list[torch.Tensor]) -> D.Distribution:
    """Build a categorical distribution from one tensor of logits."""
    if len(params) != 1:
        raise ValueError(
            f"inline Categorical(logits=...) expects one tensor; got {len(params)}"
        )
    return _ValidatedCategorical(logits=params[0])


_FAMILY_BUILDERS: dict[str, tuple[tuple[str, ...], Callable, bool]] = {
    "Normal": (("loc", "scale"), _normal_builder, False),
    "Bernoulli": (("probs",), _bernoulli_builder, True),
    "Logistic": (("loc", "scale"), _logistic_builder, False),
    "HalfStudentT": (("df", "scale"), _half_student_t_builder, False),
    "BetaBinomial": (
        ("total_count", "concentration1", "concentration0"),
        _beta_binomial_builder,
        True,
    ),
    "TruncatedNormal": (
        ("mu", "sigma", "low", "high"),
        _truncated_normal_builder,
        False,
    ),
    "LogitNormal": (("mu", "sigma"), _logitnormal_builder, False),
    "Uniform": (("low", "high"), _uniform_builder, False),
    "Beta": (("concentration1", "concentration0"), _beta_builder, False),
    "Exponential": (("rate",), _exponential_builder, False),
    "HalfCauchy": (("scale",), _halfcauchy_builder, False),
    "HalfNormal": (("scale",), _halfnormal_builder, False),
    "LogNormal": (("loc", "scale"), _lognormal_builder, False),
    "Gamma": (("concentration", "rate"), _gamma_builder, False),
    "LogGamma": (("concentration", "rate"), _log_gamma_builder, False),
    "LogitBeta": (
        ("concentration1", "concentration0"),
        _logit_beta_builder,
        False,
    ),
    "Dirichlet": (("concentration",), _dirichlet_builder, False),
    "OrderedLogistic": (
        ("predictor", "cutpoints"),
        _ordered_logistic_builder,
        True,
    ),
    "OrderedProbit": (("eta", "cutpoints"), _ordered_probit_builder, True),
    "InverseWishart": (("df", "scale_tril"), _inverse_wishart_builder, False),
    "MatrixNormal": (
        ("loc", "row_covariance", "col_covariance"),
        _matrix_normal_builder,
        False,
    ),
    "ZeroInflatedPoisson": (
        ("zero_prob", "rate"),
        _zero_inflated_poisson_builder,
        True,
    ),
    "HurdlePoisson": (
        ("zero_prob", "rate"),
        _hurdle_poisson_builder,
        True,
    ),
    "ZeroOneInflatedBeta": (
        ("mu", "phi", "zoi", "coi"),
        _zero_one_inflated_beta_builder,
        False,
    ),
    "MixtureNormal": (
        ("weights", "loc", "scale"),
        _mixture_normal_builder,
        False,
    ),
}


# Per-family per-parameter event ranks for the inline observe / draw
# surface. A rank-0 parameter is a per-row scalar (participates in
# the standard `_stack_tensors` per-row concatenation). A rank-1
# parameter is a vector whose length is a distribution property
# (cutpoints for OrderedLogistic, weights for MixtureNormal, ...).
# Vector params may arrive as either a shared 1D tensor of shape
# ``(D,)`` broadcast across the plate, or a per-row 2D tensor of
# shape ``(batch, D)``. Families not listed default to all-rank-0.
_PARAM_EVENT_RANKS: dict[str, tuple[int, ...]] = {
    "OrderedLogistic": (0, 1),  # predictor scalar, cutpoints vector
    "OrderedProbit": (0, 1),
    "Categorical": (1,),  # probabilities or logits over the categories
    "Dirichlet": (1,),  # concentration over the simplex
    "MixtureNormal": (1, 1, 1),  # per-component vectors
    "ZeroInflatedPoisson": (0, 0),
    "HurdlePoisson": (0, 0),
    "ZeroOneInflatedBeta": (0, 0, 0, 0),
}


OPERATOR_FAMILIES: frozenset[str] = frozenset(
    {
        "Mixture",
        "Restrict",
        "Truncate",  # alias of Restrict
        "Truncated",  # Normalize of Restrict
        "Pushforward",
        "Transformed",
        "PointMass",
        "Independent",
        "Normalize",
    }
)
"""The operator families, whose arguments are distributions or lists of
them rather than scalar or vector parameters.

[`make_inline_distribution`][quivers.continuous.inline.make_inline_distribution]
dispatches them apart from the parametric families, through the
compositional measure algebra of
[`quivers.continuous.measure`][quivers.continuous.measure]. `Truncate` is
an alias of `Restrict`, and `Truncated` is the probability measure
proportional to it.
"""


def _unwrap_draw_arg(arg):
    """Translate a `DrawArg` tagged variant back into the plain
    Python representation the inline machinery already understands.

    `DrawArgName` -> `str`, `DrawArgScalar` -> `float`, `DrawArgIndex`
    -> [`Indexed`][quivers.continuous.program_steps.Indexed], the step
    argument a program gathers through. `DrawArgDist` and `DrawArgList`
    round-trip unchanged; the operator dispatch above handles them.
    """
    if isinstance(arg, DrawArgName):
        if arg.text in {"true", "false"}:
            return arg.text == "true"
        return arg.text
    if isinstance(arg, DrawArgScalar):
        return arg.value
    if isinstance(arg, DrawArgIndex):
        return Indexed(name=arg.name, indices=plain_indices(arg))
    return arg


def _list_values(arg: DrawArgList) -> list[float] | list[list[float]]:
    """The numbers of a list literal, nested as the literal nests them.

    Parameters
    ----------
    arg : DrawArgList
        The literal.

    Returns
    -------
    list[float] | list[list[float]]
        Its entries.

    Raises
    ------
    TypeError
        If an entry is neither a number nor a list of numbers.
    """
    values: list = []
    for item in arg.items:
        if isinstance(item, DrawArgScalar):
            values.append(item.value)
        elif isinstance(item, DrawArgList):
            values.append(_list_values(item))
        else:
            raise TypeError(
                f"a list literal argument holds numbers or lists of numbers, "
                f"not a {type(item).__name__}"
            )
    return values


def _inline_argument(
    arg: DrawArg | int | float | str | Indexed,
) -> tuple[Literal["lit", "const", "var"], int | float | torch.Tensor | StepArgument]:
    """Classify one inline family argument for the compiled runtime.

    Every draw argument kind the grammar has reaches this one function:
    a number (`DrawArgScalar`) is a literal, a list literal
    (`DrawArgList`) a literal tensor every row shares, a name
    (`DrawArgName`) or a bracket-indexed name (`DrawArgIndex`) a value
    read from the program's bindings, and a keyword argument
    (`DrawArgNamed`) the argument it names. A nested distribution
    (`DrawArgDist`) fills only a parameter that takes a distribution,
    which an inline family with value parameters has none of.

    Parameters
    ----------
    arg : DrawArg | int | float | str | Indexed
        The argument: a tagged draw argument, or its plain form (a
        number, a name, or an `Indexed` gather).

    Returns
    -------
    tuple[Literal["lit", "const", "var"], int | float | torch.Tensor | StepArgument]
        The argument's kind and its literal value or step argument.

    Raises
    ------
    TypeError
        If the argument is a nested distribution, or a kind the
        compiled runtime has no reading for, named in the message.
    """
    if isinstance(arg, DrawArgNamed):
        return _inline_argument(arg.value)
    if isinstance(arg, DrawArgScalar):
        return "lit", arg.value
    if isinstance(arg, int | float) and not isinstance(arg, bool):
        return "lit", arg
    if isinstance(arg, DrawArgList):
        return "const", torch.tensor(_list_values(arg), dtype=torch.float64)
    if isinstance(arg, DrawArgName):
        return "var", arg.text
    if isinstance(arg, DrawArgIndex):
        return "var", Indexed(name=arg.name, indices=plain_indices(arg))
    if isinstance(arg, str | Indexed):
        return "var", arg
    if isinstance(arg, DrawArgDist):
        raise TypeError(
            "a nested distribution (DrawArgDist) fills a parameter that takes a value"
        )
    raise TypeError(
        f"the compiled runtime has no reading for a {type(arg).__name__} draw argument"
    )


def _normalize_inline_args(args):
    """Map a tuple of (possibly tagged) draw args to the plain
    `str | float | DrawArgDist | DrawArgList` form. Operator
    dispatch sees the tagged compound shapes; the rest of the
    inline path sees bare strings and floats.
    """
    return tuple(_unwrap_draw_arg(a) for a in args)


type _ConstructorValue = (
    D.Distribution
    | Bijector
    | torch.Tensor
    | int
    | float
    | bool
    | str
    | list[_ConstructorValue]
)


def _literal_scalar(value: object, family: str) -> int | float:
    """Retain a literal's numeric carrier after checking scalar structure.

    Parameters
    ----------
    value : object
        Evaluated constructor argument, optionally a scalar tensor.
    family : str
        Family used in the diagnostic.

    Returns
    -------
    int or float
        Numeric scalar without integer-to-floating conversion.

    Raises
    ------
    TypeError
        If the argument is not a real scalar literal.
    """
    if isinstance(value, torch.Tensor) and value.ndim == 0:
        value = value.item()
    if isinstance(value, int | float):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value)
    raise TypeError(f"{family}: expected a real scalar literal")


def _distribution_argument(value: object, family: str) -> D.Distribution:
    """Check the shared distribution-argument boundary of measure constructors.

    Parameters
    ----------
    value : object
        Evaluated base or mixture-component argument.
    family : str
        Measure constructor used in the diagnostic.

    Returns
    -------
    torch.distributions.Distribution
        Actual native law, including unnormalized measures.

    Raises
    ------
    ValueError
        If the base is not a native distribution.
    """
    if not isinstance(value, D.Distribution):
        raise ValueError(
            f"{family}: expected a Distribution argument, got {type(value).__name__}"
        )
    return value


def _restriction_bound(value: object, family: str) -> torch.Tensor | float | None:
    """Validate bound structure before the restriction's own numeric conversion.

    Parameters
    ----------
    value : object
        Scalar, numeric sequence, tensor, or absent endpoint.
    family : str
        Restriction constructor used in the diagnostic.

    Returns
    -------
    torch.Tensor or float or None
        Tensor preserving its gradients, or literal preserving its precision.
        Numeric sequences use the restriction's Float64 arithmetic policy.

    Raises
    ------
    TypeError
        If an endpoint is not numeric.
    """
    if value is None or isinstance(value, torch.Tensor):
        return value
    if isinstance(value, list | tuple):
        return torch.as_tensor(value, dtype=torch.float64)
    return _literal_scalar(value, family)


def _eval_draw_arg_value(
    arg: object,
    variable_types,
    *,
    families: FamilyCatalog | None,
) -> _ConstructorValue:
    """Evaluate a draw-arg to a Python value usable inside the
    measure-algebra constructors.

    Scalars stay numbers, numeric `DrawArgList`s become lists, a bijector's
    application becomes the bijector, and other `DrawArgDist`s become
    `Distribution` instances built recursively. Identifiers stay as
    strings; the operator family decides what to do with them.

    Parameters
    ----------
    arg : object
        The draw argument, or a value already built.
    variable_types : dict or None
        Existing source-value context for recursive literal evaluation.
    families : FamilyCatalog or None
        The compilation's catalog, whose bijectors and families a name may
        denote; ``None`` for a compilation that declares none.

    Returns
    -------
    _ConstructorValue
        The value.
    """
    if isinstance(arg, D.Distribution | torch.Tensor | Bijector):
        return arg
    if isinstance(arg, tuple | list):
        return [
            _eval_draw_arg_value(item, variable_types, families=families)
            for item in arg
        ]
    if isinstance(arg, DrawArgNamed):
        return _eval_draw_arg_value(arg.value, variable_types, families=families)
    if isinstance(arg, DrawArgScalar):
        return arg.value
    if isinstance(arg, DrawArgName):
        if arg.text in {"true", "false"}:
            return arg.text == "true"
        return arg.text
    if isinstance(arg, DrawArgList):
        return [
            _eval_draw_arg_value(item, variable_types, families=families)
            for item in arg.items
        ]
    if isinstance(arg, DrawArgDist):
        entry = _find_bijector(arg.family, families)
        if entry is not None:
            return _bijector_instance(
                entry,
                {
                    name: _eval_draw_arg_value(value, variable_types, families=families)
                    for name, value in _bijector_arguments(arg, entry)
                },
            )
        return _build_inner_distribution(arg, variable_types, families=families)
    if isinstance(arg, (int, float)):
        return arg
    if isinstance(arg, str):
        return arg
    raise TypeError(f"_eval_draw_arg_value: unexpected arg type {type(arg).__name__}")


def _bijector_instance(
    entry: BijectorEntry, arguments: Mapping[str, object]
) -> Bijector:
    """Build a registered bijector at evaluated parameters.

    Parameters
    ----------
    entry : BijectorEntry
        The registered bijector.
    arguments : Mapping[str, object]
        Its parameters by name: tensors, numbers, or numeric lists.

    Returns
    -------
    Bijector
        The bijector.

    Raises
    ------
    ValueError
        If a parameter is missing or unknown, an integer parameter is not
        an integer, or the registered constructor builds no `Bijector`.
    """
    contract = entry.contract
    unknown = sorted(set(arguments) - set(contract.parameter_names))
    missing = [name for name in contract.parameter_names if name not in arguments]
    if unknown or missing:
        raise ValueError(
            f"bijector {contract.name!r} takes {contract.parameter_names}; "
            f"unknown {tuple(unknown)}, missing {tuple(missing)}"
        )
    values: dict[str, torch.Tensor | int] = {}
    for parameter in contract.parameters:
        value = arguments[parameter.name]
        if "integer" in parameter.constraint:
            if isinstance(value, torch.Tensor) and value.ndim == 0:
                value = value.item()
            if not isinstance(value, Integral) or isinstance(value, bool):
                raise ValueError(
                    f"parameter {parameter.name!r} of bijector {contract.name!r} "
                    "is an integer fixed at construction"
                )
            values[parameter.name] = int(value)
        elif isinstance(value, torch.Tensor):
            values[parameter.name] = value
        elif isinstance(value, Real | list | tuple):
            values[parameter.name] = torch.as_tensor(value, dtype=torch.float64)
        else:
            raise ValueError(
                f"parameter {parameter.name!r} of bijector {contract.name!r} "
                f"takes numbers, not {type(value).__name__}"
            )
    built = entry.factory(**values)
    if not isinstance(built, Bijector):
        raise ValueError(
            f"bijector {contract.name!r} builds a {type(built).__name__}, "
            "which the compiled runtime cannot push a law through"
        )
    return built


def _find_bijector(name: str, families: FamilyCatalog | None) -> BijectorEntry | None:
    """The bijector a name denotes in a compilation.

    Parameters
    ----------
    name : str
        The name.
    families : FamilyCatalog or None
        The compilation's catalog, which holds the bijectors its module
        declares; ``None`` for a compilation that declares none.

    Returns
    -------
    BijectorEntry | None
        The catalog's bijector of the name, else the registered one, or
        ``None`` when there is neither.
    """
    return families.bijector(name) if families is not None else find_bijector(name)


def _as_bijector(
    value: object, family: str, *, families: FamilyCatalog | None
) -> Bijector:
    """Read a pushforward's transforms as one bijector.

    Parameters
    ----------
    value : object
        A `Bijector`, a registered bijector's name, or a list of either,
        applied first to last.
    family : str
        The pushforward family, for diagnostics.
    families : FamilyCatalog or None
        The compilation's catalog, whose bijectors and families a name may
        denote; ``None`` for a compilation that declares none.

    Returns
    -------
    Bijector
        The bijector; a chain composes its links in order.

    Raises
    ------
    ValueError
        If the value names no registered bijector, is an empty list, or
        is not a bijector.
    """
    if isinstance(value, Bijector):
        return value
    if isinstance(value, str):
        entry = _find_bijector(value, families)
        if entry is None:
            raise ValueError(f"{family}: {value!r} is not a registered bijector")
        return _bijector_instance(entry, {})
    if isinstance(value, list | tuple):
        if not value:
            raise ValueError(f"{family}: a chain of transforms has at least one")
        links = [_as_bijector(item, family, families=families) for item in value]
        chain = links[0]
        for link in links[1:]:
            chain = ComposeBijector(link, chain)
        return chain
    raise ValueError(
        f"{family}: transforms are a bijector or a list of them, "
        f"not {type(value).__name__}"
    )


def _is_bijector(argument: object, *, families: FamilyCatalog | None) -> bool:
    """Whether a source argument names or applies a bijector.

    Parameters
    ----------
    argument : object
        A draw argument.
    families : FamilyCatalog or None
        The compilation's catalog, whose bijectors and families a name may
        denote; ``None`` for a compilation that declares none.

    Returns
    -------
    bool
        ``True`` for a bijector's name or its application to parameters.
    """
    if isinstance(argument, DrawArgNamed):
        argument = argument.value
    if isinstance(argument, DrawArgDist):
        return _find_bijector(argument.family, families) is not None
    if isinstance(argument, DrawArgName):
        return _find_bijector(argument.text, families) is not None
    return isinstance(argument, str) and _find_bijector(argument, families) is not None


def _bijector_arguments(
    argument: DrawArgDist, entry: BijectorEntry
) -> tuple[tuple[str, object], ...]:
    """Bind a bijector application's arguments to its contract's parameters.

    Parameters
    ----------
    argument : DrawArgDist
        The application, with positional or named arguments.
    entry : BijectorEntry
        The registered bijector.

    Returns
    -------
    tuple[tuple[str, object], ...]
        Each parameter with its source argument, in contract order.

    Raises
    ------
    ValueError
        If an argument names no parameter, a parameter is given twice or
        not at all, or there are too many positional arguments.
    """
    names = entry.contract.parameter_names
    bound: dict[str, object] = {}
    for position, item in enumerate(argument.args):
        if isinstance(item, DrawArgNamed):
            name = item.parameter
            raw: object = item.value
        else:
            if position >= len(names):
                raise ValueError(
                    f"bijector {argument.family!r} takes {len(names)} arguments"
                )
            name, raw = names[position], item
        if name not in names or name in bound:
            raise ValueError(
                f"bijector {argument.family!r} takes {names}; {name!r} is "
                "unknown or repeated"
            )
        bound[name] = raw
    missing = [name for name in names if name not in bound]
    if missing:
        raise ValueError(f"bijector {argument.family!r} is missing {tuple(missing)}")
    return tuple((name, bound[name]) for name in names)


def _build_inner_distribution(
    arg: DrawArgDist, variable_types, *, families: FamilyCatalog | None
):
    """Resolve a nested literal through the canonical native constructor.

    Parameters
    ----------
    arg : DrawArgDist
        Structural family call retaining its keyword parameterization.
    variable_types : dict or None
        Existing source-value context for recursive literal evaluation.
    families : FamilyCatalog or None
        The compilation's catalog, whose bijectors and families a name may
        denote; ``None`` for a compilation that declares none.

    Returns
    -------
    torch.distributions.Distribution
        The same raw law used by dynamic constructors and pure values.
    """
    values, names = _bind_inline_arguments(arg.family, arg.args)
    return _raw_distribution_value(
        arg.family,
        {
            name: _eval_draw_arg_value(value, variable_types, families=families)
            for name, value in zip(names or (), values, strict=True)
        },
        families=families,
    )


def _build_operator_value(
    family: str,
    args: tuple,
    variable_types,
    *,
    bound: bool = False,
    parameter_names: tuple[str, ...] | None = None,
    families: FamilyCatalog | None,
) -> D.Distribution:
    """Evaluate an operator-family call inside a compositional expression.

    Parameters
    ----------
    family : str
        The operator family.
    args : tuple
        Its source arguments, or its values when ``bound``.
    variable_types : dict or None
        Existing source-value context for recursive literal evaluation.
    bound : bool
        Whether ``args`` are values already bound to ``parameter_names``.
    parameter_names : tuple[str, ...] or None
        The names of bound values.
    families : FamilyCatalog or None
        The compilation's catalog, whose bijectors and families a name may
        denote; ``None`` for a compilation that declares none.

    Returns
    -------
    D.Distribution
        A `Distribution` or `Measure` usable as a parameter of an enclosing
        operator.
    """
    if bound:
        values = args
        names = parameter_names
    else:
        values, names = _bind_inline_arguments(family, args)
    evaluated = [
        _eval_draw_arg_value(a, variable_types, families=families) for a in values
    ]
    if family == "PointMass":
        if len(evaluated) != 1:
            raise ValueError(f"PointMass: expected 1 arg, got {len(evaluated)}")
        return _MeasurePointMass(torch.as_tensor(evaluated[0]))
    if family in ("Restrict", "Truncate", "Truncated"):
        if len(evaluated) < 2 or len(evaluated) > 5:
            raise ValueError(
                f"{family}: expected base, bounds, and optional endpoint flags, got {len(evaluated)} args"
            )
        base = _distribution_argument(evaluated[0], family)
        named = dict(zip(names or (), evaluated, strict=False))
        low = named.get("low")
        high = named.get("high")
        low_t = _restriction_bound(low, family)
        high_t = _restriction_bound(high, family)
        lower_closed = named.get("lower_closed", True)
        upper_closed = named.get("upper_closed", True)
        if not isinstance(lower_closed, bool | torch.Tensor) or not isinstance(
            upper_closed, bool | torch.Tensor
        ):
            raise TypeError(f"{family}: endpoint flags must be Boolean")
        restricted = _MeasureRestrict(
            base,
            low=low_t,
            high=high_t,
            lower_closed=lower_closed,
            upper_closed=upper_closed,
        )
        return _MeasureNormalize(restricted) if family == "Truncated" else restricted
    if family in ("Pushforward", "Transformed"):
        if len(evaluated) != 2:
            raise ValueError(
                f"{family}: expected (base, transforms), got {len(evaluated)} args"
            )
        base = _distribution_argument(evaluated[0], family)
        return _MeasurePushforward(
            base, _as_bijector(evaluated[1], family, families=families)
        )
    if family == "Mixture":
        if len(evaluated) != 2:
            raise ValueError(
                f"Mixture: expected (weights, components), got {len(evaluated)} args"
            )
        weights_raw, components_raw = evaluated
        weights = torch.as_tensor(weights_raw)
        if not isinstance(components_raw, list):
            raise ValueError("Mixture: components must be a list literal")
        components: list[D.Distribution] = []
        for component in components_raw:
            components.append(_distribution_argument(component, family))
        return _MeasureMixture(weights, components)
    if family == "Independent":
        if len(evaluated) != 2:
            raise ValueError(
                "Independent: expected (base, reinterpreted_batch_ndims), "
                f"got {len(evaluated)} args"
            )
        base = _distribution_argument(evaluated[0], family)
        n = evaluated[1]
        if not isinstance(n, int | torch.Tensor):
            raise TypeError("Independent: reinterpreted_batch_ndims must be an integer")
        return _MeasureIndependent(base, n)
    if family == "Normalize":
        if len(evaluated) != 1:
            raise ValueError(f"Normalize: expected 1 arg, got {len(evaluated)}")
        return _MeasureNormalize(_distribution_argument(evaluated[0], family))
    raise ValueError(f"unknown operator family {family!r}")


class _SupportOnlyDistribution(D.Distribution):
    """Retain constructor support metadata without evaluating parameter heads.

    Parameters
    ----------
    support : Constraint
        Checked support of the underlying distribution.
    batch_shape : tuple
        Parameter batch axes retained by the constructor.
    event_shape : tuple
        Intrinsic event axes, independent of batch axes.
    """

    def __init__(
        self, support: _constraints.Constraint, batch_shape=(), event_shape=()
    ):
        self._support = support
        self._atomless = not support.is_discrete
        self._reference = torch.tensor(0.0)
        super().__init__(
            torch.Size(batch_shape), torch.Size(event_shape), validate_args=False
        )

    @property
    def arg_constraints(self) -> dict[str, _constraints.Constraint]:
        return {}

    @property
    def support(self) -> _constraints.Constraint:
        return self._support

    def expand(self, batch_shape, _instance=None):
        return _SupportOnlyDistribution(self.support, batch_shape, self.event_shape)


RESTRICTING_FAMILIES = frozenset({"Normalize", "Restrict", "Truncate", "Truncated"})
"""The operators whose law keeps its base's values, or those between bounds."""


def _restricted_prototype(
    base: D.Distribution,
    static: Mapping[str, torch.Tensor | bool | None],
) -> D.Distribution:
    """The support metadata of a law that keeps a part of its base's values.

    Parameters
    ----------
    base : torch.distributions.Distribution
        The base law, or its support metadata.
    static : Mapping[str, torch.Tensor | bool | None]
        The bounds, and whether each is included, that the source writes
        out.

    Returns
    -------
    torch.distributions.Distribution
        A law with the support: the base's between the written bounds.
    """
    if static.get("low") is None and static.get("high") is None:
        return _SupportOnlyDistribution(
            base.support, base.batch_shape, base.event_shape
        )
    # The support is the interval's part of the base's under every operator,
    # and metadata has no mass to divide by.
    return _raw_distribution_value("Restrict", {"base": base, **static})


def restricted_support(
    base: _constraints.Constraint, literals: Mapping[str, float]
) -> _constraints.Constraint:
    """The support of a law that keeps a part of its base's values.

    Parameters
    ----------
    base : torch.distributions.constraints.Constraint
        The base law's support.
    literals : Mapping[str, float]
        The numbers written for the operator's parameters, by name.

    Returns
    -------
    torch.distributions.constraints.Constraint
        The base's support between the written bounds.
    """
    static = {
        name: bool(value) if name.endswith("_closed") else torch.tensor(value)
        for name, value in literals.items()
    }
    support = _restricted_prototype(_SupportOnlyDistribution(base), static).support
    assert isinstance(support, _constraints.Constraint)
    return support


def _dynamic_distribution_arguments(arguments, *, families: FamilyCatalog | None):
    """Find free values recursively through the distribution argument AST.

    Parameters
    ----------
    arguments : tuple
        Existing source arguments, including nested constructor arguments.
    families : FamilyCatalog or None
        The compilation's catalog, whose bijectors and families a name may
        denote; ``None`` for a compilation that declares none.

    Returns
    -------
    bool
        Whether construction reads a runtime binding.
    """
    for argument in arguments:
        if isinstance(argument, DrawArgNamed):
            if _dynamic_distribution_arguments((argument.value,), families=families):
                return True
        elif isinstance(argument, DrawArgDist):
            if _dynamic_distribution_arguments(argument.args, families=families):
                return True
        elif isinstance(argument, DrawArgList):
            if _dynamic_distribution_arguments(argument.items, families=families):
                return True
        elif isinstance(argument, DrawArgIndex | Indexed):
            return True
        elif isinstance(argument, DrawArgName | str):
            name = argument.text if isinstance(argument, DrawArgName) else argument
            if name not in {"true", "false"} and _find_bijector(name, families) is None:
                return True
    return False


def _static_integer(
    argument: object,
) -> tuple[Callable[[Sequence[torch.Tensor]], int], int]:
    """Read a bijector's integer parameter, which fixes its shapes.

    Parameters
    ----------
    argument : object
        The parameter's draw argument.

    Returns
    -------
    tuple[Callable, int]
        A builder returning the integer, and the integer as the probe.

    Raises
    ------
    ValueError
        If the argument is not an integer literal.
    """
    if isinstance(argument, DrawArgNamed):
        argument = argument.value
    if (
        not isinstance(argument, DrawArgScalar)
        or isinstance(argument.value, bool)
        or not float(argument.value).is_integer()
    ):
        raise ValueError(
            "an integer parameter of a bijector fixes its shapes, so it must be "
            "an integer literal"
        )
    number = int(argument.value)
    return (lambda params: number), number


def _own_event_shape(
    family: str,
    record: DistributionFamily,
    children: Mapping[str, tuple[Callable[[Sequence[torch.Tensor]], object], object]],
) -> tuple[int, ...]:
    """The event shape a law's own parameters give it.

    Parameters
    ----------
    family : str
        The family's name, for diagnostics.
    record : DistributionFamily
        Its contract, whose event sources carry the event axes.
    children : Mapping[str, tuple[Callable, object]]
        Each parameter's builder and probe value.

    Returns
    -------
    tuple[int, ...]
        The trailing ``event_rank`` extents of the first event source's
        probe.

    Raises
    ------
    ValueError
        If the family names no event source whose probe has that rank.
    """
    for source in record.event_sources:
        child = children.get(source)
        if child is None:
            continue
        probe = torch.as_tensor(child[1])
        if probe.ndim >= record.event_rank:
            return tuple(probe.shape[probe.ndim - record.event_rank :])
    raise ValueError(
        f"{family} under a pushforward fixes no event shape: none of its event "
        f"sources {record.event_sources!r} has {record.event_rank} event axes"
    )


def _make_dynamic_operator_distribution(
    family,
    args,
    codomain,
    variable_types,
    value_extents,
    sampleable_references=None,
    batch_ndims=0,
    families=None,
):
    """Compose runtime distribution values using the shared inline packing plan.

    Parameters
    ----------
    family : str
        Existing measure operator at a sample or observation boundary.
    args : tuple
        Original named or positional constructor arguments.
    codomain : AnySpace
        Checked output space and intrinsic event dimensions.
    variable_types : dict or None
        Native spaces of values read by nested constructors.
    value_extents : Mapping or None
        Checked extents, retaining event dimensions independently of batch axes.
    sampleable_references : Mapping or None
        Actual registered native kernels consuming the original program input.
        All references share one packed context slot and retain parameter identity.
    batch_ndims : int
        Explicit enclosing observation/array batch rank, independent of sizes.

    Returns
    -------
    tuple
        One mixed morphism and its ordinary source-value arguments.
    """
    specs, ranks, shapes, integers, names, consumed_ranks = [], [], [], [], [], []
    domains: list[ParameterDomain | None] = []
    conditions: list[ParameterCondition] = []
    parameter_constraints = []
    references = {} if sampleable_references is None else sampleable_references
    context_positions = {}
    variable_types = {} if variable_types is None else dict(variable_types)

    def reference_value(text):
        """Retain one native kernel with a shared conditioning slot.

        Parameters
        ----------
        text : str
            Canonically resolved source reference.

        Returns
        -------
        tuple
            Runtime builder and metadata-only support prototype.
        """
        reference, input_name = references[text]
        if input_name not in context_positions:
            position = len(specs)
            context_domain = reference.domain
            context_positions[input_name] = (position, context_domain)
            width = int(getattr(context_domain, "dim", 1))
            specs.append(("var", width))
            # The context is a row of conditioning features, not a shared
            # tensor-valued distribution parameter. The existing per-row
            # feature packing contract preserves all input batch rows.
            ranks.append(0)
            shapes.append(None)
            integers.append(False)
            domains.append(None)
            parameter_constraints.append(None)
            consumed_ranks.append(None)
            names.append(input_name)
            variable_types[input_name] = context_domain
        elif reference.domain != context_positions[input_name][1]:
            raise ValueError(
                "sampleable kernel references sharing an input must consume the same domain"
            )
        position = context_positions[input_name][0]
        support = reference.support
        event_rank = support.event_dim
        event = (
            tuple(getattr(reference.codomain, "event_shape", ())) if event_rank else ()
        )
        if event_rank and not event:
            if event_rank != 1:
                raise ValueError(
                    "a matrix-valued kernel reference requires explicit intrinsic event axes"
                )
            event = (reference.codomain.dim,)
        if event_rank == 0 and isinstance(reference.codomain, ContinuousSpace):
            event = tuple(reference.codomain.event_shape)
            support = _constraints.independent(support, len(event))
        prototype = _SupportOnlyDistribution(support, (), event)

        def build(params):
            """Construct the retained kernel law at its actual input.

            Parameters
            ----------
            params : list[torch.Tensor]
                Resolved inline features, including the conditioning block.

            Returns
            -------
            torch.distributions.Distribution
                Kernel value with input batch axes and output event axes.
            """
            context = params[position]
            if context.ndim == 1:
                context = context.unsqueeze(-1)
            distribution = reference.sampling_distribution(context)
            # Input batch axes are retained. Native independent output
            # coordinates become the kernel value's event axes, exactly as
            # ordinary named kernels reduce them when scoring one output.
            output_rank = len(distribution.batch_shape) - (context.ndim - 1)
            if output_rank < 0:
                raise ValueError("a referenced kernel dropped an input batch axis")
            return (
                D.Independent(distribution, output_rank)
                if output_rank
                else distribution
            )

        return build, prototype

    def bijector(argument):
        """Build one registered bijector from its runtime parameters.

        Parameters
        ----------
        argument : DrawArgDist
            The bijector's application to its parameters.

        Returns
        -------
        tuple
            Runtime builder and a bijector built at probe parameters.
        """
        entry = _find_bijector(argument.family, families)
        assert entry is not None
        bound = _bijector_arguments(argument, entry)
        children = [
            (
                parameter,
                _static_integer(raw)
                if "integer" in entry.contract.parameter(parameter).constraint
                else value(
                    raw,
                    argument.family,
                    parameter,
                    entry.contract.parameter(parameter).rank,
                    False,
                ),
            )
            for parameter, raw in bound
        ]

        def build(params):
            return _bijector_instance(
                entry, {parameter: fn(params) for parameter, (fn, _) in children}
            )

        return build, _bijector_instance(
            entry, {parameter: probe for parameter, (_, probe) in children}
        )

    def value(argument, owner, name, rank, integer, reserve=None, own_event=False):
        if isinstance(argument, DrawArgNamed):
            argument = argument.value
        if isinstance(argument, DrawArgDist) and _is_bijector(
            argument, families=families
        ):
            return bijector(argument)
        if isinstance(argument, DrawArgDist):
            return node(argument.family, argument.args, reserve, own_event)
        if (
            owner == "Independent"
            and name == "reinterpreted_batch_ndims"
            and isinstance(argument, DrawArgScalar)
        ):
            # This argument determines event structure; the shared constructor
            # validates it unchanged rather than receiving a broadcast head.
            return (lambda params: argument.value), argument.value
        if isinstance(argument, DrawArgList) and any(
            isinstance(item, DrawArgDist)
            or _is_bijector(item, families=families)
            or isinstance(item, DrawArgName)
            and item.text in references
            for item in argument.items
        ):
            children = [
                value(item, owner, name, rank, integer, reserve, own_event)
                for item in argument.items
            ]
            return (
                lambda params: [fn(params) for fn, _ in children],
                [probe for _, probe in children],
            )
        if isinstance(argument, DrawArgName | str):
            text = argument.text if isinstance(argument, DrawArgName) else argument
            if text in references:
                return reference_value(text)
            if text in {"true", "false"} or _find_bijector(text, families) is not None:
                literal = _eval_draw_arg_value(
                    argument, variable_types, families=families
                )
                return (lambda params: literal), literal
        packing_rank = rank
        consumed = None
        if (
            reserve is not None
            and not (families if families is not None else FAMILIES)[
                FAMILY_ALIASES.get(owner, owner) or owner
            ].compositional
        ):
            from quivers._independent import reserved_parameter_axes

            kind, payload = _inline_argument(argument)
            checked = (
                (value_extents or {}).get(payload)
                if isinstance(payload, str)
                else tuple(payload.shape)
                if isinstance(payload, torch.Tensor)
                else ()
            )
            if checked is not None:
                consumed, retained = reserved_parameter_axes(
                    tuple(checked), rank, batch_ndims, reserve
                )
                packing_rank = len(retained)
        plan, own_shapes, own_names = _inline_parameter_layout(
            owner,
            (argument,),
            (name,),
            (packing_rank,),
            variable_types,
            value_extents,
        )
        if reserve is not None and packing_rank == 0 and plan[0][0] == "var":
            plan[0] = ("var", 1)
        position = len(specs)
        specs.extend(plan)
        ranks.append(packing_rank)
        shapes.extend(own_shapes)
        integers.append(integer)
        domains.append(_registry_domain(owner, name, families))
        parameter_constraints.append(
            families[owner].parameter(name).constraint
            if families is not None and families.is_custom(owner)
            else None
        )
        consumed_ranks.append(consumed)
        names.extend(own_names)
        kind, payload = plan[0]
        if kind == "const":
            probe = payload
        elif kind == "lit":
            probe = payload
        else:
            shape = own_shapes[0] or (
                (int(payload),) if payload and int(payload) > 1 else ()
            )
            probe = torch.ones(shape)
        return (lambda params: params[position]), probe

    def node(current, arguments, reserve=None, own_event=False):
        # ``own_event``: the node lies under a pushforward, so its event is
        # the one its own parameters give rather than the draw's codomain,
        # which is the bijection's image.
        bound, parameters = _bind_inline_arguments(
            current, tuple(arguments), families=families
        )
        assert parameters is not None
        if current == "Independent":
            from quivers._independent import independent_ndims

            raw = bound[parameters.index("reinterpreted_batch_ndims")]
            if isinstance(raw, DrawArgNamed):
                raw = raw.value
            if not isinstance(raw, DrawArgScalar):
                raise ValueError(
                    "Independent requires a static integer reinterpreted_batch_ndims"
                )
            reserve = independent_ndims(raw.value) + (reserve or 0)
        own_ranks = _registry_event_ranks(current, parameters, families)
        own_integers = _registry_integer_parameters(current, parameters, families)
        record = (families if families is not None else FAMILIES)[
            FAMILY_ALIASES.get(current, current) or current
        ]
        pushes_forward = any(
            parameter.constraint == "bijection" for parameter in record.parameters
        )
        children = []
        positions: dict[str, int] = {}
        for arg, name, rank, integer in zip(
            bound, parameters, own_ranks, own_integers, strict=True
        ):
            start = len(specs)
            children.append(
                value(
                    arg,
                    current,
                    name,
                    rank,
                    integer,
                    reserve,
                    own_event or pushes_forward,
                )
            )
            if len(specs) == start + 1 and domains[start] is not None:
                positions[name] = start
        conditions.extend(_registry_conditions(current, positions, families))
        # A number filling a tensor parameter of a nested family is that
        # number at every entry, at the extents the other arguments fix:
        # the rule a step's family follows (`_literal_axes`).
        nested_axes: tuple[tuple[tuple[int, int], ...] | None, ...] = (None,) * len(
            parameters
        )
        if any(
            isinstance(
                arg.value if isinstance(arg, DrawArgNamed) else arg, DrawArgScalar
            )
            and rank >= 1
            for arg, rank in zip(bound, own_ranks, strict=True)
        ):
            nested_axes = _literal_axes(
                current,
                tuple(parameters),
                # Only each argument's kind decides where a literal spreads.
                [(_inline_argument(arg)[0], None) for arg in bound],
                tuple(own_ranks),
                families,
            )
        event_rank = record.event_rank
        if not event_rank:
            event_shape = ()
        elif own_event:
            event_shape = _own_event_shape(
                current, record, dict(zip(parameters, children, strict=True))
            )
        else:
            event_shape = tuple(getattr(codomain, "event_shape", ()))

        def build(params):
            values = {
                name: fn(params)
                for name, (fn, _) in zip(parameters, children, strict=True)
            }
            for position, axes in enumerate(nested_axes):
                if axes is not None:
                    name = parameters[position]
                    item = values[name]
                    values[name] = item.reshape(*item.shape, *(1 for _ in axes)).expand(
                        *item.shape,
                        *(
                            values[parameters[source]].shape[axis]
                            for source, axis in axes
                        ),
                    )
            if reserve is not None:
                for name, rank in zip(parameters, own_ranks, strict=True):
                    item = values[name]
                    if isinstance(item, torch.Tensor):
                        missing = len(prototype.batch_shape) - (item.ndim - 1 - rank)
                        if missing > 0:
                            values[name] = item.reshape(
                                item.shape[0], *((1,) * missing), *item.shape[1:]
                            )
            return _raw_distribution_value(
                current,
                values,
                event_shape,
                families=families,
            )

        probes = {
            name: probe for name, (_, probe) in zip(parameters, children, strict=True)
        }
        if current in OPERATOR_FAMILIES:
            if current in RESTRICTING_FAMILIES:
                static = {
                    name: probe
                    for name, probe, arg in zip(
                        parameters, probes.values(), bound, strict=True
                    )
                    if name != "base"
                    and not _dynamic_distribution_arguments((arg,), families=families)
                }
                prototype = _restricted_prototype(probes["base"], static)
            else:
                prototype = _raw_distribution_value(current, probes, families=families)
        else:
            support = (
                families.support(current)
                if families is not None and families.is_custom(current)
                else family_support(current, {})
            )
            batch_shapes = [
                tuple(
                    torch.as_tensor(probe).shape[:-rank]
                    if rank
                    else torch.as_tensor(probe).shape
                )
                for (_, probe), rank in zip(children, own_ranks, strict=True)
            ]
            prototype = _SupportOnlyDistribution(
                support, torch.broadcast_shapes(*batch_shapes), event_shape
            )
        return build, prototype

    build, prototype = node(family, args)
    support = prototype.support
    assert isinstance(support, _constraints.Constraint)
    if prototype.event_shape and isinstance(codomain, Euclidean):
        codomain = codomain.with_(
            dim=math.prod(prototype.event_shape),
            intrinsic_shape=tuple(prototype.event_shape),
        )
    widths = tuple(
        int(width) if width is not None else None
        for kind, width in specs
        if kind == "var"
    )
    domain = _infer_domain(names, variable_types, widths)
    morph = MixedInlineDistribution(
        domain,
        codomain,
        specs,
        build,
        discrete=support.is_discrete,
        support=support,
        param_event_ranks=tuple(ranks),
        param_shapes=tuple(shapes),
        param_integers=tuple(integers),
        param_domains=tuple(domains),
        param_conditions=tuple(conditions),
        param_constraints=tuple(parameter_constraints),
        param_batch_ndims=tuple(consumed_ranks),
        structural_batch_ndims=len(prototype.batch_shape),
    )
    morph._context_parameters = frozenset(
        position for position, _ in context_positions.values()
    )
    for i, reference in enumerate(
        dict.fromkeys(value[0] for value in references.values())
    ):
        morph.add_module(f"_sampleable_reference_{i}", reference)
    return morph, tuple(names) if names else None


def _param_row_width(vtype: AnySpace, event_rank: int) -> int:
    """Width one row of ``vtype`` occupies in the stacked parameters.

    Rank-zero Euclidean parameters use the space's per-row width.
    Higher-rank parameters use its flat dimension. Other spaces default
    to one column.
    """
    if event_rank == 0 and isinstance(vtype, Euclidean):
        return vtype.row_width
    return int(getattr(vtype, "dim", 1))


def _gathered_width(arg: Indexed, extents: tuple[int, ...]) -> int:
    """The width of one gathered element of a value of known extents.

    Gathering ``mu`` at ``k`` index bindings consumes its ``k``
    outermost axes, so each gathered element is the value left over the
    rest: one entry of a vector, one row of a matrix.

    Parameters
    ----------
    arg : Indexed
        The gather.
    extents : tuple[int, ...]
        The checked extents of the value gathered from.

    Returns
    -------
    int
        The number of entries of one gathered element.

    Raises
    ------
    ValueError
        If the gather indexes more axes than the value has.
    """
    if len(arg.indices) > len(extents):
        raise ValueError(
            f"{arg.name}[{', '.join(arg.indices)}] indexes {len(arg.indices)} "
            f"axes of a value with {len(extents)}"
        )
    return math.prod(extents[len(arg.indices) :])


def _custom_event_shape(codomain: AnySpace, rank: int) -> tuple[int, ...]:
    """The extents of one value of a custom family at its codomain.

    Parameters
    ----------
    codomain : AnySpace
        The draw's codomain.
    rank : int
        The family's event rank.

    Returns
    -------
    tuple[int, ...]
        No extents for a scalar family; otherwise the codomain's intrinsic
        shape, or its width.

    Raises
    ------
    ValueError
        If the codomain's shape does not have the family's event rank.
    """
    if rank == 0:
        return ()
    intrinsic = getattr(codomain, "intrinsic_shape", None)
    shape = (
        tuple(int(extent) for extent in intrinsic)
        if intrinsic
        else (int(getattr(codomain, "dim")),)
    )
    if len(shape) != rank:
        raise ValueError(
            f"a value of rank {rank} cannot lie in a codomain of shape {shape}"
        )
    return shape


@cache
def _parameter_ranks(family: str) -> Mapping[str, int]:
    """The tensor rank of each parameter of a registered family.

    Parameters
    ----------
    family : str
        The family's source name.

    Returns
    -------
    Mapping[str, int]
        The ranks, by parameter name.
    """
    return MappingProxyType(
        {item.name: item.rank for item in semantic_family(family).parameters}
    )


def _raw_distribution_value(
    family: str,
    arguments: Mapping[str, object],
    event_shape: tuple[int, ...] = (),
    plate_shape: tuple[int, ...] = (),
    *,
    families: FamilyCatalog | None = None,
) -> D.Distribution:
    """Construct a checked distribution value before boundary normalization.

    Parameters
    ----------
    family : str
        Nominal family identity from the checked semantic registry.
    arguments : Mapping[str, object]
        Named parameters, retaining tensors and their gradients.
    event_shape : tuple[int, ...]
        Intrinsic event dimensions supplied by checked shape elaboration.
    plate_shape : tuple[int, ...]
        Declared independent replication axes before intrinsic event axes.

    Returns
    -------
    torch.distributions.Distribution
        Raw probability distribution or unnormalized Measure.

    Raises
    ------
    ValueError
        If no existing native constructor accepts the checked parameters.
    """
    values = dict(arguments)
    if plate_shape:
        ranks = (
            _parameter_ranks(family)
            if families is None
            else {item.name: item.rank for item in families[family].parameters}
        )
        for name, value in tuple(values.items()):
            if isinstance(value, D.Distribution):
                continue
            if isinstance(value, list | tuple) and any(
                isinstance(item, D.Distribution) for item in value
            ):
                continue
            if isinstance(value, bool):
                continue
            if isinstance(value, int | float | torch.Tensor | list | tuple):
                tensor = torch.as_tensor(value)
                rank = ranks.get(name, 0)
                intrinsic = tuple(tensor.shape[-rank:]) if rank else ()
                full = (*plate_shape, *intrinsic)
                values[name] = tensor if tensor.shape == full else tensor.expand(full)
    if families is not None and families.is_custom(family):
        return families.build(
            family,
            {
                name: value
                if isinstance(value, torch.Tensor)
                else torch.as_tensor(value)
                for name, value in values.items()
            },
            event_shape=event_shape,
        )
    if family == "TruncatedNormal":
        # The registry describes the base Normal. Its constructor does
        # not accept the checked law's interval endpoints.
        return _truncated_normal_builder(
            [torch.as_tensor(values[name]) for name in ("loc", "scale", "low", "high")],
            validate_args=False,
        )
    if family in OPERATOR_FAMILIES:
        return _build_operator_value(
            family,
            tuple(values.values()),
            {},
            bound=True,
            parameter_names=tuple(values),
            families=families,
        )
    if family == "LogitNormal":
        aliases = PARAMETER_ALIASES[family]
        canonical = {aliases.get(name, name): value for name, value in values.items()}
        if len(values) != 2 or canonical.keys() != {"loc", "scale"}:
            raise ValueError(
                f"{family} has no native constructor for parameters {tuple(arguments)}"
            )
        return _logitnormal_builder(
            [torch.as_tensor(canonical["loc"]), torch.as_tensor(canonical["scale"])]
        )
    if family in _DIM_DEPENDENT_FAMILIES:
        # The parameters of these laws do not fix the size of a draw, so the
        # event does; a vector concentration states its own.
        size = event_shape[-1] if event_shape else None
        if size is None and family == "Dirichlet":
            concentration = torch.as_tensor(values["concentration"])
            size = concentration.shape[-1] if concentration.dim() else None
        if size is None:
            raise ValueError(f"{family} requires its checked intrinsic event shape")
        builder = _dim_dependent_builder(
            family, Euclidean(name="_measure_event", dim=size)
        )
        return builder([torch.as_tensor(value) for value in values.values()])
    spec = FAMILY_REGISTRY.get(family)
    if spec is not None:
        return spec.dist_class(
            **{
                name: torch.as_tensor(value)
                if isinstance(value, list | tuple)
                else value
                for name, value in values.items()
            }
        )
    selected = next(
        (
            key
            for key in _ALTERNATIVE_BUILDERS
            if key[0] == family and set(key[1]) == set(values)
        ),
        None,
    )
    if selected is not None:
        return _ALTERNATIVE_BUILDERS[selected](
            [torch.as_tensor(values[name]) for name in selected[1]]
        )
    existing = _FAMILY_BUILDERS.get(family)
    if existing is None:
        raise ValueError(f"{family} has no native distribution-value constructor")
    names, builder, _ = existing
    if set(names) != set(values):
        # The semantic spelling eta names the native ordered-logit predictor.
        if family == "OrderedLogistic" and "eta" in values:
            values["predictor"] = values.pop("eta")
        if set(names) != set(values):
            raise ValueError(
                f"{family} has no native constructor for parameters {tuple(arguments)}"
            )
    return builder([torch.as_tensor(values[name]) for name in names])


def _inline_parameter_layout(
    family,
    args,
    param_names,
    fam_event_ranks,
    variable_types,
    value_extents,
):
    """Retain the checked parameter packing for direct and nested calls.

    Parameters
    ----------
    family : str
        Family whose parameter constraints govern the arguments.
    args : tuple
        Bound numeric arguments from the existing source AST.
    param_names : tuple
        Corresponding canonical parameter names.
    fam_event_ranks : tuple
        Intrinsic parameter ranks, excluding declared batch axes.
    variable_types : Mapping or None
        Native spaces of the bindings read by the arguments.
    value_extents : Mapping or None
        Checked binding extents, retaining nominal event dimensions.

    Returns
    -------
    tuple
        Packing specifications, intrinsic shapes, and runtime binding order.
    """
    param_spec: list[tuple[str, int | float | torch.Tensor | None]] = []
    param_shapes: list[tuple[int, ...] | None] = []
    var_name_order: list[StepArgument] = []
    unit_axes = _registry_unit_trailing_axes(family, param_names)
    for i, arg in enumerate(args):
        kind, value = _inline_argument(arg)
        param_shapes.append(None)
        if kind == "lit" or kind == "const":
            assert isinstance(value, int | float | torch.Tensor)
            param_spec.append((kind, value))
        else:
            assert isinstance(value, str | Indexed)
            arg = value
            # A parameter's width comes from its binding's type; without
            # one it is left unresolved, for the stacked width to settle.
            var_dim: int | None = None
            lookup_name = arg.name if isinstance(arg, Indexed) else arg
            event_rank = fam_event_ranks[i]
            checked = (
                value_extents.get(lookup_name) if value_extents is not None else None
            )
            if (
                isinstance(arg, Indexed)
                and value_extents is not None
                and lookup_name in value_extents
            ):
                var_dim = _gathered_width(arg, value_extents[lookup_name])
            elif (
                not isinstance(arg, Indexed)
                and event_rank >= 1
                and checked is not None
                and (
                    len(checked) >= event_rank
                    or (unit_axes[i] and len(checked) == event_rank - 1)
                )
            ):
                # A vector or matrix parameter's own axes are the trailing
                # ones of its checked value; any leading axis is a plate's.
                # A parameter with a unit trailing axis reads a value one
                # rank short as having that axis of extent 1.
                own = (
                    tuple(checked[len(checked) - event_rank :])
                    if len(checked) >= event_rank
                    else (*checked, 1)
                )
                var_dim = math.prod(own)
                if event_rank >= 2:
                    param_shapes[-1] = own
            elif variable_types and lookup_name in variable_types:
                vtype = variable_types[lookup_name]
                if isinstance(arg, Indexed) and isinstance(vtype, Euclidean):
                    # With no checked extents, a gather from a plate
                    # selects one of its declared rows; from a value
                    # with no plate rows its width is left for the
                    # stacked width to settle.
                    if vtype.plate_rows is not None:
                        var_dim = vtype.row_width
                else:
                    var_dim = _param_row_width(vtype, fam_event_ranks[i])
            if event_rank >= 2 and param_shapes[-1] is None:
                raise UnsizedParameterError(
                    f"inline {family} reads its {param_names[i]!r} from "
                    f"{lookup_name!r}, a matrix whose shape the checked program "
                    "leaves to the data; the compiled runtime sizes every "
                    "parameter when it builds the program, so fix the draw's "
                    "event axes with an annotation or ``[over=...]``, or return "
                    "the draw from a program whose codomain fixes them"
                )
            param_spec.append(("var", var_dim))
            var_name_order.append(arg)
    return param_spec, param_shapes, var_name_order


def make_inline_distribution(
    family: str,
    args: tuple,
    codomain: AnySpace,
    variable_types: dict[str, AnySpace] | None = None,
    value_extents: Mapping[str, tuple[int, ...]] | None = None,
    *,
    sampleable_references: Mapping[str, tuple[ContinuousMorphism, str]] | None = None,
    batch_ndims: int = 0,
    families: FamilyCatalog | None = None,
) -> tuple[ContinuousMorphism, tuple[StepArgument, ...] | None]:
    """Create an inline distribution from family name and mixed args.

    Handles any combination of literal and variable arguments for any
    registered distribution family. The general mechanism:

    1. All literals → ``FixedDistribution`` (no variable input)
    2. Any variables → ``MixedInlineDistribution`` with a param_spec
       that records which positions are literals vs. variable slices

    Parameters
    ----------
    family : str
        Distribution family name.
    args : tuple of str | float
        Arguments from the DSL. Strings are variable names,
        floats are literal values.
    codomain : AnySpace
        The output space for the distribution.
    variable_types : dict or None
        Mapping of variable names to their space types (for domain
        construction of direct distributions).
    value_extents : Mapping[str, tuple[int, ...]] or None
        The checked extents of the values the program binds, by name. A
        gather ``mu[z]`` reads, per index, the value left after its
        gathered axes: one entry of a vector, or one row of a matrix.

    sampleable_references : Mapping or None
        Native kernel references in sampleable argument positions. Their
        original input context is packed once, independently of scalar or
        event-valued constructor parameters.
    batch_ndims : int
        Explicit enclosing batch rank retained by the checked observation layout.

    Returns
    -------
    tuple of (ContinuousMorphism, tuple[str, ...] | None)
        The inline distribution morphism, and the variable names
        to pass as step input (None = use program input).

    Raises
    ------
    ValueError
        If a gather indexes more axes than its value's checked extents
        have.
    """
    custom = families is not None and families.is_custom(family)
    builders = _FAMILY_BUILDERS
    if custom:
        assert families is not None
        record = families[family]
        names = record.parameter_names
        custom_event = _custom_event_shape(codomain, record.event_rank)

        def custom_builder(values):
            return families.build(
                family,
                dict(zip(names, values, strict=True)),
                event_shape=custom_event,
            )

        builders = {**builders, family: (names, custom_builder, record.discrete)}
    if family in OPERATOR_FAMILIES:
        return _make_dynamic_operator_distribution(
            family,
            args,
            codomain,
            variable_types,
            value_extents,
            sampleable_references,
            batch_ndims,
            families,
        )
    args, selected_parameters = _bind_inline_arguments(family, args, families=families)
    args = _normalize_inline_args(args)
    # An indexed reference counts as a variable reference for the
    # purposes of picking the fixed vs mixed factory dispatch, alongside
    # bare identifier strings.
    var_names = [a for a in args if isinstance(a, str | Indexed)]
    # A list literal filling a parameter of a family whose fixed factory
    # takes numbers alone reads as a literal tensor of the general path
    # below, as it does beside a variable argument.
    literal_tensor = any(isinstance(a, DrawArgList) for a in args) and (
        family not in _VECTOR_PARAM_FAMILIES and family != "Categorical"
    )
    fixed = not var_names and not (literal_tensor and family in builders)
    if fixed:
        if family == "Categorical":
            parameterization = (selected_parameters or ("probs",))[0]
            if not isinstance(args[0], DrawArgList):
                values = _eval_draw_arg_value(
                    args[0], variable_types, families=families
                )
                return (
                    make_fixed_categorical(
                        values, codomain, parameterization=parameterization
                    ),
                    None,
                )
            listed = _list_values(args[0])
            weights = [
                float(entry) for entry in listed if isinstance(entry, int | float)
            ]
            if len(weights) != len(listed):
                raise ValueError(
                    "inline Categorical takes one vector of class weights, "
                    "not a nested list"
                )
            return (
                make_fixed_categorical(
                    weights, codomain, parameterization=parameterization
                ),
                None,
            )
        if family in _FIXED_FACTORIES:
            factory_parameters, factory = _FIXED_FACTORIES[family]
            if (
                selected_parameters is not None
                and selected_parameters != factory_parameters
            ):
                return (
                    _make_fixed_selected_parameters(
                        family, args, selected_parameters, codomain, families=families
                    ),
                    None,
                )
            # Vector-parameter families take a single ``list[float]``
            # / ``tuple[float, ...]`` argument rather than splatting
            # the literals. The parser surfaces ``Dirichlet([1, 2, 3])``
            # as three positional float args (the grammar's draw-arg
            # list flattens any bracket-bounded numeric sequence), so
            # we re-bundle here when the factory's documented contract
            # is a single vector argument.
            if family in _VECTOR_PARAM_FAMILIES:
                value = (
                    _list_values(args[0])
                    if isinstance(args[0], DrawArgList)
                    else _eval_draw_arg_value(
                        args[0], variable_types, families=families
                    )
                )
                morph = factory(value, codomain)
            else:
                morph = factory(
                    *_real_literals(family, factory_parameters, args, families),
                    codomain,
                )
            return (morph, None)
        if family not in builders:
            raise ValueError(f"no fixed factory for inline family {family!r}")
    if family not in builders:
        raise ValueError(
            f"no builder for inline family {family!r} with variable arguments"
        )
    param_names, dist_builder, discrete = builders[family]
    if family == "Categorical" and selected_parameters == ("logits",):
        param_names = ("logits",)
        dist_builder = _categorical_logits_builder
    elif selected_parameters is not None and selected_parameters != param_names:
        spec = FAMILY_REGISTRY.get(family)
        source_parameters = selected_parameters

        def _selected_builder(
            params: list[torch.Tensor],
            _spec: FamilySpec | None = spec,
            _parameters: tuple[str, ...] = source_parameters,
            _family: str = family,
        ) -> D.Distribution:
            return _raw_distribution_value(
                _family,
                {
                    name: _selected_clamp(_spec, name, value)
                    if _spec is not None
                    else value
                    for name, value in zip(_parameters, params, strict=True)
                },
                families=families,
            )

        param_names = selected_parameters
        dist_builder = _ALTERNATIVE_BUILDERS.get(
            (family, selected_parameters), _selected_builder
        )
    if len(args) != len(param_names):
        raise ValueError(
            f"inline {family} expects {len(param_names)} args ({', '.join(param_names)}), got {len(args)}"
        )
    fam_event_ranks = _PARAM_EVENT_RANKS.get(family) or _registry_event_ranks(
        family, param_names, families
    )
    param_spec, param_shapes, var_name_order = _inline_parameter_layout(
        family,
        args,
        param_names,
        fam_event_ranks,
        variable_types,
        value_extents,
    )
    # A vector of class counts determines the width of a constant row of
    # logits directly, even when no other argument carries the class axis.
    # A scalar Categorical draw has no such axis.
    for i, ((kind, value), rank) in enumerate(
        zip(param_spec, fam_event_ranks, strict=True)
    ):
        if kind != "lit" or rank != 1:
            continue
        if _registry_constraint(family, param_names[i], families) != "category_logits":
            continue
        record = (families if families is not None else FAMILIES)[family]
        width = getattr(codomain, "dim", None)
        if record.event_rank == 1 and isinstance(width, int) and width > 0:
            assert isinstance(value, int | float)
            param_spec[i] = (
                "const",
                torch.tensor(value, dtype=torch.float64).expand(width),
            )
    total_var_dim = sum(
        1 if value is None else int(value)
        for kind, value in param_spec
        if kind == "var"
    )
    if family == "MixtureNormal":
        # QIEC can currently retain the component width for an indexed draw
        # while conservatively typing a derived vector-valued ``let`` as
        # width one. MixtureNormal's three vector parameters necessarily
        # share one component axis, so a known width on any slot determines
        # the unresolved derived slots without guessing at runtime after the
        # arguments have been concatenated.
        known_component_dims = {
            int(value)
            for (kind, value), rank in zip(param_spec, fam_event_ranks, strict=True)
            if kind == "var" and rank >= 1 and value is not None and int(value) > 1
        }
        if len(known_component_dims) == 1:
            component_dim = known_component_dims.pop()
            param_spec = [
                (kind, component_dim)
                if kind == "var" and rank >= 1 and (value is None or int(value) == 1)
                else (kind, value)
                for (kind, value), rank in zip(param_spec, fam_event_ranks, strict=True)
            ]
            total_var_dim = sum(
                1 if value is None else int(value)
                for kind, value in param_spec
                if kind == "var"
            )
    domain = (
        _infer_domain(
            var_name_order,
            variable_types,
            tuple(
                int(width) if width is not None else None
                for kind, width in param_spec
                if kind == "var"
            ),
        )
        if total_var_dim
        else Euclidean(name="_inline_domain", dim=1)
    )
    fam_support: _constraints.Constraint = (
        families.support(family)
        if custom and families is not None
        else family_support(
            family,
            {
                name: float(value)
                for name, (kind, value) in zip(param_names, param_spec, strict=True)
                if kind == "lit" and value is not None
            },
        )
    )
    # Dimension-dependent families need the codomain's matrix / vector
    # size baked into the builder closure. The registered
    # `builders` entry carries a dim-agnostic builder; here we
    # replace it with a closure that captures the codomain dim so the
    # resulting torch distribution has the right event_shape at
    # construction. A width only the data give is the parameter's own.
    if family in _DIM_DEPENDENT_FAMILIES and not isinstance(codomain, OpenSimplex):
        dist_builder = _dim_dependent_builder(family, codomain)
    morph = MixedInlineDistribution(
        domain,
        codomain,
        param_spec,
        dist_builder,
        discrete,
        support=fam_support,
        param_event_ranks=fam_event_ranks,
        param_shapes=tuple(param_shapes),
        param_integers=_registry_integer_parameters(family, param_names, families),
        param_domains=tuple(
            _registry_domain(family, name, families) for name in param_names
        ),
        param_conditions=_registry_conditions(
            family, dict(zip(param_names, range(len(param_names)))), families
        ),
        discharged=frozenset(
            position
            for position, name in enumerate(param_names)
            if not custom and name in density_proves(family)
        ),
        param_constraints=tuple(
            families[family].parameter(name).constraint for name in param_names
        )
        if custom and families is not None
        else None,
        literal_axes=_literal_axes(
            family, param_names, param_spec, fam_event_ranks, families
        ),
        event_fills=_event_fills(args, fam_event_ranks, value_extents),
        compact_scalar_score=(
            dist_builder is _normal_builder
            or (families is not None and families._broadcasts_density(family))
        ),
    )
    return (morph, tuple(var_name_order) if var_name_order else None)


def _event_fills(
    args: Sequence[DrawArg | int | float | str | Indexed],
    event_ranks: tuple[int, ...],
    value_extents: Mapping[str, tuple[int, ...]] | None,
) -> tuple[bool, ...]:
    """Which parameters of positive rank a checked scalar binding fills.

    Parameters
    ----------
    args : Sequence[DrawArg | int | float | str | Indexed]
        The family's arguments, in parameter order.
    event_ranks : tuple[int, ...]
        The intrinsic rank of each parameter.
    value_extents : Mapping[str, tuple[int, ...]] or None
        The checked extents of the program's bindings.

    Returns
    -------
    tuple[bool, ...]
        Per parameter, whether a binding the checker typed as a scalar
        fills it although the parameter has positive rank.
    """
    fills: list[bool] = []
    for arg, rank in zip(args, event_ranks, strict=True):
        kind, value = _inline_argument(arg)
        fills.append(
            kind == "var"
            and rank >= 1
            and isinstance(value, str)
            and value_extents is not None
            and value_extents.get(value) == ()
        )
    return tuple(fills)


def _literal_axes(
    family: str,
    parameters: tuple[str, ...],
    param_spec: list[tuple[str, int | float | torch.Tensor | None]],
    event_ranks: tuple[int, ...],
    families: FamilyCatalog | None = None,
) -> tuple[tuple[tuple[int, int], ...] | None, ...]:
    """Where each literal filling a tensor parameter takes its extents.

    Parameters
    ----------
    family : str
        The family's source name.
    parameters : tuple[str, ...]
        The parameter names, in argument order, as the source spells them.
    param_spec : list[tuple[str, int | float | torch.Tensor | None]]
        The packing of each argument.
    event_ranks : tuple[int, ...]
        The intrinsic rank of each parameter.
    families : FamilyCatalog or None
        Catalog that records the family, or None for the built-in one.

    Returns
    -------
    tuple[tuple[tuple[int, int], ...] | None, ...]
        For each literal of a parameter of positive rank, the position
        of the parameter each of its axes takes its extent from and the
        negative position of that axis; ``None`` elsewhere.

    Raises
    ------
    ValueError
        If such a literal fills a parameter whose constraint holds only
        of the tensor as a whole, or one whose extents no other argument
        fixes.
    """
    spread = [
        position
        for position, ((kind, _), rank) in enumerate(
            zip(param_spec, event_ranks, strict=True)
        )
        if kind == "lit" and rank >= 1
    ]
    if not spread:
        return (None,) * len(param_spec)
    record = (families if families is not None else FAMILIES)[
        FAMILY_ALIASES.get(family, family)
    ]
    aliases = PARAMETER_ALIASES.get(family, {})
    semantic = tuple(aliases.get(name, name) for name in parameters)
    sources = [
        semantic[position]
        for position, (kind, _) in enumerate(param_spec)
        if kind != "lit"
    ]
    axes: list[tuple[tuple[int, int], ...] | None] = [None] * len(param_spec)
    for position in spread:
        parameter = record.parameter(semantic[position])
        if parameter.constraint not in SCALAR_FILLABLE_CONSTRAINTS:
            raise ValueError(
                f"{family} takes its {parameters[position]!r} as a tensor under "
                f"the constraint {parameter.constraint!r}, which holds of the "
                "tensor as a whole; a single number does not fill it"
            )
        try:
            located = literal_extent_sources(
                record.effective_shape_signature, semantic[position], sources
            )
        except ValueError as error:
            raise ValueError(f"{family}: {error}") from error
        axes[position] = tuple(
            (semantic.index(source), axis) for source, axis in located
        )
    return tuple(axes)


def _registry_constraint(
    family: str, parameter: str, families: FamilyCatalog | None = None
) -> ParameterConstraint | None:
    """The constraint a family's record states on one of its parameters.

    Parameters
    ----------
    family : str
        The family's source name.
    parameter : str
        The parameter's source name.
    families : FamilyCatalog or None
        Catalog that records the family, or None for the built-in one.

    Returns
    -------
    ParameterConstraint | None
        The constraint, or ``None`` when no record names the parameter.
    """
    record = (families if families is not None else FAMILIES).get(
        FAMILY_ALIASES.get(family, family)
    )
    semantic = PARAMETER_ALIASES.get(family, {}).get(parameter, parameter)
    if record is None or semantic not in record.parameter_names:
        return None
    return record.parameter(semantic).constraint


def _registry_domain(
    family: str, parameter: str, families: FamilyCatalog | None = None
) -> ParameterDomain | None:
    """The set a family's record states one of its numeric parameters lies in.

    Parameters
    ----------
    family : str
        The family's source name.
    parameter : str
        The parameter's source name.
    families : FamilyCatalog or None
        Catalog that records the family, or None for the built-in one.

    Returns
    -------
    ParameterDomain | None
        The set, or ``None`` when no record names the parameter or the
        parameter takes a law or a bijection.
    """
    constraint = _registry_constraint(family, parameter, families)
    if constraint is None or not is_numeric(constraint):
        return None
    return ParameterDomain(family=family, parameter=parameter, constraint=constraint)


def _registry_conditions(
    family: str, positions: Mapping[str, int], families: FamilyCatalog | None = None
) -> tuple[ParameterCondition, ...]:
    """The relations a family's record states between parameters a draw gives.

    Parameters
    ----------
    family : str
        The family's source name.
    positions : Mapping[str, int]
        The position of each numeric parameter given, by source name.
    families : FamilyCatalog or None
        Catalog that records the family, or None for the built-in one.

    Returns
    -------
    tuple[ParameterCondition, ...]
        Each relation whose parameters are all given.
    """
    record = (families if families is not None else FAMILIES).get(
        FAMILY_ALIASES.get(family, family)
    )
    aliases = PARAMETER_ALIASES.get(family, {})
    given = {aliases.get(name, name): position for name, position in positions.items()}
    return tuple(
        ParameterCondition(
            family=family,
            name=condition,
            positions=tuple(given[name] for name in CONDITION_PARAMETERS[condition]),
        )
        for condition in (record.conditions if record is not None else ())
        if all(name in given for name in CONDITION_PARAMETERS[condition])
    )


def _registry_integer_parameters(
    family: str, parameters: tuple[str, ...], families: FamilyCatalog | None = None
) -> tuple[bool, ...]:
    """Identify integer parameters from their checked family constraints.

    Parameters
    ----------
    family : str
        The family's source name.
    parameters : tuple[str, ...]
        The parameters' source names.
    families : FamilyCatalog or None
        Catalog that records the family, or None for the built-in one.

    Returns
    -------
    tuple[bool, ...]
        Whether each parameter's constraint is an integer one.
    """
    return tuple(
        "integer" in (_registry_constraint(family, name, families) or "")
        for name in parameters
    )


def _real_literals(
    family: str,
    parameters: tuple[str, ...],
    args: tuple,
    families: FamilyCatalog | None = None,
) -> tuple:
    """Carry integer literals of real-valued parameters as floating scalars.

    A literal such as the ``0`` of ``Normal(0, 1)`` denotes a real number.
    Left as an integer it would give the native law integer parameter
    tensors, which score but cannot draw.

    Parameters
    ----------
    family : str
        The family's source name.
    parameters : tuple[str, ...]
        The fixed factory's parameter names, in argument order.
    args : tuple
        Normalized literal arguments, at most one per parameter.
    families : FamilyCatalog or None
        Catalog that records the family, or None for the built-in one.

    Returns
    -------
    tuple
        The arguments, with each integer literal of a recorded parameter
        whose constraint is not an integer one converted to float. Other
        arguments are returned unchanged.
    """
    record = (families if families is not None else FAMILIES).get(
        FAMILY_ALIASES.get(family, family)
    )
    if record is None:
        return args
    aliases = PARAMETER_ALIASES.get(family, {})
    converted = list(args)
    for position, (name, value) in enumerate(zip(parameters, args, strict=False)):
        semantic = aliases.get(name, name)
        if (
            isinstance(value, int)
            and not isinstance(value, bool)
            and semantic in record.parameter_names
            and "integer" not in record.parameter(semantic).constraint
        ):
            converted[position] = float(value)
    return tuple(converted)


def _registry_event_ranks(
    family: str, parameters: tuple[str, ...], families: FamilyCatalog | None = None
) -> tuple[int, ...]:
    """The rank of one value of each parameter, as the family registry records it.

    Parameters
    ----------
    family : str
        The family's source name.
    parameters : tuple[str, ...]
        The parameter names the call supplies, in order, as the source
        spells them.

    Returns
    -------
    tuple[int, ...]
        One rank per parameter: the registry's, through the family's
        surface aliases, and zero for a parameter the registry does not
        record.
    """
    record = (families if families is not None else FAMILIES).get(
        FAMILY_ALIASES.get(family, family)
    )
    aliases = PARAMETER_ALIASES.get(family, {})
    ranks: list[int] = []
    for name in parameters:
        semantic = aliases.get(name, name)
        ranks.append(
            record.parameter(semantic).rank
            if record is not None and semantic in record.parameter_names
            else 0
        )
    return tuple(ranks)


def _registry_unit_trailing_axes(
    family: str, parameters: tuple[str, ...]
) -> tuple[bool, ...]:
    """Whether each parameter reads a value one rank short, as the registry says.

    Parameters
    ----------
    family : str
        The family's source name.
    parameters : tuple[str, ...]
        The parameter names the call supplies, in order, as the source
        spells them.

    Returns
    -------
    tuple[bool, ...]
        One flag per parameter: the registry's ``unit_trailing_axis``,
        through the family's surface aliases, and ``False`` for a
        parameter the registry does not record.
    """
    record = FAMILIES.get(FAMILY_ALIASES.get(family, family))
    aliases = PARAMETER_ALIASES.get(family, {})
    return tuple(
        record is not None
        and aliases.get(name, name) in record.parameter_names
        and record.parameter(aliases.get(name, name)).unit_trailing_axis
        for name in parameters
    )


def _make_fixed_selected_parameters(
    family: str,
    args: tuple,
    parameters: tuple[str, ...],
    codomain: AnySpace,
    *,
    families: FamilyCatalog | None,
) -> FixedDistribution:
    """Build a literal family through the parameterization named in QVR.

    Parameters
    ----------
    family : str
        The registered family.
    args : tuple
        Its literal source arguments.
    parameters : tuple[str, ...]
        The parameterization the source names.
    codomain : AnySpace
        The space of the values.
    families : FamilyCatalog or None
        The compilation's catalog, whose bijectors and families a name may
        denote; ``None`` for a compilation that declares none.

    Returns
    -------
    FixedDistribution
        The family at the literal parameters.
    """
    spec = FAMILY_REGISTRY[family]
    evaluated = [
        _eval_draw_arg_value(argument, None, families=families) for argument in args
    ]
    integers = _registry_integer_parameters(family, parameters)
    for value, integer in zip(evaluated, integers, strict=True):
        if integer:
            _check_trial_count_source(
                torch.as_tensor(value) if isinstance(value, (list, tuple)) else value
            )
    coordinate_shape = _fixed_coordinate_shape(codomain)

    def builder(batch: int, device: torch.device, dtype: torch.dtype) -> D.Distribution:
        values: dict[str, torch.Tensor] = {}
        for name, value, integer in zip(parameters, evaluated, integers, strict=True):
            parameter_dtype = torch.float64 if integer else dtype
            if isinstance(value, (list, tuple)):
                literal = torch.as_tensor(value, device=device, dtype=torch.float64).to(
                    parameter_dtype
                )
                tensor = literal.expand(batch, *literal.shape)
            else:
                tensor = torch.full(
                    (batch, *coordinate_shape),
                    float(_literal_scalar(value, family)),
                    device=device,
                    dtype=parameter_dtype,
                )
            values[name] = _selected_clamp(spec, name, tensor)
        alternative = _ALTERNATIVE_BUILDERS.get((family, parameters))
        if alternative is not None:
            return alternative([values[name] for name in parameters])
        return spec.dist_class(**values)

    return FixedDistribution(
        codomain, builder, discrete=spec.discrete, support=spec.support, mappable=True
    )


def _logit_geometric_builder(params: list[torch.Tensor]) -> D.Distribution:
    """Build a geometric distribution from ``[logits]``."""
    return ClosedGeometric(logits=params[0])


#: Builders for an alternative parameterization whose `torch.distributions`
#: class loses precision there, keyed by family and the parameters the
#: source names.
_ALTERNATIVE_BUILDERS: dict[
    tuple[str, tuple[str, ...]], Callable[[list[torch.Tensor]], D.Distribution]
] = {
    ("Geometric", ("logits",)): _logit_geometric_builder,
    **{
        ("MatrixNormal", names): partial(_matrix_normal_builder, names=names)
        for names in family_parameterizations("MatrixNormal", ())
        if names != ("loc", "row_covariance", "col_covariance")
    },
}


def _selected_clamp(spec: FamilySpec, name: str, value: torch.Tensor) -> torch.Tensor:
    """Keep a parameter the source names inside its family's constraint.

    A parameter whose family admits a boundary value (a Geometric
    ``probs`` of one) is validated against its declared bounds, any other
    probability retains its value, a parameter the family's
    specification declares takes its own inline clamp, and an alternative
    the specification does not declare (logits, a covariance or a
    precision matrix) is passed as written: logits range over the reals,
    and a matrix's own validation reports one that is not positive
    definite.

    Parameters
    ----------
    spec : FamilySpec
        The family's specification.
    name : str
        The parameter the source names.
    value : torch.Tensor
        Its value.

    Returns
    -------
    torch.Tensor
        The value the family is built with.
    """
    declared = {param.name: param for param in spec.params}
    if name in declared and declared[name].inline_bounds is not None:
        return declared[name].inline_clamp(value)
    if name in declared:
        return declared[name].inline_clamp(value)
    return value


def _bind_inline_arguments(
    family: str,
    args: tuple,
    *,
    families: FamilyCatalog | None = None,
) -> tuple[tuple, tuple[str, ...] | None]:
    """Validate and order a keyword-only family construction.

    Argument names are structural `DrawArgNamed` wrappers. The complete set
    must match one declared family schema; returned values follow that
    schema's order for the positional runtime builders.
    """
    if not args:
        return args, None
    bound = bind_family_arguments(
        family, args, get_inline_param_names(family, families) or ()
    )
    return tuple(value for _, value in bound), tuple(name for name, _ in bound)


def _argument_type(
    arg: StepArgument, variable_types: dict[str, AnySpace] | None
) -> AnySpace | None:
    """The known type of a bound argument.

    Parameters
    ----------
    arg : StepArgument
        A binding's name, or an indexed gather of one.
    variable_types : dict or None
        Known variable types.

    Returns
    -------
    AnySpace or None
        The binding's type, or ``None`` for an unknown binding and for a
        gather, whose rows the base binding's type does not describe.
    """
    if variable_types is None or isinstance(arg, Indexed):
        return None
    return variable_types.get(arg)


def _infer_domain(
    var_names: list[StepArgument],
    variable_types: dict[str, AnySpace] | None,
    widths: tuple[int | None, ...] | None = None,
) -> AnySpace:
    """Infer a domain space from variable types.

    Parameters
    ----------
    var_names : list[StepArgument]
        The bound arguments used as input.
    variable_types : dict or None
        Known variable types.
    widths : tuple[int or None, ...] or None
        Checked per-argument feature widths; known widths take precedence
        over conservative native spaces inferred for computed values.

    Returns
    -------
    AnySpace
        The inferred domain.
    """
    components = []
    for position, vn in enumerate(var_names):
        vtype = _argument_type(vn, variable_types)
        width = widths[position] if widths is not None else None
        label = vn.name if isinstance(vn, Indexed) else vn
        if width is not None and (vtype is None or _param_row_width(vtype, 0) != width):
            components.append(Euclidean(name=f"_inline_{label}", dim=width))
        elif isinstance(vtype, Euclidean) and vtype.plate_rows is not None:
            components.append(Euclidean(name=f"_inline_{label}", dim=vtype.row_width))
        elif vtype is not None:
            components.append(vtype)
        else:
            components.append(Euclidean(name=f"_inline_{label}", dim=1))
    if not components:
        return Euclidean(name="_inline_domain", dim=1)
    if len(components) == 1:
        return components[0]
    if any((isinstance(c, ContinuousSpace) for c in components)):
        return ProductSpace(components=tuple(components))
    return ProductSet(components=tuple(components))


# ---------------------------------------------------------------------------
# Auto-generated inline support from `FAMILY_REGISTRY`.
#
# For every registered family with ``output_kind == "independent"``
# that isn't already in the hand-written dicts, build a generic
# `FixedDistribution` factory and a matching mixed-mode
# builder.  This is the architectural seam that closes the gap
# between the conditional path and the inline path: a family
# declared once via `register_family`
# automatically becomes usable in DSL ``F(args)`` syntax.
# ---------------------------------------------------------------------------


def _build_generic_fixed_factory(spec: FamilySpec) -> Callable:
    """Return a fixed-factory callable matching the
    ``make_fixed_X(literal_args..., codomain)`` calling convention.

    The factory broadcasts each scalar literal over the declared output
    coordinate axes after the native execution batch and clamps the value
    by the per-parameter inline clamp before passing it to the
    underlying torch distribution.  Discrete families have their
    output cast to ``long`` by `FixedDistribution`.
    """

    def factory(*all_args) -> FixedDistribution:
        # Match the existing factory convention from
        # ``make_inline_distribution``: positional literals followed
        # by the codomain as the final positional argument.
        if len(all_args) != len(spec.params) + 1:
            raise ValueError(
                f"inline {spec.name} expects "
                f"{len(spec.params)} literal args "
                f"({', '.join(spec.param_names)}) plus codomain; "
                f"got {len(all_args)} args"
            )
        *literal_args, codomain = all_args
        coordinate_shape = _fixed_coordinate_shape(codomain)
        clamped_floats = []
        for param, val in zip(spec.params, literal_args):
            if param.kind == "integer":
                _check_trial_count_source(val)
            f = float(val)
            clamped_floats.append(
                float(param.inline_clamp(torch.tensor(f, dtype=torch.float64)).item())
            )

        def builder(
            batch: int, device: torch.device, dtype: torch.dtype
        ) -> D.Distribution:
            kwargs = {}
            for param, val in zip(spec.params, clamped_floats):
                kwargs[param.name] = torch.full(
                    (batch, *coordinate_shape),
                    val,
                    device=device,
                    dtype=torch.float64 if param.kind == "integer" else dtype,
                )
            return spec.dist_class(**kwargs)

        return FixedDistribution(
            codomain,
            builder,
            discrete=spec.discrete,
            support=spec.support,
            mappable=True,
        )

    return factory


def _build_generic_mixed_builder(spec: FamilySpec) -> Callable:
    """Return a mixed-mode builder accepting a list of resolved
    parameter tensors and returning a torch distribution.

    Each tensor is passed through the per-parameter inline clamp
    before construction.
    """

    def builder(params: list[torch.Tensor]) -> D.Distribution:
        if len(params) != len(spec.params):
            raise ValueError(
                f"inline {spec.name} mixed builder expects "
                f"{len(spec.params)} tensors; got {len(params)}"
            )
        kwargs = {}
        for param, t in zip(spec.params, params):
            kwargs[param.name] = param.inline_clamp(t)
        return spec.dist_class(**kwargs)

    return builder


def _auto_register_inline(spec: FamilySpec) -> None:
    """Populate the inline dicts for ``spec`` unless a hand-written
    entry is already present.

    Output-kind handling:

    * ``independent`` families register both a fixed factory (all
      literal scalar args broadcast to ``(batch, dim)``) and a mixed
      builder.
    * ``categorical`` / ``vector`` / ``mvn`` / ``matrix`` families
      register only the mixed builder. Their parameters are vector-
      or matrix-shaped, so the literal-broadcast path doesn't make
      sense; calling ``F(args)`` with at least one variable argument
      goes through the mixed path, which forwards the resolved
      parameter tensor straight to the underlying torch distribution
      constructor.
    """
    if spec.output_kind not in {
        "independent",
        "categorical",
        "vector",
        "mvn",
        "matrix",
    }:
        return
    # A hand-written entry takes precedence in its own table: a family
    # with a hand-written fixed factory still gets the generic mixed
    # builder, and the other way round.
    if spec.output_kind == "independent" and spec.name not in _FIXED_FACTORIES:
        factory = _build_generic_fixed_factory(spec)
        _FIXED_FACTORIES[spec.name] = (spec.param_names, factory)
    if spec.name not in _FAMILY_BUILDERS:
        builder = _build_generic_mixed_builder(spec)
        _FAMILY_BUILDERS[spec.name] = (spec.param_names, builder, spec.discrete)


# Ensure [`quivers.continuous.families`][quivers.continuous.families] has registered every
# family before we walk the registry. Imported here rather than at
# module top to break the import cycle (families.py imports inline
# indirectly via the DSL compiler).
from quivers.continuous import families as _families  # noqa: E402, F401

for _spec in FAMILY_REGISTRY.values():
    _auto_register_inline(_spec)


def reload_inline_registry() -> None:
    """Refresh the inline dicts from
    `quivers.continuous.family_spec.FAMILY_REGISTRY`. Useful
    when new families are registered after `inline` has
    imported (test plugins, downstream extensions)."""
    for spec in FAMILY_REGISTRY.values():
        _auto_register_inline(spec)


__all__ = [
    "OPERATOR_FAMILIES",
    "FixedDistribution",
    "MixedInlineDistribution",
    "ParameterCondition",
    "ParameterDomain",
    "get_inline_param_names",
    "get_inline_parameterizations",
    "make_fixed_bernoulli",
    "make_fixed_beta",
    "make_fixed_categorical",
    "make_fixed_dirichlet",
    "make_fixed_exponential",
    "make_fixed_gamma",
    "make_fixed_halfcauchy",
    "make_fixed_halfnormal",
    "make_fixed_lkj_cholesky",
    "make_fixed_log_gamma",
    "make_fixed_logit_beta",
    "make_fixed_logitnormal",
    "make_fixed_lognormal",
    "make_fixed_normal",
    "make_fixed_truncated_normal",
    "make_fixed_uniform",
    "make_inline_distribution",
    "reload_inline_registry",
]
