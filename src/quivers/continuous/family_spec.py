"""Single source of truth for every parametric distribution family
the quivers stack supports.

A `FamilySpec` carries everything the three call paths need:

* the **conditional** path
  (`quivers.continuous.families._IndependentConditional`)
  consumes ``params`` to know how to transform unbounded MLP outputs
  and how to instantiate a `torch.distributions` object;
* the **fixed inline** path
  ([`quivers.continuous.inline.FixedDistribution`][quivers.continuous.inline.FixedDistribution]) consumes
  ``params`` and ``support`` to construct a distribution from
  literal compile-time floats;
* the **mixed inline** path
  ([`quivers.continuous.inline.MixedInlineDistribution`][quivers.continuous.inline.MixedInlineDistribution])
  consumes the same spec to build a distribution whose parameters
  are stacked runtime tensors.

Every family registers itself exactly once via `register`; the
inline and conditional generators read from the same record. This
is the architectural seam that keeps the family catalog from
duplicating itself across three modules.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable
from typing import Literal

import didactic.api as dx
import torch
import torch.distributions as D
from torch.distributions import constraints as _constraints

from quivers._family_schemas import PARAMETER_ALIASES
from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE, ValueModel
from quivers.continuous.bijectors import Bijector
from quivers.continuous.morphisms import ContinuousMorphism
from quivers.continuous.param_transforms import (
    TRANSFORM_TO_BIJECTOR,
    broadcast_shape,
    closed_interval_clamp,
    resolve_inline_clamp,
    resolve_transform,
)

# ---------------------------------------------------------------------------
# Parameter transforms (used by the conditional path to convert raw
# MLP outputs into constraint-respecting values).
#
# The transform vocabulary is bijector-typed: every entry in
# `TRANSFORM_TO_BIJECTOR` is a
# [`Bijector`][quivers.continuous.bijectors.Bijector] exposing
# `forward`, `inverse`, `forward_log_det_jacobian`, and
# `inverse_log_det_jacobian`. String keys are kept as a convenience
# surface (backward-compatible with existing family declarations);
# `ParamSpec.transform` accepts either a string key or a bijector
# instance directly.
# ---------------------------------------------------------------------------


# Historical alias retained so downstream imports that pull
# `_RAW_TRANSFORMS` off this module resolve to a `dict[str,
# Callable[[Tensor], Tensor]]` that routes through the bijector
# forward map.
_RAW_TRANSFORMS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    name: bij.forward for name, bij in TRANSFORM_TO_BIJECTOR.items()
}


# ---------------------------------------------------------------------------
# Specs
# ---------------------------------------------------------------------------


type ParamKind = Literal["scalar", "vector", "integer"]
"""Per-parameter shape contract on the inline call side.

* ``"scalar"`` — broadcasts across the codomain's last axis
  (one parameter value per per-codomain dimension, as in
  ``Normal(loc, scale)``).
* ``"vector"`` — a single vector parameter for the whole sample
  (used by ``Dirichlet`` whose concentration is the full
  simplex-dimensional vector, not a per-component scalar).
* ``"integer"`` — a count-typed parameter (``total_count`` for
  ``Binomial`` / ``NegativeBinomial`` / ``Multinomial``); the
  fixed-factory accepts a Python ``int``.
"""


type LogDensity = Callable[..., torch.Tensor]
"""A closed-form log density, ``(dist, value, *params) -> Tensor``, see
`FamilySpec.log_density`."""


def _validate_transform(value: str | Bijector) -> str | Bijector:
    """Validate a `ParamSpec.transform` argument.

    String values must be registered in
    `TRANSFORM_TO_BIJECTOR`;
    `Bijector` instances pass through. Any other type raises.
    """
    if isinstance(value, Bijector):
        return value
    if isinstance(value, str):
        if value not in TRANSFORM_TO_BIJECTOR:
            raise ValueError(
                f"ParamSpec: unknown transform {value!r}. "
                f"Valid transforms: {sorted(TRANSFORM_TO_BIJECTOR)}"
            )
        return value
    raise TypeError(
        "ParamSpec: transform must be a string key or a Bijector; "
        f"got {type(value).__name__}"
    )


class ParamSpec(ValueModel):
    """Spec for a single parameter of a distribution family.

    Parameter specifications compare by identity. Their transforms retain
    live bijector references, and string transforms expose their registry
    keys through ``transform_name``. Field updates use ``with_``.

    Attributes
    ----------
    name : str
        Keyword argument expected by the underlying torch
        ``Distribution`` constructor.
    transform : str | Bijector
        Either a string key registered in
        `TRANSFORM_TO_BIJECTOR`
        or a `Bijector` instance. The bijector's `forward` is
        applied to the raw parameter tensor on the conditional
        path; its full four-primitive interface is available to
        guides and pushforwards.
    kind : ParamKind
        Per-parameter shape contract on the inline call side.
    inline_bounds : tuple[float, float] | None
        A closed interval for inline parameter validation, such as
        the nonnegative domain of a Poisson ``rate``. ``None`` uses
        the transform's domain map, which preserves positive values
        and refuses nonpositive values for a positive parameter.
    """

    name: str
    transform: str | Bijector = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    kind: ParamKind = "scalar"
    inline_bounds: tuple[float, float] | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )

    @dx.model_validator()
    def _validate_parameter(self) -> None:
        """Validate the transform and optional interval.

        Raises
        ------
        TypeError
            If the transform or bounds have the wrong runtime type.
        ValueError
            If a string transform is absent from the registry.
        """
        _validate_transform(self.transform)
        if self.inline_bounds is not None and (
            not isinstance(self.inline_bounds, tuple)
            or len(self.inline_bounds) != 2
            or not all(isinstance(bound, (int, float)) for bound in self.inline_bounds)
        ):
            raise TypeError("inline_bounds must be a pair of numbers or None")

    def _local_key(self) -> tuple[tuple[Hashable, ...], tuple[ValueModel, ...]]:
        """Compare parameter specifications by their own identity.

        Returns
        -------
        tuple[tuple[Hashable, ...], tuple[ValueModel, ...]]
            The instance identity with no recursively compared children.
        """
        return (id(self),), ()

    @property
    def bijector(self) -> Bijector:
        """The resolved [`Bijector`][quivers.continuous.bijectors.Bijector]
        for this parameter.

        For a string-typed `transform`, looks the key up in
        `TRANSFORM_TO_BIJECTOR`;
        for a `Bijector`-typed `transform`, returns it unchanged.
        """
        return resolve_transform(self.transform)

    @property
    def raw_transform(self) -> Callable[[torch.Tensor], torch.Tensor]:
        """The bijector's `forward` map, exposed as a plain callable.

        For callers that treat the transform as
        `Callable[[Tensor], Tensor]`.
        """
        return self.bijector.forward

    @property
    def inline_clamp(self) -> Callable[[torch.Tensor], torch.Tensor]:
        """Domain map for explicit literal or runtime parameters.

        Valid positive values are preserved and nonpositive values
        are refused. A declared `inline_bounds` interval preserves its
        endpoints and refuses values outside that interval.
        """
        if self.inline_bounds is not None:
            low, high = self.inline_bounds
            return closed_interval_clamp(low, high)
        return resolve_inline_clamp(self.transform)

    @property
    def transform_name(self) -> str:
        """A stable string identifier for the transform.

        Returns the registered key when `transform` is a string;
        returns a synthesised name based on the bijector class for
        `Bijector`-typed transforms.
        """
        if isinstance(self.transform, str):
            return self.transform
        return f"<bijector:{type(self.transform).__name__.removesuffix('Bijector')}>"


type KernelTransform = Literal[
    "id", "softplus", "softplus_shifted", "sigmoid", "exp", "exp_floor", "tanh"
]
"""How a learned kernel reads one raw head into its family parameter.

``id``, ``softplus``, ``softplus_shifted``, ``sigmoid`` and ``exp`` are the
forward maps of the bijectors of the same names in
[`TRANSFORM_TO_BIJECTOR`][quivers.continuous.param_transforms.TRANSFORM_TO_BIJECTOR];
``exp_floor`` exponentiates and clamps at the scale floor
[`EPS`][quivers.core._util.EPS]; ``tanh`` maps into ``(-1, 1)``. For a
parameter whose constraint is ``lower_cholesky`` or ``positive_definite``
the head is the packed lower triangle of a factor, and the transform
applies to the factor's diagonal only.
"""

type KernelRole = Literal["map", "free", "domain"]
"""Where a learned kernel takes one family parameter from.

* ``map``: the kernel's parameter map at the conditioning input, a row
  block of its affine map, network or table;
* ``free``: a learned value of its own that does not read the input;
* ``domain``: the conditioning input itself, the morphism's domain value.
"""


class KernelHead(dx.Model):
    """One family parameter of a learned kernel and how the kernel supplies it.

    The heads of a family's learned kernel, in order, lay out the raw
    output of its parameter map: a ``map`` head occupies the next row
    block. The block's width follows from the family's semantic record:
    a scalar parameter of a scalar family takes one coordinate per
    coordinate of the codomain, a scalar parameter of a vector or matrix
    family takes one, an axis tied to the sample takes the sample's
    extent, and a factor parameter takes the packed lower triangle of its
    square.

    Parameters
    ----------
    parameter : str
        The parameter of the family's semantic record the head fills.
    transform : KernelTransform
        The map from the raw head to the parameter.
    role : KernelRole
        Where the kernel takes the parameter from.
    extent : int or None
        The extent of a parameter axis that neither the sample nor the
        codomain fixes, such as the length of an autoregression or the
        rank of a low-rank factor; ``None`` when every axis is fixed.
    extent_option : str or None
        The morphism option that sets that extent in place of ``extent``,
        as ``rank`` does for a low-rank factor.
    """

    parameter: str
    transform: KernelTransform = "id"
    role: KernelRole = "map"
    extent: int | None = None
    extent_option: str | None = None


_HEAD_TRANSFORMS: dict[str, KernelTransform] = {
    "id": "id",
    "softplus": "softplus",
    "softplus_shifted": "softplus_shifted",
    "sigmoid": "sigmoid",
    "exp": "exp",
}
"""The head transform of each registered parameter transform a kernel reads
its raw head through, the same forward map under the same name."""


type OutputKind = Literal[
    "independent",  # per-dim independent, e.g. Normal[d]
    "vector",  # a single vector output (Dirichlet, LogisticNormal)
    "mvn",  # multivariate normal-style joint
    "matrix",  # matrix-valued (Wishart, LKJCholesky)
    "categorical",  # discrete index over a FinSet
    "mixture",  # MixtureSameFamily wrapper
]
"""How the distribution's output relates to the codomain.

The conditional path reads ``output_kind`` to decide whether to use
the generic per-dim ``_IndependentConditional`` or a hand-written
class.  The inline path reads it to pick the matching codomain
inference rule.
"""


class FamilySpec(ValueModel):
    """Single source of truth for a distribution family.

    Runtime classes, constraints, and builder callables retain their
    identities. Parameter specifications retain their identity within
    the ordered parameter tuple.

    Used by:

    * `quivers.continuous.families._IndependentConditional`
      and the standalone ``ConditionalX`` classes for the
      learnable-parameter path;
    * [`quivers.continuous.inline.FixedDistribution`][quivers.continuous.inline.FixedDistribution] and
      [`quivers.continuous.inline.MixedInlineDistribution`][quivers.continuous.inline.MixedInlineDistribution]
      for the DSL inline call surface.
    """

    name: str
    """DSL key. Programs reference this name in ``<- F(args)`` lines."""

    dist_class: type[D.Distribution] = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    """The underlying `torch.distributions` class."""

    params: tuple[ParamSpec, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    """Ordered parameter specs, matching the dist's positional / keyword API."""

    support: _constraints.Constraint = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    """Output support, used by variational guides to pick a bijector."""

    discrete: bool = False
    """True for integer / categorical outputs."""

    output_kind: OutputKind = "independent"
    """How the distribution's output relates to the codomain shape."""

    docstring: str = ""
    """Used as the generated ``ConditionalX`` class docstring."""

    # Hand-written overrides — used by families that don't fit the
    # generic generators (TruncatedNormal's bounded inline support,
    # Dirichlet's vector concentration, MultivariateNormal's
    # covariance, etc.). Populated as functions by the registering
    # module if needed.
    fixed_factory_override: Callable[..., ContinuousMorphism] | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    """Override for the all-literal ``FixedDistribution`` factory."""

    mixed_builder_override: Callable[[list[torch.Tensor]], D.Distribution] | None = (
        dx.field(default=None, opaque=True, extras=OPAQUE_BY_IDENTITY)
    )
    """Override for the mixed-mode dist builder
    ``(list[Tensor]) -> Distribution``."""

    conditional_class_override: type | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    """Override for the conditional class (used by Categorical,
    Bernoulli, MultivariateNormal, etc.)."""

    kernel_heads: tuple[KernelHead, ...] | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    """The heads of the family's learned kernel, in the order its parameter
    map lays them out, when they are not ``params`` read in order; see
    `learned_heads`."""

    log_density: LogDensity | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    """The family's log density in closed form, ``(dist, value, *params) -> Tensor``.

    It scores ``value`` for the distribution ``dist`` reading every
    parameter at its own shape, in `params` order, so a term of a
    parameter alone (a normalizer, ``log(scale)``) is computed once per
    distinct parameter entry and only the terms that meet the value
    broadcast. It applies the operations `dist_class.log_prob` applies,
    its validation of the points included, in the same order, so it gives
    the same values and refusals. ``None`` scores through `dist_class`.

    Every family whose `dist_class` can be rebuilt exactly from the
    parameters it stores declares one, so that each such family is scored
    by the same route: written out, or as the class's own ``log_prob`` at
    the parameters' shapes (`distribution_log_density`). A family is left
    without one only when rebuilding is not exact (a constructor that
    renormalizes what it stores), when its class is shared with other laws
    (``TransformedDistribution``), or when its constructor takes more than
    its parameters."""

    nan_propagating: frozenset[str] = frozenset()
    """The parameters whose NaN entry makes `log_density` NaN at every point
    that entry meets, whatever the point.

    A check of such a parameter that refuses only NaN, the ``real``
    constraint, can then be read from the density instead: no NaN in the
    density means none in the parameter. A parameter the density can mask,
    as a ``where`` on the point does, is not listed."""

    finite_proves: frozenset[str] = frozenset()
    """The parameters the log density proves to be in their sets by being finite.

    A sum with an infinite or NaN term is never a finite number. A parameter
    is listed when every value outside the set its family's record names makes
    some term of the density, as `log_density` and the class's ``log_prob``
    compute it, infinite or NaN at every point; the formula states the
    argument, term by term. A finite density
    then answers the parameter's check, and one that is not finite answers
    nothing: the check runs before the density is used."""

    @dx.model_validator()
    def _validate_runtime_fields(self) -> None:
        """Require distribution classes, parameter records, and runtime builders.

        Raises
        ------
        TypeError
            If a class, support, parameter tuple, or builder is malformed.
        """
        if not isinstance(self.dist_class, type) or not issubclass(
            self.dist_class, D.Distribution
        ):
            raise TypeError(
                "dist_class must be a torch.distributions.Distribution class"
            )
        if not isinstance(self.params, tuple) or not all(
            isinstance(param, ParamSpec) for param in self.params
        ):
            raise TypeError("params must be a tuple of ParamSpec values")
        if not isinstance(self.support, _constraints.Constraint):
            raise TypeError("support must be a torch distribution constraint")
        for builder in (self.fixed_factory_override, self.mixed_builder_override):
            if builder is not None and not callable(builder):
                raise TypeError("family builders must be callable or None")
        if self.conditional_class_override is not None and not isinstance(
            self.conditional_class_override, type
        ):
            raise TypeError("conditional_class_override must be a class or None")

    @property
    def atomicity(self) -> str:
        """Read reference-measure classification from the semantic family record.

        Returns
        -------
        str
            Semantic atomicity, shared by native and reference runtimes.
        """
        from quivers.qiec.families import family

        return family(self.name).effective_atomicity

    @property
    def param_names(self) -> tuple[str, ...]:
        """Return parameter names in constructor order.

        Returns
        -------
        tuple[str, ...]
            Names shared by the inline and conditional constructors.
        """
        return tuple(p.name for p in self.params)

    @property
    def learned_heads(self) -> tuple[KernelHead, ...]:
        """The heads of the family's learned kernel, in map order.

        A declared `kernel_heads` is returned as it is. Otherwise each
        parameter in `params` is one ``map`` head under its registered
        transform, named as the family's semantic record names it.

        Returns
        -------
        tuple[KernelHead, ...]
            The heads.

        Raises
        ------
        ValueError
            If a parameter's transform is a bijector instance, which has
            no head transform of the same name.
        """
        if self.kernel_heads is not None:
            return self.kernel_heads
        aliases = PARAMETER_ALIASES.get(self.name, {})
        heads: list[KernelHead] = []
        for param in self.params:
            transform = param.transform_name
            if transform not in _HEAD_TRANSFORMS:
                raise ValueError(
                    f"family {self.name!r} reads parameter {param.name!r} through "
                    f"{transform}, which no kernel head applies; declare its "
                    "kernel_heads"
                )
            heads.append(
                KernelHead(
                    parameter=aliases.get(param.name, param.name),
                    transform=_HEAD_TRANSFORMS[transform],
                )
            )
        return tuple(heads)


# Global mutable registry.  Populated by `register` at import time.
FAMILY_REGISTRY: dict[str, FamilySpec] = {}
"""Every registered family specification, keyed by its DSL name."""


def density_proves(family: str) -> frozenset[str]:
    """The parameters of a family that a finite log density proves.

    Parameters
    ----------
    family : str
        The family's source name.

    Returns
    -------
    frozenset[str]
        `FamilySpec.finite_proves` of its specification; empty for a family
        that has none.
    """
    spec = FAMILY_REGISTRY.get(family)
    return frozenset() if spec is None else spec.finite_proves


_CLOSED_DENSITIES: dict[type, FamilySpec] = {}
"""The family declaring each distribution class's closed-form log density."""


def register_family(spec: FamilySpec) -> FamilySpec:
    """Register a `FamilySpec` under its name.

    Re-registering a name replaces its specification. A declared
    `FamilySpec.log_density` becomes the log density of every
    distribution of the family's `dist_class`, whichever family built it.

    Parameters
    ----------
    spec : FamilySpec
        The specification.

    Returns
    -------
    FamilySpec
        The same specification.

    Raises
    ------
    ValueError
        If another family declares a different log density for the same
        distribution class.
    """
    if spec.log_density is not None:
        declared = _CLOSED_DENSITIES.get(spec.dist_class)
        if (
            declared is not None
            and declared.name != spec.name
            and declared.log_density is not spec.log_density
        ):
            raise ValueError(
                f"families {declared.name!r} and {spec.name!r} declare different "
                f"log densities for {spec.dist_class.__name__}"
            )
        _CLOSED_DENSITIES[spec.dist_class] = spec
    FAMILY_REGISTRY[spec.name] = spec
    return spec


def deferred_checks(dist: D.Distribution) -> tuple[str, ...]:
    """The parameter checks of a distribution its closed-form density answers.

    A parameter in its family's `FamilySpec.nan_propagating` whose
    constraint is ``real`` fails its check exactly when an entry is NaN,
    and then the declared density is NaN wherever that entry is read.

    Parameters
    ----------
    dist : D.Distribution
        The distribution.

    Returns
    -------
    tuple[str, ...]
        The names, among ``dist.arg_constraints``, whose checks a NaN-free
        density over at least one point discharges; empty when no family
        declares a closed form for the distribution's class.
    """
    spec = _CLOSED_DENSITIES.get(type(dist))
    if spec is None:
        return ()
    return tuple(
        name
        for name in spec.param_names
        if name in spec.nan_propagating
        and dist.arg_constraints.get(name) is _constraints.real
    )


def _batch_entries(value: torch.Tensor, rank: int) -> torch.Tensor:
    """A parameter's distinct entries along the batch axes it is broadcast on.

    A distribution holds each parameter as its batch axes followed by the
    parameter's own event axes. An event axis is read whole even when it
    repeats one entry, since the density reduces over it; a batch axis of
    stride zero repeats one entry and is kept at one index.

    Parameters
    ----------
    value : torch.Tensor
        The parameter as the distribution holds it.
    rank : int
        The number of the distribution's batch axes.

    Returns
    -------
    torch.Tensor
        A view keeping one index of each broadcast batch axis.
    """
    batch = min(value.dim(), rank)
    if not any(
        stride == 0 and size > 1
        for size, stride in zip(
            value.shape[:batch], value.stride()[:batch], strict=True
        )
    ):
        return value
    return value[
        tuple(
            slice(0, 1) if axis < batch and stride == 0 and size > 1 else slice(None)
            for axis, (size, stride) in enumerate(
                zip(value.shape, value.stride(), strict=True)
            )
        )
    ]


def closed_log_prob(dist: D.Distribution, value: torch.Tensor) -> torch.Tensor | None:
    """Score a value by its distribution's declared closed-form log density.

    The distribution holds its parameters broadcast to its batch; each is
    read here at the distinct entries of its batch axes
    (`_batch_entries`), so the terms of the parameters alone are computed
    once per distinct entry. The value is validated as the distribution's
    ``log_prob`` validates it, and the result is broadcast to the shape
    ``log_prob`` returns. Every entry is
    the value ``log_prob`` gives (`FamilySpec.log_density`).

    Parameters
    ----------
    dist : D.Distribution
        The distribution.
    value : torch.Tensor
        The points.

    Returns
    -------
    torch.Tensor | None
        The log density, or ``None`` when no family declares one for the
        distribution's class.

    Raises
    ------
    ValueError
        If the distribution validates its values and a point is outside
        its support, as its ``log_prob`` raises.
    RuntimeError
        If the value does not broadcast against the distribution, as
        ``log_prob`` raises.
    """
    spec = _CLOSED_DENSITIES.get(type(dist))
    if spec is None or spec.log_density is None:
        return None
    rank = len(dist.batch_shape)
    params = [_batch_entries(getattr(dist, name), rank) for name in spec.param_names]
    density = spec.log_density(dist, value, *params)
    # One density per event: the value's batch axes against the
    # distribution's.
    events = len(dist.event_shape)
    shape = broadcast_shape(
        tuple(value.shape[: value.dim() - events]), tuple(dist.batch_shape)
    )
    if shape is None:
        raise RuntimeError(
            f"a value of shape {tuple(value.shape)} does not broadcast against "
            f"a distribution of batch shape {tuple(dist.batch_shape)}"
        )
    return density if tuple(density.shape) == shape else density.expand(shape)


def get_family_spec(name: str) -> FamilySpec | None:
    """Look up a registered family by DSL name; ``None`` if absent."""
    return FAMILY_REGISTRY.get(name)


def family_names() -> tuple[str, ...]:
    """Sorted tuple of every registered family name."""
    return tuple(sorted(FAMILY_REGISTRY))


# ---------------------------------------------------------------------------
# Default builders driven by FamilySpec.  Imported and used by
# inline.py to construct FixedDistribution / MixedInlineDistribution
# without per-family boilerplate.
# ---------------------------------------------------------------------------


def build_torch_distribution(
    spec: FamilySpec,
    params: list[torch.Tensor] | dict[str, torch.Tensor],
) -> D.Distribution:
    """Instantiate the underlying torch distribution from a list /
    dict of parameter tensors that have already been clamped to the
    family's constraints.
    """
    if isinstance(params, dict):
        kwargs = params
    else:
        kwargs = {p.name: t for p, t in zip(spec.params, params)}
    return spec.dist_class(**kwargs)


def clamp_param(spec: FamilySpec, name: str, value: torch.Tensor) -> torch.Tensor:
    """Apply the inline safety clamp for the named parameter of
    ``spec``."""
    for p in spec.params:
        if p.name == name:
            return p.inline_clamp(value)
    raise KeyError(f"family {spec.name!r} has no parameter named {name!r}")


__all__ = [
    "FAMILY_REGISTRY",
    "FamilySpec",
    "OutputKind",
    "ParamKind",
    "ParamSpec",
    "build_torch_distribution",
    "clamp_param",
    "family_names",
    "get_family_spec",
    "register_family",
]
