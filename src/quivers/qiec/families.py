"""The semantic registry of distribution families.

One record per family says what a distribution *is*, independently of any
host library: its parameters with their constraints and ranks, the type and
event rank of a sample, its support, whether it is discrete, whether a
sample is reparameterizable, and the spelling each transpile target uses.
The compiler, the reference runtime, and every renderer read this table;
host-specific metadata such as the ``torch.distributions`` class is kept
beside it in the layers that need it and checked against it in tests, so a
family cannot mean one thing to the checker and another to a backend.

Four families form the measure algebra a program's operator forms lower
to. ``Restrict(base, low, high)`` is the restriction of a base to an
interval, a sub-probability measure whose density is the base's inside the
interval and whose mass is the base's mass there; ``Mixture(weights,
component)`` is the weighted sum of measures, with raw weights, whose mass
is the weighted sum of the components' masses and whose ``component`` is
either one sampleable plated over the mixture axis or a tensor of
sampleables, one per component; ``Normalize(base)`` rescales a measure to
a probability measure; ``PointMass(value)`` is the Dirac measure. A
``sample`` or ``observe`` step normalizes the measure it draws from, so
``Restrict`` at a step is the truncated family and a mixture of restricted
components weighs each by its mass.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from functools import lru_cache
from types import MappingProxyType

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, ValueModel
from quivers.qiec._models import validate_shape
from quivers.qiec.chain_messages import (
    ChainMessages,
    FiniteMessages,
    GaussianMessages,
    GaussianSpread,
)
from quivers.qiec.identifiers import DistributionId
from quivers.qiec.terms import LiteralData
from quivers.qiec.types import (
    BOOL,
    COMPLEX,
    INT,
    REAL,
    TypeApplication,
    TypeExpr,
)
from quivers.qiec.family_shapes import (
    FamilyShapeSignature,
    legacy_family_shape_signature,
)
from quivers.qiec.kinds import NAT, IndexBinder
from quivers.qiec.types import IndexVariable, shift_index

type ParameterConstraint = str
"""A symbolic constraint on a parameter value, such as ``"positive"``,
``"unit_interval"``, ``"simplex"``, ``"positive_definite"``, or
``"dependent"`` when the admissible values depend on other parameters. A
compositional family's parameters use ``"sampleable"`` for a distribution
it is built from and ``"bijection"`` for a bijection or a chain of them; an atom's
``"numeric"`` value is an integer or a real, and fixes which the atom
samples."""

type SupportKind = str
"""A symbolic description of where samples live, in the same vocabulary as
the parameter constraints."""

COMPLEX_CONSTRAINTS: frozenset[ParameterConstraint] = frozenset(
    {
        "complex",
        "complex_lower_cholesky",
        "complex_symmetric",
        "hermitian_positive_definite",
    }
)
"""The constraints whose values are complex: a parameter under one takes a
``Complex`` element, or a ``Real`` one read as complex."""


STRUCTURAL_CONSTRAINTS: frozenset[ParameterConstraint] = frozenset(
    {"sampleable", "bijection", "numeric", "structured"}
)
"""The constraints of a compositional family's parameters, which take a law,
a bijection, an atom's value or a record, and so state no scalar element type."""


def constraint_element(constraint: ParameterConstraint) -> TypeApplication:
    """The element type a parameter under a value constraint takes.

    Parameters
    ----------
    constraint : ParameterConstraint
        A constraint on a parameter's values, not one of the
        `STRUCTURAL_CONSTRAINTS` of a compositional family.

    Returns
    -------
    TypeApplication
        ``Bool`` for ``"boolean"``, ``Int`` for an integer constraint
        (``"integer"``, ``"nonnegative_integer"``, ...), ``Complex`` for a
        constraint in `COMPLEX_CONSTRAINTS`, and ``Real`` otherwise.
    """
    if constraint == "boolean":
        return BOOL
    if "integer" in constraint:
        return INT
    if constraint in COMPLEX_CONSTRAINTS:
        return COMPLEX
    return REAL


@lru_cache(maxsize=512)
def _legacy_shapes(parameters, event_rank, event_sources, event_offsets):
    """Cache immutable registry shorthand without repeated model construction.

    Parameters
    ----------
    parameters : tuple[tuple[str, int, tuple[int or None, ...]], ...]
        Names, ranks, and event-axis correspondences.
    event_rank : int
        Native sample event rank.
    event_sources : tuple[str, ...]
        Parameter names supplying native event dimensions.
    event_offsets : tuple[int, ...]
        Nonnegative parameter-to-event dimension offsets.

    Returns
    -------
    FamilyShapeSignature
        The shared checked dependent contract for these immutable fields.
    """
    return legacy_family_shape_signature(
        parameters, event_rank, event_sources, event_offsets
    )


def _named_axes(
    parameters: Iterable[tuple[str, tuple[str, ...]]], event: tuple[str, ...] = ()
) -> FamilyShapeSignature:
    """A shape signature whose parameters share axes by name.

    Parameters
    ----------
    parameters : Iterable[tuple[str, tuple[str, ...]]]
        Each parameter with the names of its own axes; a name shared
        between parameters is one axis, so their extents must agree.
    event : tuple[str, ...]
        The names of one sample's event axes.

    Returns
    -------
    FamilyShapeSignature
        The signature, with one Nat binder per distinct axis name.
    """
    shapes = tuple((name, axes) for name, axes in parameters)
    ordered = tuple(
        dict.fromkeys((*(axis for _, axes in shapes for axis in axes), *event))
    )
    return FamilyShapeSignature(
        telescope=tuple(IndexBinder(name=axis, sort=NAT) for axis in ordered),
        parameter_shapes=tuple(
            (name, tuple(IndexVariable(name=axis, sort=NAT) for axis in axes))
            for name, axes in shapes
        ),
        event_shape=tuple(IndexVariable(name=axis, sort=NAT) for axis in event),
    )


class FamilyParameter(ValueModel):
    """One parameter of a distribution family.

    Parameters
    ----------
    name
        The parameter's name, as the source spells it by keyword.
    constraint
        The symbolic constraint on admissible values.
    rank
        The tensor rank of one parameter value: 0 for a scalar, 1 for a
        vector, 2 for a matrix.
    event_dims
        For each of the value's own dimensions, the dimension of the
        family's sample it has the extent of, or ``None`` when the
        sample's shape does not fix it; empty when no dimension is tied
        to the sample. A multivariate normal's ``scale_tril`` is
        ``(0, 0)``: a square matrix over the sample's one axis.
    scalar_broadcast
        Whether a scalar may broadcast over a plated tensor parameter. False
        for structural tables whose dimensions must be supplied explicitly.
    unit_trailing_axis
        Whether a value one rank short fills the parameter as if it had a
        trailing axis of extent 1. A ``GP``'s ``inputs`` are one row of
        features per location, and a vector of locations is the one-feature
        case.
    structured_type
        The complete type of a record or abstract argument to a declared family.
        A record is shared over the plate, including any tensors it contains.
    """

    name: str
    constraint: ParameterConstraint
    rank: int
    event_dims: tuple[int | None, ...] = ()
    scalar_broadcast: bool = True
    unit_trailing_axis: bool = False
    structured_type: TypeExpr | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )

    @dx.model_validator()
    def _validate_parameter(self) -> None:
        """Check intrinsic rank and scalar-broadcast policy.

        Raises
        ------
        ValueError
            If rank is not a nonnegative integer.
        TypeError
            If scalar_broadcast or unit_trailing_axis is not Boolean.
        """
        if (self.constraint == "structured") != (self.structured_type is not None):
            raise ValueError("a structured parameter must specify its declared type")
        if self.structured_type is not None and self.rank:
            raise ValueError("a structured parameter has no intrinsic axes")
        if type(self.rank) is not int or self.rank < 0:
            raise ValueError("family parameter rank must be a nonnegative integer")
        if type(self.scalar_broadcast) is not bool:
            raise TypeError("scalar_broadcast must be Boolean")
        if type(self.unit_trailing_axis) is not bool:
            raise TypeError("unit_trailing_axis must be Boolean")
        if self.unit_trailing_axis and self.rank < 1:
            raise ValueError("only a tensor parameter has a trailing axis")


class DistributionFamily(ValueModel):
    """The semantic record of one distribution family.

    Parameters
    ----------
    name
        The family's source name, such as ``"Normal"``.
    parameters
        The parameters, in the order a positional application supplies
        them. Alternative parameterizations, such as ``probs`` and
        ``logits``, are both listed; an application supplies one.
    support
        Where samples live, or ``"dependent"`` when the parameters move
        that set.
    enclosing_support
        For a family of dependent support, a set that contains its support
        at every value of its parameters; ``None`` for a family whose
        support is fixed, or is its base's or a part of its base's.
    element
        The scalar type of one sample element.
    event_rank
        The rank of one sample: 0 for a scalar family, 1 for a vector
        family, 2 for a matrix family.
    event_sources
        The parameters whose trailing ``event_rank`` dimensions fix the
        sample's event shape, one per alternative parameterization (an
        application supplies at most one of them), or empty when the
        family is scalar or the shape comes from elsewhere.
    discrete
        Whether samples are discrete.
    reparameterizable
        Whether a sample can be drawn as a differentiable function of the
        parameters.
    compositional
        Whether the family is built from other distributions or
        morphisms rather than from tensor parameters alone.
    targets
        The spelling each transpile target uses for the family.
    event_offsets
        Nonnegative offsets from parameter event dimensions to sample
        dimensions, or empty for identity extents. An additive log-ratio
        normal has one more simplex component than Gaussian coordinates.
    finite_support
        The finite set of values a sample ranges over, when the family
        has one independent of its parameters.
    shape_signature
        Explicit dependent parameter/event shape contract. Legacy event-shape
        fields are otherwise translated to the same representation.
    measure
        Whether an application denotes a measure whose total mass may
        differ from one, such as a mixture with weights of any sum or a
        restriction to an interval. A ``sample`` or ``observe`` step
        divides such a measure by its mass at the step's boundary; a family
        that is not a measure is a probability law as built.
    mass_parameter
        For a measure family, the parameter in which the measure's total
        mass is linear (homogeneous of degree one), such as the weights of
        a mixture: scaling it scales the mass, so the measure divided by
        its mass is the family with that parameter divided by its sum.
        ``None`` for a family whose mass no parameter states this way.
    class_count
        The parameters whose last extent is the number of classes a sample
        indexes, one per parameterization, for a family whose sample is a
        position among those classes; empty otherwise. Such a family is
        read at a finite set of that many elements: its sample is then an
        element of ``Fin K``, held as the same position.
    conditions
        The names of the relations the parameters satisfy together, beside
        each parameter's own constraint: a truncation's low endpoint is
        below its high one.
    """

    name: str
    parameters: tuple[FamilyParameter, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    support: SupportKind
    element: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    event_rank: int
    event_sources: tuple[str, ...]
    discrete: bool
    reparameterizable: bool
    compositional: bool
    targets: Mapping[str, str] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_VALUE
    )
    finite_support: tuple[LiteralData, ...] | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    event_offsets: tuple[int, ...] = ()
    measure: bool = False
    mass_parameter: str | None = None
    class_count: tuple[str, ...] = ()
    conditions: tuple[str, ...] = ()
    shape_signature: FamilyShapeSignature | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    atom_locations: tuple[float, ...] | None = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    """Fixed scalar atom carrier; None means a constructor-dependent carrier.

    Empty locations declare an atomless non-discrete, noncompositional law.
    Integer laws use the global integer counting reference, including cells
    with zero mass. Compositions derive carriers from their components.
    """
    chain_messages: ChainMessages | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    """The message algebra a marginalized chain drawing its states from the
    family sums them out with, or ``None`` when the family declares none."""
    enclosing_support: SupportKind | None = None

    @dx.model_validator()
    def _validate_family(self) -> None:
        """Validate semantic fields, parameter names, and event dimensions.

        Raises
        ------
        TypeError
            If a recursive field or target spelling has the wrong type.
        ValueError
            If two parameters share a name, an event source names no
            parameter or has a rank below the event rank, a class count
            names no parameter with an axis or belongs to a family that
            does not draw one integer, or a parameter ties a dimension to
            one the sample does not have.
        """
        if self.atom_locations is not None and (
            not isinstance(self.atom_locations, tuple)
            or any(not isinstance(value, int | float) for value in self.atom_locations)
        ):
            raise TypeError(
                "atom_locations must be a tuple of real coordinates or None"
            )
        validate_shape(self.parameters, tuple[FamilyParameter, ...], path="parameters")
        validate_shape(self.element, TypeExpr, path="element")
        validate_shape(self.event_offsets, tuple[int, ...], path="event_offsets")
        validate_shape(
            self.shape_signature, FamilyShapeSignature | None, path="shape_signature"
        )
        validate_shape(
            self.finite_support, tuple[LiteralData, ...] | None, path="finite_support"
        )
        if not isinstance(self.targets, Mapping) or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in self.targets.items()
        ):
            raise TypeError("targets must map target names to family spellings")
        if self.enclosing_support is not None and self.support != "dependent":
            raise ValueError(
                f"family {self.name!r}: only a dependent support has an enclosing one"
            )
        if type(self.event_rank) is not int or self.event_rank < 0:
            raise ValueError("family event rank must be a nonnegative integer")
        names = [parameter.name for parameter in self.parameters]
        if len(set(names)) != len(names):
            raise ValueError(f"family {self.name!r} repeats a parameter name")
        if any(source not in names for source in self.event_sources):
            raise ValueError("family event source must name one of its parameters")
        ranks = {parameter.name: parameter.rank for parameter in self.parameters}
        if any(ranks.get(source, 0) < 1 for source in self.class_count):
            raise ValueError(
                f"family {self.name!r}: a class count must name a parameter with "
                "an axis over the classes"
            )
        if self.class_count and (self.event_rank != 0 or self.element != INT):
            raise ValueError(
                f"family {self.name!r}: a family whose sample is a class position "
                "draws one integer"
            )
        if self.shape_signature is None:
            _legacy_shapes(
                tuple((p.name, p.rank, p.event_dims) for p in self.parameters),
                self.event_rank,
                self.event_sources,
                self.event_offsets,
            )
        if self.shape_signature is not None:
            if self.event_offsets or any(p.event_dims for p in self.parameters):
                raise ValueError(
                    "explicit family shape signature cannot duplicate legacy event dimensions or offsets"
                )
            if {name for name, _ in self.shape_signature.parameter_shapes} != set(
                names
            ):
                raise ValueError(
                    "family shape signature must describe exactly its parameters"
                )
            if len(self.shape_signature.event_shape) != self.event_rank:
                raise ValueError("family event rank disagrees with its shape signature")
            for parameter in self.parameters:
                if (
                    len(self.shape_signature.parameter_shape(parameter.name))
                    != parameter.rank
                ):
                    raise ValueError(
                        "family parameter rank disagrees with its shape signature"
                    )

    @property
    def effective_atomicity(self) -> str:
        """Classify the family's reference measure from its semantic contract.

        Returns
        -------
        str
            Discrete, composite, mixed, or atomless reference category.
        """
        if self.compositional:
            return "composite"
        if self.discrete:
            return "discrete"
        return (
            "mixed"
            if self.atom_locations is None or self.atom_locations
            else "atomless"
        )

    @property
    def effective_shape_signature(self) -> FamilyShapeSignature:
        """Return the dependent contract, translating legacy shorthand once.

        Returns
        -------
        FamilyShapeSignature
            Intrinsic parameter and native event dimensions under local Nat
            binders. Every checking path consumes this contract.
        """
        return self.shape_signature or _legacy_shapes(
            tuple((p.name, p.rank, p.event_dims) for p in self.parameters),
            self.event_rank,
            self.event_sources,
            self.event_offsets,
        )

    @property
    def id(self) -> DistributionId:
        """The family's stable identity.

        Returns
        -------
        DistributionId
            An identity derived from the ``builtin`` namespace and the
            name, the same in every module.
        """
        return DistributionId.derive("builtin", self.name)

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """The parameter names in positional order.

        Returns
        -------
        tuple[str, ...]
            The names.
        """
        return tuple(parameter.name for parameter in self.parameters)

    def parameter(self, name: str) -> FamilyParameter:
        """Look up a parameter by name.

        Parameters
        ----------
        name : str
            The parameter's name.

        Returns
        -------
        FamilyParameter
            The parameter.

        Raises
        ------
        KeyError
            If the family has no such parameter.
        """
        for parameter in self.parameters:
            if parameter.name == name:
                return parameter
        raise KeyError(f"family {self.name!r} has no parameter {name!r}")

    @property
    def carried_law(self) -> str | None:
        """The parameter holding the law whose points the family keeps.

        Returns
        -------
        str | None
            The one law a compositional family is built from, when every
            other parameter counts axes. An unplated application then has
            the points and the relative masses of that law, so over a
            probability law it is that law, whatever its points are.
            ``None`` for a family that compares points with bounds, maps
            them, or combines several laws.
        """
        laws = [item for item in self.parameters if item.constraint == "sampleable"]
        others = [item for item in self.parameters if item.constraint != "sampleable"]
        if (
            len(laws) != 1
            or laws[0].rank != 0
            or any(item.constraint != "nonnegative_integer" for item in others)
        ):
            return None
        return laws[0].name

    def event_argument[V](
        self, arguments: Iterable[tuple[str, V]]
    ) -> tuple[str, V] | None:
        """The supplied argument that fixes the sample's event shape.

        Parameters
        ----------
        arguments : Iterable[tuple[str, V]]
            An application's named arguments.

        Returns
        -------
        tuple[str, V] | None
            The first argument filling one of `event_sources`, as its
            name and value, or ``None`` when the application supplies
            none of them.
        """
        for name, value in arguments:
            if name in self.event_sources:
                return (name, value)
        return None


GAUSSIAN_PROCESS_JITTER: float = 1e-6
"""The diagonal every machine adds to a ``GP`` covariance.

A ``GP`` law over input locations ``x_1, ..., x_K`` is the multivariate
normal with mean zero and covariance
``amplitude^2 exp(-|x_i - x_j|^2 / (2 length_scale^2)) + jitter I``.
The jitter keeps the matrix positive definite when two locations
coincide; the reference machine, the compiled runtime and every
transpile target add this one value.
"""


_FAMILIES: tuple[DistributionFamily, ...] = (
    DistributionFamily(
        name="Normal",
        parameters=(
            FamilyParameter(name="loc", constraint="real", rank=0),
            FamilyParameter(name="scale", constraint="positive", rank=0),
        ),
        support="real",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "bugs": "dnorm",
            "church": "gaussian",
            "edward2": "Normal",
            "gen": "normal",
            "jags": "dnorm",
            "numpyro": "Normal",
            "pymc": "Normal",
            "pyro": "Normal",
            "stan": "normal",
            "turing": "Normal",
            "webppl": "Gaussian",
        },
        chain_messages=GaussianMessages(
            location="loc",
            spreads=(GaussianSpread(parameter="scale", form="scale"),),
        ),
    ),
    DistributionFamily(
        name="LogitNormal",
        parameters=(
            FamilyParameter(name="loc", constraint="real", rank=0),
            FamilyParameter(name="scale", constraint="positive", rank=0),
        ),
        support="unit_interval",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "edward2": "LogitNormal",
            "numpyro": "LogitNormal",
            "pymc": "LogitNormal",
            "pyro": "LogitNormal",
            "stan": "logit_normal",
        },
    ),
    DistributionFamily(
        name="Beta",
        parameters=(
            FamilyParameter(name="concentration1", constraint="positive", rank=0),
            FamilyParameter(name="concentration0", constraint="positive", rank=0),
        ),
        support="unit_interval",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "bugs": "dbeta",
            "church": "beta",
            "edward2": "Beta",
            "gen": "beta",
            "jags": "dbeta",
            "numpyro": "Beta",
            "pymc": "Beta",
            "pyro": "Beta",
            "stan": "beta",
            "turing": "Beta",
            "webppl": "Beta",
        },
    ),
    DistributionFamily(
        name="TruncatedNormal",
        parameters=(
            FamilyParameter(name="loc", constraint="real", rank=0),
            FamilyParameter(name="scale", constraint="positive", rank=0),
            FamilyParameter(name="low", constraint="extended_real", rank=0),
            FamilyParameter(name="high", constraint="extended_real", rank=0),
        ),
        support="real",
        element=REAL,
        event_rank=0,
        conditions=("increasing_endpoints",),
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "bugs": "dnorm",
            "edward2": "TruncatedNormal",
            "gen": "truncated_normal",
            "jags": "dnorm",
            "numpyro": "TruncatedNormal",
            "pymc": "TruncatedNormal",
            "pyro": "TruncatedNormal",
            "stan": "normal",
            "turing": "truncated",
        },
    ),
    DistributionFamily(
        name="Multinomial",
        parameters=(
            FamilyParameter(
                name="total_count", constraint="nonnegative_integer", rank=0
            ),
            FamilyParameter(
                name="probs", constraint="simplex", rank=1, event_dims=(0,)
            ),
            FamilyParameter(
                name="logits", constraint="category_logits", rank=1, event_dims=(0,)
            ),
        ),
        support="nonnegative_integer",
        element=INT,
        event_rank=1,
        event_sources=("probs", "logits"),
        discrete=True,
        reparameterizable=False,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="DirichletMultinomial",
        parameters=(
            FamilyParameter(
                name="total_count", constraint="nonnegative_integer", rank=0
            ),
            FamilyParameter(
                name="concentration", constraint="positive", rank=1, event_dims=(0,)
            ),
        ),
        support="nonnegative_integer",
        element=INT,
        event_rank=1,
        event_sources=("concentration",),
        discrete=True,
        reparameterizable=False,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="Dirichlet",
        parameters=(
            FamilyParameter(
                name="concentration", constraint="positive", rank=1, event_dims=(0,)
            ),
        ),
        support="simplex",
        element=REAL,
        event_rank=1,
        event_sources=("concentration",),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "bugs": "ddirch",
            "church": "dirichlet",
            "edward2": "Dirichlet",
            "gen": "dirichlet",
            "jags": "ddirich",
            "numpyro": "Dirichlet",
            "pymc": "Dirichlet",
            "pyro": "Dirichlet",
            "stan": "dirichlet",
            "turing": "Dirichlet",
            "webppl": "Dirichlet",
        },
    ),
    DistributionFamily(
        name="Cauchy",
        parameters=(
            FamilyParameter(name="loc", constraint="real", rank=0),
            FamilyParameter(name="scale", constraint="positive", rank=0),
        ),
        support="real",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "bugs": "dt",
            "church": "cauchy",
            "edward2": "Cauchy",
            "gen": "cauchy",
            "jags": "dt",
            "numpyro": "Cauchy",
            "pymc": "Cauchy",
            "pyro": "Cauchy",
            "stan": "cauchy",
            "turing": "Cauchy",
            "webppl": "Cauchy",
        },
    ),
    DistributionFamily(
        name="HurdleGamma",
        atom_locations=(0.0,),
        parameters=(
            FamilyParameter(name="zero_prob", constraint="unit_interval", rank=0),
            FamilyParameter(name="concentration", constraint="positive", rank=0),
            FamilyParameter(name="rate", constraint="positive", rank=0),
        ),
        support="nonnegative",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=False,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="HurdleLogNormal",
        atom_locations=(0.0,),
        parameters=(
            FamilyParameter(name="zero_prob", constraint="unit_interval", rank=0),
            FamilyParameter(name="loc", constraint="real", rank=0),
            FamilyParameter(name="scale", constraint="positive", rank=0),
        ),
        support="nonnegative",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=False,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="ExGaussian",
        parameters=(
            FamilyParameter(name="loc", constraint="real", rank=0),
            FamilyParameter(name="scale", constraint="positive", rank=0),
            FamilyParameter(name="rate", constraint="positive", rank=0),
        ),
        support="real",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="InverseGaussian",
        parameters=(
            FamilyParameter(name="mu", constraint="positive", rank=0),
            FamilyParameter(name="shape", constraint="positive", rank=0),
        ),
        support="positive",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="BernsteinHazard",
        parameters=(
            FamilyParameter(
                name="breaks", constraint="real", rank=1, scalar_broadcast=False
            ),
            FamilyParameter(
                name="controls", constraint="positive", rank=2, scalar_broadcast=False
            ),
            FamilyParameter(name="rate", constraint="positive", rank=0),
            FamilyParameter(name="log_rate", constraint="real", rank=0),
        ),
        shape_signature=FamilyShapeSignature(
            telescope=(
                IndexBinder(name="segments", sort=NAT),
                IndexBinder(name="controls", sort=NAT),
            ),
            parameter_shapes=(
                ("breaks", (shift_index(IndexVariable(name="segments", sort=NAT), 1),)),
                (
                    "controls",
                    (
                        IndexVariable(name="segments", sort=NAT),
                        IndexVariable(name="controls", sort=NAT),
                    ),
                ),
                ("rate", ()),
                ("log_rate", ()),
            ),
            event_shape=(),
        ),
        support="nonnegative",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="COMPoisson",
        parameters=(
            FamilyParameter(name="rate", constraint="nonnegative", rank=0),
            FamilyParameter(name="dispersion", constraint="positive", rank=0),
            FamilyParameter(name="log_rate", constraint="real", rank=0),
        ),
        support="nonnegative_integer",
        element=INT,
        event_rank=0,
        event_sources=(),
        discrete=True,
        reparameterizable=False,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="Wiener",
        parameters=(
            FamilyParameter(name="boundary", constraint="positive", rank=0),
            FamilyParameter(name="ndt", constraint="nonnegative", rank=0),
            FamilyParameter(name="bias", constraint="unit_interval_open", rank=0),
            FamilyParameter(name="drift", constraint="real", rank=0),
        ),
        support="dependent",
        enclosing_support="real",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=False,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="DiscreteWeibull",
        parameters=(
            FamilyParameter(name="probs", constraint="unit_interval_half_open", rank=0),
            FamilyParameter(name="concentration", constraint="positive", rank=0),
        ),
        support="nonnegative_integer",
        element=INT,
        event_rank=0,
        event_sources=(),
        discrete=True,
        reparameterizable=False,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="ZeroInflatedAsymmetricLaplace",
        atom_locations=(0.0,),
        parameters=(
            FamilyParameter(name="zero_prob", constraint="unit_interval", rank=0),
            FamilyParameter(name="loc", constraint="real", rank=0),
            FamilyParameter(name="scale", constraint="positive", rank=0),
            FamilyParameter(name="quantile", constraint="unit_interval_open", rank=0),
        ),
        support="real",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=False,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="AsymmetricLaplace",
        parameters=(
            FamilyParameter(name="loc", constraint="real", rank=0),
            FamilyParameter(name="scale", constraint="positive", rank=0),
            FamilyParameter(name="quantile", constraint="unit_interval_open", rank=0),
        ),
        support="real",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="Laplace",
        parameters=(
            FamilyParameter(name="loc", constraint="real", rank=0),
            FamilyParameter(name="scale", constraint="positive", rank=0),
        ),
        support="real",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "bugs": "ddexp",
            "edward2": "Laplace",
            "gen": "laplace",
            "jags": "ddexp",
            "numpyro": "Laplace",
            "pymc": "Laplace",
            "pyro": "Laplace",
            "stan": "double_exponential",
            "turing": "Laplace",
            "webppl": "Laplace",
        },
    ),
    DistributionFamily(
        name="GroupLaplace",
        parameters=(
            FamilyParameter(name="loc", constraint="real", rank=1, event_dims=(0,)),
            FamilyParameter(name="scale", constraint="positive", rank=0),
        ),
        support="real",
        element=REAL,
        event_rank=1,
        event_sources=("loc",),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="GaussianMarkov",
        parameters=(
            FamilyParameter(
                name="loc",
                constraint="real",
                rank=1,
                scalar_broadcast=True,
            ),
            FamilyParameter(
                name="rows",
                constraint="nonnegative_integer",
                rank=1,
                scalar_broadcast=False,
            ),
            FamilyParameter(
                name="cols",
                constraint="nonnegative_integer",
                rank=1,
                scalar_broadcast=False,
            ),
            FamilyParameter(
                name="values",
                constraint="real",
                rank=1,
                scalar_broadcast=False,
            ),
            FamilyParameter(
                name="null_space",
                constraint="real",
                rank=2,
                scalar_broadcast=False,
            ),
            FamilyParameter(
                name="constraint_matrix",
                constraint="real",
                rank=2,
                scalar_broadcast=False,
            ),
            FamilyParameter(
                name="constraint_value",
                constraint="real",
                rank=1,
                scalar_broadcast=False,
            ),
        ),
        shape_signature=_named_axes(
            (
                ("loc", ("dim",)),
                ("rows", ("entries",)),
                ("cols", ("entries",)),
                ("values", ("entries",)),
                ("null_space", ("dim", "null")),
                ("constraint_matrix", ("k", "dim")),
                ("constraint_value", ("k",)),
            ),
            event=("dim",),
        ),
        support="real",
        element=REAL,
        event_rank=1,
        event_sources=("loc",),
        discrete=False,
        reparameterizable=False,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="ArmaSeries",
        parameters=(
            FamilyParameter(
                name="loc",
                constraint="real",
                rank=1,
                event_dims=(0,),
                scalar_broadcast=True,
            ),
            FamilyParameter(name="scale", constraint="positive", rank=0),
            FamilyParameter(
                name="ar",
                constraint="real",
                rank=1,
                event_dims=(None,),
                scalar_broadcast=False,
            ),
            FamilyParameter(
                name="ma",
                constraint="real",
                rank=1,
                event_dims=(None,),
                scalar_broadcast=False,
            ),
            FamilyParameter(name="white", constraint="nonnegative", rank=0),
            FamilyParameter(
                name="observed",
                constraint="boolean",
                rank=1,
                event_dims=(0,),
                scalar_broadcast=False,
            ),
            FamilyParameter(
                name="first",
                constraint="boolean",
                rank=1,
                event_dims=(0,),
                scalar_broadcast=False,
            ),
            FamilyParameter(name="df", constraint="positive", rank=0),
        ),
        support="real",
        element=REAL,
        event_rank=1,
        event_sources=("loc",),
        discrete=False,
        reparameterizable=False,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="CovarianceSeries",
        parameters=(
            FamilyParameter(
                name="loc",
                constraint="real",
                rank=1,
                event_dims=(0,),
                scalar_broadcast=True,
            ),
            FamilyParameter(
                name="covariance",
                constraint="positive_definite",
                rank=2,
                event_dims=(0, 0),
                scalar_broadcast=False,
            ),
            FamilyParameter(
                name="observed",
                constraint="boolean",
                rank=1,
                event_dims=(0,),
                scalar_broadcast=False,
            ),
            FamilyParameter(
                name="first",
                constraint="boolean",
                rank=1,
                event_dims=(0,),
                scalar_broadcast=False,
            ),
            FamilyParameter(name="df", constraint="positive", rank=0),
        ),
        support="real",
        element=REAL,
        event_rank=1,
        event_sources=("loc",),
        discrete=False,
        reparameterizable=False,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="SarSeries",
        parameters=(
            FamilyParameter(
                name="loc",
                constraint="real",
                rank=1,
                scalar_broadcast=True,
            ),
            FamilyParameter(name="rho", constraint="real", rank=0),
            FamilyParameter(name="scale", constraint="positive", rank=0),
            FamilyParameter(
                name="rows",
                constraint="nonnegative_integer",
                rank=1,
                scalar_broadcast=False,
            ),
            FamilyParameter(
                name="cols",
                constraint="nonnegative_integer",
                rank=1,
                scalar_broadcast=False,
            ),
            FamilyParameter(
                name="values",
                constraint="real",
                rank=1,
                scalar_broadcast=False,
            ),
            FamilyParameter(
                name="observed",
                constraint="boolean",
                rank=1,
                scalar_broadcast=False,
            ),
            FamilyParameter(name="df", constraint="positive", rank=0),
        ),
        shape_signature=_named_axes(
            (
                ("loc", ("dim",)),
                ("rho", ()),
                ("scale", ()),
                ("rows", ("entries",)),
                ("cols", ("entries",)),
                ("values", ("entries",)),
                ("observed", ("dim",)),
                ("df", ()),
            ),
            event=("dim",),
        ),
        support="real",
        element=REAL,
        event_rank=1,
        event_sources=("loc",),
        discrete=False,
        reparameterizable=False,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="Gumbel",
        parameters=(
            FamilyParameter(name="loc", constraint="real", rank=0),
            FamilyParameter(name="scale", constraint="positive", rank=0),
        ),
        support="real",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "edward2": "Gumbel",
            "numpyro": "Gumbel",
            "pymc": "Gumbel",
            "pyro": "Gumbel",
            "stan": "gumbel",
            "turing": "Gumbel",
        },
    ),
    DistributionFamily(
        name="LogNormal",
        parameters=(
            FamilyParameter(name="loc", constraint="real", rank=0),
            FamilyParameter(name="scale", constraint="positive", rank=0),
        ),
        support="positive",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "bugs": "dlnorm",
            "church": "lognormal",
            "edward2": "LogNormal",
            "gen": "lognormal",
            "jags": "dlnorm",
            "numpyro": "LogNormal",
            "pymc": "LogNormal",
            "pyro": "LogNormal",
            "stan": "lognormal",
            "turing": "LogNormal",
            "webppl": "LogNormal",
        },
    ),
    DistributionFamily(
        name="StudentT",
        parameters=(
            FamilyParameter(name="df", constraint="positive", rank=0),
            FamilyParameter(name="loc", constraint="real", rank=0),
            FamilyParameter(name="scale", constraint="positive", rank=0),
        ),
        support="real",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "bugs": "dt",
            "church": "student-t",
            "edward2": "StudentT",
            "jags": "dt",
            "numpyro": "StudentT",
            "pymc": "StudentT",
            "pyro": "StudentT",
            "stan": "student_t",
            "turing": "TDist",
            "webppl": "StudentT",
        },
    ),
    DistributionFamily(
        name="Exponential",
        parameters=(FamilyParameter(name="rate", constraint="positive", rank=0),),
        support="nonnegative",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "bugs": "dexp",
            "church": "exponential",
            "edward2": "Exponential",
            "gen": "exponential",
            "jags": "dexp",
            "numpyro": "Exponential",
            "pymc": "Exponential",
            "pyro": "Exponential",
            "stan": "exponential",
            "turing": "Exponential",
            "webppl": "Exponential",
        },
    ),
    DistributionFamily(
        name="Gamma",
        parameters=(
            FamilyParameter(name="concentration", constraint="positive", rank=0),
            FamilyParameter(name="rate", constraint="positive", rank=0),
        ),
        support="positive",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "bugs": "dgamma",
            "church": "gamma",
            "edward2": "Gamma",
            "gen": "gamma",
            "jags": "dgamma",
            "numpyro": "Gamma",
            "pymc": "Gamma",
            "pyro": "Gamma",
            "stan": "gamma",
            "turing": "Gamma",
            "webppl": "Gamma",
        },
    ),
    DistributionFamily(
        name="LogGamma",
        parameters=(
            FamilyParameter(name="concentration", constraint="positive", rank=0),
            FamilyParameter(name="rate", constraint="positive", rank=0),
        ),
        support="real",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "numpyro": "LogGamma",
            "pyro": "LogGamma",
            "stan": "log_gamma",
        },
    ),
    DistributionFamily(
        name="LogitBeta",
        parameters=(
            FamilyParameter(name="concentration1", constraint="positive", rank=0),
            FamilyParameter(name="concentration0", constraint="positive", rank=0),
        ),
        support="real",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "numpyro": "LogitBeta",
            "pyro": "LogitBeta",
            "stan": "logit_beta",
        },
    ),
    DistributionFamily(
        name="Chi2",
        parameters=(FamilyParameter(name="df", constraint="positive", rank=0),),
        support="nonnegative",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "bugs": "dchisqr",
            "edward2": "Chi2",
            "jags": "dchisqr",
            "numpyro": "Chi2",
            "pymc": "ChiSquared",
            "pyro": "Chi2",
            "stan": "chi_square",
            "turing": "Chisq",
        },
    ),
    DistributionFamily(
        name="HalfCauchy",
        parameters=(FamilyParameter(name="scale", constraint="positive", rank=0),),
        support="nonnegative",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "bugs": "dt",
            "church": "cauchy",
            "edward2": "HalfCauchy",
            "gen": "half_cauchy",
            "jags": "dt",
            "numpyro": "HalfCauchy",
            "pymc": "HalfCauchy",
            "pyro": "HalfCauchy",
            "stan": "cauchy",
            "turing": "truncated",
            "webppl": "HalfCauchy",
        },
    ),
    DistributionFamily(
        name="HalfNormal",
        parameters=(FamilyParameter(name="scale", constraint="positive", rank=0),),
        support="nonnegative",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "bugs": "dnorm",
            "church": "gaussian",
            "edward2": "HalfNormal",
            "gen": "half_normal",
            "jags": "dnorm",
            "numpyro": "HalfNormal",
            "pymc": "HalfNormal",
            "pyro": "HalfNormal",
            "stan": "normal",
            "turing": "truncated",
            "webppl": "HalfNormal",
        },
    ),
    DistributionFamily(
        name="InverseGamma",
        parameters=(
            FamilyParameter(name="concentration", constraint="positive", rank=0),
            FamilyParameter(name="rate", constraint="positive", rank=0),
        ),
        support="positive",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "edward2": "InverseGamma",
            "numpyro": "InverseGamma",
            "pymc": "InverseGamma",
            "pyro": "InverseGamma",
            "stan": "inv_gamma",
            "turing": "InverseGamma",
        },
    ),
    DistributionFamily(
        name="Weibull",
        parameters=(
            FamilyParameter(name="scale", constraint="positive", rank=0),
            FamilyParameter(name="concentration", constraint="positive", rank=0),
        ),
        support="positive",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "bugs": "dweib",
            "church": "weibull",
            "edward2": "Weibull",
            "gen": "weibull",
            "jags": "dweib",
            "numpyro": "Weibull",
            "pymc": "Weibull",
            "pyro": "Weibull",
            "stan": "weibull",
            "turing": "Weibull",
            "webppl": "Weibull",
        },
    ),
    DistributionFamily(
        name="SkewNormal",
        parameters=(
            FamilyParameter(name="loc", constraint="real", rank=0),
            FamilyParameter(name="scale", constraint="positive", rank=0),
            FamilyParameter(name="skewness", constraint="real", rank=0),
        ),
        support="real",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="ShiftedLogNormal",
        parameters=(
            FamilyParameter(name="loc", constraint="real", rank=0),
            FamilyParameter(name="scale", constraint="positive", rank=0),
            FamilyParameter(name="shift", constraint="nonnegative", rank=0),
        ),
        support="dependent",
        enclosing_support="real",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="Frechet",
        parameters=(
            FamilyParameter(name="scale", constraint="positive", rank=0),
            FamilyParameter(name="concentration", constraint="positive", rank=0),
        ),
        support="positive",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="GeneralizedExtremeValue",
        parameters=(
            FamilyParameter(name="loc", constraint="real", rank=0),
            FamilyParameter(name="scale", constraint="positive", rank=0),
            FamilyParameter(name="concentration", constraint="real", rank=0),
        ),
        support="dependent",
        enclosing_support="real",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="GeneralizedPareto",
        parameters=(
            FamilyParameter(name="loc", constraint="real", rank=0),
            FamilyParameter(name="scale", constraint="positive", rank=0),
            FamilyParameter(name="concentration", constraint="real", rank=0),
        ),
        support="dependent",
        enclosing_support="real",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="Pareto",
        parameters=(
            FamilyParameter(name="scale", constraint="positive", rank=0),
            FamilyParameter(name="alpha", constraint="positive", rank=0),
        ),
        support="dependent",
        enclosing_support="positive",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "bugs": "dpar",
            "church": "pareto",
            "edward2": "Pareto",
            "jags": "dpar",
            "numpyro": "Pareto",
            "pymc": "Pareto",
            "pyro": "Pareto",
            "stan": "pareto",
            "turing": "Pareto",
        },
    ),
    DistributionFamily(
        name="Kumaraswamy",
        parameters=(
            FamilyParameter(name="concentration1", constraint="positive", rank=0),
            FamilyParameter(name="concentration0", constraint="positive", rank=0),
        ),
        support="unit_interval",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "edward2": "Kumaraswamy",
            "gen": "kumaraswamy",
            "numpyro": "Kumaraswamy",
            "pymc": "Kumaraswamy",
            "pyro": "Kumaraswamy",
            "stan": "kumaraswamy",
            "turing": "Kumaraswamy",
            "webppl": "Kumaraswamy",
        },
    ),
    DistributionFamily(
        name="ContinuousBernoulli",
        parameters=(
            FamilyParameter(name="probs", constraint="unit_interval_open", rank=0),
            FamilyParameter(name="logits", constraint="real", rank=0),
        ),
        support="unit_interval",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "edward2": "ContinuousBernoulli",
            "gen": "continuous_bernoulli",
            "numpyro": "ContinuousBernoulli",
            "pymc": "ContinuousBernoulli",
            "pyro": "ContinuousBernoulli",
            "stan": "continuous_bernoulli",
            "turing": "ContinuousBernoulli",
            "webppl": "ContinuousBernoulli",
        },
    ),
    DistributionFamily(
        name="FisherSnedecor",
        parameters=(
            FamilyParameter(name="df1", constraint="positive", rank=0),
            FamilyParameter(name="df2", constraint="positive", rank=0),
        ),
        support="positive",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "jags": "df",
            "numpyro": "FisherSnedecor",
            "pyro": "FisherSnedecor",
            "turing": "FDist",
        },
    ),
    DistributionFamily(
        name="Uniform",
        parameters=(
            FamilyParameter(name="low", constraint="real", rank=0),
            FamilyParameter(name="high", constraint="real", rank=0),
        ),
        support="dependent",
        enclosing_support="real",
        element=REAL,
        event_rank=0,
        conditions=("increasing_endpoints",),
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "bugs": "dunif",
            "church": "uniform",
            "edward2": "Uniform",
            "gen": "uniform",
            "jags": "dunif",
            "numpyro": "Uniform",
            "pymc": "Uniform",
            "pyro": "Uniform",
            "stan": "uniform",
            "turing": "Uniform",
            "webppl": "Uniform",
        },
    ),
    DistributionFamily(
        name="MultivariateNormal",
        parameters=(
            FamilyParameter(name="loc", constraint="real", rank=1, event_dims=(0,)),
            FamilyParameter(
                name="covariance_matrix",
                constraint="positive_definite",
                rank=2,
                event_dims=(0, 0),
            ),
            FamilyParameter(
                name="precision_matrix",
                constraint="positive_definite",
                rank=2,
                event_dims=(0, 0),
            ),
            FamilyParameter(
                name="scale_tril",
                constraint="lower_cholesky",
                rank=2,
                event_dims=(0, 0),
            ),
        ),
        support="real",
        element=REAL,
        event_rank=1,
        event_sources=("loc",),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "bugs": "dmnorm",
            "church": "multivariate-gaussian",
            "edward2": "MultivariateNormalFullCovariance",
            "gen": "mvnormal",
            "jags": "dmnorm",
            "numpyro": "MultivariateNormal",
            "pymc": "MvNormal",
            "pyro": "MultivariateNormal",
            "stan": "multi_normal",
            "turing": "MvNormal",
            "webppl": "MultivariateGaussian",
        },
        chain_messages=GaussianMessages(
            location="loc",
            spreads=(
                GaussianSpread(parameter="covariance_matrix", form="covariance"),
                GaussianSpread(parameter="precision_matrix", form="precision"),
                GaussianSpread(parameter="scale_tril", form="scale_tril"),
            ),
        ),
    ),
    DistributionFamily(
        name="MultivariateStudentT",
        parameters=(
            FamilyParameter(name="df", constraint="positive", rank=0),
            FamilyParameter(name="loc", constraint="real", rank=1, event_dims=(0,)),
            FamilyParameter(
                name="covariance_matrix",
                constraint="positive_definite",
                rank=2,
                event_dims=(0, 0),
            ),
            FamilyParameter(
                name="precision_matrix",
                constraint="positive_definite",
                rank=2,
                event_dims=(0, 0),
            ),
            FamilyParameter(
                name="scale_tril",
                constraint="lower_cholesky",
                rank=2,
                event_dims=(0, 0),
            ),
        ),
        support="real",
        element=REAL,
        event_rank=1,
        event_sources=("loc",),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="LowRankMVN",
        parameters=(
            FamilyParameter(name="loc", constraint="real", rank=1, event_dims=(0,)),
            FamilyParameter(
                name="cov_factor", constraint="real", rank=2, event_dims=(0, None)
            ),
            FamilyParameter(
                name="cov_diag", constraint="nonnegative", rank=1, event_dims=(0,)
            ),
        ),
        support="real",
        element=REAL,
        event_rank=1,
        conditions=("low_rank_covariance",),
        event_sources=("loc",),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "numpyro": "LowRankMultivariateNormal",
            "pyro": "LowRankMultivariateNormal",
        },
    ),
    DistributionFamily(
        name="RelaxedBernoulli",
        parameters=(
            FamilyParameter(name="temperature", constraint="positive", rank=0),
            FamilyParameter(name="probs", constraint="unit_interval_open", rank=0),
            FamilyParameter(name="logits", constraint="real", rank=0),
        ),
        support="unit_interval",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "edward2": "RelaxedBernoulli",
            "numpyro": "RelaxedBernoulli",
            "pyro": "RelaxedBernoulli",
        },
    ),
    DistributionFamily(
        name="RelaxedOneHotCategorical",
        parameters=(
            FamilyParameter(name="temperature", constraint="positive", rank=0),
            FamilyParameter(
                name="probs", constraint="simplex_open", rank=1, event_dims=(0,)
            ),
            FamilyParameter(name="logits", constraint="real", rank=1, event_dims=(0,)),
        ),
        support="simplex",
        element=REAL,
        event_rank=1,
        event_sources=("probs", "logits"),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "edward2": "RelaxedOneHotCategorical",
            "pyro": "RelaxedOneHotCategorical",
        },
    ),
    DistributionFamily(
        name="Wishart",
        parameters=(
            FamilyParameter(name="df", constraint="positive", rank=0),
            FamilyParameter(
                name="covariance_matrix",
                constraint="positive_definite",
                rank=2,
                event_dims=(0, 0),
            ),
            FamilyParameter(
                name="precision_matrix",
                constraint="positive_definite",
                rank=2,
                event_dims=(0, 0),
            ),
            FamilyParameter(
                name="scale_tril",
                constraint="lower_cholesky",
                rank=2,
                event_dims=(0, 0),
            ),
        ),
        support="positive_definite",
        element=REAL,
        event_rank=2,
        event_sources=("covariance_matrix", "precision_matrix", "scale_tril"),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "bugs": "dwish",
            "jags": "dwish",
            "numpyro": "Wishart",
            "pymc": "Wishart",
            "pyro": "Wishart",
            "stan": "wishart",
            "turing": "Wishart",
        },
    ),
    DistributionFamily(
        name="ComplexNormal",
        parameters=(
            FamilyParameter(name="loc", constraint="complex", rank=1, event_dims=(0,)),
            FamilyParameter(
                name="covariance_matrix",
                constraint="hermitian_positive_definite",
                rank=2,
                event_dims=(0, 0),
            ),
            FamilyParameter(
                name="scale_tril",
                constraint="complex_lower_cholesky",
                rank=2,
                event_dims=(0, 0),
            ),
            FamilyParameter(
                name="pseudo_covariance",
                constraint="complex_symmetric",
                rank=2,
                event_dims=(0, 0),
            ),
        ),
        support="complex",
        element=COMPLEX,
        event_rank=1,
        event_sources=("loc",),
        discrete=False,
        reparameterizable=True,
        compositional=False,
    ),
    DistributionFamily(
        name="ComplexWishart",
        parameters=(
            FamilyParameter(name="df", constraint="positive", rank=0),
            FamilyParameter(
                name="covariance_matrix",
                constraint="hermitian_positive_definite",
                rank=2,
                event_dims=(0, 0),
            ),
            FamilyParameter(
                name="scale_tril",
                constraint="complex_lower_cholesky",
                rank=2,
                event_dims=(0, 0),
            ),
        ),
        support="hermitian_positive_definite",
        element=COMPLEX,
        event_rank=2,
        event_sources=("covariance_matrix", "scale_tril"),
        discrete=False,
        reparameterizable=True,
        compositional=False,
    ),
    DistributionFamily(
        name="InverseWishart",
        parameters=(
            FamilyParameter(name="df", constraint="positive", rank=0),
            FamilyParameter(
                name="scale_tril",
                constraint="lower_cholesky",
                rank=2,
                event_dims=(0, 0),
            ),
        ),
        support="positive_definite",
        element=REAL,
        event_rank=2,
        event_sources=("scale_tril",),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "numpyro": "InverseWishart",
            "pyro": "InverseWishart",
            "stan": "inv_wishart",
            "turing": "InverseWishart",
        },
    ),
    DistributionFamily(
        name="MatrixNormal",
        parameters=(
            FamilyParameter(name="loc", constraint="real", rank=2, event_dims=(0, 1)),
            FamilyParameter(
                name="row_covariance",
                constraint="positive_definite",
                rank=2,
                event_dims=(0, 0),
            ),
            FamilyParameter(
                name="col_covariance",
                constraint="positive_definite",
                rank=2,
                event_dims=(1, 1),
            ),
            FamilyParameter(
                name="row_scale_tril",
                constraint="lower_cholesky",
                rank=2,
                event_dims=(0, 0),
            ),
            FamilyParameter(
                name="col_scale_tril",
                constraint="lower_cholesky",
                rank=2,
                event_dims=(1, 1),
            ),
        ),
        support="real",
        element=REAL,
        event_rank=2,
        event_sources=("loc",),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "church": "matrix-normal",
            "edward2": "MatrixNormalLinearOperator",
            "gen": "matrix_normal",
            "numpyro": "MatrixNormal",
            "pymc": "MatrixNormal",
            "pyro": "MatrixNormal",
            "stan": "matrix_normal",
            "turing": "MatrixNormal",
            "webppl": "MatrixNormal",
        },
    ),
    DistributionFamily(
        name="GP",
        parameters=(
            FamilyParameter(name="length_scale", constraint="positive", rank=0),
            FamilyParameter(name="amplitude", constraint="positive", rank=0),
            FamilyParameter(
                name="inputs",
                constraint="real",
                rank=2,
                scalar_broadcast=False,
                unit_trailing_axis=True,
            ),
        ),
        shape_signature=FamilyShapeSignature(
            telescope=(
                IndexBinder(name="points", sort=NAT),
                IndexBinder(name="features", sort=NAT),
            ),
            parameter_shapes=(
                ("length_scale", ()),
                ("amplitude", ()),
                (
                    "inputs",
                    (
                        IndexVariable(name="points", sort=NAT),
                        IndexVariable(name="features", sort=NAT),
                    ),
                ),
            ),
            event_shape=(IndexVariable(name="points", sort=NAT),),
        ),
        support="real",
        element=REAL,
        event_rank=1,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=True,
        targets={
            "bugs": "dmnorm",
            "church": "multivariate-gaussian",
            "edward2": "MultivariateNormalFullCovariance",
            "gen": "mvnormal",
            "jags": "dmnorm",
            "numpyro": "MultivariateNormal",
            "pymc": "MvNormal",
            "pyro": "MultivariateNormal",
            "stan": "multi_normal",
            "turing": "MvNormal",
            "webppl": "MultivariateGaussian",
        },
    ),
    DistributionFamily(
        name="Horseshoe",
        parameters=(FamilyParameter(name="scale", constraint="positive", rank=0),),
        support="real",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="Bernoulli",
        parameters=(
            FamilyParameter(name="probs", constraint="unit_interval", rank=0),
            FamilyParameter(name="logits", constraint="real", rank=0),
        ),
        support="boolean",
        element=BOOL,
        event_rank=0,
        event_sources=(),
        discrete=True,
        reparameterizable=False,
        compositional=False,
        finite_support=(False, True),
        targets={
            "bugs": "dbern",
            "church": "flip",
            "edward2": "Bernoulli",
            "gen": "bernoulli",
            "jags": "dbern",
            "numpyro": "Bernoulli",
            "pymc": "Bernoulli",
            "pyro": "Bernoulli",
            "stan": "bernoulli",
            "turing": "Bernoulli",
            "webppl": "Bernoulli",
        },
    ),
    DistributionFamily(
        name="Categorical",
        parameters=(
            FamilyParameter(name="probs", constraint="simplex", rank=1),
            FamilyParameter(name="logits", constraint="category_logits", rank=1),
        ),
        support="dependent",
        enclosing_support="nonnegative_integer",
        element=INT,
        event_rank=0,
        event_sources=(),
        discrete=True,
        reparameterizable=False,
        compositional=False,
        targets={
            "bugs": "dcat",
            "church": "categorical",
            "edward2": "Categorical",
            "gen": "categorical",
            "jags": "dcat",
            "numpyro": "Categorical",
            "pymc": "Categorical",
            "pyro": "Categorical",
            "stan": "categorical",
            "turing": "Categorical",
            "webppl": "Categorical",
        },
        chain_messages=FiniteMessages(probabilities="probs", logits="logits"),
        class_count=("probs", "logits"),
    ),
    DistributionFamily(
        name="Poisson",
        parameters=(FamilyParameter(name="rate", constraint="nonnegative", rank=0),),
        support="nonnegative_integer",
        element=INT,
        event_rank=0,
        event_sources=(),
        discrete=True,
        reparameterizable=False,
        compositional=False,
        targets={
            "bugs": "dpois",
            "church": "poisson",
            "edward2": "Poisson",
            "gen": "poisson",
            "jags": "dpois",
            "numpyro": "Poisson",
            "pymc": "Poisson",
            "pyro": "Poisson",
            "stan": "poisson",
            "turing": "Poisson",
            "webppl": "Poisson",
        },
    ),
    DistributionFamily(
        name="NegativeBinomial",
        parameters=(
            FamilyParameter(name="total_count", constraint="nonnegative", rank=0),
            FamilyParameter(name="probs", constraint="unit_interval_half_open", rank=0),
            FamilyParameter(name="logits", constraint="real", rank=0),
        ),
        support="nonnegative_integer",
        element=INT,
        event_rank=0,
        event_sources=(),
        discrete=True,
        reparameterizable=False,
        compositional=False,
        targets={
            "bugs": "dnegbin",
            "church": "negative-binomial",
            "edward2": "NegativeBinomial",
            "gen": "neg_binom",
            "jags": "dnegbin",
            "numpyro": "NegativeBinomial2",
            "pymc": "NegativeBinomial",
            "pyro": "NegativeBinomial",
            "stan": "neg_binomial_2",
            "turing": "NegativeBinomial",
            "webppl": "NegativeBinomial",
        },
    ),
    DistributionFamily(
        name="Geometric",
        parameters=(
            FamilyParameter(name="probs", constraint="unit_interval_open_left", rank=0),
            FamilyParameter(name="logits", constraint="real", rank=0),
        ),
        support="nonnegative_integer",
        element=INT,
        event_rank=0,
        event_sources=(),
        discrete=True,
        reparameterizable=False,
        compositional=False,
        targets={
            "church": "geometric",
            "edward2": "Geometric",
            "gen": "geometric",
            "numpyro": "Geometric",
            "pymc": "Geometric",
            "pyro": "Geometric",
            "turing": "Geometric",
        },
    ),
    DistributionFamily(
        name="Binomial",
        parameters=(
            FamilyParameter(
                name="total_count", constraint="nonnegative_integer", rank=0
            ),
            FamilyParameter(name="probs", constraint="unit_interval", rank=0),
            FamilyParameter(name="logits", constraint="real", rank=0),
        ),
        support="dependent",
        enclosing_support="nonnegative_integer",
        element=INT,
        event_rank=0,
        event_sources=(),
        discrete=True,
        reparameterizable=False,
        compositional=False,
        targets={
            "bugs": "dbin",
            "edward2": "Binomial",
            "jags": "dbin",
            "numpyro": "Binomial",
            "pymc": "Binomial",
            "pyro": "Binomial",
            "stan": "binomial",
            "turing": "Binomial",
            "webppl": "Binomial",
        },
    ),
    DistributionFamily(
        name="VonMises",
        parameters=(
            FamilyParameter(name="loc", constraint="real", rank=0),
            FamilyParameter(name="concentration", constraint="nonnegative", rank=0),
        ),
        support="real",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=False,
        compositional=False,
        targets={
            "edward2": "VonMises",
            "numpyro": "VonMises",
            "pymc": "VonMises",
            "pyro": "VonMises",
            "stan": "von_mises",
            "turing": "VonMises",
        },
    ),
    DistributionFamily(
        name="AdditiveLogRatioNormal",
        parameters=(
            FamilyParameter(name="loc", constraint="real", rank=1),
            FamilyParameter(
                name="scale_tril",
                constraint="lower_cholesky",
                rank=2,
            ),
            FamilyParameter(name="reference", constraint="nonnegative_integer", rank=0),
        ),
        support="simplex",
        element=REAL,
        event_rank=1,
        event_sources=("loc",),
        shape_signature=FamilyShapeSignature(
            telescope=(IndexBinder(name="coordinate", sort=NAT),),
            parameter_shapes=(
                ("loc", (IndexVariable(name="coordinate", sort=NAT),)),
                (
                    "scale_tril",
                    (
                        IndexVariable(name="coordinate", sort=NAT),
                        IndexVariable(name="coordinate", sort=NAT),
                    ),
                ),
                ("reference", ()),
            ),
            event_shape=(shift_index(IndexVariable(name="coordinate", sort=NAT), 1),),
        ),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="LogisticNormal",
        parameters=(
            FamilyParameter(name="loc", constraint="real", rank=0),
            FamilyParameter(name="scale", constraint="positive", rank=0),
        ),
        support="simplex",
        element=REAL,
        event_rank=1,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "numpyro": "LogisticNormal",
            "pyro": "LogisticNormal",
            "webppl": "LogisticNormal",
        },
    ),
    DistributionFamily(
        name="OneHotCategorical",
        parameters=(
            FamilyParameter(
                name="probs", constraint="simplex", rank=1, event_dims=(0,)
            ),
            FamilyParameter(
                name="logits", constraint="category_logits", rank=1, event_dims=(0,)
            ),
        ),
        support="one_hot",
        element=INT,
        event_rank=1,
        event_sources=("probs", "logits"),
        discrete=True,
        reparameterizable=False,
        compositional=False,
        targets={
            "edward2": "OneHotCategorical",
            "numpyro": "OneHotCategorical",
            "pyro": "OneHotCategorical",
        },
    ),
    DistributionFamily(
        name="LKJCholesky",
        parameters=(
            FamilyParameter(name="concentration", constraint="positive", rank=0),
        ),
        support="corr_cholesky",
        element=REAL,
        event_rank=2,
        event_sources=(),
        discrete=False,
        reparameterizable=False,
        compositional=False,
        targets={
            "edward2": "CholeskyLKJ",
            "gen": "lkj_cholesky",
            "numpyro": "LKJCholesky",
            "pymc": "LKJCholesky",
            "pyro": "LKJCorrCholesky",
            "stan": "lkj_corr_cholesky",
            "turing": "LKJCholesky",
            "webppl": "LKJCholesky",
        },
    ),
    DistributionFamily(
        name="Mixture",
        measure=True,
        mass_parameter="weights",
        parameters=(
            FamilyParameter(name="weights", constraint="nonnegative", rank=1),
            FamilyParameter(name="component", constraint="sampleable", rank=1),
        ),
        shape_signature=_named_axes(
            (("weights", ("components",)), ("component", ("components",)))
        ),
        support="dependent",
        enclosing_support="real",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=False,
        compositional=True,
        targets={
            "edward2": "MixtureSameFamily",
            "jags": "dpois",
            "numpyro": "MixtureSameFamily",
            "pymc": "Mixture",
            "pyro": "MixtureSameFamily",
            "turing": "MixtureModel",
            "webppl": "Mixture",
        },
    ),
    DistributionFamily(
        name="MixtureNormal",
        measure=True,
        mass_parameter="weights",
        parameters=(
            FamilyParameter(name="weights", constraint="nonnegative", rank=1),
            FamilyParameter(name="loc", constraint="real", rank=1),
            FamilyParameter(name="scale", constraint="positive", rank=1),
        ),
        shape_signature=_named_axes(
            (
                ("weights", ("components",)),
                ("loc", ("components",)),
                ("scale", ("components",)),
            )
        ),
        support="real",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=False,
        compositional=False,
        targets={
            "edward2": "MixtureSameFamily",
            "gen": "HomogeneousMixture",
            "numpyro": "MixtureSameFamily",
            "pymc": "NormalMixture",
            "pyro": "MixtureSameFamily",
            "stan": "log_mix",
            "turing": "MixtureModel",
            "webppl": "Mixture",
        },
    ),
    DistributionFamily(
        name="Independent",
        measure=True,
        parameters=(
            FamilyParameter(name="base", constraint="sampleable", rank=0),
            FamilyParameter(
                name="reinterpreted_batch_ndims",
                constraint="nonnegative_integer",
                rank=0,
            ),
        ),
        support="dependent",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=False,
        compositional=True,
        targets={
            "edward2": "Independent",
            "numpyro": "Independent",
            "pyro": "Independent",
        },
    ),
    DistributionFamily(
        name="Transformed",
        measure=True,
        parameters=(
            FamilyParameter(name="base", constraint="sampleable", rank=0),
            FamilyParameter(name="transforms", constraint="bijection", rank=0),
        ),
        support="dependent",
        enclosing_support="real",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=False,
        compositional=True,
        targets={
            "edward2": "TransformedDistribution",
            "numpyro": "TransformedDistribution",
            "pyro": "TransformedDistribution",
        },
    ),
    DistributionFamily(
        name="Truncated",
        parameters=(
            FamilyParameter(name="base", constraint="sampleable", rank=0),
            FamilyParameter(name="low", constraint="extended_real", rank=0),
            FamilyParameter(name="high", constraint="extended_real", rank=0),
        ),
        support="real",
        element=REAL,
        event_rank=0,
        conditions=("increasing_endpoints",),
        event_sources=(),
        discrete=False,
        reparameterizable=False,
        compositional=True,
        targets={
            "numpyro": "TruncatedDistribution",
            "pymc": "Truncated",
            "pyro": "TruncatedDistribution",
            "turing": "truncated",
        },
    ),
    DistributionFamily(
        name="ZeroInflatedNegativeBinomial",
        parameters=(
            FamilyParameter(name="zero_prob", constraint="unit_interval", rank=0),
            FamilyParameter(name="total_count", constraint="nonnegative", rank=0),
            FamilyParameter(name="probs", constraint="unit_interval_half_open", rank=0),
        ),
        support="nonnegative_integer",
        element=INT,
        event_rank=0,
        event_sources=(),
        discrete=True,
        reparameterizable=False,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="ZeroInflatedBinomial",
        parameters=(
            FamilyParameter(name="zero_prob", constraint="unit_interval", rank=0),
            FamilyParameter(
                name="total_count", constraint="nonnegative_integer", rank=0
            ),
            FamilyParameter(name="probs", constraint="unit_interval", rank=0),
        ),
        support="dependent",
        enclosing_support="nonnegative_integer",
        element=INT,
        event_rank=0,
        event_sources=(),
        discrete=True,
        reparameterizable=False,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="ZeroInflatedBetaBinomial",
        parameters=(
            FamilyParameter(name="zero_prob", constraint="unit_interval", rank=0),
            FamilyParameter(
                name="total_count", constraint="nonnegative_integer", rank=0
            ),
            FamilyParameter(name="concentration1", constraint="positive", rank=0),
            FamilyParameter(name="concentration0", constraint="positive", rank=0),
        ),
        support="dependent",
        enclosing_support="nonnegative_integer",
        element=INT,
        event_rank=0,
        event_sources=(),
        discrete=True,
        reparameterizable=False,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="HurdleNegativeBinomial",
        parameters=(
            FamilyParameter(name="zero_prob", constraint="unit_interval", rank=0),
            FamilyParameter(name="total_count", constraint="positive", rank=0),
            FamilyParameter(name="probs", constraint="unit_interval_half_open", rank=0),
        ),
        support="nonnegative_integer",
        element=INT,
        event_rank=0,
        event_sources=(),
        discrete=True,
        reparameterizable=False,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="ZeroInflatedPoisson",
        parameters=(
            FamilyParameter(name="zero_prob", constraint="unit_interval", rank=0),
            FamilyParameter(name="rate", constraint="nonnegative", rank=0),
        ),
        support="nonnegative_integer",
        element=INT,
        event_rank=0,
        event_sources=(),
        discrete=True,
        reparameterizable=False,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="HurdlePoisson",
        parameters=(
            FamilyParameter(name="zero_prob", constraint="unit_interval", rank=0),
            FamilyParameter(name="rate", constraint="nonnegative", rank=0),
        ),
        support="nonnegative_integer",
        element=INT,
        event_rank=0,
        event_sources=(),
        discrete=True,
        reparameterizable=False,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="ZeroOneInflatedBeta",
        atom_locations=(0.0, 1.0),
        parameters=(
            FamilyParameter(name="mu", constraint="unit_interval_open", rank=0),
            FamilyParameter(name="phi", constraint="positive", rank=0),
            FamilyParameter(name="zoi", constraint="unit_interval", rank=0),
            FamilyParameter(name="coi", constraint="unit_interval", rank=0),
        ),
        support="unit_interval",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=False,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="ExtendedBeta",
        atom_locations=(0.0, 1.0),
        parameters=(
            FamilyParameter(name="mu", constraint="unit_interval_open", rank=0),
            FamilyParameter(name="phi", constraint="positive", rank=0),
            FamilyParameter(name="kappa", constraint="nonnegative", rank=0),
        ),
        support="unit_interval",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="Restrict",
        measure=True,
        parameters=(
            FamilyParameter(name="base", constraint="sampleable", rank=0),
            FamilyParameter(name="low", constraint="extended_real", rank=0),
            FamilyParameter(name="high", constraint="extended_real", rank=0),
            FamilyParameter(name="lower_closed", constraint="boolean", rank=0),
            FamilyParameter(name="upper_closed", constraint="boolean", rank=0),
        ),
        support="dependent",
        element=REAL,
        event_rank=0,
        conditions=("nondecreasing_endpoints",),
        event_sources=(),
        discrete=False,
        reparameterizable=False,
        compositional=True,
        targets={},
    ),
    DistributionFamily(
        name="Normalize",
        parameters=(FamilyParameter(name="base", constraint="sampleable", rank=0),),
        support="dependent",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=False,
        compositional=True,
        targets={},
    ),
    DistributionFamily(
        name="PointMass",
        atom_locations=None,
        parameters=(FamilyParameter(name="value", constraint="numeric", rank=0),),
        support="dependent",
        enclosing_support="real",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=False,
        compositional=False,
        targets={},
    ),
    DistributionFamily(
        name="BetaBinomial",
        parameters=(
            FamilyParameter(
                name="total_count", constraint="nonnegative_integer", rank=0
            ),
            FamilyParameter(name="concentration1", constraint="positive", rank=0),
            FamilyParameter(name="concentration0", constraint="positive", rank=0),
        ),
        support="nonnegative_integer",
        element=INT,
        event_rank=0,
        event_sources=(),
        discrete=True,
        reparameterizable=False,
        compositional=False,
        targets={
            "bugs": "dbetabin",
            "edward2": "BetaBinomial",
            "gen": "beta_binomial",
            "jags": "dbetabin",
            "numpyro": "BetaBinomial",
            "pymc": "BetaBinomial",
            "pyro": "BetaBinomial",
            "stan": "beta_binomial",
            "turing": "BetaBinomial",
            "webppl": "BetaBinomial",
        },
    ),
    DistributionFamily(
        name="OrderedLogistic",
        parameters=(
            FamilyParameter(name="eta", constraint="real", rank=0),
            FamilyParameter(name="cutpoints", constraint="real", rank=1),
        ),
        support="nonnegative_integer",
        element=INT,
        event_rank=0,
        event_sources=(),
        discrete=True,
        reparameterizable=False,
        compositional=False,
        targets={
            "numpyro": "OrderedLogistic",
            "pymc": "OrderedLogistic",
            "pyro": "OrderedLogistic",
            "stan": "ordered_logistic",
        },
    ),
    DistributionFamily(
        name="OrderedProbit",
        parameters=(
            FamilyParameter(name="eta", constraint="real", rank=0),
            FamilyParameter(name="cutpoints", constraint="real", rank=1),
        ),
        support="nonnegative_integer",
        element=INT,
        event_rank=0,
        event_sources=(),
        discrete=True,
        reparameterizable=False,
        compositional=False,
        targets={
            "numpyro": "OrderedProbit",
            "pymc": "OrderedProbit",
            "pyro": "OrderedProbit",
            "stan": "ordered_probit",
        },
    ),
    DistributionFamily(
        name="Logistic",
        parameters=(
            FamilyParameter(name="loc", constraint="real", rank=0),
            FamilyParameter(name="scale", constraint="positive", rank=0),
        ),
        support="real",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "bugs": "dlogis",
            "edward2": "Logistic",
            "gen": "logistic",
            "jags": "dlogis",
            "numpyro": "Logistic",
            "pymc": "Logistic",
            "pyro": "Logistic",
            "stan": "logistic",
            "turing": "Logistic",
            "webppl": "Logistic",
        },
    ),
    DistributionFamily(
        name="HalfStudentT",
        parameters=(
            FamilyParameter(name="df", constraint="positive", rank=0),
            FamilyParameter(name="scale", constraint="positive", rank=0),
        ),
        support="nonnegative",
        element=REAL,
        event_rank=0,
        event_sources=(),
        discrete=False,
        reparameterizable=True,
        compositional=False,
        targets={
            "bugs": "dt",
            "edward2": "HalfStudentT",
            "gen": "half_student_t",
            "jags": "dt",
            "numpyro": "HalfStudentT",
            "pymc": "HalfStudentT",
            "pyro": "HalfStudentT",
            "stan": "student_t",
            "turing": "HalfStudentT",
            "webppl": "HalfStudentT",
        },
    ),
)

FAMILIES: Mapping[str, DistributionFamily] = MappingProxyType(
    {item.name: item for item in _FAMILIES}
)
"""Every family by source name.

The mapping is closed: a name absent here is not a distribution family, and
no backend may invent one.
"""


def family(name: str) -> DistributionFamily:
    """Look up a distribution family by source name.

    Parameters
    ----------
    name : str
        The family's source name.

    Returns
    -------
    DistributionFamily
        The family's semantic record.

    Raises
    ------
    KeyError
        If no family has the name.
    """
    try:
        return FAMILIES[name]
    except KeyError as error:
        raise KeyError(f"unknown distribution family {name!r}") from error


__all__ = [
    "COMPLEX_CONSTRAINTS",
    "constraint_element",
    "DistributionFamily",
    "FAMILIES",
    "FamilyParameter",
    "ParameterConstraint",
    "SupportKind",
    "family",
]
