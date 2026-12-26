"""Distribution families and bijectors that a module declares in QVR.

A ``distribution`` declaration names a family whose density, sampler, and
optional tails, quantile, and moments are computations of the module, and a
``bijector`` declaration names a bijector whose forward map, inverse, and
log absolute Jacobian determinant are. The core records each as a module
item: the contract the checker reads (a
[`DistributionFamily`][quivers.qiec.families.DistributionFamily] or a
[`BijectorContract`][quivers.qiec.bijectors.BijectorContract]) and the
identity of the computation implementing each member.

A member computation's telescope is the declaration's, and its parameters
are the declaration's parameters followed by the member's own: the point
``y`` for ``log_density``, ``log_cdf`` and ``log_ccdf``, the probability
``p`` for ``quantile``, the value ``x`` or ``y`` for a bijector's maps, and
nothing for ``sample``, ``mean`` and ``variance``. Every member but
``sample`` is pure; ``sample`` performs only on the module's ``random``
instance, and a run serves those requests by drawing without recording a
site, so a draw from a declared family is one site whatever its sampler
draws inside.

The static binders of the telescope are solved at each use from the
shapes of the arguments and of the value, or written there as static
arguments, ``Placed[3](rate)``. A family's binder that is the bare extent of
no parameter's axis or value's axis is always written. A bijector is applied
without static arguments, so every binder of one must occur as a bare extent
of some parameter's type or of the domain type.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

import didactic.api as dx
import torch

from quivers._values import OPAQUE_BY_VALUE
from quivers.qiec._models import QiecModel
from quivers.qiec.bijectors import BijectorContract
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.families import (
    DistributionFamily,
    FamilyParameter,
    constraint_element,
)
from quivers.qiec.family_shapes import FamilyShapeSignature
from quivers.qiec.identifiers import ComputationId, SourceOrigin
from quivers.qiec.index_arithmetic import infer_index_extents
from quivers.qiec.kinds import NAT, IndexBinder, Telescope
from quivers.qiec.substitution import StaticSubstitution, substitute_index
from quivers.qiec.types import (
    BOOL,
    INT,
    REAL,
    IndexLiteral,
    IndexTerm,
    IndexVariable,
    RecordType,
    TypeApplication,
    TypeConstructorRef,
    TypeExpr,
    render_static,
)

type FamilyMemberRole = Literal[
    "log_density", "sample", "log_cdf", "log_ccdf", "quantile", "mean", "variance"
]
"""What a member of a declared distribution family computes."""

type BijectorMemberRole = Literal["forward", "inverse", "log_abs_det_jacobian"]
"""What a member of a declared bijector computes."""

FAMILY_MEMBER_ROLES: tuple[FamilyMemberRole, ...] = (
    "log_density",
    "sample",
    "log_cdf",
    "log_ccdf",
    "quantile",
    "mean",
    "variance",
)
"""Every member a declared family may give, in canonical order."""

REQUIRED_FAMILY_MEMBERS: frozenset[str] = frozenset({"log_density"})
"""The members every declared family gives."""

BIJECTOR_MEMBER_ROLES: tuple[BijectorMemberRole, ...] = (
    "forward",
    "inverse",
    "log_abs_det_jacobian",
)
"""Every member a declared bijector gives; all are required."""

POINT_MEMBERS: frozenset[str] = frozenset({"log_density", "log_cdf", "log_ccdf"})
"""The family members taking the point scored after the parameters."""

MOMENT_MEMBERS: frozenset[str] = frozenset({"mean", "variance"})
"""The family members giving a moment, real wherever the value has an entry."""


class DeclaredMember(QiecModel):
    """One member of a declared family or bijector.

    Parameters
    ----------
    role
        What the member computes.
    computation
        The identity of the module computation implementing it.
    tag
        The serialization discriminator; always ``"declared_member"``.
    """

    role: str
    computation: ComputationId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["declared_member"] = "declared_member"


class DeclaredFamily(QiecModel):
    """A distribution family a module declares.

    Parameters
    ----------
    contract
        The family's contract, which the checker reads as it reads a
        registry family's.
    telescope
        The static binders sizing the parameters and the value.
    parameter_types
        Each parameter's declared type, in positional order.
    value_type
        The type of one value the family samples.
    members
        The member computations, one per role given.
    origin
        The declaration's source origin.
    tag
        The serialization discriminator; always ``"declared_family"``.
    """

    contract: DistributionFamily = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    telescope: Telescope = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    parameter_types: tuple[TypeExpr, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    value_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    members: tuple[DeclaredMember, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    origin: SourceOrigin = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["declared_family"] = "declared_family"

    @property
    def name(self) -> str:
        """The family's name.

        Returns
        -------
        str
            The contract's name.
        """
        return self.contract.name

    def member(self, role: str) -> ComputationId | None:
        """The computation implementing a member, if the family gives it.

        Parameters
        ----------
        role : str
            The member's role.

        Returns
        -------
        ComputationId | None
            Its computation, or ``None`` when the family does not give it.
        """
        return next(
            (item.computation for item in self.members if item.role == role), None
        )


class DeclaredBijector(QiecModel):
    """A bijector a module declares.

    Parameters
    ----------
    contract
        The bijector's contract, which the checker reads as it reads a
        registered bijector's.
    telescope
        The static binders sizing the parameters and values.
    parameter_types
        Each parameter's declared type, in positional order.
    domain_type
        The type of one value the bijector maps.
    codomain_type
        The type of one value it returns.
    members
        The three member computations.
    origin
        The declaration's source origin.
    tag
        The serialization discriminator; always ``"declared_bijector"``.
    """

    contract: BijectorContract = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    telescope: Telescope = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    parameter_types: tuple[TypeExpr, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    domain_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    codomain_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    members: tuple[DeclaredMember, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    origin: SourceOrigin = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["declared_bijector"] = "declared_bijector"

    @property
    def name(self) -> str:
        """The bijector's name.

        Returns
        -------
        str
            The contract's name.
        """
        return self.contract.name

    def member(self, role: str) -> ComputationId:
        """The computation implementing a member.

        Parameters
        ----------
        role : str
            The member's role.

        Returns
        -------
        ComputationId
            Its computation.

        Raises
        ------
        KeyError
            If the bijector has no such member.
        """
        for item in self.members:
            if item.role == role:
                return item.computation
        raise KeyError(f"bijector {self.name!r} has no member {role!r}")


def _extents(type_: TypeExpr) -> tuple[IndexTerm, ...]:
    """The extents of a type's tensor axes, outermost first.

    Parameters
    ----------
    type_ : TypeExpr
        A scalar or tensor type.

    Returns
    -------
    tuple[IndexTerm, ...]
        Its axes' extents; empty for a scalar.
    """
    shape = tensor_shape(type_)
    return () if shape is None else tuple(shape[1])


def type_rank(type_: TypeExpr) -> int:
    """The number of tensor axes of a type.

    Parameters
    ----------
    type_ : TypeExpr
        A scalar or tensor type.

    Returns
    -------
    int
        Its rank; zero for a scalar.
    """
    return len(_extents(type_))


def unfixed_binders(
    telescope: Telescope, types: tuple[TypeExpr, ...]
) -> tuple[str, ...]:
    """The binders of a telescope the types' shapes leave open at every use.

    The extents of all the types are taken together, as `solve_binders`
    takes them: ``Real[Fin (n + m)]`` beside ``Real[Fin (n + m + m)]`` fixes
    both binders. Whether they do is a property of the equations and not of
    the sizes, so it is read by solving them at one choice of sizes, all
    different and none zero.

    Parameters
    ----------
    telescope : Telescope
        The declaration's static binders.
    types : tuple[TypeExpr, ...]
        The types whose shapes are known at each use: the parameters' and
        the value's.

    Returns
    -------
    tuple[str, ...]
        The names of the index binders the extents do not determine.
    """
    extents = [extent for type_ in types for extent in _extents(type_)]
    fixed = {extent.name for extent in extents if isinstance(extent, IndexVariable)}
    sizes = StaticSubstitution(
        types=(),
        indices=tuple(
            (binder.name, IndexLiteral(value=position + 2, sort=NAT))
            for position, binder in enumerate(telescope)
            if isinstance(binder, IndexBinder) and binder.sort == NAT
        ),
        effects=(),
    )
    evidence = [
        (extent, int(size.value))
        for extent in extents
        if extent.sort == NAT
        and isinstance(size := substitute_index(extent, sizes), IndexLiteral)
    ]
    fixed |= infer_index_extents(evidence).keys()
    return tuple(
        binder.name
        for binder in telescope
        if isinstance(binder, IndexBinder) and binder.name not in fixed
    )


def solve_binders(
    telescope: Telescope,
    types: tuple[TypeExpr, ...],
    shapes: tuple[tuple[int, ...] | None, ...],
    written: tuple[IndexLiteral, ...] = (),
) -> tuple[IndexLiteral, ...]:
    """Read each static binder off the shapes of the values at one use.

    Parameters
    ----------
    telescope : Telescope
        The declaration's static binders.
    types : tuple[TypeExpr, ...]
        The declared types of the values, in the order of ``shapes``.
    shapes : tuple[tuple[int, ...] | None, ...]
        The intrinsic shape of each value at this use, ``None`` for one not
        supplied.
    written : tuple[IndexLiteral, ...]
        The static arguments written at this use, one per binder, which the
        shapes must agree with; empty when the shapes fix them.

    Returns
    -------
    tuple[IndexLiteral, ...]
        One literal per binder, in telescope order.

    Raises
    ------
    ValueError
        If two values give a binder different extents, a value's rank is
        not its type's, the values together leave a binder open, or the
        written arguments are not one per binder.
    """
    if written and len(written) != len(telescope):
        raise ValueError(
            f"{len(written)} static argument(s) for {len(telescope)} static binder(s)"
        )
    solved: dict[str, int] = {
        binder.name: int(size.value)
        for binder, size in zip(telescope, written, strict=False)
    }
    for type_, shape in zip(types, shapes, strict=True):
        if shape is None:
            continue
        extents = _extents(type_)
        if len(extents) != len(shape):
            raise ValueError(
                f"a value of shape {shape} does not have the {len(extents)} "
                "axes its declared type gives it"
            )
        for extent, size in zip(extents, shape, strict=True):
            if isinstance(extent, IndexVariable):
                known = solved.setdefault(extent.name, size)
                if known != size:
                    raise ValueError(
                        f"the extent {extent.name!r} is {known} in one value "
                        f"and {size} in another"
                    )
            elif isinstance(extent, IndexLiteral) and int(extent.value) != size:
                raise ValueError(
                    f"an axis declared of extent {extent.value} has {size} entries"
                )
    # A binder that is no axis of its own is fixed by the axes it occurs in,
    # taken together, and an axis that is an expression must have its size.
    solved = infer_index_extents(
        [
            (extent, size)
            for type_, shape in zip(types, shapes, strict=True)
            if shape is not None
            for extent, size in zip(_extents(type_), shape, strict=True)
            if extent.sort == NAT
        ],
        solved,
    )
    literals: list[IndexLiteral] = []
    for binder in telescope:
        if not isinstance(binder, IndexBinder):
            raise ValueError(
                f"the binder {binder.name!r} is not an index, which only a "
                "shape can fix"
            )
        if binder.name not in solved:
            raise ValueError(f"no value fixes the extent {binder.name!r}")
        literals.append(IndexLiteral(value=solved[binder.name], sort=binder.sort))
    return tuple(literals)


def intrinsic_shapes(
    arguments: Mapping[str, object],
    names: tuple[str, ...],
    plate_rank: int,
) -> tuple[tuple[int, ...] | None, ...]:
    """The intrinsic shape of each argument, after its leading plate axes.

    Parameters
    ----------
    arguments : Mapping[str, object]
        The arguments by parameter name, as the machine holds them.
    names : tuple[str, ...]
        The parameter names, in positional order.
    plate_rank : int
        The number of leading plate axes each argument carries.

    Returns
    -------
    tuple[tuple[int, ...] | None, ...]
        Each argument's shape after its plate axes, ``None`` for one not
        a tensor or a number.
    """
    shapes: list[tuple[int, ...] | None] = []
    for name in names:
        value = arguments.get(name)
        if isinstance(value, torch.Tensor):
            shapes.append(tuple(value.shape[plate_rank:]))
        elif isinstance(value, int | float):
            shapes.append(())
        else:
            shapes.append(None)
    return tuple(shapes)


def declared_constraint(
    owner: str, parameter: str, type_: TypeExpr, given: str | None
) -> str:
    """The constraint of a declared parameter, which agrees with its type.

    A parameter without a constraint option takes the whole carrier of its
    declared element, as a family without a ``support`` option does: the
    reals for ``Real``, the integers for ``Int``, and the Booleans for
    ``Bool``. A constraint option must constrain values of that element.

    Parameters
    ----------
    owner : str
        The declared family or bijector, for the diagnostic.
    parameter : str
        The parameter's name.
    type_ : TypeExpr
        Its declared type, a scalar or tensor of ``Real``, ``Int`` or
        ``Bool``.
    given : str | None
        The constraint its option names, or ``None`` when it has none.

    Returns
    -------
    str
        The given constraint, or the carrier of the declared element.

    Raises
    ------
    ValueError
        If the type is not a scalar or tensor of ``Real``, ``Int`` or
        ``Bool``, or the given constraint takes values of another element
        than the declared type's.
    """
    shape = tensor_shape(type_)
    scalar = type_ if shape is None else shape[0]
    carriers = {REAL: "real", INT: "integer", BOOL: "boolean"}
    if scalar not in carriers:
        raise ValueError(
            f"parameter {parameter!r} of {owner!r} is not a scalar or tensor of "
            "Real, Int, or Bool"
        )
    if given is None:
        return carriers[scalar]
    taken = constraint_element(given)
    if taken != scalar:
        raise ValueError(
            f"parameter {parameter!r} of {owner!r} is declared "
            f"{render_static(scalar)}, but its option {parameter}={given} "
            f"constrains {render_static(taken)} values"
        )
    return given


def declared_contract(
    name: str,
    telescope: Telescope,
    parameters: tuple[tuple[str, TypeExpr, str | None], ...],
    value_type: TypeExpr,
    support: str | None,
    abstract: frozenset[TypeConstructorRef] = frozenset(),
) -> DistributionFamily:
    """The contract of a declared family, which the checker reads.

    Parameters
    ----------
    name : str
        The family's name.
    telescope : Telescope
        Its static binders, all indices.
    parameters : tuple[tuple[str, TypeExpr, str | None], ...]
        Each parameter's name, type, and constraint option (``None`` when
        it has none), in positional order; `declared_constraint` reads
        each parameter's constraint from its type and option.
    value_type : TypeExpr
        The type of one value the family samples.
    support : str | None
        The declared support, or ``None`` for the whole carrier of the
        value's element.
    abstract : frozenset[TypeConstructorRef]
        Abstract families in scope while checking a signature. A client
        must pass a value of the same abstract type.

    Returns
    -------
    DistributionFamily
        A contract whose shape signature is read off the declared types,
        so a parameter and the value that share a binder share that axis.

    Raises
    ------
    ValueError
        If a binder is not an index, the carrier is not numeric or Boolean,
        or a parameter type and its constraint disagree. A record parameter
        takes its declared type and has no scalar constraint.
    """
    binders: list[IndexBinder] = []
    for binder in telescope:
        if not isinstance(binder, IndexBinder):
            raise ValueError(
                f"distribution {name!r} binds {binder.name!r}, which is not an "
                "index; a family's binders size its parameters and value"
            )
        binders.append(binder)

    def element(type_: TypeExpr) -> TypeExpr:
        """Read the element sort of a declared value or parameter.

        Parameters
        ----------
        type_ : TypeExpr
            The declared value or parameter type.

        Returns
        -------
        TypeExpr
            The scalar element type.

        Raises
        ------
        ValueError
            If the value is neither a scalar nor a tensor of Real, Int, or
            Bool.
        """
        shape = tensor_shape(type_)
        scalar = type_ if shape is None else shape[0]
        if scalar not in (REAL, INT, BOOL):
            raise ValueError(
                f"distribution {name!r} has a value or parameter that is not a "
                "scalar or tensor of Real, Int, or Bool"
            )
        return scalar

    value_element = element(value_type)
    structured = {
        parameter: type_
        for parameter, type_, _ in parameters
        if isinstance(type_, RecordType)
        or (isinstance(type_, TypeApplication) and type_.constructor in abstract)
    }
    for parameter, type_, option in parameters:
        if parameter in structured:
            if option is not None:
                raise ValueError(
                    f"structured parameter {parameter!r} of {name!r} cannot take a scalar constraint"
                )
        else:
            element(type_)
    carrier = {REAL: "real", INT: "integer", BOOL: "boolean"}[value_element]
    return DistributionFamily(
        name=name,
        parameters=tuple(
            FamilyParameter(
                name=parameter,
                constraint="structured"
                if parameter in structured
                else declared_constraint(name, parameter, type_, constraint),
                structured_type=structured.get(parameter),
                rank=len(_extents(type_)),
            )
            for parameter, type_, constraint in parameters
        ),
        support=support if support is not None else carrier,
        element=value_element,
        event_rank=len(_extents(value_type)),
        event_sources=(),
        discrete=value_element != REAL,
        reparameterizable=False,
        compositional=False,
        targets={},
        shape_signature=FamilyShapeSignature(
            telescope=tuple(binders),
            parameter_shapes=tuple(
                (parameter, _extents(type_)) for parameter, type_, _ in parameters
            ),
            event_shape=_extents(value_type),
        ),
    )


__all__ = [
    "BIJECTOR_MEMBER_ROLES",
    "BijectorMemberRole",
    "DeclaredBijector",
    "DeclaredFamily",
    "DeclaredMember",
    "FAMILY_MEMBER_ROLES",
    "FamilyMemberRole",
    "POINT_MEMBERS",
    "REQUIRED_FAMILY_MEMBERS",
    "declared_constraint",
    "declared_contract",
    "intrinsic_shapes",
    "solve_binders",
    "type_rank",
    "unfixed_binders",
]
