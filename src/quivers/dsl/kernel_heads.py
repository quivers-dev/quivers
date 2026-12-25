"""The layout of a learned kernel's parameters, derived from the family registry.

A kernel morphism declared with a bare family, ``morphism k : A -> B
[role=kernel] ~ Family``, learns the family's parameters. The family's
[`FamilySpec`][quivers.continuous.family_spec.FamilySpec] lists the
kernel's heads ([`learned_heads`][quivers.continuous.family_spec.FamilySpec.learned_heads]):
the parameter each fills, the transform from its raw value, and where the
kernel takes it from. The family's semantic record
([`DistributionFamily`][quivers.qiec.families.DistributionFamily]) fixes the
rest: each parameter's rank, constraint and shape, and so the block of raw
rows a head reads off the kernel's parameter map.

* A scalar parameter of a scalar family takes one coordinate per
  coordinate of the codomain, the family drawing them independently.
* An axis of a parameter tied to the sample takes the sample's extent; the
  sample's extents are the codomain's real width for a vector family and
  the step's event axes otherwise.
* An axis no sample fixes takes the head's declared extent, or the
  morphism option the head names; over a finite codomain, the axis of a
  family whose sample is an element of it takes the number of elements.
* A ``lower_cholesky`` parameter is a factor read from the packed lower
  triangle of its square, its diagonal under the head's transform; a
  ``positive_definite`` parameter is such a factor times its transpose.

A family whose required parameters include integer or boolean structure,
such as a sparse matrix's coordinates, has no learned kernel: no raw head
produces an index. Its kernel is refused and the structure must be
supplied as arguments.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Literal

import didactic.api as dx

import quivers.continuous.families  # noqa: F401  (registers every family spec)
from quivers._family_schemas import _semantic_parameterizations
from quivers.continuous.family_spec import FAMILY_REGISTRY, FamilySpec, KernelHead
from quivers.qiec.families import DistributionFamily, family
from quivers.qiec.types import IndexLiteral, IndexSum, IndexTerm, IndexVariable

type FactorForm = Literal["none", "cholesky", "covariance"]
"""How a head's raw rows become its parameter: as they are, as the packed
lower triangle of a Cholesky factor, or as that factor times its
transpose."""

_STRUCTURE_KINDS: Mapping[str, str] = {
    "nonnegative_integer": "integer",
    "boolean": "boolean",
}
"""The constraints of structure a raw head cannot produce, by the word a
diagnostic states them with."""

_FACTOR_FORMS: Mapping[str, FactorForm] = {
    "lower_cholesky": "cholesky",
    "positive_definite": "covariance",
}
"""The constraints a factor head fills, by the form the factor takes."""


class KernelLayoutError(ValueError):
    """A family's learned kernel cannot be laid out over a codomain."""


class HeadLayout(dx.Model):
    """One head of a learned kernel, laid out over a codomain.

    Parameters
    ----------
    head : KernelHead
        The registry's head.
    shape : tuple[int, ...]
        The shape of the parameter's value at one draw; a per-coordinate
        head's is the codomain's coordinates, and a ``domain`` head's is
        empty, its value being the conditioning value as it stands.
    per_coordinate : bool
        Whether the head is a scalar parameter of a scalar family, read
        once per coordinate of the codomain.
    factor : FactorForm
        How the head's raw rows become the parameter.
    offset : int
        The first raw row of a ``map`` head's block; zero otherwise.
    rows : int
        The number of raw rows a ``map`` head reads; zero otherwise.
    """

    head: KernelHead
    shape: tuple[int, ...]
    per_coordinate: bool
    factor: FactorForm
    offset: int
    rows: int


class KernelLayout(dx.Model):
    """The heads of a learned kernel over one codomain.

    Parameters
    ----------
    family : str
        The family.
    heads : tuple[HeadLayout, ...]
        The heads, in the order the kernel's parameter map lays them out.
    """

    family: str
    heads: tuple[HeadLayout, ...]

    @property
    def map_rows(self) -> int:
        """The height of the kernel's parameter map.

        Returns
        -------
        int
            The raw rows every ``map`` head reads together.
        """
        return sum(layout.rows for layout in self.heads)


def _listed(names: list[str]) -> str:
    """Quote and join names as a sentence lists them.

    Parameters
    ----------
    names : list[str]
        At least one name.

    Returns
    -------
    str
        ``'a'``, ``'a' and 'b'``, or ``'a', 'b' and 'c'``.
    """
    quoted = [f"{name!r}" for name in names]
    if len(quoted) == 1:
        return quoted[0]
    return f"{', '.join(quoted[:-1])} and {quoted[-1]}"


def _records(name: str) -> tuple[FamilySpec, DistributionFamily]:
    """The runtime specification and semantic record of a family.

    Parameters
    ----------
    name : str
        The family.

    Returns
    -------
    tuple[FamilySpec, DistributionFamily]
        Both records.

    Raises
    ------
    KernelLayoutError
        If the family has no runtime specification or semantic record.
    """
    spec = FAMILY_REGISTRY.get(name)
    if spec is None:
        raise KernelLayoutError(f"family {name!r} has no learned kernel")
    try:
        record = family(name)
    except KeyError as error:
        raise KernelLayoutError(f"family {name!r} has no semantic record") from error
    return spec, record


def kernel_refusal(name: str) -> str | None:
    """Why a family has no learned kernel, whatever its codomain.

    Parameters
    ----------
    name : str
        The family.

    Returns
    -------
    str or None
        The refusal, or ``None`` when the family's heads are a complete
        parameter schema none of whose required parameters is structure.
    """
    try:
        spec, record = _records(name)
        heads = spec.learned_heads
    except (KernelLayoutError, ValueError) as error:
        return str(error)
    schemas = _semantic_parameterizations(record.name, record.parameter_names)
    required = [
        parameter
        for parameter in record.parameter_names
        if schemas and all(parameter in schema for schema in schemas)
    ]
    structure: dict[str, list[str]] = {}
    for parameter in required:
        kind = _STRUCTURE_KINDS.get(record.parameter(parameter).constraint)
        if kind is not None:
            structure.setdefault(kind, []).append(parameter)
    if structure:
        parts = [
            f"the {kind} structure {_listed(names)}"
            for kind, names in structure.items()
        ]
        count = sum(len(names) for names in structure.values())
        return (
            f"family {name!r} takes {' and '.join(parts)}, which a learned "
            f"kernel cannot produce; supply {'it' if count == 1 else 'them'} as "
            "arguments"
        )
    supplied = {head.parameter for head in heads}
    if not any(set(schema) == supplied for schema in schemas):
        return (
            f"family {name!r} declares the kernel heads "
            f"{_listed([head.parameter for head in heads])}, which are no "
            "complete parameter schema of it"
        )
    for head in heads:
        constraint = record.parameter(head.parameter).constraint
        if constraint in _STRUCTURE_KINDS:
            return (
                f"family {name!r} reads its {_STRUCTURE_KINDS[constraint]} "
                f"structure {head.parameter!r} off a kernel head, which cannot "
                "produce it"
            )
        rank = record.parameter(head.parameter).rank
        if constraint in _FACTOR_FORMS and rank != 2:
            return (
                f"family {name!r} reads the {constraint} parameter "
                f"{head.parameter!r} of rank {rank} as a factor"
            )
    return None


def learned_kernel_families() -> frozenset[str]:
    """Every family whose kernel learns its parameters.

    Returns
    -------
    frozenset[str]
        The registered families with no `kernel_refusal`.
    """
    return frozenset(name for name in FAMILY_REGISTRY if kernel_refusal(name) is None)


def _solve_event(
    record: DistributionFamily, extents: tuple[int, ...]
) -> dict[str, int]:
    """The binders of a family's shape signature its sample's extents fix.

    Parameters
    ----------
    record : DistributionFamily
        The family.
    extents : tuple[int, ...]
        The sample's extents, one per event axis.

    Returns
    -------
    dict[str, int]
        The extent of each binder an event axis names.

    Raises
    ------
    KernelLayoutError
        If an event axis is no binder plus a constant, or the extents
        leave a binder negative or disagree.
    """
    solved: dict[str, int] = {}
    for term, extent in zip(
        record.effective_shape_signature.event_shape, extents, strict=True
    ):
        if isinstance(term, IndexVariable):
            variable, constant = term, 0
        elif (
            isinstance(term, IndexSum)
            and len(term.terms) == 1
            and isinstance(term.terms[0], IndexVariable)
        ):
            variable, constant = term.terms[0], term.constant
        else:
            raise KernelLayoutError(
                f"family {record.name!r} has a sample axis no codomain extent solves"
            )
        value = extent - constant
        if value < 1 or solved.get(variable.name, value) != value:
            raise KernelLayoutError(
                f"family {record.name!r} cannot draw a sample of extents {extents}"
            )
        solved[variable.name] = value
    return solved


def _axis(
    term: IndexTerm,
    solved: Mapping[str, int],
    head: KernelHead,
    options: Mapping[str, int],
    classes: int | None,
    record: DistributionFamily,
) -> int:
    """The extent of one axis of a head's parameter.

    Parameters
    ----------
    term : IndexTerm
        The axis's index term in the family's shape signature.
    solved : Mapping[str, int]
        The binders the sample's extents fix.
    head : KernelHead
        The head.
    options : Mapping[str, int]
        The morphism's integer options.
    classes : int or None
        The number of elements of a finite codomain.
    record : DistributionFamily
        The family.

    Returns
    -------
    int
        The extent.

    Raises
    ------
    KernelLayoutError
        If nothing fixes the axis.
    """
    if isinstance(term, IndexLiteral) and isinstance(term.value, int):
        return term.value
    if isinstance(term, IndexVariable) and term.name in solved:
        return solved[term.name]
    if (
        isinstance(term, IndexSum)
        and len(term.terms) == 1
        and isinstance(term.terms[0], IndexVariable)
        and term.terms[0].name in solved
    ):
        return solved[term.terms[0].name] + term.constant
    if head.extent_option is not None and head.extent_option in options:
        return options[head.extent_option]
    if head.extent is not None:
        return head.extent
    if classes is not None and record.event_rank == 0:
        return classes
    raise KernelLayoutError(
        f"parameter {head.parameter!r} of {record.name!r} has an axis that neither "
        "the sample nor the kernel fixes"
    )


def kernel_layout(
    name: str,
    *,
    coordinates: int | None,
    classes: int | None,
    single: bool,
    event: tuple[int, ...] | None,
    options: Mapping[str, int],
) -> KernelLayout:
    """Lay a family's learned kernel out over a codomain.

    Parameters
    ----------
    name : str
        The family.
    coordinates : int or None
        The codomain's real width, or ``None`` when it has none.
    classes : int or None
        The number of elements of a finite codomain, or ``None``.
    single : bool
        Whether the codomain is an object of one value of a declared type,
        which a family of rank-zero samples draws once.
    event : tuple[int, ...] or None
        The extents of the step's event axes, when it names them.
    options : Mapping[str, int]
        The morphism's integer options, such as ``rank``.

    Returns
    -------
    KernelLayout
        The heads with their shapes and raw row blocks.

    Raises
    ------
    KernelLayoutError
        If the family has no learned kernel, or the codomain fixes no
        extent its heads need.
    """
    refusal = kernel_refusal(name)
    if refusal is not None:
        raise KernelLayoutError(refusal)
    spec, record = _records(name)
    if (
        record.finite_support is not None
        and classes is not None
        and len(record.finite_support) != classes
    ):
        raise KernelLayoutError(
            f"family {name!r} draws from {len(record.finite_support)} values, but "
            f"the codomain has {classes} elements"
        )
    if record.event_rank == 0:
        count = (
            coordinates if coordinates is not None else 1 if classes or single else None
        )
        if count is None:
            raise KernelLayoutError(
                f"family {name!r} maps its parameters onto a codomain with no fixed "
                "real width"
            )
        solved: dict[str, int] = {}
    else:
        count = 0
        if event is not None and len(event) == record.event_rank:
            extents = event
        elif record.event_rank == 1 and coordinates is not None:
            extents = (coordinates,)
        else:
            raise KernelLayoutError(
                f"family {name!r} draws a rank-{record.event_rank} sample, which "
                "neither the codomain's real width nor the step's event axes fix"
            )
        solved = _solve_event(record, extents)
    signature = record.effective_shape_signature
    layouts: list[HeadLayout] = []
    offset = 0
    for head in spec.learned_heads:
        parameter = record.parameter(head.parameter)
        per_coordinate = record.event_rank == 0 and parameter.rank == 0
        if head.role == "domain":
            # The conditioning value is the parameter, whatever its shape;
            # the family's own checks govern it.
            shape: tuple[int, ...] = ()
        elif per_coordinate:
            shape = (count,)
        else:
            shape = tuple(
                _axis(term, solved, head, options, classes, record)
                for term in signature.parameter_shape(head.parameter)
            )
        factor: FactorForm = (
            "none"
            if head.role == "domain"
            else _FACTOR_FORMS.get(parameter.constraint, "none")
        )
        square = shape[0] if len(shape) == 2 and shape[0] == shape[1] else None
        if factor != "none" and square is None:
            raise KernelLayoutError(
                f"parameter {head.parameter!r} of {name!r} is not a square matrix"
            )
        if head.role != "map":
            rows = 0
        elif factor != "none" and square is not None:
            rows = square * (square + 1) // 2
        else:
            rows = math.prod(shape)
        layouts.append(
            HeadLayout(
                head=head,
                shape=shape,
                per_coordinate=per_coordinate,
                factor=factor,
                offset=offset if head.role == "map" else 0,
                rows=rows,
            )
        )
        offset += rows
    return KernelLayout(family=name, heads=tuple(layouts))


__all__: list[str] = []
