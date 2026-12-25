"""The catalogue of spaces an object may be declared by.

An ``object`` declaration names a space, and the spaces are closed under
the values that exist: a finite set (``FinSet n``, an enumeration, a free
monoid), a coordinate space (``Real n``, ``Complex n``), a manifold of
coordinates (``Simplex n``, ``Covariance n``, ...), or a declared type of
values (``object Proofs : Meaning.Proofs``). This module holds the sized
constructors of the coordinate and manifold spaces, one row each. The
grammar's ``continuous_constructor`` rule spells the same names, the
parser and the syntax tree accept exactly these names, and the compiler,
the checker and the transpiler read each space's arguments, options and
value type from its row.

A coordinate space's values are its coordinate vectors: a value of
``Real n`` is a ``Real[Fin n]`` and a value of ``Complex n`` a
``Complex[Fin n]``, with ``Real n m`` the space of ``n * m`` coordinates.
A manifold's values are coordinates too, constrained to the manifold,
and their value type is read off the space by the code that runs them.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Literal, TypeAlias, get_args

import didactic.api as dx

from quivers.qiec.canonical import LOG_WEIGHT
from quivers.qiec.types import (
    BOOL,
    COMPLEX,
    INT,
    REAL,
    STRING,
    UNIT,
    TypeApplication,
)

SpaceName: TypeAlias = Literal[
    "Real",
    "Complex",
    "Simplex",
    "Sphere",
    "Ball",
    "CholeskyFactor",
    "Covariance",
    "Correlation",
    "Orthogonal",
    "Stiefel",
    "LowerTriangular",
    "Diagonal",
]
"""The name of a sized space constructor, as an object declaration writes it."""

CoordinateType: TypeAlias = Literal["Real", "Complex"]
"""The value type of a coordinate space's coordinates."""

VALUE_TYPES: Mapping[str, TypeApplication] = MappingProxyType(
    {
        "Bool": BOOL,
        "Unit": UNIT,
        "Int": INT,
        "String": STRING,
        "LogWeight": LOG_WEIGHT,
        "Real": REAL,
        "Complex": COMPLEX,
    }
)
"""The builtin types an object may be named or declared by: ``Bool`` in
``program p : Row -> Bool`` and in ``object Flags : Bool`` is the object of
the two truth values. A value of ``Real`` is one number, where a value of the
space ``Real 1`` is a vector of one."""


class SpaceSpec(dx.Model):
    """How one sized space constructor is written and what it denotes.

    Parameters
    ----------
    size_fields : tuple[str, ...]
        The names of the size arguments, in surface order. Their count is
        the constructor's arity, and each names the keyword the space's
        runtime model takes the size as.
    option_fields : tuple[str, ...]
        The keyword options the brace block may give.
    fuses_sizes : bool
        Whether several size arguments multiply into the one size, so
        that ``Real 4 8`` denotes the space of 32 coordinates.
    space_kind : str
        The discriminator of the space's runtime model among the
        variants of `quivers.continuous.spaces.ContinuousSpace`.
    coordinates : CoordinateType | None
        For a coordinate space, the number type of each coordinate, so a
        value of the space with size ``n`` is a vector of ``n`` such
        numbers; ``None`` for a manifold.
    """

    size_fields: tuple[str, ...]
    option_fields: tuple[str, ...] = ()
    fuses_sizes: bool = False
    space_kind: str
    coordinates: CoordinateType | None = None


SPACES: Mapping[str, SpaceSpec] = {
    "Real": SpaceSpec(
        size_fields=("dim",),
        option_fields=("low", "high"),
        fuses_sizes=True,
        space_kind="euclidean",
        coordinates="Real",
    ),
    "Complex": SpaceSpec(
        size_fields=("dim",),
        fuses_sizes=True,
        space_kind="complex_euclidean",
        coordinates="Complex",
    ),
    "Simplex": SpaceSpec(size_fields=("dim",), space_kind="simplex"),
    "Sphere": SpaceSpec(size_fields=("dim",), space_kind="sphere"),
    "Ball": SpaceSpec(
        size_fields=("dim",), option_fields=("radius",), space_kind="ball"
    ),
    "CholeskyFactor": SpaceSpec(size_fields=("dim",), space_kind="cholesky_factor"),
    "Covariance": SpaceSpec(size_fields=("dim",), space_kind="covariance"),
    "Correlation": SpaceSpec(size_fields=("dim",), space_kind="correlation"),
    "Orthogonal": SpaceSpec(size_fields=("dim",), space_kind="orthogonal"),
    "Stiefel": SpaceSpec(size_fields=("rows", "cols"), space_kind="stiefel"),
    "LowerTriangular": SpaceSpec(size_fields=("dim",), space_kind="lower_triangular"),
    "Diagonal": SpaceSpec(size_fields=("dim",), space_kind="diagonal"),
}
"""One row per sized space constructor, keyed by the constructor's name."""

SPACE_NAMES: frozenset[str] = frozenset(get_args(SpaceName))
"""The constructor names, as `SpaceName` spells them."""

if frozenset(SPACES) != SPACE_NAMES:
    raise RuntimeError(
        "the space catalogue and its name type disagree: "
        f"{sorted(frozenset(SPACES) ^ SPACE_NAMES)}"
    )


def space_spec(name: str) -> SpaceSpec | None:
    """The catalogue row of a space constructor.

    Parameters
    ----------
    name : str
        The constructor as written.

    Returns
    -------
    SpaceSpec | None
        Its row, or ``None`` when no space is spelled so.
    """
    return SPACES.get(name)


def coordinate_width(name: str, sizes: tuple[int, ...]) -> int | None:
    """The number of coordinates of a coordinate space at given sizes.

    Parameters
    ----------
    name : str
        The constructor as written.
    sizes : tuple[int, ...]
        Its size arguments.

    Returns
    -------
    int | None
        The product of the sizes for a coordinate space, whose sizes
        fuse; ``None`` for a manifold or an unknown name.
    """
    spec = space_spec(name)
    if spec is None or spec.coordinates is None:
        return None
    width = 1
    for size in sizes:
        width *= size
    return width


__all__ = [
    "SPACES",
    "SPACE_NAMES",
    "CoordinateType",
    "SpaceName",
    "SpaceSpec",
]
