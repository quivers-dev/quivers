"""Read the `std.data` list and option families a module imports.

Generated members whose types mention a `std.data` list or option exist
only in a module that imports `std.data`. The families are found under
their canonical names and read by shape: a list has one nullary
constructor and one taking an element and a list, an option one nullary
constructor and one taking a value.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, ValueModel
from quivers.qiec.declarations import FamilyDecl
from quivers.qiec.identifiers import ConstructorId
from quivers.qiec.types import TypeApplication, TypeExpr

if TYPE_CHECKING:
    from quivers.dsl.qiec_lowering import _Elaborator

LIST_FAMILY = "std.data:List"
"""The canonical name of the `std.data` list family."""

OPTION_FAMILY = "std.data:Option"
"""The canonical name of the `std.data` option family."""


class StdFamily(ValueModel):
    """A `std.data` family of one type parameter, read off its constructors.

    Parameters
    ----------
    family : FamilyDecl
        The family.
    empty : ConstructorId
        Its nullary constructor: ``Nil`` or ``None``.
    full : ConstructorId
        Its other constructor: ``Cons`` or ``Some``.
    """

    family: FamilyDecl = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    empty: ConstructorId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    full: ConstructorId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    @property
    def constructors(self) -> tuple[ConstructorId, ConstructorId]:
        """The nullary constructor, then the other.

        Returns
        -------
        tuple of ConstructorId
            ``(empty, full)``.
        """
        return (self.empty, self.full)

    def of(self, element: TypeExpr) -> TypeApplication:
        """Apply the family to an element type.

        Parameters
        ----------
        element : TypeExpr
            The element type.

        Returns
        -------
        TypeApplication
            The applied family.
        """
        return TypeApplication(
            constructor=self.family.type_constructor, arguments=(element,)
        )


def _std_family(elaborator: _Elaborator, name: str, fields: int) -> StdFamily | None:
    """Find a `std.data` family when the module imports it.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    name : str
        The family's canonical name.
    fields : int
        The number of fields of its non-nullary constructor.

    Returns
    -------
    StdFamily or None
        The family, or None when the module does not import `std.data`.
    """
    family = elaborator.families.get(name)
    if family is None:
        return None
    constructors = [
        item for item in elaborator.constructors.values() if item.family == family.id
    ]
    empty = next(item for item in constructors if not item.fields)
    full = next(item for item in constructors if len(item.fields) == fields)
    return StdFamily(family=family, empty=empty.id, full=full.id)


def std_list(elaborator: _Elaborator) -> StdFamily | None:
    """Find the `std.data` list family.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.

    Returns
    -------
    StdFamily or None
        ``List`` with ``Nil`` and ``Cons``, or None without `std.data`.
    """
    return _std_family(elaborator, LIST_FAMILY, 2)


def std_option(elaborator: _Elaborator) -> StdFamily | None:
    """Find the `std.data` option family.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.

    Returns
    -------
    StdFamily or None
        ``Option`` with ``None`` and ``Some``, or None without `std.data`.
    """
    return _std_family(elaborator, OPTION_FAMILY, 1)


__all__ = ["LIST_FAMILY", "OPTION_FAMILY", "StdFamily", "std_list", "std_option"]
