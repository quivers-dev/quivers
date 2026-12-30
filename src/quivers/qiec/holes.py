"""Typed holes in checked QIEC: where they are and who refuses them.

A typed hole stands for a value or a type the author has not written yet.
A **value hole** is the core term [`HoleValue`][quivers.qiec.terms.HoleValue],
well typed at its goal type and at no other. A **type hole** is an opaque
family with no constructors whose name is the hole's spelling, ``?A``:
checking treats it as an unknown type distinct from every other type, so a
body that checks with it checks for every type that could fill it. ``?``
cannot begin a declared name, so only a type hole declares such a family.

A module with holes checks and runs on the reference machine, but it has no
compiled or exported form. Every export path (the stable wire form,
compilation to PyTorch, transpilation, fitting, and runs that produce
experiment records) calls [`refuse_holes`][quivers.qiec.holes.refuse_holes],
which lists every hole of the module, not only the first.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Literal

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, HeldValue, ValueModel
from quivers.qiec._models import QiecModel
from quivers.qiec.declarations import FamilyDecl
from quivers.qiec.effects import render_named_static
from quivers.qiec.identifiers import EffectInstanceId, SourceOrigin
from quivers.qiec.names import split_module
from quivers.qiec.terms import HoleValue

HOLE_SIGIL = "?"
"""The character that begins a hole's spelling, ``?name``."""


def type_hole_name(name: str) -> str:
    """The name of the opaque family a type hole ``?name`` declares.

    Parameters
    ----------
    name : str
        The hole's name as written, without the sigil.

    Returns
    -------
    str
        ``?name``.
    """
    return HOLE_SIGIL + name


def is_type_hole(family: FamilyDecl) -> bool:
    """Whether a family is the opaque family of a type hole.

    Parameters
    ----------
    family : FamilyDecl
        The family.

    Returns
    -------
    bool
        True when its local name begins with ``?``, which no declared name
        can.
    """
    return split_module(family.name)[1].startswith(HOLE_SIGIL)


type NameWriter = Callable[[str, int], str]
"""Writes a stored name as a report about a line writes it."""


def _stored(name: str, line: int) -> str:
    """A name as it is stored, whatever the line.

    Parameters
    ----------
    name : str
        The name.
    line : int
        The line.

    Returns
    -------
    str
        The name.
    """
    return name


class HoleSite(ValueModel):
    """One typed hole of a module, as an export refusal lists it.

    Parameters
    ----------
    name : str
        The hole's name, without the sigil.
    kind : {"value", "type"}
        Whether the hole stands for a value or for a type.
    goal : str
        The rendered goal: the hole's type for a value hole, ``Type`` for
        a type hole.
    origin : SourceOrigin or None
        Where a value hole was written; a type hole is reported by name.
    """

    name: str
    kind: Literal["value", "type"]
    goal: str
    origin: SourceOrigin | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )

    def render(self) -> str:
        """Render the hole as one line of a refusal.

        Returns
        -------
        str
            ``?name : goal``, followed by ``at file:line:column`` when the
            hole's position is known.
        """
        text = f"{HOLE_SIGIL}{self.name} : {self.goal}"
        origin = self.origin
        if origin is not None and origin.line is not None:
            where = origin.file or origin.module
            text += f" at {where}:{origin.line}:{origin.column or 0}"
        return text


def _children(value: HeldValue) -> tuple[HeldValue, ...]:
    """The immediate parts of a QIEC datum.

    Parameters
    ----------
    value : HeldValue
        A record, a tuple, or a leaf.

    Returns
    -------
    tuple[HeldValue, ...]
        A record's field values in declaration order, a tuple's items, or
        nothing for a leaf.
    """
    if isinstance(value, tuple):
        return value
    if isinstance(value, QiecModel):
        return tuple(getattr(value, name) for name in type(value).__field_specs__)
    return ()


def holes_in(datum: HeldValue) -> tuple[HoleValue, ...]:
    """Every value hole a QIEC datum contains, in traversal order.

    Parameters
    ----------
    datum : HeldValue
        A module, declaration, computation, value, or tuple of them.

    Returns
    -------
    tuple[HoleValue, ...]
        Each occurrence once, outermost and leftmost first.
    """
    found: list[HoleValue] = []
    pending: list[HeldValue] = [datum]
    seen: set[int] = set()
    while pending:
        item = pending.pop()
        if isinstance(item, HoleValue):
            found.append(item)
            continue
        if isinstance(item, QiecModel | tuple):
            if id(item) in seen:
                continue
            seen.add(id(item))
            pending.extend(reversed(_children(item)))
    return tuple(found)


def type_holes_in(datum: HeldValue) -> tuple[FamilyDecl, ...]:
    """Every type-hole family a QIEC datum declares.

    Parameters
    ----------
    datum : HeldValue
        A module or any datum holding family declarations.

    Returns
    -------
    tuple[FamilyDecl, ...]
        The opaque families of type holes, in traversal order.
    """
    found: list[FamilyDecl] = []
    pending: list[HeldValue] = [datum]
    seen: set[int] = set()
    while pending:
        item = pending.pop()
        if isinstance(item, FamilyDecl):
            if is_type_hole(item) and item not in found:
                found.append(item)
            continue
        if isinstance(item, QiecModel | tuple):
            if id(item) in seen:
                continue
            seen.add(id(item))
            pending.extend(reversed(_children(item)))
    return tuple(found)


def hole_sites(
    datum: HeldValue,
    write: NameWriter = _stored,
    names: Mapping[EffectInstanceId, str] | None = None,
) -> tuple[HoleSite, ...]:
    """Every typed hole of a QIEC datum, as refusals list them.

    Parameters
    ----------
    datum : HeldValue
        A module or any part of one.
    write : NameWriter
        How a site writes a stored name at its line; as it is stored by
        default.
    names : Mapping[EffectInstanceId, str] | None
        The source name of each lexical instance, for the row of a goal that
        is a function type.

    Returns
    -------
    tuple[HoleSite, ...]
        The type holes by name, then each value hole occurrence by
        position; an occurrence reached through two paths is listed once.
    """
    sites: list[HoleSite] = [
        HoleSite(
            name=split_module(family.name)[1].removeprefix(HOLE_SIGIL),
            kind="type",
            goal="Type",
        )
        for family in type_holes_in(datum)
    ]
    seen: set[tuple[str, SourceOrigin]] = set()
    for hole in holes_in(datum):
        key = (hole.name, hole.origin)
        if key in seen:
            continue
        seen.add(key)
        line = hole.origin.line or 0 if hole.origin is not None else 0
        sites.append(
            HoleSite(
                name=write(hole.name, line),
                kind="value",
                goal=render_named_static(
                    hole.type, names, lambda name, line=line: write(name, line)
                ),
                origin=hole.origin,
            )
        )
    return tuple(sites)


def has_holes(datum: HeldValue) -> bool:
    """Whether a QIEC datum contains a typed hole of either kind.

    Parameters
    ----------
    datum : HeldValue
        A module or any part of one.

    Returns
    -------
    bool
        True when a value hole occurs in it or it declares a type hole.
    """
    return bool(holes_in(datum) or type_holes_in(datum))


class HoleError(ValueError):
    """An export path was given a module that contains typed holes.

    Parameters
    ----------
    action : str
        What was refused, as a noun phrase (``"transpilation"``).
    holes : tuple[HoleSite, ...]
        Every hole of the module.

    Attributes
    ----------
    code : str
        The diagnostic code, ``qiec-hole``.
    """

    code = "qiec-hole"

    def __init__(self, action: str, holes: tuple[HoleSite, ...]) -> None:
        self.action = action
        self.holes = holes
        listed = "; ".join(hole.render() for hole in holes)
        count = len(holes)
        noun = "hole" if count == 1 else "holes"
        super().__init__(
            f"{action} needs a complete module, but it has {count} typed "
            f"{noun}: {listed}; fill every hole first"
        )


def refuse_holes(
    datum: HeldValue,
    *,
    action: str,
    write: NameWriter = _stored,
    names: Mapping[EffectInstanceId, str] | None = None,
) -> None:
    """Refuse a module, or any part of one, that contains a typed hole.

    Every path that leaves the reference machine calls this first: a hole
    has no compiled, transpiled, serialized, or fitted form, and a run that
    feeds an experiment record must not depend on one.

    Parameters
    ----------
    datum : HeldValue
        The module, or the declaration or term about to be exported.
    action : str
        What is being refused, as a noun phrase that names the path.
    write : NameWriter
        How the refusal writes a stored name at a line; as it is stored by
        default, for a module with no source at hand.
    names : Mapping[EffectInstanceId, str] | None
        The source name of each lexical instance, for the row of a goal that
        is a function type.

    Raises
    ------
    HoleError
        If the datum contains a hole; the message lists every hole with its
        goal and position.
    """
    holes = hole_sites(datum, write, names)
    if holes:
        raise HoleError(action, holes)


__all__ = [
    "HOLE_SIGIL",
    "HoleError",
    "HoleSite",
    "has_holes",
    "hole_sites",
    "holes_in",
    "is_type_hole",
    "refuse_holes",
    "type_hole_name",
    "type_holes_in",
]
