"""Shared encoding constants and binder operations for deduction terms.

The agenda engine represents both categories and logical forms as nested
tuples. Nullary constants and bound variables therefore need explicit leaf
tags: a bare one-tuple cannot distinguish a constant from a variable.

A deduction's ``binders`` are the constructors whose first argument is a
bound variable. Logical forms are kept in *level-canonical* form: every
bound variable is named by its de Bruijn level
(`quivers.structural.binding.level_name`), so alpha-equivalent forms are
one term. `substitute` is capture-avoiding substitution on such terms and
returns a level-canonical result.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Iterator

from quivers._values import HeldValue
from quivers.qiec.rules import Ground, ground_text
from quivers.structural.binding import level_name


TERM_ATOM_TAG = "atom"
TERM_VARIABLE_TAG = "var"
TERM_LEAF_TAGS = frozenset({TERM_ATOM_TAG, TERM_VARIABLE_TAG})
RESERVED_TERM_TAGS = TERM_LEAF_TAGS

LET_CONSTRUCTORS_KEY = "__constructors__"
LET_BOUND_VARIABLES_KEY = "__bound_vars__"
LET_FAMILIES_KEY = "__family_catalog__"
LET_BINDERS_KEY = "__binders__"
LET_INTERNAL_KEYS = frozenset(
    {LET_CONSTRUCTORS_KEY, LET_BOUND_VARIABLES_KEY, LET_FAMILIES_KEY, LET_BINDERS_KEY}
)

_LEVEL = re.compile(r"#v(\d+)\Z")


def atom_term(name: str) -> tuple[str, str]:
    """Encode a nullary constant in the public chart representation."""
    return (TERM_ATOM_TAG, name)


def ground_of_chart(value: HeldValue) -> Ground:
    """Read a data value of the chart representation as a ground term.

    The chart spells a nullary constructor as `atom_term` of its label and
    an application as the label followed by its arguments; the ground
    representation of `quivers.qiec.rules` spells the former by its bare
    label. Strings and integers are the same in both.

    Parameters
    ----------
    value : HeldValue
        A data value as the chart holds it.

    Returns
    -------
    Ground
        The ground term.

    Raises
    ------
    TypeError
        If the value is no data value of a deduction.
    """
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, tuple) and value:
        if len(value) == 2 and value[0] == TERM_ATOM_TAG and isinstance(value[1], str):
            return value[1]
        if ground_text(value) is not None:
            return value
        head = value[0]
        if isinstance(head, str):
            return (head, *(ground_of_chart(part) for part in value[1:]))
    raise TypeError(f"{value!r} is no data value of a deduction")


def chart_of_ground(value: Ground) -> HeldValue:
    """Spell a ground term in the chart representation.

    Parameters
    ----------
    value : Ground
        A ground data term.

    Returns
    -------
    HeldValue
        The value as the chart holds it: `ground_of_chart`'s inverse.
    """
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        return atom_term(value)
    if ground_text(value) is not None:
        return value
    return (value[0], *(chart_of_ground(part) for part in value[1:]))


def variable_term(name: str) -> tuple[str, str]:
    """Encode a bound variable in the public chart representation."""
    return (TERM_VARIABLE_TAG, name)


def variable_name(value: object) -> str | None:
    """Return a tagged variable's name, or ``None`` for another term."""
    if (
        isinstance(value, tuple)
        and len(value) == 2
        and value[0] == TERM_VARIABLE_TAG
        and isinstance(value[1], str)
    ):
        return value[1]
    return None


def _binder_variable(term: object, binders: frozenset[str]) -> str | None:
    """The variable a binder node binds, or ``None`` for another term.

    Parameters
    ----------
    term : object
        A term.
    binders : frozenset of str
        The deduction's binder constructors.

    Returns
    -------
    str or None
        The bound name.
    """
    if (
        isinstance(term, tuple)
        and len(term) >= 3
        and term[0] in binders
        and variable_name(term[1]) is not None
    ):
        return variable_name(term[1])
    return None


def _names(term: object) -> frozenset[str]:
    """Every variable name written in a term, bound or free.

    Parameters
    ----------
    term : object
        The term.

    Returns
    -------
    frozenset of str
        The names.
    """
    name = variable_name(term)
    if name is not None:
        return frozenset({name})
    if not isinstance(term, tuple):
        return frozenset()
    return frozenset().union(*(_names(x) for x in term))


def free_variables(term: object, binders: frozenset[str]) -> frozenset[str]:
    """The names of the variables free in a term.

    Parameters
    ----------
    term : object
        The term.
    binders : frozenset of str
        The deduction's binder constructors.

    Returns
    -------
    frozenset of str
        The free names.
    """
    name = variable_name(term)
    if name is not None:
        return frozenset({name})
    if not isinstance(term, tuple):
        return frozenset()
    bound = _binder_variable(term, binders)
    if bound is not None:
        inner = frozenset().union(*(free_variables(x, binders) for x in term[2:]))
        return inner - {bound}
    return frozenset().union(*(free_variables(x, binders) for x in term))


def canonical(term: object, binders: frozenset[str]) -> object:
    """Rename every bound variable of a term to the name of its level.

    The levels start above every level name free in the term, so no free
    variable is captured, and alpha-equivalent terms with the same free
    variables become identical.

    Parameters
    ----------
    term : object
        The term.
    binders : frozenset of str
        The deduction's binder constructors.

    Returns
    -------
    object
        The level-canonical term.
    """
    levels = [
        int(found.group(1))
        for found in (_LEVEL.match(name) for name in free_variables(term, binders))
        if found is not None
    ]
    base = max(levels, default=-1) + 1

    def walk(current: object, renaming: dict[str, str], depth: int) -> object:
        """Rename under the binders passed so far.

        Parameters
        ----------
        current : object
            The subterm.
        renaming : dict of str to str
            Bound names in scope to their level names.
        depth : int
            The level of the next binder.

        Returns
        -------
        object
            The renamed subterm.
        """
        name = variable_name(current)
        if name is not None:
            return variable_term(renaming.get(name, name))
        if not isinstance(current, tuple):
            return current
        bound = _binder_variable(current, binders)
        if bound is not None:
            fresh = level_name(depth)
            inner = {**renaming, bound: fresh}
            return (
                current[0],
                variable_term(fresh),
                *(walk(x, inner, depth + 1) for x in current[2:]),
            )
        return tuple(walk(x, renaming, depth) for x in current)

    return walk(term, {}, base)


def substitute(
    term: object, target: object, value: object, binders: frozenset[str]
) -> object:
    """Capture-avoiding substitution on a deduction term.

    A variable target is replaced at its free occurrences: a binder that
    binds the same name shadows it, and a binder whose variable is free in
    the value is renamed apart first. Any other target is replaced at
    every subterm equal to it. The result is level-canonical.

    Parameters
    ----------
    term : object
        The term substituted in.
    target : object
        The variable or subterm replaced.
    value : object
        Its replacement.
    binders : frozenset of str
        The deduction's binder constructors.

    Returns
    -------
    object
        The substituted, level-canonical term.
    """
    target_name = variable_name(target)
    avoid = free_variables(value, binders)
    used = _names(term) | _names(value)
    names: Iterator[str] = (
        name for name in (f"#s{i}" for i in itertools.count()) if name not in used
    )

    def rename(current: object, old: str, new: str) -> object:
        """Rename the free occurrences of one variable.

        Parameters
        ----------
        current : object
            The subterm.
        old, new : str
            The names.

        Returns
        -------
        object
            The renamed subterm.
        """
        if variable_name(current) == old:
            return variable_term(new)
        if not isinstance(current, tuple):
            return current
        if _binder_variable(current, binders) == old:
            return current
        return tuple(rename(x, old, new) for x in current)

    def walk(current: object) -> object:
        """Substitute in a subterm.

        Parameters
        ----------
        current : object
            The subterm.

        Returns
        -------
        object
            The substituted subterm.
        """
        if current == target:
            return value
        if not isinstance(current, tuple):
            return current
        bound = _binder_variable(current, binders)
        if bound is None:
            return tuple(walk(x) for x in current)
        if target_name is not None and bound == target_name:
            return current
        body = current[2:]
        if bound in avoid:
            fresh = next(names)
            body = tuple(rename(x, bound, fresh) for x in body)
            bound = fresh
        return (current[0], variable_term(bound), *(walk(x) for x in body))

    return canonical(walk(term), binders)


__all__ = [
    "LET_BINDERS_KEY",
    "LET_BOUND_VARIABLES_KEY",
    "LET_CONSTRUCTORS_KEY",
    "LET_INTERNAL_KEYS",
    "LET_FAMILIES_KEY",
    "RESERVED_TERM_TAGS",
    "TERM_ATOM_TAG",
    "TERM_LEAF_TAGS",
    "TERM_VARIABLE_TAG",
    "atom_term",
    "canonical",
    "free_variables",
    "substitute",
    "variable_name",
    "variable_term",
]
