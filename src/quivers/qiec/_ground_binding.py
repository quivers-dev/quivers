"""Substitution on the ground values of an index sort with binders.

A sort whose `UserIndexSort.binding_fields` say that an argument of a
constructor binds variables holds terms with de Bruijn indices: a variable
is a term of one of the sort's `UserIndexSort.variable_constructors`,
``(label, i)`` as a ground value, naming the ``i``-th variable bound
around it counted from the innermost, and an argument that binds ``k``
variables is a body in the scope extended by ``k``. Equal values are
alpha-equivalent terms, so a chart that keys items by their values keys
them up to renaming of bound variables.

This module gives the operations on ground values that
`quivers.qiec.types.instantiate_indices` gives on closed index terms, so
an engine that holds items as ground values substitutes as the checker
does: `instantiate` (a body at values, under binders), `abstract` (the
inverse a pattern in the sense of Miller computes), `shift`, and
`free_variables`. Each costs time linear in the size of its input and its
output.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache

from quivers.qiec.kinds import UserIndexSort

type Ground = int | str | tuple["Ground", ...]
"""A ground index value: a number, a nullary constructor's label or a string
head, or a constructor applied to its arguments."""


@lru_cache(maxsize=256)
def _layout(sort: UserIndexSort) -> tuple[dict[str, tuple[int, ...]], frozenset[str]]:
    """The binding counts of a sort's constructors and its variable labels.

    Parameters
    ----------
    sort : UserIndexSort
        The sort.

    Returns
    -------
    tuple[dict[str, tuple[int, ...]], frozenset[str]]
        For each constructor that binds, how many variables each argument
        binds; and the labels of the variable constructors.
    """
    binders: dict[str, tuple[int, ...]] = {}
    for constructor, _, _ in sort.binding_fields:
        name = sort.constructors[constructor]
        binders[name] = sort.binds(name)
    variables = frozenset(
        sort.constructors[index] for index in sort.variable_constructors
    )
    return binders, variables


def _variable(term: Ground, variables: frozenset[str]) -> tuple[str, int] | None:
    """Read a variable term.

    Parameters
    ----------
    term : Ground
        A value.
    variables : frozenset[str]
        The sort's variable labels.

    Returns
    -------
    tuple[str, int] | None
        Its label and index, or ``None`` for any other value.
    """
    if (
        isinstance(term, tuple)
        and len(term) == 2
        and term[0] in variables
        and isinstance(term[1], int)
    ):
        label = term[0]
        assert isinstance(label, str)
        return label, term[1]
    return None


def _map_free(
    term: Ground,
    sort: UserIndexSort,
    replace: Callable[[str, int, int], Ground | None],
) -> Ground | None:
    """Rebuild a value, replacing each free variable.

    Parameters
    ----------
    term : Ground
        The value.
    sort : UserIndexSort
        Its sort.
    replace : Callable[[str, int, int], Ground | None]
        Given a free variable's label, its index counted outside the value,
        and the number of variables bound between the root and the
        occurrence, the value to put there, or ``None`` to fail.

    Returns
    -------
    Ground | None
        The rebuilt value, or ``None`` when a replacement failed.
    """
    binders, variables = _layout(sort)

    def walk(node: Ground, crossed: int) -> Ground | None:
        """Rebuild one subterm, replacing its free variables.

        Parameters
        ----------
        node : Ground
            The subterm.
        crossed : int
            The variables bound between the root and the subterm.

        Returns
        -------
        Ground | None
            The rebuilt subterm, or ``None`` when a replacement failed.
        """
        found = _variable(node, variables)
        if found is not None:
            label, index = found
            if index < crossed:
                return node
            return replace(label, index - crossed, crossed)
        if not isinstance(node, tuple) or not node:
            return node
        head = node[0]
        counts = binders.get(head) if isinstance(head, str) else None
        parts: list[Ground] = [head]
        for position, argument in enumerate(node[1:]):
            rebuilt = walk(argument, crossed + (counts[position] if counts else 0))
            if rebuilt is None:
                return None
            parts.append(rebuilt)
        return tuple(parts)

    return walk(term, 0)


def shift(term: Ground, amount: int, sort: UserIndexSort) -> Ground:
    """Move a value under ``amount`` more binders.

    Parameters
    ----------
    term : Ground
        The value.
    amount : int
        How many variables are bound around it anew; at least zero.
    sort : UserIndexSort
        Its sort.

    Returns
    -------
    Ground
        The value with each free variable's index raised by ``amount``.
    """
    if not amount:
        return term
    shifted = _map_free(
        term, sort, lambda label, index, crossed: (label, index + amount + crossed)
    )
    assert shifted is not None
    return shifted


def instantiate(
    body: Ground, values: Sequence[Ground], depth: int, sort: UserIndexSort
) -> Ground:
    """Instantiate a body at values, under ``depth`` binders.

    Parameters
    ----------
    body : Ground
        The body: its innermost ``len(values)`` variables are its
        parameters, the last innermost, and its further free variables
        lie outside every binder of the item.
    values : Sequence[Ground]
        One value per parameter, outermost first, each a term under the
        ``depth`` binders of the occurrence.
    depth : int
        The number of variables bound around the occurrence.
    sort : UserIndexSort
        The sort.

    Returns
    -------
    Ground
        The body with each parameter replaced by its value and each
        further free variable moved under the ``depth`` binders.
    """
    count = len(values)

    def replace(label: str, index: int, crossed: int) -> Ground:
        """The value of one free variable of the body.

        Parameters
        ----------
        label : str
            The variable's constructor.
        index : int
            Its index counted outside the body.
        crossed : int
            The binders between the body's root and the occurrence.

        Returns
        -------
        Ground
            A parameter's value moved under those binders, or a further
            variable moved under the occurrence's binders.
        """
        if index < count:
            return shift(values[count - 1 - index], crossed, sort)
        return (label, index - count + depth + crossed)

    found = _map_free(body, sort, replace)
    assert found is not None
    return found


def abstract(
    value: Ground, parameters: Sequence[int], depth: int, sort: UserIndexSort
) -> Ground | None:
    """The body a pattern ``A[x_1, ..., x_n]`` binds when it matches a value.

    Parameters
    ----------
    value : Ground
        The matched value, a term under the ``depth`` binders of the
        occurrence.
    parameters : Sequence[int]
        The distinct indices, counted at the occurrence, of the variables
        the pattern applies its variable to, outermost parameter first: an
        index below ``depth`` names a variable bound around the occurrence,
        and any other a free variable of the item, which the body then
        does not mention free.
    depth : int
        The number of variables bound around the occurrence.
    sort : UserIndexSort
        The sort.

    Returns
    -------
    Ground | None
        The body whose instantiation at those variables is ``value`` and
        which has no free occurrence of them, or ``None`` when ``value``
        mentions another variable bound around the occurrence, so that no
        body has it as an instance.
    """
    count = len(parameters)
    position = {index: offset for offset, index in enumerate(parameters)}

    def replace(label: str, index: int, crossed: int) -> Ground | None:
        """The body's variable for one free variable of the value.

        Parameters
        ----------
        label : str
            The variable's constructor.
        index : int
            Its index counted outside the value.
        crossed : int
            The binders between the value's root and the occurrence.

        Returns
        -------
        Ground | None
            The parameter it is, a further variable moved out from under
            the occurrence's binders, or ``None`` for a bound variable that
            is no parameter.
        """
        offset = position.get(index)
        if offset is not None:
            return (label, count - 1 - offset + crossed)
        if index < depth:
            return None
        return (label, index - depth + count + crossed)

    return _map_free(value, sort, replace)


def free_variables(term: Ground, sort: UserIndexSort) -> frozenset[int]:
    """The free variables of a value.

    Parameters
    ----------
    term : Ground
        The value.
    sort : UserIndexSort
        Its sort.

    Returns
    -------
    frozenset[int]
        Their indices counted outside the value.
    """
    found: set[int] = set()

    def note(label: str, index: int, crossed: int) -> Ground:
        """Record one free variable and keep it.

        Parameters
        ----------
        label : str
            The variable's constructor.
        index : int
            Its index counted outside the value.
        crossed : int
            The binders between the value's root and the occurrence.

        Returns
        -------
        Ground
            The variable unchanged.
        """
        found.add(index)
        return (label, index + crossed)

    _map_free(term, sort, note)
    return frozenset(found)


__all__ = ["abstract", "free_variables", "instantiate", "shift"]
