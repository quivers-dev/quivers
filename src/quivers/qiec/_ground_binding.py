"""Substitution on the ground values of an index sort with binders.

A sort whose `UserIndexSort.binding_fields` say that an argument of a
constructor binds variables holds terms with de Bruijn indices: a variable
is a term of one of the sort's `UserIndexSort.variable_constructors`,
``(label, i)`` as a ground value, naming the ``i``-th variable bound
around it counted from the innermost, a field among the sort's
`UserIndexSort.reference_fields` names a variable by its index ``i``
alone, and an argument that binds ``k`` variables is a body in the scope
extended by ``k``. Equal values are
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
def _layout(
    sort: UserIndexSort,
) -> tuple[dict[str, tuple[int, ...]], frozenset[str], dict[str, tuple[bool, ...]]]:
    """The binding counts, variable labels, and reference fields of a sort.

    Parameters
    ----------
    sort : UserIndexSort
        The sort.

    Returns
    -------
    tuple[dict[str, tuple[int, ...]], frozenset[str], dict[str, tuple[bool, ...]]]
        For each constructor that binds, how many variables each argument
        binds; the labels of the variable constructors; and for each
        constructor with a reference field, which arguments are ones.
    """
    binders: dict[str, tuple[int, ...]] = {}
    for constructor, _, _ in sort.binding_fields:
        name = sort.constructors[constructor]
        binders[name] = sort.binds(name)
    variables = frozenset(
        sort.constructors[index] for index in sort.variable_constructors
    )
    references: dict[str, tuple[bool, ...]] = {}
    for constructor, _ in sort.reference_fields:
        name = sort.constructors[constructor]
        references[name] = sort.references(name)
    return binders, variables, references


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
    replace: Callable[[str | None, int, int], Ground | None],
) -> Ground | None:
    """Rebuild a value, replacing each free variable.

    A free variable occurs as a variable term or as the value of a
    reference field (`quivers.qiec.kinds.UserIndexSort.reference_fields`).
    Its replacement is a number, the index of the variable that stands
    there instead, or, at a variable term, a term.

    Parameters
    ----------
    term : Ground
        The value.
    sort : UserIndexSort
        Its sort.
    replace : Callable[[str | None, int, int], Ground | None]
        Given the label of a free variable's constructor, or ``None`` at a
        reference field, its index counted outside the value, and the
        number of variables bound between the root and the occurrence,
        the index of the variable to put there, the term to put there, or
        ``None`` to fail.

    Returns
    -------
    Ground | None
        The rebuilt value, or ``None`` when a replacement failed.
    """
    binders, variables, references = _layout(sort)

    def reference(index: int, crossed: int) -> Ground | None:
        """The rebuilt value of a reference field.

        Parameters
        ----------
        index : int
            The field's value.
        crossed : int
            The variables bound between the root and the field.

        Returns
        -------
        Ground | None
            The index it names after the replacement, or ``None`` when the
            replacement failed.
        """
        if index < crossed:
            return index
        image = replace(None, index - crossed, crossed)
        assert image is None or isinstance(image, int)
        return image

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
            image = replace(label, index - crossed, crossed)
            return (label, image) if isinstance(image, int) else image
        if not isinstance(node, tuple) or not node:
            return node
        head = node[0]
        counts = binders.get(head) if isinstance(head, str) else None
        flags = references.get(head) if isinstance(head, str) else None
        parts: list[Ground] = [head]
        for position, argument in enumerate(node[1:]):
            inner = crossed + (counts[position] if counts else 0)
            rebuilt = (
                reference(argument, inner)
                if flags is not None and flags[position] and isinstance(argument, int)
                else walk(argument, inner)
            )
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
        term, sort, lambda _label, index, crossed: index + amount + crossed
    )
    assert shifted is not None
    return shifted


def instantiate(
    body: Ground,
    values: Sequence[Ground],
    labels: Sequence[str],
    depth: int,
    sort: UserIndexSort,
) -> Ground | None:
    """Instantiate a body at values, under ``depth`` binders.

    Each parameter is a variable of the sort its label constructs. The
    body is ill-sorted at a parameter it names otherwise, as a variable of
    another sort or at a reference field, and then has no instance: no
    term of the parameter's sort can stand there.

    Parameters
    ----------
    body : Ground
        The body: its innermost ``len(values)`` variables are its
        parameters, the last innermost, and its further free variables
        lie outside every binder of the item.
    values : Sequence[Ground]
        One value per parameter, outermost first, each a term under the
        ``depth`` binders of the occurrence.
    labels : Sequence[str]
        The variable constructor of each parameter, outermost first.
    depth : int
        The number of variables bound around the occurrence.
    sort : UserIndexSort
        The sort.

    Returns
    -------
    Ground | None
        The body with each parameter replaced by its value and each
        further free variable moved under the ``depth`` binders, or
        ``None`` when the body names a parameter other than as a variable
        of its sort.
    """
    count = len(values)

    def replace(label: str | None, index: int, crossed: int) -> Ground | None:
        """The value of one free variable of the body.

        Parameters
        ----------
        label : str or None
            The occurrence's variable constructor, ``None`` at a reference
            field.
        index : int
            Its index counted outside the body.
        crossed : int
            The binders between the body's root and the occurrence.

        Returns
        -------
        Ground | None
            A parameter's value moved under those binders, ``None`` for a
            parameter named other than as a variable of its sort, or the
            index of a further variable moved under the occurrence's
            binders.
        """
        if index < count:
            if label != labels[count - 1 - index]:
                return None
            return shift(values[count - 1 - index], crossed, sort)
        return index - count + depth + crossed

    return _map_free(body, sort, replace)


def abstract(
    value: Ground,
    parameters: Sequence[int],
    labels: Sequence[str],
    depth: int,
    sort: UserIndexSort,
) -> Ground | None:
    """The body a pattern ``A[x_1, ..., x_n]`` binds when it matches a value.

    The body's instance at the variables is the value only when the value
    names each of them as a variable of its parameter's sort
    (`instantiate`), so a value that names one otherwise has no body.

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
    labels : Sequence[str]
        The variable constructor of each parameter, outermost first.
    depth : int
        The number of variables bound around the occurrence.
    sort : UserIndexSort
        The sort.

    Returns
    -------
    Ground | None
        The body whose instantiation at those variables is ``value`` and
        which has no free occurrence of them, or ``None`` when ``value``
        mentions another variable bound around the occurrence or names one
        of the variables other than as a variable of its parameter's sort,
        so that no body has it as an instance.
    """
    count = len(parameters)
    position = {index: offset for offset, index in enumerate(parameters)}

    def replace(label: str | None, index: int, crossed: int) -> Ground | None:
        """The body's variable for one free variable of the value.

        Parameters
        ----------
        label : str or None
            The occurrence's variable constructor, ``None`` at a reference
            field.
        index : int
            Its index counted outside the value.
        crossed : int
            The binders between the value's root and the occurrence.

        Returns
        -------
        Ground | None
            The parameter it is, a further variable moved out from under
            the occurrence's binders, or ``None`` for a bound variable that
            is no parameter or a parameter named other than as a variable
            of its sort.
        """
        offset = position.get(index)
        if offset is not None:
            if label != labels[offset]:
                return None
            return count - 1 - offset + crossed
        if index < depth:
            return None
        return index - depth + count + crossed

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

    def note(_label: str | None, index: int, crossed: int) -> Ground:
        """Record one free variable and keep it.

        Parameters
        ----------
        _label : str or None
            The occurrence's variable constructor, unused.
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
        return index + crossed

    _map_free(term, sort, note)
    return frozenset(found)


__all__ = ["abstract", "free_variables", "instantiate", "shift"]
