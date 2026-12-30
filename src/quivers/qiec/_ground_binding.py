"""Substitution on the ground values of an index sort with binders.

A sort whose `UserIndexSort.binding_fields` say that an argument of a
constructor binds variables holds terms with de Bruijn indices, numbered
apart for each of its `UserIndexSort.variable_sorts`: a variable is a term
of one of the sort's `UserIndexSort.variable_constructors`, ``(label, i)``
as a ground value, naming the ``i``-th enclosing binder of its own sort
counted from the innermost, and a field among the sort's
`UserIndexSort.reference_fields` names a variable by its index ``i``
alone. An argument that binds variables is a body in the scope extended by
them, and a `BinderDepths` counts the variables of each sort. Equal values are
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

from quivers.qiec._ground_values import Ground, Walk, walked
from quivers.qiec.kinds import BinderDepths, UserIndexSort


@lru_cache(maxsize=4096)
def extend(scope: BinderDepths, bound: BinderDepths) -> BinderDepths:
    """The scope inside a binder.

    Parameters
    ----------
    scope : BinderDepths
        The scope around it.
    bound : BinderDepths
        The variables it binds.

    Returns
    -------
    BinderDepths
        The sum, one count per space.
    """
    return tuple(map(int.__add__, scope, bound))


@lru_cache(maxsize=256)
def _layout(
    sort: UserIndexSort,
) -> tuple[
    dict[str, tuple[BinderDepths, ...]],
    dict[str, int],
    dict[str, tuple[int | None, ...]],
]:
    """The binders, variable constructors, and reference fields of a sort.

    Parameters
    ----------
    sort : UserIndexSort
        The sort.

    Returns
    -------
    tuple[dict[str, tuple[BinderDepths, ...]], dict[str, int], dict[str, tuple[int | None, ...]]]
        For each constructor that binds, the variables each argument binds;
        the space of each variable constructor; and for each constructor
        with a reference field, the space each argument names a variable of.
    """
    binders = {
        name: sort.binds(name)
        for name in {sort.constructors[field[0]] for field in sort.binding_fields}
    }
    variables = {
        sort.constructors[constructor]: space
        for constructor, space in sort.variable_constructors
    }
    references = {
        name: sort.references(name)
        for name in {sort.constructors[field[0]] for field in sort.reference_fields}
    }
    return binders, variables, references


def variable_spaces(sort: UserIndexSort, labels: Sequence[str]) -> tuple[int, ...]:
    """The space of each variable constructor of a list.

    Parameters
    ----------
    sort : UserIndexSort
        The sort.
    labels : Sequence[str]
        Variable constructors of it.

    Returns
    -------
    tuple[int, ...]
        One space per constructor.
    """
    spaces = _layout(sort)[1]
    return tuple(spaces[label] for label in labels)


def parameter_indices(spaces: Sequence[int]) -> tuple[int, ...]:
    """The index each parameter of a body has in it.

    Parameters
    ----------
    spaces : Sequence[int]
        The space of each parameter, outermost first.

    Returns
    -------
    tuple[int, ...]
        For each parameter, how many later ones share its space.
    """
    return tuple(
        sum(later == space for later in spaces[position + 1 :])
        for position, space in enumerate(spaces)
    )


def _map_free(
    term: Ground,
    sort: UserIndexSort,
    replace: Callable[[int, int, BinderDepths], Ground | None],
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
    replace : Callable[[int, int, BinderDepths], Ground | None]
        Given the space of a free variable, its index counted outside the
        value, and the variables bound between the root and the occurrence,
        the index of the variable to put there, the term to put there, or
        ``None`` to fail.

    Returns
    -------
    Ground | None
        The rebuilt value, or ``None`` when a replacement failed.
    """
    binders, variables, references = _layout(sort)

    def walk(node: Ground, crossed: BinderDepths) -> Walk[Ground | None]:
        """Rebuild one subterm, replacing its free variables.

        Parameters
        ----------
        node : Ground
            The subterm.
        crossed : BinderDepths
            The variables bound between the root and the subterm.

        Yields
        ------
        Walk of Ground or None
            The walk of each argument, in order.

        Returns
        -------
        Ground | None
            The rebuilt subterm, or ``None`` when a replacement failed.
        """
        if not isinstance(node, tuple) or not node:
            return node
        head = node[0]
        label = head if isinstance(head, str) else ""
        space = variables.get(label)
        if space is not None and len(node) == 2 and isinstance(node[1], int):
            index = node[1]
            if index < crossed[space]:
                return node
            image = replace(space, index - crossed[space], crossed)
            return (head, image) if isinstance(image, int) else image
        scopes = binders.get(label)
        named = references.get(label)
        parts: list[Ground] = [head]
        for position, argument in enumerate(node[1:]):
            inner = extend(crossed, scopes[position]) if scopes else crossed
            own = named[position] if named else None
            rebuilt: Ground | None
            if own is None or not isinstance(argument, int):
                rebuilt = yield walk(argument, inner)
            elif argument < inner[own]:
                rebuilt = argument
            else:
                rebuilt = replace(own, argument - inner[own], inner)
                assert rebuilt is None or isinstance(rebuilt, int)
            if rebuilt is None:
                return None
            parts.append(rebuilt)
        return tuple(parts)

    return walked(walk(term, sort.empty_scope))


def shift(term: Ground, amount: BinderDepths, sort: UserIndexSort) -> Ground:
    """Move a value under more binders.

    Parameters
    ----------
    term : Ground
        The value.
    amount : BinderDepths
        The variables bound around it anew.
    sort : UserIndexSort
        Its sort.

    Returns
    -------
    Ground
        The value with each free variable's index raised by the number of
        new variables of its sort.
    """
    if not any(amount):
        return term
    shifted = _map_free(
        term,
        sort,
        lambda space, index, crossed: index + amount[space] + crossed[space],
    )
    assert shifted is not None
    return shifted


def instantiate(
    body: Ground,
    values: Sequence[Ground],
    labels: Sequence[str],
    depth: BinderDepths,
    sort: UserIndexSort,
) -> Ground:
    """Instantiate a body at values, under the binders of an occurrence.

    Each parameter is a variable of the sort its label constructs, so it
    occurs in the body as a variable term and never at a reference field,
    which names a variable of an index sort.

    Parameters
    ----------
    body : Ground
        The body: the innermost variables of each sort are its parameters
        of that sort, the last innermost, and its further free variables
        lie outside every binder of the item.
    values : Sequence[Ground]
        One value per parameter, outermost first, each a term under the
        binders of the occurrence.
    labels : Sequence[str]
        The variable constructor of each parameter, outermost first.
    depth : BinderDepths
        The variables bound around the occurrence.
    sort : UserIndexSort
        The sort.

    Returns
    -------
    Ground
        The body with each parameter replaced by its value and each
        further free variable moved under the occurrence's binders.
    """
    spaces = variable_spaces(sort, labels)
    parameters = dict(
        zip(zip(spaces, parameter_indices(spaces), strict=True), values, strict=True)
    )
    counts = tuple(spaces.count(space) for space in range(len(depth)))

    def replace(space: int, index: int, crossed: BinderDepths) -> Ground:
        """The value of one free variable of the body.

        Parameters
        ----------
        space : int
            The variable's space.
        index : int
            Its index counted outside the body.
        crossed : BinderDepths
            The variables bound between the body's root and the occurrence.

        Returns
        -------
        Ground
            A parameter's value moved under those binders, or the index of
            a further variable moved under the occurrence's binders.
        """
        value = parameters.get((space, index))
        if value is None:
            return index - counts[space] + depth[space] + crossed[space]
        return shift(value, crossed, sort)

    instance = _map_free(body, sort, replace)
    assert instance is not None
    return instance


def abstract(
    value: Ground,
    parameters: Sequence[int],
    labels: Sequence[str],
    depth: BinderDepths,
    sort: UserIndexSort,
) -> Ground | None:
    """The body a pattern ``A[x_1, ..., x_n]`` binds when it matches a value.

    The inverse of `instantiate` at variables.

    Parameters
    ----------
    value : Ground
        The matched value, a term under the binders of the occurrence.
    parameters : Sequence[int]
        The index, counted at the occurrence in its own space, of each
        variable the pattern applies its variable to, outermost parameter
        first and distinct within a space: an index below the space's
        count in ``depth`` names a variable bound around the occurrence,
        and any other a free variable of the item, which the body then
        does not mention free.
    labels : Sequence[str]
        The variable constructor of each parameter, outermost first.
    depth : BinderDepths
        The variables bound around the occurrence.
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
    spaces = variable_spaces(sort, labels)
    position = dict(
        zip(
            zip(spaces, parameters, strict=True),
            parameter_indices(spaces),
            strict=True,
        )
    )
    counts = tuple(spaces.count(space) for space in range(len(depth)))

    def replace(space: int, index: int, crossed: BinderDepths) -> int | None:
        """The body's variable for one free variable of the value.

        Parameters
        ----------
        space : int
            The variable's space.
        index : int
            Its index counted outside the value.
        crossed : BinderDepths
            The variables bound between the value's root and the occurrence.

        Returns
        -------
        int | None
            The parameter it is, a further variable moved out from under
            the occurrence's binders, or ``None`` for a bound variable that
            is no parameter.
        """
        parameter = position.get((space, index))
        if parameter is not None:
            return parameter + crossed[space]
        if index < depth[space]:
            return None
        return index - depth[space] + counts[space] + crossed[space]

    return _map_free(value, sort, replace)


def free_variables(term: Ground, sort: UserIndexSort) -> frozenset[tuple[int, int]]:
    """The free variables of a value.

    Parameters
    ----------
    term : Ground
        The value.
    sort : UserIndexSort
        Its sort.

    Returns
    -------
    frozenset[tuple[int, int]]
        The space and index of each, its index counted outside the value.
    """
    found: set[tuple[int, int]] = set()

    def note(space: int, index: int, crossed: BinderDepths) -> int:
        """Record one free variable and keep it.

        Parameters
        ----------
        space : int
            The variable's space.
        index : int
            Its index counted outside the value.
        crossed : BinderDepths
            The variables bound between the value's root and the occurrence.

        Returns
        -------
        int
            The variable unchanged.
        """
        found.add((space, index))
        return index + crossed[space]

    _map_free(term, sort, note)
    return frozenset(found)


def within_scope(term: Ground, sort: UserIndexSort, space: int, limit: int) -> bool:
    """Whether every variable of one space names a binder in scope.

    Parameters
    ----------
    term : Ground
        The value.
    sort : UserIndexSort
        Its sort.
    space : int
        The space of the variables to test.
    limit : int
        How many variables of that space are in scope around the value.

    Returns
    -------
    bool
        True when each such index is at least zero and below the limit plus
        the variables bound between the value's root and the occurrence.
    """
    binders, variables, references = _layout(sort)
    pending: list[tuple[Ground, int]] = [(term, limit)]
    while pending:
        node, scope = pending.pop()
        if not isinstance(node, tuple) or not node:
            continue
        label = node[0] if isinstance(node[0], str) else ""
        own = variables.get(label)
        if own is not None and len(node) == 2 and isinstance(node[1], int):
            if own == space and not 0 <= node[1] < scope:
                return False
            continue
        scopes = binders.get(label)
        named = references.get(label)
        for position, argument in enumerate(node[1:]):
            inner = scope + scopes[position][space] if scopes else scope
            if named and named[position] is not None and isinstance(argument, int):
                if named[position] == space and not 0 <= argument < inner:
                    return False
            else:
                pending.append((argument, inner))
    return True


__all__ = [
    "abstract",
    "extend",
    "free_variables",
    "instantiate",
    "parameter_indices",
    "shift",
    "variable_spaces",
    "within_scope",
]
