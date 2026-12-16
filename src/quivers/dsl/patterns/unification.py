"""First-order unification over QIEC static terms.

Constructor applications infer the static arguments they omit by
unification over the constructor's telescope (Pottier 2014, restricted to
static telescopes). The unknowns are *metavariables*: type, index, and
effect variables whose names begin with ``?``, which no authored name can
spell. A solution maps each metavariable's name to a static term.

Index arithmetic is solved only where it is a shift: a sum of one
metavariable and a constant against a term the constant can be taken
from. Everything else is structural.
"""

from __future__ import annotations

from collections.abc import Mapping

from quivers.qiec.kinds import EffectBinder, IndexBinder, Telescope, TypeBinder
from quivers.qiec.substitution import (
    StaticSubstitution,
    instantiate_telescope,
    substitute_static,
)
from quivers.qiec.types import (
    AbstractAxisExtent,
    EffectRef,
    EffectVariable,
    FunctionType,
    IndexConstructor,
    IndexLiteral,
    IndexProduct,
    IndexSum,
    IndexVariable,
    ShapeIndex,
    StaticArgument,
    TypeApplication,
    TypeVariable,
    multiply_indices,
    shift_index,
)


META = "?"
"""The prefix that marks a metavariable's name."""


type Solution = dict[str, StaticArgument]
"""Metavariable names and the static terms they are solved to."""


class _StaticInference:
    """An application of a telescope whose static arguments are inferred."""

    def __init__(self, telescope: Telescope) -> None:
        self.arguments = metavariables(telescope, "argument.")
        self.substitution = instantiate_telescope(telescope, self.arguments)
        self.solution: Solution = {}

    def instantiate(self, term: StaticArgument) -> StaticArgument:
        """Freshen formal binders and apply solutions known so far."""
        return apply(substitute_static(term, self.substitution), self.solution)

    def constrain(self, formal: StaticArgument, actual: StaticArgument) -> bool:
        """Learn from one equation, retaining the current solution on failure."""
        previous = self.solution.copy()
        if unify(formal, actual, self.solution):
            return True
        self.solution = previous
        return False

    def resolved(self) -> tuple[StaticArgument, ...]:
        """Return the arguments, including any still-unsolved metavariables."""
        return tuple(apply(argument, self.solution) for argument in self.arguments)


def metavariables(telescope: Telescope, prefix: str) -> tuple[StaticArgument, ...]:
    """One fresh metavariable per binder of a telescope.

    Parameters
    ----------
    telescope : Telescope
        The binders.
    prefix : str
        Distinguishes these metavariables from any others in one problem.

    Returns
    -------
    tuple[StaticArgument, ...]
        A variable of each binder's class and classifier, named
        ``?<prefix><position>``.
    """
    variables: list[StaticArgument] = []
    for position, binder in enumerate(telescope):
        name = f"{META}{prefix}{position}"
        if isinstance(binder, TypeBinder):
            variables.append(TypeVariable(name=name, kind=binder.kind))
        elif isinstance(binder, IndexBinder):
            variables.append(IndexVariable(name=name, sort=binder.sort))
        elif isinstance(binder, EffectBinder):
            variables.append(EffectVariable(name=name))
    return tuple(variables)


def _meta_name(term: StaticArgument) -> str | None:
    """The name of a metavariable, or ``None`` for any other term.

    Parameters
    ----------
    term : StaticArgument
        The term.

    Returns
    -------
    str or None
        The metavariable's name.
    """
    if (
        isinstance(term, TypeVariable | IndexVariable | EffectVariable)
        and term.identity is None
        and term.name.startswith(META)
    ):
        return term.name
    return None


def apply(
    term: StaticArgument, solution: Mapping[str, StaticArgument]
) -> StaticArgument:
    """Substitute a solution into a term.

    Parameters
    ----------
    term : StaticArgument
        The term.
    solution : Mapping[str, StaticArgument]
        The solved metavariables.

    Returns
    -------
    StaticArgument
        The term with every solved metavariable replaced, repeatedly, so
        a solution whose values mention other solved metavariables is
        fully applied.
    """
    types: list[tuple[str, object]] = []
    indices: list[tuple[str, object]] = []
    effects: list[tuple[str, object]] = []
    for name, value in solution.items():
        if isinstance(
            value,
            IndexVariable
            | IndexLiteral
            | AbstractAxisExtent
            | IndexConstructor
            | IndexSum
            | IndexProduct
            | ShapeIndex,
        ):
            indices.append((name, value))
        elif isinstance(value, EffectRef | EffectVariable):
            effects.append((name, value))
        else:
            types.append((name, value))
    substitution = StaticSubstitution(
        types=tuple(types),  # type: ignore[arg-type]
        indices=tuple(indices),  # type: ignore[arg-type]
        effects=tuple(effects),  # type: ignore[arg-type]
    )
    current = term
    for _ in range(len(solution) + 1):
        following = substitute_static(current, substitution)
        if following == current:
            return current
        current = following
    return current


def unsolved(term: StaticArgument) -> tuple[str, ...]:
    """The metavariables a term still mentions.

    Parameters
    ----------
    term : StaticArgument
        The term.

    Returns
    -------
    tuple[str, ...]
        Their names, in order of first occurrence.
    """
    found: list[str] = []
    _collect(term, found)
    return tuple(dict.fromkeys(found))


def _collect(term: StaticArgument, found: list[str]) -> None:
    """Accumulate the metavariables of a term.

    Parameters
    ----------
    term : StaticArgument
        The term.
    found : list[str]
        The names found so far, extended in place.
    """
    name = _meta_name(term)
    if name is not None:
        found.append(name)
        return
    for child in _children(term):
        _collect(child, found)


def _children(term: StaticArgument) -> tuple[StaticArgument, ...]:
    """A term's immediate static subterms.

    Parameters
    ----------
    term : StaticArgument
        The term.

    Returns
    -------
    tuple[StaticArgument, ...]
        Its subterms.
    """
    if isinstance(term, TypeApplication | EffectRef):
        return tuple(term.arguments)
    if isinstance(term, FunctionType):
        return (term.parameter, term.result)
    if isinstance(term, IndexConstructor):
        return tuple(term.arguments)
    if isinstance(term, IndexSum):
        return tuple(term.terms)
    if isinstance(term, IndexProduct):
        return tuple(term.factors)
    if isinstance(term, ShapeIndex):
        return tuple(term.dimensions)
    return ()


def unify(left: StaticArgument, right: StaticArgument, solution: Solution) -> bool:
    """Extend a solution so two terms become equal.

    Parameters
    ----------
    left : StaticArgument
        One term.
    right : StaticArgument
        The other.
    solution : Solution
        The solution so far, extended in place on success. On failure it
        may hold bindings made before the clash.

    Returns
    -------
    bool
        Whether the terms unify.
    """
    left = apply(left, solution)
    right = apply(right, solution)
    if left == right:
        return True
    for meta, other in ((_meta_name(left), right), (_meta_name(right), left)):
        if meta is not None:
            if meta in unsolved(other):
                return False
            solution[meta] = other
            return True
    if isinstance(left, IndexSum) or isinstance(right, IndexSum):
        return _unify_shift(left, right, solution)
    if isinstance(left, IndexProduct) or isinstance(right, IndexProduct):
        return _unify_factor(left, right, solution)
    if type(left) is not type(right):
        return False
    if isinstance(left, TypeApplication) and isinstance(right, TypeApplication):
        if left.constructor.id != right.constructor.id:
            return False
    elif isinstance(left, EffectRef) and isinstance(right, EffectRef):
        if left.id != right.id:
            return False
    elif isinstance(left, IndexConstructor) and isinstance(right, IndexConstructor):
        if left.name != right.name or left.sort != right.sort:
            return False
    elif isinstance(left, FunctionType) and isinstance(right, FunctionType):
        if left.effects != right.effects:
            return False
    elif not isinstance(left, ShapeIndex):
        return False
    left_children = _children(left)
    right_children = _children(right)
    if len(left_children) != len(right_children):
        return False
    return all(
        unify(a, b, solution)
        for a, b in zip(left_children, right_children, strict=True)
    )


def _unify_shift(
    left: StaticArgument, right: StaticArgument, solution: Solution
) -> bool:
    """Unify where one side is an index sum.

    Parameters
    ----------
    left : StaticArgument
        One term.
    right : StaticArgument
        The other.
    solution : Solution
        The solution, extended in place on success.

    Returns
    -------
    bool
        True when a sum ``?m + c`` meets a term from which ``c`` can be
        subtracted, solving ``?m``; false otherwise, since the terms were
        already found unequal.
    """
    for sum_, other in ((left, right), (right, left)):
        if not isinstance(sum_, IndexSum) or len(sum_.terms) != 1:
            continue
        meta = _meta_name(sum_.terms[0])
        if meta is None:
            continue
        try:
            shifted = shift_index(other, -sum_.constant)  # type: ignore[arg-type]
        except ValueError, TypeError:
            return False
        solution[meta] = shifted
        return True
    return False


def _unify_factor(
    left: StaticArgument, right: StaticArgument, solution: Solution
) -> bool:
    """Unify where one side is a product of sizes.

    The factors the two sides share cancel, since a size is a product of
    positive factors exactly as written; when what is left of one side is
    a single metavariable, it is solved as the product of what is left of
    the other.

    Parameters
    ----------
    left : StaticArgument
        One term.
    right : StaticArgument
        The other.
    solution : Solution
        The solution, extended in place on success.

    Returns
    -------
    bool
        True when cancellation leaves one metavariable to solve; false
        otherwise, since the terms were already found unequal.
    """
    sides = []
    for term in (left, right):
        if isinstance(term, IndexProduct):
            sides.append(list(term.factors))
        elif isinstance(term, IndexVariable):
            sides.append([term])
        else:
            return False
    for factor in list(sides[0]):
        if factor in sides[1]:
            sides[0].remove(factor)
            sides[1].remove(factor)
    for alone, other in ((sides[0], sides[1]), (sides[1], sides[0])):
        if len(alone) != 1 or not other:
            continue
        meta = _meta_name(alone[0])
        if meta is None or meta in {_meta_name(item) for item in other}:
            continue
        solution[meta] = multiply_indices(*other)
        return True
    return False


__all__ = [
    "META",
    "Solution",
    "apply",
    "metavariables",
    "unify",
    "unsolved",
]
