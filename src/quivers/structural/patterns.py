"""Second-order patterns: matching, instantiation, and Miller unification.

A pattern is a term of a binding signature that may contain
*metavariables* of context arity, written ``M[x, y]``: an unknown term in
the scope of ``k`` extra variables, instantiated by second-order
substitution [@fiore2010second]. The left side of an equation or rule is
in Miller's pattern fragment when every metavariable occurrence is applied
to distinct variables bound inside the pattern [@miller1991logic]; then
matching a term against it has at most one solution and unification of two
patterns has a most general unifier when one exists.

Patterns use the de Bruijn discipline of `quivers.structural.signature`: a
`PatternVariable` refers to a binder of the pattern by index, counting
from the innermost. A metavariable's solution is a `Solution`, a term in
the context of the matched redex extended by the metavariable's arity, so
``M[N]`` instantiates it with `quivers.structural.binding.instantiate`.

A metavariable may also stand at a data position, as the ``n`` of
``Const(n, A)``: it is a *data metavariable*, of the data sort of that
position, and takes no arguments. Matching binds it to the data value
there, so its solution's body is that value; it unifies with a data value
by equality, type included; and instantiation puts the value back. A
metavariable is a data metavariable everywhere or nowhere: one used at a
data position and at a term position is refused.

Unification is computed in a locally nameless form: while it descends
under a binder it opens the binder's variables as `FreeVariable` names, so
a variable never changes its name as it moves between depths.
"""

from __future__ import annotations

import ast
import itertools
import re
from collections.abc import Iterator, Mapping, Sequence
from typing import Literal

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, ValueModel
from quivers.structural.binding import (
    BOUND_VAR,
    free_variables,
    instantiate,
)
from quivers.structural.signature import (
    DataLeaf,
    Signature,
    Substitution,
    Term,
    TermArg,
    bound_var,
    substitute,
)


class PatternError(ValueError):
    """A pattern is ill-formed, ill-sorted, or outside the pattern fragment."""


# ---------------------------------------------------------------------------
# patterns


class PatternVariable(dx.Model):
    """A variable bound inside a pattern, by de Bruijn index.

    Parameters
    ----------
    index : int
        The index, counting from the innermost enclosing binder.
    """

    index: int


class FreeVariable(dx.Model):
    """A variable opened by unification under a binder.

    Parameters
    ----------
    name : int
        Its identity, unique in one unification problem.
    """

    name: int


class Metavariable(ValueModel):
    """A metavariable applied to arguments: ``M[a_1, ..., a_k]``.

    Parameters
    ----------
    name : str
        The metavariable.
    args : tuple of Pattern
        The terms its bound variables are replaced by.
    """

    name: str
    args: tuple = dx.field(default=(), opaque=True, extras=OPAQUE_BY_VALUE)


class PatternApplication(ValueModel):
    """A constructor applied to patterns and data leaves.

    Parameters
    ----------
    op : str
        The constructor.
    args : tuple
        Its arguments; an argument that binds variables is a pattern in
        the extended scope.
    """

    op: str
    args: tuple = dx.field(default=(), opaque=True, extras=OPAQUE_BY_VALUE)


type Pattern = PatternVariable | FreeVariable | Metavariable | PatternApplication
"""A second-order pattern."""

type PatternArgument = Pattern | DataLeaf
"""An argument of a pattern application."""


class MetaSort(dx.Model):
    """The type of a metavariable: the sorts of its arguments and of its body.

    Parameters
    ----------
    arguments : tuple of str
        The sort of each bound variable, outermost first.
    result : str
        The sort of the body.
    """

    arguments: tuple[str, ...] = ()
    result: str


class Solution(ValueModel):
    """The value of a metavariable: a body in the scope of ``arity`` variables.

    Parameters
    ----------
    arity : int
        The number of variables the body binds; the last is index 0.
    body : Term or DataLeaf
        The body, in the matched redex's context extended by ``arity``;
        for a data metavariable, the data value, with ``arity`` zero.
    """

    arity: int
    body: Term | DataLeaf = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    def same(self, other: Solution) -> bool:
        """Whether two solutions are equal, a data value's type included.

        Parameters
        ----------
        other : Solution
            The other solution.

        Returns
        -------
        bool
            ``True`` when both bind the same number of variables and have
            equal bodies; data bodies must also have the same type, so
            ``1`` and ``True`` differ.
        """
        if self.arity != other.arity:
            return False
        if isinstance(self.body, Term) or isinstance(other.body, Term):
            return self.body == other.body
        return _equal_leaf(self.body, other.body)


def from_term(term: Term) -> Pattern:
    """Read a term as a pattern without metavariables.

    Parameters
    ----------
    term : Term
        The term.

    Returns
    -------
    Pattern
        The same tree.
    """
    if term.op == BOUND_VAR:
        index = term.args[0]
        assert isinstance(index, int)
        return PatternVariable(index=index)
    return PatternApplication(
        op=term.op,
        args=tuple(from_term(a) if isinstance(a, Term) else a for a in term.args),
    )


def metavariables(pattern: PatternArgument) -> Iterator[Metavariable]:
    """Every metavariable occurrence of a pattern, in prefix order.

    Parameters
    ----------
    pattern : PatternArgument
        The pattern.

    Yields
    ------
    Metavariable
        Each occurrence.
    """
    stack: list[PatternArgument] = [pattern]
    while stack:
        node = stack.pop()
        if isinstance(node, Metavariable):
            yield node
            stack.extend(reversed(node.args))
        elif isinstance(node, PatternApplication):
            stack.extend(reversed(node.args))


def render_pattern(pattern: PatternArgument, signature: Signature) -> str:
    """The text of a pattern, with ``#i`` for a bound variable by index.

    Parameters
    ----------
    pattern : PatternArgument
        The pattern.
    signature : Signature
        Its signature.

    Returns
    -------
    str
        The text.
    """
    if isinstance(pattern, PatternVariable):
        return f"#{pattern.index}"
    if isinstance(pattern, FreeVariable):
        return f"_{pattern.name}"
    if isinstance(pattern, Metavariable):
        inner = ", ".join(render_pattern(a, signature) for a in pattern.args)
        return f"{pattern.name}[{inner}]" if pattern.args else pattern.name
    if isinstance(pattern, PatternApplication):
        if not pattern.args:
            return pattern.op
        parts: list[str] = []
        constructor = signature.constructors.get(pattern.op)
        for position, argument in enumerate(pattern.args):
            bound = constructor.bound_at(position) if constructor is not None else ()
            text = render_pattern(argument, signature)
            if bound:
                text = f"{' '.join(v.name for v in bound)}. {text}"
            parts.append(text)
        return f"{pattern.op}({', '.join(parts)})"
    return repr(pattern)


# ---------------------------------------------------------------------------
# sorts and the pattern fragment


def infer_metavariable_sorts(
    pattern: Pattern, signature: Signature, sort: str | None = None
) -> dict[str, MetaSort]:
    """Infer the type of every metavariable of a pattern from its positions.

    Parameters
    ----------
    pattern : Pattern
        A closed pattern: its variables are bound inside it.
    signature : Signature
        The signature.
    sort : str or None
        The sort the pattern must have, or ``None`` to read it from the
        root constructor.

    Returns
    -------
    dict of str to MetaSort
        The type of each metavariable.

    Raises
    ------
    PatternError
        If a constructor is undeclared or misapplied, a variable is out of
        scope or of the wrong sort, or a metavariable is used at two types.
    """
    found: dict[str, MetaSort] = {}
    check_pattern_sorts(pattern, signature, (), sort, found)
    return found


def check_pattern_sorts(
    pattern: PatternArgument,
    signature: Signature,
    context: tuple[str, ...],
    sort: str | None,
    metas: dict[str, MetaSort],
) -> str:
    """Check a pattern's sorts, recording or checking metavariable types.

    Parameters
    ----------
    pattern : PatternArgument
        The pattern.
    signature : Signature
        The signature.
    context : tuple of str
        The sorts of its bound variables in scope, outermost first.
    sort : str or None
        The sort it must have.
    metas : dict of str to MetaSort
        Known metavariable types; new ones are added.

    Returns
    -------
    str
        The pattern's sort.

    Raises
    ------
    PatternError
        If the pattern is ill-sorted.
    """
    if isinstance(pattern, PatternVariable):
        if not 0 <= pattern.index < len(context):
            raise PatternError(f"variable #{pattern.index} is out of scope")
        found = context[-1 - pattern.index]
    elif isinstance(pattern, Metavariable):
        argument_sorts = tuple(
            check_pattern_sorts(a, signature, context, None, metas)
            for a in pattern.args
        )
        for argument, argument_sort in zip(pattern.args, argument_sorts, strict=True):
            if signature.sorts[argument_sort].kind == "data":
                raise PatternError(
                    f"metavariable {pattern.name!r} is applied to "
                    f"{render_pattern(argument, signature)}, a data value of sort "
                    f"{argument_sort!r}; a metavariable's arguments are terms"
                )
        known = metas.get(pattern.name)
        if known is None:
            if sort is None:
                raise PatternError(
                    f"the sort of metavariable {pattern.name!r} is not determined "
                    "by its position"
                )
            if signature.sorts[sort].kind == "data" and argument_sorts:
                raise PatternError(
                    f"metavariable {pattern.name!r} stands for a data value of sort "
                    f"{sort!r} and takes no arguments"
                )
            metas[pattern.name] = MetaSort(arguments=argument_sorts, result=sort)
            found = sort
        else:
            if sort is not None:
                _check_kind(pattern.name, known.result, sort, signature)
            if known.arguments != argument_sorts:
                raise PatternError(
                    f"metavariable {pattern.name!r} is applied to "
                    f"{len(argument_sorts)} arguments of sorts "
                    f"{list(argument_sorts)} here and "
                    f"{list(known.arguments)} elsewhere"
                )
            found = known.result
    elif isinstance(pattern, PatternApplication):
        constructor = signature.constructors.get(pattern.op)
        if constructor is None:
            raise PatternError(
                f"{pattern.op!r} is not a constructor of signature {signature.name!r}"
            )
        if len(pattern.args) != constructor.arity:
            raise PatternError(
                f"{pattern.op!r} takes {constructor.arity} arguments, "
                f"got {len(pattern.args)}"
            )
        for position, (argument_sort, argument) in enumerate(
            zip(constructor.domain, pattern.args, strict=True)
        ):
            declared = signature.sorts[argument_sort]
            inner = context + tuple(v.sort for v in constructor.bound_at(position))
            if declared.kind == "data":
                if isinstance(argument, Metavariable):
                    check_pattern_sorts(
                        argument, signature, inner, argument_sort, metas
                    )
                    continue
                if isinstance(argument, PatternApplication | PatternVariable):
                    raise PatternError(
                        f"{pattern.op!r} takes a data value or a data metavariable "
                        f"at position {position}, got "
                        f"{render_pattern(argument, signature)}"
                    )
                continue
            if declared.kind == "index":
                if not isinstance(argument, PatternVariable):
                    raise PatternError(
                        f"{pattern.op!r} takes a variable at position {position}"
                    )
                check_pattern_sorts(argument, signature, inner, argument_sort, metas)
                continue
            if not isinstance(
                argument, PatternApplication | Metavariable | PatternVariable
            ):
                raise PatternError(
                    f"{pattern.op!r} takes a term of sort {argument_sort!r} at "
                    f"position {position}"
                )
            check_pattern_sorts(argument, signature, inner, argument_sort, metas)
        found = constructor.codomain
    else:
        raise PatternError("a free variable cannot appear in a declared pattern")
    if sort is not None and found != sort:
        raise PatternError(
            f"{render_pattern(pattern, signature)} has sort {found!r} where "
            f"{sort!r} is required"
        )
    return found


def _check_kind(name: str, known: str, sort: str, signature: Signature) -> None:
    """Refuse a metavariable used as a data value and as a term.

    Parameters
    ----------
    name : str
        The metavariable.
    known : str
        The sort of its earlier occurrences.
    sort : str
        The sort its position here requires.
    signature : Signature
        The signature.

    Raises
    ------
    PatternError
        If exactly one of the two sorts is a data sort, naming both.
    """
    here = signature.sorts[sort].kind == "data"
    there = signature.sorts[known].kind == "data"
    if here == there:
        return
    if here:
        raise PatternError(
            f"metavariable {name!r} stands for a data value of sort {sort!r} here "
            f"and for a term of sort {known!r} elsewhere"
        )
    raise PatternError(
        f"metavariable {name!r} stands for a term of sort {sort!r} here and for a "
        f"data value of sort {known!r} elsewhere"
    )


def check_miller_pattern(pattern: Pattern, signature: Signature) -> None:
    """Require a left side in Miller's pattern fragment.

    The root is a constructor application, and every metavariable is
    applied to distinct variables bound inside the pattern.

    Parameters
    ----------
    pattern : Pattern
        The left side.
    signature : Signature
        The signature.

    Raises
    ------
    PatternError
        If the pattern is outside the fragment, naming the occurrence.
    """
    if not isinstance(pattern, PatternApplication):
        raise PatternError(
            "a left side must be a constructor application, got "
            f"{render_pattern(pattern, signature)}"
        )
    for occurrence in metavariables(pattern):
        indices: list[int] = []
        for argument in occurrence.args:
            if not isinstance(argument, PatternVariable):
                raise PatternError(
                    f"{render_pattern(occurrence, signature)} is outside the pattern "
                    "fragment: a metavariable on a left side is applied to "
                    "variables only"
                )
            indices.append(argument.index)
        if len(set(indices)) != len(indices):
            raise PatternError(
                f"{render_pattern(occurrence, signature)} is outside the pattern "
                "fragment: its variables must be distinct"
            )


# ---------------------------------------------------------------------------
# matching and instantiation


def _equal_leaf(left: TermArg | PatternArgument, right: PatternArgument) -> bool:
    """Whether two data leaves are equal, type included.

    Parameters
    ----------
    left : TermArg or PatternArgument
        The term's or pattern's argument.
    right : PatternArgument
        The pattern's argument.

    Returns
    -------
    bool
        ``True`` when they are equal and of the same type.
    """
    return type(left) is type(right) and left == right


def match(
    pattern: Pattern,
    term: Term,
    signature: Signature,
    solutions: Mapping[str, Solution] | None = None,
) -> dict[str, Solution] | None:
    """Match a term against a left side in the pattern fragment.

    Matching a metavariable ``M[x_1, ..., x_k]`` succeeds when the term uses
    no variable bound inside the pattern other than the ``x_i``; its
    solution abstracts them. A data metavariable binds the data value at
    its position. A metavariable that occurs twice must match alpha-equal
    terms, or equal data values of the same type. The term's own free
    variables pass through.

    Parameters
    ----------
    pattern : Pattern
        The left side.
    term : Term
        The term.
    signature : Signature
        The signature.
    solutions : Mapping or None
        Metavariables already solved.

    Returns
    -------
    dict of str to Solution or None
        The unique solution, or ``None`` when the term does not match.
    """
    found: dict[str, Solution] = dict(solutions or {})
    stack: list[tuple[PatternArgument, TermArg, int]] = [(pattern, term, 0)]
    while stack:
        current, value, depth = stack.pop()
        if isinstance(current, PatternVariable):
            if isinstance(value, Term):
                if value.op != BOUND_VAR or value.args[0] != current.index:
                    return None
            elif value != current.index or isinstance(value, bool):
                return None
            continue
        if isinstance(current, Metavariable):
            if isinstance(value, Term):
                solution = _abstract(value, current, depth, signature)
                if solution is None:
                    return None
            elif current.args:
                return None
            else:
                solution = Solution(arity=0, body=value)
            known = found.get(current.name)
            if known is None:
                found[current.name] = solution
            elif not known.same(solution):
                return None
            continue
        if isinstance(current, PatternApplication):
            if not isinstance(value, Term) or value.op != current.op:
                return None
            if len(value.args) != len(current.args):
                return None
            constructor = signature.constructor(current.op)
            for position, (sub, arg) in enumerate(
                zip(current.args, value.args, strict=True)
            ):
                inner = depth + len(constructor.bound_at(position))
                if isinstance(sub, PatternApplication | Metavariable | PatternVariable):
                    stack.append((sub, arg, inner))
                elif not _equal_leaf(arg, sub):
                    return None
            continue
        return None
    return found


def _abstract(
    term: Term, occurrence: Metavariable, depth: int, signature: Signature
) -> Solution | None:
    """The solution of ``M[x_1..x_k]`` matched against a term at a depth.

    A variable of the term bound by the pattern must be one of the
    ``x_i`` and becomes the solution's ``i``-th bound variable; a variable
    free in the whole redex moves past the ``k`` new ones.

    Parameters
    ----------
    term : Term
        The term at the occurrence.
    occurrence : Metavariable
        The occurrence, applied to pattern variables.
    depth : int
        The number of pattern binders around the occurrence.
    signature : Signature
        The signature.

    Returns
    -------
    Solution or None
        The body, or ``None`` when the term uses a pattern-bound variable
        not among the arguments.
    """
    arity = len(occurrence.args)
    positions: dict[int, int] = {}
    for position, argument in enumerate(occurrence.args):
        assert isinstance(argument, PatternVariable)
        positions[argument.index] = position
    for index in free_variables(term, signature):
        if index < depth and index not in positions:
            return None
    targets = tuple(
        arity - 1 - positions[index] if index in positions else 0
        for index in range(depth)
    )
    body = substitute(term, Substitution.renaming(targets, arity), signature)
    return Solution(arity=arity, body=body)


def instantiate_pattern(
    pattern: PatternArgument,
    solutions: Mapping[str, Solution],
    signature: Signature,
    depth: int = 0,
) -> TermArg:
    """The term a pattern denotes under metavariable solutions.

    Parameters
    ----------
    pattern : PatternArgument
        The pattern, typically a right side.
    solutions : Mapping of str to Solution
        A solution for every metavariable it uses.
    signature : Signature
        The signature.
    depth : int
        The number of pattern binders around it.

    Returns
    -------
    TermArg
        The term, in the redex's context extended by ``depth``.

    Raises
    ------
    PatternError
        If a metavariable has no solution or the wrong number of arguments.
    """
    if isinstance(pattern, PatternVariable):
        return bound_var(pattern.index)
    if isinstance(pattern, Metavariable):
        solution = solutions.get(pattern.name)
        if solution is None:
            raise PatternError(f"metavariable {pattern.name!r} has no solution")
        if solution.arity != len(pattern.args):
            raise PatternError(
                f"metavariable {pattern.name!r} binds {solution.arity} variables, "
                f"applied to {len(pattern.args)}"
            )
        if not isinstance(solution.body, Term):
            return solution.body
        values = []
        for argument in pattern.args:
            value = instantiate_pattern(argument, solutions, signature, depth)
            assert isinstance(value, Term)
            values.append(value)
        moved = substitute(
            solution.body,
            Substitution(
                replacements=tuple(bound_var(i) for i in range(solution.arity)),
                shift=solution.arity + depth,
            ),
            signature,
        )
        return instantiate(moved, values, signature)
    if isinstance(pattern, PatternApplication):
        constructor = signature.constructor(pattern.op)
        arguments: list[TermArg] = []
        for position, argument in enumerate(pattern.args):
            inner = depth + len(constructor.bound_at(position))
            arguments.append(
                instantiate_pattern(argument, solutions, signature, inner)
                if isinstance(
                    argument, PatternApplication | Metavariable | PatternVariable
                )
                else argument
            )
        return Term(op=pattern.op, args=tuple(arguments))
    if isinstance(pattern, FreeVariable):
        raise PatternError("a free variable has no term without a context")
    return pattern


# ---------------------------------------------------------------------------
# Miller unification


class UnificationProblem:
    """The state of one higher-order pattern unification.

    Metavariables are solved by bodies that bind their arguments and
    mention no other free variable: a metavariable that may depend on a
    variable takes it as an argument (it is raised over it). Fresh
    metavariables are introduced by pruning. A data metavariable is solved
    by a data value, and unifies with one only when they are equal.

    Parameters
    ----------
    signature : Signature
        The signature.
    sorts : Mapping of str to MetaSort
        The type of every metavariable.
    """

    def __init__(self, signature: Signature, sorts: Mapping[str, MetaSort]) -> None:
        self.signature = signature
        self.sorts: dict[str, MetaSort] = dict(sorts)
        self.solved: dict[str, PatternArgument] = {}
        self.free_sorts: dict[int, str] = {}
        self._fresh_free = itertools.count(1_000_000)
        self._fresh_meta = itertools.count()

    # -- opening and closing binders -----------------------------------

    def fresh_free(self, sort: str) -> FreeVariable:
        """A new free variable.

        Parameters
        ----------
        sort : str
            Its sort.

        Returns
        -------
        FreeVariable
            The variable.
        """
        name = next(self._fresh_free)
        self.free_sorts[name] = sort
        return FreeVariable(name=name)

    def open(self, body: PatternArgument, values: Sequence[Pattern]) -> PatternArgument:
        """Replace the innermost ``len(values)`` bound variables of a body.

        ``values[-1]`` replaces index 0. The values must not contain
        pattern variables, so nothing is shifted.

        Parameters
        ----------
        body : PatternArgument
            The body.
        values : Sequence of Pattern
            The replacements, outermost first.

        Returns
        -------
        PatternArgument
            The opened body.
        """
        return _replace_indices(body, tuple(values), 0, self.signature)

    def close(self, body: PatternArgument, names: Sequence[int]) -> PatternArgument:
        """Bind free variables: the inverse of `open`.

        Parameters
        ----------
        body : PatternArgument
            The body.
        names : Sequence of int
            The free variables to bind, outermost first.

        Returns
        -------
        PatternArgument
            The body with ``names[-1]`` as index 0.
        """
        return _bind_frees(body, tuple(names), 0, self.signature)

    # -- solutions -------------------------------------------------------

    def resolve(self, pattern: PatternArgument) -> PatternArgument:
        """Instantiate a solved metavariable at the head, repeatedly.

        Parameters
        ----------
        pattern : PatternArgument
            The pattern.

        Returns
        -------
        PatternArgument
            A pattern whose head is not a solved metavariable.
        """
        while isinstance(pattern, Metavariable) and pattern.name in self.solved:
            body = self.solved[pattern.name]
            pattern = _replace_indices(body, pattern.args, 0, self.signature)
        return pattern

    def full(self, pattern: PatternArgument) -> PatternArgument:
        """Instantiate every solved metavariable of a pattern.

        Parameters
        ----------
        pattern : PatternArgument
            The pattern.

        Returns
        -------
        PatternArgument
            The pattern with only unsolved metavariables.
        """
        pattern = self.resolve(pattern)
        if isinstance(pattern, Metavariable):
            return Metavariable(
                name=pattern.name, args=tuple(self.full(a) for a in pattern.args)
            )
        if isinstance(pattern, PatternApplication):
            return PatternApplication(
                op=pattern.op, args=tuple(self.full(a) for a in pattern.args)
            )
        return pattern

    def fresh_meta(self, arguments: tuple[str, ...], result: str) -> str:
        """A new metavariable.

        Parameters
        ----------
        arguments : tuple of str
            The sorts of its arguments.
        result : str
            The sort of its body.

        Returns
        -------
        str
            Its name.
        """
        name = f"?{next(self._fresh_meta)}"
        self.sorts[name] = MetaSort(arguments=arguments, result=result)
        return name

    # -- the algorithm ---------------------------------------------------

    def unify(self, left: PatternArgument, right: PatternArgument) -> bool:
        """Unify two patterns, extending the solution.

        Parameters
        ----------
        left, right : PatternArgument
            The patterns, with every enclosing binder opened.

        Returns
        -------
        bool
            Whether a unifier exists.
        """
        left = self.resolve(left)
        right = self.resolve(right)
        if isinstance(left, Metavariable) and isinstance(right, Metavariable):
            if left.name == right.name:
                return self._flex_same(left, right)
            return self._flex(left, right)
        if isinstance(left, Metavariable):
            return self._flex(left, right)
        if isinstance(right, Metavariable):
            return self._flex(right, left)
        if isinstance(left, FreeVariable) or isinstance(right, FreeVariable):
            return left == right
        if isinstance(left, PatternVariable) or isinstance(right, PatternVariable):
            return left == right
        if isinstance(left, PatternApplication) and isinstance(
            right, PatternApplication
        ):
            if left.op != right.op or len(left.args) != len(right.args):
                return False
            constructor = self.signature.constructor(left.op)
            for position, (one, two) in enumerate(
                zip(left.args, right.args, strict=True)
            ):
                bound = constructor.bound_at(position)
                nodes = (
                    PatternApplication | Metavariable | PatternVariable | FreeVariable
                )
                if not isinstance(one, nodes) and not isinstance(two, nodes):
                    if not _equal_leaf(one, two):
                        return False
                    continue
                if bound:
                    frees = [self.fresh_free(v.sort) for v in bound]
                    one = self.open(one, frees)
                    two = self.open(two, frees)
                if not self.unify(one, two):
                    return False
            return True
        return _equal_leaf(left, right)

    def _arguments(self, occurrence: Metavariable) -> tuple[int, ...] | None:
        """The free-variable names a flexible occurrence is applied to.

        Parameters
        ----------
        occurrence : Metavariable
            The occurrence.

        Returns
        -------
        tuple of int or None
            The names, or ``None`` when an argument is not a free variable
            or two coincide (outside the pattern fragment).
        """
        names: list[int] = []
        for argument in occurrence.args:
            argument = self.resolve(argument)
            if not isinstance(argument, FreeVariable):
                return None
            names.append(argument.name)
        if len(set(names)) != len(names):
            return None
        return tuple(names)

    def _flex_same(self, left: Metavariable, right: Metavariable) -> bool:
        """Unify ``M[xs]`` with ``M[ys]`` by keeping the agreeing positions.

        Parameters
        ----------
        left, right : Metavariable
            The occurrences.

        Returns
        -------
        bool
            ``True``; the solution restricts ``M``.

        Raises
        ------
        PatternError
            If an occurrence is outside the pattern fragment.
        """
        xs = self._arguments(left)
        ys = self._arguments(right)
        if xs is None or ys is None:
            raise PatternError("unification left the pattern fragment")
        keep = [i for i, (x, y) in enumerate(zip(xs, ys, strict=True)) if x == y]
        if len(keep) == len(xs):
            return True
        sort = self.sorts[left.name]
        fresh = self.fresh_meta(tuple(sort.arguments[i] for i in keep), sort.result)
        arity = len(xs)
        self.solved[left.name] = Metavariable(
            name=fresh,
            args=tuple(PatternVariable(index=arity - 1 - i) for i in keep),
        )
        return True

    def _flex(self, occurrence: Metavariable, other: PatternArgument) -> bool:
        """Solve ``M[xs] = t`` by abstraction, pruning and an occurs check.

        Parameters
        ----------
        occurrence : Metavariable
            The flexible side.
        other : PatternArgument
            The other side.

        Returns
        -------
        bool
            Whether a solution exists.

        Raises
        ------
        PatternError
            If an occurrence is outside the pattern fragment.
        """
        xs = self._arguments(occurrence)
        if xs is None:
            raise PatternError("unification left the pattern fragment")
        allowed = frozenset(xs)
        pruned = self._prune(other, occurrence.name, allowed)
        if pruned is None:
            return False
        self.solved[occurrence.name] = self.close(pruned, xs)
        return True

    def _prune(
        self, pattern: PatternArgument, owner: str, allowed: frozenset[int]
    ) -> PatternArgument | None:
        """Make a pattern mention only allowed free variables.

        A rigid occurrence of another free variable fails, and so does an
        occurrence of ``owner`` itself (the occurs check). A metavariable
        applied to a forbidden variable is restricted to a fresh one that
        does not take it.

        Parameters
        ----------
        pattern : PatternArgument
            The pattern.
        owner : str
            The metavariable being solved.
        allowed : frozenset of int
            The free variables its solution may mention.

        Returns
        -------
        PatternArgument or None
            The pruned pattern, or ``None`` when no solution exists.
        """
        pattern = self.resolve(pattern)
        if isinstance(pattern, FreeVariable):
            return pattern if pattern.name in allowed else None
        if isinstance(pattern, PatternVariable):
            return pattern
        if isinstance(pattern, Metavariable):
            if pattern.name == owner:
                return None
            names: list[int | None] = []
            for argument in pattern.args:
                argument = self.resolve(argument)
                names.append(
                    argument.name if isinstance(argument, FreeVariable) else None
                )
            keep = [
                i
                for i, (name, argument) in enumerate(zip(names, pattern.args))
                if name is None or name in allowed
            ]
            if len(keep) == len(pattern.args):
                pruned_args = []
                for argument in pattern.args:
                    pruned = self._prune(argument, owner, allowed)
                    if pruned is None:
                        return None
                    pruned_args.append(pruned)
                return Metavariable(name=pattern.name, args=tuple(pruned_args))
            sort = self.sorts[pattern.name]
            fresh = self.fresh_meta(tuple(sort.arguments[i] for i in keep), sort.result)
            arity = len(pattern.args)
            self.solved[pattern.name] = Metavariable(
                name=fresh,
                args=tuple(PatternVariable(index=arity - 1 - i) for i in keep),
            )
            return self._prune(pattern, owner, allowed)
        if isinstance(pattern, PatternApplication):
            arguments = []
            for argument in pattern.args:
                if isinstance(
                    argument, PatternApplication | Metavariable | PatternVariable
                ):
                    pruned = self._prune(argument, owner, allowed)
                    if pruned is None:
                        return None
                    arguments.append(pruned)
                elif isinstance(argument, FreeVariable):
                    if argument.name not in allowed:
                        return None
                    arguments.append(argument)
                else:
                    arguments.append(argument)
            return PatternApplication(op=pattern.op, args=tuple(arguments))
        return pattern


def _replace_indices(
    pattern: PatternArgument,
    values: tuple[PatternArgument, ...],
    depth: int,
    signature: Signature,
) -> PatternArgument:
    """Substitute the outermost ``len(values)`` free indices of a body.

    Index ``depth + j`` becomes ``values[-1 - j]`` shifted by ``depth``.

    Parameters
    ----------
    pattern : PatternArgument
        The body.
    values : tuple of PatternArgument
        The replacements, outermost first.
    depth : int
        The binders passed inside the body.
    signature : Signature
        The signature.

    Returns
    -------
    PatternArgument
        The result.
    """
    count = len(values)
    if isinstance(pattern, PatternVariable):
        if pattern.index < depth:
            return pattern
        offset = pattern.index - depth
        if offset < count:
            return _shift(values[-1 - offset], depth, 0, signature)
        return PatternVariable(index=pattern.index - count)
    if isinstance(pattern, Metavariable):
        return Metavariable(
            name=pattern.name,
            args=tuple(
                _replace_indices(a, values, depth, signature) for a in pattern.args
            ),
        )
    if isinstance(pattern, PatternApplication):
        constructor = signature.constructor(pattern.op)
        return PatternApplication(
            op=pattern.op,
            args=tuple(
                _replace_indices(
                    a, values, depth + len(constructor.bound_at(i)), signature
                )
                if isinstance(a, PatternApplication | Metavariable | PatternVariable)
                else a
                for i, a in enumerate(pattern.args)
            ),
        )
    return pattern


def _shift(
    pattern: PatternArgument, amount: int, cutoff: int, signature: Signature
) -> PatternArgument:
    """Raise the indices at or above a cutoff.

    Parameters
    ----------
    pattern : PatternArgument
        The pattern.
    amount : int
        How far.
    cutoff : int
        The first index raised.
    signature : Signature
        The signature.

    Returns
    -------
    PatternArgument
        The shifted pattern.
    """
    if amount == 0:
        return pattern
    if isinstance(pattern, PatternVariable):
        if pattern.index >= cutoff:
            return PatternVariable(index=pattern.index + amount)
        return pattern
    if isinstance(pattern, Metavariable):
        return Metavariable(
            name=pattern.name,
            args=tuple(_shift(a, amount, cutoff, signature) for a in pattern.args),
        )
    if isinstance(pattern, PatternApplication):
        constructor = signature.constructor(pattern.op)
        return PatternApplication(
            op=pattern.op,
            args=tuple(
                _shift(a, amount, cutoff + len(constructor.bound_at(i)), signature)
                if isinstance(a, PatternApplication | Metavariable | PatternVariable)
                else a
                for i, a in enumerate(pattern.args)
            ),
        )
    return pattern


def _bind_frees(
    pattern: PatternArgument,
    names: tuple[int, ...],
    depth: int,
    signature: Signature,
) -> PatternArgument:
    """Turn free variables into the outermost indices of a body.

    Parameters
    ----------
    pattern : PatternArgument
        The pattern.
    names : tuple of int
        The free variables, outermost first.
    depth : int
        The binders passed.
    signature : Signature
        The signature.

    Returns
    -------
    PatternArgument
        The body.
    """
    if isinstance(pattern, FreeVariable) and pattern.name in names:
        position = names.index(pattern.name)
        return PatternVariable(index=depth + len(names) - 1 - position)
    if isinstance(pattern, PatternVariable):
        if pattern.index >= depth:
            return PatternVariable(index=pattern.index + len(names))
        return pattern
    if isinstance(pattern, Metavariable):
        return Metavariable(
            name=pattern.name,
            args=tuple(_bind_frees(a, names, depth, signature) for a in pattern.args),
        )
    if isinstance(pattern, PatternApplication):
        constructor = signature.constructor(pattern.op)
        return PatternApplication(
            op=pattern.op,
            args=tuple(
                _bind_frees(a, names, depth + len(constructor.bound_at(i)), signature)
                if isinstance(
                    a,
                    PatternApplication | Metavariable | PatternVariable | FreeVariable,
                )
                else a
                for i, a in enumerate(pattern.args)
            ),
        )
    return pattern


# ---------------------------------------------------------------------------
# reading patterns from text


class PatternSyntax(dx.Model):
    """A pattern as written, before names are resolved.

    ``kind`` is ``"name"`` for a bare name, ``"apply"`` for ``Op(...)``,
    ``"instance"`` for ``M[...]``, ``"abstract"`` for ``x y. body``,
    ``"extend"`` for a context extension ``(ctx, x : A)`` (its ``name`` is
    the context, ``names`` the entries and ``args`` their values), and
    ``"leaf"`` for a literal.

    Parameters
    ----------
    kind : str
        The form.
    name : str
        The name or head, empty for a leaf.
    names : tuple of str
        The names an abstraction binds.
    args : tuple of PatternSyntax
        The arguments, or the single body of an abstraction.
    leaf : str or int or None
        The literal of a leaf.
    line, col : int
        The source position, zero when unknown.
    """

    kind: Literal["name", "apply", "instance", "abstract", "extend", "leaf"]
    name: str = ""
    names: tuple[str, ...] = ()
    args: tuple[PatternSyntax, ...] = ()
    leaf: str | int | None = None
    line: int = 0
    col: int = 0


def resolve(
    syntax: PatternSyntax,
    signature: Signature,
    scope: tuple[str, ...] = (),
) -> PatternArgument:
    """Resolve the names of a written pattern against a signature.

    A bare name is a bound variable when a binder in scope binds it, a
    nullary constructor when the signature declares one, and a
    metavariable of arity zero otherwise. ``M[...]`` is a metavariable
    instantiation and ``Op(...)`` a constructor application, whose
    abstractions must bind as many names as the argument's arity.

    Parameters
    ----------
    syntax : PatternSyntax
        The written pattern.
    signature : Signature
        The signature.
    scope : tuple of str
        The names bound around it, outermost first.

    Returns
    -------
    PatternArgument
        The pattern.

    Raises
    ------
    PatternError
        If a constructor is applied to the wrong number of arguments, an
        abstraction has the wrong number of names, a binding argument has
        none, or a name in a metavariable's head is bound.
    """
    if syntax.kind == "leaf":
        assert syntax.leaf is not None
        return syntax.leaf
    if syntax.kind == "name":
        if syntax.name in scope:
            return PatternVariable(index=scope[::-1].index(syntax.name))
        constructor = signature.constructors.get(syntax.name)
        if constructor is not None:
            if constructor.arity:
                raise PatternError(
                    f"{syntax.name!r} takes {constructor.arity} arguments"
                )
            return PatternApplication(op=syntax.name)
        return Metavariable(name=syntax.name)
    if syntax.kind == "instance":
        if syntax.name in scope or syntax.name in signature.constructors:
            raise PatternError(
                f"{syntax.name}[...] instantiates a metavariable, but "
                f"{syntax.name!r} is a bound variable or a constructor"
            )
        return Metavariable(
            name=syntax.name,
            args=tuple(resolve(a, signature, scope) for a in syntax.args),
        )
    if syntax.kind == "abstract":
        raise PatternError("an abstraction `x. body` is an argument of a constructor")
    if syntax.kind == "extend":
        raise PatternError("a context extension `(ctx, x : A)` is a judgment argument")
    constructor = signature.constructors.get(syntax.name)
    if constructor is None:
        raise PatternError(
            f"{syntax.name!r} is not a constructor of signature {signature.name!r}"
        )
    if len(syntax.args) != constructor.arity:
        raise PatternError(
            f"{syntax.name!r} takes {constructor.arity} arguments, "
            f"got {len(syntax.args)}"
        )
    arguments: list[PatternArgument] = []
    for position, argument in enumerate(syntax.args):
        bound = constructor.bound_at(position)
        if argument.kind == "abstract":
            if len(argument.names) != len(bound):
                raise PatternError(
                    f"{syntax.name!r} binds {len(bound)} variable(s) at argument "
                    f"{position + 1}, the pattern names {len(argument.names)}"
                )
            (body,) = argument.args
            arguments.append(resolve(body, signature, scope + argument.names))
            continue
        if bound:
            raise PatternError(
                f"{syntax.name!r} binds {len(bound)} variable(s) at argument "
                f"{position + 1}; write them before a dot, as in "
                f"`{' '.join(v.name for v in bound)}. body`"
            )
        arguments.append(resolve(argument, signature, scope))
    return PatternApplication(op=syntax.name, args=tuple(arguments))


_TOKEN = re.compile(
    r"\s*(?:(?P<string>\"(?:[^\"\\]|\\.)*\")|(?P<int>-?\d+)|"
    r"(?P<name>[A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z_][A-Za-z0-9_']*)*)|"
    r"(?P<punct>[()\[\],.:]))"
)


def parse_pattern(text: str) -> PatternSyntax:
    """Read a pattern written in source syntax.

    ``Op(a, x y. body)`` applies a constructor, ``M[a, b]`` instantiates a
    metavariable, a bare name is resolved later by `resolve`, and string
    and integer literals are data leaves.

    Parameters
    ----------
    text : str
        The pattern.

    Returns
    -------
    PatternSyntax
        The written pattern.

    Raises
    ------
    PatternError
        If the text is not a pattern.
    """
    tokens: list[tuple[str, str]] = []
    position = 0
    while position < len(text):
        found = _TOKEN.match(text, position)
        if found is None or found.end() == position:
            if text[position:].strip():
                raise PatternError(f"unexpected text {text[position:]!r}")
            break
        kind = found.lastgroup
        assert kind is not None
        tokens.append((kind, found.group(kind)))
        position = found.end()
    cursor = 0

    def peek() -> tuple[str, str] | None:
        """The next token.

        Returns
        -------
        tuple of str or None
            Its kind and text, or ``None`` at the end.
        """
        return tokens[cursor] if cursor < len(tokens) else None

    def take(value: str | None = None) -> tuple[str, str]:
        """Consume the next token.

        Parameters
        ----------
        value : str or None
            The text it must have.

        Returns
        -------
        tuple of str
            Its kind and text.

        Raises
        ------
        PatternError
            If there is none or it differs.
        """
        nonlocal cursor
        token = peek()
        if token is None or (value is not None and token[1] != value):
            raise PatternError(f"expected {value or 'a term'} in {text!r}")
        cursor += 1
        return token

    def term() -> PatternSyntax:
        """Read one term.

        Returns
        -------
        PatternSyntax
            The term.
        """
        if peek() == ("punct", "("):
            take("(")
            base = term()
            if base.kind != "name":
                raise PatternError("a context extension starts with a context name")
            names: list[str] = []
            values: list[PatternSyntax] = []
            while peek() == ("punct", ","):
                take(",")
                names.append(take()[1])
                take(":")
                values.append(term())
            take(")")
            if not names:
                raise PatternError("a context extension adds at least one entry")
            return PatternSyntax(
                kind="extend", name=base.name, names=tuple(names), args=tuple(values)
            )
        kind, value = take()
        if kind == "string":
            return PatternSyntax(kind="leaf", leaf=ast.literal_eval(value))
        if kind == "int":
            return PatternSyntax(kind="leaf", leaf=int(value))
        if kind != "name":
            raise PatternError(f"unexpected {value!r} in {text!r}")
        after = peek()
        if after is not None and after[1] == "(":
            take("(")
            arguments: list[PatternSyntax] = []
            if peek() is not None and peek() != ("punct", ")"):
                arguments.append(argument())
                while peek() == ("punct", ","):
                    take(",")
                    arguments.append(argument())
            take(")")
            return PatternSyntax(kind="apply", name=value, args=tuple(arguments))
        if after is not None and after[1] == "[":
            take("[")
            arguments = [term()]
            while peek() == ("punct", ","):
                take(",")
                arguments.append(term())
            take("]")
            return PatternSyntax(kind="instance", name=value, args=tuple(arguments))
        return PatternSyntax(kind="name", name=value)

    def argument() -> PatternSyntax:
        """Read an argument: an abstraction or a term.

        Returns
        -------
        PatternSyntax
            The argument.
        """
        nonlocal cursor
        start = cursor
        names: list[str] = []
        while peek() is not None and peek()[0] == "name":  # type: ignore[index]
            names.append(take()[1])
            if peek() == ("punct", "."):
                take(".")
                return PatternSyntax(
                    kind="abstract", names=tuple(names), args=(term(),)
                )
            following = peek()
            if following is None or following[0] != "name":
                break
        cursor = start
        return term()

    result = term()
    if cursor != len(tokens):
        raise PatternError(f"unexpected {tokens[cursor][1]!r} in {text!r}")
    return result


def pattern(text: str, signature: Signature) -> Pattern:
    """Read and resolve a pattern.

    Parameters
    ----------
    text : str
        The pattern in source syntax.
    signature : Signature
        The signature.

    Returns
    -------
    Pattern
        The pattern.

    Raises
    ------
    PatternError
        If it does not parse or resolve.
    """
    resolved = resolve(parse_pattern(text), signature)
    if not isinstance(resolved, PatternApplication | Metavariable | PatternVariable):
        raise PatternError(f"{text!r} is a data value, not a pattern")
    return resolved


# ---------------------------------------------------------------------------
# generic terms for unsolved metavariables


def generic_name(meta: str) -> str:
    """The generic constant of a metavariable.

    Parameters
    ----------
    meta : str
        The metavariable.

    Returns
    -------
    str
        ``?M``, never a declarable constructor name.
    """
    return meta if meta.startswith("?") else f"?{meta}"


__all__ = [
    "FreeVariable",
    "MetaSort",
    "Metavariable",
    "Pattern",
    "PatternApplication",
    "PatternArgument",
    "PatternError",
    "PatternSyntax",
    "PatternVariable",
    "Solution",
    "UnificationProblem",
    "check_miller_pattern",
    "check_pattern_sorts",
    "from_term",
    "generic_name",
    "infer_metavariable_sorts",
    "instantiate_pattern",
    "match",
    "metavariables",
    "parse_pattern",
    "pattern",
    "resolve",
    "render_pattern",
]
