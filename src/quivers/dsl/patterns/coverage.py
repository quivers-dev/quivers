"""Coverage and redundancy of pattern matches, after Lower Your Guards.

Each clause is desugared to a guard tree: a sequence of guards
``x <- K(y1, ..., yn)`` (``x`` was built by the alternative ``K``, whose
fields are the fresh variables ``yi``) ending in the clause's right-hand
side, with an or-pattern contributing one sequence per alternative and a
Boolean guard contributing a test whose outcome is unknown. Two functions
over refinement types follow the tree (Graf, Peyton Jones, and Scott 2020):

- the *uncovered* set: the values no clause matches. A match whose
  uncovered set is inhabited is not exhaustive, and an inhabitant is the
  witness reported;
- the *reaching* set of each right-hand side: the values that reach it.
  A clause whose reaching set is empty is redundant.

A refinement type is a disjunction of constraint sets, each recording for
every variable either the alternative that built it (with its fields) or
the alternatives it was not built by. Inhabitation is decided per variable
by the matching structure of its type, which knows the static indices:
an alternative the type's indices rule out never inhabits it, so a branch
that is unreachable at a given index is not demanded. The test recurses
into fields with bounded fuel and treats exhausted fuel as inhabited, so
coverage is sound: a match is never reported exhaustive when it is not.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import didactic.api as dx

from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE, ValueModel
from quivers.dsl.patterns.resolution import (
    RAlternative,
    RAs,
    RBinder,
    RLiteral,
    ROr,
    RVariable,
    RWildcard,
    ResolvedPattern,
)
from quivers.dsl.patterns.structures import (
    Alternative,
    MatchStructure,
    branch_equations,
)
from quivers.qiec.coverage import IndexEquation, solve_equations
from quivers.qiec.identifiers import StaticScopeId
from quivers.qiec.phrases import Phrase, mention_name, phrase
from quivers.qiec.types import StaticArgument, TypeExpr


type StructureUnder = Callable[[TypeExpr, tuple[IndexEquation, ...]], MatchStructure]
"""Describe a type's matching structure under index equations in force."""


_FUEL = 4
"""How deep inhabitation looks into fields before assuming inhabitation."""

_LIMIT = 4096
"""The most constraint sets a refinement type may hold.

Past it, an uncovered set is over-approximated by the incoming set, which
keeps the analysis sound (it can only add missing cases)."""


class Clause(dx.Model):
    """One clause, as coverage sees it.

    Parameters
    ----------
    pattern
        The resolved pattern.
    guarded
        Whether a guard may reject a value the pattern matches.
    """

    pattern: ResolvedPattern
    guarded: bool = False


class Redundancy(dx.Model):
    """A clause, or one alternative of an or-pattern, no value reaches.

    Parameters
    ----------
    clause
        The clause's position.
    alternative
        The choices of or-pattern alternatives that lead to the redundant
        path, or empty when the whole clause is redundant.
    """

    clause: int
    alternative: tuple[int, ...] = ()


class CoverageReport(ValueModel):
    """The outcome of checking a match.

    Parameters
    ----------
    witnesses
        Values no clause matches, as patterns that keep the constructors
        they name; empty when the match is exhaustive.
    redundant
        The clauses and or-pattern alternatives no value reaches.
    hidden
        The families a module hides some of whose values no clause
        matches: values built by a constructor no client can name, which
        only a wildcard or variable pattern matches. Each is its stored
        name, which the reporter writes as the use site does.
    """

    witnesses: tuple[Phrase, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    redundant: tuple[Redundancy, ...] = ()
    hidden: tuple[str, ...] = ()


class _Guard(dx.Model):
    """``variable <- alternative(fields)``.

    Parameters
    ----------
    variable
        The variable tested.
    key
        The alternative (or literal) it must have been built by.
    fields
        The fresh variables its fields bind.
    """

    variable: int
    key: str
    fields: tuple[int, ...] = ()


class _Nabla(ValueModel):
    """One satisfiable conjunction of constraints.

    Parameters
    ----------
    parent
        Union-find links among variables known equal.
    positive
        For a representative, the alternative that built it and its fields.
    negative
        For a representative, the alternatives that did not build it.
    assumptions
        The index equations the assumed alternatives establish, which
        decide what the variables' types admit.
    """

    parent: dict[int, int] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_VALUE
    )
    positive: dict[int, tuple[str, tuple[int, ...]]] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_VALUE
    )
    negative: dict[int, frozenset[str]] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_VALUE
    )
    assumptions: tuple[IndexEquation, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )

    def find(self, variable: int) -> int:
        """The representative of a variable's equality class.

        Parameters
        ----------
        variable : int
            The variable.

        Returns
        -------
        int
            Its representative.
        """
        while variable in self.parent:
            variable = self.parent[variable]
        return variable


class _Space(ValueModel):
    """The variables of one analysis and the oracle over their types.

    Parameters
    ----------
    structure_of
        Describes the matching structure of a type.
    types
        The type of every variable.
    """

    structure_of: StructureUnder = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    types: dict[int, TypeExpr] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )

    def fresh(self, type_: TypeExpr) -> int:
        """A new variable of a type.

        Parameters
        ----------
        type_ : TypeExpr
            Its type.

        Returns
        -------
        int
            The variable.
        """
        variable = len(self.types)
        self.types[variable] = type_
        return variable

    def alternative(
        self, variable: int, key: str, assumptions: tuple[IndexEquation, ...] = ()
    ) -> Alternative | None:
        """The alternative of a variable's type with a key.

        Parameters
        ----------
        variable : int
            The variable.
        key : str
            The key.
        assumptions : tuple[IndexEquation, ...]
            The index equations in force.

        Returns
        -------
        Alternative or None
            The alternative, or ``None`` for a literal key.
        """
        structure = self.structure_of(self.types[variable], assumptions)
        return next(
            (item for item in structure.alternatives() if item.key == key), None
        )

    def field_types(
        self, variable: int, alternative: Alternative
    ) -> tuple[TypeExpr, ...]:
        """The types of an alternative's fields at a variable.

        Parameters
        ----------
        variable : int
            The variable built by the alternative.
        alternative : Alternative
            The alternative.

        Returns
        -------
        tuple[TypeExpr, ...]
            The field types, at rigid variables of a scope derived from the
            variable and the alternative.
        """
        structure = self.structure_of(self.types[variable], ())
        return structure.field_types(alternative, self.statics(variable, alternative))

    def statics(
        self, variable: int, alternative: Alternative
    ) -> tuple[StaticArgument, ...]:
        """The rigid variables an alternative binds at a variable.

        Parameters
        ----------
        variable : int
            The variable built by the alternative.
        alternative : Alternative
            The alternative.

        Returns
        -------
        tuple[StaticArgument, ...]
            Skolems of a scope derived from the variable and the
            alternative, the same on every call.
        """
        structure = self.structure_of(self.types[variable], ())
        scope = StaticScopeId.derive("pattern-coverage", variable, alternative.key)
        return structure.skolems(alternative, scope)

    def equations(
        self, variable: int, alternative: Alternative
    ) -> tuple[IndexEquation, ...]:
        """The index equations an alternative establishes at a variable.

        Parameters
        ----------
        variable : int
            The variable built by the alternative.
        alternative : Alternative
            The alternative.

        Returns
        -------
        tuple[IndexEquation, ...]
            The equations, at the variable's skolems for the alternative.
        """
        structure = self.structure_of(self.types[variable], ())
        return branch_equations(
            structure, alternative, self.statics(variable, alternative)
        )


def _literal_key(value: int | str) -> str:
    """The key coverage gives a literal.

    Parameters
    ----------
    value : int or str
        The literal.

    Returns
    -------
    str
        A key distinct from every alternative's.
    """
    return f"literal:{value!r}"


def _expansions(
    pattern: ResolvedPattern, variable: int, space: _Space
) -> Iterator[tuple[tuple[int, ...], tuple[_Guard, ...]]]:
    """Desugar a pattern at a variable to guard sequences, one per or-choice.

    Parameters
    ----------
    pattern : ResolvedPattern
        The pattern.
    variable : int
        The variable it matches.
    space : _Space
        The analysis's variables.

    Yields
    ------
    tuple[tuple[int, ...], tuple[_Guard, ...]]
        The or-pattern choices taken, in order, and the guards that
        sequence of choices imposes.
    """
    if isinstance(pattern, RWildcard | RVariable):
        yield (), ()
        return
    if isinstance(pattern, RAs):
        yield from _expansions(pattern.pattern, variable, space)
        return
    if isinstance(pattern, RBinder):
        yield from _expansions(pattern.body, variable, space)
        return
    if isinstance(pattern, RLiteral):
        yield (), (_Guard(variable=variable, key=_literal_key(pattern.value)),)
        return
    if isinstance(pattern, ROr):
        for position, alternative in enumerate(pattern.alternatives):
            for choices, guards in _expansions(alternative, variable, space):
                yield (position, *choices), guards
        return
    assert isinstance(pattern, RAlternative)
    types = space.field_types(variable, pattern.alternative)
    fields = tuple(space.fresh(type_) for type_ in types)
    head = _Guard(variable=variable, key=pattern.alternative.key, fields=fields)
    yield from _sequence(pattern.arguments, fields, space, (), (head,))


def _sequence(
    patterns: tuple[ResolvedPattern, ...],
    variables: tuple[int, ...],
    space: _Space,
    choices: tuple[int, ...],
    guards: tuple[_Guard, ...],
) -> Iterator[tuple[tuple[int, ...], tuple[_Guard, ...]]]:
    """Desugar sub-patterns left to right, multiplying their or-choices.

    Parameters
    ----------
    patterns : tuple[ResolvedPattern, ...]
        The sub-patterns.
    variables : tuple[int, ...]
        The variables they match.
    space : _Space
        The analysis's variables.
    choices : tuple[int, ...]
        The choices made so far.
    guards : tuple[_Guard, ...]
        The guards so far.

    Yields
    ------
    tuple[tuple[int, ...], tuple[_Guard, ...]]
        Every combination of the sub-patterns' expansions.
    """
    if not patterns:
        yield choices, guards
        return
    for more, extra in _expansions(patterns[0], variables[0], space):
        yield from _sequence(
            patterns[1:], variables[1:], space, (*choices, *more), (*guards, *extra)
        )


def _assume(nabla: _Nabla, guard: _Guard, space: _Space) -> _Nabla | None:
    """Add ``variable <- key(fields)`` to a constraint set.

    Parameters
    ----------
    nabla : _Nabla
        The constraints.
    guard : _Guard
        The guard assumed to succeed.
    space : _Space
        The analysis's variables.

    Returns
    -------
    _Nabla or None
        The extended constraints, or ``None`` when they contradict.
    """
    alternative = space.alternative(guard.variable, guard.key)
    if alternative is not None:
        equations = space.equations(guard.variable, alternative)
        if equations:
            assumptions = (*nabla.assumptions, *equations)
            if solve_equations(assumptions) is None:
                return None
            nabla = nabla.with_(assumptions=assumptions)
    representative = nabla.find(guard.variable)
    known = nabla.positive.get(representative)
    if known is not None:
        if known[0] != guard.key:
            return None
        result: _Nabla | None = nabla
        for left, right in zip(known[1], guard.fields, strict=True):
            if result is None:
                return None
            result = _merge(result, left, right)
        return result
    if guard.key in nabla.negative.get(representative, frozenset()):
        return None
    positive = dict(nabla.positive)
    positive[representative] = (guard.key, guard.fields)
    negative = dict(nabla.negative)
    negative.pop(representative, None)
    return _Nabla(
        parent=nabla.parent,
        positive=positive,
        negative=negative,
        assumptions=nabla.assumptions,
    )


def _refute(nabla: _Nabla, guard: _Guard, space: _Space) -> _Nabla | None:
    """Add ``variable`` was not built by ``key`` to a constraint set.

    Parameters
    ----------
    nabla : _Nabla
        The constraints.
    guard : _Guard
        The guard assumed to fail.
    space : _Space
        The analysis's variables.

    Returns
    -------
    _Nabla or None
        The extended constraints, or ``None`` when they contradict.
    """
    representative = nabla.find(guard.variable)
    known = nabla.positive.get(representative)
    if known is not None:
        return None if known[0] == guard.key else nabla
    negative = dict(nabla.negative)
    excluded = negative.get(representative, frozenset()) | {guard.key}
    negative[representative] = excluded
    result = _Nabla(
        parent=nabla.parent,
        positive=nabla.positive,
        negative=negative,
        assumptions=nabla.assumptions,
    )
    if not _variable_inhabited(result, representative, space, _FUEL):
        return None
    return result


def _merge(nabla: _Nabla, left: int, right: int) -> _Nabla | None:
    """Record that two variables are equal.

    Parameters
    ----------
    nabla : _Nabla
        The constraints.
    left, right : int
        The variables.

    Returns
    -------
    _Nabla or None
        The merged constraints, or ``None`` when they contradict.
    """
    first, second = nabla.find(left), nabla.find(right)
    if first == second:
        return nabla
    parent = dict(nabla.parent)
    parent[second] = first
    positive = dict(nabla.positive)
    negative = dict(nabla.negative)
    moved_positive = positive.pop(second, None)
    moved_negative = negative.pop(second, frozenset())
    result: _Nabla | None = _Nabla(
        parent=parent,
        positive=positive,
        negative=negative,
        assumptions=nabla.assumptions,
    )
    if moved_negative:
        kept = negative.get(first, frozenset()) | moved_negative
        if first in positive and positive[first][0] in kept:
            return None
        if first not in positive:
            negative[first] = kept
        result = _Nabla(
            parent=parent,
            positive=positive,
            negative=negative,
            assumptions=nabla.assumptions,
        )
    if moved_positive is not None and result is not None:
        current = result.positive.get(first)
        if current is None:
            if moved_positive[0] in result.negative.get(first, frozenset()):
                return None
            updated = dict(result.positive)
            updated[first] = moved_positive
            cleared = dict(result.negative)
            cleared.pop(first, None)
            return _Nabla(
                parent=parent,
                positive=updated,
                negative=cleared,
                assumptions=nabla.assumptions,
            )
        if current[0] != moved_positive[0]:
            return None
        for a, b in zip(current[1], moved_positive[1], strict=True):
            if result is None:
                return None
            result = _merge(result, a, b)
    return result


def _type_inhabited(
    type_: TypeExpr,
    space: _Space,
    fuel: int,
    depth_key: int,
    assumptions: tuple[IndexEquation, ...],
) -> bool:
    """Whether a type has a value, looking ``fuel`` fields deep.

    Parameters
    ----------
    type_ : TypeExpr
        The type.
    space : _Space
        The analysis's oracle.
    fuel : int
        How much deeper to look.
    depth_key : int
        A number distinguishing the skolem scopes of nested fields.
    assumptions : tuple[IndexEquation, ...]
        The index equations in force.

    Returns
    -------
    bool
        False only when every alternative the type's indices admit under
        the equations has a field type that is itself uninhabited.
    """
    structure = space.structure_of(type_, assumptions)
    if structure.lowering in ("literal", "opaque") or fuel <= 0:
        return True
    for alternative in structure.alternatives():
        if not structure.possible(alternative):
            continue
        scope = StaticScopeId.derive(
            "pattern-inhabitation", type_, alternative.key, depth_key
        )
        statics = structure.skolems(alternative, scope)
        fields = structure.field_types(alternative, statics)
        inner = (*assumptions, *branch_equations(structure, alternative, statics))
        if all(
            _type_inhabited(
                field, space, fuel - 1, depth_key * 31 + position + 1, inner
            )
            for position, field in enumerate(fields)
        ):
            return True
    return False


def _variable_inhabited(nabla: _Nabla, variable: int, space: _Space, fuel: int) -> bool:
    """Whether an unconstrained-by-construction variable has a value.

    Parameters
    ----------
    nabla : _Nabla
        The constraints.
    variable : int
        A representative.
    space : _Space
        The analysis's variables.
    fuel : int
        How deep to look into fields.

    Returns
    -------
    bool
        True when the variable is built by a known alternative, or some
        alternative its type admits and the constraints do not exclude has
        inhabited fields.
    """
    if variable in nabla.positive:
        return True
    type_ = space.types[variable]
    structure = space.structure_of(type_, nabla.assumptions)
    if structure.lowering in ("literal", "opaque"):
        return True
    excluded = nabla.negative.get(variable, frozenset())
    for alternative in structure.alternatives():
        if alternative.key in excluded or not structure.possible(alternative):
            continue
        fields = space.field_types(variable, alternative)
        inner = (*nabla.assumptions, *space.equations(variable, alternative))
        if all(
            _type_inhabited(field, space, fuel - 1, variable * 31 + position + 1, inner)
            for position, field in enumerate(fields)
        ):
            return True
    return False


def _inhabited(nabla: _Nabla, space: _Space) -> bool:
    """Whether a constraint set has a solution.

    Parameters
    ----------
    nabla : _Nabla
        The constraints.
    space : _Space
        The analysis's variables.

    Returns
    -------
    bool
        True when every variable's class can be inhabited.
    """
    for variable in space.types:
        if nabla.find(variable) != variable:
            continue
        if not _variable_inhabited(nabla, variable, space, _FUEL):
            return False
    return True


def _render(nabla: _Nabla, variable: int, space: _Space, depth: int) -> Phrase:
    """Render a value a constraint set admits for a variable.

    Parameters
    ----------
    nabla : _Nabla
        A satisfiable constraint set.
    variable : int
        The variable.
    space : _Space
        The analysis's variables.
    depth : int
        How many more levels to render before writing ``_``.

    Returns
    -------
    Phrase
        A pattern describing the value, which keeps the constructors it
        names.
    """
    representative = nabla.find(variable)
    known = nabla.positive.get(representative)
    structure = space.structure_of(space.types[representative], nabla.assumptions)
    if known is not None:
        key, fields = known
        if key.startswith("literal:"):
            return phrase(key[len("literal:") :])
        alternative = space.alternative(representative, key, nabla.assumptions)
        assert alternative is not None
        return _render_alternative(
            alternative,
            tuple(_render(nabla, field, space, depth - 1) for field in fields),
        )
    excluded = nabla.negative.get(representative, frozenset())
    if structure.lowering == "literal":
        literals = sorted(key[len("literal:") :] for key in excluded)
        if literals:
            return phrase(f"_ (not {', '.join(literals)})")
        return phrase("_")
    if not excluded or depth <= 0:
        return phrase("_")
    for alternative in structure.alternatives():
        if alternative.key in excluded or not structure.possible(alternative):
            continue
        return _render_alternative(
            alternative, tuple(phrase("_") for _ in range(alternative.arity))
        )
    return phrase("_")


def _hidden(nabla: _Nabla, variable: int, space: _Space, depth: int) -> Iterator[str]:
    """The hidden families whose unnamed values a constraint set admits.

    Parameters
    ----------
    nabla : _Nabla
        A satisfiable constraint set.
    variable : int
        The variable, read from the value's root down its known fields.
    space : _Space
        The analysis's variables.
    depth : int
        How many more levels of known fields to read.

    Yields
    ------
    str
        The stored name of each family a module hides whose representative the
        set admits for the variable or one of its known fields.
    """
    representative = nabla.find(variable)
    known = nabla.positive.get(representative)
    if known is not None:
        key, fields = known
        if key.startswith("literal:"):
            return
        alternative = space.alternative(representative, key, nabla.assumptions)
        assert alternative is not None
        assert alternative.form != "hidden", (
            "no pattern names the representative of a hidden family"
        )
        if depth > 0:
            for field in fields:
                yield from _hidden(nabla, field, space, depth - 1)
        return
    structure = space.structure_of(space.types[representative], nabla.assumptions)
    if structure.lowering == "literal":
        return
    excluded = nabla.negative.get(representative, frozenset())
    for alternative in structure.alternatives():
        if (
            alternative.form == "hidden"
            and alternative.key not in excluded
            and structure.possible(alternative)
        ):
            yield alternative.name


def _render_alternative(alternative: Alternative, fields: tuple[Phrase, ...]) -> Phrase:
    """Render an alternative applied to rendered fields.

    Parameters
    ----------
    alternative : Alternative
        The alternative.
    fields : tuple[Phrase, ...]
        Its rendered fields.

    Returns
    -------
    Phrase
        The pattern, which keeps the constructor or family it names.
    """
    name = mention_name(alternative.name)
    if alternative.form == "hidden":
        return phrase("_ (a ", name, " no client can build)")
    if alternative.form == "tuple":
        return phrase("(", *_separated(fields, ", "), ")")
    if alternative.form == "record":
        return phrase(
            "{",
            *_separated(
                tuple(
                    phrase(f"{label} = ", field)
                    for label, field in zip(alternative.labels, fields, strict=True)
                ),
                ", ",
            ),
            "}",
        )
    if not fields:
        return phrase(name)
    return phrase(name, "(", *_separated(fields, ", "), ")")


def _separated(phrases: tuple[Phrase, ...], separator: str) -> tuple[str | Phrase, ...]:
    """Phrases with text between each two, to be spread into `phrase`.

    Parameters
    ----------
    phrases : tuple[Phrase, ...]
        The phrases, in order.
    separator : str
        The text between two consecutive phrases.

    Returns
    -------
    tuple[str | Phrase, ...]
        The pieces.
    """
    pieces: list[str | Phrase] = []
    for item in phrases:
        if pieces:
            pieces.append(separator)
        pieces.append(item)
    return tuple(pieces)


def check_coverage(
    clauses: tuple[Clause, ...],
    scrutinee: TypeExpr,
    structure_of: StructureUnder,
    assumptions: tuple[IndexEquation, ...] = (),
) -> CoverageReport:
    """Check a match for exhaustiveness and redundancy.

    Parameters
    ----------
    clauses : tuple[Clause, ...]
        The clauses, in order.
    scrutinee : TypeExpr
        The type of the value matched.
    structure_of : StructureUnder
        Describes the matching structure of a type under index equations.
    assumptions : tuple[IndexEquation, ...]
        The index equations the enclosing matches established.

    Returns
    -------
    CoverageReport
        Witnesses of the values no clause matches, and the clauses and
        or-pattern alternatives no value reaches.
    """
    space = _Space(structure_of=structure_of)
    root = space.fresh(scrutinee)
    uncovered: list[_Nabla] = [_Nabla(assumptions=assumptions)]
    redundant: list[Redundancy] = []
    for position, clause in enumerate(clauses):
        reached_any = False
        unreached: list[tuple[int, ...]] = []
        for choices, guards in list(_expansions(clause.pattern, root, space)):
            covered = uncovered
            remaining: list[_Nabla] = []
            for guard in guards:
                for nabla in covered:
                    refuted = _refute(nabla, guard, space)
                    if refuted is not None:
                        remaining.append(refuted)
                covered = [
                    assumed
                    for nabla in covered
                    if (assumed := _assume(nabla, guard, space)) is not None
                ]
            reaching = [nabla for nabla in covered if _inhabited(nabla, space)]
            if reaching:
                reached_any = True
            else:
                unreached.append(choices)
            if clause.guarded:
                remaining.extend(covered)
            if len(remaining) > _LIMIT:
                remaining = uncovered
            uncovered = remaining
        if not reached_any:
            redundant.append(Redundancy(clause=position))
        else:
            redundant.extend(
                Redundancy(clause=position, alternative=choices)
                for choices in unreached
                if choices
            )
    witnesses: list[Phrase] = []
    hidden: list[str] = []
    for nabla in uncovered:
        if not _inhabited(nabla, space):
            continue
        for family in _hidden(nabla, root, space, _FUEL):
            if family not in hidden:
                hidden.append(family)
        if len(witnesses) >= 3:
            continue
        rendered = _render(nabla, root, space, _FUEL)
        if rendered not in witnesses:
            witnesses.append(rendered)
    return CoverageReport(
        witnesses=tuple(witnesses), redundant=tuple(redundant), hidden=tuple(hidden)
    )


__all__ = [
    "Clause",
    "CoverageReport",
    "Redundancy",
    "check_coverage",
]
