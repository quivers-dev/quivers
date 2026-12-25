"""GADT branch refinement and conservative coverage interfaces."""

from __future__ import annotations

from quivers._values import OPAQUE_BY_VALUE
from quivers.qiec._models import QiecModel
import didactic.api as dx

from enum import Enum

from typing import cast

from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.effects import EMPTY_ROW, EffectRow
from quivers.qiec.evidence import BranchGiven
from quivers.qiec.identifiers import (
    ConstructorId,
    EqualityId,
    StaticScopeId,
    StaticVariableId,
)
from quivers.qiec.kinds import (
    EFFECT,
    EffectBinder,
    IndexBinder,
    IndexSort,
    Kind,
    TypeBinder,
)
from quivers.qiec.substitution import (
    StaticSubstitution,
    instantiate_telescope,
    substitute_static,
)
from quivers.qiec.types import (
    EffectVariable,
    EffectRef,
    EqualityType,
    IndexConstructor,
    IndexInstantiation,
    IndexLiteral,
    IndexProduct,
    IndexSum,
    IndexTerm,
    IndexVariable,
    ShapeIndex,
    StaticArgument,
    TypeApplication,
    TypeExpr,
    TypeVariable,
)


class CoverageStatus(str, Enum):
    """Whether a set of branch patterns covers a family."""

    COMPLETE = "complete"
    INCOMPLETE = "incomplete"
    UNKNOWN = "unknown"


class Reachability(str, Enum):
    """Whether a branch can be entered, as far as its equalities decide."""

    REACHABLE = "reachable"
    IMPOSSIBLE = "impossible"
    UNKNOWN = "unknown"


class BranchPattern(QiecModel):
    """The shape of one case branch, as coverage sees it.

    Parameters
    ----------
    constructor
        The constructor the branch matches, or ``None`` for a wildcard.
    guarded
        Whether the branch carries a guard that may reject a matching value,
        which keeps it from counting toward completeness.
    """

    constructor: ConstructorId | None = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    guarded: bool = False


class CoverageResult(QiecModel):
    """The outcome of checking branch patterns against a family.

    Parameters
    ----------
    status
        Whether the patterns cover the family.
    missing
        Constructors no pattern matches.
    duplicates
        Constructors more than one pattern matches.
    """

    status: CoverageStatus = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    missing: tuple[ConstructorId, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    duplicates: tuple[ConstructorId, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )


class BranchRefinement(QiecModel):
    """Rigid skolems and local equalities available inside one branch.

    Parameters
    ----------
    skolems
        The names of the branch's rigid static variables.
    givens
        The equalities the branch's constructor makes available.
    reachability
        Whether the givens are jointly satisfiable, as far as the unifier
        decides.
    """

    skolems: tuple[str, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    givens: tuple[BranchGiven, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    reachability: Reachability = dx.field(
        default=Reachability.UNKNOWN, opaque=True, extras=OPAQUE_BY_VALUE
    )


def _binder_classifier(
    binder: TypeBinder | IndexBinder | EffectBinder,
) -> Kind | IndexSort:
    """The kind or sort that classifies what a binder ranges over.

    Parameters
    ----------
    binder : TypeBinder or IndexBinder or EffectBinder
        The binder to classify.

    Returns
    -------
    Kind or IndexSort
        A type binder's kind, an index binder's sort, or the effect kind
        for an effect binder, which ranges over a single classifier.
    """
    if isinstance(binder, TypeBinder):
        return binder.kind
    if isinstance(binder, IndexBinder):
        return binder.sort
    return EFFECT


def _closed_distinct(left: StaticArgument, right: StaticArgument) -> bool:
    """Recognize only contradictions justified by free constructors.

    Parameters
    ----------
    left : StaticArgument
        One side of the equation.
    right : StaticArgument
        The other side.

    Returns
    -------
    bool
        True only when the two cannot be equal because distinct
        constructors are distinct. False covers both "provably equal" and
        "not known", since a conservative solver must not turn ignorance
        into a contradiction: a branch wrongly certified impossible would
        be dropped from coverage and from effect inference.
    """
    if isinstance(left, IndexLiteral) and isinstance(right, IndexLiteral):
        return left.sort == right.sort and left.value != right.value
    if isinstance(left, IndexConstructor) and isinstance(right, IndexConstructor):
        return left.sort == right.sort and left.name != right.name
    if isinstance(left, IndexLiteral) and isinstance(right, IndexConstructor):
        return (
            isinstance(left.value, str)
            and left.sort == right.sort
            and left.value != right.name
        )
    if isinstance(left, IndexConstructor) and isinstance(right, IndexLiteral):
        return _closed_distinct(right, left)
    if isinstance(left, TypeApplication) and isinstance(right, TypeApplication):
        return left.constructor.id != right.constructor.id
    if isinstance(left, EffectRef) and isinstance(right, EffectRef):
        return left.id != right.id
    return False


type IndexEquation = tuple[StaticArgument, StaticArgument]
"""Two static terms an enclosing branch has shown equal."""


def given_equations(givens: tuple[BranchGiven, ...]) -> tuple[IndexEquation, ...]:
    """The equations a context's branch givens state.

    Parameters
    ----------
    givens : tuple[BranchGiven, ...]
        Evidence introduced by enclosing case branches.

    Returns
    -------
    tuple[IndexEquation, ...]
        Each given's two sides.
    """
    return tuple((given.equality.left, given.equality.right) for given in givens)


def _variable_key(term: StaticArgument) -> tuple[str, object] | None:
    """The key a static variable is solved under, or ``None`` for a non-variable.

    Parameters
    ----------
    term : StaticArgument
        A static term.

    Returns
    -------
    tuple[str, object] or None
        A rigid variable's identity, or a named variable's namespace and
        name.
    """
    if isinstance(term, TypeVariable | IndexVariable | EffectVariable):
        if term.identity is not None:
            return ("rigid", term.identity)
        return (term.tag, term.name)
    return None


def _substitution(
    solution: dict[tuple[str, object], StaticArgument],
) -> StaticSubstitution:
    """The substitution a unifier's solution denotes.

    Parameters
    ----------
    solution : dict[tuple[str, object], StaticArgument]
        Solved variables by key.

    Returns
    -------
    StaticSubstitution
        Rigid variables bound by identity, the others by name.
    """
    types: list[tuple[str, TypeExpr]] = []
    indices: list[tuple[str, IndexTerm]] = []
    effects: list[tuple[str, EffectRef | EffectVariable]] = []
    rigid: list[tuple[StaticVariableId, StaticArgument]] = []
    for (namespace, name), value in solution.items():
        if namespace == "rigid":
            rigid.append((cast(StaticVariableId, name), value))
        elif namespace == "index_variable":
            indices.append((cast(str, name), cast(IndexTerm, value)))
        elif namespace == "effect_variable":
            effects.append((cast(str, name), cast(EffectRef | EffectVariable, value)))
        else:
            types.append((cast(str, name), cast(TypeExpr, value)))
    return StaticSubstitution(
        types=tuple(types),
        indices=tuple(indices),
        effects=tuple(effects),
        rigid=tuple(rigid),
    )


def _resolve(
    term: StaticArgument, solution: dict[tuple[str, object], StaticArgument]
) -> StaticArgument:
    """Apply a solution to a term until nothing more changes.

    Parameters
    ----------
    term : StaticArgument
        The term.
    solution : dict[tuple[str, object], StaticArgument]
        Solved variables by key.

    Returns
    -------
    StaticArgument
        The term with every solved variable replaced, transitively.
    """
    if not solution:
        return term
    substitution = _substitution(solution)
    current = term
    for _ in range(len(solution) + 1):
        following = substitute_static(current, substitution)
        if following == current:
            break
        current = following
    return current


def _mentions(term: StaticArgument, key: tuple[str, object]) -> bool:
    """Whether a term mentions the variable with a key.

    Parameters
    ----------
    term : StaticArgument
        The term.
    key : tuple[str, object]
        The variable's key.

    Returns
    -------
    bool
        True when the variable occurs in the term.
    """
    if _variable_key(term) == key:
        return True
    return any(_mentions(child, key) for child in _static_children(term))


def _static_children(term: StaticArgument) -> tuple[StaticArgument, ...]:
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
    if isinstance(term, IndexConstructor):
        return tuple(term.arguments)
    if isinstance(term, IndexInstantiation):
        return (term.body, *term.values)
    if isinstance(term, IndexSum):
        return tuple(term.terms)
    if isinstance(term, IndexProduct):
        return tuple(term.factors)
    if isinstance(term, ShapeIndex):
        return tuple(term.dimensions)
    if isinstance(term, EqualityType):
        return (term.left, term.right)
    return ()


class _Contradiction(Exception):
    """Raised inside unification when two terms can never be equal."""


def _unify(
    left: StaticArgument,
    right: StaticArgument,
    solution: dict[tuple[str, object], StaticArgument],
) -> None:
    """Extend a solution so two terms become equal, where that is decidable.

    Distinct constructors are distinct and constructors are injective,
    which is all the unifier assumes. A sum or product of index variables
    is not solved: an equation involving one is left undecided, which never
    yields a contradiction.

    Parameters
    ----------
    left, right : StaticArgument
        The two terms.
    solution : dict[tuple[str, object], StaticArgument]
        The solution so far, extended in place.

    Raises
    ------
    _Contradiction
        If the terms are built by distinct constructors.
    """
    left = _resolve(left, solution)
    right = _resolve(right, solution)
    if left == right:
        return
    for variable, other in ((left, right), (right, left)):
        key = _variable_key(variable)
        if key is not None:
            if _mentions(other, key):
                if isinstance(other, IndexConstructor | TypeApplication):
                    raise _Contradiction
                return
            solution[key] = other
            return
    if isinstance(left, IndexSum | IndexProduct | IndexInstantiation) or isinstance(
        right, IndexSum | IndexProduct | IndexInstantiation
    ):
        return
    if _closed_distinct(left, right):
        raise _Contradiction
    if isinstance(left, IndexConstructor) and isinstance(right, IndexConstructor):
        if len(left.arguments) != len(right.arguments):
            raise _Contradiction
        for a, b in zip(left.arguments, right.arguments, strict=True):
            _unify(a, b, solution)
        return
    if isinstance(left, TypeApplication) and isinstance(right, TypeApplication):
        for a, b in zip(left.arguments, right.arguments, strict=True):
            _unify(a, b, solution)
        return
    if isinstance(left, EffectRef) and isinstance(right, EffectRef):
        for a, b in zip(left.arguments, right.arguments, strict=True):
            _unify(a, b, solution)
        return
    if isinstance(left, ShapeIndex) and isinstance(right, ShapeIndex):
        if len(left.dimensions) != len(right.dimensions):
            raise _Contradiction
        for a, b in zip(left.dimensions, right.dimensions, strict=True):
            _unify(a, b, solution)


def solve_equations(
    equations: tuple[IndexEquation, ...],
) -> StaticSubstitution | None:
    """The most general unifier of static equations, or ``None`` if they contradict.

    Every static variable, rigid or named, is an unknown. The result is
    sound for both uses the checker makes of it: when it is ``None`` no
    instantiation satisfies the equations, so a branch that requires
    them is unreachable; and two terms it makes syntactically equal are
    equal under every instantiation that satisfies them.

    Parameters
    ----------
    equations : tuple[IndexEquation, ...]
        The equations.

    Returns
    -------
    StaticSubstitution or None
        The unifier, applied transitively by `apply_unifier`, or ``None``.
    """
    solution: dict[tuple[str, object], StaticArgument] = {}
    try:
        for left, right in equations:
            _unify(left, right, solution)
    except _Contradiction:
        return None
    resolved = {key: _resolve(value, solution) for key, value in solution.items()}
    return _substitution(resolved)


def apply_unifier(term: StaticArgument, unifier: StaticSubstitution) -> StaticArgument:
    """A term with a unifier applied.

    Parameters
    ----------
    term : StaticArgument
        The term.
    unifier : StaticSubstitution
        A result of `solve_equations`.

    Returns
    -------
    StaticArgument
        The term with every solved variable replaced.
    """
    return substitute_static(term, unifier)


def equal_under(
    left: StaticArgument, right: StaticArgument, equations: tuple[IndexEquation, ...]
) -> bool:
    """Whether two static terms are equal given some equations.

    Parameters
    ----------
    left, right : StaticArgument
        The terms.
    equations : tuple[IndexEquation, ...]
        Equations known to hold, such as a branch's givens.

    Returns
    -------
    bool
        True when the terms are syntactically equal, when the equations
        contradict (the position is unreachable), or when the equations'
        most general unifier makes them equal.
    """
    if left == right:
        return True
    if not equations:
        return False
    unifier = solve_equations(equations)
    if unifier is None:
        return True
    return apply_unifier(left, unifier) == apply_unifier(right, unifier)


def check_coverage(
    family: FamilyDecl,
    patterns: tuple[BranchPattern, ...],
    *,
    certified_impossible: frozenset[ConstructorId] = frozenset(),
    default: bool = False,
) -> CoverageResult:
    """Check constructor coverage without pretending opaque cases are total.

    Parameters
    ----------
    family : FamilyDecl
        The family being matched on.
    patterns : tuple[BranchPattern, ...]
        The branch patterns written, in source order.
    certified_impossible : frozenset[ConstructorId]
        Constructors an equality solver has proven cannot occur, which
        may therefore be omitted without making the match incomplete.
    default : bool
        Whether the match has a body for the constructors no pattern names.

    Returns
    -------
    CoverageResult
        The status, the constructors still missing, and any matched
        twice. The status is `UNKNOWN` rather than `COMPLETE` whenever
        the family is open, a pattern is a wildcard or guarded, or a
        pattern names a constructor the family does not declare, since
        none of those can be decided here.
    """
    known = tuple(
        pattern.constructor for pattern in patterns if pattern.constructor is not None
    )
    seen: set[ConstructorId] = set()
    duplicates: list[ConstructorId] = []
    for constructor in known:
        if constructor in seen and constructor not in duplicates:
            duplicates.append(constructor)
        seen.add(constructor)

    missing = tuple(
        constructor
        for constructor in family.constructors
        if constructor not in seen and constructor not in certified_impossible
    )
    unresolved = (
        not family.closed
        or any(pattern.constructor is None or pattern.guarded for pattern in patterns)
        or any(constructor not in family.constructors for constructor in known)
    )
    if unresolved:
        status = CoverageStatus.UNKNOWN
    elif duplicates or (missing and not default):
        status = CoverageStatus.INCOMPLETE
    else:
        status = CoverageStatus.COMPLETE
    return CoverageResult(status=status, missing=missing, duplicates=tuple(duplicates))


def refine_branch(
    family: FamilyDecl,
    constructor: ConstructorDecl,
    scrutinee: TypeApplication,
    constructor_arguments: tuple[StaticArgument, ...],
    assumptions: tuple[IndexEquation, ...] = (),
) -> BranchRefinement:
    """Introduce constructor skolems and index equalities for a branch.

    The branch's equations (each scrutinee index equals the constructor's
    result index) are solved by first-order unification together with the
    equations of the enclosing branches. Indices the enclosing equations
    already make equal are reachable; equations with no solution, because
    distinct constructors would have to be equal at some depth, are
    impossible; all others remain ``UNKNOWN`` and still contribute branch
    effects and coverage.

    Parameters
    ----------
    family : FamilyDecl
        The family being matched on.
    constructor : ConstructorDecl
        The constructor this branch matches.
    scrutinee : TypeApplication
        The applied family type being scrutinised, supplying the
        parameters and the indices to be refined.
    constructor_arguments : tuple[StaticArgument, ...]
        Arguments instantiating the constructor's local telescope,
        normally the rigid skolems from `constructor_skolems`.
    assumptions : tuple[IndexEquation, ...]
        Equations the enclosing branches established, which the branch's
        own equations are solved together with.

    Returns
    -------
    BranchRefinement
        The skolems in scope, the equalities the match makes available,
        and whether the branch is reachable.

    Raises
    ------
    TypeError
        If the constructor belongs to another family, if the scrutinee
        does not inhabit the matched family, or if the scrutinee supplies
        the wrong number of arguments.
    """
    if constructor.family != family.id:
        raise TypeError(f"constructor {constructor.name!r} belongs to another family")
    if scrutinee.constructor != family.type_constructor:
        raise TypeError("scrutinee does not inhabit the matched family")

    parameter_count = len(family.parameters)
    expected_count = parameter_count + len(family.indices)
    if len(scrutinee.arguments) != expected_count:
        raise TypeError(
            f"family {family.name!r} expects {expected_count} arguments, "
            f"got {len(scrutinee.arguments)}"
        )
    parameter_substitution = instantiate_telescope(
        family.parameters,
        scrutinee.arguments[:parameter_count],
    )
    local_substitution = instantiate_telescope(
        constructor.telescope,
        constructor_arguments,
    )
    substitution = StaticSubstitution(
        types=(*parameter_substitution.types, *local_substitution.types),
        indices=(*parameter_substitution.indices, *local_substitution.indices),
        effects=(*parameter_substitution.effects, *local_substitution.effects),
    )

    actual_indices = scrutinee.arguments[parameter_count:]
    if len(constructor.result_indices) != len(actual_indices):
        raise TypeError(
            f"constructor {constructor.name!r} returns the wrong number of indices"
        )

    givens: list[BranchGiven] = []
    equations: list[IndexEquation] = []
    for position, (binder, actual, result) in enumerate(
        zip(family.indices, actual_indices, constructor.result_indices, strict=True)
    ):
        result = substitute_static(result, substitution)
        equality = EqualityType(
            kind=_binder_classifier(binder), left=actual, right=result
        )
        equality_id = EqualityId.derive(constructor.id, position, equality)
        givens.append(BranchGiven(id=equality_id, equality=equality))
        equations.append((actual, result))

    unifier = solve_equations((*assumptions, *equations))
    known = solve_equations(assumptions)
    if unifier is None or known is None:
        reachability = Reachability.IMPOSSIBLE
    elif all(
        apply_unifier(actual, known) == apply_unifier(result, known)
        for actual, result in equations
    ):
        reachability = Reachability.REACHABLE
    else:
        reachability = Reachability.UNKNOWN
    return BranchRefinement(
        skolems=tuple(binder.name for binder in constructor.telescope),
        givens=tuple(givens),
        reachability=reachability,
    )


def constructor_skolems(
    constructor: ConstructorDecl,
    scope: StaticScopeId,
) -> tuple[StaticArgument, ...]:
    """Create rigid static variables for a constructor's local telescope.

    Parameters
    ----------
    constructor : ConstructorDecl
        The constructor whose telescope to instantiate.
    scope : StaticScopeId
        Identity of the branch scope. It enters each variable's identity,
        so skolems from two branches are never confused and cannot be
        mistaken for one another when a type escapes.

    Returns
    -------
    tuple[StaticArgument, ...]
        One rigid variable per binder, in telescope order.
    """
    arguments: list[StaticArgument] = []
    for position, binder in enumerate(constructor.telescope):
        identity = StaticVariableId.derive(
            scope,
            constructor.id,
            position,
            binder.tag,
        )
        if isinstance(binder, TypeBinder):
            arguments.append(
                TypeVariable(name=binder.name, kind=binder.kind, identity=identity)
            )
        elif isinstance(binder, IndexBinder):
            arguments.append(
                IndexVariable(name=binder.name, sort=binder.sort, identity=identity)
            )
        elif isinstance(binder, EffectBinder):
            arguments.append(EffectVariable(name=binder.name, identity=identity))
    return tuple(arguments)


def check_indexed_coverage(
    family: FamilyDecl,
    constructors: tuple[ConstructorDecl, ...],
    scrutinee: TypeApplication,
    patterns: tuple[BranchPattern, ...],
    assumptions: tuple[IndexEquation, ...] = (),
    *,
    default: bool = False,
) -> CoverageResult:
    """Coverage with omissions justified by closed-index contradiction.

    Only constructors that the small equality solver certifies as impossible
    may be omitted.  An unknown result remains a required case.

    Parameters
    ----------
    family : FamilyDecl
        The family being matched on.
    constructors : tuple[ConstructorDecl, ...]
        Declarations of the family's constructors, needed to refine each
        one against the scrutinee.
    scrutinee : TypeApplication
        The applied family type being matched.
    patterns : tuple[BranchPattern, ...]
        The branch patterns written.
    assumptions : tuple[IndexEquation, ...]
        Equations the enclosing branches established.
    default : bool
        Whether the match has a body for the constructors no pattern names.

    Returns
    -------
    CoverageResult
        Coverage judged against the constructors that remain possible. With
        a default, ``missing`` holds the constructors it can run for.

    Raises
    ------
    TypeError
        If a constructor belongs to another family, or the scrutinee does
        not inhabit the matched family.
    """
    impossible: set[ConstructorId] = set()
    for constructor in constructors:
        scope = StaticScopeId.derive(
            "coverage",
            family.id,
            constructor.id,
            scrutinee,
        )
        refinement = refine_branch(
            family,
            constructor,
            scrutinee,
            constructor_skolems(constructor, scope),
            assumptions,
        )
        if refinement.reachability is Reachability.IMPOSSIBLE:
            impossible.add(constructor.id)
    return check_coverage(
        family,
        patterns,
        certified_impossible=frozenset(impossible),
        default=default,
    )


def join_branch_rows(
    branches: tuple[tuple[Reachability, EffectRow], ...],
) -> EffectRow:
    """Union effects of every possibly reachable branch.

    ``UNKNOWN`` is intentionally treated as reachable.  Dropping it would make
    an incomplete equality solver unsound for effect inference.

    Parameters
    ----------
    branches : tuple[tuple[Reachability, EffectRow], ...]
        Each branch's reachability and the row its body performs.

    Returns
    -------
    EffectRow
        The union over every branch not certified impossible. Only a
        proven contradiction removes a branch's effects from the result.

    Raises
    ------
    ValueError
        If two reachable branches bind one instance to different
        interfaces, or their open tails cannot merge.
    """
    result = EMPTY_ROW
    for reachability, row in branches:
        if reachability is not Reachability.IMPOSSIBLE:
            result = result.union(row)
    return result


__all__ = [
    "BranchPattern",
    "BranchRefinement",
    "CoverageResult",
    "CoverageStatus",
    "IndexEquation",
    "Reachability",
    "apply_unifier",
    "check_coverage",
    "check_indexed_coverage",
    "equal_under",
    "given_equations",
    "solve_equations",
    "constructor_skolems",
    "join_branch_rows",
    "refine_branch",
]
