"""Equational theories on binding signatures: checked rewriting and normalizers.

An `EquationalTheory` declares second-order equations over a `Signature`
[@fiore2010second; @fiore2010algebraic]. An oriented equation is a
`RewriteRule` whose left side is in Miller's pattern fragment, so the rules
form a higher-order pattern rewrite system [@mayr1998higher]. Such a system
is confluent when it terminates and every critical pair joins, and its
normal forms then decide the equational theory of its rules
[@hamana2017decidable]. `check_theory` establishes both, soundly and
incompletely:

- **Critical pairs.** Every overlap of two left sides is computed by
  higher-order pattern unification (`quivers.structural.patterns`). Each
  peak is instantiated with a generic constant for every unsolved
  metavariable, both reducts are normalized, and a pair whose normal forms
  differ is reported with its peak.
- **Termination.** A recursive path order is searched for: a precedence on
  the constructors under which every left side is greater than its right
  side [@dershowitz1982orderings; @baader1998term]. The search reads each
  rule first-order, with binders as ordinary symbols, bound variables as
  one least constant, and metavariables as variables. This reading is
  sound when every right-side metavariable is applied to variables only,
  because instantiating it then renames and never copies a term; a rule
  that instantiates a metavariable with a term is not ordered, and its
  theory needs the recorded assumption ``assume terminating``.

The result records each law's status with `quivers.core.laws` evidence:
termination is proved by the path order found, or assumed when declared;
confluence is proved from joinable critical pairs and proved termination,
or assumed when termination is.

`RewriteSystem.normalize` computes normal forms under a strategy:
innermost, outermost, or node-wise during construction (`RewriteSystem.build`).
Normal forms are memoized in a table keyed by the term, whose hash is
structural and cached, so a shared subterm is normalized once.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator, Mapping, Sequence
from enum import Enum

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, ValueModel
from quivers.core.laws import (
    Assumed,
    Citation,
    ClaimSubject,
    Law,
    LawClaim,
    Proved,
)
from quivers.structural.binding import BOUND_VAR, content_hash, show
from quivers.structural.patterns import (
    FreeVariable,
    MetaSort,
    Metavariable,
    Pattern,
    PatternApplication,
    PatternArgument,
    PatternError,
    PatternVariable,
    Solution,
    UnificationProblem,
    argument_index,
    check_miller_pattern,
    check_pattern_sorts,
    generic_name,
    index_or_term,
    instantiate_pattern,
    match,
    metavariables,
    render_pattern,
)
from quivers.structural.signature import (
    Constructor,
    Signature,
    Term,
    TermArg,
    bound_var,
)


class RewriteError(ValueError):
    """A rewrite system or equational theory is ill-formed or fails a check."""


class RewriteLimitExceeded(RewriteError):
    """Normalization took more steps than its budget allows."""


class Strategy(str, Enum):
    """Where a normalizer looks for the next redex.

    ``INNERMOST`` normalizes arguments before their parent, ``OUTERMOST``
    contracts the leftmost-outermost redex first, and ``NODEWISE``
    normalizes each node as it is built from normal arguments, so a term
    built by `RewriteSystem.build` is normal at every stage.
    """

    INNERMOST = "innermost"
    OUTERMOST = "outermost"
    NODEWISE = "nodewise"


# ---------------------------------------------------------------------------
# rules and laws


class Equation(ValueModel):
    """A named second-order equation between two patterns.

    Parameters
    ----------
    name : str
        Its name.
    left, right : Pattern
        Its two sides.
    sort : str
        The sort of both sides.
    metas : dict of str to MetaSort
        The type of every metavariable it uses.
    oriented : bool
        Whether it is a rule ``left ~> right`` rather than a law.
    inherited : bool
        Whether a syntax that the signature extends states it, or it is
        the image of such an equation at an extending sort.
    line, col : int
        Its source position, zero when built in Python.
    """

    name: str
    left: Pattern = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    right: Pattern = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    sort: str
    metas: dict = dx.field(default_factory=dict, opaque=True, extras=OPAQUE_BY_VALUE)
    oriented: bool = False
    inherited: bool = False
    line: int = 0
    col: int = 0

    def text(self, signature: Signature) -> str:
        """The equation as source writes it.

        Parameters
        ----------
        signature : Signature
            The signature.

        Returns
        -------
        str
            ``left = right`` or ``left ~> right``.
        """
        relation = "~>" if self.oriented else "="
        return (
            f"{render_pattern(self.left, signature)} {relation} "
            f"{render_pattern(self.right, signature)}"
        )


def make_equation(
    name: str,
    left: Pattern,
    right: Pattern,
    signature: Signature,
    *,
    oriented: bool,
    line: int = 0,
    col: int = 0,
) -> Equation:
    """Check an equation's sorts and scopes and record its metavariables.

    Both sides must be closed patterns of one sort. Every metavariable of
    the right side occurs on the left with the same arity. A rule's left
    side is in Miller's pattern fragment.

    Parameters
    ----------
    name : str
        Its name.
    left, right : Pattern
        Its sides.
    signature : Signature
        The signature.
    oriented : bool
        Whether it is a rule.
    line, col : int
        Its source position.

    Returns
    -------
    Equation
        The checked equation.

    Raises
    ------
    RewriteError
        If a side is ill-sorted, a right-side metavariable is unbound, or a
        rule's left side is outside the pattern fragment; the message names
        the equation.
    """
    metas: dict[str, MetaSort] = {}
    try:
        if oriented:
            check_miller_pattern(left, signature)
        sort = check_pattern_sorts(left, signature, (), None, metas)
        left_metas = set(metas)
        check_pattern_sorts(right, signature, (), sort, metas)
    except PatternError as error:
        raise RewriteError(f"equation {name!r}: {error}") from error
    unbound = sorted(set(metas) - left_metas)
    if oriented and unbound:
        raise RewriteError(
            f"rule {name!r}: metavariable {unbound[0]!r} of the right side does not "
            "occur on the left side"
        )
    return Equation(
        name=name,
        left=left,
        right=right,
        sort=sort,
        metas=metas,
        oriented=oriented,
        line=line,
        col=col,
    )


# ---------------------------------------------------------------------------
# the rewrite system


class RewriteSystem:
    """A higher-order pattern rewrite system with memoized normal forms.

    Parameters
    ----------
    signature : Signature
        The signature of the terms.
    rules : Sequence of Equation
        Oriented equations.
    max_steps : int
        The number of contractions one normalization may make.

    Raises
    ------
    RewriteError
        If a rule is not oriented.
    """

    def __init__(
        self,
        signature: Signature,
        rules: Sequence[Equation],
        max_steps: int = 100_000,
    ) -> None:
        for rule in rules:
            if not rule.oriented:
                raise RewriteError(f"equation {rule.name!r} is not an oriented rule")
        self.signature = signature
        self.rules = tuple(rules)
        self.max_steps = max_steps
        self._by_root: dict[str, list[Equation]] = {}
        for rule in self.rules:
            assert isinstance(rule.left, PatternApplication)
            self._by_root.setdefault(rule.left.op, []).append(rule)
        self._normal: dict[Term, Term] = {}
        self.steps = 0

    def with_signature(self, signature: Signature) -> RewriteSystem:
        """The same rules over an extended signature.

        Parameters
        ----------
        signature : Signature
            A signature that declares every constructor of this one.

        Returns
        -------
        RewriteSystem
            A system with a fresh memo table.
        """
        return RewriteSystem(signature, self.rules, self.max_steps)

    # -- one step --------------------------------------------------------

    def contract(self, term: Term) -> tuple[Equation, Term] | None:
        """Contract a redex at the root, by the first rule that matches.

        Parameters
        ----------
        term : Term
            The term.

        Returns
        -------
        tuple of Equation and Term, or None
            The rule and the contractum, or ``None`` when the root is not a
            redex.
        """
        for rule in self._by_root.get(term.op, ()):
            solutions = match(rule.left, term, self.signature)
            if solutions is None:
                continue
            result = instantiate_pattern(rule.right, solutions, self.signature)
            assert isinstance(result, Term)
            return rule, result
        return None

    def _count(self) -> None:
        """Count one contraction against the budget.

        Raises
        ------
        RewriteLimitExceeded
            If the budget is spent.
        """
        self.steps += 1
        if self.steps > self.max_steps:
            raise RewriteLimitExceeded(
                f"normalization exceeded {self.max_steps} steps; the rules may not "
                "terminate on this term"
            )

    # -- strategies ------------------------------------------------------

    def normalize(self, term: Term, strategy: Strategy = Strategy.INNERMOST) -> Term:
        """The normal form of a term.

        Parameters
        ----------
        term : Term
            The term.
        strategy : Strategy
            Where to contract first. Every strategy reaches the same normal
            form when the system is confluent and terminating.

        Returns
        -------
        Term
            Its normal form.

        Raises
        ------
        RewriteLimitExceeded
            If more than ``max_steps`` contractions are needed.
        """
        self.steps = 0
        if strategy is Strategy.OUTERMOST:
            return self._outermost(term)
        return self._innermost(term)

    def build(self, op: str, arguments: Sequence[TermArg]) -> Term:
        """Build a node from normal arguments and normalize it at once.

        This is node-wise normalization: a term assembled bottom-up through
        `build` is normal at every node, which is how a derivation that
        constructs meanings item by item keeps them small.

        Parameters
        ----------
        op : str
            The constructor.
        arguments : Sequence of TermArg
            Its arguments, each already normal.

        Returns
        -------
        Term
            The normal form of the node.
        """
        self.steps = 0
        node = Term(op=op, args=tuple(arguments))
        known = self._normal.get(node)
        if known is not None:
            return known
        result = self._root_normal(node)
        self._normal[node] = result
        return result

    def _root_normal(self, node: Term) -> Term:
        """Normalize a node whose arguments are normal.

        Parameters
        ----------
        node : Term
            The node.

        Returns
        -------
        Term
            Its normal form.
        """
        contracted = self.contract(node)
        if contracted is None:
            return node
        self._count()
        return self._innermost(contracted[1])

    def _innermost(self, term: Term) -> Term:
        """Innermost normalization with an explicit stack and a memo table.

        A frame normalizes one node: its arguments first, then the node.
        When the node contracts, the frame is replaced by one for the
        contractum, and every node it replaced is memoized to the
        contractum's normal form, so neither long spines nor long reduction
        sequences grow the interpreter's stack.

        Parameters
        ----------
        term : Term
            The term.

        Returns
        -------
        Term
            Its normal form.
        """
        known = self._normal.get(term)
        if known is not None:
            return known
        frames: list[tuple[Term, list[TermArg], list[Term]]] = [(term, [], [term])]
        result: Term | None = None
        while frames:
            node, done, originals = frames[-1]
            position = len(done)
            if position < len(node.args):
                argument = node.args[position]
                if isinstance(argument, Term):
                    known = self._normal.get(argument)
                    if known is not None:
                        done.append(known)
                    else:
                        frames.append((argument, [], [argument]))
                else:
                    done.append(argument)
                continue
            rebuilt = Term(op=node.op, args=tuple(done)) if node.args else node
            contracted = self.contract(rebuilt)
            if contracted is not None:
                self._count()
                contractum = contracted[1]
                known = self._normal.get(contractum)
                if known is None:
                    frames[-1] = (contractum, [], [*originals, contractum])
                    continue
                value = known
            else:
                value = rebuilt
                self._normal[rebuilt] = rebuilt
            frames.pop()
            for original in originals:
                self._normal[original] = value
            if frames:
                frames[-1][1].append(value)
            else:
                result = value
        assert result is not None
        return result

    def _outermost(self, term: Term) -> Term:
        """Leftmost-outermost normalization.

        Parameters
        ----------
        term : Term
            The term.

        Returns
        -------
        Term
            Its normal form.
        """
        while True:
            reduced = self._outermost_step(term)
            if reduced is None:
                return term
            self._count()
            term = reduced

    def _outermost_step(self, term: Term) -> Term | None:
        """Contract the leftmost-outermost redex.

        Parameters
        ----------
        term : Term
            The term.

        Returns
        -------
        Term or None
            The result, or ``None`` when the term is normal.
        """
        if term.op == BOUND_VAR:
            return None
        if self._normal.get(term) == term:
            return None
        contracted = self.contract(term)
        if contracted is not None:
            return contracted[1]
        for position, argument in enumerate(term.args):
            if not isinstance(argument, Term):
                continue
            reduced = self._outermost_step(argument)
            if reduced is not None:
                arguments = list(term.args)
                arguments[position] = reduced
                return Term(op=term.op, args=tuple(arguments))
        self._normal[term] = term
        return None

    def equal_modulo(self, left: Term, right: Term) -> bool:
        """Whether two terms have the same normal form.

        Parameters
        ----------
        left, right : Term
            The terms.

        Returns
        -------
        bool
            Equality modulo the rules, decided when they are confluent and
            terminating.
        """
        return self.normalize(left) == self.normalize(right)

    def is_normal(self, term: Term) -> bool:
        """Whether no subterm is a redex.

        Parameters
        ----------
        term : Term
            The term.

        Returns
        -------
        bool
            ``True`` for a normal form.
        """
        stack: list[Term] = [term]
        while stack:
            node = stack.pop()
            if node.op == BOUND_VAR:
                continue
            if self.contract(node) is not None:
                return False
            stack.extend(a for a in node.args if isinstance(a, Term))
        return True

    def normal_form_hash(self, term: Term) -> str:
        """The content hash of a term's normal form.

        Parameters
        ----------
        term : Term
            The term.

        Returns
        -------
        str
            A stable key for the term's class modulo the rules.
        """
        return content_hash(self.normalize(term))


# ---------------------------------------------------------------------------
# critical pairs


class _GenericDatum(str):
    """An unknown data value: the generic instance of a data metavariable.

    A critical pair stands for every instance of its metavariables, so a
    data metavariable the unifier leaves free is read as a value equal only
    to itself. It is a string of its own type, and data leaves compare by
    type as well as value, so it matches no literal of a rule and no other
    generic value.
    """

    __slots__ = ()

    def __eq__(self, other: object) -> bool:
        """Equality with another generic value of the same name only.

        Parameters
        ----------
        other : object
            The other value.

        Returns
        -------
        bool
            ``True`` when it is a generic value with the same text.
        """
        return type(other) is _GenericDatum and str.__eq__(self, other)

    def __ne__(self, other: object) -> bool:
        """The negation of `__eq__`.

        Parameters
        ----------
        other : object
            The other value.

        Returns
        -------
        bool
            ``True`` unless the values are equal.
        """
        return not self.__eq__(other)

    def __hash__(self) -> int:
        """The hash of the text, consistent with equality.

        Returns
        -------
        int
            The hash.
        """
        return str.__hash__(self)

    def __repr__(self) -> str:
        """The generic value written as its metavariable's generic name.

        Returns
        -------
        str
            ``?n``.
        """
        return str.__str__(self)


class CriticalPair(ValueModel):
    """An overlap of two rules and whether its two reducts join.

    Parameters
    ----------
    outer, inner : str
        The rule contracted at the root of the peak and the one contracted
        at ``position``.
    position : tuple of int
        The argument path from the root of the peak to the inner redex.
    peak : Term
        The most general term both rules rewrite, with a generic constant
        ``?M`` for each metavariable left free.
    left, right : Term
        The reducts by the outer and the inner rule.
    left_normal, right_normal : Term or None
        Their normal forms, ``None`` when normalization ran out of steps.
    joinable : bool
        Whether the normal forms are equal.
    """

    outer: str
    inner: str
    position: tuple[int, ...] = ()
    peak: Term = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    left: Term = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    right: Term = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    left_normal: Term | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    right_normal: Term | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    joinable: bool = False
    extended: Signature = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    def describe(self) -> str:
        """The pair as a diagnostic names it.

        Returns
        -------
        str
            The rules, the peak, and the two normal forms.
        """
        left = self.left_normal if self.left_normal is not None else self.left
        right = self.right_normal if self.right_normal is not None else self.right
        return (
            f"rules {self.outer!r} and {self.inner!r} overlap at "
            f"{show(self.peak, self.extended)}, which rewrites to "
            f"{show(left, self.extended)} and to {show(right, self.extended)}"
        )


def _positions(
    pattern: PatternArgument, signature: Signature, path: tuple[int, ...] = ()
) -> Iterator[tuple[int, ...]]:
    """The argument paths of a pattern's constructor applications.

    Parameters
    ----------
    pattern : PatternArgument
        The pattern.
    signature : Signature
        The signature.
    path : tuple of int
        The path to the pattern.

    Yields
    ------
    tuple of int
        Each path, in prefix order.
    """
    if not isinstance(pattern, PatternApplication):
        return
    yield path
    for position, argument in enumerate(pattern.args):
        yield from _positions(argument, signature, (*path, position))


def _rename_metas(equation: Equation, suffix: str) -> Equation:
    """Rename an equation's metavariables apart.

    Parameters
    ----------
    equation : Equation
        The equation.
    suffix : str
        Appended to every metavariable name.

    Returns
    -------
    Equation
        The renamed copy.
    """

    def visit(pattern: PatternArgument) -> PatternArgument:
        if isinstance(pattern, Metavariable):
            return Metavariable(
                name=pattern.name + suffix, args=tuple(visit(a) for a in pattern.args)
            )
        if isinstance(pattern, PatternApplication):
            return PatternApplication(
                op=pattern.op, args=tuple(visit(a) for a in pattern.args)
            )
        return pattern

    left = visit(equation.left)
    right = visit(equation.right)
    assert isinstance(left, PatternApplication | Metavariable | PatternVariable)
    assert isinstance(right, PatternApplication | Metavariable | PatternVariable)
    return equation.with_(
        left=left,
        right=right,
        metas={name + suffix: sort for name, sort in equation.metas.items()},
    )


def _subterm(
    problem: UnificationProblem,
    pattern: PatternArgument,
    path: tuple[int, ...],
) -> tuple[PatternArgument, tuple[int, ...], tuple[str, ...]]:
    """Open the binders along a path and return the subpattern there.

    Parameters
    ----------
    problem : UnificationProblem
        The problem, which names the opened variables.
    pattern : PatternArgument
        The pattern.
    path : tuple of int
        The argument path.

    Returns
    -------
    tuple
        The opened subpattern, the names of the opened variables outermost
        first, and their sorts.
    """
    names: list[int] = []
    sorts: list[str] = []
    for position in path:
        assert isinstance(pattern, PatternApplication)
        constructor = problem.signature.constructor(pattern.op)
        argument = pattern.args[position]
        bound = constructor.bound_at(position)
        if bound:
            frees = [problem.fresh_free(v.sort) for v in bound]
            names.extend(f.name for f in frees)
            sorts.extend(v.sort for v in bound)
            argument = problem.open(argument, frees)
        pattern = argument
    return pattern, tuple(names), tuple(sorts)


def _realize(
    problem: UnificationProblem,
    pattern: PatternArgument,
    scope: tuple[int, ...],
    path: tuple[int, ...],
    path_names: tuple[int, ...],
    signature: Signature,
) -> TermArg:
    """The term of a solved pattern, with generic constants for free metavariables.

    Parameters
    ----------
    problem : UnificationProblem
        The solved problem.
    pattern : PatternArgument
        The pattern, its enclosing binders opened.
    scope : tuple of int
        The opened variables in scope, outermost first.
    path : tuple of int
        The remaining path to the overlap, whose binders reuse the names
        unification gave them.
    path_names : tuple of int
        Those names, outermost first.
    signature : Signature
        The generic signature.

    Returns
    -------
    TermArg
        The term.
    """
    pattern = problem.resolve(pattern)
    if isinstance(pattern, FreeVariable):
        sorts = tuple(problem.free_sorts[name] for name in scope)
        position = scope.index(pattern.name)
        return bound_var(sorts[position], argument_index(sorts, position))
    if isinstance(pattern, PatternVariable):
        raise RewriteError("an unopened variable reached the critical pair builder")
    if isinstance(pattern, Metavariable):
        if signature.sorts[problem.sorts[pattern.name].result].kind == "data":
            return _GenericDatum(generic_name(pattern.name))
        arguments: list[TermArg] = []
        for argument in pattern.args:
            arguments.append(
                _realize(problem, argument, scope, (), path_names, signature)
            )
        return Term(op=generic_name(pattern.name), args=tuple(arguments))
    if isinstance(pattern, PatternApplication):
        constructor = signature.constructor(pattern.op)
        built: list[TermArg] = []
        used = 0
        for position, argument in enumerate(pattern.args):
            if not isinstance(
                argument,
                PatternApplication | Metavariable | PatternVariable | FreeVariable,
            ):
                built.append(argument)
                continue
            bound = constructor.bound_at(position)
            on_path = bool(path) and path[0] == position
            if bound:
                if on_path:
                    names = path_names[: len(bound)]
                    used = len(bound)
                else:
                    names = tuple(problem.fresh_free(v.sort).name for v in bound)
                frees = [FreeVariable(name=n) for n in names]
                argument = problem.open(argument, frees)
                inner_scope = scope + tuple(names)
            else:
                inner_scope = scope
            realized = _realize(
                problem,
                argument,
                inner_scope,
                path[1:] if on_path else (),
                path_names[used:] if on_path else (),
                signature,
            )
            built.append(
                index_or_term(realized, constructor.domain[position], signature)
            )
            used = 0
        return Term(op=pattern.op, args=tuple(built))
    return pattern


def _at(term: Term, path: tuple[int, ...]) -> Term:
    """The subterm at an argument path.

    Parameters
    ----------
    term : Term
        The term.
    path : tuple of int
        The path.

    Returns
    -------
    Term
        The subterm.
    """
    for position in path:
        child = term.args[position]
        assert isinstance(child, Term)
        term = child
    return term


def _replace(term: Term, path: tuple[int, ...], value: Term) -> Term:
    """Replace the subterm at an argument path.

    Parameters
    ----------
    term : Term
        The term.
    path : tuple of int
        The path.
    value : Term
        The replacement.

    Returns
    -------
    Term
        The new term.
    """
    if not path:
        return value
    child = term.args[path[0]]
    assert isinstance(child, Term)
    arguments = list(term.args)
    arguments[path[0]] = _replace(child, path[1:], value)
    return Term(op=term.op, args=tuple(arguments))


def critical_pairs(
    signature: Signature, rules: Sequence[Equation], max_steps: int = 10_000
) -> tuple[CriticalPair, ...]:
    """Every critical pair of a rule set, with joinability.

    For each pair of rules and each constructor position of the first
    rule's left side, the second rule's left side is unified with the
    subpattern there. The second rule's metavariables are raised over the
    variables bound above the position, so they may depend on them, and
    pruning keeps the unifier most general [@miller1991logic].

    Parameters
    ----------
    signature : Signature
        The signature.
    rules : Sequence of Equation
        The oriented rules.
    max_steps : int
        The step budget for normalizing each reduct.

    Returns
    -------
    tuple of CriticalPair
        One pair per overlap, outer rule first, in rule and position order.
    """
    found: list[CriticalPair] = []
    for outer, inner in itertools.product(rules, rules):
        renamed = _rename_metas(inner, "'")
        for path in _positions(outer.left, signature):
            if not path and outer.name == inner.name:
                continue
            problem = UnificationProblem(signature, outer.metas)
            sub, names, sorts = _subterm(problem, outer.left, path)
            frees = tuple(FreeVariable(name=n) for n in names)
            data = frozenset(
                meta
                for meta, sort in renamed.metas.items()
                if signature.sorts[sort.result].kind == "data"
            )
            for meta, sort in renamed.metas.items():
                problem.sorts[meta] = MetaSort(
                    arguments=sort.arguments
                    if meta in data
                    else (*sorts, *sort.arguments),
                    result=sort.result,
                )
            try:
                unified = problem.unify(sub, _raise(renamed.left, frees, data))
            except PatternError:
                unified = False
            if not unified:
                continue
            free_metas = {
                occurrence.name
                for occurrence in metavariables(problem.full(outer.left))
                if signature.sorts[problem.sorts[occurrence.name].result].kind != "data"
            }
            extended = signature.with_(
                constructors_t=(
                    *signature.constructors_t,
                    *(
                        Constructor(
                            name=generic_name(meta),
                            domain=problem.sorts[meta].arguments,
                            codomain=problem.sorts[meta].result,
                        )
                        for meta in sorted(free_metas)
                    ),
                )
            )
            peak = _realize(problem, outer.left, (), path, names, extended)
            assert isinstance(peak, Term)
            found.append(_join(extended, rules, outer, inner, path, peak, max_steps))
    return tuple(found)


def _raise(
    pattern: PatternArgument,
    frees: tuple[FreeVariable, ...],
    data: frozenset[str],
) -> PatternArgument:
    """Apply every term metavariable of a pattern to some free variables first.

    A data metavariable is not raised: a data value mentions no variable.

    Parameters
    ----------
    pattern : PatternArgument
        The pattern.
    frees : tuple of FreeVariable
        The variables, outermost first.
    data : frozenset of str
        The data metavariables.

    Returns
    -------
    PatternArgument
        The raised pattern.
    """
    if isinstance(pattern, Metavariable):
        if pattern.name in data:
            return pattern
        return Metavariable(
            name=pattern.name,
            args=(*frees, *(_raise(a, frees, data) for a in pattern.args)),
        )
    if isinstance(pattern, PatternApplication):
        return PatternApplication(
            op=pattern.op, args=tuple(_raise(a, frees, data) for a in pattern.args)
        )
    return pattern


def _join(
    signature: Signature,
    rules: Sequence[Equation],
    outer: Equation,
    inner: Equation,
    path: tuple[int, ...],
    peak: Term,
    max_steps: int,
) -> CriticalPair:
    """Contract a peak both ways and normalize the reducts.

    Parameters
    ----------
    signature : Signature
        The generic signature.
    rules : Sequence of Equation
        All rules.
    outer, inner : Equation
        The overlapping rules.
    path : tuple of int
        Where the inner rule applies.
    peak : Term
        The peak.
    max_steps : int
        The normalization budget.

    Returns
    -------
    CriticalPair
        The pair.

    Raises
    ------
    RewriteError
        If a rule does not match its own overlap, which would be a bug in
        unification.
    """
    outer_solution = match(outer.left, peak, signature)
    inner_solution = match(inner.left, _at(peak, path), signature)
    if outer_solution is None or inner_solution is None:
        raise RewriteError(
            f"critical pair of {outer.name!r} and {inner.name!r}: a rule does not "
            "match the computed overlap"
        )
    left = instantiate_pattern(outer.right, outer_solution, signature)
    contractum = instantiate_pattern(inner.right, inner_solution, signature)
    assert isinstance(left, Term) and isinstance(contractum, Term)
    right = _replace(peak, path, contractum)
    system = RewriteSystem(signature, rules, max_steps)
    try:
        left_normal: Term | None = system.normalize(left)
        right_normal: Term | None = system.normalize(right)
    except RewriteLimitExceeded:
        left_normal = right_normal = None
    return CriticalPair(
        outer=outer.name,
        inner=inner.name,
        position=path,
        peak=peak,
        left=left,
        right=right,
        left_normal=left_normal,
        right_normal=right_normal,
        joinable=left_normal is not None and left_normal == right_normal,
        extended=signature,
    )


# ---------------------------------------------------------------------------
# termination by a recursive path order


_VARIABLE = "#var"
"""The first-order symbol every bound variable is read as."""


class FirstOrder(ValueModel):
    """A first-order term: a variable, or a symbol applied to terms.

    Parameters
    ----------
    symbol : str
        The function symbol, or the variable's name when ``variable``.
    args : tuple of FirstOrder
        The arguments.
    variable : bool
        Whether it is a variable.
    """

    symbol: str
    args: tuple = dx.field(default=(), opaque=True, extras=OPAQUE_BY_VALUE)
    variable: bool = False


def first_order(pattern: PatternArgument, *, right: bool, rule: str) -> FirstOrder:
    """Read a pattern as a first-order term for the path order.

    Parameters
    ----------
    pattern : PatternArgument
        The pattern.
    right : bool
        Whether it is a right side, where a metavariable must be applied to
        variables only.
    rule : str
        The rule, for diagnostics.

    Returns
    -------
    FirstOrder
        The first-order reading.

    Raises
    ------
    RewriteError
        If a right-side metavariable is instantiated with a term other than
        a variable, which no first-order path order bounds.
    """
    if isinstance(pattern, PatternVariable):
        return FirstOrder(symbol=_VARIABLE)
    if isinstance(pattern, Metavariable):
        if right and any(not isinstance(a, PatternVariable) for a in pattern.args):
            raise RewriteError(
                f"rule {rule!r} instantiates metavariable {pattern.name!r} with a "
                "term, which may copy it; a path order cannot bound that"
            )
        return FirstOrder(symbol=pattern.name, variable=True)
    if isinstance(pattern, PatternApplication):
        return FirstOrder(
            symbol=pattern.op,
            args=tuple(
                first_order(a, right=right, rule=rule)
                if isinstance(a, PatternApplication | Metavariable | PatternVariable)
                else FirstOrder(symbol=f"{type(a).__name__}:{a!r}")
                for a in pattern.args
            ),
        )
    raise RewriteError(f"rule {rule!r}: unexpected pattern node")


type Precedence = frozenset[tuple[str, str]]
"""A strict partial order on symbols, as its transitively closed pairs."""


def _add(order: Precedence, high: str, low: str) -> Precedence | None:
    """Extend a precedence by ``high > low``, if that keeps it a strict order.

    Parameters
    ----------
    order : Precedence
        The precedence.
    high, low : str
        The symbols.

    Returns
    -------
    Precedence or None
        The transitive closure, or ``None`` when it would be cyclic.
    """
    if (high, low) in order:
        return order
    if high == low or (low, high) in order:
        return None
    above = {a for a, b in order if b == high} | {high}
    below = {b for a, b in order if a == low} | {low}
    if above & below:
        return None
    return order | frozenset((a, b) for a in above for b in below)


def _variables(term: FirstOrder) -> Iterator[str]:
    """The variables of a first-order term.

    Parameters
    ----------
    term : FirstOrder
        The term.

    Yields
    ------
    str
        Each variable occurrence.
    """
    if term.variable:
        yield term.symbol
    for argument in term.args:
        yield from _variables(argument)


class PathOrder:
    """A recursive path order with a searched precedence.

    Parameters
    ----------
    status : str
        ``"lexicographic"`` or ``"multiset"`` for every symbol.
    budget : int
        The number of comparisons the search may make.
    """

    def __init__(self, status: str, budget: int = 200_000) -> None:
        self.status = status
        self.budget = budget

    def _spend(self) -> None:
        """Count one comparison.

        Raises
        ------
        RewriteError
            If the budget is spent.
        """
        self.budget -= 1
        if self.budget < 0:
            raise RewriteError("the path order search exceeded its budget")

    def greater(
        self, left: FirstOrder, right: FirstOrder, order: Precedence
    ) -> Iterator[Precedence]:
        """Precedences extending ``order`` under which ``left > right``.

        Parameters
        ----------
        left, right : FirstOrder
            The terms.
        order : Precedence
            The precedence so far.

        Yields
        ------
        Precedence
            Each extension found.
        """
        self._spend()
        if left.variable:
            return
        if right.variable:
            if right.symbol in set(_variables(left)):
                yield order
            return
        for argument in left.args:
            yield from self.greater_equal(argument, right, order)
        if left.symbol == right.symbol and len(left.args) == len(right.args):
            for extended in self._dominates(left, right.args, order):
                yield from self._extension(left.args, right.args, extended)
            return
        extended = _add(order, left.symbol, right.symbol)
        if extended is not None:
            yield from self._dominates(left, right.args, extended)

    def greater_equal(
        self, left: FirstOrder, right: FirstOrder, order: Precedence
    ) -> Iterator[Precedence]:
        """Precedences under which ``left >= right``.

        Parameters
        ----------
        left, right : FirstOrder
            The terms.
        order : Precedence
            The precedence so far.

        Yields
        ------
        Precedence
            Each extension found.
        """
        if left == right:
            yield order
            return
        yield from self.greater(left, right, order)

    def _dominates(
        self, left: FirstOrder, rights: tuple, order: Precedence
    ) -> Iterator[Precedence]:
        """Precedences under which ``left`` exceeds every term of ``rights``.

        Parameters
        ----------
        left : FirstOrder
            The term.
        rights : tuple of FirstOrder
            The terms.
        order : Precedence
            The precedence so far.

        Yields
        ------
        Precedence
            Each extension found.
        """
        if not rights:
            yield order
            return
        for extended in self.greater(left, rights[0], order):
            yield from self._dominates(left, rights[1:], extended)

    def _extension(
        self, lefts: tuple, rights: tuple, order: Precedence
    ) -> Iterator[Precedence]:
        """Compare argument lists by the status's extension of the order.

        Parameters
        ----------
        lefts, rights : tuple of FirstOrder
            The argument lists.
        order : Precedence
            The precedence so far.

        Yields
        ------
        Precedence
            Each extension found.
        """
        if self.status == "lexicographic":
            for one, two in zip(lefts, rights, strict=True):
                if one != two:
                    yield from self.greater(one, two, order)
                    return
            return
        remaining_left = list(lefts)
        remaining_right: list[FirstOrder] = []
        for item in rights:
            if item in remaining_left:
                remaining_left.remove(item)
            else:
                remaining_right.append(item)
        if not remaining_left:
            return
        yield from self._cover(tuple(remaining_left), tuple(remaining_right), order)

    def _cover(
        self, lefts: tuple, rights: tuple, order: Precedence
    ) -> Iterator[Precedence]:
        """Precedences under which every right term is below some left one.

        Parameters
        ----------
        lefts, rights : tuple of FirstOrder
            The remaining multisets.
        order : Precedence
            The precedence so far.

        Yields
        ------
        Precedence
            Each extension found.
        """
        if not rights:
            yield order
            return
        for candidate in lefts:
            for extended in self.greater(candidate, rights[0], order):
                yield from self._cover(lefts, rights[1:], extended)

    def orient(
        self, pairs: Sequence[tuple[FirstOrder, FirstOrder]], order: Precedence
    ) -> Precedence | None:
        """A precedence under which every left term exceeds its right term.

        Parameters
        ----------
        pairs : Sequence of tuple of FirstOrder
            The rules, left then right.
        order : Precedence
            The precedence so far.

        Returns
        -------
        Precedence or None
            The first precedence found, or ``None``.
        """
        if not pairs:
            return order
        left, right = pairs[0]
        seen: set[Precedence] = set()
        for extended in self.greater(left, right, order):
            if extended in seen:
                continue
            seen.add(extended)
            result = self.orient(pairs[1:], extended)
            if result is not None:
                return result
        return None


class Greater(dx.Model):
    """One pair of a precedence: ``high > low``.

    Parameters
    ----------
    high, low : str
        The symbols.
    """

    high: str
    low: str


class TerminationProof(ValueModel):
    """A recursive path order that orients every rule.

    Parameters
    ----------
    status : str
        ``"lexicographic"`` or ``"multiset"``.
    precedence : tuple of Greater
        The pairs of the precedence, sorted.
    """

    status: str
    precedence: tuple[Greater, ...] = ()

    def describe(self) -> str:
        """The order as a sentence.

        Returns
        -------
        str
            The status and the precedence.
        """
        pairs = ", ".join(f"{p.high} > {p.low}" for p in self.precedence)
        kind = "lexicographic" if self.status == "lexicographic" else "multiset"
        return f"{kind} path order with precedence {pairs or '(empty)'}"


class TerminationFailure(ValueModel):
    """Why no path order was found.

    Parameters
    ----------
    rules : tuple of str
        The rules that could not be oriented, or that are outside what the
        first-order reading can order.
    reason : str
        The explanation.
    """

    rules: tuple[str, ...] = ()
    reason: str


def prove_termination(
    rules: Sequence[Equation], budget: int = 200_000
) -> TerminationProof | TerminationFailure:
    """Search for a recursive path order that orients every rule.

    Parameters
    ----------
    rules : Sequence of Equation
        The oriented rules.
    budget : int
        The comparison budget of each search.

    Returns
    -------
    TerminationProof or TerminationFailure
        The order, or the rules that defeat the search.
    """
    pairs: list[tuple[FirstOrder, FirstOrder]] = []
    for rule in rules:
        try:
            pairs.append(
                (
                    first_order(rule.left, right=False, rule=rule.name),
                    first_order(rule.right, right=True, rule=rule.name),
                )
            )
        except RewriteError as error:
            return TerminationFailure(rules=(rule.name,), reason=str(error))
    for status in ("lexicographic", "multiset"):
        order = PathOrder(status, budget)
        try:
            found = order.orient(pairs, frozenset())
        except RewriteError:
            found = None
        if found is not None:
            return TerminationProof(
                status=status,
                precedence=tuple(Greater(high=a, low=b) for a, b in sorted(found)),
            )
    stuck: list[str] = []
    for rule, pair in zip(rules, pairs, strict=True):
        alone = False
        for status in ("lexicographic", "multiset"):
            try:
                alone = (
                    PathOrder(status, budget).orient((pair,), frozenset()) is not None
                )
            except RewriteError:
                alone = False
            if alone:
                break
        if not alone:
            stuck.append(rule.name)
    return TerminationFailure(
        rules=tuple(stuck) or tuple(r.name for r in rules),
        reason=(
            "no recursive path order makes every left side greater than its right side"
        ),
    )


# ---------------------------------------------------------------------------
# theories


TERMINATION = Law(
    name="rewriting-terminates",
    statement="every sequence of rewrites by the theory's rules is finite",
)
"""The law that a theory's rules terminate."""

CONFLUENCE = Law(
    name="rewriting-confluent",
    statement="any two rewrites of one term by the theory's rules have a common reduct",
)
"""The law that a theory's rules are confluent."""

_PATH_ORDERS = Citation(
    reference="Dershowitz 1982, Orderings for term-rewriting systems",
    locator="recursive path orderings are simplification orderings",
    doi="10.1016/0304-3975(82)90026-3",
)
_PATTERN_CONFLUENCE = Citation(
    reference="Mayr and Nipkow 1998, Higher-order rewrite systems and their confluence",
    locator="critical pair lemma for pattern rewrite systems",
    doi="10.1016/S0304-3975(97)00143-6",
)


class EquationalTheory(ValueModel):
    """The equations of a signature, with how each is to be decided.

    Parameters
    ----------
    signature : Signature
        The signature.
    rules : tuple of Equation
        The oriented rules.
    laws : tuple of Equation
        The equations that are not oriented.
    assume_terminating : bool
        Whether termination is a recorded assumption.
    strategy : Strategy
        The normalization strategy.
    """

    signature: Signature = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    rules: tuple = dx.field(default=(), opaque=True, extras=OPAQUE_BY_VALUE)
    laws: tuple = dx.field(default=(), opaque=True, extras=OPAQUE_BY_VALUE)
    assume_terminating: bool = False
    strategy: Strategy = Strategy.INNERMOST


class TheoryReport(ValueModel):
    """What `check_theory` established about a theory.

    Parameters
    ----------
    termination : TerminationProof or None
        The path order, or ``None`` when termination is assumed.
    pairs : tuple of CriticalPair
        Every critical pair.
    claims : tuple of LawClaim
        The termination and confluence claims with their evidence.
    """

    termination: TerminationProof | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    pairs: tuple = dx.field(default=(), opaque=True, extras=OPAQUE_BY_VALUE)
    claims: tuple[LawClaim, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )


class NonConfluent(RewriteError):
    """A theory's rules have a critical pair that does not join."""


class NonTerminating(RewriteError):
    """No path order orients a theory's rules and no assumption is recorded."""


def check_theory(theory: EquationalTheory, max_steps: int = 10_000) -> TheoryReport:
    """Establish termination and confluence of a theory's rules.

    Parameters
    ----------
    theory : EquationalTheory
        The theory.
    max_steps : int
        The budget for normalizing each critical pair's reducts.

    Returns
    -------
    TheoryReport
        The proofs, the critical pairs, and the law claims.

    Raises
    ------
    NonTerminating
        If no path order orients the rules and termination is not assumed;
        the message names the rules.
    NonConfluent
        If a critical pair does not join; the message reports every such
        pair with its peak and its two normal forms.
    """
    subject = ClaimSubject(kind="presentation", name=theory.signature.name)
    rules = tuple(theory.rules)
    claims: list[LawClaim] = []
    proof: TerminationProof | None = None
    if theory.assume_terminating:
        claims.append(
            LawClaim(
                law=TERMINATION,
                subject=subject,
                evidence=Assumed(
                    declared_by=f"syntax {theory.signature.name}",
                    reason="declared with `assume terminating`",
                ),
            )
        )
    else:
        found = prove_termination(rules)
        if isinstance(found, TerminationFailure):
            names = ", ".join(repr(r) for r in found.rules)
            raise NonTerminating(
                f"syntax {theory.signature.name!r}: termination of rule(s) "
                f"{names} is not established: {found.reason}; declare "
                "`assume terminating` to record it as an assumption"
            )
        proof = found
        claims.append(
            LawClaim(
                law=TERMINATION,
                subject=subject,
                evidence=Proved(
                    argument="docs/semantics/equations.md#termination",
                    sources=(_PATH_ORDERS,),
                ),
            )
        )
    pairs = critical_pairs(theory.signature, rules, max_steps)
    failing = [pair for pair in pairs if not pair.joinable]
    if failing:
        listed = "; ".join(pair.describe() for pair in failing)
        raise NonConfluent(
            f"syntax {theory.signature.name!r}: {len(failing)} critical "
            f"pair(s) do not join: {listed}"
        )
    if proof is not None:
        evidence: Proved | Assumed = Proved(
            argument="docs/semantics/equations.md#confluence",
            sources=(_PATTERN_CONFLUENCE,),
        )
    else:
        evidence = Assumed(
            declared_by=f"syntax {theory.signature.name}",
            reason=(
                "every critical pair joins, and confluence follows by Newman's "
                "lemma from the assumed termination"
            ),
        )
    claims.append(LawClaim(law=CONFLUENCE, subject=subject, evidence=evidence))
    return TheoryReport(termination=proof, pairs=pairs, claims=tuple(claims))


def solutions_of(
    pattern: Pattern, term: Term, signature: Signature
) -> Mapping[str, Solution] | None:
    """Match a term against a pattern; a convenience over `match`.

    Parameters
    ----------
    pattern : Pattern
        The pattern.
    term : Term
        The term.
    signature : Signature
        The signature.

    Returns
    -------
    Mapping or None
        The solutions, or ``None``.
    """
    return match(pattern, term, signature)


__all__ = [
    "CONFLUENCE",
    "TERMINATION",
    "CriticalPair",
    "Equation",
    "EquationalTheory",
    "FirstOrder",
    "Greater",
    "NonConfluent",
    "NonTerminating",
    "PathOrder",
    "RewriteError",
    "RewriteLimitExceeded",
    "RewriteSystem",
    "Strategy",
    "TerminationFailure",
    "TerminationProof",
    "TheoryReport",
    "check_theory",
    "critical_pairs",
    "first_order",
    "make_equation",
    "prove_termination",
    "solutions_of",
]
