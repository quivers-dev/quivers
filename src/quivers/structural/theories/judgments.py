"""Moded judgments over binding signatures: checkers, inference, and charts.

A judgment declares a relation between terms, such as a typing relation
``Ty(ctx, t, A)``, with a *mode* for each argument: ``in`` arguments are
given and ``out`` arguments are computed. Its rules use the deduction rule
form over second-order terms [@sewell2010ott; @pientka2010beluga]:

    rule lam : Ty((ctx, x : A), M[x], B) |- Ty(ctx, Lam(x. M[x]), Arr(A, B))

A `JudgmentSystem` gives a judgment three readings.

- **Mode check.** Read the premises left to right after the conclusion's
  inputs: a variable is determined once a conclusion input or any premise
  mentions it, and every variable of a conclusion output must be
  determined [@dunfield2021bidirectional]. A variable declared in the
  rule's bracket telescope, such as the ``a`` of a polymorphic constant's
  scheme, is fresh at every use. `check_modes` refuses a rule that fails,
  naming the variable.
- **Checker and inferencer.** A well-moded judgment runs as a
  syntax-directed search. Inputs are matched against the rules'
  conclusions by second-order pattern matching (the scoped term argument)
  and first-order unification (the other arguments); variables that no
  input determines become unification variables, solved by
  constraint-based elaboration [@pottier2014hindley] with higher-order
  pattern unification where a binder is involved
  [@miller1991logic; @abel2011higher]. `JudgmentSystem.solve` yields every
  derivation of a goal.
- **Chart.** A judgment is a deduction: its least fixed point in the
  Boolean semiring is derivability. `JudgmentSystem.chart` hands the
  derivation hypergraph of a goal to the agenda engine of
  `quivers.stochastic.agenda` under any chart semiring, so the
  log-probability semiring gives a distribution over typings and the
  Boolean semiring gives derivability.

A judgment has at most one argument of the context sort ``Context[T]``, a
list of ``T`` values. The argument whose sort the signature binds variables
of is *scoped* by it: its free variable ``i`` of that sort has the ``i``-th
entry, counted from the innermost, as its ``T``. ``(ctx, x : A)`` extends a
context, and the built-in judgment ``lookup(ctx, i, A)`` (modes ``in``,
``in``, ``out``) reads an entry. A variable of the scoped sort ``S`` is
matched by the pattern ``S.var(i)``.

A variable at a data position, such as the ``n`` of
``rule constant : |- Ty(ctx, Const(n, A), A)``, stands for the data value
there (a data metavariable of `quivers.structural.patterns`): matching the
scoped term binds it, unification compares it with another data value by
equality, and a rule passes it through to its premises and outputs.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Literal

import didactic.api as dx
import torch

from quivers._values import OPAQUE_BY_VALUE, ValueModel
from quivers.structural.binding import BOUND_VAR, show
from quivers.structural.patterns import (
    MetaSort,
    Metavariable,
    PatternSyntax,
    Pattern,
    PatternApplication,
    PatternArgument,
    PatternError,
    PatternVariable,
    Solution,
    UnificationProblem,
    check_pattern_sorts,
    from_term,
    instantiate_pattern,
    match,
    metavariables,
    parse_pattern,
    render_pattern,
    resolve,
)
from quivers.structural.signature import DataLeaf, Signature, Term, variable_of
from quivers.stochastic.agenda import Bindings, InferenceRule, run_agenda
from quivers.stochastic.semiring import ChartSemiring


class JudgmentError(ValueError):
    """A judgment declaration is ill-formed or ill-moded."""


class JudgmentFailure(JudgmentError):
    """A goal has no derivation; the message names the failing constraint."""


LOOKUP = "lookup"
"""The built-in judgment that reads a context entry."""

VARIABLE = "var"
"""The member name of a scoped sort's variable pattern, as in ``Term.var(i)``."""


# ---------------------------------------------------------------------------
# declarations


class JudgmentArgument(dx.Model):
    """One argument of a judgment form.

    Parameters
    ----------
    name : str
        Its name.
    sort : str
        Its sort, or the entry sort of a context.
    mode : str
        ``"in"`` or ``"out"``.
    context : bool
        Whether it is a context ``Context[sort]``.
    """

    name: str
    sort: str
    mode: Literal["in", "out"]
    context: bool = False


class JudgmentForm(dx.Model):
    """A judgment's name and moded arguments.

    Parameters
    ----------
    name : str
        The judgment.
    arguments : tuple of JudgmentArgument
        Its arguments.
    """

    name: str
    arguments: tuple[JudgmentArgument, ...] = ()


class ContextPattern(ValueModel):
    """A context in a rule: a context variable, possibly extended.

    Parameters
    ----------
    base : str
        The context variable.
    names : tuple of str
        The names of the added entries, outermost first.
    types : tuple of Pattern
        Their values.
    """

    base: str
    names: tuple[str, ...] = ()
    types: tuple = dx.field(default=(), opaque=True, extras=OPAQUE_BY_VALUE)


class VariablePattern(dx.Model):
    """``S.var(i)``: a variable of the scoped sort, its index named ``i``.

    Parameters
    ----------
    sort : str
        The scoped sort.
    index : str
        The name its index is bound to.
    """

    sort: str
    index: str


type AtomArgument = Pattern | ContextPattern | VariablePattern
"""An argument of a judgment instance in a rule."""


class Atom(ValueModel):
    """A judgment applied to patterns: a premise or conclusion.

    Parameters
    ----------
    judgment : str
        The judgment.
    arguments : tuple of AtomArgument
        Its arguments, in the form's order.
    """

    judgment: str
    arguments: tuple = dx.field(default=(), opaque=True, extras=OPAQUE_BY_VALUE)


class JudgmentRule(ValueModel):
    """An inference rule of a judgment.

    Parameters
    ----------
    name : str
        Its name.
    premises : tuple of Atom
        Its premises, in order.
    conclusion : Atom
        Its conclusion.
    schematic : tuple of str
        Variables fresh at every use, such as the type variables of a
        constant's scheme.
    weight : float
        The log weight of each application, zero by default.
    line, col : int
        The source position, zero when built in Python.
    """

    name: str
    premises: tuple = dx.field(default=(), opaque=True, extras=OPAQUE_BY_VALUE)
    conclusion: Atom = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    schematic: tuple[str, ...] = ()
    weight: float = 0.0
    line: int = 0
    col: int = 0


# ---------------------------------------------------------------------------
# values while solving


class ContextValue(ValueModel):
    """A context while solving: its entries, outermost first.

    Parameters
    ----------
    entries : tuple of Pattern
        The values of the entries, possibly with unsolved variables.
    """

    entries: tuple = dx.field(default=(), opaque=True, extras=OPAQUE_BY_VALUE)


type GoalArgument = ContextValue | Term | Pattern | DataLeaf
"""A goal argument: a context, a scoped term, a closed pattern, or a data value."""


class Goal(ValueModel):
    """A judgment instance to derive.

    Parameters
    ----------
    judgment : str
        The judgment.
    arguments : tuple of GoalArgument
        Its arguments; an output is a pattern, typically a fresh variable.
    """

    judgment: str
    arguments: tuple = dx.field(default=(), opaque=True, extras=OPAQUE_BY_VALUE)


class Derivation(ValueModel):
    """A derivation found by the search.

    Parameters
    ----------
    rule : str
        The rule applied at the root.
    goal : Goal
        The instance derived.
    premises : tuple of Derivation
        The derivations of the premises.
    weight : float
        The rule's log weight.
    """

    rule: str
    goal: Goal = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    premises: tuple = dx.field(default=(), opaque=True, extras=OPAQUE_BY_VALUE)
    weight: float = 0.0


class _State:
    """The bindings of one search branch.

    Parameters
    ----------
    problem : UnificationProblem
        The unification state of the closed (unscoped) values.
    terms : dict of str to Solution
        The scoped-term variables bound by matching.
    contexts : dict of str to ContextValue
        The context variables.
    """

    __slots__ = ("contexts", "problem", "terms")

    def __init__(
        self,
        problem: UnificationProblem,
        terms: dict[str, Solution],
        contexts: dict[str, ContextValue],
    ) -> None:
        self.problem = problem
        self.terms = terms
        self.contexts = contexts

    def copy(self) -> _State:
        """An independent copy for a new branch.

        Returns
        -------
        _State
            The copy.
        """
        problem = UnificationProblem(self.problem.signature, self.problem.sorts)
        problem.solved = dict(self.problem.solved)
        problem.free_sorts = dict(self.problem.free_sorts)
        problem._fresh_meta = self.problem._fresh_meta
        problem._fresh_free = self.problem._fresh_free
        return _State(problem, dict(self.terms), dict(self.contexts))


class _Failure:
    """The failure that explains why a goal has no derivation.

    A constraint that failed after a rule applied (its conclusion matched
    the term) explains more than a rule that did not apply, and a deeper
    failure more than a shallower one, so the failure kept is the greatest
    by ``(constraint, depth)``.

    Parameters
    ----------
    depth : int
        How deep the search was when it failed.
    message : str
        The unsolvable constraint.
    """

    __slots__ = ("constraint", "depth", "message")

    def __init__(self) -> None:
        self.constraint = False
        self.depth = -1
        self.message = "no rule concludes the goal"

    def note(self, depth: int, message: str, *, constraint: bool = True) -> None:
        """Record a failure if it explains more than the one kept.

        Parameters
        ----------
        depth : int
            The search depth.
        message : str
            The constraint that failed.
        constraint : bool
            Whether a rule applied and a constraint failed, rather than the
            rule not applying to the term.
        """
        if (constraint, depth) >= (self.constraint, self.depth):
            self.constraint = constraint
            self.depth = depth
            self.message = message


# ---------------------------------------------------------------------------
# the system


class JudgmentSystem:
    """The judgments of a signature, their rules, and their readings.

    Parameters
    ----------
    signature : Signature
        The signature of the terms.
    forms : Sequence of JudgmentForm
        The judgments.
    rules : Sequence of JudgmentRule
        Their rules.
    max_depth : int
        The deepest derivation the search builds.

    Raises
    ------
    JudgmentError
        If a form or rule is ill-formed or ill-moded.
    """

    def __init__(
        self,
        signature: Signature,
        forms: Sequence[JudgmentForm],
        rules: Sequence[JudgmentRule],
        max_depth: int = 200,
    ) -> None:
        self.signature = signature
        self.forms: dict[str, JudgmentForm] = {}
        for form in forms:
            if form.name in self.forms or form.name == LOOKUP:
                raise JudgmentError(f"judgment {form.name!r} is declared twice")
            self.forms[form.name] = form
        self.rules = tuple(rules)
        self.max_depth = max_depth
        self._by_judgment: dict[str, list[JudgmentRule]] = {}
        for rule in self.rules:
            self._by_judgment.setdefault(rule.conclusion.judgment, []).append(rule)
        self._fresh = itertools.count()
        for form in self.forms.values():
            self._check_form(form)
        for rule in self.rules:
            self._check_rule(rule)
            check_modes(rule, self)

    # -- structure -------------------------------------------------------

    def _check_form(self, form: JudgmentForm) -> None:
        """Require declared sorts and at most one context.

        Parameters
        ----------
        form : JudgmentForm
            The form.

        Raises
        ------
        JudgmentError
            If a sort is undeclared, there are two contexts, or a context
            scopes no argument.
        """
        contexts = [a for a in form.arguments if a.context]
        if len(contexts) > 1:
            raise JudgmentError(f"judgment {form.name!r} has more than one context")
        for argument in form.arguments:
            if argument.sort not in self.signature.sorts:
                raise JudgmentError(
                    f"judgment {form.name!r}: argument {argument.name!r} has "
                    f"undeclared sort {argument.sort!r}"
                )
        if contexts and self.scoped_position(form) is None:
            raise JudgmentError(
                f"judgment {form.name!r}: its context scopes no argument; one "
                "argument must have a sort the signature binds variables of"
            )

    def scoped_position(self, form: JudgmentForm) -> int | None:
        """The argument a judgment's context scopes.

        Parameters
        ----------
        form : JudgmentForm
            The form.

        Returns
        -------
        int or None
            The position of the first non-context argument whose sort has
            variables, or ``None`` when the form has no context or none.
        """
        if not any(a.context for a in form.arguments):
            return None
        variable_sorts = set(self.signature.variable_sorts)
        for position, argument in enumerate(form.arguments):
            if not argument.context and argument.sort in variable_sorts:
                return position
        return None

    def _form(self, name: str) -> JudgmentForm:
        """A judgment form, including the built-in ``lookup``.

        Parameters
        ----------
        name : str
            The judgment.

        Returns
        -------
        JudgmentForm
            The form.

        Raises
        ------
        JudgmentError
            If no such judgment is declared.
        """
        form = self.forms.get(name)
        if form is None:
            raise JudgmentError(f"judgment {name!r} is not declared")
        return form

    def _check_rule(self, rule: JudgmentRule) -> dict[str, str]:
        """Check a rule's atoms against their forms and infer variable sorts.

        Parameters
        ----------
        rule : JudgmentRule
            The rule.

        Returns
        -------
        dict of str to str
            The sort of every closed variable of the rule.

        Raises
        ------
        JudgmentError
            If an atom has the wrong arity or an ill-sorted argument, or a
            variable index is also used as a data value.
        """
        metas: dict[str, MetaSort] = {}
        contexts: dict[str, str] = {}
        for atom in sorted(
            (rule.conclusion, *rule.premises), key=lambda a: a.judgment == LOOKUP
        ):
            if atom.judgment == LOOKUP:
                if len(atom.arguments) != 3:
                    raise JudgmentError(
                        f"rule {rule.name!r}: lookup takes a context, an index, and "
                        "an entry"
                    )
                context, index, entry = atom.arguments
                if not isinstance(context, ContextPattern) or not isinstance(
                    index, Metavariable
                ):
                    raise JudgmentError(
                        f"rule {rule.name!r}: lookup(ctx, i, A) takes a context and "
                        "an index variable"
                    )
                entry_sort = contexts.get(context.base)
                if entry_sort is None:
                    raise JudgmentError(
                        f"rule {rule.name!r}: lookup's context {context.base!r} is "
                        "not a context of the rule's judgments"
                    )
                self._check_closed(rule, entry, entry_sort, metas)
                continue
            form = self._form(atom.judgment)
            if len(atom.arguments) != len(form.arguments):
                raise JudgmentError(
                    f"rule {rule.name!r}: {atom.judgment} takes "
                    f"{len(form.arguments)} arguments, got {len(atom.arguments)}"
                )
            scoped = self.scoped_position(form)
            extension: tuple[str, ...] = ()
            for argument, declared in zip(atom.arguments, form.arguments, strict=True):
                if declared.context:
                    if not isinstance(argument, ContextPattern):
                        raise JudgmentError(
                            f"rule {rule.name!r}: argument {declared.name!r} of "
                            f"{atom.judgment} is a context"
                        )
                    contexts[argument.base] = declared.sort
                    for value in argument.types:
                        self._check_closed(rule, value, declared.sort, metas)
                    extension = argument.names
            for position, (argument, declared) in enumerate(
                zip(atom.arguments, form.arguments, strict=True)
            ):
                if declared.context:
                    continue
                if position == scoped:
                    if isinstance(argument, VariablePattern):
                        if argument.sort != declared.sort:
                            raise JudgmentError(
                                f"rule {rule.name!r}: {argument.sort}.var is not a "
                                f"variable of sort {declared.sort!r}"
                            )
                        continue
                    try:
                        check_pattern_sorts(
                            argument,
                            self.signature,
                            tuple(declared.sort for _ in extension),
                            declared.sort,
                            metas,
                        )
                    except PatternError as error:
                        raise JudgmentError(f"rule {rule.name!r}: {error}") from error
                    continue
                self._check_closed(rule, argument, declared.sort, metas)
        indices = {
            argument.index
            for atom in (rule.conclusion, *rule.premises)
            for argument in atom.arguments
            if isinstance(argument, VariablePattern)
        } | {
            atom.arguments[1].name
            for atom in rule.premises
            if atom.judgment == LOOKUP and isinstance(atom.arguments[1], Metavariable)
        }
        for name in sorted(indices):
            sort = metas.get(name)
            if sort is not None and self.signature.sorts[sort.result].kind == "data":
                raise JudgmentError(
                    f"rule {rule.name!r}: {name!r} is a variable index and a data "
                    f"value of sort {sort.result!r}"
                )
        return {name: sort.result for name, sort in metas.items() if not sort.arguments}

    def _check_closed(
        self, rule: JudgmentRule, value: AtomArgument, sort: str, metas: dict
    ) -> None:
        """Check a closed argument's sort.

        Parameters
        ----------
        rule : JudgmentRule
            The rule.
        value : AtomArgument
            The argument.
        sort : str
            Its required sort.
        metas : dict
            The variable types so far.

        Raises
        ------
        JudgmentError
            If it is not a pattern of that sort.
        """
        if isinstance(value, ContextPattern | VariablePattern):
            raise JudgmentError(
                f"rule {rule.name!r}: a context or variable pattern where a "
                f"{sort} is required"
            )
        try:
            check_pattern_sorts(value, self.signature, (), sort, metas)
        except PatternError as error:
            raise JudgmentError(f"rule {rule.name!r}: {error}") from error

    # -- search ----------------------------------------------------------

    def goal(self, judgment: str, *arguments: GoalArgument | None) -> Goal:
        """A goal with a fresh variable at each output given as ``None``.

        Parameters
        ----------
        judgment : str
            The judgment.
        *arguments : GoalArgument or None
            The inputs, and ``None`` for each output to compute.

        Returns
        -------
        Goal
            The goal.

        Raises
        ------
        JudgmentError
            If the arity is wrong.
        """
        form = self._form(judgment)
        if len(arguments) != len(form.arguments):
            raise JudgmentError(
                f"{judgment} takes {len(form.arguments)} arguments, got {len(arguments)}"
            )
        values: list[GoalArgument] = []
        for argument, declared in zip(arguments, form.arguments, strict=True):
            if argument is None:
                values.append(Metavariable(name=f"?out{next(self._fresh)}"))
            else:
                values.append(argument)
        return Goal(judgment=judgment, arguments=tuple(values))

    def solve(self, goal: Goal) -> Iterator[tuple[Derivation, UnificationProblem]]:
        """Every derivation of a goal, with the unification state it needs.

        Parameters
        ----------
        goal : Goal
            The goal.

        Yields
        ------
        tuple of Derivation and UnificationProblem
            A derivation and the solution of the goal's variables; apply
            ``problem.full`` to read an output.

        Raises
        ------
        JudgmentError
            If the search exceeds ``max_depth``.
        """
        sorts: dict = {}
        state = _State(UnificationProblem(self.signature, sorts), {}, {})
        for derivation, final in self._solve(goal, state, 0, _Failure()):
            yield derivation, final.problem

    def derivations(
        self, goal: Goal, limit: int | None = None
    ) -> tuple[tuple[Derivation, UnificationProblem], ...]:
        """Every derivation of a goal, or the failure that explains none.

        Parameters
        ----------
        goal : Goal
            The goal.
        limit : int or None
            Stop after this many derivations.

        Returns
        -------
        tuple
            The derivations with their solutions, at least one.

        Raises
        ------
        JudgmentFailure
            If the goal has no derivation; the message is the constraint
            the deepest attempt could not satisfy.
        """
        failure = _Failure()
        sorts: dict = {}
        state = _State(UnificationProblem(self.signature, sorts), {}, {})
        found: list[tuple[Derivation, UnificationProblem]] = []
        for derivation, final in self._solve(goal, state, 0, failure):
            found.append((derivation, final.problem))
            if limit is not None and len(found) >= limit:
                break
        if not found:
            raise JudgmentFailure(failure.message)
        return tuple(found)

    def infer(
        self, judgment: str, *arguments: GoalArgument | None
    ) -> tuple[tuple[PatternArgument, ...], ...]:
        """The outputs of every derivation of a goal.

        Parameters
        ----------
        judgment : str
            The judgment.
        *arguments : GoalArgument or None
            Inputs, with ``None`` at each output.

        Returns
        -------
        tuple of tuple of PatternArgument
            One tuple of outputs per derivation, with unsolved variables
            left as metavariables; an output of a data sort is its data
            value.

        Raises
        ------
        JudgmentFailure
            If the goal has no derivation; the message is the constraint
            the deepest attempt could not satisfy.
        """
        goal = self.goal(judgment, *arguments)
        failure = _Failure()
        sorts: dict = {}
        state = _State(UnificationProblem(self.signature, sorts), {}, {})
        found: list[tuple[PatternArgument, ...]] = []
        outputs = [
            position
            for position, a in enumerate(self._form(judgment).arguments)
            if a.mode == "out"
        ]
        for _derivation, final in self._solve(goal, state, 0, failure):
            values = []
            for position in outputs:
                values.append(final.problem.full(goal.arguments[position]))
            found.append(tuple(values))
        if not found:
            raise JudgmentFailure(failure.message)
        return tuple(found)

    def _solve(
        self, goal: Goal, state: _State, depth: int, failure: _Failure
    ) -> Iterator[tuple[Derivation, _State]]:
        """Search for derivations of a goal in a state.

        Parameters
        ----------
        goal : Goal
            The goal.
        state : _State
            The bindings so far.
        depth : int
            The derivation depth.
        failure : _Failure
            The deepest failure seen.

        Yields
        ------
        tuple of Derivation and _State
            Each derivation and the state after it.

        Raises
        ------
        JudgmentError
            If the search exceeds ``max_depth``.
        """
        if depth > self.max_depth:
            raise JudgmentError(
                f"the search for {goal.judgment} exceeded depth {self.max_depth}"
            )
        if goal.judgment == LOOKUP:
            yield from self._lookup(goal, state, depth, failure)
            return
        rules = self._candidates(goal)
        if not rules:
            failure.note(depth, f"no rule concludes {goal.judgment}")
        for rule in rules:
            fresh = self._rename(rule)
            branch = state.copy()
            error = self._unify_conclusion(fresh, goal, branch)
            if error is not None:
                message, constraint = error
                failure.note(
                    depth, f"rule {rule.name!r}: {message}", constraint=constraint
                )
                continue
            yield from self._premises(
                fresh, goal, list(fresh.premises), (), branch, depth, failure
            )

    def _candidates(self, goal: Goal) -> tuple[JudgmentRule, ...]:
        """The rules whose conclusion can match a goal's scoped term.

        A rule whose scoped argument is a constructor pattern applies only
        to a term with that constructor at the root, and a variable pattern
        only to a variable, so the search indexes rules by the head of that
        argument; a metavariable there applies to every term.

        Parameters
        ----------
        goal : Goal
            The goal.

        Returns
        -------
        tuple of JudgmentRule
            The candidate rules, in declaration order.
        """
        rules = self._by_judgment.get(goal.judgment, ())
        form = self.forms.get(goal.judgment)
        if form is None:
            return tuple(rules)
        scoped = self.scoped_position(form)
        if scoped is None:
            return tuple(rules)
        term = goal.arguments[scoped]
        if not isinstance(term, Term):
            return tuple(rules)
        chosen: list[JudgmentRule] = []
        for rule in rules:
            argument = rule.conclusion.arguments[scoped]
            if isinstance(argument, VariablePattern):
                if term.op == BOUND_VAR:
                    chosen.append(rule)
            elif isinstance(argument, PatternApplication):
                if argument.op == term.op:
                    chosen.append(rule)
            else:
                chosen.append(rule)
        return tuple(chosen)

    def _premises(
        self,
        rule: JudgmentRule,
        goal: Goal,
        pending: list[Atom],
        done: tuple[Derivation, ...],
        state: _State,
        depth: int,
        failure: _Failure,
    ) -> Iterator[tuple[Derivation, _State]]:
        """Derive the remaining premises of a rule, left to right.

        Parameters
        ----------
        rule : JudgmentRule
            The renamed rule.
        goal : Goal
            Its goal.
        pending : list of Atom
            The premises left.
        done : tuple of Derivation
            The premises derived.
        state : _State
            The bindings so far.
        depth : int
            The rule's depth.
        failure : _Failure
            The deepest failure seen.

        Yields
        ------
        tuple of Derivation and _State
            Each derivation of the rule's conclusion.
        """
        if not pending:
            yield (
                Derivation(
                    rule=rule.name, goal=goal, premises=done, weight=rule.weight
                ),
                state,
            )
            return
        premise = pending[0]
        sub_goal = self._instantiate_atom(premise, state)
        for derivation, after in self._solve(
            sub_goal, state.copy(), depth + 1, failure
        ):
            yield from self._premises(
                rule, goal, pending[1:], (*done, derivation), after, depth, failure
            )

    def _lookup(
        self, goal: Goal, state: _State, depth: int, failure: _Failure
    ) -> Iterator[tuple[Derivation, _State]]:
        """The built-in context lookup.

        Parameters
        ----------
        goal : Goal
            ``lookup(ctx, i, A)``.
        state : _State
            The bindings so far.
        depth : int
            The depth.
        failure : _Failure
            The deepest failure seen.

        Yields
        ------
        tuple of Derivation and _State
            The single derivation when the entry unifies.
        """
        context, index, entry = goal.arguments
        assert isinstance(context, ContextValue)
        if not isinstance(index, Term) or index.op != BOUND_VAR:
            failure.note(depth, "lookup takes a variable index")
            return
        _, position = variable_of(index)
        if not 0 <= position < len(context.entries):
            failure.note(
                depth,
                f"variable {position} is outside a context of {len(context.entries)}",
            )
            return
        branch = state.copy()
        value = context.entries[-1 - position]
        if not branch.problem.unify(entry, value):
            failure.note(
                depth,
                f"cannot unify {self._text(branch, entry)} with "
                f"{self._text(branch, value)}",
            )
            return
        yield Derivation(rule=LOOKUP, goal=goal), branch

    def _rename(self, rule: JudgmentRule) -> JudgmentRule:
        """A copy of a rule with fresh variable names.

        Parameters
        ----------
        rule : JudgmentRule
            The rule.

        Returns
        -------
        JudgmentRule
            The copy, its variables suffixed by a fresh number.
        """
        suffix = f"#{next(self._fresh)}"
        mapping: dict[str, str] = {}

        def name(old: str) -> str:
            """The fresh name of a variable.

            Parameters
            ----------
            old : str
                The variable.

            Returns
            -------
            str
                Its name in the copy.
            """
            if old not in mapping:
                mapping[old] = old + suffix
            return mapping[old]

        def pattern(value: PatternArgument) -> PatternArgument:
            """Rename the variables of a pattern.

            Parameters
            ----------
            value : PatternArgument
                The pattern.

            Returns
            -------
            PatternArgument
                The renamed pattern.
            """
            if isinstance(value, Metavariable):
                return Metavariable(
                    name=name(value.name), args=tuple(pattern(a) for a in value.args)
                )
            if isinstance(value, PatternApplication):
                return PatternApplication(
                    op=value.op, args=tuple(pattern(a) for a in value.args)
                )
            return value

        def argument(value: AtomArgument) -> AtomArgument:
            """Rename the variables of an atom argument.

            Parameters
            ----------
            value : AtomArgument
                The argument.

            Returns
            -------
            AtomArgument
                The renamed argument.
            """
            if isinstance(value, ContextPattern):
                return ContextPattern(
                    base=name(value.base),
                    names=value.names,
                    types=tuple(pattern(t) for t in value.types),
                )
            if isinstance(value, VariablePattern):
                return VariablePattern(sort=value.sort, index=name(value.index))
            renamed = pattern(value)
            assert isinstance(
                renamed, PatternApplication | Metavariable | PatternVariable
            )
            return renamed

        def atom(value: Atom) -> Atom:
            """Rename the variables of an atom.

            Parameters
            ----------
            value : Atom
                The atom.

            Returns
            -------
            Atom
                The renamed atom.
            """
            return Atom(
                judgment=value.judgment,
                arguments=tuple(argument(a) for a in value.arguments),
            )

        return rule.with_(
            premises=tuple(atom(p) for p in rule.premises),
            conclusion=atom(rule.conclusion),
        )

    def _unify_conclusion(
        self, rule: JudgmentRule, goal: Goal, state: _State
    ) -> tuple[str, bool] | None:
        """Match and unify a rule's conclusion with a goal.

        Parameters
        ----------
        rule : JudgmentRule
            The renamed rule.
        goal : Goal
            The goal.
        state : _State
            The branch's bindings, extended in place.

        Returns
        -------
        tuple of str and bool, or None
            The failure and whether it is a failed constraint rather than a
            term the rule does not apply to, or ``None`` on success.
        """
        form = self._form(goal.judgment)
        scoped = self.scoped_position(form)
        extension = 0
        for argument, value, declared in zip(
            rule.conclusion.arguments, goal.arguments, form.arguments, strict=True
        ):
            if not declared.context:
                continue
            assert isinstance(argument, ContextPattern)
            assert isinstance(value, ContextValue)
            count = len(argument.names)
            extension = count
            if len(value.entries) < count:
                return f"the context has fewer than {count} entries", False
            prefix = ContextValue(entries=value.entries[: len(value.entries) - count])
            known = state.contexts.get(argument.base)
            if known is not None and known != prefix:
                return "the context differs from its other occurrence", True
            state.contexts[argument.base] = prefix
            for entry, given in zip(
                argument.types, value.entries[len(value.entries) - count :], strict=True
            ):
                if not state.problem.unify(entry, given):
                    return (
                        f"cannot unify {self._text(state, entry)} with "
                        f"{self._text(state, given)}",
                        True,
                    )
        for position, (argument, value, declared) in enumerate(
            zip(rule.conclusion.arguments, goal.arguments, form.arguments, strict=True)
        ):
            if declared.context:
                continue
            if position == scoped:
                assert isinstance(value, Term)
                error = self._match_scoped(argument, value, extension, state)
                if error is not None:
                    return error, False
                continue
            closed = self._closed(argument, state)
            if not state.problem.unify(closed, value):
                return (
                    f"cannot unify {self._text(state, closed)} with "
                    f"{self._text(state, value)}",
                    True,
                )
        return None

    def _match_scoped(
        self, argument: AtomArgument, value: Term, extension: int, state: _State
    ) -> str | None:
        """Match the scoped term argument.

        Parameters
        ----------
        argument : AtomArgument
            The rule's pattern.
        value : Term
            The goal's term.
        extension : int
            How many context entries the rule's conclusion names.
        state : _State
            The bindings, extended in place.

        Returns
        -------
        str or None
            The failure, or ``None``.
        """
        if isinstance(argument, VariablePattern):
            if value.op != BOUND_VAR:
                return f"{show(value, self.signature)} is not a variable"
            state.terms[argument.index] = Solution(body=value)
            return None
        assert isinstance(argument, PatternApplication | Metavariable | PatternVariable)
        solved = match(argument, value, self.signature, state.terms)
        if solved is None:
            return (
                f"{show(value, self.signature)} does not match "
                f"{render_pattern(argument, self.signature)}"
            )
        state.terms = solved
        return None

    def _closed(self, value: AtomArgument, state: _State) -> PatternArgument:
        """A closed argument with its scoped-term variables replaced.

        Parameters
        ----------
        value : AtomArgument
            The argument.
        state : _State
            The bindings.

        Returns
        -------
        PatternArgument
            The pattern to unify.
        """
        assert isinstance(value, PatternApplication | Metavariable | PatternVariable)
        return _replace_terms(value, state.terms, self.signature)

    def _instantiate_atom(self, atom: Atom, state: _State) -> Goal:
        """The goal a premise denotes in the current bindings.

        Parameters
        ----------
        atom : Atom
            The premise.
        state : _State
            The bindings.

        Returns
        -------
        Goal
            The sub-goal.

        Raises
        ------
        JudgmentError
            If an input of the premise is not determined, which mode
            checking excludes.
        """
        if atom.judgment == LOOKUP:
            context, index, entry = atom.arguments
            assert isinstance(context, ContextPattern)
            assert isinstance(index, Metavariable)
            solution = state.terms.get(index.name)
            if solution is None:
                raise JudgmentError(f"lookup index {index.name!r} is not determined")
            return Goal(
                judgment=LOOKUP,
                arguments=(
                    self._context(context, state),
                    solution.body,
                    self._closed(entry, state),
                ),
            )
        form = self._form(atom.judgment)
        scoped = self.scoped_position(form)
        extension: tuple[str, ...] = ()
        for argument, declared in zip(atom.arguments, form.arguments, strict=True):
            if declared.context and scoped is not None:
                assert isinstance(argument, ContextPattern)
                extension = (form.arguments[scoped].sort,) * len(argument.names)
        values: list[GoalArgument] = []
        for position, (argument, declared) in enumerate(
            zip(atom.arguments, form.arguments, strict=True)
        ):
            if declared.context:
                assert isinstance(argument, ContextPattern)
                values.append(self._context(argument, state))
            elif position == scoped:
                if isinstance(argument, VariablePattern):
                    solution = state.terms.get(argument.index)
                    if solution is None:
                        raise JudgmentError(
                            f"variable index {argument.index!r} is not determined"
                        )
                    values.append(solution.body)
                    continue
                assert isinstance(
                    argument, PatternApplication | Metavariable | PatternVariable
                )
                try:
                    term = instantiate_pattern(
                        argument, state.terms, self.signature, extension
                    )
                except PatternError as error:
                    raise JudgmentError(
                        f"the scoped argument of {atom.judgment} is not determined: "
                        f"{error}"
                    ) from error
                assert isinstance(term, Term)
                values.append(term)
            else:
                values.append(self._closed(argument, state))  # type: ignore[arg-type]
        return Goal(judgment=atom.judgment, arguments=tuple(values))

    def _context(self, pattern: ContextPattern, state: _State) -> ContextValue:
        """The context a context pattern denotes.

        Parameters
        ----------
        pattern : ContextPattern
            The pattern.
        state : _State
            The bindings.

        Returns
        -------
        ContextValue
            The context.

        Raises
        ------
        JudgmentError
            If its base is not determined.
        """
        base = state.contexts.get(pattern.base)
        if base is None:
            raise JudgmentError(f"context {pattern.base!r} is not determined")
        added = tuple(self._closed(t, state) for t in pattern.types)
        return ContextValue(entries=(*base.entries, *added))

    def _text(self, state: _State, value: PatternArgument) -> str:
        """Render a value with its solved variables.

        Parameters
        ----------
        state : _State
            The bindings.
        value : PatternArgument
            The value.

        Returns
        -------
        str
            The text.
        """
        return render_pattern(state.problem.full(value), self.signature)

    # -- the chart -------------------------------------------------------

    def chart(
        self,
        goal: Goal,
        semiring: ChartSemiring,
        weights: Mapping[str, float] | None = None,
    ) -> dict[tuple, torch.Tensor]:
        """Run a goal's derivations on the agenda chart under a semiring.

        Every derivation the search finds is read as ground hyperedges:
        an item is a judgment instance with its variables named in order
        of appearance, and an edge is a rule application. The agenda
        engine then computes each item's semiring value, the sum over its
        derivations of the product of their rule weights, so the
        derivations are not enumerated twice in the semiring.

        Parameters
        ----------
        goal : Goal
            The goal.
        semiring : ChartSemiring
            The semiring.
        weights : Mapping of str to float or None
            Log weights by rule name, overriding the declared ones.

        Returns
        -------
        dict of tuple to torch.Tensor
            The value of every item that instantiates the goal, keyed by
            the item.
        """
        edges: dict[tuple, tuple[str, tuple[tuple, ...], float]] = {}
        roots: set[tuple] = set()
        for derivation, problem in self.solve(goal):
            roots.add(self._edges(derivation, problem, edges, weights or {}))
        axioms: list[tuple[tuple, torch.Tensor]] = []
        rules: list[InferenceRule] = []
        for key, (rule, premises, weight) in edges.items():
            conclusion = key[1]
            element = torch.tensor(
                weight if semiring.log_weights else semiring.one,
                dtype=torch.float64,
            )
            if not premises:
                axioms.append((conclusion, element))
                continue
            rules.append(
                InferenceRule(
                    name=rule,
                    premises=premises,
                    conclusion=conclusion,
                    weight_fn=_weighted(element),
                )
            )
        result = run_agenda(axioms, rules, semiring=semiring)
        return {item: weight for item, weight in result.chart.items() if item in roots}

    def _edges(
        self,
        derivation: Derivation,
        problem: UnificationProblem,
        edges: dict[tuple, tuple[str, tuple[tuple, ...], float]],
        weights: Mapping[str, float],
    ) -> tuple:
        """Record a derivation's ground hyperedges.

        Parameters
        ----------
        derivation : Derivation
            The derivation.
        problem : UnificationProblem
            Its solution.
        edges : dict
            The edges found, keyed by rule application.
        weights : Mapping of str to float
            Overriding log weights.

        Returns
        -------
        tuple
            The item the derivation concludes.
        """
        names: dict[str, str] = {}
        item = self._item(derivation.goal, problem, names)
        premises = tuple(
            self._edges(p, problem, edges, weights) for p in derivation.premises
        )
        base = derivation.rule.split("#", 1)[0]
        weight = weights.get(base, derivation.weight)
        edges[(base, item, premises)] = (base, premises, weight)
        return item

    def _item(
        self, goal: Goal, problem: UnificationProblem, names: dict[str, str]
    ) -> tuple:
        """A goal as a hashable chart item.

        Parameters
        ----------
        goal : Goal
            The goal.
        problem : UnificationProblem
            The solution of its variables.
        names : dict of str to str
            Canonical names for unsolved variables, shared within the item.

        Returns
        -------
        tuple
            ``(judgment, *arguments)`` with each argument rendered.
        """
        names.clear()
        parts: list[str] = [goal.judgment]
        for argument in goal.arguments:
            if isinstance(argument, ContextValue):
                parts.append(
                    "["
                    + ", ".join(
                        _canonical(problem.full(e), self.signature, names)
                        for e in argument.entries
                    )
                    + "]"
                )
            elif isinstance(argument, Term):
                parts.append(show(argument, self.signature))
            else:
                parts.append(_canonical(problem.full(argument), self.signature, names))
        return tuple(parts)


def _weighted(
    element: torch.Tensor,
) -> Callable[[Bindings, tuple[torch.Tensor, ...], ChartSemiring], torch.Tensor]:
    """A rule weight function: the rule's element times its premises.

    Parameters
    ----------
    element : torch.Tensor
        The rule's semiring element.

    Returns
    -------
    Callable
        ``(bindings, premise_weights, semiring) -> weight``.
    """

    def weight_fn(
        _bindings: Bindings,
        premise_weights: tuple[torch.Tensor, ...],
        semiring: ChartSemiring,
    ) -> torch.Tensor:
        """Multiply the rule's element by its premises' weights.

        Parameters
        ----------
        _bindings : Bindings
            The match, unused: the edges are ground.
        premise_weights : tuple of torch.Tensor
            The premises' weights.
        semiring : ChartSemiring
            The semiring.

        Returns
        -------
        torch.Tensor
            The application's weight.
        """
        total = element
        for value in premise_weights:
            total = semiring.times(total, value)
        return total

    return weight_fn


def _canonical(
    value: PatternArgument, signature: Signature, names: dict[str, str]
) -> str:
    """Render a value with unsolved variables named by first appearance.

    Parameters
    ----------
    value : PatternArgument
        The value.
    signature : Signature
        The signature.
    names : dict of str to str
        The names given so far.

    Returns
    -------
    str
        The text.
    """
    for occurrence in metavariables(value):
        if occurrence.name not in names:
            names[occurrence.name] = f"'{chr(ord('a') + len(names) % 26)}" + (
                str(len(names) // 26) if len(names) >= 26 else ""
            )
    return _render_named(value, signature, names)


def _render_named(
    value: PatternArgument, signature: Signature, names: Mapping[str, str]
) -> str:
    """Render a value, renaming its variables.

    Parameters
    ----------
    value : PatternArgument
        The value.
    signature : Signature
        The signature.
    names : Mapping of str to str
        The new names.

    Returns
    -------
    str
        The text.
    """
    if isinstance(value, Metavariable):
        return names.get(value.name, value.name)
    if isinstance(value, PatternApplication):
        if not value.args:
            return value.op
        return (
            f"{value.op}("
            + ", ".join(_render_named(a, signature, names) for a in value.args)
            + ")"
        )
    return render_pattern(value, signature)


def _replace_terms(
    pattern: PatternArgument, terms: Mapping[str, Solution], signature: Signature
) -> PatternArgument:
    """Replace variables bound to closed terms or data values by them.

    Parameters
    ----------
    pattern : PatternArgument
        The pattern.
    terms : Mapping of str to Solution
        The matched terms.
    signature : Signature
        The signature.

    Returns
    -------
    PatternArgument
        The pattern.
    """
    if isinstance(pattern, Metavariable) and not pattern.args:
        solution = terms.get(pattern.name)
        if solution is None or solution.arity != 0:
            return pattern
        if isinstance(solution.body, Term):
            return from_term(solution.body)
        return solution.body
    if isinstance(pattern, PatternApplication):
        return PatternApplication(
            op=pattern.op,
            args=tuple(_replace_terms(a, terms, signature) for a in pattern.args),
        )
    return pattern


# ---------------------------------------------------------------------------
# reading rules


def build_atom(
    syntax: PatternSyntax,
    forms: Mapping[str, JudgmentForm],
    signature: Signature,
) -> Atom:
    """Resolve a written judgment instance ``J(a_1, ..., a_n)`` to an atom.

    A context argument is a context variable or an extension
    ``(ctx, x : A)``; the names an extension adds are bound in the scoped
    argument of the same instance, where ``S.var(i)`` is a variable of the
    scoped sort ``S`` with index ``i``. Every other name is resolved by
    `quivers.structural.patterns.resolve`.

    Parameters
    ----------
    syntax : PatternSyntax
        The written instance.
    forms : Mapping of str to JudgmentForm
        The declared judgments.
    signature : Signature
        The signature.

    Returns
    -------
    Atom
        The atom.

    Raises
    ------
    JudgmentError
        If the judgment is undeclared, the arity is wrong, or an argument
        has the wrong form for its position.
    """
    if syntax.kind != "apply":
        raise JudgmentError(
            "a premise or conclusion is a judgment applied to arguments"
        )
    if syntax.name == LOOKUP:
        if len(syntax.args) != 3:
            raise JudgmentError("lookup(ctx, i, A) takes three arguments")
        context, index, entry = syntax.args
        if context.kind != "name" or index.kind != "name":
            raise JudgmentError("lookup(ctx, i, A) takes a context and an index name")
        return Atom(
            judgment=LOOKUP,
            arguments=(
                ContextPattern(base=context.name),
                Metavariable(name=index.name),
                _resolve_closed(entry, signature),
            ),
        )
    form = forms.get(syntax.name)
    if form is None:
        raise JudgmentError(f"judgment {syntax.name!r} is not declared")
    if len(syntax.args) != len(form.arguments):
        raise JudgmentError(
            f"{syntax.name} takes {len(form.arguments)} arguments, got {len(syntax.args)}"
        )
    variable_sorts = set(signature.variable_sorts)
    scope: tuple[str, ...] = ()
    arguments: list[AtomArgument] = []
    for argument, declared in zip(syntax.args, form.arguments, strict=True):
        if not declared.context:
            continue
        if argument.kind == "name":
            continue
        if argument.kind != "extend":
            raise JudgmentError(
                f"argument {declared.name!r} of {syntax.name} is a context: a context "
                "name or an extension `(ctx, x : A)`"
            )
        scope = argument.names
    scoped_done = False
    for argument, declared in zip(syntax.args, form.arguments, strict=True):
        if declared.context:
            if argument.kind == "name":
                arguments.append(ContextPattern(base=argument.name))
            else:
                arguments.append(
                    ContextPattern(
                        base=argument.name,
                        names=argument.names,
                        types=tuple(
                            _resolve_closed(t, signature) for t in argument.args
                        ),
                    )
                )
            continue
        if (
            not scoped_done
            and declared.sort in variable_sorts
            and any(a.context for a in form.arguments)
        ):
            scoped_done = True
            if argument.kind == "apply" and argument.name == (
                f"{declared.sort}.{VARIABLE}"
            ):
                if len(argument.args) != 1 or argument.args[0].kind != "name":
                    raise JudgmentError(
                        f"{argument.name}(i) names the variable's index"
                    )
                arguments.append(
                    VariablePattern(sort=declared.sort, index=argument.args[0].name)
                )
                continue
            try:
                bound = tuple((name, declared.sort) for name in scope)
                resolved = resolve(argument, signature, bound)
            except PatternError as error:
                raise JudgmentError(str(error)) from error
            if not isinstance(
                resolved, PatternApplication | Metavariable | PatternVariable
            ):
                raise JudgmentError(f"argument {declared.name!r} is a term")
            arguments.append(resolved)
            continue
        arguments.append(_resolve_closed(argument, signature))
    return Atom(judgment=syntax.name, arguments=tuple(arguments))


def _resolve_closed(syntax: PatternSyntax, signature: Signature) -> Pattern:
    """Resolve an argument outside any scope.

    Parameters
    ----------
    syntax : PatternSyntax
        The written argument.
    signature : Signature
        The signature.

    Returns
    -------
    Pattern
        The pattern.

    Raises
    ------
    JudgmentError
        If it does not resolve to a pattern.
    """
    try:
        resolved = resolve(syntax, signature)
    except PatternError as error:
        raise JudgmentError(str(error)) from error
    if not isinstance(resolved, PatternApplication | Metavariable | PatternVariable):
        raise JudgmentError("a judgment argument is a term, not a data value")
    return resolved


def rule_from_text(
    name: str,
    text: str,
    forms: Mapping[str, JudgmentForm],
    signature: Signature,
    *,
    schematic: tuple[str, ...] = (),
    weight: float = 0.0,
) -> JudgmentRule:
    """Read a rule written ``P_1, ..., P_n |- C``.

    Parameters
    ----------
    name : str
        The rule's name.
    text : str
        The premises, ``|-``, and the conclusion.
    forms : Mapping of str to JudgmentForm
        The declared judgments.
    signature : Signature
        The signature.
    schematic : tuple of str
        Variables fresh at each use.
    weight : float
        The rule's log weight.

    Returns
    -------
    JudgmentRule
        The rule.

    Raises
    ------
    JudgmentError
        If the text is not a rule.
    """
    if "|-" not in text:
        raise JudgmentError(
            f"rule {name!r}: a rule is written `premises |- conclusion`"
        )
    before, after = text.split("|-", 1)
    premises: list[Atom] = []
    if before.strip():
        try:
            written = parse_pattern(f"Premises({before})")
        except PatternError as error:
            raise JudgmentError(f"rule {name!r}: {error}") from error
        premises = [build_atom(p, forms, signature) for p in written.args]
    try:
        conclusion = build_atom(parse_pattern(after.strip()), forms, signature)
    except PatternError as error:
        raise JudgmentError(f"rule {name!r}: {error}") from error
    return JudgmentRule(
        name=name,
        premises=tuple(premises),
        conclusion=conclusion,
        schematic=schematic,
        weight=weight,
    )


# ---------------------------------------------------------------------------
# mode checking


def check_modes(rule: JudgmentRule, system: JudgmentSystem) -> None:
    """Refuse a rule whose outputs its premises do not determine.

    The conclusion's inputs determine their variables. Each premise, read
    left to right, determines every variable it mentions: an input
    variable not yet determined becomes a unification variable, which the
    premise's derivation constrains. Every variable of the conclusion's
    outputs must then be determined, unless the rule declares it in its
    bracket telescope as fresh at each use. A premise's scoped term
    argument and the index of a ``lookup`` must be determined before the
    premise, since they are matched rather than unified.

    Parameters
    ----------
    rule : JudgmentRule
        The rule.
    system : JudgmentSystem
        Its system.

    Raises
    ------
    JudgmentError
        If an output variable is undetermined or a premise's scoped input
        is not yet determined; the message names the variable and the rule.
    """
    known: set[str] = set(rule.schematic)
    conclusion_form = system._form(rule.conclusion.judgment)
    for argument, declared in zip(
        rule.conclusion.arguments, conclusion_form.arguments, strict=True
    ):
        if declared.mode == "in":
            known |= _names(argument)
    for premise in rule.premises:
        if premise.judgment == LOOKUP:
            context, index, entry = premise.arguments
            assert isinstance(index, Metavariable)
            if index.name not in known:
                raise JudgmentError(
                    f"rule {rule.name!r}: the index {index.name!r} of lookup is not "
                    "determined before the premise"
                )
            known |= _names(context) | _names(entry)
            continue
        form = system._form(premise.judgment)
        scoped = system.scoped_position(form)
        for position, (argument, declared) in enumerate(
            zip(premise.arguments, form.arguments, strict=True)
        ):
            if position == scoped and declared.mode == "in":
                missing = sorted(_names(argument) - known)
                if missing:
                    raise JudgmentError(
                        f"rule {rule.name!r}: variable {missing[0]!r} of the term "
                        f"argument of premise {premise.judgment} is not determined "
                        "before the premise"
                    )
        for argument in premise.arguments:
            known |= _names(argument)
    for argument, declared in zip(
        rule.conclusion.arguments, conclusion_form.arguments, strict=True
    ):
        if declared.mode != "out":
            continue
        missing = sorted(_names(argument) - known)
        if missing:
            raise JudgmentError(
                f"rule {rule.name!r}: output variable {missing[0]!r} of "
                f"{rule.conclusion.judgment} is not determined by the conclusion's "
                "inputs or the premises; derive it in a premise or declare it in the "
                f"rule's telescope as `rule {rule.name}[{missing[0]}]` to make it "
                "fresh at each use"
            )


def _names(argument: AtomArgument) -> set[str]:
    """The variables an atom argument mentions.

    Parameters
    ----------
    argument : AtomArgument
        The argument.

    Returns
    -------
    set of str
        Their names.
    """
    if isinstance(argument, ContextPattern):
        found = {argument.base}
        for value in argument.types:
            found |= {m.name for m in metavariables(value)}
        return found
    if isinstance(argument, VariablePattern):
        return {argument.index}
    return {m.name for m in metavariables(argument)}


def probability_weights(probabilities: Mapping[str, float]) -> dict[str, float]:
    """Log weights for rules given as probabilities.

    Parameters
    ----------
    probabilities : Mapping of str to float
        A probability per rule.

    Returns
    -------
    dict of str to float
        Their logarithms.

    Raises
    ------
    JudgmentError
        If a probability is not positive.
    """
    found: dict[str, float] = {}
    for name, value in probabilities.items():
        if value <= 0:
            raise JudgmentError(f"rule {name!r} has non-positive probability {value}")
        found[name] = math.log(value)
    return found


__all__ = [
    "LOOKUP",
    "VARIABLE",
    "Atom",
    "ContextPattern",
    "ContextValue",
    "Derivation",
    "Goal",
    "JudgmentArgument",
    "JudgmentError",
    "JudgmentFailure",
    "JudgmentForm",
    "JudgmentRule",
    "JudgmentSystem",
    "VariablePattern",
    "build_atom",
    "check_modes",
    "probability_weights",
    "rule_from_text",
]
