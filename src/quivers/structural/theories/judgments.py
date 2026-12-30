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
from functools import cached_property
from typing import Literal

import didactic.api as dx
import torch

from quivers.qiec.totality import Edge, SizeChange, loops_without_descent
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
    rename_metavariables,
    render_pattern,
    replace_metavariables,
    resolve,
)
from quivers.structural.signature import DataLeaf, Signature, Term, variable_of
from quivers.stochastic.agenda import Bindings, InferenceRule, run_agenda
from quivers.stochastic.semiring import ChartSemiring


class JudgmentError(ValueError):
    """A judgment declaration is ill-formed or ill-moded."""


class JudgmentFailure(JudgmentError):
    """A goal has no derivation; the message names the failing constraint.

    Parameters
    ----------
    message : str
        The constraint.
    failure : Failure or None
        Why the search failed, when a search did.
    """

    def __init__(self, message: str, failure: Failure | None = None) -> None:
        super().__init__(message)
        self.failure = failure


class JudgmentUndecided(JudgmentFailure):
    """A search stopped before it decided its goal, at a stated budget or at a
    constraint outside the pattern fragment."""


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
    budget : int or None
        The greatest height of its derivations, which a judgment whose
        premises do not descend must state. A rule application or a
        ``lookup`` without premises has height one.

    Raises
    ------
    didactic.api.ValidationError
        If the budget is not positive.
    """

    name: str
    arguments: tuple[JudgmentArgument, ...] = ()
    budget: int | None = None

    @dx.model_validator()
    def _check_budget(self) -> None:
        """Require a budget that admits some derivation.

        Raises
        ------
        ValueError
            If it is not positive.
        """
        if self.budget is not None and self.budget < 1:
            raise ValueError("a judgment's budget is at least one")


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


type FailureReason = (
    UnboundIndex
    | TermClash
    | CyclicTerm
    | NoMatchingRule
    | ExhaustedBudget
    | OutsideFragment
    | UndeterminedOutput
)
"""Why a goal has no derivation."""


class FailureStep(dx.Model):
    """One step from a goal toward what failed in its derivation.

    Parameters
    ----------
    judgment : str
        The judgment of the goal.
    rule : str
        A rule of it whose conclusion matches the goal's inputs.
    premise : int or None
        The premise that failed, counted from zero, or ``None`` when the
        rule's conclusion did.
    """

    judgment: str
    rule: str
    premise: int | None = None


class UnboundIndex(dx.Model):
    """``lookup`` of an index that names no entry.

    Parameters
    ----------
    index : int
        The index.
    size : int
        How many entries the context has.
    """

    index: int
    size: int


class TermClash(ValueModel):
    """Two values that no assignment of the unknowns makes equal.

    Parameters
    ----------
    left, right : PatternArgument
        The rule's value and the goal's.
    sort : str
        The sort of both.
    """

    left: PatternArgument = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    right: PatternArgument = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    sort: str = ""


class CyclicTerm(ValueModel):
    """An unknown that occurs inside the term it must equal.

    Parameters
    ----------
    unknown : PatternArgument
        The unknown, a metavariable.
    part : PatternArgument
        The term that contains it.
    left, right : PatternArgument
        The rule's value and the goal's, whose equation requires it.
    sort : str
        The sort of all four.
    """

    unknown: PatternArgument = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    part: PatternArgument = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    left: PatternArgument = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    right: PatternArgument = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    sort: str = ""


class NoMatchingRule(ValueModel):
    """A goal whose inputs match no rule's conclusion.

    Parameters
    ----------
    judgment : str
        The judgment.
    inputs : tuple of GoalArgument
        The inputs, in declaration order.
    """

    judgment: str
    inputs: tuple[GoalArgument, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class ExhaustedBudget(dx.Model):
    """A derivation that would be higher than a judgment's budget.

    Parameters
    ----------
    judgment : str
        The judgment that states the budget.
    budget : int
        The budget.
    """

    judgment: str
    budget: int


class OutsideFragment(ValueModel):
    """An equation outside the higher-order pattern fragment, left undecided.

    Parameters
    ----------
    left, right : PatternArgument
        Its sides.
    sort : str
        The sort of both.
    """

    left: PatternArgument = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    right: PatternArgument = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    sort: str = ""


class UndeterminedOutput(ValueModel):
    """An output that its derivation leaves with unknowns.

    Parameters
    ----------
    result : PatternArgument
        The output.
    sort : str
        Its sort.
    """

    result: PatternArgument = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    sort: str = ""


class Failure(ValueModel):
    """Why a goal has no derivation.

    It is the failure of the first premise that fails, left to right, of
    the first rule in declaration order whose conclusion matches the goal's
    inputs, and so on into the premise; a premise after the first is tried
    under the first derivations of the ones before it. A rule whose inputs
    match and whose outputs do not fails at its conclusion. The unknowns
    are named ``?0``, ``?1``, ... in order of first occurrence.

    Parameters
    ----------
    steps : tuple of FailureStep
        The way from the goal to what failed.
    reason : FailureReason
        What failed there.
    """

    steps: tuple[FailureStep, ...] = ()
    reason: FailureReason = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    def message(self, signature: Signature) -> str:
        """The reason in words, after the rule whose conclusion failed.

        Parameters
        ----------
        signature : Signature
            The signature of its terms.

        Returns
        -------
        str
            The text.
        """
        reason = self.reason
        if isinstance(reason, UnboundIndex):
            return f"variable {reason.index} is outside a context of {reason.size}"
        if isinstance(reason, ExhaustedBudget):
            return (
                f"no derivation of {reason.judgment} within its budget of "
                f"height {reason.budget}"
            )
        if isinstance(reason, NoMatchingRule):
            inputs = ", ".join(_argument_text(a, signature) for a in reason.inputs)
            return f"no rule concludes {reason.judgment} from the inputs [{inputs}]"
        if isinstance(reason, UndeterminedOutput):
            result = render_pattern(reason.result, signature)
            return f"the output {result} is not determined"
        left = render_pattern(reason.left, signature)
        right = render_pattern(reason.right, signature)
        text = f"cannot unify {left} with {right}"
        if isinstance(reason, OutsideFragment):
            text = f"{left} = {right} is outside the pattern fragment"
        if self.steps and self.steps[-1].premise is None:
            return f"rule {self.steps[-1].rule!r}: {text}"
        return text


def _argument_text(argument: GoalArgument, signature: Signature) -> str:
    """The text of a goal's argument.

    Parameters
    ----------
    argument : GoalArgument
        The argument.
    signature : Signature
        The signature.

    Returns
    -------
    str
        The text; a context is its entries, outermost first, in brackets.
    """
    if isinstance(argument, ContextValue):
        entries = ", ".join(render_pattern(e, signature) for e in argument.entries)
        return f"[{entries}]"
    if isinstance(argument, Term):
        return render_pattern(from_term(argument), signature)
    return render_pattern(argument, signature)


def numbered_reason(reason: FailureReason) -> FailureReason:
    """A reason with its unknowns named by order of first occurrence.

    Parameters
    ----------
    reason : FailureReason
        The reason.

    Returns
    -------
    FailureReason
        The reason, its unknowns ``?0``, ``?1``, ...
    """
    names: dict[str, str] = {}

    def rename(value: PatternArgument) -> PatternArgument:
        """Rename the unknowns of a value.

        Parameters
        ----------
        value : PatternArgument
            The value.

        Returns
        -------
        PatternArgument
            The renamed value.
        """
        for unknown in metavariables(value):
            names.setdefault(unknown.name, f"?{len(names)}")
        return rename_metavariables(value, names)

    def argument(value: GoalArgument) -> GoalArgument:
        """Rename the unknowns of a goal's argument.

        Parameters
        ----------
        value : GoalArgument
            The argument.

        Returns
        -------
        GoalArgument
            The renamed argument.
        """
        if isinstance(value, Term):
            return value
        if isinstance(value, ContextValue):
            return ContextValue(entries=tuple(rename(e) for e in value.entries))
        return rename(value)

    if isinstance(reason, NoMatchingRule):
        return reason.with_(inputs=tuple(argument(a) for a in reason.inputs))
    if isinstance(reason, CyclicTerm):
        return reason.with_(
            unknown=rename(reason.unknown),
            part=rename(reason.part),
            left=rename(reason.left),
            right=rename(reason.right),
        )
    if isinstance(reason, UndeterminedOutput):
        return reason.with_(result=rename(reason.result))
    if isinstance(reason, TermClash | OutsideFragment):
        return reason.with_(left=rename(reason.left), right=rename(reason.right))
    return reason


class _Goal:
    """A goal being derived: its rules not yet tried and what became of it.

    Parameters
    ----------
    goal : Goal
        The goal.
    parent : _Application or None
        The rule application it is a premise of, ``None`` at the root.
    rules : tuple of JudgmentRule
        The candidate rules.
    mark : int
        How many unknowns were solved when it was posed.
    allowed : tuple of str and int, or None
        The judgment whose budget binds here and the height left of it.
    """

    __slots__ = (
        "allowed",
        "failure",
        "goal",
        "mark",
        "parent",
        "rules",
        "succeeded",
        "tried",
    )

    def __init__(
        self,
        goal: Goal,
        parent: _Application | None,
        rules: tuple[JudgmentRule, ...],
        mark: int,
        allowed: tuple[str, int] | None,
    ) -> None:
        self.goal = goal
        self.parent = parent
        self.rules = rules
        self.mark = mark
        self.allowed = allowed
        self.tried = 0
        self.succeeded = False
        self.failure: _Failed | None = None


class _Application:
    """A rule applied to a goal, with the derivations of its first premises.

    Parameters
    ----------
    owner : _Goal
        The goal.
    rule : JudgmentRule
        The rule, its variables renamed apart.
    terms : dict of str to Solution
        The scoped-term variables its conclusion binds.
    contexts : dict of str to ContextValue
        The context variables its conclusion binds.
    done : tuple of Derivation
        The derivations of its first premises.
    """

    __slots__ = ("contexts", "done", "owner", "rule", "terms")

    def __init__(
        self,
        owner: _Goal,
        rule: JudgmentRule,
        terms: dict[str, Solution],
        contexts: dict[str, ContextValue],
        done: tuple[Derivation, ...] = (),
    ) -> None:
        self.owner = owner
        self.rule = rule
        self.terms = terms
        self.contexts = contexts
        self.done = done

    def extended(self, derivation: Derivation) -> _Application:
        """The application with one more premise derived.

        Parameters
        ----------
        derivation : Derivation
            The premise's derivation.

        Returns
        -------
        _Application
            The application; this one stays as it is for other derivations.
        """
        return _Application(
            self.owner,
            self.rule,
            self.terms,
            self.contexts,
            (*self.done, derivation),
        )


class _Failed:
    """A reason and where it arose, before its path is written out.

    Parameters
    ----------
    owner : _Goal
        The goal that failed.
    rule : str or None
        The rule whose conclusion failed, if one did.
    reason : FailureReason
        The reason.
    """

    __slots__ = ("owner", "reason", "rule")

    def __init__(self, owner: _Goal, rule: str | None, reason: FailureReason) -> None:
        self.owner = owner
        self.rule = rule
        self.reason = reason

    def written(self) -> Failure:
        """The failure with its path from the root goal.

        Returns
        -------
        Failure
            The failure.
        """
        steps: list[FailureStep] = []
        if self.rule is not None:
            judgment = self.owner.goal.judgment
            steps.append(FailureStep(judgment=judgment, rule=self.rule))
        parent = self.owner.parent
        while parent is not None:
            steps.append(
                FailureStep(
                    judgment=parent.owner.goal.judgment,
                    rule=parent.rule.name,
                    premise=len(parent.done),
                )
            )
            parent = parent.owner.parent
        return Failure(
            steps=tuple(reversed(steps)), reason=numbered_reason(self.reason)
        )


class _Search:
    """A depth-first search for the derivations of a goal, in rule order.

    The goals under way are on a stack of its own, so the height of a
    derivation is not bounded by the interpreter's. Solving an unknown only
    ever adds to the unification problem, and returning to a goal removes
    what was added after it was posed.

    Parameters
    ----------
    system : JudgmentSystem
        The rules.
    goal : Goal
        The goal.
    """

    def __init__(self, system: JudgmentSystem, goal: Goal) -> None:
        self.system = system
        self.problem = UnificationProblem(system.signature, {})
        self.root = goal
        self.failure: _Failed | None = None
        self.exhausted: _Failed | None = None

    def run(self) -> Iterator[Derivation]:
        """Every derivation of the goal, each while its solution is current.

        Yields
        ------
        Derivation
            A derivation; `problem` holds its solution until the next one.

        Raises
        ------
        JudgmentUndecided
            If a derivation was cut by a budget, after the derivations
            within it, or if an equation leaves the pattern fragment.
        """
        stack: list[_Goal] = []
        self._pose(self.root, None, stack)
        while stack:
            goal = stack[-1]
            while len(self.problem.solved) > goal.mark:
                self.problem.solved.popitem()
            application: _Application | None = None
            if goal.goal.judgment == LOOKUP:
                stack.pop()
                found = self._lookup(goal)
                if found is None:
                    self._report(goal)
                    continue
                assert goal.parent is not None
                application = goal.parent.extended(found)
            elif goal.tried == len(goal.rules):
                stack.pop()
                if not goal.succeeded:
                    self._refuse(goal, None, self._unmatched(goal.goal))
                    self._report(goal)
                continue
            else:
                rule = goal.rules[goal.tried]
                goal.tried += 1
                application = self._apply(rule, goal)
                if application is None:
                    continue
            while len(application.done) == len(application.rule.premises):
                owner = application.owner
                owner.succeeded = True
                derivation = Derivation(
                    rule=application.rule.name,
                    goal=owner.goal,
                    premises=application.done,
                    weight=application.rule.weight,
                )
                if owner.parent is None:
                    yield derivation
                    break
                application = owner.parent.extended(derivation)
            else:
                premise = application.rule.premises[len(application.done)]
                self._pose(self._instantiate(premise, application), application, stack)
        if self.exhausted is not None:
            raise self.undecided(self.exhausted)

    def undecided(self, failed: _Failed) -> JudgmentUndecided:
        """The refusal of a search that stopped before it decided its goal.

        Parameters
        ----------
        failed : _Failed
            Where it stopped.

        Returns
        -------
        JudgmentUndecided
            The refusal.
        """
        failure = failed.written()
        return JudgmentUndecided(failure.message(self.system.signature), failure)

    def refusal(self) -> JudgmentFailure:
        """The failure of a goal that has no derivation.

        Returns
        -------
        JudgmentFailure
            The failure of the goal.
        """
        assert self.failure is not None
        failure = self.failure.written()
        return JudgmentFailure(failure.message(self.system.signature), failure)

    def _pose(
        self, goal: Goal, parent: _Application | None, stack: list[_Goal]
    ) -> None:
        """Put a goal on the stack, unless its budget admits no derivation.

        Parameters
        ----------
        goal : Goal
            The goal.
        parent : _Application or None
            The application it is a premise of.
        stack : list of _Goal
            The goals under way, extended in place.
        """
        allowed = None
        if parent is not None and parent.owner.allowed is not None:
            judgment, height = parent.owner.allowed
            allowed = (judgment, height - 1)
        form = self.system.forms.get(goal.judgment)
        if (
            form is not None
            and form.budget is not None
            and (allowed is None or form.budget < allowed[1])
        ):
            allowed = (form.name, form.budget)
        rules = () if form is None else self.system._candidates(goal)
        posed = _Goal(goal, parent, rules, len(self.problem.solved), allowed)
        if allowed is None or allowed[1] > 0:
            stack.append(posed)
            return
        if self.exhausted is None:
            budget = self.system.forms[allowed[0]].budget
            assert budget is not None
            self.exhausted = _Failed(
                posed, None, ExhaustedBudget(judgment=allowed[0], budget=budget)
            )

    def _refuse(self, goal: _Goal, rule: str | None, reason: FailureReason) -> None:
        """Record why a goal failed, unless an earlier rule has said so.

        Parameters
        ----------
        goal : _Goal
            The goal.
        rule : str or None
            The rule whose conclusion failed, if one did.
        reason : FailureReason
            The reason.
        """
        if goal.failure is None:
            goal.failure = _Failed(goal, rule, reason)

    def _report(self, goal: _Goal) -> None:
        """Make a goal's failure that of the rule application it belongs to.

        Parameters
        ----------
        goal : _Goal
            A goal without a derivation.
        """
        if goal.parent is None:
            self.failure = goal.failure
        elif goal.parent.owner.failure is None:
            goal.parent.owner.failure = goal.failure

    def _unmatched(self, goal: Goal) -> NoMatchingRule:
        """The reason of a goal whose inputs match no rule.

        Parameters
        ----------
        goal : Goal
            The goal.

        Returns
        -------
        NoMatchingRule
            The reason, with the inputs as they are solved.
        """
        inputs: list[GoalArgument] = []
        for argument, declared in zip(
            goal.arguments, self.system.forms[goal.judgment].arguments, strict=True
        ):
            if declared.mode != "in":
                continue
            if isinstance(argument, ContextValue):
                argument = ContextValue(
                    entries=tuple(self.problem.full(e) for e in argument.entries)
                )
            elif not isinstance(argument, Term):
                argument = self.problem.full(argument)
            inputs.append(argument)
        return NoMatchingRule(judgment=goal.judgment, inputs=tuple(inputs))

    def _unify(
        self,
        goal: _Goal,
        rule: str | None,
        left: PatternArgument,
        right: PatternArgument,
        sort: str,
    ) -> bool:
        """Unify a value a rule requires with the goal's.

        Parameters
        ----------
        goal : _Goal
            The goal.
        rule : str or None
            The rule whose conclusion requires it, ``None`` for ``lookup``.
        left, right : PatternArgument
            The values.
        sort : str
            Their sort.

        Returns
        -------
        bool
            Whether they unify.

        Raises
        ------
        JudgmentUndecided
            If the equation leaves the pattern fragment.
        """
        try:
            return self.problem.unify(left, right)
        except PatternError as error:
            reason = OutsideFragment(
                left=self.problem.full(left), right=self.problem.full(right), sort=sort
            )
            raise self.undecided(_Failed(goal, rule, reason)) from error

    def _mismatch(
        self,
        goal: _Goal,
        rule: str | None,
        left: PatternArgument,
        right: PatternArgument,
        sort: str,
    ) -> None:
        """Record why the last equation has no solution.

        Parameters
        ----------
        goal : _Goal
            The goal.
        rule : str or None
            The rule whose conclusion requires it, ``None`` for ``lookup``.
        left, right : PatternArgument
            The values.
        sort : str
            Their sort.
        """
        if goal.failure is not None:
            return
        cycle = self.problem.cycle
        left, right = self.problem.full(left), self.problem.full(right)
        self._refuse(
            goal,
            rule,
            TermClash(left=left, right=right, sort=sort)
            if cycle is None
            else CyclicTerm(
                unknown=Metavariable(name=cycle[0]),
                part=cycle[1],
                left=left,
                right=right,
                sort=sort,
            ),
        )

    def _lookup(self, goal: _Goal) -> Derivation | None:
        """The built-in context lookup.

        Parameters
        ----------
        goal : _Goal
            ``lookup(ctx, i, A)``.

        Returns
        -------
        Derivation or None
            The fact when the entry unifies.
        """
        context, index, entry = goal.goal.arguments
        assert isinstance(context, ContextValue)
        assert isinstance(index, Term)
        _, position = variable_of(index)
        size = len(context.entries)
        if not 0 <= position < size:
            self._refuse(goal, None, UnboundIndex(index=position, size=size))
            return None
        value = context.entries[-1 - position]
        assert goal.parent is not None
        called = self.system.forms[goal.parent.owner.goal.judgment]
        sort = next(a.sort for a in called.arguments if a.context)
        if not self._unify(goal, None, entry, value, sort):
            self._mismatch(goal, None, entry, value, sort)
            return None
        return Derivation(rule=LOOKUP, goal=goal.goal)

    def _apply(self, rule: JudgmentRule, goal: _Goal) -> _Application | None:
        """Match a rule's conclusion with a goal.

        The inputs are matched first: a rule they do not match, a repeated
        variable with two values included, does not apply and explains
        nothing. The outputs are then unified, and a mismatch there is a
        failure of the rule.

        Parameters
        ----------
        rule : JudgmentRule
            The rule.
        goal : _Goal
            The goal.

        Returns
        -------
        _Application or None
            The application, or ``None`` when the conclusion fails.

        Raises
        ------
        JudgmentUndecided
            If an equation leaves the pattern fragment.
        """
        system = self.system
        rule = system._rename(rule)
        form = system._form(goal.goal.judgment)
        scoped = system.scoped_position(form)
        application = _Application(goal, rule, {}, {})
        places = tuple(
            zip(
                rule.conclusion.arguments,
                goal.goal.arguments,
                form.arguments,
                strict=True,
            )
        )
        for argument, value, declared in places:
            if not declared.context:
                continue
            assert isinstance(argument, ContextPattern)
            assert isinstance(value, ContextValue)
            outer = len(value.entries) - len(argument.names)
            if outer < 0:
                return None
            application.contexts[argument.base] = ContextValue(
                entries=value.entries[:outer]
            )
            for entry, given in zip(argument.types, value.entries[outer:], strict=True):
                if not self._unify(goal, rule.name, entry, given, declared.sort):
                    return None
        if scoped is not None:
            argument, value, _ = places[scoped]
            assert isinstance(value, Term)
            if not system._match_scoped(argument, value, application.terms):
                return None
        for mode in ("in", "out"):
            for position, (argument, value, declared) in enumerate(places):
                if declared.context or position == scoped or declared.mode != mode:
                    continue
                assert not isinstance(value, ContextValue | Term)
                closed = system._closed(argument, application.terms)
                if self._unify(goal, rule.name, closed, value, declared.sort):
                    continue
                if mode == "out":
                    self._mismatch(goal, rule.name, closed, value, declared.sort)
                return None
        return application

    def _instantiate(self, atom: Atom, application: _Application) -> Goal:
        """The goal a premise denotes in a rule application.

        Parameters
        ----------
        atom : Atom
            The premise.
        application : _Application
            The application.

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
        system, terms = self.system, application.terms
        if atom.judgment == LOOKUP:
            context, index, entry = atom.arguments
            assert isinstance(context, ContextPattern)
            assert isinstance(index, Metavariable)
            return Goal(
                judgment=LOOKUP,
                arguments=(
                    self._context(context, application),
                    _determined(index.name, terms),
                    system._closed(entry, terms),
                ),
            )
        form = system._form(atom.judgment)
        scoped = system.scoped_position(form)
        extension: tuple[str, ...] = ()
        for argument, declared in zip(atom.arguments, form.arguments, strict=True):
            if declared.context and scoped is not None:
                assert isinstance(argument, ContextPattern)
                extension = (form.arguments[scoped].sort,) * len(argument.names)
        values: list[GoalArgument] = []
        for position, argument in enumerate(atom.arguments):
            if isinstance(argument, ContextPattern):
                values.append(self._context(argument, application))
            elif position != scoped:
                values.append(system._closed(argument, terms))
            elif isinstance(argument, VariablePattern):
                values.append(_determined(argument.index, terms))
            else:
                try:
                    term = instantiate_pattern(
                        argument, terms, system.signature, extension
                    )
                except PatternError as error:
                    raise JudgmentError(
                        f"the scoped argument of {atom.judgment} is not determined: "
                        f"{error}"
                    ) from error
                assert isinstance(term, Term)
                values.append(term)
        return Goal(judgment=atom.judgment, arguments=tuple(values))

    def _context(
        self, pattern: ContextPattern, application: _Application
    ) -> ContextValue:
        """The context a context pattern denotes.

        Parameters
        ----------
        pattern : ContextPattern
            The pattern.
        application : _Application
            The rule application.

        Returns
        -------
        ContextValue
            The context.

        Raises
        ------
        JudgmentError
            If its base is not determined.
        """
        base = application.contexts.get(pattern.base)
        if base is None:
            raise JudgmentError(f"context {pattern.base!r} is not determined")
        added = tuple(self.system._closed(t, application.terms) for t in pattern.types)
        return ContextValue(entries=(*base.entries, *added))


def _determined(name: str, terms: Mapping[str, Solution]) -> Term:
    """The variable an index names.

    Parameters
    ----------
    name : str
        The index.
    terms : Mapping of str to Solution
        The matched terms.

    Returns
    -------
    Term
        The variable.

    Raises
    ------
    JudgmentError
        If it is not determined, which mode checking excludes.
    """
    solution = terms.get(name)
    if solution is None or not isinstance(solution.body, Term):
        raise JudgmentError(f"variable index {name!r} is not determined")
    return solution.body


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
    ) -> None:
        self.signature = signature
        self.forms: dict[str, JudgmentForm] = {}
        for form in forms:
            if form.name in self.forms or form.name == LOOKUP:
                raise JudgmentError(f"judgment {form.name!r} is declared twice")
            self.forms[form.name] = form
        self.rules = tuple(rules)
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
            If the arity is wrong, or an input is absent or holds an unknown.
        """
        form = self._form(judgment)
        if len(arguments) != len(form.arguments):
            raise JudgmentError(
                f"{judgment} takes {len(form.arguments)} arguments, got {len(arguments)}"
            )
        values: list[GoalArgument] = []
        for argument, declared in zip(arguments, form.arguments, strict=True):
            if declared.mode == "in" and _open(argument):
                raise JudgmentError(
                    f"input {declared.name!r} of {judgment} is a term without unknowns"
                )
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
        JudgmentUndecided
            After the derivations within the stated budgets, if one was
            cut, or at an equation outside the pattern fragment.
        JudgmentError
            If the rules do not descend and state no budget.
        """
        self.require_bounded(goal.judgment)
        search = _Search(self, goal)
        for derivation in search.run():
            yield derivation, search.problem.snapshot()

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
            If the goal has no derivation; its ``failure`` says why.
        JudgmentUndecided
            If the search was cut before it found ``limit`` derivations.
        JudgmentError
            If the rules do not descend and state no budget.
        """
        self.require_bounded(goal.judgment)
        search = _Search(self, goal)
        found: list[tuple[Derivation, UnificationProblem]] = []
        for derivation in search.run():
            found.append((derivation, search.problem.snapshot()))
            if limit is not None and len(found) >= limit:
                break
        if not found:
            raise search.refusal()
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
            If the goal has no derivation; its ``failure`` says why.
        JudgmentUndecided
            If a derivation was cut by a budget.
        JudgmentError
            If the rules do not descend and state no budget.
        """
        goal = self.goal(judgment, *arguments)
        outputs = [
            position
            for position, a in enumerate(self._form(judgment).arguments)
            if a.mode == "out"
        ]
        return tuple(
            tuple(problem.full(goal.arguments[position]) for position in outputs)
            for _, problem in self.derivations(goal)
        )

    # -- how far a search can go -----------------------------------------

    @cached_property
    def _premises_of(self) -> Mapping[str, frozenset[str]]:
        """The judgments each judgment's rules call.

        Returns
        -------
        Mapping of str to frozenset of str
            The declared judgments of the premises, by conclusion.
        """
        return {
            name: frozenset(
                premise.judgment
                for rule in self._by_judgment.get(name, ())
                for premise in rule.premises
                if premise.judgment != LOOKUP
            )
            for name in self.forms
        }

    def reached(self, judgment: str) -> frozenset[str]:
        """The judgments a search for one can pose.

        Parameters
        ----------
        judgment : str
            The judgment.

        Returns
        -------
        frozenset of str
            It and every judgment its rules reach.
        """
        found = {judgment}
        pending = [judgment]
        while pending:
            for premise in self._premises_of[pending.pop()] - found:
                found.add(premise)
                pending.append(premise)
        return frozenset(found)

    @cached_property
    def loops(self) -> Mapping[str, tuple[str, ...]]:
        """The judgments whose search nothing bounds but a budget.

        Returns
        -------
        Mapping of str to tuple of str
            For each judgment on a cycle of premises along which no input
            becomes smaller, one such cycle.
        """
        found: dict[str, tuple[str, ...]] = {}
        for loop in loops_without_descent(_size_changes(self)):
            found.setdefault(loop.path[0], loop.path)
        return found

    def unbounded(self, judgment: str) -> tuple[str, ...]:
        """The judgments a search needs a budget for and has none.

        Parameters
        ----------
        judgment : str
            The judgment searched for.

        Returns
        -------
        tuple of str
            The judgments it reaches that are on a cycle without descent
            and state no budget, in declaration order.
        """
        reached = self.reached(judgment)
        return tuple(
            name
            for name, form in self.forms.items()
            if name in reached and name in self.loops and form.budget is None
        )

    def exhaustible(self, judgment: str) -> bool:
        """Whether a search can end at a budget.

        Parameters
        ----------
        judgment : str
            The judgment searched for.

        Returns
        -------
        bool
            Whether it or a judgment it reaches states a budget.
        """
        return any(
            self.forms[name].budget is not None for name in self.reached(judgment)
        )

    def require_bounded(self, judgment: str) -> None:
        """Refuse a search that nothing bounds.

        Parameters
        ----------
        judgment : str
            The judgment searched for.

        Raises
        ------
        JudgmentError
            If `unbounded` names a judgment; the message gives the cycle.
        """
        for name in self.unbounded(judgment):
            cycle = " -> ".join(self.loops[name])
            raise JudgmentError(
                f"a derivation of {name} has no bound: no input becomes smaller "
                f"along the premises {cycle}; state the greatest height of its "
                "derivations as the option `budget`"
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

    def _match_scoped(
        self, argument: AtomArgument, value: Term, terms: dict[str, Solution]
    ) -> bool:
        """Match the scoped term argument.

        Parameters
        ----------
        argument : AtomArgument
            The rule's pattern.
        value : Term
            The goal's term.
        terms : dict of str to Solution
            The matched terms, extended in place.

        Returns
        -------
        bool
            Whether it matches.
        """
        if isinstance(argument, VariablePattern):
            if value.op != BOUND_VAR:
                return False
            terms[argument.index] = Solution(body=value)
            return True
        assert isinstance(argument, PatternApplication | Metavariable | PatternVariable)
        solved = match(argument, value, self.signature, terms)
        if solved is None:
            return False
        terms.update(solved)
        return True

    def _closed(
        self, value: AtomArgument, terms: Mapping[str, Solution]
    ) -> PatternArgument:
        """A closed argument with its scoped-term variables replaced.

        Parameters
        ----------
        value : AtomArgument
            The argument.
        terms : Mapping of str to Solution
            The matched terms.

        Returns
        -------
        PatternArgument
            The pattern to unify.
        """
        assert isinstance(value, PatternApplication | Metavariable | PatternVariable)
        return replace_metavariables(value, terms, self.signature)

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
        frames: list[tuple[Derivation, list[tuple]]] = [(derivation, [])]
        while True:
            node, premises = frames[-1]
            if len(premises) < len(node.premises):
                frames.append((node.premises[len(premises)], []))
                continue
            frames.pop()
            item = self._item(node.goal, problem, names)
            base = node.rule.split("#", 1)[0]
            weight = weights.get(base, node.weight)
            edges[(base, item, tuple(premises))] = (base, tuple(premises), weight)
            if not frames:
                return item
            frames[-1][1].append(item)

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


def _open(argument: GoalArgument | None) -> bool:
    """Whether a goal's argument holds an unknown.

    Parameters
    ----------
    argument : GoalArgument or None
        The argument, ``None`` for one to compute.

    Returns
    -------
    bool
        Whether some part of it is not given.
    """
    if argument is None:
        return True
    if isinstance(argument, ContextValue):
        return any(_open(entry) for entry in argument.entries)
    if isinstance(argument, Term):
        return False
    return next(metavariables(argument), None) is not None


# ---------------------------------------------------------------------------
# descent


def _size_changes(system: JudgmentSystem) -> tuple[SizeChange, ...]:
    """The size-change graph of every premise of a system's rules.

    The size of an input is its number of constructors and variables, and
    that of a context its number of entries. An input has a size once it
    holds no unknown, so an edge relates inputs that `_ground_positions`
    shows to be given when their judgment is posed; the length of a context
    is always known.

    Parameters
    ----------
    system : JudgmentSystem
        The system.

    Returns
    -------
    tuple of SizeChange
        One graph per premise of a declared judgment.
    """
    ground = _ground_positions(system)
    found: list[SizeChange] = []
    for rule in system.rules:
        caller = rule.conclusion.judgment
        for premise in rule.premises:
            if premise.judgment == LOOKUP:
                continue
            edges: set[Edge] = set()
            for source, given in enumerate(rule.conclusion.arguments):
                for target, passed in enumerate(premise.arguments):
                    strict: bool | None = None
                    if isinstance(given, ContextPattern):
                        if isinstance(passed, ContextPattern) and (
                            given.base == passed.base
                            and len(passed.names) <= len(given.names)
                        ):
                            strict = len(passed.names) < len(given.names)
                    elif not isinstance(passed, ContextPattern) and (
                        (caller, source) in ground
                        and (premise.judgment, target) in ground
                        and system.forms[caller].arguments[source].mode == "in"
                        and system.forms[premise.judgment].arguments[target].mode
                        == "in"
                    ):
                        strict = _smaller(given, passed)
                    if strict is not None:
                        edges.add(Edge(source=source, target=target, strict=strict))
            found.append(
                SizeChange(
                    source=caller,
                    target=premise.judgment,
                    edges=frozenset(edges),
                    path=(caller, premise.judgment),
                )
            )
    return tuple(found)


def _ground_positions(system: JudgmentSystem) -> frozenset[tuple[str, int]]:
    """The arguments that never hold an unknown.

    An input is ground when it is in every premise that poses its judgment,
    and an output when it is in every derivation, given ground inputs. The
    greatest such set is found by removing positions a rule contradicts,
    which is sound because a derivation is finite.

    Parameters
    ----------
    system : JudgmentSystem
        The system.

    Returns
    -------
    frozenset of tuple of str and int
        Judgments with the positions of their ground arguments.
    """
    ground = {
        (name, position)
        for name, form in system.forms.items()
        for position in range(len(form.arguments))
    }
    while True:
        refuted: set[tuple[str, int]] = set()
        for rule in system.rules:
            conclusion = rule.conclusion
            form = system.forms[conclusion.judgment]
            known: set[str] = set()
            for position, argument in enumerate(conclusion.arguments):
                if form.arguments[position].mode == "in" and (
                    (form.name, position) in ground
                    or isinstance(argument, VariablePattern)
                ):
                    known |= _names(argument)
            for premise in rule.premises:
                if premise.judgment == LOOKUP:
                    context, _, entry = premise.arguments
                    if _names(context) <= known:
                        known |= _names(entry)
                    continue
                called = system.forms[premise.judgment]
                for position, argument in enumerate(premise.arguments):
                    if (
                        called.arguments[position].mode == "in"
                        and not _names(argument) <= known
                    ):
                        refuted.add((called.name, position))
                for position, argument in enumerate(premise.arguments):
                    if (
                        called.arguments[position].mode == "out"
                        and (called.name, position) in ground
                    ):
                        known |= _names(argument)
            for position, argument in enumerate(conclusion.arguments):
                if (
                    form.arguments[position].mode == "out"
                    and not _names(argument) <= known
                ):
                    refuted.add((form.name, position))
        if not refuted & ground:
            return frozenset(ground)
        ground -= refuted


def _smaller(given: AtomArgument, passed: AtomArgument) -> bool | None:
    """How the size of a premise's input compares with a conclusion's.

    Parameters
    ----------
    given : AtomArgument
        The conclusion's input.
    passed : AtomArgument
        The premise's.

    Returns
    -------
    bool or None
        ``True`` when it is strictly smaller under every assignment,
        ``False`` when equal, and ``None`` when neither is known.
    """
    if _same_size(given, passed):
        return False
    if not isinstance(given, PatternApplication):
        return None
    pending = list(given.args)
    while pending:
        part = pending.pop()
        if _same_size(part, passed):
            return True
        if isinstance(part, PatternApplication):
            pending.extend(part.args)
    return None


def _same_size(
    left: AtomArgument | PatternArgument, right: AtomArgument | PatternArgument
) -> bool:
    """Whether two patterns have the same size under every assignment.

    A metavariable applied to variables has the size of its solution,
    whichever variables they are.

    Parameters
    ----------
    left, right : AtomArgument or PatternArgument
        The patterns.

    Returns
    -------
    bool
        ``True`` only when they do.
    """
    if isinstance(left, Metavariable) and isinstance(right, Metavariable):
        return left.name == right.name and all(
            isinstance(argument, PatternVariable)
            for argument in (*left.args, *right.args)
        )
    if isinstance(left, PatternApplication) and isinstance(right, PatternApplication):
        return (
            left.op == right.op
            and len(left.args) == len(right.args)
            and all(
                _same_size(one, two)
                for one, two in zip(left.args, right.args, strict=True)
            )
        )
    variables = PatternVariable | VariablePattern
    if isinstance(left, variables) or isinstance(right, variables):
        return isinstance(left, variables) and isinstance(right, variables)
    return type(left) is type(right) and left == right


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
    "CyclicTerm",
    "Derivation",
    "ExhaustedBudget",
    "Failure",
    "FailureReason",
    "FailureStep",
    "Goal",
    "JudgmentArgument",
    "JudgmentError",
    "JudgmentFailure",
    "JudgmentForm",
    "JudgmentRule",
    "JudgmentSystem",
    "JudgmentUndecided",
    "NoMatchingRule",
    "OutsideFragment",
    "TermClash",
    "UnboundIndex",
    "UndeterminedOutput",
    "VariablePattern",
    "build_atom",
    "check_modes",
    "probability_weights",
    "numbered_reason",
    "rule_from_text",
]
