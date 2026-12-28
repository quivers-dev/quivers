"""Refutations of a goal by a finite model of a deduction's rules.

A *finite model* interprets the terms of a deduction by finitely many
states. Each constructor is a total table on states, so each ground term
has one state, computed from its subterms. Numbers all have one state, and
so do the strings the model does not name. A model comes with a set of
judgment states: a judgment form with one state per argument.

The set contains the state of every derivable item when

1. each structural law holds in the tables, so that equal items have equal
   states;
2. the state of each input is in the set;
3. for each rule and each assignment of states to its variables, if the
   states of the premises are in the set, so is that of the conclusion.

This follows by induction on a derivation: a rule instance assigns to each
variable the state of its term, and the tables respect constructors. A goal
whose state is outside the set thus has no derivation. The argument never
reads how often a rule is used, so it refutes the goal at every budget.

Condition 3 is checked for more assignments than a rule has instances, so
that anything that could stop an instance is ignored: a side condition, a
variable's scope, a depth bound, and a view, whose image is any state. A
part of a rule that the tables do not interpret also stands for any state.
Substitution is such a part, since the state of ``A[t]`` depends on whether
the variable occurs in ``A``. So is the argument of a conclusion that its
slot stores in normal form.

A judgment form may hold one whole item, as the items of a deduction over
its own terms do. Its judgment states are then kept by the item's outermost
constructor, with one state per argument of that constructor. A rule whose
premise or conclusion is a variable alone is read once for each constructor
the variable's term can have, and a structural law is also read as two
rules, since it can rewrite the item as a whole.

`FiniteRefutation` holds the tables, the set and the goal's state, and
`refutation_defect` checks the three conditions from the rules alone.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE
from quivers.qiec._ground_values import (
    Ground,
    ground_application,
    ground_text,
)
from quivers.qiec._models import QiecModel
from quivers.qiec.kinds import IndexBinder, IndexSort, TextSort, UserIndexSort
from quivers.qiec.rules import Item, Judgment, JudgmentDecl, RulePresentation
from quivers.qiec.types import (
    IndexConstructor,
    IndexLiteral,
    IndexTerm,
    IndexVariable,
    index_sort,
)

type Assignment = dict[str, int]
"""A state for each variable."""


class OperationTable(QiecModel):
    """A constructor's operation on states.

    Parameters
    ----------
    sort : str
        The name of the constructor's sort.
    constructor : str
        The constructor.
    results : tuple of int
        The state of each application, by the classes of the arguments in
        lexicographic order, the last argument varying fastest.
    """

    sort: str
    constructor: str
    results: tuple[int, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class FiniteModel(QiecModel):
    """States for the terms of a deduction, with each constructor's operation.

    Parameters
    ----------
    carriers : tuple of tuple of str and tuple of int
        The class of each state of each closed sort, by the sort's name.
        A constructor reads an argument by its class alone.
    strings : tuple of str
        The strings that have a state of their own, numbered in order. Every
        other string has the state after the last of them.
    operations : tuple of OperationTable
        One table per constructor of each sort.
    """

    carriers: tuple[tuple[str, tuple[int, ...]], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    strings: tuple[str, ...] = ()
    operations: tuple[OperationTable, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )

    def size(self, sort: IndexSort) -> int:
        """The number of states of a sort.

        Parameters
        ----------
        sort : IndexSort
            The sort.

        Returns
        -------
        int
            The size of the sort's carrier; one for a sort of numbers.
        """
        if isinstance(sort, UserIndexSort):
            return len(dict(self.carriers)[sort.name])
        return len(self.strings) + 1 if isinstance(sort, TextSort) else 1


class JudgmentForm(QiecModel):
    """A form of judgment state.

    Parameters
    ----------
    name : str
        The name of the judgment form.
    constructor : str or None
        The outermost constructor of the one item the form holds, or None
        for a form read argument by argument.
    """

    name: str
    constructor: str | None = None


class JudgmentState(QiecModel):
    """A form of judgment with a state for each of its arguments.

    Parameters
    ----------
    form : JudgmentForm
        The form.
    arguments : tuple of int
        The states, of the constructor's arguments where the form has one
        and of the judgment's otherwise.
    """

    form: JudgmentForm = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    arguments: tuple[int, ...] = ()


class FiniteRefutation(QiecModel):
    """A finite model of the rules in which a goal does not hold.

    Parameters
    ----------
    model : FiniteModel
        The states and the operations.
    closed : tuple of JudgmentState
        The judgment states that hold: a set that contains the inputs and
        is closed under every rule.
    goal : JudgmentState
        The goal's state, which is outside the set.
    """

    model: FiniteModel = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    closed: tuple[JudgmentState, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    goal: JudgmentState = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class StateVariable(QiecModel):
    """A place that any state of a sort can fill.

    Parameters
    ----------
    name : str
        The variable.
    sort : IndexSort
        Its sort.
    """

    name: str
    sort: IndexSort = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class StateApplication(QiecModel):
    """A constructor applied to patterns over states.

    Parameters
    ----------
    sort : str
        The constructor's sort.
    constructor : str
        The constructor.
    arguments : tuple of StatePattern
        The patterns.
    """

    sort: str
    constructor: str
    arguments: tuple[StatePattern, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )


class StateString(QiecModel):
    """The state of a string.

    Parameters
    ----------
    value : str
        The string.
    """

    value: str


class StateNumber(QiecModel):
    """The one state of every number."""


type StatePattern = StateVariable | StateApplication | StateString | StateNumber
"""A term of a rule or a law, read over states."""


class StateJudgment(QiecModel):
    """A premise or a conclusion read over states.

    Parameters
    ----------
    form : JudgmentForm
        Its form.
    arguments : tuple of StatePattern
        Its arguments.
    """

    form: JudgmentForm = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    arguments: tuple[StatePattern, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )


class StateRule(QiecModel):
    """A rule or a structural law read over states.

    Parameters
    ----------
    name : str
        The rule or law.
    premises : tuple of StateJudgment
        Its premises.
    conclusion : StateJudgment
        Its conclusion.
    """

    name: str
    premises: tuple[StateJudgment, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    conclusion: StateJudgment = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class _Reader:
    """Read index terms as patterns over states."""

    def __init__(self) -> None:
        self._fresh = itertools.count()

    def unknown(self, sort: IndexSort) -> StateVariable:
        """A place no other place shares.

        Parameters
        ----------
        sort : IndexSort
            The place's sort.

        Returns
        -------
        StateVariable
            A variable whose name no source variable has.
        """
        return StateVariable(name=f"?{next(self._fresh)}", sort=sort)

    def pattern(self, term: IndexTerm, sort: IndexSort) -> StatePattern:
        """Read a term at a sort.

        Parameters
        ----------
        term : IndexTerm
            The term.
        sort : IndexSort
            The sort of its position.

        Returns
        -------
        StatePattern
            The pattern. A term that is neither a variable, a literal nor a
            constructor application is a fresh variable.
        """
        if not isinstance(sort, UserIndexSort | TextSort):
            return StateNumber()
        if isinstance(term, IndexVariable):
            return StateVariable(name=term.name, sort=sort)
        if isinstance(term, IndexLiteral):
            if isinstance(sort, TextSort):
                return StateString(value=str(term.value))
            return StateApplication(sort=sort.name, constructor=str(term.value))
        if isinstance(term, IndexConstructor) and isinstance(sort, UserIndexSort):
            return StateApplication(
                sort=sort.name,
                constructor=term.name,
                arguments=tuple(
                    self.pattern(argument, field)
                    for argument, field in zip(
                        term.arguments,
                        sort.argument_sorts(term.name, len(term.arguments)),
                        strict=True,
                    )
                ),
            )
        return self.unknown(sort)


def _item_sort(form: JudgmentDecl) -> UserIndexSort | None:
    """The sort of the one item a judgment form holds.

    Parameters
    ----------
    form : JudgmentDecl
        The form.

    Returns
    -------
    UserIndexSort or None
        The sort, or None for a form that does not hold one term alone.
    """
    if len(form.indices) != 1:
        return None
    (binder,) = form.indices
    if isinstance(binder, IndexBinder) and isinstance(binder.sort, UserIndexSort):
        return binder.sort
    return None


def judgment_sorts(
    presentation: RulePresentation,
) -> dict[JudgmentForm, tuple[IndexSort, ...]]:
    """The sorts of the arguments of each form of judgment state.

    Parameters
    ----------
    presentation : RulePresentation
        The rules.

    Returns
    -------
    dict of JudgmentForm to tuple of IndexSort
        The sorts.
    """
    found: dict[JudgmentForm, tuple[IndexSort, ...]] = {}
    for form in presentation.judgments:
        sort = _item_sort(form)
        if sort is None:
            found[JudgmentForm(name=form.name)] = tuple(
                binder.sort
                for binder in form.indices
                if isinstance(binder, IndexBinder)
            )
        else:
            for name, arity in zip(sort.constructors, sort.arities, strict=True):
                found[JudgmentForm(name=form.name, constructor=name)] = (
                    sort.argument_sorts(name, arity)
                )
    return found


def ground_judgment(
    presentation: RulePresentation, item: Item
) -> tuple[JudgmentForm, tuple[Ground, ...]]:
    """The form of an item's judgment state and the terms it has a state for.

    Parameters
    ----------
    presentation : RulePresentation
        The rules.
    item : Item
        The item.

    Returns
    -------
    tuple of JudgmentForm and tuple of Ground
        The form and the terms.
    """
    form = presentation.judgments_by_id[item.family]
    if _item_sort(form) is None:
        return JudgmentForm(name=form.name), item.arguments
    name, arguments = ground_application(item.arguments[0])
    return JudgmentForm(name=form.name, constructor=name), arguments


def _substitute(pattern: StatePattern, name: str, value: StatePattern) -> StatePattern:
    """Replace a variable of a pattern.

    Parameters
    ----------
    pattern : StatePattern
        The pattern.
    name : str
        The variable.
    value : StatePattern
        What replaces it.

    Returns
    -------
    StatePattern
        The pattern with every occurrence replaced.
    """
    if isinstance(pattern, StateVariable):
        return value if pattern.name == name else pattern
    if isinstance(pattern, StateApplication):
        return pattern.with_(
            arguments=tuple(
                _substitute(part, name, value) for part in pattern.arguments
            )
        )
    return pattern


type _Read = tuple[JudgmentDecl, tuple[StatePattern, ...]]
"""A judgment form with a pattern for each of its indices."""


def _by_constructor(
    name: str,
    judgments: tuple[_Read, ...],
    reader: _Reader,
    spend: Callable[[], None],
) -> Iterator[StateRule]:
    """Read a rule once for each way its bare variables can be headed.

    Parameters
    ----------
    name : str
        The rule.
    judgments : tuple of _Read
        Its premises, then its conclusion.
    reader : _Reader
        The source of fresh variables.
    spend : Callable[[], None]
        Charge one unit of work. The readings are exponentially many in the
        number of bare variables.

    Yields
    ------
    StateRule
        The rule with each judgment that holds one item read by the item's
        outermost constructor.
    """
    spend()
    for form, patterns in judgments:
        sort = _item_sort(form)
        if sort is None or not isinstance(patterns[0], StateVariable):
            continue
        variable = patterns[0].name
        for constructor, arity in zip(sort.constructors, sort.arities, strict=True):
            value = StateApplication(
                sort=sort.name,
                constructor=constructor,
                arguments=tuple(
                    reader.unknown(field)
                    if isinstance(field, UserIndexSort | TextSort)
                    else StateNumber()
                    for field in sort.argument_sorts(constructor, arity)
                ),
            )
            yield from _by_constructor(
                name,
                tuple(
                    (
                        other,
                        tuple(_substitute(part, variable, value) for part in parts),
                    )
                    for other, parts in judgments
                ),
                reader,
                spend,
            )
        return
    read = []
    for form, patterns in judgments:
        if _item_sort(form) is None:
            read.append(
                StateJudgment(form=JudgmentForm(name=form.name), arguments=patterns)
            )
        else:
            (item,) = patterns
            assert isinstance(item, StateApplication)
            read.append(
                StateJudgment(
                    form=JudgmentForm(name=form.name, constructor=item.constructor),
                    arguments=item.arguments,
                )
            )
    yield StateRule(name=name, premises=tuple(read[:-1]), conclusion=read[-1])


def state_rules(
    presentation: RulePresentation, spend: Callable[[], None]
) -> tuple[StateRule, ...]:
    """Read the rules over states, with all that could stop an instance dropped.

    Parameters
    ----------
    presentation : RulePresentation
        The rules and laws.
    spend : Callable[[], None]
        Charge one unit of work; it may raise to stop.

    Returns
    -------
    tuple of StateRule
        The rules. A side condition, a scope and a view are absent, so a
        variable only a view binds occurs in the conclusion alone. When the
        presentation stores some slots in normal form, each argument of a
        conclusion that holds a term is a fresh variable. Each structural
        law is a rule in both directions for each form that holds one item.
    """
    reader = _Reader()
    forms = presentation.judgments_by_id

    def read(judgment: Judgment, stored: bool) -> _Read:
        """Read one judgment.

        Parameters
        ----------
        judgment : Judgment
            A premise or the conclusion.
        stored : bool
            Whether the rule stores the judgment, so that a slot can
            replace its terms by their normal forms.

        Returns
        -------
        _Read
            Its form and arguments.
        """
        form = forms[judgment.family]
        patterns = []
        for term, binder in zip(judgment.arguments, form.indices, strict=True):
            assert isinstance(binder, IndexBinder)
            normalized = stored and bool(presentation.normal_forms)
            patterns.append(
                reader.unknown(binder.sort)
                if normalized and isinstance(binder.sort, UserIndexSort)
                else reader.pattern(term, binder.sort)
            )
        return form, tuple(patterns)

    rules: list[StateRule] = []
    for rule in presentation.rules:
        judgments = (
            *(read(premise.judgment, False) for premise in rule.premises),
            read(rule.conclusion, True),
        )
        rules.extend(_by_constructor(rule.name, judgments, reader, spend))
    for name, lhs, rhs in state_laws(presentation):
        for form in presentation.judgments:
            if _item_sort(form) is not None:
                for source, target in ((lhs, rhs), (rhs, lhs)):
                    rules.extend(
                        _by_constructor(
                            name, ((form, (source,)), (form, (target,))), reader, spend
                        )
                    )
    return tuple(rules)


def state_laws(
    presentation: RulePresentation,
) -> tuple[tuple[str, StatePattern, StatePattern], ...]:
    """Read the structural laws over states.

    Parameters
    ----------
    presentation : RulePresentation
        The rules.

    Returns
    -------
    tuple of tuple of str, StatePattern and StatePattern
        Each law's name and sides.
    """
    reader = _Reader()
    return tuple(
        (
            law.name,
            reader.pattern(law.lhs, _sort(law.lhs)),
            reader.pattern(law.rhs, _sort(law.rhs)),
        )
        for law in presentation.laws.laws
    )


def _sort(term: IndexTerm) -> UserIndexSort:
    """The sort of a side of a law.

    Parameters
    ----------
    term : IndexTerm
        An item term.

    Returns
    -------
    UserIndexSort
        Its sort.

    Raises
    ------
    TypeError
        If the term is of no closed sort, so it is no item term.
    """
    sort = index_sort(term)
    if isinstance(sort, UserIndexSort):
        return sort
    raise TypeError("a side of a structural law is an item term")


def pattern_variables(patterns: Iterable[StatePattern]) -> dict[str, IndexSort]:
    """The variables of patterns, with their sorts.

    Parameters
    ----------
    patterns : Iterable of StatePattern
        The patterns.

    Returns
    -------
    dict of str to IndexSort
        The variables in the order they first occur.
    """
    found: dict[str, IndexSort] = {}
    pending = list(patterns)[::-1]
    while pending:
        pattern = pending.pop()
        if isinstance(pattern, StateVariable):
            found.setdefault(pattern.name, pattern.sort)
        elif isinstance(pattern, StateApplication):
            pending.extend(reversed(pattern.arguments))
    return found


class ModelDefect(ValueError):
    """A certificate's model is not a model of the deduction's terms."""


class _Tables:
    """A model's operations, checked to be total and read in both directions.

    Parameters
    ----------
    model : FiniteModel
        The model.
    sorts : Sequence of UserIndexSort
        The closed sorts of the deduction.
    spend : Callable[[], None]
        Charge one unit of work.

    Raises
    ------
    ModelDefect
        If a sort has no states, or a constructor has no table, more than
        one, or a table that is not total with states of its sort.
    """

    def __init__(
        self,
        model: FiniteModel,
        sorts: Sequence[UserIndexSort],
        spend: Callable[[], None],
    ) -> None:
        self.model = model
        self.spend = spend
        carriers = {name: len(classes) for name, classes in model.carriers}
        if len(carriers) != len(model.carriers) or set(carriers) != {
            sort.name for sort in sorts
        }:
            raise ModelDefect("the model has no one carrier for each sort")
        if len(set(model.strings)) != len(model.strings):
            raise ModelDefect("the model names a string twice")
        tables = {(item.sort, item.constructor): item for item in model.operations}
        expected = {(sort.name, name) for sort in sorts for name in sort.constructors}
        if len(tables) != len(model.operations) or set(tables) != expected:
            raise ModelDefect("the model has no one table for each constructor")
        self.classes = dict(model.carriers)
        self.members: dict[str, dict[int, list[int]]] = {}
        for name, classes in model.carriers:
            members: dict[int, list[int]] = {}
            for state, class_ in enumerate(classes):
                spend()
                members.setdefault(class_, []).append(state)
            if set(members) != set(range(len(members))) or not members:
                raise ModelDefect(f"the classes of {name!r} are not numbered in order")
            self.members[name] = members
        self.fields: dict[tuple[str, str], tuple[IndexSort, ...]] = {}
        self.radices: dict[tuple[str, str], tuple[int, ...]] = {}
        self.results: dict[tuple[str, str], tuple[int, ...]] = {}
        self.preimages: dict[tuple[str, str], dict[int, list[tuple[int, ...]]]] = {}
        for sort in sorts:
            for name, arity in zip(sort.constructors, sort.arities, strict=True):
                key = (sort.name, name)
                fields = sort.argument_sorts(name, arity)
                radices = tuple(
                    len(self.members[field.name])
                    if isinstance(field, UserIndexSort)
                    else model.size(field)
                    for field in fields
                )
                results = tables[key].results
                if len(results) != math.prod(radices):
                    raise ModelDefect(f"the table of {name!r} is not total")
                inverse: dict[int, list[tuple[int, ...]]] = {}
                for arguments, result in zip(
                    itertools.product(*map(range, radices)), results, strict=True
                ):
                    spend()
                    if not 0 <= result < carriers[sort.name]:
                        raise ModelDefect(f"the table of {name!r} leaves its sort")
                    inverse.setdefault(result, []).append(arguments)
                self.fields[key] = fields
                self.radices[key] = radices
                self.results[key] = results
                self.preimages[key] = inverse

    def apply(self, key: tuple[str, str], arguments: Sequence[int]) -> int:
        """The state of a constructor application.

        Parameters
        ----------
        key : tuple of str and str
            The sort and the constructor.
        arguments : Sequence of int
            The states of the arguments.

        Returns
        -------
        int
            The state.
        """
        position = 0
        for radix, field, argument in zip(
            self.radices[key], self.fields[key], arguments, strict=True
        ):
            position = position * radix + (
                self.classes[field.name][argument]
                if isinstance(field, UserIndexSort)
                else argument
            )
        return self.results[key][position]

    def string(self, value: str) -> int:
        """The state of a string.

        Parameters
        ----------
        value : str
            The string.

        Returns
        -------
        int
            Its number among the named strings, or the state of the others.
        """
        strings = self.model.strings
        return strings.index(value) if value in strings else len(strings)

    def ground(self, value: Ground, sort: IndexSort) -> int:
        """The state of a ground term.

        Parameters
        ----------
        value : Ground
            The term.
        sort : IndexSort
            Its sort.

        Returns
        -------
        int
            Its state.

        Raises
        ------
        ModelDefect
            If the term is not a term of the sort.
        """
        if isinstance(sort, TextSort):
            text = ground_text(value)
            if text is None:
                raise ModelDefect(f"{value!r} is no string")
            return self.string(text)
        if not isinstance(sort, UserIndexSort):
            return 0
        name, arguments = ground_application(value)
        return self.apply(
            (sort.name, name),
            [
                self.ground(argument, field)
                for argument, field in zip(
                    arguments, sort.argument_sorts(name, len(arguments)), strict=True
                )
            ],
        )

    def evaluate(self, pattern: StatePattern, assignment: Mapping[str, int]) -> int:
        """The state of a pattern whose variables are assigned.

        Parameters
        ----------
        pattern : StatePattern
            The pattern.
        assignment : Mapping of str to int
            The state of each variable.

        Returns
        -------
        int
            The state.
        """
        if isinstance(pattern, StateVariable):
            return assignment[pattern.name]
        if isinstance(pattern, StateString):
            return self.string(pattern.value)
        if isinstance(pattern, StateNumber):
            return 0
        return self.apply(
            (pattern.sort, pattern.constructor),
            [self.evaluate(argument, assignment) for argument in pattern.arguments],
        )

    def solutions(
        self, pattern: StatePattern, state: int, assignment: Assignment
    ) -> Iterator[Assignment]:
        """The assignments under which a pattern has a state.

        Parameters
        ----------
        pattern : StatePattern
            The pattern.
        state : int
            The state.
        assignment : dict of str to int
            The variables assigned so far.

        Yields
        ------
        dict of str to int
            Each extension to the pattern's variables that gives the state.
        """
        self.spend()
        if isinstance(pattern, StateVariable):
            known = assignment.get(pattern.name)
            if known is None:
                yield {**assignment, pattern.name: state}
            elif known == state:
                yield assignment
        elif isinstance(pattern, StateApplication):
            key = (pattern.sort, pattern.constructor)
            for classes in self.preimages[key].get(state, ()):
                for arguments in itertools.product(
                    *(
                        self.members[field.name][class_]
                        if isinstance(field, UserIndexSort)
                        else (class_,)
                        for field, class_ in zip(self.fields[key], classes, strict=True)
                    )
                ):
                    yield from self.all_solutions(
                        pattern.arguments, arguments, assignment
                    )
        elif self.evaluate(pattern, assignment) == state:
            yield assignment

    def all_solutions(
        self,
        patterns: Sequence[StatePattern],
        states: Sequence[int],
        assignment: Assignment,
    ) -> Iterator[Assignment]:
        """The assignments under which each pattern has its state.

        Parameters
        ----------
        patterns : Sequence of StatePattern
            The patterns.
        states : Sequence of int
            One state per pattern.
        assignment : dict of str to int
            The variables assigned so far.

        Yields
        ------
        dict of str to int
            Each extension to the patterns' variables that gives the states.
        """
        if not patterns:
            yield assignment
            return
        for extended in self.solutions(patterns[0], states[0], assignment):
            yield from self.all_solutions(patterns[1:], states[1:], extended)

    def assignments(self, variables: Mapping[str, IndexSort]) -> Iterator[Assignment]:
        """Every assignment of states to variables.

        Parameters
        ----------
        variables : Mapping of str to IndexSort
            The variables with their sorts.

        Yields
        ------
        dict of str to int
            Each assignment.
        """
        names = tuple(variables)
        for states in itertools.product(
            *(range(self.model.size(sort)) for sort in variables.values())
        ):
            self.spend()
            yield dict(zip(names, states, strict=True))


def _open_rule(
    tables: _Tables,
    rule: StateRule,
    closed: Mapping[JudgmentForm, Sequence[tuple[int, ...]]],
) -> tuple[int, ...] | None:
    """A conclusion a rule gives that a set of judgment states lacks.

    The premises are joined one at a time as relations between states. Each
    relation keeps the variables that a later premise or the conclusion
    reads, and holds each of its rows once.

    Parameters
    ----------
    tables : _Tables
        The model's operations.
    rule : StateRule
        The rule.
    closed : Mapping of JudgmentForm to Sequence of tuple of int
        The set, by form.

    Returns
    -------
    tuple of int or None
        The states of such a conclusion, or None when the set is closed
        under the rule.
    """
    arguments = rule.conclusion.arguments
    reads = [set(pattern_variables(premise.arguments)) for premise in rule.premises]
    names: tuple[str, ...] = ()
    rows: set[tuple[int, ...]] = {()}
    for position, premise in enumerate(rule.premises):
        later = set(pattern_variables(arguments)).union(*reads[position + 1 :])
        shared = tuple(name for name in names if name in reads[position])
        added = tuple(sorted(reads[position] & later - set(names)))
        matches: dict[tuple[int, ...], set[tuple[int, ...]]] = {}
        for states in closed.get(premise.form, ()):
            for found in tables.all_solutions(premise.arguments, states, {}):
                matches.setdefault(tuple(found[name] for name in shared), set()).add(
                    tuple(found[name] for name in added)
                )
        kept = tuple(name for name in names if name in later)
        joined: set[tuple[int, ...]] = set()
        for row in rows:
            values = dict(zip(names, row, strict=True))
            prefix = tuple(values[name] for name in kept)
            for extra in matches.get(tuple(values[name] for name in shared), ()):
                tables.spend()
                joined.add((*prefix, *extra))
        names, rows = (*kept, *added), joined
    free = {
        name: sort
        for name, sort in pattern_variables(arguments).items()
        if name not in names
    }
    held = set(closed.get(rule.conclusion.form, ()))
    for row in rows:
        values = dict(zip(names, row, strict=True))
        for rest in tables.assignments(free):
            assignment = values | rest
            conclusion = tuple(
                tables.evaluate(pattern, assignment) for pattern in arguments
            )
            if conclusion not in held:
                return conclusion
    return None


def refutation_defect(
    presentation: RulePresentation,
    inputs: Iterable[Item],
    goal: Item,
    refutation: FiniteRefutation,
    spend: Callable[[], None],
) -> str | None:
    """Say why a certificate does not refute a goal.

    The check reads the rules, the structural laws, the inputs and the
    certificate, and nothing about how the certificate was found.

    Parameters
    ----------
    presentation : RulePresentation
        The rules and laws.
    inputs : Iterable of Item
        Every input of the query.
    goal : Item
        The goal.
    refutation : FiniteRefutation
        The certificate.
    spend : Callable[[], None]
        Charge one unit of work; it may raise to stop the check.

    Returns
    -------
    str or None
        None when the certificate proves that the goal has no derivation
        from the inputs, and otherwise the first condition that fails.
    """
    sorts = judgment_sorts(presentation)
    try:
        tables = _Tables(refutation.model, presentation.index_sorts, spend)

        def state(item: Item) -> JudgmentState:
            """The state of an item.

            Parameters
            ----------
            item : Item
                The item.

            Returns
            -------
            JudgmentState
                Its form and the states of its arguments.
            """
            form, terms = ground_judgment(presentation, item)
            return JudgmentState(
                form=form,
                arguments=tuple(
                    tables.ground(term, sort)
                    for term, sort in zip(terms, sorts[form], strict=True)
                ),
            )

        for name, lhs, rhs in state_laws(presentation):
            for assignment in tables.assignments(pattern_variables((lhs, rhs))):
                if tables.evaluate(lhs, assignment) != tables.evaluate(rhs, assignment):
                    return f"the model does not satisfy the law {name!r}"
        closed: dict[JudgmentForm, list[tuple[int, ...]]] = {}
        for member in refutation.closed:
            if member.form not in sorts or not (
                len(member.arguments) == len(sorts[member.form])
                and all(
                    0 <= argument < refutation.model.size(sort)
                    for argument, sort in zip(
                        member.arguments, sorts[member.form], strict=True
                    )
                )
            ):
                return "the set holds a value that is no judgment state"
            closed.setdefault(member.form, []).append(member.arguments)
        for item in inputs:
            found = state(item)
            if found.arguments not in closed.get(found.form, ()):
                return "the set lacks the state of an input"
        reached = state(goal)
        if reached != refutation.goal:
            return "the certificate states another goal"
        if reached.arguments in closed.get(reached.form, ()):
            return "the set holds the goal's state"
        for rule in state_rules(presentation, spend):
            if _open_rule(tables, rule, closed) is not None:
                return f"the set is not closed under the rule {rule.name!r}"
    except ModelDefect as error:
        return str(error)
    return None


__all__ = [
    "FiniteModel",
    "FiniteRefutation",
    "JudgmentForm",
    "JudgmentState",
    "ModelDefect",
    "OperationTable",
    "refutation_defect",
]
