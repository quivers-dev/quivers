"""Search for a finite model that refutes a goal.

The candidate models read a term in one of two ways.

- By its *leaves*: the set of the strings and of the constructors without
  terms below them that occur in the term. A constructor application has
  the union of its arguments' leaves. A copy of a term has the leaves of the
  term, so a rule that copies terms adds no states.
- By its *head*: the outermost constructor with the leaves of each of its
  arguments. This refutes a goal whose shape no rule concludes.

Each reading names some leaves and takes all others together. The number of
states is exponential in the number of named leaves, so a reading by leaves
first names those of the goal alone, and then all that the query and the
rules mention, while a reading by head names those of the goal. Structural
laws are imposed by merging states: the two sides of each law under each
assignment of states, then, until nothing changes, the applications of a
constructor to merged arguments.

The set of judgment states that hold is the least one that contains the
inputs and is closed under the rules. It is computed forward, one judgment
state at a time. A reading whose set lacks the goal's state gives a
`quivers.qiec.finite_refutation.FiniteRefutation`, which
`refutation_defect` checks before a query answers with it.
"""

from __future__ import annotations

import itertools
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Literal

from quivers.qiec._ground_values import Ground, ground_application, ground_text
from quivers.qiec.finite_refutation import (
    FiniteModel,
    FiniteRefutation,
    JudgmentForm,
    JudgmentState,
    OperationTable,
    StateApplication,
    StateNumber,
    StatePattern,
    StateRule,
    StateString,
    StateVariable,
    ground_judgment,
    judgment_sorts,
    pattern_variables,
    state_laws,
    state_rules,
)
from quivers.qiec.kinds import IndexSort, TextSort, UserIndexSort
from quivers.qiec.rules import Item, RulePresentation

type Leaf = tuple[Literal["string", "constructor", "other"], str]
"""A string, a constructor with no term below it, or any leaf not named."""

type Leaves = frozenset[Leaf]
"""The leaves of a term."""

type Reading = Literal["leaves", "head"]
"""What a state keeps of a term."""

type TermState = tuple[str, tuple[Leaves, ...]] | Leaves
"""A term read by its head or by its leaves."""

OTHER: Leaf = ("other", "")
"""The leaf that stands for every leaf a reading does not name."""


def _ground_leaves(value: Ground, sort: IndexSort) -> Leaves:
    """The leaves of a ground term.

    Parameters
    ----------
    value : Ground
        The term.
    sort : IndexSort
        Its sort.

    Returns
    -------
    frozenset of Leaf
        Its leaves; none for a number.
    """
    if isinstance(sort, TextSort):
        return frozenset({("string", ground_text(value) or "")})
    if not isinstance(sort, UserIndexSort):
        return frozenset()
    name, arguments = ground_application(value)
    below = [
        _ground_leaves(argument, field)
        for argument, field in zip(
            arguments, sort.argument_sorts(name, len(arguments)), strict=True
        )
        if isinstance(field, UserIndexSort | TextSort)
    ]
    return frozenset().union(*below) if below else frozenset({("constructor", name)})


def _pattern_leaves(patterns: Iterable[StatePattern]) -> Leaves:
    """The leaves that patterns write.

    Parameters
    ----------
    patterns : Iterable of StatePattern
        The patterns.

    Returns
    -------
    frozenset of Leaf
        Their strings and their constructors with no term below them.
    """
    found: set[Leaf] = set()
    pending = list(patterns)
    while pending:
        pattern = pending.pop()
        if isinstance(pattern, StateString):
            found.add(("string", pattern.value))
        elif isinstance(pattern, StateApplication):
            below = [
                part for part in pattern.arguments if not isinstance(part, StateNumber)
            ]
            pending.extend(below)
            if not below:
                found.add(("constructor", pattern.constructor))
    return frozenset(found)


class _Classes:
    """Disjoint classes of numbered states.

    Parameters
    ----------
    count : int
        The number of states, each its own class at first.
    """

    def __init__(self, count: int) -> None:
        self.parents = list(range(count))

    def find(self, state: int) -> int:
        """The representative of a state's class.

        Parameters
        ----------
        state : int
            The state.

        Returns
        -------
        int
            The representative.
        """
        while self.parents[state] != state:
            self.parents[state] = self.parents[self.parents[state]]
            state = self.parents[state]
        return state

    def merge(self, first: int, second: int) -> bool:
        """Join the classes of two states.

        Parameters
        ----------
        first, second : int
            The states.

        Returns
        -------
        bool
            Whether they were in different classes.
        """
        first, second = self.find(first), self.find(second)
        self.parents[max(first, second)] = min(first, second)
        return first != second


class _SortModel:
    """The states of one closed sort under a reading, and its operations.

    Parameters
    ----------
    sort : UserIndexSort
        The sort.
    reading : Reading
        What a state keeps.
    named : frozenset of Leaf
        The leaves the reading names.
    strings : tuple of str
        The strings with a state of their own.
    spend : Callable[[], None]
        Charge one unit of work.
    """

    def __init__(
        self,
        sort: UserIndexSort,
        reading: Reading,
        named: Leaves,
        strings: tuple[str, ...],
        spend: Callable[[], None],
    ) -> None:
        self.sort = sort
        self.reading = reading
        self.named = named
        self.spend = spend
        texts: list[Leaves] = [frozenset({("string", value)}) for value in strings]
        self.texts: list[Leaves] = [*texts, frozenset({OTHER})]
        self.fields = {
            name: sort.argument_sorts(name, arity)
            for name, arity in zip(sort.constructors, sort.arities, strict=True)
        }
        contents = self._contents()
        order = {leaves: index for index, leaves in enumerate(contents)}
        self.states: list[TermState] = (
            list(contents)
            if reading == "leaves"
            else [
                (name, arguments)
                for name, fields in self.fields.items()
                for arguments in itertools.product(
                    *(self._column(field, contents) for field in fields)
                )
            ]
        )
        number = {state: index for index, state in enumerate(self.states)}
        self.classes = [order[self._leaves(state)] for state in self.states]
        self.tables: dict[str, list[int]] = {}
        for name, fields in self.fields.items():
            results: list[int] = []
            for arguments in itertools.product(
                *(self._column(field, contents) for field in fields)
            ):
                spend()
                results.append(number[self._state(name, arguments)])
            self.tables[name] = results

    def _column(self, field: IndexSort, terms: Sequence[Leaves]) -> Sequence[Leaves]:
        """The leaves of each class of a constructor's field.

        Parameters
        ----------
        field : IndexSort
            The field's sort.
        terms : Sequence of Leaves
            The leaves of each class of this sort.

        Returns
        -------
        Sequence of Leaves
            One entry per class; a number has one without leaves.
        """
        if isinstance(field, UserIndexSort):
            return terms
        return self.texts if isinstance(field, TextSort) else (frozenset(),)

    def _union(self, name: str, arguments: Sequence[Leaves]) -> Leaves:
        """The leaves of a constructor application.

        Parameters
        ----------
        name : str
            The constructor.
        arguments : Sequence of Leaves
            The leaves of its arguments.

        Returns
        -------
        frozenset of Leaf
            Their union, or the constructor when no argument is a term or a
            string.
        """
        if any(isinstance(f, UserIndexSort | TextSort) for f in self.fields[name]):
            return frozenset().union(*arguments)
        leaf: Leaf = ("constructor", name)
        return frozenset({leaf if leaf in self.named else OTHER})

    def _state(self, name: str, arguments: tuple[Leaves, ...]) -> TermState:
        """The state of a constructor application.

        Parameters
        ----------
        name : str
            The constructor.
        arguments : tuple of Leaves
            The leaves of its arguments.

        Returns
        -------
        TermState
            What the reading keeps of it.
        """
        if self.reading == "leaves":
            return self._union(name, arguments)
        return (name, arguments)

    def _leaves(self, state: TermState) -> Leaves:
        """The leaves of a state.

        Parameters
        ----------
        state : TermState
            The state.

        Returns
        -------
        frozenset of Leaf
            Its leaves.
        """
        return self._union(*state) if isinstance(state, tuple) else state

    def _contents(self) -> list[Leaves]:
        """The sets of leaves that terms of the sort have.

        Returns
        -------
        list of Leaves
            Each set once, in the order found.
        """
        found: dict[Leaves, None] = {}
        grown = True
        while grown:
            size = len(found)
            known = list(found)
            for name, fields in self.fields.items():
                for arguments in itertools.product(
                    *(self._column(field, known) for field in fields)
                ):
                    self.spend()
                    found[self._union(name, arguments)] = None
            grown = len(found) > size
        return list(found)


def _pattern_sort(pattern: StatePattern) -> str:
    """The closed sort of a side of a law.

    Parameters
    ----------
    pattern : StatePattern
        The side.

    Returns
    -------
    str
        The sort's name.

    Raises
    ------
    TypeError
        If the side is of no closed sort.
    """
    if isinstance(pattern, StateApplication):
        return pattern.sort
    if isinstance(pattern, StateVariable) and isinstance(pattern.sort, UserIndexSort):
        return pattern.sort.name
    raise TypeError("a side of a structural law is an item term")


class _Algebra:
    """A model's operations on states.

    Parameters
    ----------
    model : FiniteModel
        The model.
    sorts : Sequence of UserIndexSort
        The closed sorts.
    """

    def __init__(self, model: FiniteModel, sorts: Sequence[UserIndexSort]) -> None:
        self.model = model
        self.classes = dict(model.carriers)
        self.results = {
            (table.sort, table.constructor): table.results for table in model.operations
        }
        self.fields = {
            (sort.name, name): sort.argument_sorts(name, arity)
            for sort in sorts
            for name, arity in zip(sort.constructors, sort.arities, strict=True)
        }
        self.radices = {
            key: tuple(
                max(self.classes[field.name]) + 1
                if isinstance(field, UserIndexSort)
                else model.size(field)
                for field in fields
            )
            for key, fields in self.fields.items()
        }

    def rows(self, key: tuple[str, str]) -> Iterator[tuple[tuple[int, ...], int]]:
        """Each application of a constructor.

        Parameters
        ----------
        key : tuple of str and str
            The sort and the constructor.

        Yields
        ------
        tuple of tuple of int, and int
            The class of each argument, and the result.
        """
        yield from zip(
            itertools.product(*map(range, self.radices[key])),
            self.results[key],
            strict=True,
        )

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
            class_ = (
                self.classes[field.name][argument]
                if isinstance(field, UserIndexSort)
                else argument
            )
            position = position * radix + class_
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
            Its own state, or the state of the strings the model does not name.
        """
        strings = self.model.strings
        return strings.index(value) if value in strings else len(strings)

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
        if isinstance(pattern, StateNumber):
            return 0
        if isinstance(pattern, StateString):
            return self.string(pattern.value)
        return self.apply(
            (pattern.sort, pattern.constructor),
            [self.evaluate(argument, assignment) for argument in pattern.arguments],
        )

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
            The state.
        """
        if isinstance(sort, TextSort):
            return self.string(ground_text(value) or "")
        if not isinstance(sort, UserIndexSort):
            return 0
        name, arguments = ground_application(value)
        key = (sort.name, name)
        return self.apply(
            key,
            [
                self.ground(argument, field)
                for argument, field in zip(arguments, self.fields[key], strict=True)
            ],
        )


def _free_model(
    presentation: RulePresentation,
    reading: Reading,
    named: Leaves,
    spend: Callable[[], None],
) -> FiniteModel:
    """The model of a reading, before the structural laws are imposed.

    Parameters
    ----------
    presentation : RulePresentation
        The rules.
    reading : Reading
        What a state keeps of a term.
    named : frozenset of Leaf
        The leaves the reading names.
    spend : Callable[[], None]
        Charge one unit of work.

    Returns
    -------
    FiniteModel
        The model.
    """
    strings = tuple(sorted(value for kind, value in named if kind == "string"))
    sorts = [
        _SortModel(sort, reading, named, strings, spend)
        for sort in presentation.index_sorts
    ]
    return FiniteModel(
        carriers=tuple((item.sort.name, tuple(item.classes)) for item in sorts),
        strings=strings,
        operations=tuple(
            OperationTable(
                sort=item.sort.name, constructor=name, results=tuple(results)
            )
            for item in sorts
            for name, results in item.tables.items()
        ),
    )


def _quotient(
    presentation: RulePresentation, model: FiniteModel, spend: Callable[[], None]
) -> FiniteModel:
    """Merge the states that the structural laws identify.

    Parameters
    ----------
    presentation : RulePresentation
        The rules and laws.
    model : FiniteModel
        A model that need not satisfy the laws.
    spend : Callable[[], None]
        Charge one unit of work.

    Returns
    -------
    FiniteModel
        The quotient of the model by the least congruence that contains each
        law under each assignment.
    """
    laws = state_laws(presentation)
    if not laws:
        return model
    algebra = _Algebra(model, presentation.index_sorts)
    states = {name: _Classes(len(classes)) for name, classes in model.carriers}
    columns = {name: _Classes(max(classes) + 1) for name, classes in model.carriers}
    for _, lhs, rhs in laws:
        sort = _pattern_sort(lhs)
        variables = pattern_variables((lhs, rhs))
        for assigned in itertools.product(
            *(range(model.size(field)) for field in variables.values())
        ):
            spend()
            assignment = dict(zip(variables, assigned, strict=True))
            states[sort].merge(
                algebra.evaluate(lhs, assignment), algebra.evaluate(rhs, assignment)
            )

    def image(key: tuple[str, str], arguments: tuple[int, ...]) -> tuple[int, ...]:
        """The merged classes of a constructor's arguments.

        Parameters
        ----------
        key : tuple of str and str
            The sort and the constructor.
        arguments : tuple of int
            The classes before merging.

        Returns
        -------
        tuple of int
            The representative of each.
        """
        return tuple(
            columns[field.name].find(argument)
            if isinstance(field, UserIndexSort)
            else argument
            for field, argument in zip(algebra.fields[key], arguments, strict=True)
        )

    merged = True
    while merged:
        merged = False
        for name, classes in model.carriers:
            for state, class_ in enumerate(classes):
                spend()
                root = classes[states[name].find(state)]
                merged = columns[name].merge(root, class_) or merged
        for key in algebra.fields:
            images: dict[tuple[int, ...], int] = {}
            for arguments, result in algebra.rows(key):
                spend()
                first = images.setdefault(image(key, arguments), result)
                merged = states[key[0]].merge(first, result) or merged

    def numbered(classes: _Classes) -> dict[int, int]:
        """Number the representatives of classes in order.

        Parameters
        ----------
        classes : _Classes
            The classes.

        Returns
        -------
        dict of int to int
            The number of each representative.
        """
        roots = [
            state
            for state in range(len(classes.parents))
            if classes.find(state) == state
        ]
        return {state: number for number, state in enumerate(roots)}

    state_numbers = {name: numbered(classes) for name, classes in states.items()}
    column_numbers = {name: numbered(classes) for name, classes in columns.items()}
    return FiniteModel(
        carriers=tuple(
            (
                name,
                tuple(
                    column_numbers[name][columns[name].find(classes[state])]
                    for state in state_numbers[name]
                ),
            )
            for name, classes in model.carriers
        ),
        strings=model.strings,
        operations=tuple(
            OperationTable(
                sort=key[0],
                constructor=key[1],
                results=tuple(
                    state_numbers[key[0]][states[key[0]].find(result)]
                    for arguments, result in algebra.rows(key)
                    if image(key, arguments) == arguments
                ),
            )
            for key in algebra.fields
        ),
    )


class _Forward:
    """The least set of judgment states closed under the rules.

    Parameters
    ----------
    rules : Sequence of StateRule
        The rules over states.
    model : FiniteModel
        The model.
    sorts : Sequence of UserIndexSort
        The closed sorts.
    spend : Callable[[], None]
        Charge one unit of work.
    """

    def __init__(
        self,
        rules: Sequence[StateRule],
        model: FiniteModel,
        sorts: Sequence[UserIndexSort],
        spend: Callable[[], None],
    ) -> None:
        self.model = model
        self.spend = spend
        self.algebra = _Algebra(model, sorts)
        self.members: dict[str, dict[int, list[int]]] = {}
        for name, classes in model.carriers:
            members = self.members.setdefault(name, {})
            for state, class_ in enumerate(classes):
                members.setdefault(class_, []).append(state)
        self.inverse: dict[tuple[str, str], dict[int, list[tuple[int, ...]]]] = {}
        for key in self.algebra.fields:
            inverse: dict[int, list[tuple[int, ...]]] = {}
            for arguments, result in self.algebra.rows(key):
                spend()
                inverse.setdefault(result, []).append(arguments)
            self.inverse[key] = inverse
        self.rules = rules
        self.uses: dict[JudgmentForm, list[tuple[int, int]]] = {}
        for number, rule in enumerate(rules):
            for position, premise in enumerate(rule.premises):
                self.uses.setdefault(premise.form, []).append((number, position))
        self.needed = {
            (number, position): self._needed(rule, position)
            for number, rule in enumerate(rules)
            for position in range(len(rule.premises))
        }
        self.held: dict[JudgmentState, None] = {}
        self.pending: deque[JudgmentState] = deque()
        self.matched: dict[tuple[int, int], dict[tuple[int, ...], None]] = {}
        self.indexes: dict[
            tuple[int, int, tuple[str, ...]],
            dict[tuple[int, ...], list[tuple[int, ...]]],
        ] = {}

    def _needed(self, rule: StateRule, position: int) -> tuple[str, ...]:
        """The variables of a premise that the rest of its rule reads.

        Parameters
        ----------
        rule : StateRule
            The rule.
        position : int
            The premise.

        Returns
        -------
        tuple of str
            The variables, in the order the premise writes them.
        """
        rest = [
            pattern
            for other, premise in enumerate(rule.premises)
            if other != position
            for pattern in premise.arguments
        ]
        read = pattern_variables((*rest, *rule.conclusion.arguments))
        return tuple(
            name
            for name in pattern_variables(rule.premises[position].arguments)
            if name in read
        )

    def add(self, state: JudgmentState) -> None:
        """Hold a judgment state.

        Parameters
        ----------
        state : JudgmentState
            The state.
        """
        if state not in self.held:
            self.held[state] = None
            self.pending.append(state)

    def _match(
        self,
        obligations: tuple[tuple[StatePattern, int], ...],
        assignment: Mapping[str, int],
    ) -> Iterator[Mapping[str, int]]:
        """The assignments that give patterns their states.

        Parameters
        ----------
        obligations : tuple of tuple of StatePattern and int
            Each pattern with its state.
        assignment : Mapping of str to int
            The variables assigned so far.

        Yields
        ------
        Mapping of str to int
            Each extension.
        """
        self.spend()
        if not obligations:
            yield assignment
            return
        (pattern, state), rest = obligations[0], obligations[1:]
        if isinstance(pattern, StateVariable):
            if assignment.get(pattern.name, state) == state:
                yield from self._match(rest, {**assignment, pattern.name: state})
        elif isinstance(pattern, StateApplication):
            key = (pattern.sort, pattern.constructor)
            for classes in self.inverse[key].get(state, ()):
                for arguments in itertools.product(
                    *(
                        self.members[field.name][class_]
                        if isinstance(field, UserIndexSort)
                        else (class_,)
                        for field, class_ in zip(
                            self.algebra.fields[key], classes, strict=True
                        )
                    )
                ):
                    yield from self._match(
                        (*zip(pattern.arguments, arguments, strict=True), *rest),
                        assignment,
                    )
        elif self.algebra.evaluate(pattern, assignment) == state:
            yield from self._match(rest, assignment)

    def _conclude(self, rule: StateRule, assignment: Mapping[str, int]) -> None:
        """Hold a rule's conclusions under an assignment to its premises.

        Parameters
        ----------
        rule : StateRule
            The rule.
        assignment : Mapping of str to int
            The variables its premises bind and its conclusion reads.
        """
        patterns = rule.conclusion.arguments
        free = {
            name: sort
            for name, sort in pattern_variables(patterns).items()
            if name not in assignment
        }
        for states in itertools.product(
            *(range(self.model.size(sort)) for sort in free.values())
        ):
            self.spend()
            extended = {**assignment, **dict(zip(free, states, strict=True))}
            self.add(
                JudgmentState(
                    form=rule.conclusion.form,
                    arguments=tuple(
                        self.algebra.evaluate(pattern, extended) for pattern in patterns
                    ),
                )
            )

    def _extend(
        self,
        number: int,
        positions: tuple[int, ...],
        assignment: Mapping[str, int],
    ) -> None:
        """Fill a rule's remaining premises from the matches so far.

        Parameters
        ----------
        number : int
            The rule's position.
        positions : tuple of int
            The premises to fill.
        assignment : Mapping of str to int
            The variables the filled premises bind.
        """
        if not positions:
            self._conclude(self.rules[number], assignment)
            return
        position = max(
            positions,
            key=lambda place: sum(
                name in assignment for name in self.needed[(number, place)]
            ),
        )
        rest = tuple(place for place in positions if place != position)
        needed = self.needed[(number, position)]
        shared = tuple(name for name in needed if name in assignment)
        key = (number, position, shared)
        if key not in self.indexes:
            self.indexes[key] = {}
            for row in self.matched.get((number, position), ()):
                self._index(key, needed, row)
        values = tuple(assignment[name] for name in shared)
        for row in tuple(self.indexes[key].get(values, ())):
            self.spend()
            self._extend(
                number, rest, {**assignment, **dict(zip(needed, row, strict=True))}
            )

    def _index(
        self,
        key: tuple[int, int, tuple[str, ...]],
        needed: tuple[str, ...],
        row: tuple[int, ...],
    ) -> None:
        """Enter a premise's match in one of its indexes.

        Parameters
        ----------
        key : tuple of int, int and tuple of str
            The rule, the premise and the variables the index reads.
        needed : tuple of str
            The variables of the match.
        row : tuple of int
            Their states.
        """
        values = dict(zip(needed, row, strict=True))
        self.indexes[key].setdefault(tuple(values[name] for name in key[2]), []).append(
            row
        )

    def close(self) -> None:
        """Apply the rules until no judgment state is new."""
        for rule in self.rules:
            if not rule.premises:
                self._conclude(rule, {})
        while self.pending:
            state = self.pending.popleft()
            for place in self.uses.get(state.form, ()):
                number, position = place
                rule = self.rules[number]
                needed = self.needed[place]
                matched = self.matched.setdefault(place, {})
                others = tuple(
                    other for other in range(len(rule.premises)) if other != position
                )
                for found in self._match(
                    tuple(
                        zip(
                            rule.premises[position].arguments,
                            state.arguments,
                            strict=True,
                        )
                    ),
                    {},
                ):
                    row = tuple(found[name] for name in needed)
                    if row in matched:
                        continue
                    matched[row] = None
                    for key in self.indexes:
                        if key[:2] == place:
                            self._index(key, needed, row)
                    self._extend(number, others, dict(zip(needed, row, strict=True)))


def find_refutation(
    presentation: RulePresentation,
    inputs: Sequence[Item],
    goal: Item,
    spend: Callable[[], None],
) -> FiniteRefutation | None:
    """Look for a finite model that refutes a goal at every budget.

    Parameters
    ----------
    presentation : RulePresentation
        The rules and structural laws.
    inputs : Sequence of Item
        Every input of the query.
    goal : Item
        The goal.
    spend : Callable[[], None]
        Charge one unit of work; it may raise to stop the search.

    Returns
    -------
    FiniteRefutation or None
        A certificate, which refutes the goal once `refutation_defect`
        accepts it, or None when no reading refutes the goal, which does not
        mean that it is derivable.
    """
    sorts = judgment_sorts(presentation)
    rules = state_rules(presentation, spend)

    def leaves(items: Iterable[Item]) -> Leaves:
        """The leaves of items' arguments.

        Parameters
        ----------
        items : Iterable of Item
            The items.

        Returns
        -------
        frozenset of Leaf
            Their leaves.
        """
        read = (ground_judgment(presentation, item) for item in items)
        return frozenset().union(
            *(
                _ground_leaves(term, sort)
                for form, terms in read
                for term, sort in zip(terms, sorts[form], strict=True)
            )
        )

    written = _pattern_leaves(
        (
            *(
                pattern
                for rule in rules
                for judgment in (*rule.premises, rule.conclusion)
                for pattern in judgment.arguments
            ),
            *(side for _, *sides in state_laws(presentation) for side in sides),
        )
    )
    asked = leaves((goal,))
    attempts: dict[tuple[Reading, Leaves], None] = {
        ("leaves", asked): None,
        ("head", asked): None,
        ("leaves", asked | leaves(inputs) | written): None,
    }
    for reading, named in attempts:
        model = _quotient(
            presentation, _free_model(presentation, reading, named, spend), spend
        )
        algebra = _Algebra(model, presentation.index_sorts)

        def state(item: Item) -> JudgmentState:
            """The state of an item in this reading.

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
                    algebra.ground(term, sort)
                    for term, sort in zip(terms, sorts[form], strict=True)
                ),
            )

        closure = _Forward(rules, model, presentation.index_sorts, spend)
        for item in inputs:
            closure.add(state(item))
        closure.close()
        if state(goal) in closure.held:
            continue
        return FiniteRefutation(
            model=model, closed=tuple(closure.held), goal=state(goal)
        )
    return None


__all__ = ["find_refutation"]
