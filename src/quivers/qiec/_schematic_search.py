"""Forward search over items with metavariables, for schematic rules.

A rule variable that occurs in the conclusion and in no premise is
schematic: the rule stands for its instances at every value of the
variable, so the items it concludes stand for all their ground instances.
The search here is forward hyperresolution over such items. A rule fires
on admitted items by most general unification of each premise pattern
with an item, standardized apart and with the occurs check; its
conclusion is the conclusion pattern under the unifier; and an item is new
when no admitted item is a variant of it, that is, equal to it up to a
renaming of metavariables. The agenda is first in, first out.

The lifting lemma for hyperresolution makes the closure complete: every
ground item the rules derive from the inputs is an instance of an admitted
item. A goal is therefore proved when an admitted item has it as an
instance, and refuted when the closure is exhausted without one. The proof
of a ground goal is rebuilt from the derivation of the item it is an
instance of: each inference is instantiated top down by the substitution
the goal fixes, and every metavariable the goal leaves open is set to the
least ground term of its sort. The result is a ground proof whose
inferences are instances of the rules, which the certificate checker
replays.

Under structural laws a metavariable has a sort that no law rewrites and
that contains no position a law rewrites (the checker refuses any other).
Matching modulo the laws then separates: the part of a pattern of sorts
the laws touch is matched against the members of the item's class, as for
ground items, and each subterm of an untouched sort, where every
metavariable lies, is unified syntactically. Because the laws commute with
substitution for such metavariables, the class of an instance is the
instance of the class, and this is a complete set of unifiers modulo the
laws.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import cast

from quivers.qiec._boolean_chart import BooleanInference
from quivers.qiec._deduction_terms import TERM_FORM, DeductionTerms
from quivers.qiec.identifiers import FamilyId
from quivers.qiec.rules import (
    Binding,
    Ground,
    Item,
    Rule,
    RulePresentation,
    evaluate_index,
    ground_literal,
    match_index,
    schematic_variables,
)
from quivers.qiec.structural_laws import (
    ITEM_ROOT,
    Hole,
    StructuralQuotient,
    Term,
    TermPattern,
)
from quivers.qiec.types import (
    INT,
    IndexConstructor,
    IndexLiteral,
    IndexProduct,
    IndexSum,
    IndexTerm,
    IndexVariable,
    TypeExpr,
    render_static,
)
from quivers.stochastic.indexed import side_condition_holds

META = "?"
"""The head of a metavariable occurrence, which is no identifier."""


def metavariable(number: int) -> Ground:
    """A metavariable occurrence.

    Parameters
    ----------
    number : int
        The metavariable.

    Returns
    -------
    Ground
        The term ``(META, number)``, whose head no constructor has.
    """
    return (META, number)


def meta_number(term: Ground) -> int | None:
    """The metavariable a term is, if it is one.

    Parameters
    ----------
    term : Ground
        A term.

    Returns
    -------
    int or None
        Its number, or ``None`` when the term is not a metavariable.
    """
    if isinstance(term, tuple) and len(term) == 2 and term[0] == META:
        number = term[1]
        assert isinstance(number, int)
        return number
    return None


def metavariables(term: Ground) -> Iterator[int]:
    """The metavariables of a term, in first-occurrence order, with repeats.

    Parameters
    ----------
    term : Ground
        A term.

    Yields
    ------
    int
        Each metavariable occurrence's number.
    """
    pending: list[Ground] = [term]
    while pending:
        current = pending.pop()
        number = meta_number(current)
        if number is not None:
            yield number
        elif isinstance(current, tuple):
            pending.extend(reversed(current[1:]))


def is_ground(term: Ground) -> bool:
    """Whether a term has no metavariable.

    Parameters
    ----------
    term : Ground
        A term.

    Returns
    -------
    bool
        True when no subterm is a metavariable.
    """
    return next(metavariables(term), None) is None


def rename(term: Ground, mapping: Callable[[int], int]) -> Ground:
    """Rename the metavariables of a term.

    Parameters
    ----------
    term : Ground
        A term.
    mapping : Callable[[int], int]
        The new number of each metavariable.

    Returns
    -------
    Ground
        The term with every metavariable renamed.
    """
    number = meta_number(term)
    if number is not None:
        return metavariable(mapping(number))
    if isinstance(term, tuple):
        return (term[0], *(rename(part, mapping) for part in term[1:]))
    return term


class Unifier:
    """A substitution of terms for metavariables, built by unification.

    Bindings are kept triangular: a bound metavariable's value may mention
    other metavariables, which `resolve` follows.

    Parameters
    ----------
    bindings : Mapping[int, Ground] or None
        Initial bindings, copied.
    """

    def __init__(self, bindings: Mapping[int, Ground] | None = None) -> None:
        self.bindings: dict[int, Ground] = dict(bindings or {})

    def copy(self) -> Unifier:
        """An independent copy, for a branch of the search.

        Returns
        -------
        Unifier
            The copy.
        """
        return Unifier(self.bindings)

    def walk(self, term: Ground) -> Ground:
        """Follow bindings at the root of a term.

        Parameters
        ----------
        term : Ground
            A term.

        Returns
        -------
        Ground
            The term, or the value its root metavariable is bound to,
            followed until the root is not a bound metavariable.
        """
        number = meta_number(term)
        while number is not None and number in self.bindings:
            term = self.bindings[number]
            number = meta_number(term)
        return term

    def resolve(self, term: Ground) -> Ground:
        """Apply the substitution throughout a term.

        Parameters
        ----------
        term : Ground
            A term.

        Returns
        -------
        Ground
            The term with every bound metavariable replaced.
        """
        term = self.walk(term)
        if meta_number(term) is not None or not isinstance(term, tuple):
            return term
        return (term[0], *(self.resolve(part) for part in term[1:]))

    def occurs(self, number: int, term: Ground) -> bool:
        """Whether a metavariable occurs in a term under the substitution.

        Parameters
        ----------
        number : int
            The metavariable.
        term : Ground
            The term.

        Returns
        -------
        bool
            True when binding the metavariable to the term would make a
            cyclic term.
        """
        return number in set(metavariables(self.resolve(term)))

    def unify(self, left: Ground, right: Ground) -> bool:
        """Extend the substitution so that two terms are equal.

        Parameters
        ----------
        left : Ground
            A term.
        right : Ground
            A term.

        Returns
        -------
        bool
            Whether a unifier exists; on failure the substitution may hold
            bindings this call made, so callers unify on a copy.
        """
        pending = [(left, right)]
        while pending:
            a, b = pending.pop()
            a, b = self.walk(a), self.walk(b)
            if a == b:
                continue
            first, second = meta_number(a), meta_number(b)
            if first is not None:
                if self.occurs(first, b):
                    return False
                self.bindings[first] = b
                continue
            if second is not None:
                if self.occurs(second, a):
                    return False
                self.bindings[second] = a
                continue
            if (
                not isinstance(a, tuple)
                or not isinstance(b, tuple)
                or len(a) != len(b)
                or a[0] != b[0]
            ):
                return False
            pending.extend(zip(a[1:], b[1:], strict=True))
        return True


class SchematicSorts:
    """The sorts of a deduction's positions, as the schematic search needs them.

    Parameters
    ----------
    presentation : RulePresentation
        The deduction's checked rule presentation.
    terms : DeductionTerms
        The types of its term labels.
    """

    def __init__(self, presentation: RulePresentation, terms: DeductionTerms) -> None:
        self.presentation = presentation
        self.terms = terms
        self._arguments: dict[FamilyId, tuple[TypeExpr, ...]] = {}
        for form in presentation.judgments:
            self._arguments[form.id] = (
                (terms.item_type,)
                if form.name == TERM_FORM
                else terms.fields(form.name)
            )
        self._variables: dict[str, dict[str, TypeExpr]] = {}
        self.least = _least_terms(terms)
        self.structural = _structural_types(presentation, terms)

    def arguments(self, family: FamilyId) -> tuple[TypeExpr, ...]:
        """The types of a judgment form's arguments.

        Parameters
        ----------
        family : FamilyId
            The judgment form.

        Returns
        -------
        tuple of TypeExpr
            One type per argument.
        """
        return self._arguments[family]

    def fields(self, label: str) -> tuple[TypeExpr, ...]:
        """The field types of a term label.

        Parameters
        ----------
        label : str
            The label.

        Returns
        -------
        tuple of TypeExpr
            One type per field.
        """
        return self.terms.fields(label)

    def variables(self, rule: Rule) -> Mapping[str, TypeExpr]:
        """The type of each variable of a rule.

        Parameters
        ----------
        rule : Rule
            The rule.

        Returns
        -------
        Mapping of str to TypeExpr
            The type of the positions each variable fills.
        """
        found = self._variables.get(rule.name)
        if found is None:
            found = self.terms.variable_types(self.presentation, rule)
            self._variables[rule.name] = found
        return found

    def least_term(self, type_: TypeExpr) -> Ground:
        """The least ground term of a type.

        Parameters
        ----------
        type_ : TypeExpr
            The type.

        Returns
        -------
        Ground
            The term of fewest constructors, the earliest declared among
            those of equal size.

        Raises
        ------
        ValueError
            If the type has no ground term.
        """
        found = self.least.get(type_)
        if found is None:
            raise ValueError(f"the sort {type_!r} has no ground term")
        return found[1]


def _least_terms(terms: DeductionTerms) -> dict[TypeExpr, tuple[int, Ground]]:
    """The least ground term of every inhabited type, with its size.

    Parameters
    ----------
    terms : DeductionTerms
        The types of the deduction's labels.

    Returns
    -------
    dict of TypeExpr to tuple of int and Ground
        Each inhabited type's least term and its number of constructors.
        ``Int`` has ``0``.
    """
    least: dict[TypeExpr, tuple[int, Ground]] = {INT: (0, 0)}
    labels = tuple(terms.types)
    changed = True
    while changed:
        changed = False
        for label in labels:
            fields = terms.fields(label)
            if not all(field in least for field in fields):
                continue
            size = 1 + sum(least[field][0] for field in fields)
            term: Ground = (
                (label, *(least[field][1] for field in fields)) if fields else label
            )
            type_ = terms.types[label]
            current = least.get(type_)
            if current is None or size < current[0]:
                least[type_] = (size, term)
                changed = True
    return least


def _structural_types(
    presentation: RulePresentation, terms: DeductionTerms
) -> frozenset[TypeExpr]:
    """The types whose terms a structural law may rewrite in part.

    A type is structural when it is the type of some position of an
    operation's template (its root, a constructor in it, or a hole), or
    when a type reachable from it through constructor fields is.

    Parameters
    ----------
    presentation : RulePresentation
        The presentation, with its laws.
    terms : DeductionTerms
        The types of its labels.

    Returns
    -------
    frozenset of TypeExpr
        The structural types; empty without laws.
    """
    if not presentation.laws:
        return frozenset()
    touched: set[TypeExpr] = set()

    def visit(term: IndexTerm, type_: TypeExpr) -> None:
        """Record the type of every position of a template.

        Parameters
        ----------
        term : IndexTerm
            A template subterm.
        type_ : TypeExpr
            The type of its position.
        """
        touched.add(type_)
        if isinstance(term, IndexConstructor):
            for argument, field in zip(
                term.arguments, terms.fields(term.name), strict=True
            ):
                visit(argument, field)

    for operation in presentation.laws.operations:
        template = operation.template
        label = (
            template.name
            if isinstance(template, IndexConstructor)
            else str(template.value)
            if isinstance(template, IndexLiteral)
            else None
        )
        if label is None:
            continue
        visit(template, terms.types[label])
    structural = set(touched)
    changed = True
    while changed:
        changed = False
        for label, type_ in terms.types.items():
            if type_ in structural:
                continue
            if any(field in structural for field in terms.fields(label)):
                structural.add(type_)
                changed = True
    return frozenset(structural)


def schematic_refusal(sorts: SchematicSorts) -> str | None:
    """Why a deduction's schematic variables are outside what search decides.

    Parameters
    ----------
    sorts : SchematicSorts
        The deduction's sorts, with its presentation.

    Returns
    -------
    str or None
        The first refusal: a schematic variable whose sort has no ground
        term, so the rule stands for no instance; or, under structural
        laws, one whose sort the laws rewrite or contain, for which
        unification modulo the laws does not reduce to syntactic
        unification. ``None`` when every schematic variable is admitted.
    """
    presentation = sorts.presentation
    for rule in presentation.rules:
        types = sorts.variables(rule)
        for name in schematic_variables(rule):
            type_ = types[name]
            if type_ not in sorts.least:
                return (
                    f"rule {rule.name!r} concludes with {name!r}, which no premise "
                    f"binds, at {render_static(type_)}, which has no ground term; "
                    "a schematic variable stands for every term of its sort, so "
                    "its sort must have one"
                )
            if type_ in sorts.structural:
                views = ", ".join(map(repr, presentation.laws.views))
                return (
                    f"rule {rule.name!r} concludes with {name!r}, which no premise "
                    f"binds, at {render_static(type_)}, which the structural laws "
                    f"of {views} rewrite or contain; a schematic variable needs a "
                    "sort the laws leave untouched, so that unification modulo "
                    "the laws reduces to syntactic unification against the "
                    "members of a class"
                )
    return None


class Entry:
    """An admitted item with metavariables and how it was found.

    Parameters
    ----------
    index : int
        Its position in admission order.
    item : Item
        The item, its metavariables numbered from zero in first-occurrence
        order (and, under laws, its arguments canonical).
    sorts : tuple of TypeExpr
        The sort of each of its metavariables.
    source : Inference or Ground
        The rule instance that concluded it, or the caller's evidence for
        an input item.
    """

    __slots__ = ("index", "item", "sorts", "source")

    def __init__(
        self,
        index: int,
        item: Item,
        sorts: tuple[TypeExpr, ...],
        source: Inference | InputSource,
    ) -> None:
        self.index = index
        self.item = item
        self.sorts = sorts
        self.source = source


class InputSource:
    """The evidence of an input item, opaque to the search.

    Parameters
    ----------
    evidence : tuple of str and tuple of int
        The caller's occurrence identity.
    """

    __slots__ = ("evidence",)

    def __init__(self, evidence: tuple[str, tuple[int, ...]]) -> None:
        self.evidence = evidence


class Inference:
    """A rule instance under a most general unifier.

    Its metavariables are numbered in one space: the rule's variables and
    the premises' metavariables, each premise's shifted by its offset.

    Parameters
    ----------
    rule : Rule
        The rule.
    premises : tuple of Entry
        The admitted items it used.
    offsets : tuple of int
        The number added to each premise's metavariables.
    variables : Mapping of str to int
        The metavariable that stands for each rule variable.
    unifier : Unifier
        The most general unifier.
    sorts : Mapping of int to TypeExpr
        The sort of every metavariable of the inference.
    local : Mapping of int to int
        For each metavariable of the stored conclusion, its number in the
        concluded entry.
    """

    __slots__ = (
        "local",
        "offsets",
        "premises",
        "rule",
        "sorts",
        "unifier",
        "variables",
    )

    def __init__(
        self,
        rule: Rule,
        premises: tuple[Entry, ...],
        offsets: tuple[int, ...],
        variables: Mapping[str, int],
        unifier: Unifier,
        sorts: Mapping[int, TypeExpr],
        local: Mapping[int, int],
    ) -> None:
        self.rule = rule
        self.premises = premises
        self.offsets = offsets
        self.variables = variables
        self.unifier = unifier
        self.sorts = sorts
        self.local = local


class SchematicSearch:
    """Close a set of ground input items under schematic rules.

    Parameters
    ----------
    presentation : RulePresentation
        The deduction's checked rules.
    sorts : SchematicSorts
        The sorts of its positions.
    quotient : StructuralQuotient or None
        Its structural laws, if any.
    charge : Callable[[], None]
        Charge one unit of work; raises to cut the search off.
    """

    def __init__(
        self,
        presentation: RulePresentation,
        sorts: SchematicSorts,
        quotient: StructuralQuotient | None,
        charge: Callable[[], None],
    ) -> None:
        self.presentation = presentation
        self.sorts = sorts
        self.quotient = quotient
        self.charge = charge
        self.admitted: list[Entry] = []
        self.by_family: dict[FamilyId, list[Entry]] = {}
        self.keys: set[Item] = set()
        self.agenda: deque[Entry] = deque()
        self.fresh = 0

    # -- the closure -------------------------------------------------------

    def discoveries(
        self, inputs: Iterable[tuple[Item, tuple[str, tuple[int, ...]]]]
    ) -> Iterator[Entry]:
        """Admit items in first-in, first-out order, yielding each once.

        Parameters
        ----------
        inputs : Iterable of tuple of Item and evidence
            The ground input items, canonical under the laws, with the
            caller's evidence for each.

        Yields
        ------
        Entry
            Each admitted item, after the items it was concluded from.
        """
        for item, evidence in inputs:
            self.offer(item, (), InputSource(evidence))
        for rule in self.presentation.rules:
            if not rule.premises:
                for inference, conclusion in self.instances(rule, -1, None):
                    self.offer_conclusion(inference, conclusion)
        by_premise = self.presentation.rules_by_premise
        while self.agenda:
            self.charge()
            entry = self.agenda.popleft()
            entry.index = len(self.admitted)
            self.admitted.append(entry)
            self.by_family.setdefault(entry.item.family, []).append(entry)
            yield entry
            for rule, position in by_premise.get(entry.item.family, ()):
                self.charge()
                for inference, conclusion in self.instances(rule, position, entry):
                    self.offer_conclusion(inference, conclusion)

    def offer(
        self,
        item: Item,
        sorts: tuple[TypeExpr, ...],
        source: Inference | InputSource,
    ) -> bool:
        """Queue an item unless a variant of it was seen.

        Parameters
        ----------
        item : Item
            The item in its stored form.
        sorts : tuple of TypeExpr
            Its metavariables' sorts.
        source : Inference or InputSource
            How it was found.

        Returns
        -------
        bool
            Whether it was new.
        """
        if item in self.keys:
            return False
        self.keys.add(item)
        self.agenda.append(Entry(-1, item, sorts, source))
        return True

    def offer_conclusion(self, inference: Inference, conclusion: Item) -> None:
        """Store a rule's conclusion in its variant form and queue it.

        Parameters
        ----------
        inference : Inference
            The rule instance, whose `local` map this fills.
        conclusion : Item
            The conclusion under the unifier, in the inference's numbering.
        """
        self.charge()
        stored, order = self.stored(conclusion)
        local = {number: position for position, number in enumerate(order)}
        sorts = tuple(inference.sorts[number] for number in order)
        self.offer(
            stored,
            sorts,
            Inference(
                inference.rule,
                inference.premises,
                inference.offsets,
                inference.variables,
                inference.unifier,
                inference.sorts,
                local,
            ),
        )

    def stored(self, item: Item) -> tuple[Item, tuple[int, ...]]:
        """The variant form of an item and the metavariables it renumbers.

        Parameters
        ----------
        item : Item
            An item with metavariables.

        Returns
        -------
        tuple of Item and tuple of int
            The item with its metavariables numbered from zero in
            first-occurrence order, its arguments canonical under the laws,
            and the original metavariable that each new number stands for.
        """
        arguments = item.arguments
        if self.quotient is not None:
            root = self.quotient.canonical((ITEM_ROOT, *arguments))
            assert isinstance(root, tuple)
            arguments = cast(tuple[Ground, ...], root[1:])
        order = tuple(dict.fromkeys(metavariables(("", *arguments))))
        position = {number: index for index, number in enumerate(order)}
        renamed = tuple(
            rename(argument, position.__getitem__) for argument in arguments
        )
        return Item(family=item.family, arguments=renamed), order

    # -- rule instances ----------------------------------------------------

    def allocate(self, count: int) -> int:
        """Reserve fresh metavariable numbers.

        Parameters
        ----------
        count : int
            How many.

        Returns
        -------
        int
            The first; the reserved numbers are consecutive.
        """
        first = self.fresh
        self.fresh += count
        return first

    def instances(
        self, rule: Rule, trigger: int, item: Entry | None
    ) -> Iterator[tuple[Inference, Item]]:
        """The instances of a rule that an admitted item completes.

        The item fills premise ``trigger``; premises before it range over
        items admitted strictly before it and premises after it over items
        admitted up to it, so each combination is found once.

        Parameters
        ----------
        rule : Rule
            The rule.
        trigger : int
            The premise the item fills, or ``-1`` for a rule without
            premises.
        item : Entry or None
            The item, or ``None`` for a rule without premises.

        Yields
        ------
        tuple of Inference and Item
            Each instance and its conclusion under the unifier.
        """
        types = self.sorts.variables(rule)
        names = tuple(types)
        base = self.allocate(len(names))
        variables = {name: base + index for index, name in enumerate(names)}
        sorts: dict[int, TypeExpr] = {variables[name]: types[name] for name in names}

        def candidates(position: int) -> Sequence[Entry]:
            """The admitted items premise ``position`` may take.

            Parameters
            ----------
            position : int
                The premise.

            Returns
            -------
            Sequence of Entry
                The trigger alone at the trigger's position; otherwise the
                admitted items of the premise's form, admitted strictly
                before the trigger for an earlier premise.
            """
            if position == trigger:
                assert item is not None
                return (item,)
            family = rule.premises[position].judgment.family
            found = self.by_family.get(family, [])
            if item is None:
                return found
            limit = item.index if position < trigger else item.index + 1
            return [entry for entry in found if entry.index < limit]

        def extend(
            position: int,
            unifier: Unifier,
            chosen: tuple[Entry, ...],
            offsets: tuple[int, ...],
            arithmetic: tuple[tuple[int, IndexTerm], ...],
        ) -> Iterator[tuple[Inference, Item]]:
            """Unify the remaining premises, one admitted item at a time.

            Parameters
            ----------
            position : int
                The next premise.
            unifier : Unifier
                The unifier so far.
            chosen : tuple of Entry
                The items of the premises before it.
            offsets : tuple of int
                Their metavariable offsets.
            arithmetic : tuple of tuple of int and IndexTerm
                The sums and products of those premises, each with the
                metavariable that stood for it during unification.

            Yields
            ------
            tuple of Inference and Item
                Each completed instance and its conclusion.
            """
            if position == len(rule.premises):
                completed = self.complete(rule, variables, unifier, arithmetic)
                if completed is None:
                    return
                inference_sorts = dict(sorts)
                for number, _term in arithmetic:
                    inference_sorts[number] = INT
                for entry, offset in zip(chosen, offsets, strict=True):
                    for number, sort in enumerate(entry.sorts):
                        inference_sorts[offset + number] = sort
                yield (
                    Inference(
                        rule,
                        chosen,
                        offsets,
                        variables,
                        completed[0],
                        inference_sorts,
                        {},
                    ),
                    completed[1],
                )
                return
            pattern = rule.premises[position].judgment
            for entry in candidates(position):
                self.charge()
                offset = self.allocate(len(entry.sorts))
                renamed = tuple(
                    rename(argument, lambda number: number + offset)
                    for argument in entry.item.arguments
                )
                placed: list[tuple[int, IndexTerm]] = []
                left = tuple(
                    self.open(term, variables, placed) for term in pattern.arguments
                )
                for extended in self.unify_arguments(
                    pattern.family, left, renamed, unifier
                ):
                    yield from extend(
                        position + 1,
                        extended,
                        (*chosen, entry),
                        (*offsets, offset),
                        (*arithmetic, *placed),
                    )

        yield from extend(0, Unifier(), (), (), ())

    def complete(
        self,
        rule: Rule,
        variables: Mapping[str, int],
        unifier: Unifier,
        arithmetic: Sequence[tuple[int, IndexTerm]],
    ) -> tuple[Unifier, Item] | None:
        """Solve a rule's arithmetic, check its guard and build its conclusion.

        Parameters
        ----------
        rule : Rule
            The rule.
        variables : Mapping of str to int
            The metavariable of each rule variable.
        unifier : Unifier
            The unifier of its premises.
        arithmetic : Sequence of tuple of int and IndexTerm
            Each sum or product of the premises with the metavariable that
            stood for it.

        Returns
        -------
        tuple of Unifier and Item, or None
            The unifier and the conclusion, or ``None`` when an arithmetic
            constraint or the guard fails.

        Raises
        ------
        ValueError
            If the guard reads a variable that is not ground, which the
            static groundness analysis excludes.
        """
        unifier = unifier.copy()
        for number, term in arithmetic:
            if not self.solve(term, metavariable(number), variables, unifier):
                return None
        if rule.side_condition is not None:
            binding = self.ground_binding(
                rule.side_condition.arguments, variables, unifier
            )
            if binding is None:
                raise ValueError(
                    f"the guard of {rule.name!r} reads a term a schematic rule left open"
                )
            if not side_condition_holds(self.presentation, rule, binding):
                return None
        arguments = tuple(
            self.instantiate(term, variables, unifier)
            for term in rule.conclusion.arguments
        )
        return unifier, Item(family=rule.conclusion.family, arguments=arguments)

    def solve(
        self,
        term: IndexTerm,
        position: Ground,
        variables: Mapping[str, int],
        unifier: Unifier,
    ) -> bool:
        """Solve the arithmetic of a premise position against its value.

        Parameters
        ----------
        term : IndexTerm
            A sum or a product of naturals.
        position : Ground
            The metavariable that stood for it during unification.
        variables : Mapping of str to int
            The metavariable of each rule variable.
        unifier : Unifier
            The unifier, extended in place.

        Returns
        -------
        bool
            Whether the value satisfies the term.

        Raises
        ------
        ValueError
            If the value is not a number, which the static analysis of
            schematic rules excludes.
        """
        value = unifier.resolve(position)
        if not isinstance(value, int):
            raise ValueError("an index sum met a term a schematic rule left open")
        binding: Binding = {}
        for name in _sum_variables(term):
            bound = unifier.resolve(metavariable(variables[name]))
            if isinstance(bound, int):
                binding[name] = bound
        if not match_index(term, value, binding):
            return False
        return all(
            unifier.unify(metavariable(variables[name]), binding[name])
            for name in _sum_variables(term)
        )

    def ground_binding(
        self,
        names: Sequence[str],
        variables: Mapping[str, int],
        unifier: Unifier,
    ) -> Binding | None:
        """The ground values of some rule variables.

        Parameters
        ----------
        names : Sequence of str
            The variables, which may include value fields the rule does
            not bind.
        variables : Mapping of str to int
            The metavariable of each rule variable.
        unifier : Unifier
            The unifier.

        Returns
        -------
        Binding or None
            The values, or ``None`` when one is not ground.
        """
        binding: Binding = {}
        for name in names:
            if name not in variables:
                continue
            value = unifier.resolve(metavariable(variables[name]))
            if not is_ground(value):
                return None
            binding[name] = value
        return binding

    def instantiate(
        self, term: IndexTerm, variables: Mapping[str, int], unifier: Unifier
    ) -> Ground:
        """A conclusion term under the unifier.

        Parameters
        ----------
        term : IndexTerm
            The term.
        variables : Mapping of str to int
            The metavariable of each rule variable.
        unifier : Unifier
            The unifier.

        Returns
        -------
        Ground
            The term with each variable replaced by its value, a sum
            evaluated.
        """
        if isinstance(term, IndexVariable):
            return unifier.resolve(metavariable(variables[term.name]))
        if isinstance(term, IndexLiteral):
            return ground_literal(term)
        if isinstance(term, IndexConstructor):
            return (
                term.name,
                *(
                    self.instantiate(part, variables, unifier)
                    for part in term.arguments
                ),
            )
        binding: Binding = {}
        for name in _sum_variables(term):
            value = unifier.resolve(metavariable(variables[name]))
            if not isinstance(value, int):
                raise ValueError("an index sum met a term a schematic rule left open")
            binding[name] = value
        return evaluate_index(term, binding)

    # -- unification -------------------------------------------------------

    def open(
        self,
        term: IndexTerm,
        variables: Mapping[str, int],
        arithmetic: list[tuple[int, IndexTerm]],
    ) -> Ground:
        """A premise pattern as a term with the rule's metavariables.

        Parameters
        ----------
        term : IndexTerm
            The pattern.
        variables : Mapping of str to int
            The metavariable of each rule variable.
        arithmetic : list of tuple of int and IndexTerm
            Extended with each sum or product of naturals, which becomes a
            fresh metavariable here and is solved once every premise is
            unified (`complete`).

        Returns
        -------
        Ground
            The pattern with each variable a metavariable.
        """
        if isinstance(term, IndexVariable):
            return metavariable(variables[term.name])
        if isinstance(term, IndexLiteral):
            return ground_literal(term)
        if isinstance(term, IndexConstructor):
            return (
                term.name,
                *(self.open(part, variables, arithmetic) for part in term.arguments),
            )
        number = self.allocate(1)
        arithmetic.append((number, term))
        return metavariable(number)

    def unify_arguments(
        self,
        family: FamilyId,
        left: tuple[Ground, ...],
        right: tuple[Ground, ...],
        unifier: Unifier,
    ) -> Iterator[Unifier]:
        """The most general unifiers of two argument lists of one form.

        Parameters
        ----------
        family : FamilyId
            The judgment form.
        left : tuple of Ground
            Arguments with metavariables, matched against the class of
            ``right`` under the laws.
        right : tuple of Ground
            Arguments with metavariables.
        unifier : Unifier
            The unifier so far.

        Yields
        ------
        Unifier
            Each extension.
        """
        if self.quotient is None:
            extended = unifier.copy()
            if extended.unify((ITEM_ROOT, *left), (ITEM_ROOT, *right)):
                yield extended
            return
        yield from self.unify_modulo(
            (ITEM_ROOT, *left),
            (ITEM_ROOT, *right),
            self.sorts.arguments(family),
            unifier,
        )

    def unify_modulo(
        self,
        left: Ground,
        right: Ground,
        types: tuple[TypeExpr, ...],
        unifier: Unifier,
    ) -> Iterator[Unifier]:
        """The unifiers of two item roots modulo the structural laws.

        Parameters
        ----------
        left : Ground
            ``(ITEM_ROOT, *arguments)`` with metavariables.
        right : Ground
            Likewise.
        types : tuple of TypeExpr
            The arguments' types.
        unifier : Unifier
            The unifier so far.

        Yields
        ------
        Unifier
            One extension per distinct match of ``left``'s structural part
            against the class of ``right`` whose other parts unify.
        """
        quotient = self.quotient
        assert quotient is not None
        resolved = unifier.resolve(left)
        assert isinstance(resolved, tuple)
        constraints: list[tuple[str, Ground]] = []
        skeleton: TermPattern = (
            ITEM_ROOT,
            *(
                self.skeleton(part, type_, constraints)
                for part, type_ in zip(resolved[1:], types, strict=True)
            ),
        )
        target = unifier.resolve(right)
        for match in quotient.members(skeleton, cast(Term, target)):
            self.charge()
            values = dict(match.bindings)
            extended = unifier.copy()
            if all(
                extended.unify(term, cast(Ground, values[hole]))
                for hole, term in constraints
            ):
                yield extended

    def skeleton(
        self,
        term: Ground,
        type_: TypeExpr,
        constraints: list[tuple[str, Ground]],
    ) -> TermPattern:
        """The part of a term the laws may rewrite, with holes elsewhere.

        Parameters
        ----------
        term : Ground
            A resolved term.
        type_ : TypeExpr
            Its position's type.
        constraints : list of tuple of str and Ground
            Extended with each hole and the subterm it replaced.

        Returns
        -------
        TermPattern
            The term with each metavariable and each subterm of a type the
            laws do not touch replaced by a fresh hole.
        """
        if type_ not in self.sorts.structural or meta_number(term) is not None:
            name = f"#{len(constraints)}"
            constraints.append((name, term))
            return Hole(name=name)
        if not isinstance(term, tuple):
            return term
        label = term[0]
        assert isinstance(label, str)
        return (
            label,
            *(
                self.skeleton(part, field, constraints)
                for part, field in zip(term[1:], self.sorts.fields(label), strict=True)
            ),
        )

    # -- instances of admitted items --------------------------------------

    def instance(self, entry: Entry, goal: Item) -> tuple[Ground, ...] | None:
        """The values that make an admitted item the goal, if it has one.

        Parameters
        ----------
        entry : Entry
            The admitted item.
        goal : Item
            A ground item, canonical under the laws.

        Returns
        -------
        tuple of Ground or None
            A ground value per metavariable of the item, or ``None`` when
            the goal is no instance of it.
        """
        if entry.item.family != goal.family:
            return None
        for unifier in self.unify_arguments(
            goal.family, entry.item.arguments, goal.arguments, Unifier()
        ):
            return tuple(
                self.ground(unifier.resolve(metavariable(number)), sort)
                for number, sort in enumerate(entry.sorts)
            )
        return None

    def ground(self, term: Ground, sort: TypeExpr) -> Ground:
        """A term with every metavariable left at the least term of its sort.

        Parameters
        ----------
        term : Ground
            A resolved term.
        sort : TypeExpr
            The sort of the term, used when it is itself a metavariable.

        Returns
        -------
        Ground
            A ground term.
        """
        if meta_number(term) is not None:
            return self.sorts.least_term(sort)
        if not isinstance(term, tuple):
            return term
        label = term[0]
        assert isinstance(label, str)
        return (
            label,
            *(
                self.ground(part, field)
                for part, field in zip(term[1:], self.sorts.fields(label), strict=True)
            ),
        )

    # -- ground proofs ------------------------------------------------------

    def evidence(
        self, entry: Entry, values: tuple[Ground, ...]
    ) -> tuple[Item, dict[Item, BooleanInference | tuple[str, tuple[int, ...]]]]:
        """A ground proof of an instance of an admitted item.

        Parameters
        ----------
        entry : Entry
            The admitted item.
        values : tuple of Ground
            A ground value per metavariable of it.

        Returns
        -------
        tuple of Item and dict
            The ground instance, canonical under the laws, and evidence for
            it and every item its proof uses: an input's evidence, or a
            ground rule instance whose premises are canonical items with
            evidence of their own. The evidence has no cycle.

        Raises
        ------
        ValueError
            If a rebuilt inference does not conclude the item it should,
            which would be a defect of the search.
        """
        evidence: dict[Item, BooleanInference | tuple[str, tuple[int, ...]]] = {}
        root = self.instance_item(entry, values)
        # A frame either proves an item from its entry or, once the items
        # its inference uses are proved, records that inference. An item
        # equal to one still being proved, but reached through an earlier
        # entry, is proved on its own; its evidence then stands for both,
        # so every recorded inference uses only items recorded before it.
        pending: list[
            tuple[Entry, tuple[Ground, ...], Item] | tuple[Item, BooleanInference]
        ] = [(entry, values, root)]
        while pending:
            frame = pending.pop()
            if len(frame) == 2:
                item, inference = frame
                evidence.setdefault(item, inference)
                continue
            current, ground, item = frame
            if item in evidence:
                continue
            source = current.source
            if isinstance(source, InputSource):
                evidence[item] = source.evidence
                continue
            inference, children = self.ground_inference(current, source, ground, item)
            pending.append((item, inference))
            pending.extend(reversed(children))
        return root, evidence

    def instance_item(self, entry: Entry, values: tuple[Ground, ...]) -> Item:
        """The canonical ground instance of an admitted item.

        Parameters
        ----------
        entry : Entry
            The item.
        values : tuple of Ground
            A ground value per metavariable.

        Returns
        -------
        Item
            The instance, canonical under the laws.
        """
        arguments = tuple(
            _substitute(argument, values) for argument in entry.item.arguments
        )
        if self.quotient is not None:
            root = self.quotient.canonical((ITEM_ROOT, *arguments))
            assert isinstance(root, tuple)
            arguments = cast(tuple[Ground, ...], root[1:])
        return Item(family=entry.item.family, arguments=arguments)

    def ground_inference(
        self,
        entry: Entry,
        source: Inference,
        values: tuple[Ground, ...],
        item: Item,
    ) -> tuple[BooleanInference, list[tuple[Entry, tuple[Ground, ...], Item]]]:
        """Instantiate the inference that concluded an item.

        Parameters
        ----------
        entry : Entry
            The concluded item.
        source : Inference
            Its inference.
        values : tuple of Ground
            A ground value per metavariable of the item.
        item : Item
            The ground instance those values give.

        Returns
        -------
        tuple of BooleanInference and list
            The ground rule instance, and each premise item with its
            values and ground instance, to prove in turn.

        Raises
        ------
        ValueError
            If the instance does not conclude ``item``.
        """
        unifier = source.unifier
        fixed: dict[int, Ground] = {
            number: values[position] for number, position in source.local.items()
        }

        def ground(term: Ground) -> Ground:
            """A term of the inference with every metavariable given a value.

            Parameters
            ----------
            term : Ground
                A term in the inference's numbering.

            Returns
            -------
            Ground
                The term under the unifier, its free metavariables at the
                values the item fixes or at the least terms of their sorts.
            """
            resolved = unifier.resolve(term)
            number = meta_number(resolved)
            if number is not None:
                if number in fixed:
                    return fixed[number]
                return self.sorts.least_term(source.sorts[number])
            if not isinstance(resolved, tuple):
                return resolved
            return (resolved[0], *(ground(part) for part in resolved[1:]))

        binding: Binding = {}
        for name, number in source.variables.items():
            value = ground(metavariable(number))
            if self.quotient is not None:
                value = cast(Ground, self.quotient.canonical(cast(Term, value)))
            binding[name] = value
        children: list[tuple[Entry, tuple[Ground, ...], Item]] = []
        premises: list[Item] = []
        for premise, offset in zip(source.premises, source.offsets, strict=True):
            premise_values = tuple(
                ground(metavariable(offset + number))
                for number in range(len(premise.sorts))
            )
            premise_item = self.instance_item(premise, premise_values)
            premises.append(premise_item)
            children.append((premise, premise_values, premise_item))
        concluded = Item(
            family=source.rule.conclusion.family,
            arguments=tuple(
                evaluate_index(term, binding)
                for term in source.rule.conclusion.arguments
            ),
        )
        if self.quotient is not None:
            root = self.quotient.canonical((ITEM_ROOT, *concluded.arguments))
            assert isinstance(root, tuple)
            concluded = Item(
                family=concluded.family,
                arguments=cast(tuple[Ground, ...], root[1:]),
            )
        if concluded != item:
            raise ValueError(
                f"the instance of {source.rule.name!r} rebuilt for {entry.index} "
                "concludes another item"
            )
        return (
            BooleanInference(
                rule=source.rule, binding=binding, premises=tuple(premises)
            ),
            children,
        )


def _sum_variables(term: IndexTerm) -> tuple[str, ...]:
    """The variables of an arithmetic term.

    Parameters
    ----------
    term : IndexTerm
        A sum, a product, or a part of one.

    Returns
    -------
    tuple of str
        Their names in order.
    """
    if isinstance(term, IndexVariable):
        return (term.name,)
    if isinstance(term, IndexSum):
        return tuple(name for part in term.terms for name in _sum_variables(part))
    if isinstance(term, IndexProduct):
        return tuple(part.name for part in term.factors)
    return ()


def _substitute(term: Ground, values: Sequence[Ground]) -> Ground:
    """Replace each metavariable of a stored item by its value.

    Parameters
    ----------
    term : Ground
        A term of a stored item.
    values : Sequence of Ground
        A value per metavariable number.

    Returns
    -------
    Ground
        The ground term.
    """
    number = meta_number(term)
    if number is not None:
        return values[number]
    if isinstance(term, tuple):
        return (term[0], *(_substitute(part, values) for part in term[1:]))
    return term


__all__ = [
    "META",
    "Entry",
    "SchematicSearch",
    "SchematicSorts",
    "Unifier",
    "is_ground",
    "schematic_refusal",
    "meta_number",
    "metavariable",
]
