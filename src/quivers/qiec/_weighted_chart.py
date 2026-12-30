"""Settle a deduction's weighted chart over indexed rule instances.

After round ``k`` the chart holds, for each item, the sum of the weights
of its derivations of height at most ``k``. Write ``W_k`` for the chart
after round ``k`` and ``D_k`` for what round ``k`` added. ``D_1`` holds
the lexical occurrences, the facts and the premise-free rules. A
derivation of height ``k + 1`` has a premise of height exactly ``k``; let
``p`` be the first. The premises before ``p`` have height at most
``k - 1`` and those after it at most ``k``, so for each rule instance and
each ``p``, reading ``W_{k-1}`` before ``p``, ``D_k`` at ``p`` and ``W_k``
after it finds every such derivation once. By distributivity their sum is
``D_{k+1}``, and ``W_{k+1} = W_k + D_{k+1}``. No subtraction is used, so
this holds in any semiring.

A rule instance does not depend on the weights, so each is found once,
when the last of its premises enters the chart, by the indexes of
`quivers.stochastic.indexed.IndexedChart`. A round then visits only the
instances with a premise the last round added to, and evaluates their
products and sums as whole tensors in the deduction's semiring
(`quivers.qiec.foreign.KernelSemiring`), which keeps the gradients of real
and log weights. Items are interned by value in the presentation's normal
forms and modulo its structural laws.

The iteration stops when a round adds nothing, or when the chart's
weights agree across a round, exactly or within the declared tolerance. A
round that adds nothing leaves the next one no new premise: a certified
stop. A deduction's semiring is zero-sum-free, so no sum of derivations
is lost to cancellation. Agreeing weights certify only in exact
arithmetic, where a fixed point reached from below is the least one. In
rounded arithmetic they stop the iteration only once a cycle is shown:
the items on the longest path of a derivation of height ``k`` are ``k``
distinct items when no item derives itself, so an addition after more
rounds than the chart has items shows a cycle, under which rounds never
stop adding. No bound on the height of a derivation is involved; a system
that does not settle exhausts the run's fuel.

The chart lists its items by the round that first added them, and those
of one round by their structural order: constructors in declared order,
then fields from the left, numbers by value and strings by code point.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from contextlib import nullcontext

import torch

from quivers._positions import depends_on_position
from quivers._values import HeldValue
from quivers.qiec._boolean_chart import chart_depth
from quivers.qiec._deduction_terms import TERM_FORM, DeductionTerms
from quivers.qiec._ground_values import (
    Ground,
    MalformedTerm,
    ground_application,
    ground_text,
    hashed,
)
from quivers.qiec._slot_normalizer import normalizing
from quivers.qiec.canonical import tensor_type
from quivers.qiec.checking import KernelError, KernelRegistry
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.effects import HandlerDef, ResumptionGrade
from quivers.qiec.evaluator import (
    ClauseContext,
    InvalidHandlerError,
    Resumption,
    RuntimeClause,
    RuntimeConstructor,
    RuntimeHandler,
    RuntimeRequest,
    TailResume,
)
from quivers.qiec.foreign import DeductionChart
from quivers.qiec.identifiers import ComputationId, ConstructorId, FamilyId, OperationId
from quivers.qiec.kinds import NAT, IndexBinder
from quivers.qiec.numbers import PositionDependentControl, machine_value
from quivers.qiec.rules import (
    Binding,
    Item,
    Rule,
    RulePresentation,
    evaluate_index,
)
from quivers.qiec.types import (
    BOOL,
    INT,
    REAL,
    STRING,
    IndexLiteral,
    IndexVariable,
    TypeApplication,
    TypeExpr,
    product_type,
)
from quivers.stochastic.indexed import IndexedChart

_SPAN = "span"

type StructuralPlace = tuple[int | str, ...]
"""Where a term comes in the structural order of its type."""

type _Instance = tuple[tuple[int, ...], int, Item]
"""A rule instance: its premises' places in the chart, the place of its
rule's weight among the run's weights, and its conclusion."""


type _Stop = tuple[bool, torch.Tensor]
"""Whether a stop certifies its chart, and how far the last two are apart."""


def _presentation(adapter: DeductionChart) -> RulePresentation:
    """The rule presentation of a chart.

    Parameters
    ----------
    adapter : DeductionChart
        The chart.

    Returns
    -------
    RulePresentation
        Its presentation.

    Raises
    ------
    KernelError
        If it carries another record.
    """
    if not isinstance(adapter.presentation, RulePresentation):
        raise KernelError(
            "a deduction chart requires a checked rule presentation", "qiec-foreign"
        )
    return adapter.presentation


def _terms(
    adapter: DeductionChart,
    constructors: Mapping[ConstructorId, ConstructorDecl],
    families: Mapping[FamilyId, FamilyDecl],
) -> DeductionTerms:
    """The translation between a chart's items and their runtime values.

    Parameters
    ----------
    adapter : DeductionChart
        The chart.
    constructors : Mapping[ConstructorId, ConstructorDecl]
        The module's constructors.
    families : Mapping[FamilyId, FamilyDecl]
        The module's families.

    Returns
    -------
    DeductionTerms
        The translation, reading a numeral inside a term as the
        presentation writes it.
    """
    terms = DeductionTerms(
        adapter.item_type,
        adapter.item_constructors,
        adapter.data_types,
        constructors,
        families,
    )
    terms.hold_numerals(_presentation(adapter))
    return terms


def validate_chart(
    definition: HandlerDef, adapter: DeductionChart, registry: KernelRegistry
) -> RulePresentation:
    """Check a chart handler's items, weights and interface against its module.

    Parameters
    ----------
    definition : HandlerDef
        The handler.
    adapter : DeductionChart
        The chart it implements.
    registry : KernelRegistry
        The enclosing module's declarations.

    Returns
    -------
    RulePresentation
        The checked rules, for the validation of their guards.

    Raises
    ------
    KernelError
        If the types do not preserve the chart's items, a weight
        computation does not take the rule variables it names or perform
        only what the handler introduces, or the operation's type does not
        fit the mode.
    """
    presentation = _presentation(adapter)
    item = next(
        (
            family
            for family in registry.families.values()
            if TypeApplication(constructor=family.type_constructor, arguments=())
            == adapter.item_type
        ),
        None,
    )
    if item is None:
        raise KernelError("invalid deduction chart item family", "qiec-foreign")
    terms = _terms(adapter, registry.constructors, registry.families)
    terms.validate(presentation.name, item)
    terms.check_presentation(presentation)
    if any(
        rule.values or any(premise.hypotheses for premise in rule.premises)
        for rule in presentation.rules
    ):
        raise KernelError(
            "a deduction chart requires rules over ground items", "qiec-foreign"
        )
    _check_lexicon(adapter, terms)
    _check_weights(definition, adapter, presentation, terms, registry)
    _check_interface(definition, adapter, registry)
    return presentation


def _check_lexicon(adapter: DeductionChart, terms: DeductionTerms) -> None:
    """Check that each lexical entry yields a span of the item family.

    Parameters
    ----------
    adapter : DeductionChart
        The chart.
    terms : DeductionTerms
        The item translation.

    Raises
    ------
    KernelError
        If the spans of a lexical chart are no item over two positions, or
        an entry's fields do not fit them.
    """
    if adapter.lexicon is None:
        return
    fields = terms.fields(_SPAN) if _SPAN in terms.by_name else ()
    if fields[:2] != (INT, INT):
        raise KernelError(
            "a lexical deduction chart needs a span over two positions",
            "qiec-foreign",
        )
    for _, values in adapter.lexicon:
        if len(values) != len(fields) - 2 or not all(
            _fits(value, type_, terms)
            for value, type_ in zip(values, fields[2:], strict=True)
        ):
            raise KernelError("invalid deduction chart lexical entry", "qiec-foreign")


def _fits(value: Ground, type_: TypeExpr, terms: DeductionTerms) -> bool:
    """Whether a ground value is a term of a type.

    Parameters
    ----------
    value : Ground
        The value.
    type_ : TypeExpr
        The type.
    terms : DeductionTerms
        The item translation.

    Returns
    -------
    bool
        Whether every constructor in it has a label of the type its
        position declares, applied to as many fields as it has.
    """
    if type_ == INT:
        return isinstance(value, int) or isinstance(value, str) and value.isdigit()
    if type_ == STRING:
        return ground_text(value) is not None
    if isinstance(value, int) or ground_text(value) is not None:
        return False
    label, arguments = ground_application(value)
    if label not in terms.by_name or terms.type_of(label) != type_:
        return False
    fields = terms.fields(label)
    return len(fields) == len(arguments) and all(
        _fits(argument, field, terms)
        for argument, field in zip(arguments, fields, strict=True)
    )


def _check_weights(
    definition: HandlerDef,
    adapter: DeductionChart,
    presentation: RulePresentation,
    terms: DeductionTerms,
    registry: KernelRegistry,
) -> None:
    """Check the computations of the rules' and the entries' weights.

    Parameters
    ----------
    definition : HandlerDef
        The handler, whose introduced row their effects have to be in.
    adapter : DeductionChart
        The chart.
    presentation : RulePresentation
        Its rules.
    terms : DeductionTerms
        The item translation, for the types of the rules' variables.
    registry : KernelRegistry
        The module's declarations.

    Raises
    ------
    KernelError
        If a weight names no rule, a rule with a computed weight has no
        computation, or a computation has another type or effect.
    """
    rules = {rule.name: rule for rule in presentation.rules}
    given = {name for name, _, _ in adapter.rule_weights}
    if not given <= set(rules) or any(
        rule.weight is not None and name not in given for name, rule in rules.items()
    ):
        raise KernelError(
            "a deduction chart's weights do not match its rules", "qiec-foreign"
        )
    wanted: list[tuple[ComputationId, tuple[TypeExpr, ...]]] = [
        (computation, ()) for _, computation in adapter.entry_weights
    ]
    for name, computation, variables in adapter.rule_weights:
        types = terms.variable_types(presentation, rules[name])
        if not set(variables) <= set(types):
            raise KernelError(
                f"the weight of rule {name!r} reads a variable it does not bind",
                "qiec-foreign",
            )
        wanted.append((computation, tuple(types[variable] for variable in variables)))
    for computation, parameters in wanted:
        signature = registry.computations.get(computation)
        if (
            signature is None
            or signature.telescope
            or signature.parameters != (*parameters, *_table(adapter))
            or signature.result != adapter.semiring.carrier
            or any(
                definition.introduced.lookup(entry.instance) != entry.effect
                for entry in signature.effects.entries
            )
        ):
            raise KernelError(
                "a deduction chart's weight computation has another type",
                "qiec-foreign",
            )


def _table(adapter: DeductionChart) -> tuple[TypeExpr, ...]:
    """The type of the table of production weights, when the query takes one.

    Parameters
    ----------
    adapter : DeductionChart
        The chart.

    Returns
    -------
    tuple of TypeExpr
        A vector of reals of the table's length, or nothing.
    """
    if adapter.productions is None:
        return ()
    return (tensor_type(REAL, (IndexLiteral(value=adapter.productions, sort=NAT),)),)


def _check_interface(
    definition: HandlerDef, adapter: DeductionChart, registry: KernelRegistry
) -> None:
    """Check the query's operation and the fact list it takes and answers.

    Parameters
    ----------
    definition : HandlerDef
        The handler.
    adapter : DeductionChart
        The chart.
    registry : KernelRegistry
        The module's declarations.

    Raises
    ------
    KernelError
        If the fact list is no list of weighted items, or the operation is
        no single linear query of the mode's type.
    """
    carrier = adapter.semiring.carrier
    answer: TypeExpr = carrier
    facts: tuple[TypeExpr, ...] = ()
    if adapter.facts is not None:
        empty, entry = (registry.constructors.get(found) for found in adapter.facts)
        family = None if entry is None else registry.families.get(entry.family)
        if (
            empty is None
            or entry is None
            or family is None
            or empty.family != entry.family
            or empty.fields
            or empty.telescope
            or entry.telescope
            or family.parameters
            or family.indices
            or set(family.constructors) != {empty.id, entry.id}
        ):
            raise KernelError("invalid deduction chart fact list", "qiec-foreign")
        answer = TypeApplication(constructor=family.type_constructor, arguments=())
        if tuple(field.type for field in entry.fields) != (
            adapter.item_type,
            carrier,
            answer,
        ):
            raise KernelError("invalid deduction chart fact list", "qiec-foreign")
        facts = (answer,)
    interface = registry.effects[definition.effect.id]
    if (
        definition.telescope
        or interface.telescope
        or len(interface.operations) != 1
        or len(definition.clauses) != 1
        or definition.clauses[0].grade != ResumptionGrade.LINEAR
    ):
        raise KernelError("a deduction chart handles one linear query", "qiec-foreign")
    (operation,) = interface.operations
    if (
        len(operation.telescope) != 1
        or not isinstance(binder := operation.telescope[0], IndexBinder)
        or binder.sort != NAT
    ):
        raise KernelError("a deduction chart needs its input's extent", "qiec-foreign")
    extent = IndexVariable(name=binder.name, sort=NAT)
    inputs = (
        (tensor_type(adapter.item_type, (extent,)), tensor_type(carrier, (extent,)))
        if adapter.lexicon is None
        else (tensor_type(STRING, (extent,)),)
    )
    settled = product_type(answer, BOOL, REAL)
    if (
        tuple(argument.type for argument in operation.arguments)
        != (*inputs, *facts, *_table(adapter))
        or operation.result_type != settled
        or definition.input_type != settled
        or definition.output_type != settled
    ):
        raise KernelError("invalid deduction chart operation signature", "qiec-foreign")


class _Settling:
    """One run of a deduction's chart.

    Parameters
    ----------
    adapter : DeductionChart
        The chart.
    terms : DeductionTerms
        The item translation.
    context : ClauseContext
        The clause, whose run gives the numbers, the fuel, and the module
        the weights are computed in.
    productions : tuple of HeldValue
        The table of production weights, when the query takes one.
    """

    def __init__(
        self,
        adapter: DeductionChart,
        terms: DeductionTerms,
        context: ClauseContext,
        productions: tuple[HeldValue, ...],
    ) -> None:
        self.adapter = adapter
        self.terms = terms
        self.context = context
        self.productions = productions
        self.semiring = adapter.semiring
        self.numbers = context.attachments.numbers
        self.presentation = _presentation(adapter)
        self.chart = IndexedChart(self.presentation, spend=context.spend_step)
        self.forms = {form.name: form.id for form in self.presentation.judgments}
        self.term_form = self.forms.get(
            TERM_FORM, FamilyId.derive(self.presentation.id, TERM_FORM)
        )
        self.labels = {
            identity: label
            for label, identity in self.forms.items()
            if label != TERM_FORM
        }
        self.positions = {
            label: terms.family_of[label].constructors.index(identity)
            for label, identity in terms.by_name.items()
        }
        self.rule_weights = {
            name: (computation, variables)
            for name, computation, variables in adapter.rule_weights
        }
        self.variables = {
            rule.name: terms.variable_types(self.presentation, rule)
            for rule in self.presentation.rules
            if rule.name in self.rule_weights
        }
        self.unit = self._constant(self.semiring.unit())
        self.zero = self._constant(self.semiring.zero())
        #: The weights of rule instances: the unit, then each computed one.
        self.weights: list[torch.Tensor] = [self.unit]
        self.computed: dict[tuple[ComputationId, tuple[Ground, ...]], int | None] = {}
        #: The chart: its items in listing order, their places, and their
        #: weights as one vector.
        self.items: list[Item] = []
        self.places: dict[Item, int] = {}
        self.current = torch.stack([self.zero])[:0]
        self.instances: list[_Instance] = []
        self.uses: dict[int, list[int]] = defaultdict(list)

    # -- numbers --------------------------------------------------------

    def _constant(self, value: bool | int | float) -> torch.Tensor:
        """An element of the carrier as a number of the run.

        Parameters
        ----------
        value : bool or int or float
            The element.

        Returns
        -------
        torch.Tensor
            The scalar.
        """
        found = machine_value(self.semiring.carrier, value, self.numbers)
        assert isinstance(found, torch.Tensor)
        return found

    def _nonzero(self, values: torch.Tensor) -> list[bool]:
        """Which entries of a vector of weights are not the semiring's zero.

        Parameters
        ----------
        values : torch.Tensor
            Elements of the carrier.

        Returns
        -------
        list of bool
            One truth value for each entry.
        """
        zero = self.semiring.member.is_zero(self.semiring.tensor(values))
        return [not found for found in _host(zero, "a chart weight's support")]

    def _computed(
        self, computation: ComputationId, values: tuple[Ground, ...], rule: Rule | None
    ) -> int | None:
        """The place of a computed weight among the run's, computed once.

        Parameters
        ----------
        computation : ComputationId
            The weight's computation.
        values : tuple of Ground
            The values of the rule variables it takes.
        rule : Rule or None
            The rule, or ``None`` for a lexical entry's weight.

        Returns
        -------
        int or None
            The place, or ``None`` when the weight is the semiring's zero.
        """
        key = (computation, values)
        if key not in self.computed:
            types: tuple[TypeExpr, ...] = ()
            if rule is not None:
                _, names = self.rule_weights[rule.name]
                types = tuple(self.variables[rule.name][name] for name in names)
            weight = self.context.call(
                computation,
                (
                    *(
                        self.terms.write_value(value, type_, self.numbers)
                        for value, type_ in zip(values, types, strict=True)
                    ),
                    *self.productions,
                ),
            )
            assert isinstance(weight, torch.Tensor)
            self.computed[key] = None
            if self._nonzero(weight.reshape(1))[0]:
                self.computed[key] = len(self.weights)
                self.weights.append(weight)
        return self.computed[key]

    # -- items ----------------------------------------------------------

    def term_of(self, item: Item) -> Ground:
        """The ground term of a chart item.

        Parameters
        ----------
        item : Item
            The item.

        Returns
        -------
        Ground
            Its label applied to its arguments.
        """
        label = self.labels.get(item.family)
        if label is None:
            return item.arguments[0]
        return (label, *item.arguments) if item.arguments else label

    def item_of(self, value: HeldValue) -> Item:
        """The chart item of a runtime value.

        Parameters
        ----------
        value : HeldValue
            An axiom or a fact.

        Returns
        -------
        Item
            The item. One no rule has a judgment form for is an item of
            the form of bare terms.

        Raises
        ------
        InvalidHandlerError
            If the value is no item of the deduction.
        """
        try:
            ground = self.terms.read(value, self.adapter.item_type)
        except MalformedTerm as error:
            raise InvalidHandlerError(
                "a deduction chart expected an item of the deduction"
            ) from error
        return self.interned(ground)

    def interned(self, ground: Ground) -> Item:
        """The chart item of a ground term.

        Parameters
        ----------
        ground : Ground
            The term.

        Returns
        -------
        Item
            The item of the judgment form its label names, or of the form
            of bare terms when no rule has one.
        """
        ground = hashed(ground)
        label, arguments = ground_application(ground)
        family = self.forms.get(label)
        if family is None:
            return self.chart.items.intern(self.term_form, (ground,))
        return self.chart.items.intern(family, arguments)

    def place(self, value: Ground, type_: TypeExpr) -> StructuralPlace:
        """Where a term comes in the structural order of its type.

        Every item the chart admits is placed once, and each constructor
        read costs a step, so fuel bounds the size of a growing term.

        Parameters
        ----------
        value : Ground
            The term.
        type_ : TypeExpr
            Its type.

        Returns
        -------
        StructuralPlace
            In the order they are written, each number and string of the
            term and the position of each constructor in its family. A
            constructor fixes the number and types of its fields, so two
            places first differ where the terms do.
        """
        places: list[int | str] = []
        pending: list[tuple[Ground, TypeExpr]] = [(value, type_)]
        while pending:
            term, expected = pending.pop()
            if expected == INT:
                assert isinstance(term, int | str)
                places.append(int(term))
            elif expected == STRING:
                text = ground_text(term)
                assert text is not None
                places.append(text)
            else:
                self.context.spend_step()
                label, arguments = ground_application(term)
                places.append(self.positions[label])
                fields = self.terms.fields(label)
                pending.extend(reversed(tuple(zip(arguments, fields, strict=True))))
        return tuple(places)

    def is_goal(self, item: Item, length: int) -> bool:
        """Whether an item is a goal over an input.

        Parameters
        ----------
        item : Item
            The item.
        length : int
            The input's length.

        Returns
        -------
        bool
            Whether the start symbol accepts it, as itself, as its head,
            or as the category of a span, and, for a span of a lexical
            deduction, whether it covers the sentence.
        """
        label, arguments = ground_application(self.term_of(item))
        if (
            self.adapter.lexicon is not None
            and label == _SPAN
            and arguments[:2] != (0, length)
        ):
            return False
        start = self.adapter.start
        return start in (None, label) or (
            label == _SPAN
            and self.terms.fields(label)[:3] == (INT, INT, self.adapter.item_type)
            and arguments[2] == start
        )

    # -- rounds ---------------------------------------------------------

    def record(
        self, rule: Rule, binding: Binding, premises: tuple[Item, ...]
    ) -> _Instance | None:
        """The instance of a rule at a binding, when it can contribute.

        Parameters
        ----------
        rule : Rule
            The rule.
        binding : Binding
            The values of its variables.
        premises : tuple of Item
            Its premises, all in the chart.

        Returns
        -------
        tuple or None
            The instance, or ``None`` when its conclusion passes the depth
            bound or its weight is the semiring's zero.
        """
        self.context.spend_step()
        conclusion = self.chart.items.intern(
            rule.conclusion.family,
            tuple(
                hashed(evaluate_index(argument, binding))
                for argument in rule.conclusion.arguments
            ),
        )
        depth = self.adapter.depth
        if depth is not None and chart_depth(self.term_of(conclusion)) > depth:
            return None
        weight: int | None = 0
        weighted = self.rule_weights.get(rule.name)
        if weighted is not None:
            computation, variables = weighted
            weight = self._computed(
                computation, tuple(binding[name] for name in variables), rule
            )
        if weight is None:
            return None
        return tuple(self.places[item] for item in premises), weight, conclusion

    def admit(self, items: Sequence[Item]) -> None:
        """Add items to the chart and record the instances they complete.

        Parameters
        ----------
        items : Sequence of Item
            Items not in the chart, in listing order.
        """
        for item in items:
            self.places[item] = len(self.items)
            self.items.append(item)
        by_premise = self.presentation.rules_by_premise
        for item in items:
            self.context.spend_step()
            self.chart.add(item)
            for rule, position in by_premise.get(item.family, ()):
                for binding, premises in self.chart.instances(
                    rule, position, item, self.places.__contains__
                ):
                    found = self.record(rule, binding, premises)
                    if found is None:
                        continue
                    for premise in set(found[0]):
                        self.uses[premise].append(len(self.instances))
                    self.instances.append(found)

    def summed(
        self, contributions: Sequence[Item], values: torch.Tensor
    ) -> tuple[list[Item], torch.Tensor]:
        """Sum the contributions to each item.

        Parameters
        ----------
        contributions : Sequence of Item
            The item each contribution is to.
        values : torch.Tensor
            Their weights, in the same order.

        Returns
        -------
        tuple of list of Item and torch.Tensor
            The items with a contribution that is not the semiring's zero,
            and the sum of each one's contributions in their order.
        """
        rows: dict[Item, list[int]] = {}
        for row, (item, kept) in enumerate(
            zip(contributions, self._nonzero(values), strict=True)
        ):
            if kept:
                rows.setdefault(item, []).append(row)
        by_count: dict[int, list[Item]] = defaultdict(list)
        for item, found in rows.items():
            by_count[len(found)].append(item)
        items: list[Item] = []
        sums: list[torch.Tensor] = [values[:0]]
        for count, group in by_count.items():
            chosen = values[torch.tensor([rows[item] for item in group])]
            sums.append(
                chosen[:, 0]
                if count == 1
                else self.semiring.join(chosen, 1, self.numbers)
            )
            items.extend(group)
        return items, torch.cat(sums)

    def first(
        self, items: list[Item], weights: list[torch.Tensor]
    ) -> tuple[list[Item], torch.Tensor]:
        """What the first round adds.

        Parameters
        ----------
        items : list of Item
            The input occurrences and the facts.
        weights : list of torch.Tensor
            Their weights.

        Returns
        -------
        tuple of list of Item and torch.Tensor
            The items with their weights, the premise-free rules' among
            them.
        """
        for rule, binding in self.chart.constants():
            found = self.record(rule, binding, ())
            if found is not None:
                _, weight, conclusion = found
                items.append(conclusion)
                weights.append(self.weights[weight])
        if not items:
            return [], self.current
        return self.summed(items, torch.stack(weights))

    def following(
        self, older: torch.Tensor, added: Mapping[int, int], sums: torch.Tensor
    ) -> tuple[list[Item], torch.Tensor]:
        """What a round adds: the derivations one higher than the last round's.

        Parameters
        ----------
        older : torch.Tensor
            The chart's weights before the last round. An item it does not
            reach was not in the chart.
        added : Mapping[int, int]
            The place in ``sums`` of each item the last round added to, by
            its place in the chart.
        sums : torch.Tensor
            What the last round added.

        Returns
        -------
        tuple of list of Item and torch.Tensor
            The items with the weights the round adds.
        """
        known = len(older)
        last = known
        current = last + len(sums)
        weights = current + len(self.current)
        touched = sorted({use for place in added for use in self.uses.get(place, ())})
        factors: dict[int, list[list[int]]] = defaultdict(list)
        conclusions: dict[int, list[Item]] = defaultdict(list)
        for index in touched:
            premises, weight, conclusion = self.instances[index]
            for pivot, premise in enumerate(premises):
                if premise not in added:
                    continue
                if any(place >= known for place in premises[:pivot]):
                    break
                self.context.spend_step()
                factors[len(premises)].append(
                    [
                        *premises[:pivot],
                        last + added[premise],
                        *(current + place for place in premises[pivot + 1 :]),
                        weights + weight,
                    ]
                )
                conclusions[len(premises)].append(conclusion)
        if not factors:
            return [], self.current[:0]
        pool = torch.cat([older, sums, self.current, torch.stack(self.weights)])
        products: list[torch.Tensor] = []
        for rows in factors.values():
            columns = pool[torch.tensor(rows)].unbind(1)
            product = columns[0]
            for column in columns[1:]:
                product = self.semiring.times(product, column, self.numbers)
            products.append(product)
        return self.summed(
            [item for group in conclusions.values() for item in group],
            torch.cat(products),
        )

    def merge(
        self, items: list[Item], sums: torch.Tensor
    ) -> tuple[dict[int, int], list[Item]]:
        """Add a round's additions to the chart's weights.

        Parameters
        ----------
        items : list of Item
            The items the round adds to.
        sums : torch.Tensor
            What it adds to each.

        Returns
        -------
        tuple of dict of int to int and list of Item
            The place in ``sums`` of each item's addition, by the item's
            place in the chart, and the items the round is the first to
            add to, in listing order, for `admit` to place.
        """
        size = len(self.items)
        added = {
            self.places[item]: row
            for row, item in enumerate(items)
            if item in self.places
        }
        entering = sorted(
            (row for row, item in enumerate(items) if item not in self.places),
            key=lambda row: self.place(
                self.term_of(items[row]), self.adapter.item_type
            ),
        )
        pool = [self.current, sums]
        chosen = list(range(size))
        if added:
            pairs = torch.stack(
                [
                    self.current[torch.tensor(list(added))],
                    sums[torch.tensor(list(added.values()))],
                ],
                1,
            )
            pool.append(self.semiring.join(pairs, 1, self.numbers))
            for row, place in enumerate(added):
                chosen[place] = size + len(items) + row
        chosen.extend(size + row for row in entering)
        self.current = torch.cat(pool)[torch.tensor(chosen, dtype=torch.int64)]
        added.update((size + place, row) for place, row in enumerate(entering))
        return added, [items[row] for row in entering]

    def settle(self, items: list[Item], weights: list[torch.Tensor]) -> _Stop:
        """Iterate until a round adds nothing or two charts agree.

        Parameters
        ----------
        items : list of Item
            The input occurrences and the facts.
        weights : list of torch.Tensor
            Their weights.

        Returns
        -------
        tuple of bool and torch.Tensor
            Whether the stop certifies the chart, and the largest distance
            of two weights of one item in the last two charts.
        """
        older = self.current
        items, sums = self.first(items, weights)
        added, entering = self.merge(items, sums)
        self.admit(entering)
        height = 1
        while True:
            height += 1
            items, more = self.following(older, added, sums)
            if not items:
                return True, self.numbers.number("real", 0.0)
            older, sums = self.current, more
            added, entering = self.merge(items, sums)
            self.admit(entering)
            if entering:
                continue
            distances, agree = self.compared(older, self.current)
            if agree and (self.semiring.exact or height > len(self.items)):
                return self.semiring.exact, distances.max()

    def compared(
        self, left: torch.Tensor, right: torch.Tensor
    ) -> tuple[torch.Tensor, bool]:
        """How far apart two charts of the same items are.

        Parameters
        ----------
        left, right : torch.Tensor
            Their weights.

        Returns
        -------
        tuple of torch.Tensor and bool
            The distance of each item's two weights, zero for equal ones so
            that two equal infinities are at distance zero, and whether
            every pair is equal or, in rounded arithmetic, within the
            declared tolerance.
        """
        one, other = self.numbers.real_of(left), self.numbers.real_of(right)
        same = one == other
        distances = torch.where(same, torch.zeros_like(one), torch.abs(one - other))
        agrees = same
        if self.adapter.tolerance and not self.semiring.exact:
            agrees = same | (distances <= self.adapter.tolerance)
        return distances, all(_host(agrees, "a chart's agreement across a round"))

    # -- answers --------------------------------------------------------

    def lexical(self, tokens: HeldValue) -> tuple[list[Item], list[torch.Tensor]]:
        """The occurrences a sentence yields.

        Parameters
        ----------
        tokens : HeldValue
            The sentence.

        Returns
        -------
        tuple of list of Item and list of torch.Tensor
            For each token in turn, the span of each entry of that token,
            with the entry's weight.

        Raises
        ------
        InvalidHandlerError
            If the value is no sentence.
        """
        assert self.adapter.lexicon is not None
        if not isinstance(tokens, tuple):
            raise InvalidHandlerError("a deduction chart expected a sentence")
        entries: dict[str, list[int]] = defaultdict(list)
        for index, (word, _) in enumerate(self.adapter.lexicon):
            entries[word].append(index)
        computations = dict(self.adapter.entry_weights)
        types = self.terms.fields(_SPAN)[2:]
        items: list[Item] = []
        weights: list[torch.Tensor] = []
        for position, token in enumerate(tokens):
            self.context.spend_step()
            for index in entries.get(token, ()):
                computation = computations.get(index)
                weight = (
                    0 if computation is None else self._computed(computation, (), None)
                )
                if weight is None:
                    continue
                _, values = self.adapter.lexicon[index]
                # An entry writes a numeral inside a term as a number,
                # which the translation reads as the rules write it.
                fields = (
                    self.terms.read(
                        self.terms.write_value(value, type_, self.numbers), type_
                    )
                    for value, type_ in zip(values, types, strict=True)
                )
                items.append(self.interned((_SPAN, position, position + 1, *fields)))
                weights.append(self.weights[weight])
        return items, weights

    def occurrences(
        self, axioms: HeldValue, given: HeldValue
    ) -> tuple[list[Item], list[torch.Tensor]]:
        """The input occurrences of a deduction without a lexicon.

        Parameters
        ----------
        axioms : HeldValue
            The items.
        given : HeldValue
            Their weights.

        Returns
        -------
        tuple of list of Item and list of torch.Tensor
            The items and the weights, in input order.

        Raises
        ------
        InvalidHandlerError
            If they are not as many items as weights.
        """
        weights = (
            list(given.unbind(0)) if isinstance(given, torch.Tensor) else given or ()
        )
        if (
            not isinstance(axioms, tuple)
            or not isinstance(weights, list | tuple)
            or len(axioms) != len(weights)
        ):
            raise InvalidHandlerError("a deduction chart expected weighted axioms")
        items: list[Item] = []
        for axiom in axioms:
            self.context.spend_step()
            items.append(self.item_of(axiom))
        return items, list(weights)

    def facts(
        self, rows: HeldValue, type_: TypeExpr
    ) -> tuple[list[Item], list[torch.Tensor]]:
        """The occurrences of a weighted fact list.

        Parameters
        ----------
        rows : HeldValue
            The list.
        type_ : TypeExpr
            Its type.

        Returns
        -------
        tuple of list of Item and list of torch.Tensor
            The items and their weights, one occurrence a row.

        Raises
        ------
        InvalidHandlerError
            If the value is no list of weighted items of the deduction.
        """
        assert self.adapter.facts is not None
        empty, entry = self.adapter.facts
        items: list[Item] = []
        weights: list[torch.Tensor] = []
        while (
            isinstance(rows, RuntimeConstructor)
            and rows.constructor == entry
            and rows.result_type == type_
            and len(rows.fields) == 3
        ):
            self.context.spend_step()
            item, weight, rows = rows.fields
            if not isinstance(weight, torch.Tensor):
                break
            items.append(self.item_of(item))
            weights.append(weight)
        if (
            not isinstance(rows, RuntimeConstructor)
            or rows.constructor != empty
            or rows.result_type != type_
            or rows.fields
        ):
            raise InvalidHandlerError("a deduction chart expected its fact list")
        return items, weights

    def answer(self, arguments: tuple[HeldValue, ...], type_: TypeExpr) -> HeldValue:
        """Settle the chart over an input and answer the query.

        Parameters
        ----------
        arguments : tuple of HeldValue
            The input, and the fact list for a listing.
        type_ : TypeExpr
            The type of the value the query answers.

        Returns
        -------
        HeldValue
            The value, whether the stop certifies it, and the distance of
            the last two charts.
        """
        inputs = arguments if self.adapter.facts is None else arguments[:-1]
        items, weights = (
            self.occurrences(*inputs)
            if self.adapter.lexicon is None
            else self.lexical(*inputs)
        )
        if self.adapter.facts is not None:
            more, given = self.facts(arguments[-1], type_)
            items, weights = [*items, *more], [*weights, *given]
        first = inputs[0]
        assert isinstance(first, tuple)
        certified, residual = self.settle(items, weights)
        listed = [
            place
            for place, item in enumerate(self.items)
            if self.adapter.mode == "items" or self.is_goal(item, len(first))
        ]
        return (
            self.goal(listed)
            if self.adapter.facts is None
            else self.rows(listed, self.adapter.facts, type_),
            self.numbers.number("truth", certified),
            residual,
        )

    def goal(self, places: list[int]) -> torch.Tensor:
        """The sum of some items' weights.

        Parameters
        ----------
        places : list of int
            The items' places in the chart.

        Returns
        -------
        torch.Tensor
            Their sum, the semiring's zero for none.
        """
        if not places:
            return self.zero
        return self.semiring.join(self.current[torch.tensor(places)], 0, self.numbers)

    def rows(
        self,
        places: list[int],
        constructors: tuple[ConstructorId, ConstructorId],
        type_: TypeExpr,
    ) -> RuntimeConstructor:
        """Some items with their weights, as a weighted fact list.

        Parameters
        ----------
        places : list of int
            The items' places in the chart, in listing order.
        constructors : tuple of ConstructorId and ConstructorId
            The empty and the nonempty constructor of the list.
        type_ : TypeExpr
            The list's type.

        Returns
        -------
        RuntimeConstructor
            The list.
        """
        empty, entry = constructors
        result = RuntimeConstructor(
            constructor=empty, static_arguments=(), fields=(), result_type=type_
        )
        for place in reversed(places):
            item = self.terms.write(self.term_of(self.items[place]), self.numbers)
            result = RuntimeConstructor(
                constructor=entry,
                static_arguments=(),
                fields=(item, self.current[place], result),
                result_type=type_,
            )
        return result


def _host(values: torch.Tensor, what: str) -> list[bool]:
    """Truth values that select what a run does next, as host values.

    Parameters
    ----------
    values : torch.Tensor
        A vector of truth values.
    what : str
        What they decide, for the diagnostic.

    Returns
    -------
    list of bool
        The values.

    Raises
    ------
    PositionDependentControl
        If, over many positions, one depends on the position.
    """
    if depends_on_position(values):
        raise PositionDependentControl(what)
    return values.tolist()


def _answer_type(adapter: DeductionChart, families: Sequence[FamilyDecl]) -> TypeExpr:
    """The type of the value a chart query answers.

    Parameters
    ----------
    adapter : DeductionChart
        The chart.
    families : Sequence[FamilyDecl]
        The module's families.

    Returns
    -------
    TypeExpr
        The semiring's carrier, or the type of the weighted fact list.
    """
    if adapter.facts is None:
        return adapter.semiring.carrier
    listed = next(
        family for family in families if set(adapter.facts) == set(family.constructors)
    )
    return TypeApplication(constructor=listed.type_constructor, arguments=())


def chart_handler(
    definition: HandlerDef,
    operation: OperationId,
    adapter: DeductionChart,
    constructors: Sequence[ConstructorDecl],
    families: Sequence[FamilyDecl],
) -> RuntimeHandler:
    """Attach the indexed chart to its query.

    Parameters
    ----------
    definition : HandlerDef
        The checked handler declaration.
    operation : OperationId
        The operation it answers.
    adapter : DeductionChart
        The chart.
    constructors : Sequence[ConstructorDecl]
        The module's constructors.
    families : Sequence[FamilyDecl]
        The module's families.

    Returns
    -------
    RuntimeHandler
        The handler.
    """
    terms = _terms(
        adapter,
        {declaration.id: declaration for declaration in constructors},
        {family.id: family for family in families},
    )
    presentation = _presentation(adapter)
    quotient = presentation.quotient
    answer = _answer_type(adapter, families)

    def query(
        request: RuntimeRequest, _resume: Resumption, context: ClauseContext
    ) -> TailResume:
        """Settle the chart over the request's input.

        Parameters
        ----------
        request : RuntimeRequest
            The input, the fact list of a listing, and the table of
            production weights when the query takes one.
        _resume : Resumption
            The continuation; a tail resumption answers.
        context : ClauseContext
            The run's numbers and fuel, and the module the weights are
            computed in.

        Returns
        -------
        TailResume
            The value, whether the stop certifies it, and the distance of
            the last two charts.
        """
        taken = len(request.arguments) - (adapter.productions is not None)
        with (
            normalizing(presentation, terms, context),
            nullcontext() if quotient is None else quotient.metered(context.spend_step),
        ):
            settling = _Settling(adapter, terms, context, request.arguments[taken:])
            return TailResume(value=settling.answer(request.arguments[:taken], answer))

    return RuntimeHandler(
        definition=definition,
        clauses={
            operation: RuntimeClause(
                invoke=query,
                result_validator=lambda value: (
                    isinstance(value, tuple) and len(value) == 3
                ),
            )
        },
        duplicable_context=True,
    )


__all__ = ["chart_handler", "validate_chart"]
