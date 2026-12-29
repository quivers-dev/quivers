"""Run the Boolean support of a checked deduction with an indexed agenda."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from functools import cache

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE
from quivers.qiec._ground_values import ground_application
from quivers.qiec._models import QiecModel
from quivers.qiec._search_order import SearchOrder, take_open
from quivers.qiec.canonical import tensor_type
from quivers.qiec.checking import KernelError, KernelRegistry
from quivers.qiec.declarations import ConstructorDecl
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
from quivers.qiec.foreign import DeductionBooleanChart
from quivers.qiec.identifiers import FamilyId, OperationId
from quivers.qiec.kinds import NAT, IndexBinder, TextSort
from quivers.qiec.names import MEMBER_SEPARATOR, member_name
from quivers.qiec.numbers import NumberDomain, decide, host_index
from quivers.qiec.rules import (
    Ground,
    Item,
    Rule,
    RulePresentation,
    evaluate_index,
)
from quivers.qiec.types import (
    BOOL,
    INT,
    STRING,
    IndexConstructor,
    IndexInstantiation,
    IndexLiteral,
    IndexVariable,
    TypeApplication,
    TypeExpr,
    scalar_sort_type,
)
from quivers.stochastic.indexed import IndexedChart

_SPAN = "span"
_TERM = "_term"

type StructuralPlace = int | tuple[StructuralPlace, ...]


class BooleanInference(QiecModel):
    """One admitted rule instance, with the premises in source order.

    Parameters
    ----------
    rule : Rule
        The checked presentation rule that produced the item.
    binding : Mapping[str, Ground]
        The ground substitution shared by the premises and conclusion.
    premises : tuple[Item, ...]
        The admitted premise items in source order.
    """

    rule: Rule = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    binding: Mapping[str, Ground] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    premises: tuple[Item, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


@cache
def chart_depth(term: Ground) -> int:
    """Measure a ground conclusion against a deduction's depth bound.

    Parameters
    ----------
    term : Ground
        The conclusion or one of its subterms.

    Returns
    -------
    int
        The constructor depth. A span measures its category, and a binder
        level or a nullary term has depth zero.
    """
    if isinstance(term, (int, str)):
        return 0
    label, fields = ground_application(term)
    if label == _SPAN:
        return chart_depth(fields[2])
    if label == "bound" or not fields:
        return 0
    return 1 + max(map(chart_depth, fields))


def boolean_discoveries[T](
    chart: IndexedChart,
    inputs: Iterable[tuple[Item, T]],
    allows: Callable[[Item], bool],
    spend_step: Callable[[], None],
    *,
    order: SearchOrder,
    spend_trigger: Callable[[], None] | None = None,
) -> Iterator[tuple[Item, T | BooleanInference]]:
    """Discover supported items once, after discovering all their premises.

    Parameters
    ----------
    chart : IndexedChart
        The initially empty chart used to match rules to admitted items.
    inputs : Iterable[tuple[Item, T]]
        Ground input items with caller-provided evidence.
    allows : Callable[[Item], bool]
        Decide whether to admit a newly inferred conclusion.
    spend_step : Callable[[], None]
        Charge a conclusion or agenda step.
    order : SearchOrder
        Which open item to take next.
    spend_trigger : Callable[[], None] or None
        Optionally charge trying a rule at one premise position.

    Yields
    ------
    tuple[Item, T or BooleanInference]
        Each item and its first input occurrence or successful rule match.
    """
    agenda: deque[Item] = deque()
    seen: set[Item] = set()
    admitted: set[Item] = set()

    def conclude(
        inference: BooleanInference,
    ) -> Iterator[tuple[Item, BooleanInference]]:
        """Admit the conclusion of a matched rule if it is new and allowed.

        Parameters
        ----------
        inference : BooleanInference
            The rule instance with all its premises previously discovered.

        Yields
        ------
        tuple[Item, BooleanInference]
            The new conclusion and the edge that proves it, if admitted.
        """
        spend_step()
        conclusion = chart.items.intern(
            inference.rule.conclusion.family,
            tuple(
                evaluate_index(term, inference.binding)
                for term in inference.rule.conclusion.arguments
            ),
        )
        if conclusion not in seen and allows(conclusion):
            seen.add(conclusion)
            agenda.append(conclusion)
            yield conclusion, inference

    for item, source in inputs:
        if item not in seen:
            seen.add(item)
            agenda.append(item)
            yield item, source
    for rule, constant in chart.constants():
        yield from conclude(BooleanInference(rule=rule, binding=constant, premises=()))
    by_premise = chart.presentation.rules_by_premise
    while agenda:
        spend_step()
        item = take_open(agenda, order)
        admitted.add(item)
        chart.add(item)
        for rule, position in by_premise.get(item.family, ()):
            if spend_trigger is not None:
                spend_trigger()
            for binding, premises in chart.instances(
                rule, position, item, admitted.__contains__
            ):
                yield from conclude(
                    BooleanInference(rule=rule, binding=binding, premises=premises)
                )


def validate_boolean_chart(
    definition: HandlerDef, adapter: DeductionBooleanChart, registry: KernelRegistry
) -> None:
    """Check the nominal bridge for the chart's inputs, terms and output rows.

    Parameters
    ----------
    definition, adapter
        The handler and the chart it implements.
    registry
        The enclosing module's declarations.

    Raises
    ------
    KernelError
        If the types do not preserve the chart's items or the query interface.
    """
    constructors = registry.constructors
    item_type = adapter.item_type
    lookup = dict(adapter.item_constructors)
    owner = item_type.constructor.name.removesuffix(f"{MEMBER_SEPARATOR}Item")
    if len(lookup) != len(adapter.item_constructors):
        raise KernelError(
            "indexed Boolean chart repeats an item constructor", "qiec-duplicate"
        )

    def fields(name: str) -> tuple[TypeExpr, ...]:
        """Read the types of a presentation symbol's nominal fields.

        Parameters
        ----------
        name
            A constructor symbol used by the presentation.

        Returns
        -------
        tuple of TypeExpr
            The constructor's ordered field types.

        Raises
        ------
        KernelError
            If the symbol does not map to an outer constructor.
        """
        if name not in lookup:
            raise KernelError(
                f"indexed Boolean chart does not declare item {name!r}", "qiec-unbound"
            )
        return tuple(field.type for field in constructors[lookup[name]].fields)

    for name, identity in lookup.items():
        declaration = constructors.get(identity)
        family = (
            None if declaration is None else registry.families.get(declaration.family)
        )
        if (
            declaration is None
            or family is None
            or declaration.name != member_name(owner, name)
            or declaration.telescope
            or declaration.result_indices
            or family.parameters
            or family.indices
            or item_type
            != TypeApplication(constructor=family.type_constructor, arguments=())
            or any(field.type not in (INT, item_type) for field in declaration.fields)
        ):
            raise KernelError(
                "indexed Boolean chart has an invalid item constructor", "qiec-foreign"
            )
    item_family = constructors[lookup[_SPAN]].family if _SPAN in lookup else None
    if item_family is None or set(registry.families[item_family].constructors) != set(
        lookup.values()
    ):
        raise KernelError(
            "indexed Boolean chart must preserve the whole item family", "qiec-foreign"
        )

    presentation = adapter.presentation
    assert isinstance(presentation, RulePresentation)
    forms = {form.name: form for form in presentation.judgments}
    span = forms.get(_SPAN)
    span_fields = fields(_SPAN)
    if (
        span is None
        or len(span_fields) not in (3, 4)
        or span_fields != (INT, INT, *((item_type,) * (len(span_fields) - 2)))
        or len(span.indices) != len(span_fields)
    ):
        raise KernelError(
            "indexed Boolean chart needs a lexical span judgment", "qiec-foreign"
        )
    for name, form in forms.items():
        expected = tuple(
            scalar_sort_type(binder.sort) or item_type for binder in form.indices
        )
        if (name != _TERM and fields(name) != expected) or (
            name == _TERM and expected != (item_type,)
        ):
            raise KernelError(
                "indexed Boolean chart changes a judgment's argument types",
                "qiec-foreign",
            )
    terms = [
        term
        for rule in presentation.rules
        for judgment in (
            rule.conclusion,
            *(premise.judgment for premise in rule.premises),
        )
        for term in judgment.arguments
    ]
    terms.extend(view.pattern for rule in presentation.rules for view in rule.views)
    while terms:
        term = terms.pop()
        if isinstance(term, IndexConstructor):
            if fields(term.name) != tuple(
                scalar_sort_type(argument.sort) or item_type
                for argument in term.arguments
            ):
                raise KernelError(
                    f"indexed Boolean chart changes the slots of {term.name!r}",
                    "qiec-foreign",
                )
            terms.extend(term.arguments)
        elif isinstance(term, IndexInstantiation):
            terms.extend((term.body, *term.values))
        elif (
            isinstance(term, IndexLiteral)
            and isinstance(term.value, str)
            and not isinstance(term.sort, TextSort)
        ):
            if fields(term.value):
                raise KernelError(
                    "indexed Boolean chart reads an applied item as an atom",
                    "qiec-foreign",
                )

    output = definition.output_type
    nil, cons = constructors.get(adapter.empty), constructors.get(adapter.entry)
    family = None if cons is None else registry.families.get(cons.family)
    if (
        nil is None
        or cons is None
        or family is None
        or nil.family != cons.family
        or nil.fields
        or nil.telescope
        or cons.telescope
        or family.parameters
        or family.indices
        or set(family.constructors) != {nil.id, cons.id}
        or output != definition.input_type
        or output != TypeApplication(constructor=family.type_constructor, arguments=())
        or tuple(field.type for field in cons.fields) != (item_type, BOOL, output)
    ):
        raise KernelError(
            "indexed Boolean chart has an invalid result family", "qiec-foreign"
        )
    interface = registry.effects[definition.effect.id]
    if (
        definition.telescope
        or definition.introduced.entries
        or interface.telescope
        or len(interface.operations) != 1
        or len(definition.clauses) != 1
        or definition.clauses[0].grade != ResumptionGrade.LINEAR
    ):
        raise KernelError(
            "indexed Boolean chart must handle one linear query", "qiec-foreign"
        )
    (operation,) = interface.operations
    if len(operation.telescope) != 1:
        raise KernelError(
            "indexed Boolean chart needs the sentence extent", "qiec-foreign"
        )
    (binder,) = operation.telescope
    if not isinstance(binder, IndexBinder) or binder.sort != NAT:
        raise KernelError(
            "indexed Boolean chart needs a Nat sentence extent", "qiec-foreign"
        )
    extent = IndexVariable(name=binder.name, sort=NAT)
    term_count = IndexLiteral(
        value=(len(span_fields) - 2) * len(adapter.words), sort=NAT
    )
    expected = (
        tensor_type(STRING, (extent,)),
        output,
        tensor_type(item_type, (term_count,)),
    )
    if tuple(argument.type for argument in operation.arguments) != expected or (
        operation.result_type != output
    ):
        raise KernelError(
            "indexed Boolean chart has an invalid query signature", "qiec-foreign"
        )


def boolean_chart_handler(
    definition: HandlerDef,
    operation: OperationId,
    adapter: DeductionBooleanChart,
    declarations: Sequence[ConstructorDecl],
) -> RuntimeHandler:
    """Attach the indexed Boolean support without enumerating derivations.

    Parameters
    ----------
    definition, operation
        The handler and the query operation it answers.
    adapter
        The checked rule presentation and its nominal item mapping.
    declarations
        The enclosing module's constructors.

    Returns
    -------
    RuntimeHandler
        The handler for the Boolean chart query.
    """
    by_name = dict(adapter.item_constructors)
    by_id = {identity: label for label, identity in by_name.items()}
    slots = {
        declaration.id: tuple(field.type == INT for field in declaration.fields)
        for declaration in declarations
        if declaration.id in by_id
    }
    presentation = adapter.presentation
    assert isinstance(presentation, RulePresentation)
    families = {form.name: form.id for form in presentation.judgments}
    labels = {identity: label for label, identity in families.items()}
    term_family = families.get(_TERM, FamilyId.derive(presentation.id, _TERM))
    span = families[_SPAN]
    term_count = len(slots[by_name[_SPAN]]) - 2
    output = definition.output_type
    positions = {
        label: position for position, (label, _) in enumerate(adapter.item_constructors)
    }

    def read(value: object) -> Ground:
        """Read one nominal item as a ground term.

        Parameters
        ----------
        value
            An item from the lexicon or an explicit fact.

        Returns
        -------
        Ground
            The term in the rule presentation's representation.

        Raises
        ------
        InvalidHandlerError
            If the value has a different family or a malformed constructor.
        """
        if (
            not isinstance(value, RuntimeConstructor)
            or value.constructor not in by_id
            or value.result_type != adapter.item_type
            or value.static_arguments
            or len(value.fields) != len(slots[value.constructor])
        ):
            raise InvalidHandlerError("indexed Boolean chart expected a checked item")
        label = by_id[value.constructor]
        if not value.fields:
            return label
        return (
            label,
            *(
                host_index(field, "indexed Boolean chart item field")
                if integer
                else read(field)
                for field, integer in zip(
                    value.fields, slots[value.constructor], strict=True
                )
            ),
        )

    def write(value: Ground, numbers: NumberDomain) -> RuntimeConstructor:
        """Reconstruct a nominal item from a ground term.

        Parameters
        ----------
        value
            The ground term of a goal item.
        numbers
            The run's domain for integer fields.

        Returns
        -------
        RuntimeConstructor
            The goal in the outer item family.
        """
        label, fields = ground_application(value)
        return RuntimeConstructor(
            constructor=by_name[label],
            static_arguments=(),
            fields=tuple(
                numbers.number("integer", field)
                if isinstance(field, int)
                else write(field, numbers)
                for field in fields
            ),
            result_type=adapter.item_type,
        )

    def place(value: Ground) -> StructuralPlace:
        """The place of a term in the structural order of items.

        Parameters
        ----------
        value
            A ground term.

        Returns
        -------
        StructuralPlace
            An integer itself, and an application its constructor's position
            in the family followed by the places of its fields.
        """
        if isinstance(value, int):
            return value
        label, fields = ground_application(value)
        return (positions[label], *(place(field) for field in fields))

    def query(
        request: RuntimeRequest, _resume: Resumption, context: ClauseContext
    ) -> TailResume:
        """Close the combined lexical and explicit facts under the rules.

        Parameters
        ----------
        request
            The tokens, extra facts and checked lexical templates.
        _resume
            The continuation resumed by the returned answer.
        context
            The enclosing run's fuel and number domain.

        Returns
        -------
        TailResume
            The supported goals, each with Boolean weight true.

        Raises
        ------
        InvalidHandlerError
            If the request's tensors or fact constructors are malformed.
        """
        tokens, facts, terms = request.arguments
        if (
            not isinstance(tokens, tuple)
            or not isinstance(terms, tuple)
            or (len(terms) != term_count * len(adapter.words))
        ):
            raise InvalidHandlerError("malformed indexed Boolean chart query")

        chart = IndexedChart(presentation)

        def term_of(item: Item) -> Ground:
            """Recover the constructor tree represented by a chart item.

            Parameters
            ----------
            item
                The ground judgment.

            Returns
            -------
            Ground
                The judgment's term or its head with its arguments.
            """
            if item.family == term_family:
                return item.arguments[0]
            label = labels[item.family]
            return (label, *item.arguments) if item.arguments else label

        inputs: list[tuple[Item, None]] = []

        lexicon: dict[str, list[tuple[Ground, ...]]] = defaultdict(list)
        for position, word in enumerate(adapter.words):
            fields = terms[position * term_count : (position + 1) * term_count]
            lexicon[word].append(tuple(read(field) for field in fields))
        for position, token in enumerate(tokens):
            context.spend_step()
            for fields in lexicon.get(token, ()):
                inputs.append(
                    (chart.items.intern(span, (position, position + 1, *fields)), None)
                )
        while (
            isinstance(facts, RuntimeConstructor)
            and facts.constructor == adapter.entry
            and facts.result_type == output
            and not facts.static_arguments
            and len(facts.fields) == 3
        ):
            context.spend_step()
            item, truth, facts = facts.fields
            if decide(truth, "indexed Boolean chart fact"):
                ground = read(item)
                label, fields = ground_application(ground)
                family = families.get(label)
                if family is None:
                    family, fields = term_family, (ground,)
                inputs.append((chart.items.intern(family, fields), None))
        if (
            not isinstance(facts, RuntimeConstructor)
            or facts.constructor != adapter.empty
            or facts.result_type != output
            or facts.static_arguments
            or facts.fields
        ):
            raise InvalidHandlerError(
                "indexed Boolean chart expected its nominal fact list"
            )

        # Taking the earliest item first discovers an item from premises of
        # the earliest round that concludes it, which the listing reads.
        rounds: dict[Item, int] = {}
        for item, source in boolean_discoveries(
            chart,
            inputs,
            lambda item: (
                adapter.depth is None or chart_depth(term_of(item)) <= adapter.depth
            ),
            context.spend_step,
            order="earliest",
        ):
            premises = () if source is None else source.premises
            rounds[item] = 1 + max((rounds[premise] for premise in premises), default=0)
        seen = sorted(rounds, key=lambda item: (rounds[item], place(term_of(item))))

        result = RuntimeConstructor(
            constructor=adapter.empty,
            static_arguments=(),
            fields=(),
            result_type=output,
        )
        numbers = context.attachments.numbers
        truth = numbers.number("truth", True)
        for item in reversed(seen):
            ground = term_of(item)
            label, fields = ground_application(ground)
            if label == _SPAN and fields[:2] != (0, len(tokens)):
                continue
            if adapter.start not in (None, label) and not (
                label == _SPAN and fields[2] == adapter.start
            ):
                continue
            result = RuntimeConstructor(
                constructor=adapter.entry,
                static_arguments=(),
                fields=(write(ground, numbers), truth, result),
                result_type=output,
            )
        return TailResume(value=result)

    return RuntimeHandler(
        definition=definition,
        clauses={
            operation: RuntimeClause(
                invoke=query,
                result_validator=lambda value: (
                    isinstance(value, RuntimeConstructor)
                    and value.result_type == output
                ),
            )
        },
        duplicable_context=True,
    )
