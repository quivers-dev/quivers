"""Canonical items and premise members of a deduction modulo structural laws.

A chart elaborated from a deduction taken modulo structural laws keeps one
entry per class of items, under the class's canonical member, and matches
a rule's premise against a chart item through the premise instances of its
distinct matches. Both come from the presentation's laws through a foreign
handler: `quotient_handler` answers them on runtime items, and
`validate_quotient` checks the handler's declared interface against the
module, including after wire decoding.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

from quivers.qiec._deduction_terms import DeductionTerms
from quivers.qiec._deduction_witness import _ItemBridge, _Malformed
from quivers.qiec.checking import KernelError, KernelRegistry
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.effects import HandlerDef, ResumptionGrade
from quivers.qiec.evaluator import (
    ClauseContext,
    Resumption,
    RuntimeClause,
    RuntimeConstructor,
    RuntimeHandler,
    RuntimeRequest,
    TailResume,
)
from quivers.qiec.foreign import DeductionQuotient
from quivers.qiec.identifiers import OperationId
from quivers.qiec.numbers import host_index
from quivers.qiec.rules import (
    Ground,
    Item,
    RulePresentation,
    canonical_arguments,
    deferred_judgment_matches,
)
from quivers.qiec.types import INT, TypeApplication

__all__ = ["quotient_handler", "validate_quotient"]


def _list_type(adapter: DeductionQuotient, registry: KernelRegistry) -> TypeApplication:
    """The item list type a members query answers.

    Parameters
    ----------
    adapter : DeductionQuotient
        The adapter.
    registry : KernelRegistry
        The module's declarations.

    Returns
    -------
    TypeApplication
        The list family, applied.

    Raises
    ------
    KernelError
        If the constructors are not the empty list and an entry holding an
        item and the rest of the list.
    """
    empty = registry.constructors.get(adapter.empty)
    entry = registry.constructors.get(adapter.entry)
    family = None if empty is None else registry.families.get(empty.family)
    if empty is None or entry is None or family is None:
        raise KernelError("invalid deduction quotient item list", "qiec-foreign")
    applied = TypeApplication(constructor=family.type_constructor, arguments=())
    if (
        family.constructors != (adapter.empty, adapter.entry)
        or family.parameters
        or family.indices
        or empty.fields
        or tuple(field.type for field in entry.fields) != (adapter.item_type, applied)
    ):
        raise KernelError("invalid deduction quotient item list", "qiec-foreign")
    return applied


def validate_quotient(
    definition: HandlerDef, adapter: DeductionQuotient, registry: KernelRegistry
) -> None:
    """Check a quotient handler's interface against the module.

    Parameters
    ----------
    definition : HandlerDef
        The handler.
    adapter : DeductionQuotient
        Its declared semantics.
    registry : KernelRegistry
        The module's declarations.

    Raises
    ------
    KernelError
        If the item family, the list family or the operation's type does
        not fit the mode.
    """
    presentation = adapter.presentation
    if not isinstance(presentation, RulePresentation) or presentation.quotient is None:
        raise KernelError(
            "a deduction quotient requires structural laws", "qiec-foreign"
        )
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
        raise KernelError("invalid deduction quotient item family", "qiec-foreign")
    terms = DeductionTerms(
        adapter.item_type,
        adapter.item_constructors,
        adapter.data_types,
        registry.constructors,
        registry.families,
    )
    terms.validate(presentation.name, item)
    terms.check_presentation(presentation)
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
            "a deduction quotient handles one linear query", "qiec-foreign"
        )
    (operation,) = interface.operations
    arguments = tuple(argument.type for argument in operation.arguments)
    if adapter.mode == "canonical":
        expected = ((adapter.item_type,), adapter.item_type)
    else:
        expected = ((adapter.item_type, INT, INT), _list_type(adapter, registry))
    if operation.telescope or (arguments, operation.result_type) != expected:
        raise KernelError(
            "invalid deduction quotient operation signature", "qiec-foreign"
        )


def quotient_handler(
    definition: HandlerDef,
    operation: OperationId,
    adapter: DeductionQuotient,
    declarations: Sequence[ConstructorDecl],
    families: Sequence[FamilyDecl],
) -> RuntimeHandler:
    """Answer canonical items or premise members on runtime items.

    Parameters
    ----------
    definition : HandlerDef
        The checked handler declaration.
    operation : OperationId
        The operation it resolves.
    adapter : DeductionQuotient
        The mode, the presentation and the item mapping.
    declarations : Sequence[ConstructorDecl]
        The module's constructors.
    families : Sequence[FamilyDecl]
        The module's families.

    Returns
    -------
    RuntimeHandler
        The handler.
    """
    bridge = _ItemBridge(
        adapter,
        {declaration.id: declaration for declaration in declarations},
        {family.id: family for family in families},
    )
    presentation = cast(RulePresentation, adapter.presentation)
    quotient = presentation.quotient
    assert quotient is not None
    result_type = definition.output_type
    assert isinstance(result_type, TypeApplication)

    def write(item: Item, context: ClauseContext) -> RuntimeConstructor:
        """Reify an item at the runtime item type.

        Parameters
        ----------
        item : Item
            The item.
        context : ClauseContext
            The numeric domain.

        Returns
        -------
        RuntimeConstructor
            The item value.
        """
        return bridge.write(bridge.term_of(item), context.attachments.numbers)

    def run(
        request: RuntimeRequest, _resume: Resumption, context: ClauseContext
    ) -> TailResume:
        """Answer one request.

        Parameters
        ----------
        request : RuntimeRequest
            The item, and for a members query the rule and premise.
        _resume : Resumption
            The continuation; a tail resumption answers.
        context : ClauseContext
            The numeric domain and fuel.

        Returns
        -------
        TailResume
            The canonical item, or the list of premise instances.

        Raises
        ------
        KernelError
            If the item is not one of the deduction's, or the rule or
            premise is out of range.
        """
        context.spend_step()
        with quotient.metered(context.spend_step):
            return _answer(request, context)

    def _answer(request: RuntimeRequest, context: ClauseContext) -> TailResume:
        """Answer one request while the quotient's work spends the run's fuel.

        Parameters
        ----------
        request : RuntimeRequest
            The item, and for a members query the rule and premise.
        context : ClauseContext
            The numeric domain and fuel.

        Returns
        -------
        TailResume
            The canonical item, or the list of premise instances.

        Raises
        ------
        KernelError
            If the item is not one of the deduction's, or the rule or
            premise is out of range.
        """
        try:
            item = bridge.read_item(request.arguments[0])
        except _Malformed as error:
            raise KernelError(str(error), "qiec-run-evaluation") from error
        if adapter.mode == "canonical":
            canonical = Item(
                family=item.family,
                arguments=canonical_arguments(quotient, item.arguments),
            )
            return TailResume(value=write(canonical, context))
        rule_index, premise_index = (
            host_index(value, "deduction quotient index")
            for value in request.arguments[1:]
        )
        if not 0 <= rule_index < len(presentation.rules):
            raise KernelError(
                "deduction quotient rule out of range", "qiec-run-evaluation"
            )
        rule = presentation.rules[rule_index]
        if not 0 <= premise_index < rule.arity:
            raise KernelError(
                "deduction quotient premise out of range", "qiec-run-evaluation"
            )
        judgment = rule.premises[premise_index].judgment
        # The premise is matched alone, before the premises that bind the
        # variables of an instantiation it computes, so such an
        # instantiation is set aside; the chart checks it when it matches
        # the member against the premise with the rule's full binding.
        members: list[Item] = []
        for _, match, _ in deferred_judgment_matches(
            quotient, judgment, item, premise=True
        ):
            assert match is not None and isinstance(match.member, tuple)
            members.append(
                Item(
                    family=judgment.family,
                    arguments=cast(tuple[Ground, ...], match.member[1:]),
                )
            )
        value = RuntimeConstructor(
            constructor=adapter.empty,
            static_arguments=(),
            fields=(),
            result_type=result_type,
        )
        for member in reversed(members):
            context.spend_step()
            value = RuntimeConstructor(
                constructor=adapter.entry,
                static_arguments=(),
                fields=(write(member, context), value),
                result_type=result_type,
            )
        return TailResume(value=value)

    return RuntimeHandler(
        definition=definition,
        clauses={
            operation: RuntimeClause(
                invoke=run,
                result_validator=lambda value: (
                    isinstance(value, RuntimeConstructor)
                    and value.result_type
                    == (
                        adapter.item_type
                        if adapter.mode == "canonical"
                        else result_type
                    )
                ),
            )
        },
        duplicable_context=True,
    )
