"""Finite Boolean witnesses and replay against their checked rule presentation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import didactic.api as dx

from quivers.qiec._boolean_chart import (
    BooleanInference,
    _application,
    boolean_discoveries,
)
from quivers.qiec.canonical import tensor_type
from quivers.qiec.checking import CheckContext, KernelError, KernelRegistry, infer_value
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl, FieldDef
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
from quivers.qiec.foreign import DeductionQuotient, DeductionWitness
from quivers.qiec.identifiers import ConstructorId, FamilyId, OperationId
from quivers.qiec.kinds import NAT, IndexBinder, UserIndexSort
from quivers.qiec.names import member_name
from quivers.qiec.numbers import NumberDomain, decide, host_index
from quivers.qiec.structural_laws import (
    ITEM_ROOT,
    Occurrence,
    StructuralStep,
    item_pattern,
)
from quivers.qiec.rules import (
    Binding,
    Derivation,
    Ground,
    Hole,
    Item,
    OpenDerivation,
    Rule,
    RuleError,
    RulePresentation,
    _item_type,
    canonical_arguments,
    check_derivation,
    evaluate_index,
    judgment_matches,
    match_index,
)
from quivers.qiec.terms import ConstructorValue, LiteralValue, Value
from quivers.qiec.types import (
    BOOL,
    INT,
    STRING,
    IndexConstructor,
    IndexLiteral,
    IndexVariable,
    TypeApplication,
    TypeExpr,
)
from quivers.stochastic.indexed import (
    IndexedChart,
    index_variables_of,
    side_condition_holds,
)


if TYPE_CHECKING:
    from quivers.qiec.module import QiecModule


type _InputEvidence = tuple[str, tuple[int, ...]]
type _Evidence = BooleanInference | _InputEvidence
type _Path = tuple[_Path, int] | None


def supports_witness(presentation: RulePresentation) -> bool:
    """Recognize range-restricted unit rules over ground item judgments.

    Parameters
    ----------
    presentation : RulePresentation
        The checked rules and their judgment forms.

    Returns
    -------
    bool
        Whether the rules fit the finite Boolean witness adapter.
    """
    return not presentation.equations and all(
        rule.weight is None
        and not rule.values
        and not any(premise.hypotheses for premise in rule.premises)
        and {binder.name for binder in rule.telescope}
        == index_variables_of(
            tuple(
                term for premise in rule.premises for term in premise.judgment.arguments
            )
        )
        and all(
            isinstance(binder, IndexBinder)
            and (binder.sort == NAT or isinstance(binder.sort, UserIndexSort))
            for binder in rule.telescope
        )
        for rule in presentation.rules
    )


def _presentation(adapter: DeductionWitness) -> RulePresentation:
    """Read and validate the adapter's rule presentation.

    Parameters
    ----------
    adapter : DeductionWitness
        The serialized query or replay descriptor.

    Returns
    -------
    RulePresentation
        The eligible checked rule presentation.

    Raises
    ------
    KernelError
        If the adapter does not carry supported unit rules.
    """
    if not isinstance(adapter.presentation, RulePresentation) or not supports_witness(
        adapter.presentation
    ):
        raise KernelError("finite witnesses require ordinary unit rules")
    return adapter.presentation


def rule_member(rule: Rule) -> str:
    """Give the rule a source-addressable nominal certificate constructor.

    Parameters
    ----------
    rule : Rule
        The checked source rule or expanded schema instance.

    Returns
    -------
    str
        The member name used for this rule in a certificate family.
    """
    return "certificate_rule_" + rule.name.replace("@", "__")


def _type(family: FamilyDecl) -> TypeApplication:
    """Form the application of an unindexed nominal family.

    Parameters
    ----------
    family : FamilyDecl
        The family with no static parameters or indices.

    Returns
    -------
    TypeApplication
        The applied family type.
    """
    return TypeApplication(constructor=family.type_constructor, arguments=())


@dataclass(frozen=True)
class WitnessLayout:
    """Nominal certificates, verdicts, paths, and fact-list references.

    Under structural laws a rule node also carries, for each premise, the
    conversion from its child's item to the premise instance the rule
    matched: a list of steps, each with its law, direction, substitution
    and position.

    Parameters
    ----------
    families : tuple[FamilyDecl, ...]
        Declarations of the structural step families when the
        presentation has laws, then of the certificate, path and verdict
        families.
    constructors : Mapping[str, ConstructorDecl]
        Generated constructors keyed by their local member names.
    facts : TypeApplication
        The deduction's Boolean weighted fact-list type.
    fact_nil, fact_cons : ConstructorId
        The constructors of the empty list and a weighted fact row.
    certificate, path, verdict : TypeApplication
        The types of evidence, failure paths, and query results.
    """

    families: tuple[FamilyDecl, ...]
    constructors: Mapping[str, ConstructorDecl]
    facts: TypeApplication
    fact_nil: ConstructorId
    fact_cons: ConstructorId
    certificate: TypeApplication
    path: TypeApplication
    verdict: TypeApplication

    def signature(
        self, adapter: DeductionWitness, extent: IndexVariable
    ) -> tuple[TypeExpr, ...]:
        """Give the outer operation's exact checked value input types.

        Parameters
        ----------
        adapter : DeductionWitness
            The operation mode and its deduction item type.
        extent : IndexVariable
            The sentence or ordered-premise tensor extent.

        Returns
        -------
        tuple[TypeExpr, ...]
            Input types in the operation's argument order.
        """
        goal = adapter.item_type
        if adapter.mode == "check_step":
            return (goal, STRING, tensor_type(goal, (extent,)))
        inputs: tuple[TypeExpr, ...] = (
            *((tensor_type(STRING, (extent,)),) if adapter.lexicon else ()),
            self.facts,
            goal,
        )
        if adapter.mode == "check_certificate":
            return (*inputs, self.certificate)
        return (*inputs, INT, INT)


def witness_layout(adapter: DeductionWitness, module: str) -> WitnessLayout:
    """Derive nominal certificate fields from the source rule telescope.

    Parameters
    ----------
    adapter : DeductionWitness
        The checked presentation and item mapping.
    module : str
        The containing module used to derive stable family identities.

    Returns
    -------
    WitnessLayout
        The generated families and types for queries on this presentation.
    """
    from quivers.qiec.serialization import fingerprint

    presentation = _presentation(adapter)
    key = fingerprint((presentation, adapter.lexicon, adapter.item_constructors))
    owner = presentation.name
    constructors: dict[str, ConstructorDecl] = {}

    def family(
        name: str,
        members: Sequence[str],
        fields: Sequence[Sequence[tuple[str, TypeExpr]]],
        *,
        recursive: str | None = None,
        recursive_count: Sequence[int] = (),
    ) -> FamilyDecl:
        """Declare a family and register its members in the new layout.

        Parameters
        ----------
        name : str
            The local family name.
        members : Sequence[str]
            Local constructor names in declaration order.
        fields : Sequence[Sequence[tuple[str, TypeExpr]]]
            The named nonrecursive fields of each constructor.
        recursive : str or None
            The field name prefix for recursive children, when present.
        recursive_count : Sequence[int]
            The number of recursive children of each constructor.

        Returns
        -------
        FamilyDecl
            The nominal declaration with its ordered constructors.

        Raises
        ------
        KernelError
            If two constructors in the layout have the same name.
        """
        family_name = member_name(owner, name)
        family_id = FamilyId.derive(module, "family", family_name)
        ids = tuple(ConstructorId.derive(family_id, key, label) for label in members)
        declaration = FamilyDecl(
            id=family_id, name=family_name, parameters=(), indices=(), constructors=ids
        )
        for index, (label, identity, data) in enumerate(
            zip(members, ids, fields, strict=True)
        ):
            if label in constructors:
                raise KernelError(
                    f"conflicting deduction certificate constructor {label!r}"
                )
            if recursive is not None:
                data = (
                    *data,
                    *(
                        (f"{recursive}{k}", _type(declaration))
                        for k in range(recursive_count[index])
                    ),
                )
            constructors[label] = ConstructorDecl(
                id=identity,
                family=family_id,
                name=member_name(owner, label),
                telescope=(),
                fields=tuple(FieldDef(name=field, type=type_) for field, type_ in data),
                result_indices=(),
            )
        return declaration

    item = adapter.item_type
    structural: tuple[FamilyDecl, ...] = ()
    conversion_fields: tuple[tuple[str, TypeExpr], ...] = ()
    if presentation.quotient is not None:
        position = family(
            "StructuralPosition",
            ("position_end", "position_index"),
            ((), (("index", INT),)),
            recursive="tail",
            recursive_count=(0, 1),
        )
        substitution = family(
            "StructuralSubstitution",
            ("substitution_end", "substitution_entry"),
            ((), (("variable", STRING), ("value", item))),
            recursive="tail",
            recursive_count=(0, 1),
        )
        conversion = family(
            "StructuralConversion",
            ("conversion_end", "conversion_step"),
            (
                (),
                (
                    ("law", STRING),
                    ("direction", STRING),
                    ("substitution", _type(substitution)),
                    ("position", _type(position)),
                ),
            ),
            recursive="tail",
            recursive_count=(0, 1),
        )
        structural = (position, substitution, conversion)
        conversion_fields = (("conversion", _type(conversion)),)
    certificate = family(
        "Certificate",
        (
            "certificate_fact",
            "certificate_lexical",
            *map(rule_member, presentation.rules),
        ),
        (
            (("item", item), ("index", INT)),
            (("item", item), ("position", INT), ("entry", INT)),
            *(
                (
                    ("item", item),
                    *(
                        (f"binding{k}", INT if binder.sort == NAT else item)
                        for k, binder in enumerate(rule.telescope)
                        if isinstance(binder, IndexBinder)
                    ),
                    *(
                        (f"{name}{k}", type_)
                        for k in range(rule.arity)
                        for name, type_ in conversion_fields
                    ),
                )
                for rule in presentation.rules
            ),
        ),
        recursive="premise",
        recursive_count=(0, 0, *(rule.arity for rule in presentation.rules)),
    )
    path = family(
        "CertificatePath",
        ("path_root", "path_child"),
        ((), (("index", INT),)),
        recursive="tail",
        recursive_count=(0, 1),
    )
    verdict = family(
        "WitnessResult",
        (
            "Proved",
            "Refuted",
            "Incomplete",
            "Invalid_query",
            "Valid",
            "Invalid_certificate",
        ),
        (
            (("certificate", _type(certificate)),),
            (),
            (("reason", STRING),),
            (("reason", STRING),),
            (),
            (("path", _type(path)), ("reason", STRING)),
        ),
    )
    facts_name = member_name(owner, "WeightedItems")
    facts_id = FamilyId.derive(module, "family", facts_name)
    nil, cons = tuple(ConstructorId.derive(facts_id, tag) for tag in ("nil", "cons"))
    facts = FamilyDecl(
        id=facts_id,
        name=facts_name,
        parameters=(),
        indices=(),
        constructors=(nil, cons),
    )
    return WitnessLayout(
        (*structural, certificate, path, verdict),
        constructors,
        _type(facts),
        nil,
        cons,
        _type(certificate),
        _type(path),
        _type(verdict),
    )


class _Malformed(ValueError):
    """A query or certificate field does not fit the presentation."""


class _ItemBridge:
    """Translate between the runtime item family and ground judgments.

    Parameters
    ----------
    adapter : DeductionWitness or DeductionQuotient
        The presentation and its nominal item mapping.
    declarations : Sequence[ConstructorDecl]
        The checked constructors of the containing module.
    """

    def __init__(
        self,
        adapter: DeductionWitness | DeductionQuotient,
        declarations: Sequence[ConstructorDecl],
    ):
        self.type = adapter.item_type
        self.presentation = (
            _presentation(adapter)
            if isinstance(adapter, DeductionWitness)
            else cast(RulePresentation, adapter.presentation)
        )
        self.by_name = dict(adapter.item_constructors)
        self.by_id = {identity: label for label, identity in self.by_name.items()}
        self.slots = {
            declaration.id: tuple(field.type for field in declaration.fields)
            for declaration in declarations
            if declaration.id in self.by_id
        }
        self.forms = {form.name: form.id for form in self.presentation.judgments}
        self.labels = {identity: label for label, identity in self.forms.items()}

    def read_term(self, value: object) -> Ground:
        """Read a checked item constructor and its fields as a ground term.

        Parameters
        ----------
        value : object
            The runtime value offered as a term of this item family.

        Returns
        -------
        Ground
            The constructor label and its recursively decoded arguments.

        Raises
        ------
        _Malformed
            If the value has the wrong constructor, type or field layout.
        """
        if (
            not isinstance(value, RuntimeConstructor)
            or value.result_type != self.type
            or value.constructor not in self.slots
            or value.static_arguments
            or len(value.fields) != len(self.slots[value.constructor])
        ):
            raise _Malformed("expected an item of this deduction")
        label = self.by_id[value.constructor]
        if not value.fields:
            return label
        return (
            label,
            *(
                host_index(field, "deduction item coordinate")
                if slot == INT
                else self.read_term(field)
                for field, slot in zip(
                    value.fields, self.slots[value.constructor], strict=True
                )
            ),
        )

    def read_item(self, value: object) -> Item:
        """Resolve a ground term to a checked judgment.

        Parameters
        ----------
        value : object
            The value offered as a goal, fact or premise.

        Returns
        -------
        Item
            The item with its presentation family and ground arguments.

        Raises
        ------
        _Malformed
            If the term names no suitable judgment or its indices fail checking.
        """
        ground = self.read_term(value)
        name, arguments = _application(ground)
        if name not in self.forms:
            arguments = (ground,)
            name = "_term"
        if name not in self.forms:
            raise _Malformed(f"{ground!r} is not a judgment of this deduction")
        item = Item(family=self.forms[name], arguments=arguments)
        try:
            _item_type(self.presentation, item)
        except (RuleError, dx.ValidationError) as error:
            raise _Malformed(
                f"item indices do not fit judgment {name!r}: {error}"
            ) from error
        return item

    def term_of(self, item: Item) -> Ground:
        """Give the ground term represented by a checked item.

        Parameters
        ----------
        item : Item
            The judgment in this presentation's item language.

        Returns
        -------
        Ground
            The term with its constructor label and arguments.
        """
        label = self.labels[item.family]
        if label == "_term":
            return item.arguments[0]
        return (label, *item.arguments) if item.arguments else label

    def write(self, term: Ground, numbers: NumberDomain) -> RuntimeConstructor:
        """Reify a ground term at the deduction's runtime item type.

        Parameters
        ----------
        term : Ground
            The label and arguments in the checked item language.
        numbers : NumberDomain
            The numeric domain used for integer fields.

        Returns
        -------
        RuntimeConstructor
            The corresponding nominal item value.
        """
        label, fields = _application(term)
        return RuntimeConstructor(
            constructor=self.by_name[label],
            static_arguments=(),
            fields=tuple(
                numbers.number("integer", field)
                if isinstance(field, int)
                else self.write(field, numbers)
                for field in fields
            ),
            result_type=self.type,
        )


def validate_witness(
    definition: HandlerDef,
    adapter: DeductionWitness,
    registry: KernelRegistry,
    module: str,
) -> RulePresentation:
    """Reconstruct and check the nominal bridge, including after wire decoding.

    Parameters
    ----------
    definition : HandlerDef
        The handler carrying the finite-witness descriptor.
    adapter : DeductionWitness
        The declared query or checker, with its rule presentation.
    registry : KernelRegistry
        The checked declarations of the outer module.
    module : str
        The name of that module.

    Returns
    -------
    RulePresentation
        The checked rules, available for outer guard validation.

    Raises
    ------
    KernelError
        If the generated declarations, lexical items or operation type disagree with the descriptor.
    """
    layout = witness_layout(adapter, module)
    presentation = _presentation(adapter)
    lookup = dict(adapter.item_constructors)
    owner = presentation.name
    item = registry.families.get(
        FamilyId.derive(module, "family", member_name(owner, "Item"))
    )
    if (
        item is None
        or _type(item) != adapter.item_type
        or item.parameters
        or item.indices
        or len(lookup) != len(adapter.item_constructors)
        or set(item.constructors) != set(lookup.values())
    ):
        raise KernelError("invalid finite witness item family")
    for name, identity in lookup.items():
        declaration = registry.constructors.get(identity)
        if (
            declaration is None
            or declaration.family != item.id
            or declaration.name != member_name(owner, name)
            or declaration.telescope
            or declaration.result_indices
            or any(
                field.type not in (INT, adapter.item_type)
                for field in declaration.fields
            )
        ):
            raise KernelError("invalid finite witness item constructor")
    for family in layout.families:
        if registry.families.get(family.id) != family:
            raise KernelError("invalid finite witness family")
    for declaration in layout.constructors.values():
        if registry.constructors.get(declaration.id) != declaration:
            raise KernelError("invalid finite witness constructor")
    for identity, fields in (
        (layout.fact_nil, ()),
        (layout.fact_cons, (adapter.item_type, BOOL, layout.facts)),
    ):
        declaration = registry.constructors.get(identity)
        fact_family = (
            None if declaration is None else registry.families.get(declaration.family)
        )
        if (
            declaration is None
            or fact_family is None
            or _type(fact_family) != layout.facts
            or fact_family.parameters
            or fact_family.indices
            or set(fact_family.constructors) != {layout.fact_nil, layout.fact_cons}
            or declaration.telescope
            or declaration.result_indices
            or tuple(field.type for field in declaration.fields) != fields
        ):
            raise KernelError("invalid finite witness fact constructor")
    bridge = _ItemBridge(adapter, tuple(registry.constructors.values()))

    def slots(symbol: str) -> tuple[TypeExpr, ...] | None:
        """Look up the fields of an item constructor.

        Parameters
        ----------
        symbol : str
            The source label of the item constructor.

        Returns
        -------
        tuple[TypeExpr, ...] or None
            The checked field types, or None for an undeclared symbol.
        """
        identity = lookup.get(symbol)
        return None if identity is None else bridge.slots[identity]

    for form in presentation.judgments:
        expected = tuple(
            INT if binder.sort == NAT else adapter.item_type
            for binder in form.indices
            if isinstance(binder, IndexBinder)
        )
        fields = (adapter.item_type,) if form.name == "_term" else slots(form.name)
        if fields != expected:
            raise KernelError(f"invalid finite witness judgment {form.name!r}")
    terms = [
        term
        for rule in presentation.rules
        for judgment in (
            rule.conclusion,
            *(premise.judgment for premise in rule.premises),
        )
        for term in judgment.arguments
    ]
    while terms:
        term = terms.pop()
        if isinstance(term, IndexConstructor):
            expected = tuple(
                INT if field.sort == NAT else adapter.item_type
                for field in term.arguments
            )
            if slots(term.name) != expected:
                raise KernelError(f"invalid finite witness term {term.name!r}")
            terms.extend(term.arguments)
        elif isinstance(term, IndexLiteral) and isinstance(term.value, str):
            if slots(term.value) != ():
                raise KernelError(f"invalid finite witness atom {term.value!r}")
    try:
        for _, arguments in cast(
            tuple[tuple[str, tuple[Ground, ...]], ...], adapter.lexicon
        ):
            _item_type(
                presentation,
                Item(family=bridge.forms["span"], arguments=(0, 1, *arguments)),
            )
    except (KeyError, ValueError, dx.ValidationError) as error:
        raise KernelError("invalid finite witness lexical input") from error
    interface = registry.effects[definition.effect.id]
    scoped = adapter.mode == "check_step" or bool(adapter.lexicon)
    if (
        definition.telescope
        or definition.introduced.entries
        or interface.telescope
        or len(interface.operations) != 1
        or len(definition.clauses) != 1
        or definition.clauses[0].grade != ResumptionGrade.LINEAR
    ):
        raise KernelError("finite witnesses handle one linear query")
    (operation,) = interface.operations
    if len(operation.telescope) != int(scoped):
        raise KernelError("invalid finite witness query telescope")
    name = "n"
    if scoped:
        (binder,) = operation.telescope
        if not isinstance(binder, IndexBinder) or binder.sort != NAT:
            raise KernelError("invalid finite witness query extent")
        name = binder.name
    if (
        tuple(argument.type for argument in operation.arguments)
        != layout.signature(adapter, IndexVariable(name=name, sort=NAT))
        or operation.result_type != layout.verdict
        or definition.input_type != layout.verdict
        or definition.output_type != layout.verdict
    ):
        raise KernelError("invalid finite witness operation signature")
    return presentation


def _rule_step(
    presentation: RulePresentation, rule: Rule, goal: Item, premises: tuple[Item, ...]
) -> Binding:
    """Replay one named rule under a shared substitution.

    Parameters
    ----------
    presentation : RulePresentation
        The rules and judgment forms used by the core checker.
    rule : Rule
        The picked rule in that presentation.
    goal : Item
        The required conclusion.
    premises : tuple[Item, ...]
        The supplied judgments in premise order.

    Returns
    -------
    Binding
        The ground values assigned to the rule's variables.

    Raises
    ------
    _Malformed
        If arity, premise matching, the conclusion or a guard fails.
        Under structural laws the premises are the instances the rule
        matched, and the conclusion is compared with the goal by class.
    """
    if len(premises) != rule.arity:
        raise _Malformed(
            f"{rule.name!r} expects {rule.arity} premises, found {len(premises)}"
        )
    binding: Binding = {}
    for position, (premise, item) in enumerate(
        zip(rule.premises, premises, strict=True)
    ):
        pattern = premise.judgment
        if pattern.family != item.family or not all(
            match_index(term, value, binding)
            for term, value in zip(pattern.arguments, item.arguments, strict=True)
        ):
            raise _Malformed(f"{rule.name!r} rejects premise {position}")
    actual = Item(
        family=rule.conclusion.family,
        arguments=tuple(
            evaluate_index(term, binding) for term in rule.conclusion.arguments
        ),
    )
    quotient = presentation.quotient
    concluded = (
        actual.arguments
        if quotient is None
        else canonical_arguments(quotient, actual.arguments)
    )
    if goal.family != actual.family or goal.arguments != concluded:
        raise _Malformed(f"{rule.name!r} concludes a different item")
    if not side_condition_holds(presentation, rule, binding):
        raise _Malformed(f"{rule.name!r} fails its guard")
    derivation = Derivation(
        constructor=rule.id,
        item=actual,
        binding=tuple(binding.items()),
        premises=tuple(
            Hole(index=len(premises) - 1 - position, item=item)
            for position, item in enumerate(premises)
        ),
    )
    check_derivation(presentation, OpenDerivation(context=premises, body=derivation))
    return binding


def _has_layout(
    value: object, identity: ConstructorId, type_: TypeApplication, arity: int
) -> bool:
    """Check the runtime shape and identity of a nominal value.

    Parameters
    ----------
    value : object
        The offered value.
    identity : ConstructorId
        The expected constructor.
    type_ : TypeApplication
        The expected applied family.
    arity : int
        The expected number of value fields.

    Returns
    -------
    bool
        Whether the value has the exact constructor and layout.
    """
    return (
        isinstance(value, RuntimeConstructor)
        and value.constructor == identity
        and value.result_type == type_
        and not value.static_arguments
        and len(value.fields) == arity
    )


class _Cutoff(Exception):
    """The query bound cut off a potentially useful part of closure."""


class _WitnessQuery:
    """Hold the input occurrences and fuel of a single query.

    Parameters
    ----------
    adapter : DeductionWitness
        The checked mode and rules.
    layout : WitnessLayout
        Generated types and constructors.
    bridge : _ItemBridge
        The conversion between ground and runtime items.
    context : ClauseContext
        The enclosing numeric domain and fuel accounting.
    """

    def __init__(
        self,
        adapter: DeductionWitness,
        layout: WitnessLayout,
        bridge: _ItemBridge,
        context: ClauseContext,
    ):
        self.adapter = adapter
        self.layout = layout
        self.bridge = bridge
        self.context = context
        self.numbers = context.attachments.numbers
        self.quotient = bridge.presentation.quotient
        self.fact_inputs: dict[int, Item] = {}
        self.lexical_inputs: dict[tuple[int, int], Item] = {}

    def canonical(self, item: Item) -> Item:
        """The item that stands for an item's class under the structural laws.

        Parameters
        ----------
        item : Item
            An item.

        Returns
        -------
        Item
            The item with canonical arguments, or the item itself without laws.
        """
        if self.quotient is None:
            return item
        return Item(
            family=item.family,
            arguments=canonical_arguments(self.quotient, item.arguments),
        )

    def conversions(
        self, inference: BooleanInference
    ) -> tuple[tuple[StructuralStep, ...], ...]:
        """The structural steps from each premise item to the instance matched.

        Parameters
        ----------
        inference : BooleanInference
            A rule instance whose premises are canonical items.

        Returns
        -------
        tuple of tuple of StructuralStep
            One conversion per premise, from a match that agrees with the
            instance's binding.

        Raises
        ------
        _Malformed
            If no match of a premise agrees with the binding, which would
            mean the instance was not found by matching.
        """
        quotient = self.quotient
        assert quotient is not None
        found: list[tuple[StructuralStep, ...]] = []
        for premise, item in zip(
            inference.rule.premises, inference.premises, strict=True
        ):
            for binding, match in judgment_matches(quotient, premise.judgment, item):
                if all(
                    inference.binding.get(name) == value
                    for name, value in binding.items()
                ):
                    assert match is not None
                    found.append(
                        quotient.conversion(
                            (ITEM_ROOT, *item.arguments),
                            item_pattern(premise.judgment.arguments),
                            match,
                        )
                    )
                    break
            else:
                raise _Malformed(
                    f"{inference.rule.name!r} has no match of a premise for its binding"
                )
        return tuple(found)

    def conversion_value(self, steps: Sequence[StructuralStep]) -> RuntimeConstructor:
        """Reify a conversion as a list of steps.

        Parameters
        ----------
        steps : Sequence of StructuralStep
            The steps, in order.

        Returns
        -------
        RuntimeConstructor
            The ``StructuralConversion`` value.
        """
        conversion = TypeApplication(
            constructor=self.layout.families[2].type_constructor, arguments=()
        )
        substitution_type = TypeApplication(
            constructor=self.layout.families[1].type_constructor, arguments=()
        )
        position_type = TypeApplication(
            constructor=self.layout.families[0].type_constructor, arguments=()
        )
        value = self.make("conversion_end", conversion)
        for step in reversed(steps):
            substitution = self.make("substitution_end", substitution_type)
            for name, term in reversed(step.substitution):
                assert not isinstance(term, Occurrence)
                substitution = self.make(
                    "substitution_entry",
                    substitution_type,
                    name,
                    self.bridge.write(cast(Ground, term), self.numbers),
                    substitution,
                )
            position = self.make("position_end", position_type)
            for index in reversed(step.position):
                position = self.make(
                    "position_index", position_type, self.integer(index), position
                )
            value = self.make(
                "conversion_step",
                conversion,
                step.law,
                step.direction,
                substitution,
                position,
                value,
            )
        return value

    def read_conversion(self, value: object) -> tuple[StructuralStep, ...]:
        """Decode a conversion offered in a certificate.

        Parameters
        ----------
        value : object
            The offered ``StructuralConversion`` value.

        Returns
        -------
        tuple of StructuralStep
            The steps, in order.

        Raises
        ------
        _Malformed
            If the value is not a well-formed conversion of this deduction.
        """
        constructors = self.layout.constructors

        def node(value: object, label: str, arity: int) -> bool:
            declaration = constructors[label]
            return (
                isinstance(value, RuntimeConstructor)
                and value.constructor == declaration.id
                and not value.static_arguments
                and len(value.fields) == arity
            )

        steps: list[StructuralStep] = []
        seen: set[int] = set()
        while not node(value, "conversion_end", 0):
            self.context.spend_step()
            if not node(value, "conversion_step", 5) or id(value) in seen:
                raise _Malformed("expected a structural conversion")
            seen.add(id(value))
            assert isinstance(value, RuntimeConstructor)
            law, direction, substitution, position, value = value.fields
            if not isinstance(law, str) or direction not in ("forward", "backward"):
                raise _Malformed("a structural step names a law and a direction")
            assigned: list[tuple[str, Ground]] = []
            while not node(substitution, "substitution_end", 0):
                if not node(substitution, "substitution_entry", 3):
                    raise _Malformed("expected a structural substitution")
                assert isinstance(substitution, RuntimeConstructor)
                name, term, substitution = substitution.fields
                if not isinstance(name, str):
                    raise _Malformed("a substitution names its variable")
                assigned.append((name, self.bridge.read_term(term)))
            path: list[int] = []
            while not node(position, "position_end", 0):
                if not node(position, "position_index", 2):
                    raise _Malformed("expected a structural position")
                assert isinstance(position, RuntimeConstructor)
                index, position = position.fields
                path.append(host_index(index, "structural position"))
            steps.append(
                StructuralStep(
                    law=law,
                    direction="forward" if direction == "forward" else "backward",
                    substitution=tuple(assigned),
                    position=tuple(path),
                )
            )
        return tuple(steps)

    def convert(self, item: Item, steps: Sequence[StructuralStep]) -> Item:
        """Replay a conversion on an item.

        Parameters
        ----------
        item : Item
            The child's item.
        steps : Sequence of StructuralStep
            The steps.

        Returns
        -------
        Item
            The item after the steps.

        Raises
        ------
        StructuralStepError
            If a step is not licensed by a law of the deduction.
        """
        quotient = self.quotient
        assert quotient is not None
        term: object = (ITEM_ROOT, *item.arguments)
        for step in steps:
            self.context.spend_step()
            term = quotient.apply_step(cast(Ground, term), step)
        assert isinstance(term, tuple)
        return Item(family=item.family, arguments=cast(tuple[Ground, ...], term[1:]))

    def make(
        self, label: str, type_: TypeApplication, *fields: object
    ) -> RuntimeConstructor:
        """Construct a value in one of the generated families.

        Parameters
        ----------
        label : str
            The local constructor name.
        type_ : TypeApplication
            The checked result type.
        *fields : object
            The value fields in constructor order.

        Returns
        -------
        RuntimeConstructor
            The nominal value with the supplied fields.
        """
        return RuntimeConstructor(
            constructor=self.layout.constructors[label].id,
            static_arguments=(),
            fields=fields,
            result_type=type_,
        )

    def integer(self, value: int) -> object:
        """Reify a static count or coordinate in the numeric domain.

        Parameters
        ----------
        value : int
            The integer to encode.

        Returns
        -------
        object
            The domain's integer scalar.
        """
        return self.numbers.number("integer", value)

    def verdict(self, label: str, *fields: object) -> TailResume:
        """Resume the query with a tagged result.

        Parameters
        ----------
        label : str
            The generated verdict constructor name.
        *fields : object
            The payload in constructor order.

        Returns
        -------
        TailResume
            A tail resumption carrying the verdict.
        """
        return TailResume(value=self.make(label, self.layout.verdict, *fields))

    def read_inputs(self, tokens: object, facts: object) -> None:
        """Collect lexical and enabled fact occurrences for replay.

        Parameters
        ----------
        tokens : object
            The sentence tensor, empty for a nonlexical query.
        facts : object
            The Boolean weighted fact list.

        Raises
        ------
        _Malformed
            If the sentence or fact list is malformed or cyclic.
        """
        if not isinstance(tokens, tuple) or any(
            not isinstance(token, str) for token in tokens
        ):
            raise _Malformed("expected a sentence tensor")
        lexicon: dict[str, list[tuple[int, tuple[Ground, ...]]]] = defaultdict(list)
        lexicon_entries = cast(
            tuple[tuple[str, tuple[Ground, ...]], ...], self.adapter.lexicon
        )
        for entry, (word, arguments) in enumerate(lexicon_entries):
            lexicon[word].append((entry, arguments))
        for position, token in enumerate(tokens):
            self.context.spend_step()
            for entry, fields in lexicon.get(token, ()):
                self.lexical_inputs[(position, entry)] = self.canonical(
                    Item(
                        family=self.bridge.forms["span"],
                        arguments=(position, position + 1, *fields),
                    )
                )
        index = 0
        seen: set[int] = set()
        while not _has_layout(facts, self.layout.fact_nil, self.layout.facts, 0):
            self.context.spend_step()
            if not isinstance(facts, RuntimeConstructor) or not _has_layout(
                facts, self.layout.fact_cons, self.layout.facts, 3
            ):
                raise _Malformed("expected the deduction's weighted fact list")
            identity = id(facts)
            if identity in seen:
                raise _Malformed("cyclic deduction fact list")
            seen.add(identity)
            value, truth, facts = facts.fields
            item = self.canonical(self.bridge.read_item(value))
            if decide(truth, "deduction fact"):
                self.fact_inputs[index] = item
            index += 1

    def witness(self, goal: Item, item_limit: int, work_limit: int) -> TailResume:
        """Search for a finite derivation of one ground goal.

        Parameters
        ----------
        goal : Item
            The requested judgment, including its full indices.
        item_limit : int
            The maximum number of items to record.
        work_limit : int
            The maximum counted work in the indexed search.

        Returns
        -------
        TailResume
            A proof, completed negative result or incomplete result.

        Raises
        ------
        _Malformed
            If either bound is nonpositive.
        """
        if item_limit <= 0 or work_limit <= 0:
            raise _Malformed("witness limits must be positive")
        evidence: dict[Item, _Evidence] = {}
        depth = self.adapter.depth
        cut_depth = False
        work = 0

        def charge() -> None:
            """Spend one unit of enclosing fuel and of the search budget.

            Raises
            ------
            _Cutoff
                If the local work bound has already been reached.
            """
            nonlocal work
            self.context.spend_step()
            if work >= work_limit:
                raise _Cutoff("work limit")
            work += 1

        def inputs() -> Iterator[tuple[Item, _InputEvidence]]:
            """Visit valid lexical occurrences and facts in discovery order.

            Yields
            ------
            tuple[Item, _InputEvidence]
                Each ground input with its replayable occurrence identity.
            """
            for occurrence, item in self.lexical_inputs.items():
                charge()
                yield item, ("certificate_lexical", occurrence)
            for index, item in self.fact_inputs.items():
                charge()
                yield item, ("certificate_fact", (index,))

        def allows(item: Item) -> bool:
            """Apply the declaration's item-depth restriction.

            Parameters
            ----------
            item : Item
                A newly inferred hypothesis for admission.

            Returns
            -------
            bool
                Whether the inferred item fits the depth bound. A refusal records a cutoff.
            """
            nonlocal cut_depth
            if depth is not None and _depth(self.bridge.term_of(item)) > depth:
                cut_depth = True
                return False
            return True

        try:
            chart = IndexedChart(self.bridge.presentation, spend=charge)
            for item, source in boolean_discoveries(
                chart, inputs(), allows, charge, spend_trigger=charge
            ):
                if len(evidence) >= item_limit:
                    raise _Cutoff("item limit")
                evidence[item] = source
                if item == goal:
                    return self.verdict("Proved", self.materialize(item, evidence))
        except _Cutoff as error:
            return self.verdict("Incomplete", str(error))
        if cut_depth:
            return self.verdict("Incomplete", "deduction depth limit")
        return self.verdict("Refuted")

    def materialize(
        self, goal: Item, evidence: Mapping[Item, _Evidence]
    ) -> RuntimeConstructor:
        """Reify the reachable part of the first-discovery proof DAG.

        Parameters
        ----------
        goal : Item
            The discovered conclusion to reify.
        evidence : Mapping[Item, _Evidence]
            The first incoming evidence for every discovered item.

        Returns
        -------
        RuntimeConstructor
            The certificate for the goal with ordered child certificates.
        """
        complete: dict[Item, RuntimeConstructor] = {}
        pending = [(goal, False)]
        while pending:
            item, ready = pending.pop()
            if item in complete:
                continue
            source = evidence[item]
            if isinstance(source, BooleanInference):
                if not ready:
                    pending.append((item, True))
                    pending.extend(
                        (child, False) for child in reversed(source.premises)
                    )
                    continue
                label = rule_member(source.rule)
                fields = (
                    *(
                        self.integer(value)
                        if isinstance(value, int)
                        else self.bridge.write(value, self.numbers)
                        for value in (
                            source.binding[binder.name]
                            for binder in source.rule.telescope
                        )
                    ),
                    *(
                        map(self.conversion_value, self.conversions(source))
                        if self.quotient is not None
                        else ()
                    ),
                    *(complete[premise] for premise in source.premises),
                )
            else:
                label, occurrence = source
                fields = tuple(map(self.integer, occurrence))
            self.context.spend_step()
            complete[item] = self.make(
                label,
                self.layout.certificate,
                self.bridge.write(self.bridge.term_of(item), self.numbers),
                *fields,
            )
        return complete[goal]

    def check(self, goal: Item, certificate: object) -> TailResume:
        """Validate an offered proof and its leaves against this query.

        Parameters
        ----------
        goal : Item
            The expected root judgment.
        certificate : object
            The offered runtime value to replay.

        Returns
        -------
        TailResume
            A validity result or a failure path with a diagnostic.

        Raises
        ------
        FuelExhaustedError
            If replay or evaluation exhausts the enclosing QIEC fuel.
        """
        by_id = {
            constructor.id: label
            for label, constructor in self.layout.constructors.items()
        }
        rules = {rule_member(rule): rule for rule in self.bridge.presentation.rules}
        checked: set[int] = set()
        active: set[int] = set()
        pending: list[tuple[object, _Path, bool]] = [(certificate, None, False)]

        def invalid(path: _Path, error: Exception) -> TailResume:
            """Reify the path of an invalid edge or occurrence.

            Parameters
            ----------
            path : _Path
                The linked child indices leading to the failure.
            error : Exception
                The diagnostic reported for that path.

            Returns
            -------
            TailResume
                The invalid-certificate verdict with the path and diagnostic.
            """
            found = self.make("path_root", self.layout.path)
            while path is not None:
                path, index = path
                found = self.make(
                    "path_child", self.layout.path, self.integer(index), found
                )
            return self.verdict("Invalid_certificate", found, str(error))

        def read(value: object) -> tuple[str, Item, tuple[object, ...]]:
            """Decode one certificate node for replay.

            Parameters
            ----------
            value : object
                The offered constructor value.

            Returns
            -------
            tuple[str, Item, tuple[object, ...]]
                The member name, claimed judgment and remaining payload.

            Raises
            ------
            _Malformed
                If the value is foreign or does not match a certificate constructor.
            """
            if not isinstance(value, RuntimeConstructor):
                raise _Malformed("expected a certificate constructor")
            label = by_id.get(value.constructor)
            if (
                label is None
                or not label.startswith("certificate_")
                or not _has_layout(
                    value,
                    self.layout.constructors[label].id,
                    self.layout.certificate,
                    len(self.layout.constructors[label].fields),
                )
            ):
                raise _Malformed("malformed or foreign certificate constructor")
            item, *rest = value.fields
            return label, self.bridge.read_item(item), tuple(rest)

        while pending:
            value, path, exiting = pending.pop()
            identity = id(value)
            if exiting:
                checked.add(identity)
                active.remove(identity)
                continue
            try:
                if identity in checked:
                    continue
                if identity in active:
                    raise _Malformed("cyclic certificate data")
                self.context.spend_step()
                label, item, fields = read(value)
                if path is None and item != goal:
                    raise _Malformed("certificate concludes a different query")
                if label == "certificate_fact":
                    (index,) = fields
                    if (
                        self.fact_inputs.get(host_index(index, "fact occurrence"))
                        != item
                    ):
                        raise _Malformed("missing, false, or different fact occurrence")
                elif label == "certificate_lexical":
                    position, entry = (
                        host_index(field, "lexical occurrence") for field in fields
                    )
                    if self.lexical_inputs.get((position, entry)) != item:
                        raise _Malformed("missing or different lexical occurrence")
                else:
                    rule = rules[label]
                    bindings = fields[: len(rule.telescope)]
                    offered = fields[len(rule.telescope) :]
                    converted = len(offered) - rule.arity
                    conversions, children = offered[:converted], offered[converted:]
                    child_items: list[Item] = []
                    for position, child in enumerate(children):
                        try:
                            child_item = read(child)[1]
                            if conversions:
                                child_item = self.convert(
                                    child_item,
                                    self.read_conversion(conversions[position]),
                                )
                            child_items.append(child_item)
                        except (ValueError, TypeError) as error:
                            return invalid((path, position), error)
                    binding = _rule_step(
                        self.bridge.presentation, rule, item, tuple(child_items)
                    )
                    for binder, field in zip(rule.telescope, bindings, strict=True):
                        assert isinstance(binder, IndexBinder)
                        actual = (
                            host_index(field, "certificate binding")
                            if binder.sort == NAT
                            else self.bridge.read_term(field)
                        )
                        if binding[binder.name] != actual:
                            raise _Malformed(
                                f"{rule.name!r} changes binding {binder.name!r}"
                            )
                    active.add(identity)
                    pending.append((value, path, True))
                    pending.extend(
                        (children[i], (path, i), False)
                        for i in reversed(range(len(children)))
                    )
            except (ValueError, TypeError) as error:
                return invalid(path, error)
        return self.verdict("Valid")


def _depth(term: Ground) -> int:
    """Measure the structural depth used by the deduction bound.

    Parameters
    ----------
    term : Ground
        The ground judgment or an item it contains.

    Returns
    -------
    int
        The depth, counting the category of a span and treating binder variables as leaves.
    """
    if isinstance(term, (int, str)):
        return 0
    label, fields = _application(term)
    if label == "span":
        return _depth(fields[2])
    return 0 if label == "bound" or not fields else 1 + max(map(_depth, fields))


def witness_handler(
    definition: HandlerDef,
    operation: OperationId,
    adapter: DeductionWitness,
    declarations: Sequence[ConstructorDecl],
    module: str,
) -> RuntimeHandler:
    """Attach indexed finite search or checked replay to one query.

    Parameters
    ----------
    definition : HandlerDef
        The checked handler declaration.
    operation : OperationId
        The operation resolved by the handler.
    adapter : DeductionWitness
        The mode, rule presentation and nominal item mapping.
    declarations : Sequence[ConstructorDecl]
        The enclosing module's constructors.
    module : str
        The enclosing module's name.

    Returns
    -------
    RuntimeHandler
        The handler for the validated witness or replay request.
    """
    layout = witness_layout(adapter, module)
    bridge = _ItemBridge(adapter, declarations)

    def run(
        request: RuntimeRequest, _resume: Resumption, context: ClauseContext
    ) -> TailResume:
        """Handle one ground witness, replay or rule-step request.

        Parameters
        ----------
        request : RuntimeRequest
            The arguments of the checked operation.
        _resume : Resumption
            The captured continuation. A tail resumption answers the request.
        context : ClauseContext
            The numeric domain and fuel available to the request.

        Returns
        -------
        TailResume
            The result of the requested operation or a query diagnostic.

        Raises
        ------
        FuelExhaustedError
            If replay or evaluation exhausts the enclosing QIEC fuel.
        """
        query = _WitnessQuery(adapter, layout, bridge, context)
        arguments = request.arguments
        try:
            if adapter.mode == "check_step":
                goal, name, premises = arguments
                item = query.canonical(bridge.read_item(goal))
                rule = next(
                    (rule for rule in bridge.presentation.rules if rule.name == name),
                    None,
                )
                if rule is None:
                    raise _Malformed(f"unknown deduction rule {name!r}")
                if not isinstance(premises, tuple):
                    raise _Malformed("expected ordered premise items")
                _rule_step(
                    bridge.presentation,
                    rule,
                    item,
                    tuple(map(bridge.read_item, premises)),
                )
                return query.verdict("Valid")
            tokens: object = ()
            if adapter.lexicon:
                tokens, arguments = arguments[0], arguments[1:]
            facts, raw_goal, *rest = arguments
            goal = query.canonical(bridge.read_item(raw_goal))
            query.read_inputs(tokens, facts)
            if adapter.mode == "check_certificate":
                return query.check(goal, rest[0])
            item_limit, work_limit = (
                host_index(arg, "witness query limit") for arg in rest
            )
            return query.witness(goal, item_limit, work_limit)
        except (ValueError, TypeError) as error:
            if adapter.mode == "check_step":
                return query.verdict(
                    "Invalid_certificate",
                    query.make("path_root", layout.path),
                    str(error),
                )
            return query.verdict("Invalid_query", str(error))

    return RuntimeHandler(
        definition=definition,
        clauses={
            operation: RuntimeClause(
                invoke=run,
                result_validator=lambda result: (
                    isinstance(result, RuntimeConstructor)
                    and result.result_type == layout.verdict
                ),
            )
        },
        duplicable_context=True,
    )


def deduction_certificate_value(
    module: QiecModule, certificate: RuntimeConstructor
) -> ConstructorValue:
    """Freeze a finite witness as a checked, serializable QIEC value.

    The term retains the source rule, ground fields, children and occurrence
    identity. To use it with other inputs, evaluate the term and pass the value
    through the deduction's certificate checker for those inputs.

    Parameters
    ----------
    module : QiecModule
        The checked module that owns the certificate family.
    certificate : RuntimeConstructor
        The finite proof value to freeze at that family.

    Returns
    -------
    ConstructorValue
        The typed constructor value suitable for the QIEC wire codec.

    Raises
    ------
    RuleError
        If the offered value has a foreign constructor, a malformed field or a cycle.
    """
    from quivers.qiec.module import validate_module

    registry = validate_module(module)
    if not any(
        constructor.id == certificate.constructor
        and certificate.result_type == layout.certificate
        for handler in module.handlers
        if isinstance(handler.foreign, DeductionWitness)
        for layout in (witness_layout(handler.foreign, module.module),)
        for constructor in layout.constructors.values()
    ):
        raise RuleError("expected a certificate declared in this QIEC module")
    complete: dict[int, ConstructorValue] = {}
    active: set[int] = set()
    pending = [(certificate, False)]
    while pending:
        value, ready = pending.pop()
        identity = id(value)
        if identity in complete:
            continue
        if not ready:
            if identity in active:
                raise RuleError("cyclic certificate data")
            active.add(identity)
            pending.append((value, True))
            pending.extend(
                (field, False)
                for field in value.fields
                if isinstance(field, RuntimeConstructor)
            )
            continue
        declaration = registry.constructors.get(value.constructor)
        if declaration is None or len(value.fields) != len(declaration.fields):
            raise RuleError("malformed or foreign certificate field")
        fields: list[Value] = []
        for field, expected in zip(value.fields, declaration.fields, strict=True):
            if isinstance(field, RuntimeConstructor):
                fields.append(complete[id(field)])
            elif expected.type == STRING and isinstance(field, str):
                fields.append(LiteralValue(value=field, type=STRING))
            elif expected.type == INT:
                fields.append(
                    LiteralValue(value=host_index(field, "certificate field"), type=INT)
                )
            else:
                raise RuleError("expected a nominal certificate field")
        complete[identity] = ConstructorValue(
            constructor=value.constructor,
            static_arguments=value.static_arguments,
            fields=tuple(fields),
            result_type=value.result_type,
        )
        active.remove(identity)
    term = complete[id(certificate)]
    infer_value(term, registry, CheckContext())
    return term
