"""Finite Boolean witnesses and replay against their checked rule presentation."""

from __future__ import annotations

import weakref
from collections import defaultdict
from contextlib import nullcontext
from collections.abc import Callable, Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import Literal, cast

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, HeldValue
from quivers.qiec._boolean_chart import (
    BooleanInference,
    boolean_discoveries,
    chart_depth,
)
from quivers.qiec._deduction_terms import DeductionTerms
from quivers.qiec._graded_chart import (
    Grade,
    GradedClosure,
    GradedInference,
    dominates,
    rule_grade,
)
from quivers.qiec._ground_values import MalformedTerm, ground_application
from quivers.qiec._models import QiecModel
from quivers.qiec.canonical import tensor_type
from quivers.qiec.checking import CheckContext, KernelError, KernelRegistry, infer_value
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl, FieldDef
from quivers.qiec.effects import HandlerDef, ResumptionGrade
from quivers.qiec.erasure import Erasure
from quivers.qiec.evaluator import (
    ClauseContext,
    Resumption,
    RuntimeClause,
    RuntimeConstructor,
    RuntimeHandler,
    RuntimeRequest,
    TailResume,
)
from quivers.qiec.finite_refutation import refutation_defect
from quivers.qiec.foreign import DeductionQuotient, DeductionWitness
from quivers.qiec.identifiers import ConstructorId, FamilyId, OperationId
from quivers.qiec.invariants import InternalInvariantError
from quivers.qiec.kinds import NAT, IndexBinder, UserIndexSort
from quivers.qiec.module import QiecModule, validate_module
from quivers.qiec.names import MEMBER_SEPARATOR, member_name
from quivers.qiec.numbers import NumberDomain, decide, host_index
from quivers.qiec.structural_laws import (
    ITEM_ROOT,
    Occurrence,
    StructuralStep,
    StructuralStepError,
    Term,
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
    is_schematic,
    judgment_matches,
    match_index,
    schematic_variables,
)
from quivers.qiec._refutation_search import find_refutation
from quivers.qiec._schematic_search import SchematicSearch, SchematicSorts
from quivers.qiec._search_order import SEARCH_ORDERS, SearchOrder
from quivers.qiec._slot_normalizer import normalizing
from quivers.qiec.serialization import fingerprint
from quivers.qiec.terms import ConstructorValue, LiteralValue, Value
from quivers.qiec.types import (
    BOOL,
    INT,
    STRING,
    IndexVariable,
    TypeApplication,
    TypeExpr,
    scalar_sort_type,
)
from quivers.stochastic.indexed import (
    IndexedChart,
    index_variables_of,
    side_condition_holds,
    views_match,
)


type _InputEvidence = tuple[str, tuple[int, ...]]
type _Evidence = BooleanInference | _InputEvidence
type _Path = tuple[_Path, int] | None


def witness_refusal(presentation: RulePresentation) -> str | None:
    """Say why a presentation is not range-restricted unit rules over ground items.

    Parameters
    ----------
    presentation : RulePresentation
        The checked rules and their judgment forms.

    Returns
    -------
    str or None
        None when the rules fit the finite Boolean witness adapter, and
        otherwise the first property that rules them out.
    """
    if presentation.equations:
        return "the rules state equations between derivations"
    for rule in presentation.rules:
        if rule.weight is not None:
            return f"rule {rule.name!r} has a weight"
        if rule.values:
            return f"rule {rule.name!r} computes values"
        if any(premise.hypotheses for premise in rule.premises):
            return f"rule {rule.name!r} has a premise with hypotheses"
        bound = index_variables_of(
            (
                *(
                    term
                    for premise in rule.premises
                    for term in premise.judgment.arguments
                ),
                *(view.pattern for view in rule.views),
            )
        )
        schematic = set(schematic_variables(rule))
        for binder in rule.telescope:
            if not (
                isinstance(binder, IndexBinder)
                and (
                    scalar_sort_type(binder.sort) is not None
                    or isinstance(binder.sort, UserIndexSort)
                )
            ):
                return (
                    f"rule {rule.name!r} binds {binder.name!r} at an unsupported sort"
                )
            if binder.name not in bound and binder.name not in schematic:
                return f"no premise of rule {rule.name!r} binds {binder.name!r}"
    return None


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
    if not isinstance(adapter.presentation, RulePresentation):
        raise KernelError(
            "finite witnesses require a checked rule presentation", "qiec-foreign"
        )
    refusal = witness_refusal(adapter.presentation)
    if refusal is not None:
        raise KernelError(
            f"finite witnesses require ordinary unit rules: {refusal}", "qiec-foreign"
        )
    return adapter.presentation


CERTIFICATE = "Certificate"
"""The member name of a deduction's certificate family."""

CERTIFICATE_PATH = "CertificatePath"
"""The member name of the family locating a node of a certificate."""

WITNESS_RESULT = "WitnessResult"
"""The member name of the family of query and replay results."""

STRUCTURAL_POSITION = "StructuralPosition"
"""The member name of the family locating a subterm a structural step rewrites."""

STRUCTURAL_SUBSTITUTION = "StructuralSubstitution"
"""The member name of the family of a structural step's substitutions."""

SEARCH_ORDER = "SearchOrder"
"""The member name of the family of the orders a search takes its items in."""

WITNESS_FAMILIES = (
    CERTIFICATE,
    CERTIFICATE_PATH,
    SEARCH_ORDER,
    STRUCTURAL_POSITION,
    STRUCTURAL_SUBSTITUTION,
    WITNESS_RESULT,
)
"""The families every deduction with finite witnesses generates, whose member
paths hold every other witness member. The two structural families are the
operands of a structural law's step; a deduction without laws has the types and
their constructors, and its certificates record no step."""

FACT = "Certificate.fact"
LEXICAL = "Certificate.lexical"
ROOT = "CertificatePath.root"
CHILD = "CertificatePath.child"
PROVED = "WitnessResult.Proved"
REFUTED = "WitnessResult.Refuted"
INCOMPLETE = "WitnessResult.Incomplete"
INVALID_QUERY = "WitnessResult.Invalid_query"
VALID = "WitnessResult.Valid"
INVALID_CERTIFICATE = "WitnessResult.Invalid_certificate"

#: The local names of the structural step families' constructors: the end
#: of a list, and a list cell.
STEP_END = "end"
STEP_NEXT = "next"

#: The empty and the extended structural position.
POSITION_END = "StructuralPosition.end"
POSITION_INDEX = "StructuralPosition.next"

#: The empty and the extended structural substitution.
SUBSTITUTION_END = "StructuralSubstitution.end"
SUBSTITUTION_ENTRY = "StructuralSubstitution.next"

#: The empty and the extended structural conversion.
CONVERSION_END = "StructuralConversion.end"
CONVERSION_STEP = "StructuralConversion.next"

#: The field of a rule node, under structural laws, holding the conversion
#: from the rule's conclusion to the item the node proves.
CONCLUSION = "conclusion"

REFUTATION_WORK = 200_000
"""The most work a query spends on a finite model that refutes its goal."""

type WitnessMode = Literal["witness", "check_certificate", "check_step"]
"""A finite witness operation: search, certificate replay, or one rule step."""

WITNESS_MODES: tuple[WitnessMode, ...] = ("witness", "check_certificate", "check_step")
"""The operations in declaration order."""

QUERY_MEMBERS: Mapping[WitnessMode, str] = MappingProxyType(
    {"witness": "search", "check_certificate": "check", "check_step": "check_step"}
)
"""The member of the certificate family naming each operation's computation."""


def rule_member(rule: Rule) -> str:
    """Give the rule a source-addressable nominal certificate constructor.

    A presentation rule is a source rule or one instance of a rule schema,
    whose name joins the source name and the chosen judgment forms with
    ``@``. Each part becomes one member segment below
    ``Certificate.rule``, so the names of distinct rules stay distinct and
    no source atom of the deduction, whose name is a single segment, can
    coincide with one.

    Parameters
    ----------
    rule : Rule
        The checked source rule or expanded schema instance.

    Returns
    -------
    str
        The member path, relative to the deduction, of this rule's certificate
        constructor.
    """
    return MEMBER_SEPARATOR.join((CERTIFICATE, "rule", *rule.name.split("@")))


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


def weighted_items_family(module: str, owner: str) -> FamilyDecl:
    """Declare the identity of a deduction's weighted fact list.

    The chart goals and the finite witness operations of one deduction read
    the same list, so both derive its family and constructors here.

    Parameters
    ----------
    module : str
        The containing module.
    owner : str
        The deduction's name.

    Returns
    -------
    FamilyDecl
        The ``WeightedItems`` family with its ``nil`` and ``cons`` constructors.
    """
    name = member_name(owner, "WeightedItems")
    identity = FamilyId.owned(module, name, "family", name)
    return FamilyDecl(
        id=identity,
        name=name,
        parameters=(),
        indices=(),
        constructors=tuple(
            ConstructorId.derive(identity, tag) for tag in ("nil", "cons")
        ),
    )


class WitnessLayout(QiecModel):
    """Nominal certificates, verdicts, paths, and fact-list references.

    Under structural laws a rule node also carries the conversion from the
    conclusion its binding instantiates to the item it proves, and, for each
    premise, the conversion from its child's item to the premise instance
    the rule matched: each a list of steps, with a law, direction,
    substitution and position per step.

    Parameters
    ----------
    families : tuple[FamilyDecl, ...]
        Declarations of the certificate, path, order and verdict families, then
        of the structural position and substitution families, and of the
        conversion family when the presentation has laws.
    constructors : Mapping[str, ConstructorDecl]
        Generated constructors keyed by their member paths below the deduction.
    facts : TypeApplication
        The deduction's Boolean weighted fact-list type.
    fact_nil : ConstructorId
        The constructor of the empty fact list.
    fact_cons : ConstructorId
        The constructor of a weighted fact row.
    certificate : TypeApplication
        The type of evidence.
    path : TypeApplication
        The type of a path to a certificate node.
    order : TypeApplication
        The type of the order a search takes its open items in.
    verdict : TypeApplication
        The type of query and replay results.
    """

    families: tuple[FamilyDecl, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    constructors: Mapping[str, ConstructorDecl] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    facts: TypeApplication = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    fact_nil: ConstructorId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    fact_cons: ConstructorId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    certificate: TypeApplication = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    path: TypeApplication = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    order: TypeApplication = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    verdict: TypeApplication = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    def type_of(self, label: str) -> TypeApplication:
        """The type of the family a generated constructor belongs to.

        Parameters
        ----------
        label : str
            A constructor's member path below the deduction.

        Returns
        -------
        TypeApplication
            The constructor's family, applied to no arguments.
        """
        identity = self.constructors[label].family
        (family,) = (family for family in self.families if family.id == identity)
        return TypeApplication(constructor=family.type_constructor, arguments=())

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
            Input types in the operation's argument order: after the
            search limits or the certificate, one ``Int`` per budget of
            ``adapter.budget_names``, and last, for a search, its order.
        """
        goal = adapter.item_type
        if adapter.mode == "check_step":
            return (goal, STRING, tensor_type(goal, (extent,)))
        inputs: tuple[TypeExpr, ...] = (
            *((tensor_type(STRING, (extent,)),) if adapter.lexicon else ()),
            self.facts,
            goal,
        )
        budgets = (INT,) * len(adapter.budget_names)
        if adapter.mode == "check_certificate":
            return (*inputs, self.certificate, *budgets)
        return (*inputs, INT, INT, *budgets, self.order)


def witness_layout(
    adapter: DeductionWitness,
    module: str,
    declarations: Mapping[ConstructorId, ConstructorDecl],
    families: Mapping[FamilyId, FamilyDecl],
) -> WitnessLayout:
    """Derive nominal certificate fields from the source rule telescope.

    A rule's bindings are typed by the positions they fill: an ``Int``
    position, an item, or a value of a data type an item slot holds.

    Parameters
    ----------
    adapter : DeductionWitness
        The checked presentation and item mapping.
    module : str
        The containing module used to derive stable family identities.
    declarations : Mapping[ConstructorId, ConstructorDecl]
        The checked constructors the item and data labels name.
    families : Mapping[FamilyId, FamilyDecl]
        The checked families of those constructors.

    Returns
    -------
    WitnessLayout
        The generated families and types for queries on this presentation.

    Raises
    ------
    KernelError
        If the presentation is not eligible or a rule name is not a sequence
        of identifier segments.
    """
    presentation = _presentation(adapter)
    key = fingerprint(
        (presentation, adapter.lexicon, adapter.item_constructors)
        if not adapter.data_types
        else (
            presentation,
            adapter.lexicon,
            adapter.item_constructors,
            adapter.data_types,
        )
    )
    terms = DeductionTerms(
        adapter.item_type,
        adapter.item_constructors,
        adapter.data_types,
        declarations,
        families,
    )
    binding_types = tuple(
        terms.variable_types(presentation, rule) for rule in presentation.rules
    )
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
            Constructor member paths below the family, in declaration order.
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
            If two constructors in the layout have the same name, or a member
            path is not a sequence of identifier segments.
        """
        family_name = member_name(owner, name)
        family_id = FamilyId.owned(module, family_name, "family", family_name)
        labels = tuple(MEMBER_SEPARATOR.join((name, member)) for member in members)
        ids = tuple(ConstructorId.derive(family_id, key, label) for label in labels)
        declaration = FamilyDecl(
            id=family_id, name=family_name, parameters=(), indices=(), constructors=ids
        )
        for index, (label, identity, data) in enumerate(
            zip(labels, ids, fields, strict=True)
        ):
            if label in constructors:
                raise KernelError(
                    f"conflicting deduction certificate constructor {label!r}",
                    "qiec-duplicate",
                )
            try:
                constructor_name = member_name(owner, *label.split(MEMBER_SEPARATOR))
            except ValueError as error:
                raise KernelError(
                    f"certificate constructor {label!r} is not a qualified name",
                    "qiec-foreign",
                ) from error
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
                name=constructor_name,
                telescope=(),
                fields=tuple(FieldDef(name=field, type=type_) for field, type_ in data),
                result_indices=(),
            )
        return declaration

    def local(label: str) -> str:
        """Drop the family segment of a constructor member path.

        Parameters
        ----------
        label : str
            A member path below the deduction.

        Returns
        -------
        str
            The path below its family.
        """
        return label.split(MEMBER_SEPARATOR, 1)[1]

    item = adapter.item_type
    position = family(
        STRUCTURAL_POSITION,
        (STEP_END, STEP_NEXT),
        ((), (("index", INT),)),
        recursive="tail",
        recursive_count=(0, 1),
    )
    substitution = family(
        STRUCTURAL_SUBSTITUTION,
        (STEP_END, STEP_NEXT),
        ((), (("variable", STRING), ("value", item))),
        recursive="tail",
        recursive_count=(0, 1),
    )
    structural: tuple[FamilyDecl, ...] = (position, substitution)
    conversion_fields: tuple[tuple[str, TypeExpr], ...] = ()
    if presentation.quotient is not None:
        conversion = family(
            "StructuralConversion",
            (STEP_END, STEP_NEXT),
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
        structural = (*structural, conversion)
        conversion_fields = (("conversion", _type(conversion)),)
    # A lexical leaf records a lexicon entry, so only a deduction with a
    # lexicon has one.
    leaves: tuple[tuple[str, tuple[tuple[str, TypeExpr], ...]], ...] = (
        (local(FACT), (("item", item), ("index", INT))),
        *(
            ((local(LEXICAL), (("item", item), ("position", INT), ("entry", INT))),)
            if adapter.lexicon
            else ()
        ),
    )
    certificate = family(
        CERTIFICATE,
        (
            *(name for name, _ in leaves),
            *(local(rule_member(rule)) for rule in presentation.rules),
        ),
        (
            *(fields for _, fields in leaves),
            *(
                (
                    ("item", item),
                    *(
                        (
                            f"binding{k}",
                            INT
                            if binder.sort == NAT
                            else binding_types[index][binder.name],
                        )
                        for k, binder in enumerate(rule.telescope)
                        if isinstance(binder, IndexBinder)
                    ),
                    *((CONCLUSION, type_) for name, type_ in conversion_fields),
                    *(
                        (f"{name}{k}", type_)
                        for k in range(rule.arity)
                        for name, type_ in conversion_fields
                    ),
                )
                for index, rule in enumerate(presentation.rules)
            ),
        ),
        recursive="premise",
        recursive_count=(
            *(0 for _ in leaves),
            *(rule.arity for rule in presentation.rules),
        ),
    )
    path = family(
        CERTIFICATE_PATH,
        (local(ROOT), local(CHILD)),
        ((), (("index", INT),)),
        recursive="tail",
        recursive_count=(0, 1),
    )
    order = family(SEARCH_ORDER, tuple(SEARCH_ORDERS), tuple(() for _ in SEARCH_ORDERS))
    verdict = family(
        WITNESS_RESULT,
        tuple(
            map(
                local,
                (
                    PROVED,
                    REFUTED,
                    INCOMPLETE,
                    INVALID_QUERY,
                    VALID,
                    INVALID_CERTIFICATE,
                ),
            )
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
    facts = weighted_items_family(module, owner)
    nil, cons = facts.constructors
    return WitnessLayout(
        families=(certificate, path, order, verdict, *structural),
        constructors=constructors,
        facts=_type(facts),
        fact_nil=nil,
        fact_cons=cons,
        certificate=_type(certificate),
        path=_type(path),
        order=_type(order),
        verdict=_type(verdict),
    )


_MODULE_LAYOUTS: dict[int, list[tuple[DeductionWitness, WitnessLayout]]] = {}
"""The layouts derived for each live module, by the module's identity.

An entry is dropped when its module is collected, so an identity never names
another module's layouts. Each layout is beside the adapter it was derived
from, which keeps the adapter's parts alive while they are compared by identity.
"""


def module_witness_layout(
    module: QiecModule, adapter: DeductionWitness
) -> WitnessLayout:
    """The layout of a deduction's certificates among a module's declarations.

    A module and an adapter are immutable, so the layout is derived once per
    module and deduction. It is found again by the identity of the module and
    of the adapter's parts that `witness_layout` reads. The adapters of one
    deduction's queries differ in their mode, which it does not read, so they
    share a layout when they share those parts.

    Parameters
    ----------
    module : QiecModule
        The checked module that declares the item and data families.
    adapter : DeductionWitness
        The checked presentation and item mapping.

    Returns
    -------
    WitnessLayout
        The generated families and types for queries on this presentation.

    Raises
    ------
    KernelError
        If `witness_layout` refuses the presentation.
    """
    known = _MODULE_LAYOUTS.get(id(module), ())
    for derived_from, layout in known:
        if (
            derived_from.presentation is adapter.presentation
            and derived_from.lexicon is adapter.lexicon
            and derived_from.item_type is adapter.item_type
            and derived_from.item_constructors is adapter.item_constructors
            and derived_from.data_types is adapter.data_types
        ):
            return layout
    layout = witness_layout(
        adapter,
        module.module,
        {declaration.id: declaration for declaration in module.constructors},
        {family.id: family for family in module.families},
    )
    if id(module) not in _MODULE_LAYOUTS:
        _MODULE_LAYOUTS[id(module)] = []
        weakref.finalize(module, _MODULE_LAYOUTS.pop, id(module), None)
    _MODULE_LAYOUTS[id(module)].append((adapter, layout))
    return layout


class _Malformed(ValueError):
    """A query or certificate field does not fit the presentation."""


class _ItemBridge:
    """Translate between the runtime item family and ground judgments.

    Parameters
    ----------
    adapter : DeductionWitness or DeductionQuotient
        The presentation and its nominal item and data mapping.
    constructors : Mapping[ConstructorId, ConstructorDecl]
        The checked constructors of the containing module.
    families : Mapping[FamilyId, FamilyDecl]
        The checked families of the containing module.
    """

    def __init__(
        self,
        adapter: DeductionWitness | DeductionQuotient,
        constructors: Mapping[ConstructorId, ConstructorDecl],
        families: Mapping[FamilyId, FamilyDecl],
    ):
        self.type = adapter.item_type
        self.presentation = (
            _presentation(adapter)
            if isinstance(adapter, DeductionWitness)
            else cast(RulePresentation, adapter.presentation)
        )
        self.terms = DeductionTerms(
            adapter.item_type,
            adapter.item_constructors,
            adapter.data_types,
            constructors,
            families,
        )
        self.forms = {form.name: form.id for form in self.presentation.judgments}
        self.labels = {identity: label for label, identity in self.forms.items()}
        self.bindings = {
            rule.name: self.terms.variable_types(self.presentation, rule)
            for rule in self.presentation.rules
        }
        self.sorts = (
            SchematicSorts(self.presentation, self.terms)
            if is_schematic(self.presentation)
            else None
        )

    def read_binding(self, rule: Rule, name: str, value: HeldValue) -> Ground:
        """Read a certificate's binding of a rule variable at its type.

        Parameters
        ----------
        rule : Rule
            The rule.
        name : str
            The variable, which a judgment of the rule binds.
        value : HeldValue
            The runtime value the certificate records.

        Returns
        -------
        Ground
            The ground term, or the integer.

        Raises
        ------
        _Malformed
            If the value is not a term of the variable's type.
        """
        try:
            return self.terms.read(value, self.bindings[rule.name][name])
        except MalformedTerm as error:
            raise _Malformed(
                f"{rule.name!r} binds {name!r} to a value of another type"
            ) from error

    def read_term(self, value: HeldValue) -> Ground:
        """Read a checked item and its fields as a ground term.

        Parameters
        ----------
        value : HeldValue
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
        try:
            return self.terms.read(value, self.type)
        except MalformedTerm as error:
            raise _Malformed("expected an item of this deduction") from error

    def read_item(self, value: HeldValue) -> Item:
        """Resolve a ground term to a checked judgment.

        Parameters
        ----------
        value : HeldValue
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
        name, arguments = ground_application(ground)
        if name not in self.forms:
            arguments = (ground,)
            name = "_term"
        if name not in self.forms:
            raise _Malformed(f"{ground!r} is not a judgment of this deduction")
        item = Item(
            family=self.forms[name],
            arguments=self.presentation.normal_arguments(self.forms[name], arguments),
        )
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
        return self.terms.write(term, numbers)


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
    layout = witness_layout(adapter, module, registry.constructors, registry.families)
    presentation = _presentation(adapter)
    refusal = budget_refusal(adapter)
    if refusal is not None:
        raise KernelError(f"invalid finite witness budgets: {refusal}", "qiec-foreign")
    owner = presentation.name
    item = registry.families.get(
        FamilyId.owned(
            module, member_name(owner, "Item"), "family", member_name(owner, "Item")
        )
    )
    if item is None:
        raise KernelError("invalid finite witness item family", "qiec-foreign")
    bridge = _ItemBridge(adapter, registry.constructors, registry.families)
    bridge.terms.validate(owner, item)
    bridge.terms.check_presentation(presentation)
    for family in layout.families:
        if registry.families.get(family.id) != family:
            raise KernelError("invalid finite witness family", "qiec-foreign")
    for declaration in layout.constructors.values():
        if registry.constructors.get(declaration.id) != declaration:
            raise KernelError("invalid finite witness constructor", "qiec-foreign")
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
            raise KernelError("invalid finite witness fact constructor", "qiec-foreign")
    try:
        for _, arguments in cast(
            tuple[tuple[str, tuple[Ground, ...]], ...], adapter.lexicon
        ):
            _item_type(
                presentation,
                Item(family=bridge.forms["span"], arguments=(0, 1, *arguments)),
            )
    except (KeyError, ValueError, dx.ValidationError) as error:
        raise KernelError(
            "invalid finite witness lexical input", "qiec-foreign"
        ) from error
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
        raise KernelError("finite witnesses handle one linear query", "qiec-foreign")
    (operation,) = interface.operations
    if len(operation.telescope) != int(scoped):
        raise KernelError("invalid finite witness query telescope", "qiec-foreign")
    name = "n"
    if scoped:
        (binder,) = operation.telescope
        if not isinstance(binder, IndexBinder) or binder.sort != NAT:
            raise KernelError("invalid finite witness query extent", "qiec-foreign")
        name = binder.name
    signature = layout.signature(adapter, IndexVariable(name=name, sort=NAT))
    if registry.layout is not None:
        # An erased module holds the order, an element of a finite family, as
        # its layout does.
        signature = Erasure(registry.layout.over(registry)).erase(signature)
    if (
        tuple(argument.type for argument in operation.arguments) != signature
        or operation.result_type != layout.verdict
        or definition.input_type != layout.verdict
        or definition.output_type != layout.verdict
    ):
        raise KernelError("invalid finite witness operation signature", "qiec-foreign")
    return presentation


def budget_refusal(adapter: DeductionWitness) -> str | None:
    """Say why a query's bounds on rule uses do not fit its presentation.

    Parameters
    ----------
    adapter : DeductionWitness
        The query, with its rules' budgets.

    Returns
    -------
    str or None
        None when every bounded rule is a rule of the presentation that
        counts toward named budgets, each once, and the rules are ground;
        otherwise the first property that fails.
    """
    if not adapter.budgets:
        return None
    presentation = cast(RulePresentation, adapter.presentation)
    names = {rule.name for rule in presentation.rules}
    for rule, counted in adapter.budgets:
        if rule not in names:
            return f"{rule!r} is not a rule of the deduction"
        if not counted or len(set(counted)) != len(counted):
            return f"rule {rule!r} names each budget it counts toward once"
    if is_schematic(presentation):
        return (
            "the search over schematic rules, which conclude variables no "
            "premise binds, does not count the uses of a rule"
        )
    return None


def within_depth(adapter: DeductionWitness, term: Ground) -> bool:
    """Decide whether a derived judgment respects the deduction's depth bound.

    The bound is part of the deduction's meaning: a rule conclusion deeper
    than it is not derivable, as in the deduction's chart goals. Input
    occurrences are not rule conclusions and are not bounded.

    Parameters
    ----------
    adapter : DeductionWitness
        The query, carrying the declared depth bound if any.
    term : Ground
        The ground term of the derived judgment.

    Returns
    -------
    bool
        Whether the deduction admits the judgment as a rule conclusion.
    """
    return adapter.depth is None or chart_depth(term) <= adapter.depth


def _rule_step(
    adapter: DeductionWitness,
    bridge: _ItemBridge,
    rule: Rule,
    goal: Item,
    premises: tuple[Item, ...],
    normal: Sequence[StructuralStep] | None = None,
) -> Binding:
    """Replay one named rule under a shared substitution.

    Parameters
    ----------
    adapter : DeductionWitness
        The query, carrying the declared depth bound if any.
    bridge : _ItemBridge
        The rule presentation and its ground item terms.
    rule : Rule
        The picked rule in that presentation.
    goal : Item
        The required conclusion.
    premises : tuple[Item, ...]
        The supplied judgments in premise order.
    normal : Sequence[StructuralStep] or None
        Under structural laws, the steps a certificate records from the
        conclusion to the item it stores; ``None`` for a single step, whose
        conclusion is compared with the goal by class.

    Returns
    -------
    Binding
        The ground values assigned to the rule's variables.

    Raises
    ------
    _Malformed
        If arity, premise matching, a view, the conclusion, the depth bound
        or a guard fails. Under structural laws the premises are the instances
        the rule matched, and the conclusion, after the recorded steps,
        must be the goal itself.
    """
    presentation = bridge.presentation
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
            match_index(term, value, binding, premise=True)
            for term, value in zip(pattern.arguments, item.arguments, strict=True)
        ):
            raise _Malformed(f"{rule.name!r} rejects premise {position}")
    if not views_match(presentation, rule, binding):
        raise _Malformed(f"{rule.name!r} rejects the image of a view")
    if any(name not in binding for name in schematic_variables(rule)):
        binding = _schematic_binding(presentation, rule, goal, binding, normal)
    actual = Item(
        family=rule.conclusion.family,
        arguments=tuple(
            evaluate_index(term, binding) for term in rule.conclusion.arguments
        ),
    )
    # The kernel checks the rule's own instance, and the goal is compared
    # with that instance as its item slots store it.
    stored = presentation.normal_arguments(actual.family, actual.arguments)
    quotient = presentation.quotient
    if quotient is None:
        concluded = stored
    elif normal is None:
        concluded = canonical_arguments(quotient, stored)
    else:
        term: Ground = (ITEM_ROOT, *stored)
        for step in normal:
            try:
                term = cast(Ground, quotient.apply_step(term, step))
            except StructuralStepError as error:
                raise _Malformed(f"{rule.name!r} normalizes its conclusion: {error}")
        assert isinstance(term, tuple)
        concluded = cast(tuple[Ground, ...], term[1:])
    if goal.family != actual.family or goal.arguments != concluded:
        raise _Malformed(f"{rule.name!r} concludes a different item")
    if not within_depth(adapter, bridge.term_of(goal)):
        raise _Malformed(
            f"{rule.name!r} concludes an item deeper than the deduction's "
            f"depth bound of {adapter.depth}"
        )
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


def _schematic_binding(
    presentation: RulePresentation,
    rule: Rule,
    goal: Item,
    binding: Binding,
    normal: Sequence[StructuralStep] | None,
) -> Binding:
    """Bind a rule's schematic variables by matching its conclusion.

    A schematic variable occurs in no premise, so the item the rule
    concludes fixes it. Under structural laws a certificate records the
    steps from the conclusion to the item it stores; undoing them gives the
    conclusion as the rule wrote it. A single step names no steps, and the
    conclusion is matched against the class of the item.

    Parameters
    ----------
    presentation : RulePresentation
        The rules and their laws.
    rule : Rule
        The rule.
    goal : Item
        The item the rule is said to conclude.
    binding : Binding
        The variables its premises bind.
    normal : Sequence of StructuralStep or None
        The recorded steps, or ``None`` for a single step.

    Returns
    -------
    Binding
        The binding extended by the schematic variables.

    Raises
    ------
    _Malformed
        If the conclusion does not match the item, or a recorded step does
        not apply.
    """
    quotient = presentation.quotient
    if goal.family != rule.conclusion.family:
        raise _Malformed(f"{rule.name!r} concludes a different item")
    if quotient is not None and normal is None:
        for extended, _match in judgment_matches(
            quotient, rule.conclusion, goal, binding, premise=False
        ):
            return extended
        raise _Malformed(f"{rule.name!r} concludes a different item")
    arguments = goal.arguments
    if quotient is not None and normal is not None:
        term: Ground = (ITEM_ROOT, *goal.arguments)
        for step in reversed(normal):
            try:
                term = cast(Ground, quotient.apply_step(term, step.inverse()))
            except StructuralStepError as error:
                raise _Malformed(
                    f"{rule.name!r} normalizes its conclusion: {error}"
                ) from error
        assert isinstance(term, tuple)
        arguments = cast(tuple[Ground, ...], term[1:])
    extended = dict(binding)
    if not all(
        match_index(term, value, extended, premise=False)
        for term, value in zip(rule.conclusion.arguments, arguments, strict=True)
    ):
        raise _Malformed(f"{rule.name!r} concludes a different item")
    return extended


def _has_layout(
    value: HeldValue, identity: ConstructorId, type_: TypeApplication, arity: int
) -> bool:
    """Check the runtime shape and identity of a nominal value.

    Parameters
    ----------
    value : HeldValue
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

    def normalization(self, inference: BooleanInference) -> tuple[StructuralStep, ...]:
        """The structural steps from a rule's conclusion to the item it stores.

        Parameters
        ----------
        inference : BooleanInference
            A rule instance.

        Returns
        -------
        tuple of StructuralStep
            Steps turning the conclusion the rule's binding instantiates,
            each term of a normalized slot at its normal form, into the
            canonical member of its class, which the chart stores.
        """
        quotient = self.quotient
        assert quotient is not None
        conclusion = inference.rule.conclusion
        arguments = self.bridge.presentation.normal_arguments(
            conclusion.family,
            tuple(
                evaluate_index(term, inference.binding) for term in conclusion.arguments
            ),
        )
        return quotient.normalization((ITEM_ROOT, *arguments))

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
            for _, match in judgment_matches(
                quotient, premise.judgment, item, inference.binding, premise=True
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
        conversion = self.layout.type_of(CONVERSION_END)
        substitution_type = self.layout.type_of(SUBSTITUTION_END)
        position_type = self.layout.type_of(POSITION_END)
        value = self.make(CONVERSION_END, conversion)
        for step in reversed(steps):
            substitution = self.make(SUBSTITUTION_END, substitution_type)
            for name, term in reversed(step.substitution):
                assert not isinstance(term, Occurrence)
                substitution = self.make(
                    SUBSTITUTION_ENTRY,
                    substitution_type,
                    name,
                    self.bridge.write(cast(Ground, term), self.numbers),
                    substitution,
                )
            position = self.make(POSITION_END, position_type)
            for index in reversed(step.position):
                position = self.make(
                    POSITION_INDEX, position_type, self.integer(index), position
                )
            value = self.make(
                CONVERSION_STEP,
                conversion,
                step.law,
                step.direction,
                substitution,
                position,
                value,
            )
        return value

    def read_conversion(self, value: HeldValue) -> tuple[StructuralStep, ...]:
        """Decode a conversion offered in a certificate.

        Parameters
        ----------
        value : HeldValue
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

        def node(value: HeldValue, label: str, arity: int) -> bool:
            """Whether a value applies a step constructor at its arity.

            Parameters
            ----------
            value : HeldValue
                The value read from a conversion.
            label : str
                The constructor's label in the certificate layout.
            arity : int
                Its number of fields.

            Returns
            -------
            bool
                True when the value applies that constructor, with no static
                arguments, to ``arity`` fields.
            """
            declaration = constructors[label]
            return (
                isinstance(value, RuntimeConstructor)
                and value.constructor == declaration.id
                and not value.static_arguments
                and len(value.fields) == arity
            )

        steps: list[StructuralStep] = []
        seen: set[int] = set()
        while not node(value, CONVERSION_END, 0):
            self.context.spend_step()
            if not node(value, CONVERSION_STEP, 5) or id(value) in seen:
                raise _Malformed("expected a structural conversion")
            seen.add(id(value))
            assert isinstance(value, RuntimeConstructor)
            law, direction, substitution, position, value = value.fields
            if not isinstance(law, str) or direction not in ("forward", "backward"):
                raise _Malformed("a structural step names a law and a direction")
            assigned: list[tuple[str, Ground]] = []
            while not node(substitution, SUBSTITUTION_END, 0):
                if not node(substitution, SUBSTITUTION_ENTRY, 3):
                    raise _Malformed("expected a structural substitution")
                assert isinstance(substitution, RuntimeConstructor)
                name, term, substitution = substitution.fields
                if not isinstance(name, str):
                    raise _Malformed("a substitution names its variable")
                assigned.append((name, self.bridge.read_term(term)))
            path: list[int] = []
            while not node(position, POSITION_END, 0):
                if not node(position, POSITION_INDEX, 2):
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
        term: Term = (ITEM_ROOT, *item.arguments)
        for step in steps:
            self.context.spend_step()
            term = quotient.apply_step(term, step)
        assert isinstance(term, tuple)
        return Item(family=item.family, arguments=cast(tuple[Ground, ...], term[1:]))

    def make(
        self, label: str, type_: TypeApplication, *fields: HeldValue
    ) -> RuntimeConstructor:
        """Construct a value in one of the generated families.

        Parameters
        ----------
        label : str
            The local constructor name.
        type_ : TypeApplication
            The checked result type.
        *fields : HeldValue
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

    def integer(self, value: int) -> HeldValue:
        """Reify a static count or coordinate in the numeric domain.

        Parameters
        ----------
        value : int
            The integer to encode.

        Returns
        -------
        HeldValue
            The domain's integer scalar.
        """
        return self.numbers.number("integer", value)

    def verdict(self, label: str, *fields: HeldValue) -> TailResume:
        """Resume the query with a tagged result.

        Parameters
        ----------
        label : str
            The generated verdict constructor name.
        *fields : HeldValue
            The payload in constructor order.

        Returns
        -------
        TailResume
            A tail resumption carrying the verdict.
        """
        return TailResume(value=self.make(label, self.layout.verdict, *fields))

    def read_inputs(self, tokens: HeldValue, facts: HeldValue) -> None:
        """Collect lexical and enabled fact occurrences for replay.

        Parameters
        ----------
        tokens : HeldValue
            The sentence tensor, empty for a nonlexical query.
        facts : HeldValue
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

    def spent(self) -> dict[str, Grade]:
        """The units of each budget one application of each bounded rule spends.

        Returns
        -------
        dict[str, Grade]
            By presentation rule name, one unit of each budget the rule
            counts toward, in the order of ``budget_names``.
        """
        names = self.adapter.budget_names
        return {
            rule: tuple(int(name in counted) for name in names)
            for rule, counted in self.adapter.budgets
        }

    def read_order(self, value: HeldValue) -> SearchOrder:
        """Read the order a query takes its open items in.

        Parameters
        ----------
        value : HeldValue
            The query's last argument: a constructor of the order family, or
            its position among them in a module that holds the elements of
            finite families as positions.

        Returns
        -------
        SearchOrder
            The order the constructor names.

        Raises
        ------
        InternalInvariantError
            If the value is no element of the order family, which the
            type of the checked argument rules out.
        """
        if isinstance(value, RuntimeConstructor) and value.result_type == (
            self.layout.order
        ):
            for name, order in SEARCH_ORDERS.items():
                label = member_name(SEARCH_ORDER, name)
                if value.constructor == self.layout.constructors[label].id:
                    return order
        elif not isinstance(value, RuntimeConstructor):
            position = host_index(value, "search order")
            orders = tuple(SEARCH_ORDERS.values())
            if position < len(orders):
                return orders[position]
        raise InternalInvariantError(
            f"the order of a search in deduction {self.bridge.presentation.name!r} "
            f"is {value!r}, which its type does not admit"
        )

    def witness(
        self,
        goal: Item,
        item_limit: int,
        work_limit: int,
        budget: Grade,
        order: SearchOrder,
    ) -> TailResume:
        """Search for a finite derivation of one ground goal.

        Parameters
        ----------
        goal : Item
            The requested judgment, including its full indices.
        item_limit : int
            The maximum number of items to record.
        work_limit : int
            The maximum counted work in the indexed search.
        budget : Grade
            The value of each budget of ``budget_names``; empty when no rule
            counts toward a bound.
        order : SearchOrder
            Which open item to take next. Under budgets it orders the items
            whose counts have the same sum.

        Returns
        -------
        TailResume
            A proof, a refutation, or an incomplete result. The goal is
            refuted once the closure under the declared depth bound is
            complete without it, or by a finite model of the rules without
            the goal (`undecided`). Under budgets, the proof uses each
            bounded rule within its budget on every branch, and the closure
            refutes the goal only when the budget cut nothing new from it
            (`quivers.qiec._graded_chart`).

        Raises
        ------
        _Malformed
            If either bound is nonpositive.
        """
        if item_limit <= 0 or work_limit <= 0:
            raise _Malformed("witness limits must be positive")
        evidence: dict[Item, _Evidence] = {}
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
                yield item, (LEXICAL, occurrence)
            for index, item in self.fact_inputs.items():
                charge()
                yield item, (FACT, (index,))

        if self.bridge.sorts is not None:
            return self.schematic_witness(goal, item_limit, charge, inputs(), order)
        if self.adapter.budgets:
            return self.graded_witness(
                goal, item_limit, charge, inputs(), budget, order
            )
        try:
            chart = IndexedChart(self.bridge.presentation, spend=charge)
            for item, source in boolean_discoveries(
                chart,
                inputs(),
                lambda item: within_depth(self.adapter, self.bridge.term_of(item)),
                charge,
                order=order,
                spend_trigger=charge,
            ):
                if len(evidence) >= item_limit:
                    raise _Cutoff("item limit")
                evidence[item] = source
                if item == goal:
                    return self.verdict(PROVED, self.materialize(item, evidence))
        except _Cutoff as error:
            return self.undecided(goal, str(error), charge)
        return self.verdict(REFUTED)

    def graded_witness(
        self,
        goal: Item,
        item_limit: int,
        charge: Callable[[], None],
        inputs: Iterator[tuple[Item, _InputEvidence]],
        budget: Grade,
        order: SearchOrder,
    ) -> TailResume:
        """Search for a derivation that uses each bounded rule within its budget.

        Parameters
        ----------
        goal : Item
            The requested judgment.
        item_limit : int
            The most graded items to admit.
        charge : Callable[[], None]
            Spend one unit of work; raises `_Cutoff` at the work limit.
        inputs : Iterator of tuple of Item and _InputEvidence
            The ground inputs with their occurrences.
        budget : Grade
            The value of each budget of ``budget_names``.
        order : SearchOrder
            Which of the open items whose counts have the same sum to take
            next.

        Returns
        -------
        TailResume
            A proof whose certificate counts within the budget on every
            branch; a refutation when the closure is complete and the
            budget cut nothing new, or when a finite model of the rules refutes
            the goal; otherwise an incomplete result naming the limit that
            stopped the closure or the budgets it was complete at.

        Raises
        ------
        AssertionError
            If a node given a rule instance's premises is an input.
        """
        closure = GradedClosure(
            IndexedChart(self.bridge.presentation, spend=charge),
            self.spent(),
            budget,
            lambda item: within_depth(self.adapter, self.bridge.term_of(item)),
            charge,
            order=order,
            spend_trigger=charge,
        )
        sources: dict[tuple[Item, Grade], _InputEvidence | GradedInference] = {}

        def source_of(node: tuple[Item, Grade]) -> _Evidence:
            """The evidence of one graded node, read without its counts.

            Parameters
            ----------
            node : tuple of Item and Grade
                The item and its counts.

            Returns
            -------
            _Evidence
                The input's occurrence, or the rule instance that proved it.
            """
            found = sources[node]
            return found.inference if isinstance(found, GradedInference) else found

        def children_of(
            node: tuple[Item, Grade], inference: BooleanInference
        ) -> tuple[tuple[Item, Grade], ...]:
            """The graded premises a rule instance used, in premise order.

            Parameters
            ----------
            node : tuple of Item and Grade
                The conclusion and its counts.
            inference : BooleanInference
                The rule instance that proved it.

            Returns
            -------
            tuple of tuple of Item and Grade
                Each premise with its counts.
            """
            found = sources[node]
            assert isinstance(found, GradedInference)
            return tuple(zip(inference.premises, found.grades, strict=True))

        try:
            for item, grade, source in closure.discoveries(inputs):
                if len(sources) >= item_limit:
                    raise _Cutoff("item limit")
                sources[(item, grade)] = source
                if item == goal:
                    return self.verdict(
                        PROVED,
                        self.reify(
                            (item, grade), lambda node: node[0], source_of, children_of
                        ),
                    )
        except _Cutoff as error:
            return self.undecided(goal, str(error), charge)
        if closure.new_cut() is None:
            return self.verdict(REFUTED)
        stated = ", ".join(
            f"{name} = {value}"
            for name, value in zip(self.adapter.budget_names, budget, strict=True)
        )
        return self.undecided(
            goal,
            f"the search stopped at the budget {stated}: the bound on the uses "
            "of a rule cut a derivation of an item the closure does not "
            "otherwise reach, so a larger budget may decide the goal",
            charge,
        )

    def undecided(
        self, goal: Item, reason: str, charge: Callable[[], None]
    ) -> TailResume:
        """Answer a query whose search stopped short of deciding its goal.

        A finite model of the rules that holds the inputs and not the goal
        refutes the goal however the search was cut
        (`quivers.qiec.finite_refutation`). The search for one spends at
        most `REFUTATION_WORK` units, and no more than the query has left.

        Parameters
        ----------
        goal : Item
            The requested judgment.
        reason : str
            What stopped the search.
        charge : Callable[[], None]
            Spend one unit of work; raises `_Cutoff` at the work limit.

        Returns
        -------
        TailResume
            A refutation when a model refutes the goal, and otherwise an
            incomplete result with the reason.

        Raises
        ------
        InternalInvariantError
            If the check rejects the model that the search returned.
        """
        inputs = (*self.lexical_inputs.values(), *self.fact_inputs.values())
        left = REFUTATION_WORK

        def spend() -> None:
            """Spend one unit of the model search's work and of the query's.

            Raises
            ------
            _Cutoff
                If either has no unit left.
            """
            nonlocal left
            if left == 0:
                raise _Cutoff("work limit")
            left -= 1
            charge()

        presentation = self.bridge.presentation
        try:
            refutation = find_refutation(presentation, inputs, goal, spend)
            if refutation is None:
                return self.verdict(INCOMPLETE, reason)
            defect = refutation_defect(presentation, inputs, goal, refutation, spend)
        except _Cutoff:
            return self.verdict(INCOMPLETE, reason)
        if defect is not None:
            raise InternalInvariantError(
                f"the search for a refutation of {self.bridge.term_of(goal)!r} in "
                f"deduction {presentation.name!r} returned a certificate that "
                f"its checker rejects: {defect}"
            )
        return self.verdict(REFUTED)

    def schematic_witness(
        self,
        goal: Item,
        item_limit: int,
        charge: Callable[[], None],
        inputs: Iterator[tuple[Item, _InputEvidence]],
        order: SearchOrder,
    ) -> TailResume:
        """Search for a derivation of a ground goal under schematic rules.

        The closure holds items with metavariables
        (`quivers.qiec._schematic_search`); the goal is proved by the first
        admitted item it is an instance of, whose derivation is then
        instantiated into a ground proof.

        Parameters
        ----------
        goal : Item
            The requested judgment, canonical under the laws.
        item_limit : int
            The most items to admit.
        charge : Callable[[], None]
            Spend one unit of work; raises `_Cutoff` at the work limit.
        inputs : Iterator of tuple of Item and _InputEvidence
            The ground inputs with their occurrences.
        order : SearchOrder
            Which open item to take next.

        Returns
        -------
        TailResume
            A proof, or a refutation once the closure is exhausted without an
            item the goal is an instance of. When a limit cuts the closure
            off, or a rule left the instances of an item underived
            (`SchematicSearch.generalize`), a refutation by a finite model or
            an incomplete result (`undecided`).

        Raises
        ------
        _Malformed
            If the derivation instantiated from an admitted item proves an
            item other than the goal.
        """
        sorts = self.bridge.sorts
        assert sorts is not None
        search = SchematicSearch(
            self.bridge.presentation, sorts, self.quotient, charge, order
        )
        try:
            for entry in search.discoveries(inputs):
                if len(search.admitted) > item_limit:
                    raise _Cutoff("item limit")
                values = search.instance(entry, goal)
                if values is not None:
                    root, evidence = search.evidence(entry, values)
                    if root != goal:
                        raise _Malformed(
                            "the schematic search proved an item other than the goal"
                        )
                    return self.verdict(PROVED, self.materialize(goal, evidence))
        except _Cutoff as error:
            return self.undecided(goal, str(error), charge)
        if search.restricted is not None:
            return self.undecided(goal, search.restricted, charge)
        return self.verdict(REFUTED)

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
        return self.reify(
            goal,
            lambda item: item,
            evidence.__getitem__,
            lambda _, inference: inference.premises,
        )

    def reify[K](
        self,
        goal: K,
        item_of: Callable[[K], Item],
        source_of: Callable[[K], _Evidence],
        children_of: Callable[[K, BooleanInference], Sequence[K]],
    ) -> RuntimeConstructor:
        """Reify the reachable part of a proof DAG over nodes of any key.

        Parameters
        ----------
        goal : K
            The node to reify.
        item_of : Callable
            The item a node proves.
        source_of : Callable
            The evidence of a node: an input occurrence or a rule instance.
        children_of : Callable
            The nodes of a rule instance's premises, in premise order.

        Returns
        -------
        RuntimeConstructor
            The certificate for the goal with ordered child certificates.
        """
        complete: dict[K, RuntimeConstructor] = {}
        pending = [(goal, False)]
        while pending:
            node, ready = pending.pop()
            if node in complete:
                continue
            item = item_of(node)
            source = source_of(node)
            if isinstance(source, BooleanInference):
                children = children_of(node, source)
                if not ready:
                    pending.append((node, True))
                    pending.extend((child, False) for child in reversed(children))
                    continue
                label = rule_member(source.rule)
                types = self.bridge.bindings[source.rule.name]
                fields = (
                    *(
                        self.bridge.terms.write_value(
                            source.binding[binder.name],
                            INT if binder.sort == NAT else types[binder.name],
                            self.numbers,
                        )
                        for binder in source.rule.telescope
                        if isinstance(binder, IndexBinder)
                    ),
                    *(
                        map(
                            self.conversion_value,
                            (self.normalization(source), *self.conversions(source)),
                        )
                        if self.quotient is not None
                        else ()
                    ),
                    *(complete[child] for child in children),
                )
            else:
                label, occurrence = source
                fields = tuple(map(self.integer, occurrence))
            self.context.spend_step()
            complete[node] = self.make(
                label,
                self.layout.certificate,
                self.bridge.write(self.bridge.term_of(item), self.numbers),
                *fields,
            )
        return complete[goal]

    def check(
        self, goal: Item, certificate: HeldValue, budget: Grade = ()
    ) -> TailResume:
        """Validate an offered proof and its leaves against this query.

        Parameters
        ----------
        goal : Item
            The expected root judgment.
        certificate : HeldValue
            The offered runtime value to replay.
        budget : Grade
            The value of each budget of ``budget_names``; empty when no rule
            counts toward a bound.

        Returns
        -------
        TailResume
            A validity result or a failure path with a diagnostic. Under
            budgets, each node's count is recomputed from its children, as
            the maximum of theirs plus the units its rule spends, and the
            first node, from the leaves up, whose count exceeds the budget
            is the failure.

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
        pending: list[tuple[HeldValue, _Path, bool]] = [(certificate, None, False)]
        spent = self.spent()
        width = len(budget)
        grades: dict[int, Grade] = {}
        spans: dict[int, tuple[Grade, tuple[int, ...]]] = {}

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
            found = self.make(ROOT, self.layout.path)
            while path is not None:
                path, index = path
                found = self.make(CHILD, self.layout.path, self.integer(index), found)
            return self.verdict(INVALID_CERTIFICATE, found, str(error))

        def read(value: HeldValue) -> tuple[str, Item, tuple[HeldValue, ...]]:
            """Decode one certificate node for replay.

            Parameters
            ----------
            value : HeldValue
                The offered constructor value.

            Returns
            -------
            tuple[str, Item, tuple[HeldValue, ...]]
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
                or self.layout.constructors[label].family != self.layout.families[0].id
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
                if width:
                    units, children_ids = spans.pop(identity)
                    grade = rule_grade(
                        units, tuple(grades[child] for child in children_ids), width
                    )
                    grades[identity] = grade
                    if not dominates(grade, budget):
                        stated = ", ".join(
                            f"{name} = {limit}"
                            for name, limit in zip(
                                self.adapter.budget_names, budget, strict=True
                            )
                        )
                        counted = ", ".join(
                            f"{name} = {used}"
                            for name, used in zip(
                                self.adapter.budget_names, grade, strict=True
                            )
                        )
                        return invalid(
                            path,
                            _Malformed(
                                f"the derivation below this node counts the uses "
                                f"of its bounded rules as {counted} on one branch, "
                                f"beyond the budget {stated}"
                            ),
                        )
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
                if label == FACT:
                    (index,) = fields
                    if (
                        self.fact_inputs.get(host_index(index, "fact occurrence"))
                        != item
                    ):
                        raise _Malformed("missing, false, or different fact occurrence")
                elif label == LEXICAL:
                    position, entry = (
                        host_index(field, "lexical occurrence") for field in fields
                    )
                    if self.lexical_inputs.get((position, entry)) != item:
                        raise _Malformed("missing or different lexical occurrence")
                else:
                    rule = rules[label]
                    bindings = fields[: len(rule.telescope)]
                    offered = fields[len(rule.telescope) :]
                    normal: tuple[StructuralStep, ...] | None = None
                    if self.quotient is not None:
                        normal = self.read_conversion(offered[0])
                        offered = offered[1:]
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
                        self.adapter,
                        self.bridge,
                        rule,
                        item,
                        tuple(child_items),
                        normal,
                    )
                    for binder, field in zip(rule.telescope, bindings, strict=True):
                        assert isinstance(binder, IndexBinder)
                        actual = (
                            host_index(field, "certificate binding")
                            if binder.sort == NAT
                            else self.bridge.read_binding(rule, binder.name, field)
                        )
                        if binding[binder.name] != actual:
                            raise _Malformed(
                                f"{rule.name!r} changes binding {binder.name!r}"
                            )
                    active.add(identity)
                    spans[identity] = (
                        spent.get(rule.name, (0,) * width),
                        tuple(map(id, children)),
                    )
                    pending.append((value, path, True))
                    pending.extend(
                        (children[i], (path, i), False)
                        for i in reversed(range(len(children)))
                    )
                    continue
                grades[identity] = (0,) * width
            except (ValueError, TypeError) as error:
                return invalid(path, error)
        return self.verdict(VALID)


def witness_handler(
    definition: HandlerDef,
    operation: OperationId,
    adapter: DeductionWitness,
    module: QiecModule,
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
    module : QiecModule
        The enclosing module.

    Returns
    -------
    RuntimeHandler
        The handler for the validated witness or replay request.
    """
    layout = module_witness_layout(module, adapter)
    bridge = _ItemBridge(
        adapter,
        {declaration.id: declaration for declaration in module.constructors},
        {family.id: family for family in module.families},
    )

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
        quotient = bridge.presentation.quotient
        with (
            normalizing(bridge.presentation, bridge.terms, context),
            nullcontext() if quotient is None else quotient.metered(context.spend_step),
        ):
            return _answer(query, request.arguments)

    def _answer(query: _WitnessQuery, arguments: tuple[HeldValue, ...]) -> TailResume:
        """Answer a request whose quotient work, if any, is metered.

        Parameters
        ----------
        query : _WitnessQuery
            The request's query state.
        arguments : tuple[HeldValue, ...]
            The operation's arguments.

        Returns
        -------
        TailResume
            The result of the requested operation or a query diagnostic.

        Raises
        ------
        _Malformed
            If a step names an unknown rule or its premises are not the
            ordered premise items; the caller reports it as a diagnostic.
        """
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
                    adapter,
                    bridge,
                    rule,
                    item,
                    tuple(map(bridge.read_item, premises)),
                )
                return query.verdict(VALID)
            tokens: HeldValue = ()
            if adapter.lexicon:
                tokens, arguments = arguments[0], arguments[1:]
            facts, raw_goal, *rest = arguments
            order: SearchOrder | None = None
            if adapter.mode == "witness":
                order = query.read_order(rest.pop())
            names = adapter.budget_names
            supplied = rest[len(rest) - len(names) :] if names else []
            rest = rest[: len(rest) - len(names)]
            budget = tuple(host_index(value, "use budget") for value in supplied)
            for name, value in zip(names, budget, strict=True):
                if value < 0:
                    raise _Malformed(
                        f"the budget {name} = {value} is negative, and a bound on "
                        "the uses of a rule is a number of uses"
                    )
            goal = query.canonical(bridge.read_item(raw_goal))
            query.read_inputs(tokens, facts)
            if order is None:
                return query.check(goal, rest[0], budget)
            item_limit, work_limit = (
                host_index(arg, "witness query limit") for arg in rest
            )
            return query.witness(goal, item_limit, work_limit, budget, order)
        except (ValueError, TypeError) as error:
            if adapter.mode == "check_step":
                return query.verdict(
                    INVALID_CERTIFICATE,
                    query.make(ROOT, layout.path),
                    str(error),
                )
            return query.verdict(INVALID_QUERY, str(error))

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
    registry = validate_module(module)
    if not any(
        constructor.id == certificate.constructor
        and certificate.result_type == layout.certificate
        for handler in module.handlers
        if isinstance(handler.foreign, DeductionWitness)
        for layout in (module_witness_layout(module, handler.foreign),)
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
